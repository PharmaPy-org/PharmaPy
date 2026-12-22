"""
Numbers of a unit declared as parameters.

A model that is solved many times, for model predictive control, parameter
fitting or optimization, changes a few numbers between solves: kinetic
constants, a set point, a feed, a utility temperature. Declaring them says
where each one lives and how to read and write it, and gives them one flat
vector.

A compiled model (``PharmaPy.TracedBackends``) takes declared numbers as
inputs and reads them from their owners before each solve, so new values cost
no new compilation. Every other number is frozen into it when it is compiled.

The owners keep the values. ``kinetics.set_params(...)``, ``feed.updatePhase(
mass_conc=...)`` and ``parameters.assign(...)`` all reach the same place, so
existing code that changes a unit between solves keeps working as it is.

Sensitivities (``solve_unit(eval_sens=True)``) are taken with respect to the
declared numbers marked ``free``, all of them unless the mask says otherwise.

Example
-------
A continuous crystallizer whose kinetics, feed and level set point change::

    parameters = Parameters.kinetics(crystallizer)
    parameters.add('feed_conc', feed, 'mass_conc')
    parameters.add('feed_flow', feed, 'vol_flow')
    parameters.add('level', crystallizer.controller, 'target_volume')

    values = parameters.values()
    values[0] *= 2
    parameters.assign(values)
"""

import numpy as np

from PharmaPy import xp
from PharmaPy.Errors import PharmaPyValueError

# Fields of a phase or stream that set its amount. A phase stores its mass
# and its composition, and converts a volume with the density of the
# composition it holds at that moment.
AMOUNT_FIELDS = frozenset({'mass', 'moles', 'vol',
                           'mass_flow', 'mole_flow', 'vol_flow'})

# Largest relative difference between a value written to an owner and read
# back [-]. Setting a concentration converts it to mass fractions and reading
# it converts back, some ten operations in double precision (1e-16 each);
# 1e-12 is far above that and far below any change a user makes.
ROUND_TRIP_RTOL = 1e-12


class ParameterBlock:
    """
    The declared numbers of one object, and how to read and write them.

    Parameters
    ----------
    name : str
        Name of the block.
    owner : object
        Object that holds the numbers.
    read : callable
        ``read(owner)`` returns the numbers as an array-like, in the owner's
        own units.
    write : callable
        ``write(owner, values)`` stores a flat array of them. Under a trace
        ``values`` is a traced array, so ``write`` must not convert it to
        Python numbers.
    names : sequence of str, optional
        One name per number; ``name[0]``, ``name[1]``, ... by default.
    last : bool, optional
        Write this block after those that are not marked ``last``. Default
        False. See ``Parameters.add``.

    Attributes
    ----------
    size : int
        How many numbers the block holds.
    """

    def __init__(self, name, owner, read, write, names=None, last=False):
        self.name = name
        self.owner = owner
        self.read = read
        self.write = write
        self.last = last
        self.size = self.values().size

        if names is None:
            names = [f"{name}[{index}]" for index in range(self.size)]
        elif len(names) != self.size:
            raise PharmaPyValueError(
                f"Parameter block {name!r} holds {self.size} numbers but got "
                f"{len(names)} names.")

        self.names = list(names)

    def values(self):
        """
        Read the numbers from the owner.

        Returns
        -------
        numpy.ndarray
            Shape ``(size,)``, in the owner's units.

        Raises
        ------
        PharmaPyValueError
            If one of them is None or not a number. A setting left at None,
            such as a controller's gain, makes the owner compute its own.
        """
        values = self.read(self.owner)

        try:
            # None would pass asarray(dtype=float) as NaN.
            array = np.asarray(values, dtype=float).reshape(-1)
        except (TypeError, ValueError) as error:
            raise PharmaPyValueError(
                f"Parameter block {self.name!r} of a "
                f"{type(self.owner).__name__} is not numeric: "
                f"{values!r}.") from error

        if np.isnan(array).any():
            raise PharmaPyValueError(
                f"Parameter block {self.name!r} of a "
                f"{type(self.owner).__name__} holds None or NaN "
                f"({values!r}). Give it a number before declaring it.")

        return array

    def assign(self, values):
        """
        Write the numbers to the owner.

        Parameters
        ----------
        values : numpy.ndarray or traced array
            Shape ``(size,)``, in the owner's units.
        """
        self.write(self.owner, values)

    def on(self, owner):
        """
        Return the same block, reading and writing another object.

        Parameters
        ----------
        owner : object
            A copy of this block's owner.

        Returns
        -------
        ParameterBlock
        """
        return ParameterBlock(self.name, owner, self.read, self.write,
                              self.names, self.last)


def _read_kinetics(kinetics):
    """
    Return a kinetics object's parameters.

    Parameters
    ----------
    kinetics : RxnKinetics or CrystKinetics
        Kinetics to read.

    Returns
    -------
    numpy.ndarray
        ``kinetics.concat_params()``, in its order and units.
    """
    return kinetics.concat_params()


def _write_kinetics(kinetics, values):
    """
    Store a kinetics object's parameters.

    Parameters
    ----------
    kinetics : RxnKinetics or CrystKinetics
        Kinetics to write.
    values : numpy.ndarray or traced array
        In the order and units of ``kinetics.concat_params``.
    """
    kinetics.set_params(values)


def _attribute_access(attribute, shape):
    """
    Return functions that read and write one attribute.

    Parameters
    ----------
    attribute : str
        Attribute of the owner.
    shape : tuple of int
        Shape of its value, ``()`` for a number.

    Returns
    -------
    read, write : callable
        As ``ParameterBlock`` takes them.
    """

    def read(owner):
        """Return the attribute, in the owner's units."""
        return getattr(owner, attribute)

    def write(owner, values):
        """Store a flat array of the attribute's size in its own shape."""
        value = values.reshape(shape)

        # A number stays a number for numeric callers; a traced value is an
        # array whatever its shape.
        if shape == () and not xp.is_traced(value):
            value = float(value)

        # A utility stores its flow on two bases and keeps them consistent
        # in updateObject only.
        if (hasattr(owner, 'updateObject')
                and attribute in getattr(owner, 'controllable', ())):
            owner.updateObject(**{attribute: value})
        else:
            setattr(owner, attribute, value)

    return read, write


def find_kinetics(unit):
    """
    Return every kinetics object a vessel's mechanisms use.

    Parameters
    ----------
    unit : MultiPhaseVessel
        Vessel to search.

    Returns
    -------
    list
        The ``kinetics`` of its reaction mechanisms and the
        ``mechanism_kinetics`` of its population balances, each object once,
        in the order the mechanisms hold them.
    """
    found = []

    for mechanism in unit.iter_mechanisms():

        for attribute in ('kinetics', 'mechanism_kinetics'):
            kinetics = getattr(mechanism, attribute, None)

            if (hasattr(kinetics, 'concat_params')
                    and not any(kinetics is known for known in found)):
                found.append(kinetics)

    return found


class Parameters:
    """
    Declared parameters of a unit, as one flat vector.

    The vector is the blocks' values one after the other, in the order the
    blocks were added, each number in its owner's units.

    Parameters
    ----------
    blocks : sequence of ParameterBlock, optional
        Blocks to start with. Usually none: ``kinetics``, ``add_kinetics``
        and ``add`` make them.
    free : array-like of bool, optional
        Which numbers sensitivities are taken with respect to, one flag per
        number (see ``free``). All of them by default.

    Notes
    -----
    What can be declared is any number that the right-hand side reads from an
    object inside the unit: kinetic constants, a controller's set point or
    gain, a feed's composition, temperature and flow, a utility's inlet
    temperature. A number that only fixes the starting state, such as the
    initial charge, needs no declaration: a solve always starts from the
    vessel's current state.

    A number that is not free is still an input of a compiled model; the mask
    only chooses the columns of the sensitivities, and is no part of
    ``signature``, so changing it compiles nothing.
    """

    def __init__(self, blocks=(), free=None):
        self.blocks = list(blocks)
        self._free = None

        if free is not None:
            self.free = free

    @classmethod
    def kinetics(cls, unit, free=None):
        """
        Declare every kinetics object of a unit.

        Parameters
        ----------
        unit : MultiPhaseVessel or ConcurrentVessel
            Unit to search (``find_kinetics``); for a ConcurrentVessel every
            member, each block named after its member.
        free : array-like of bool, optional
            The ``free`` mask, one flag per number; all free by default.

        Returns
        -------
        Parameters
            The parameters, in each kinetics' ``concat_params`` order and
            units: the reformulated pair phi_1, phi_2 when
            ``reformulate_kin`` is set.

        Raises
        ------
        PharmaPyValueError
            If the unit has no kinetics objects, or ``free`` has another
            length than the parameters.
        """
        parameters = cls()
        members = getattr(unit, 'concurrent_members', None) or {'': unit}

        for member, vessel in members.items():
            for kinetics in find_kinetics(vessel):
                prefix = f"{member}." if member else ''
                parameters.add_kinetics(
                    kinetics, name=prefix + type(kinetics).__name__)

        if not parameters.blocks:
            raise PharmaPyValueError(
                f"{type(unit).__name__} has no kinetics objects to declare "
                "as parameters.")

        if free is not None:
            parameters.free = free

        return parameters

    def add_kinetics(self, kinetics, name=None):
        """
        Declare the parameters of one kinetics object.

        Parameters
        ----------
        kinetics : RxnKinetics or CrystKinetics
            Kinetics object of the unit.
        name : str, optional
            Name of the block; the class name by default.

        Returns
        -------
        Parameters
            This object, so that declarations chain. Every number is free
            again (see ``free``).
        """
        names = getattr(kinetics, 'name_params', None)

        # The names are made when the kinetics are built, and a later
        # set_params can change which parameters concat_params lists.
        if names is not None and len(names) != np.size(
                kinetics.concat_params()):
            names = None

        self.blocks.append(ParameterBlock(
            self._unique(name or type(kinetics).__name__), kinetics,
            _read_kinetics, _write_kinetics, names=names))
        self._free = None

        return self

    def add(self, name, owner, attribute=None, read=None, write=None,
            names=None):
        """
        Declare numbers held by one object.

        Parameters
        ----------
        name : str
            Name of the block. A name already taken gets a number appended.
        owner : object
            Object that holds the numbers. It must be part of the unit: its
            controller, a mechanism, a feed stream, the ``Utility``, a
            stream's ``DynamicInlet`` or the vessel itself.
        attribute : str, optional
            Attribute holding a number or an array, in the owner's units.
            It is written back in the same shape.
        read, write : callable, optional
            Instead of ``attribute``: ``read(owner)`` returns the numbers and
            ``write(owner, values)`` stores a flat array of them. ``write``
            must accept a traced array.
        names : sequence of str, optional
            One name per number.

        Returns
        -------
        Parameters
            This object, so that declarations chain. Every number is free
            again (see ``free``).

        Raises
        ------
        PharmaPyValueError
            If neither ``attribute`` nor both ``read`` and ``write`` are
            given, the numbers are None or not numeric, or ``names`` has
            another length.

        Notes
        -----
        A stream keeps its mass flow when its composition or temperature is
        set, so its volumetric flow then changes. Declare the flow as well to
        hold it. ``assign`` writes declared flows and amounts after
        compositions, whatever the order of declaration, so both take the
        values asked for.

        A number that the unit combined into another one when it was set up
        has no effect afterwards. The heat-transfer coefficients of vessel
        and utility are the case in point: assigning ``Utility`` combines
        them into the vessel's ``u_ht``, so declare that.
        """
        last = False

        if attribute is not None:
            value = getattr(owner, attribute)
            shape = np.shape(value)
            read, write = _attribute_access(attribute, shape)
            last = attribute in AMOUNT_FIELDS and hasattr(owner, 'updatePhase')

            if names is None and shape == ():
                names = [name]

        elif read is None or write is None:
            raise PharmaPyValueError(
                f"Parameter block {name!r}: give an attribute, or both read "
                "and write.")

        self.blocks.append(ParameterBlock(self._unique(name), owner, read,
                                          write, names=names, last=last))
        self._free = None

        return self

    def _unique(self, name):
        """
        Return a block name that is not taken.

        Parameters
        ----------
        name : str
            Name asked for.

        Returns
        -------
        str
            ``name``, or ``name_2``, ``name_3``, ... if it is taken.
        """
        taken = {block.name for block in self.blocks}
        unique = name
        index = 2

        while unique in taken:
            unique = f"{name}_{index}"
            index += 1

        return unique

    @property
    def size(self):
        """
        Return how many numbers are declared.

        Returns
        -------
        int
        """
        return sum(block.size for block in self.blocks)

    @property
    def names(self):
        """
        Return the name of every declared number.

        Returns
        -------
        list of str
            In the order of ``values``; ``block:name`` when there is more
            than one block.
        """
        if len(self.blocks) == 1:
            return list(self.blocks[0].names)

        return [f"{block.name}:{name}" for block in self.blocks
                for name in block.names]

    @property
    def free(self):
        """
        Return which numbers sensitivities are taken with respect to.

        Returns
        -------
        numpy.ndarray
            Boolean mask, shape ``(size,)``, in the order of ``values``. All
            True until a mask is set, and again after a block is added. It is
            read-only: set a new mask to change it.
        """
        mask = (np.ones(self.size, dtype=bool) if self._free is None
                else self._free.copy())
        mask.flags.writeable = False

        return mask

    @free.setter
    def free(self, mask):
        """
        Choose which numbers sensitivities are taken with respect to.

        Parameters
        ----------
        mask : array-like of bool
            One flag per number, in the order of ``values``.

        Raises
        ------
        PharmaPyValueError
            If ``mask`` has another length than ``size``.
        """
        mask = np.asarray(mask, dtype=bool).reshape(-1)

        if mask.size != self.size:
            raise PharmaPyValueError(
                f"free has {mask.size} entries for {self.size} parameters.")

        self._free = mask

    @property
    def free_index(self):
        """
        Return the positions of the free numbers.

        Returns
        -------
        numpy.ndarray
            Integer positions in ``values``, ascending.
        """
        return np.flatnonzero(self.free)

    @property
    def free_names(self):
        """
        Return the names of the free numbers.

        Returns
        -------
        list of str
            As ``names`` gives them, in the order of ``free_index``.
        """
        names = self.names

        return [names[index] for index in self.free_index]

    def free_values(self):
        """
        Read the current values of the free numbers from their owners.

        Returns
        -------
        numpy.ndarray
            Shape ``(number free,)``, each in its owner's units.
        """
        return self.values()[self.free]

    def assign_free(self, values):
        """
        Write the free numbers to their owners and leave the others.

        Parameters
        ----------
        values : array-like
            Shape ``(number free,)``, in the order of ``free_index`` and the
            owners' units.

        Raises
        ------
        PharmaPyValueError
            If the length is not the number of free numbers.
        """
        self.assign(self.full(values))

    def full(self, free_values, base=None):
        """
        Return a full vector with the free numbers replaced.

        Parameters
        ----------
        free_values : array-like
            Shape ``(number free,)``, in the order of ``free_index`` and the
            owners' units.
        base : array-like, optional
            Full vector to start from, shape ``(size,)``; the current values
            by default.

        Returns
        -------
        numpy.ndarray
            Shape ``(size,)``, each number in its owner's units.

        Raises
        ------
        PharmaPyValueError
            If ``free_values`` or ``base`` has the wrong length.
        """
        full = (self.values() if base is None
                else np.array(base, dtype=float).reshape(-1))
        free_values = np.asarray(free_values, dtype=float).reshape(-1)
        mask = self.free

        if full.size != self.size or free_values.size != mask.sum():
            raise PharmaPyValueError(
                f"{free_values.size} free values and {full.size} in all for "
                f"{int(mask.sum())} free of {self.size} parameters.")

        full[mask] = free_values

        return full

    def values(self):
        """
        Read the current values from their owners.

        Returns
        -------
        numpy.ndarray
            Shape ``(size,)``, each number in its owner's units.
        """
        if not self.blocks:
            return np.zeros(0)

        return np.concatenate([block.values() for block in self.blocks])

    def assign(self, values):
        """
        Write a full vector to the owners.

        Parameters
        ----------
        values : array-like or traced array
            Shape ``(size,)``, in the order and units of ``values()``. Under
            a trace, the compiled function's parameter input; the owners are
            then the copies made by ``bind``.

        Raises
        ------
        PharmaPyValueError
            If the length is not ``size``.
        """
        if not xp.is_traced(values):
            # A copy, because owners keep slices of what they are given.
            values = np.array(values, dtype=float).reshape(-1)

        if values.shape != (self.size,):
            raise PharmaPyValueError(
                f"{values.size} values for {self.size} parameters.")

        parts = []
        start = 0

        for block in self.blocks:
            parts.append((block, values[start:start + block.size]))
            start += block.size

        # Compositions before amounts: see add.
        for block, part in sorted(parts, key=lambda pair: pair[0].last):
            block.assign(part)

    def bind(self, memo):
        """
        Return the same declaration on a copy of the unit.

        Parameters
        ----------
        memo : dict
            The ``copy.deepcopy`` memo filled in by the unit's
            ``create_pseudo(memo)``, which maps the id of every object in the
            unit to its copy.

        Returns
        -------
        Parameters
            Blocks that read and write the copies of the owners.

        Raises
        ------
        PharmaPyValueError
            If an owner is not part of the unit, or does not give back what
            is written to it.

        Notes
        -----
        A trace runs through a copy of the unit, so the compiled function has
        to write its parameter input to the copies.
        """
        blocks = []

        for block in self.blocks:
            owner = memo.get(id(block.owner))

            if owner is None:
                raise PharmaPyValueError(
                    f"Parameter block {block.name!r}: its owner, a "
                    f"{type(block.owner).__name__}, is not part of the unit "
                    "being compiled. If that object was replaced on the unit, "
                    "declare the new one.")

            blocks.append(block.on(owner))

        bound = Parameters(blocks, free=self._free)
        bound._check_round_trip()

        return bound

    def _check_round_trip(self):
        """
        Check that the owners give back what is written to them.

        Raises
        ------
        PharmaPyValueError
            If a block reads back other values than were written, to within
            ``ROUND_TRIP_RTOL``: its ``write`` is not the inverse of its
            ``read``, or writing one block changes another.
        """
        before = [block.values() for block in self.blocks]
        self.assign(self.values())

        for block, written in zip(self.blocks, before):
            read = block.values()

            if read.shape != written.shape or not np.allclose(
                    read, written, rtol=ROUND_TRIP_RTOL, atol=0):
                raise PharmaPyValueError(
                    f"Parameter block {block.name!r} of a "
                    f"{type(block.owner).__name__} reads back {read} after "
                    f"{written} was written, so it cannot be declared.")

    def signature(self):
        """
        Return what a compiled model depends on besides the values.

        Returns
        -------
        tuple
            One ``(name, id of the owner, size)`` per block. A model compiled
            for one signature cannot take the values of another.
        """
        return tuple((block.name, id(block.owner), block.size)
                     for block in self.blocks)

    def __repr__(self):
        """
        Return a one-line description.

        Returns
        -------
        str
        """
        return (f"Parameters({self.size}: {', '.join(self.names)}; "
                f"{int(self.free.sum())} free)")
