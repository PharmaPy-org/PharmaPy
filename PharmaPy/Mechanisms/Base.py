"""The mechanism interface and the mechanisms every vessel can use.

``Mechanism`` is the base of everything that adds material or energy to a
vessel; ``CrossPhaseTransferMechanism`` moves material between two phases,
and ``MechanismView`` and ``ReversibleTransferMechanism`` give one transfer
a forward and a reverse direction. ``DirectTransfer`` is a transfer at a
rate the user gives.
"""
from __future__ import annotations
import inspect
from PharmaPy import xp as np
import copy
from PharmaPy.DataClasses import StateKey, TransferResult
from time import perf_counter


eps = np.finfo(float).eps


def _user_stacklevel() -> int:
    """Return the ``warnings.warn`` stacklevel of the nearest user frame.

    A population balance warns from its constructor and from its kinetics
    setter, which a user reaches directly, through a subclass constructor or
    through the vessel's ``CrystKinetics`` property. Those chains differ in
    depth, so a fixed ``stacklevel`` points at the user's line for only one
    of them.

    Returns
    -------
    int
        Stacklevel [-] of the first frame, counted from the caller of this
        helper (stacklevel 1), whose module is not ``PharmaPy`` or one of
        its submodules. Falls back to 1 when every frame belongs to
        PharmaPy.
    """
    frame = inspect.currentframe()
    if frame is None:  # pragma: no cover - no frame support on this runtime
        return 1

    frame = frame.f_back  # caller of this helper, i.e. stacklevel 1
    level = 1  # [-]
    while frame is not None:
        module = frame.f_globals.get('__name__', '')
        if module != 'PharmaPy' and not module.startswith('PharmaPy.'):
            return level
        frame = frame.f_back
        level += 1

    return 1


class Mechanism:
    """
    Base class for any mechanism that contributes material and/or energy.

    A mechanism may:
        * own internal differential states
        * own algebraic output states
        * compute material rates
        * compute heat generation

    The vessel knows nothing about the implementation.
    """

    # Window over which a mechanism that guards positivity should anticipate
    # depletion, in seconds. MultiPhaseVessel.compile_structure overwrites
    # this with its own positivity_horizon; the class default keeps a
    # mechanism usable on its own, outside a vessel.
    positivity_horizon = 1.0

    solver_states = ()
    output_states = ()
    owning_phase = None
    _solver_state_keys=()

    # What a vessel, a link or a backend asks of a mechanism instead of
    # testing its class. A mechanism overrides the defaults that do not hold
    # for it.

    # The state that travels with a stream, such as a crystal population, or
    # None. PopulationBalanceMechanism names its own.
    flow_state_name = None

    # Whether Connection refuses crystals from a pre-refactor unit, which
    # would arrive without this mechanism's model.
    refuses_legacy_crystals = False

    # Whether the crystallizer refuses a charge of crystals, which would
    # replace the solid while the phase connections stay on this mechanism.
    refuses_crystal_charge = False

    # Whether ConcurrentVessel refuses a link that carries crystals out of or
    # into a member holding this mechanism: a population that has not been
    # tested over a link.
    refuses_linked_crystals = False
    

    def __init__(self):
        self.exposed_attributes = set()
        self._timers = {}

    def _update_exposed_attributes(self):
        self.exposed_attributes.update(state.name for state in self.solver_states)

    def expose(self, *names):
        self.exposed_attributes.update(names)

    @property
    def solver_state_keys(self):
        return self._solver_state_keys
    def owns_state(self, state_key):
        """
        Return True if this mechanism owns this transported state.
        """
        return state_key in self.solver_state_keys
    def reset(self):
        """Optional."""
        pass

    def update_state(self, completed_state,**kwargs):
        t0 = perf_counter()

        # solver_states carries the template definitions, whose phaseref is
        # still None; the vessel stamps the owning phase onto the copies it
        # registers and records the resulting keys in solver_state_keys.
        # Rebuilding a key from the template here looks up
        # StateKey(name, None), which is never in completed_state, so the
        # mechanism silently kept its initial value for the whole solve.
        keys = self.solver_state_keys

        if not keys:
            keys = tuple(
                StateKey(variable.name, variable.phaseref)
                for variable in self.solver_states
            )

        for variable, key in zip(self.solver_states, keys):

            if key in completed_state:
                setattr(
                    self,
                    variable.name,
                    completed_state[key]
                )

        self._timers['update_state'] = self._timers.get('update_state',0)+perf_counter()-t0
    def add_solver_state_variables(
        self,
        collection,
        overwrite=False,
        phase_ref=None
    ):
        keys = []

        for state in self.solver_states:

            # A caller-supplied owner wins, but a state that already names
            # its own phase keeps it. Stamping phase_ref unconditionally
            # overwrote that with None for mechanisms attached to an
            # intraphase process, which registered the state under a key no
            # lookup could ever match.
            owner = phase_ref if phase_ref is not None else state.phaseref

            if owner is None:
                raise ValueError(
                    f"{type(self).__name__} defines solver states but has no "
                    "owning phase reference. Give the StateVariable a "
                    "phaseref, or attach the mechanism to a phase."
                )

            copiedState = copy.deepcopy(state)
            copiedState.phaseref = owner
            collection.add(copiedState, overwrite)
            keys.append(StateKey(state.name, owner))

        self._solver_state_keys = tuple(keys)

    def compile_solver_state_keys(self):
        self._solver_state_keys = tuple(
            StateKey(state.name, state.phaseref)
            for state in self.solver_states
        )

    def add_output_state_variables(
            self,
            state_collection,
            overwrite=False,
            **kwargs
        ):

        for state in self.output_states:
            state_collection.add(
                copy.deepcopy(state),
                overwrite
            )
    def get_solver_state_rates(self, **kwargs)->TransferResult:
        raise NotImplementedError

    def get_heat_generation(
        self,
        aux,
        completed_state,
        time
    ):
        return 0.0
    def get_solver_state_residuals(self, **kwargs):
        """
        Residuals for any solver state this mechanism declared as algebraic.

        Mirrors get_solver_state_rates, but returns {StateKey: residual}: the
        solver drives each residual to zero rather than integrating it. A
        mechanism with no algebraic states returns {}, and the vessel then
        skips the algebraic pass entirely.
        """
        return {}
    def get_overrides(self,name):
        return None
    def apply_inlet_state(self, name, value):
        """Set an inlet state this mechanism owns, from a trajectory.

        A crystal size distribution belongs to the mechanism rather than
        to the phase, so a feed carrying one cannot be applied through
        BasePhase.updatePhase. The vessel routes those states here.
        """
        setattr(self, name, np.asarray(value, dtype=float))

    def get_inlet_contributions(
        self,
        stream_phase,
        vessel_phase,
        amount,
        completed_state,
    ):
        return {}

    def get_outlet_contributions(
        self,
        vessel_phase,
        outlet_phase,
        amount,
        completed_state,
    ):
        return {}

    def get_dilution_contributions(self, net_vol_flow, completed_state):
        """Rate of change of a per-volume state as the vessel volume changes.

        Parameters
        ----------
        net_vol_flow : float
            Rate of change of the vessel volume [m**3/s].
        completed_state : dict
            Solver and derived states keyed by ``StateKey``.

        Returns
        -------
        dict
            State rates keyed by ``StateKey``, in the state's units per
            second. Empty here: only a mechanism whose state is a density per
            unit volume needs the term.
        """
        return {}

    def get_events(self,unit):
        return []

    # -----------------------------------------------------------------
    # Conversion to and from the pre-refactor phase representation.
    #
    # Old PharmaPy kept this state on the phase itself; here it lives on
    # the mechanism. A mechanism that predates the split therefore has to
    # say how to spell its state the old way, and how to read it back.
    # The base returns None for "I do not know how", which the phase turns
    # into an explicit error rather than a silently incomplete conversion --
    # a mechanism written after the split has no obligation to be
    # backwards compatible, but it must not pretend to be.
    # -----------------------------------------------------------------

    def to_legacy_state(self):
        """Constructor kwargs for the equivalent old-stack phase, or None."""
        return None

    @classmethod
    def from_legacy_phase(cls, legacy_phase, owning_phase):
        """Build this mechanism from an old phase, or return None."""
        return None

    @classmethod
    def claims_legacy_phase(cls, legacy_phase):
        """Whether this mechanism is the one that owns that phase's state."""
        return False

    def uncompiled_outputs_reason(self):
        """
        Return why a traced backend cannot compile this mechanism's outputs.

        Returns
        -------
        str or None
            None, the default, when its output states compile. Otherwise
            the reason, which a traced backend's ``output_tangents`` gives
            when it warns that the unit's output states get no
            sensitivities.
        """
        return None


class CrossPhaseTransferMechanism(Mechanism):
    """
    Computes material exchanged between two phases.

    Returns
    -------
    transfer_rate : ndarray
        Species mass transfer rates.

    aux : dict
        Cached information required by get_heat_generation().
    """
    def __init__(self):
        super().__init__()
    def get_solver_state_rates(self,
            source_phase,
            sink_phase,
            connection,
            completed_state,
            time,
        )->TransferResult:

        raise NotImplementedError
    def update_outlet(self, outlet_phase, completed_state, operating_conditions):
        pass
    def update_inlet(self, inlet_phase, completed_state, operating_conditions):
        pass


class MechanismView:

    def __init__(self, mechanism, direction):
        self.mechanism = mechanism
        self.direction = direction

    def __getattr__(self, name):
        mechanism = object.__getattribute__(self, 'mechanism')
        return getattr(mechanism, name)
    def __deepcopy__(self, memo):
        cls = type(self)
        copied = cls.__new__(cls)
        memo[id(self)] = copied

        copied.mechanism = copy.deepcopy(self.mechanism, memo)
        copied.direction = self.direction

        return copied

    def get_solver_state_rates(
            self,
            *args,
            **kwargs,
        ):
        """Return the mechanism's rates if its net rate is on this view's side.

        Parameters
        ----------
        *args, **kwargs
            Passed unchanged to the wrapped mechanism's
            ``get_solver_state_rates``: the source and sink phases, their
            ``connection``, the ``completed_state`` and the ``time`` [s].

        Returns
        -------
        TransferResult
            The wrapped mechanism's result when its ``net_mass_rate`` [kg/s]
            is on this view's side of zero: zero or above for the forward
            (crystallization) view, below zero for the reverse (dissolution)
            view. Otherwise ``zero_out`` of it: no state rates, the same
            ``aux``, and zero net mass and volume rates.

        Notes
        -----
        A ``ReversibleTransferMechanism`` puts both views of one population
        balance on two phase connections, and the vessel adds what each
        returns, so only one view may keep a net rate of exactly zero. The
        forward view keeps it, so the balance is counted once, as the
        original ``method_of_moments`` of ``Crystallizers.py`` evaluates it
        once. Zero is a common state, not only a boundary: nuclei born at
        zero size carry no mass, so a moment or QMOM crystallizer with its
        default ``rad`` = 0, started from zero moments, has a net mass rate
        of exactly zero while it nucleates. When both views kept that
        result, mu_0 grew at twice the nucleation rate.

        A trace cannot ask for the sign of the net rate, so it keeps every
        rate and ``np.where`` sets them to zero where the numeric branch
        would drop them, which adds nothing to the balances. The forward
        view owns a traced net rate of exactly zero too.
        """

        result = self.mechanism.get_solver_state_rates(
            *args,
            **kwargs,
        )

        if np.is_traced(result.net_mass_rate):

            # The same comparisons as the numeric branch below: the forward
            # view owns a net rate of exactly zero.
            if self.direction == "forward":
                against = result.net_mass_rate < 0
            else:
                against = result.net_mass_rate >= 0

            return TransferResult(
                state_rates={key: np.where(against, 0.0, rate)
                             for key, rate in result.state_rates.items()},
                aux=result.aux,
                net_mass_rate=np.where(against, 0.0,
                                       result.net_mass_rate),  # [kg/s]
                net_vol_rate=np.where(against, 0.0,
                                      result.net_vol_rate),  # [m**3/s]
            )

        if self.direction == "forward":
            if result.net_mass_rate < 0:
                return self.zero_out(result)

        else:
            if result.net_mass_rate >= 0:
                return self.zero_out(result)

        return result
    def zero_out(self,result:TransferResult):
        return TransferResult(
            state_rates={},
            aux=result.aux,
            net_mass_rate=0.0,
        )
    def get_heat_generation(self, *args, **kwargs):

        if self.direction == "reverse":
            return getattr(self.mechanism.mechanism_kinetics,'heat_dissol',0.0)

        return self.mechanism.get_heat_generation(
            *args,
            **kwargs,
        )


class ReversibleTransferMechanism:

    def __init__(
        self,
        source_mechanism:CrossPhaseTransferMechanism,
    ):

        self.forward = MechanismView(source_mechanism,"forward")
        self.reverse  = MechanismView(source_mechanism,"reverse")


class DirectTransfer(CrossPhaseTransferMechanism):

    def get_solver_state_rates(
            self,
            source_phase,
            sink_phase,
            kinetics,
            **kwargs):

        return kinetics.get_rate(
            source_phase,
            sink_phase,
            **kwargs
        )
