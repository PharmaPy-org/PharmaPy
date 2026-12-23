"""
Several MultiPhaseVessels integrated as one system.

SimulationExec solves unit operations one after another, each over its whole
time span, and hands the next one the trajectory the last one produced. That
cannot represent a recycle -- the upstream unit would need a trajectory that
does not exist yet -- and a controller on one unit cannot act on a measurement
taken in another. A ConcurrentVessel instead hands all of its members to ONE
integrator as one state vector, so every member advances through each time
step together and each reads the live outlet of the members feeding it.

To an IntegratorBackend it is simply another unit. It offers the methods a
MultiPhaseVessel offers a backend (unit_model, create_solver_init_states,
retrieve_results, the event methods, ...) and follows the same logic behind
them, so every backend integrates it unchanged.

Recycle
-------
A link that feeds a member evaluated earlier closes a loop; it is a tear. The
loop is algebraic only through flow: an outlet's composition and temperature
are its vessel's own state, but a level controller that sets
outlet = inlet + K * (V - V_target) makes each outlet flow depend on the
inlet flow. There are two ways to close it:

``tear_mode='iterate'`` (default)
    The tear is converged inside every right-hand side evaluation, by
    Wegstein-accelerated substitution. Works on every backend, scipy
    included. With no recycle there is nothing to iterate, and a single pass
    in evaluation order is exact.
``tear_mode='algebraic'``
    The tear values become algebraic solver states, and the integrator solves
    for them along with everything else. Needs a backend that handles
    differential-algebraic systems (AssimuloDAEBackend, DiffeqpyBackend).

If iteration fails to converge, the solve restarts with algebraic tears on a
DAE backend -- the configured integrator if it is one, otherwise
``dae_integrator`` -- and ``requires_dae`` is set. With neither available it
stops with a TearConvergenceError that says so.

Control across units
--------------------
Before any balance is evaluated, every member is brought to the state being
evaluated. A member's controller may therefore hold a reference to another
member of the same ConcurrentVessel and read its state -- for instance,
manipulate a feed from a concentration measured downstream. The member still
has exactly one controller; that controller just observes a neighbour. The
results replay runs every member together, so what such a controller saw
during the run is what it sees during the replay.

A link's split is a manipulated variable too. The source member's
controller may set the share of its outlet a link takes, at every
evaluation, by writing it to ``operating_conditions[link.split_key]``, as a
jacket controller writes ``unit.UTILITY_TEMPERATURE``. Without it the link
takes its fixed ``fraction``. The share applied is recorded in
``result.couplings[label]['fraction']``, and what leaves the system follows
it (``product_share_history``).

Solver settings
---------------
The integrator is set up as each member would set it up for itself. Each
member's declared absolute tolerances apply to that member's states
(``solver_absolute_tolerances``), and each member's own ``configure_solver``
runs against a recorder, so that the members' requests for a linear solver
and a step cap are merged into one request for the whole system
(``configure_solver``).

Flowsheets
----------
A ConcurrentVessel can be a single node of a SimulationExec flowsheet, with
its recycles and cross-unit control kept inside it. It is fed through one
inlet of its ``entry`` member, and it discharges what its ``exit`` member's
outlet does not send round a link (``product_fraction``). It receives in the
entry member's operating mode (``inlet_oper_mode``) and discharges in the
exit member's (``oper_mode``, ``is_continuous``), so Connections routes a
feed by the first and a discharge by the second. SimulationExec reads it as
it reads a MultiPhaseVessel: ``states_di`` lists the combined solver states
and ``flatten_states`` returns the result. A steady-state event from
``steady_state_di`` is not supported and is refused rather than ignored.
Raw-material accounting (``GetRawMaterials``, ``GetOPEX``) leaves the node
out, as it leaves out a MultiPhaseVessel node: its members' raw feeds and
initial charges are not charged, while ``GetStreamTable`` lists its outlet.

Example
-------
A reactor pair with half of the second reactor's outlet recycled::

    cv = ConcurrentVessel(
        {'R01': reactor_1, 'R02': reactor_2},
        links=[StreamLink('R01', 'R02'),
               StreamLink('R02', 'R01', fraction=0.5)],
        integrator=AssimuloBackend())

    cv.solve_unit(runtime=3600)
    cv.R02.result.mole_conc_liquid0
"""

import copy
import warnings
from contextlib import contextmanager

from PharmaPy import xp as np
from PharmaPy.DataClasses import OperatingKey, StateCollection, StateVariable
from PharmaPy.Errors import (PharmaPyNonImplementedError,
                             PharmaPySpecificationError, PharmaPyTypeError,
                             PharmaPyValueError)
from PharmaPy.IntegratorBackends import default_integrator
from PharmaPy.Mechanisms import QMOMPopulationBalance
from PharmaPy.MultiPhaseVessel import MultiPhaseVessel


# Relative tolerance on each tear field when a recycle is iterated inside the
# right-hand side [-]. A design choice: four orders of magnitude below the
# square root of machine epsilon (1.5e-8), the relative step of an
# integrator's finite-difference Jacobian, so that iteration error cannot
# masquerade as a derivative, and six below the 1e-6 default relative
# tolerance of the CVode and SciPy backends, so that it never reaches the
# integrator's error test. Near round-off itself (4500 ulp of 1).
DEFAULT_TEAR_TOL = 1e-12  # [-]

# Sweeps allowed per evaluation before iteration is declared failed [-].
# A design choice: enough for plain substitution, with no acceleration at
# all, to converge a loop gain of 0.5 (half of an outlet recycled) from a
# relative error of 1 to DEFAULT_TEAR_TOL, which takes
# log(1e-12) / log(0.5) = 40 sweeps. Wegstein acceleration usually needs a
# handful.
DEFAULT_MAX_TEAR_SWEEPS = 50  # [-]

# Bounds on the Wegstein factor q of x_new = q * x + (1 - q) * g(x), where
# q = s / (s - 1) for the secant slope s of the loop (Wegstein, 1958,
# Commun. ACM 1(6):9-13). q <= 0 only accelerates: a loop that converges
# monotonically (0 < s < 1) has q < 0, and q = 0 is plain substitution. The
# lower bound sets the strongest loop gain that is still accelerated fully:
# s = 0.99 needs q = -99, so -100 covers loop gains up to about 0.99. An
# oscillating loop (s < 0, q between 0 and 1) is clipped to plain
# substitution, which converges it anyway while |s| < 1.
WEGSTEIN_Q_MIN = -100.0  # [-]
WEGSTEIN_Q_MAX = 0.0  # [-]

# Change in a tear value, relative to the field's magnitude, below which its
# secant slope is not used [-]. About the square root of machine epsilon,
# the usual floor below which a difference quotient loses more digits to
# round-off than it keeps (Nocedal and Wright, Numerical Optimization, 2nd
# ed., 2006, sec. 8.1); accelerating such a slope would amplify noise.
SECANT_MIN_STEP = 1e-8  # [-]

# Distance of a secant slope from 1 below which no Wegstein factor is formed
# [-]. There |q| = |s / (s - 1)| exceeds 1e12, a ratio of round-off far
# beyond WEGSTEIN_Q_MIN, so the step falls back to plain substitution (q = 0)
# instead of dividing by it.
UNIT_SLOPE_GUARD = 1e-12  # [-]

# Round-off allowed in the sum of the shares of one outlet that links take
# [-]: when they add up to more than all of it, and when what they leave is
# taken for a product (ConcurrentVessel.exit). A few thousand ulp of 1, far
# more than the sum of a handful of fractions can accumulate, far less than
# any real excess or product share.
FRACTION_SUM_TOL = 1e-12  # [-]

# Members whose elapsed times differ by less than this share of the time
# scale, 1 s or the elapsed time itself, whichever is larger, start together
# [-]. A design choice: round-off in times carried through separate solves
# is seven orders of magnitude smaller, and a real offset, a member solved on
# its own for even a millisecond of an hour-long run (3e-7 of it), is far
# larger. The SciPy backend measures progress against the same share of its
# time span.
START_TIME_RTOL = 1e-9  # [-]


class TearConvergenceError(RuntimeError):
    """A recycle could not be converged by iterating inside the RHS."""


class StreamLink:
    """
    One stream from a member's outlet into another member's inlet.

    Parameters
    ----------
    source, sink : str
        Member names. The source must be a continuous unit, since only a
        continuous unit discharges a stream while it runs.
    fraction : float, optional
        Share of the source's outlet flow sent along this link, in [0, 1]
        [-]. Whatever share no link takes leaves the ConcurrentVessel: it is
        the product if the source is the exit member, and a purge otherwise.
        Default 1.0, the whole outlet. The source's controller may override
        it as the system runs (``split_key``); 0 is a split that stays shut
        until the controller opens it.
    inlet : int, optional
        The sink's inlet connection this link feeds. The default, None, adds
        a new connection built from the source's outlet stream and leaves
        every configured feed in place. An index replaces that connection --
        a placeholder feed, for instance.
    name : str, optional
        Label for the link. Defaults to 'source->sink'.

    Notes
    -----
    ``ConcurrentVessel.add_link`` validates the link and fills in
    ``coupling`` (the sink's ``CoupledInlet``), ``inlet_index`` (the inlet
    connection it feeds) and ``is_tear`` (whether it closes a loop in the
    evaluation order, set by ``compile_structure``).
    """

    def __init__(self, source, sink, fraction=1.0, inlet=None, name=None):
        """
        Describe a link; see the class docstring for the parameters.

        Parameters
        ----------
        source, sink : str
            Member names.
        fraction : float, optional
            Share of the source's outlet flow sent along this link [-].
        inlet : int, optional
            Inlet connection of the sink to replace, or None to add one.
        name : str, optional
            Label for the link.
        """

        self.source = source
        self.sink = sink
        self.fraction = float(fraction)  # [-]
        self.inlet = inlet
        self.name = name

        # Filled in by ConcurrentVessel.
        self.coupling = None
        self.inlet_index = None
        self.is_tear = False

    @property
    def label(self):
        """
        Return the link's label.

        Returns
        -------
        str
            ``name`` if one was given, otherwise ``'source->sink'``.
        """
        if self.name is not None:
            return self.name

        return f"{self.source}->{self.sink}"

    @staticmethod
    def split_key_for(label):
        """
        Return the operating condition that sets the split of a link.

        Parameters
        ----------
        label : str
            The link's ``label``.

        Returns
        -------
        OperatingKey
            ``OperatingKey('fraction', component=label, port='link')``.
        """
        return OperatingKey("fraction", component=label, port="link")

    @property
    def split_key(self):
        """
        Return the operating condition that overrides ``fraction``.

        Returns
        -------
        OperatingKey
            ``split_key_for(label)``. The source member's controller sets
            this link's share of the outlet [-] by writing it to
            ``operating_conditions[split_key]``.

        Notes
        -----
        The key belongs to no connection, so the source's own stream
        resolution never reads it; the coupling reads it from the source's
        last evaluation. The share is clipped to [0, 1]. A controller that
        splits one outlet over several links keeps their sum at or below 1.
        """
        return self.split_key_for(self.label)

    def __repr__(self):
        """
        Return a one-line description of the link.

        Returns
        -------
        str
            Source, sink, the fraction when it is not the whole outlet, and
            whether the link is a tear.
        """
        share = "" if self.fraction == 1.0 else f", fraction={self.fraction:g}"
        tear = ", tear" if self.is_tear else ""

        return f"StreamLink({self.source!r} -> {self.sink!r}{share}{tear})"


class CoupledInlet:
    """
    A live inlet: another member's outlet, plugged in as a DynamicInlet.

    MultiPhaseVessel._inlet_values_at already asks a stream's DynamicInlet
    for the inlet values at each evaluation, so a coupling needs no change to
    how a vessel resolves its inlets. It serves, in order of precedence:

    frozen
        Pinned while the coordinator evaluates outputs, events or final
        conditions, so every member sees exactly the values the right-hand
        side used, whatever else is re-resolved meanwhile.
    override
        The tear value of a link that closes a recycle: the guess being
        iterated, or the algebraic state the integrator carries.
    live
        The source's outlet_values(), valid once the source has been
        evaluated at the current point.

    Whatever the source, every value is served clipped at zero: a stream
    carries no negative amounts. That matters more here than between
    sequential units, because the integrator's finite-difference Jacobian
    perturbs one member's state and the perturbation now reaches the next
    member within the same evaluation. A trace species perturbed slightly
    below zero in the source would otherwise arrive as a negative inflow,
    and the receiving vessel's positivity limiter -- one factor per phase,
    set by its scarcest species -- would shut that whole phase's outlet over
    1e-22 kg of a species it barely holds, making the right-hand side jump.
    The price is round-off-sized: while a source inventory is negative, the
    source discharges that negative amount and the sink receives none.

    Values are served in the source's outlet vocabulary
    (``MultiPhaseVessel._outlet_fields``): ``'mole_conc'`` [kmol/m**3], a
    population state per m**3 of slurry (a number density
    [#/(um m**3 slurry)] or moments [um**k/m**3 slurry]), ``'temp'`` [K] and
    ``'vol_flow'`` [m**3/s].
    """

    # The values depend on the source's state, not on the time alone, so a
    # trace records them with the rest of the model
    # (MultiPhaseVessel._inlet_values_traced).
    follows_state = True

    def __init__(self, source, fraction=1.0, split_key=None):
        """
        Couple an inlet to a source vessel's outlet.

        Parameters
        ----------
        source : MultiPhaseVessel
            The vessel whose outlet feeds the inlet.
        fraction : float, optional
            Share of the source's outlet flow the inlet receives [-].
            Default 1.0.
        split_key : OperatingKey, optional
            The operating condition through which the source's controller
            may override ``fraction`` (``StreamLink.split_key``). None, the
            default, keeps ``fraction`` throughout.
        """

        self.source = source
        self.fraction = float(fraction)  # [-]
        self.split_key = split_key

        self.override = None
        self.frozen = None
        self.last_served = None

        # BaseStream's DynamicInlet setter writes these.
        self.controllable = ()
        self.parent_instance = None

    def share(self):
        """
        Return the share of the source's outlet this inlet takes.

        Returns
        -------
        float or traced array
            What the source's controller set through ``split_key`` at the
            source's last evaluation, clipped to [0, 1] [-]; ``fraction``
            when it set nothing, or before the source has been evaluated. A
            traced share is clipped with ``np.maximum`` and ``np.minimum``.

        Notes
        -----
        The share is read, never stored: the results replay asks for it
        again at each output point, so nothing evaluated under a trace is
        kept on the inlet.
        """
        point = getattr(self.source, '_last_evaluation', None) or {}
        conditions = point.get('operating_conditions') or {}

        if self.split_key is None or self.split_key not in conditions:
            return self.fraction

        share = conditions[self.split_key]  # [-]

        if np.is_traced(share):
            return np.minimum(np.maximum(share, 0.0), 1.0)

        return min(max(float(share), 0.0), 1.0)

    def live_values(self):
        """
        Return the source's outlet at its last evaluated point.

        Returns
        -------
        dict
            ``{field: value}`` as the source's ``outlet_values`` reports it,
            with ``'vol_flow'`` [m**3/s] scaled by ``share()`` and every
            value clipped at zero (``physical``).

        Raises
        ------
        RuntimeError
            If the inlet was copied without its source, or the source has
            not been evaluated since it was built, reset or last solved
            (from ``MultiPhaseVessel.outlet_values``).
        """
        if self.source is None:
            raise RuntimeError(
                "This coupled inlet was copied without the vessel that feeds "
                "it, so it has no live outlet to read. Solve the vessel "
                "through its ConcurrentVessel."
            )

        values = self.source.outlet_values()

        if 'vol_flow' in values:
            values['vol_flow'] = values['vol_flow'] * self.share()  # [m**3/s]

        return self.physical(values)

    @staticmethod
    def physical(values):
        """
        Return the values with anything negative raised to zero.

        Parameters
        ----------
        values : dict
            ``{field: value}``, each a float, a numpy.ndarray or a traced
            array in the field's own units.

        Returns
        -------
        dict
            The same fields, in the same units: arrays, and any traced
            value, clipped elementwise, scalars as floats.
        """

        return {
            name: (np.maximum(value, 0.0)
                   if np.is_traced(value) or isinstance(value, np.ndarray)
                   else max(float(value), 0.0))
            for name, value in values.items()
        }

    def evaluate_inputs(self, time):
        """
        Return the inlet values at the current point, as a DynamicInlet does.

        Parameters
        ----------
        time : float
            Time [s]. Unused: the values come from the point the coordinator
            is evaluating, frozen, overridden or live (see the class
            docstring), not from a trajectory.

        Returns
        -------
        dict
            ``{field: value}`` in the source's outlet vocabulary and units,
            copied so that a mechanism keeping an array cannot alias the
            values recorded in ``last_served``.

        Raises
        ------
        RuntimeError
            From ``live_values``, when neither a frozen nor an override value
            is set and the source has no evaluated point.
        """

        if self.frozen is not None:
            values = self.frozen
        elif self.override is not None:
            # An algebraic tear state may sit below zero between Newton
            # iterations; what arrives is still a physical stream.
            values = self.physical(self.override)
        else:
            values = self.live_values()

        self.last_served = values

        # Copies, because a mechanism may keep the array it is handed.
        return {
            name: value.copy() if isinstance(value, np.ndarray) else value
            for name, value in values.items()
        }

    def __deepcopy__(self, memo):
        """
        Copy the inlet, following its source only into a joint copy.

        Parameters
        ----------
        memo : dict
            ``copy.deepcopy`` memo.

        Returns
        -------
        CoupledInlet
            A copy whose ``source`` is the copy of the source already in
            ``memo``, or None when the source is not being copied with it.
        """
        copied = CoupledInlet.__new__(CoupledInlet)
        memo[id(self)] = copied

        for name, value in self.__dict__.items():

            if name == 'source':
                # Follow the source only into a joint copy that already holds
                # it (a ConcurrentVessel replay). Copying it alone would drag
                # a whole second vessel along, integrator included, for an
                # inlet that could not serve live values from it anyway.
                copied.source = memo.get(id(value))
            else:
                copied.__dict__[name] = copy.deepcopy(value, memo)

        return copied


class ConcurrentResult:
    """
    The results of a ConcurrentVessel solve.

    Each member's DynamicResult is reachable by name (``result.R01``, or
    ``result.members['R01']``) and is also left on the member itself, just
    as a standalone solve would leave it. ``couplings`` records what every
    linked inlet received, keyed by link label, on the shared time vector,
    and the share of its source's outlet each link took (``'fraction'``).
    """

    def __init__(self, time, members, couplings):
        """
        Collect the members' results.

        Parameters
        ----------
        time : array-like
            Shared output times [s], shape ``(num_times,)``.
        members : dict
            ``{member name: DynamicResult}``.
        couplings : dict
            ``{link label: {field: numpy.ndarray}}``: what each linked inlet
            received, each field over ``time`` in the source's outlet units
            (``'vol_flow'`` [m**3/s], ``'temp'`` [K], ``'mole_conc'``
            [kmol/m**3], a population per m**3 of slurry), shape
            ``(num_times,)`` or ``(num_times, dim)``, and ``'fraction'``,
            the share of the source's outlet the link took [-].
        """

        self.time = np.asarray(time)  # [s]
        self.members = dict(members)
        self.couplings = couplings

        for name, result in self.members.items():
            if name not in ('time', 'members', 'couplings'):
                setattr(self, name, result)

    def __repr__(self):
        """
        List the fields of each member's result and the recorded couplings.

        Returns
        -------
        str
            A multi-line summary.
        """
        title = 'PharmaPy concurrent result'
        lines = [title, '-' * len(title), '']

        for name, result in self.members.items():
            fields = sorted(
                key for key in vars(result)
                if key not in ('di_states', 'di_fstates', 'time')
            )
            lines.append(f"result.{name}: {', '.join(fields)}")

        if self.couplings:
            lines.append('')
            lines.append('result.couplings: ' + ', '.join(self.couplings))

        lines.append('')
        lines.append('Time vector can be accessed as result.time')

        return '\n'.join(lines)


class _SolverRequestRecorder:
    """
    Stands in for a member's integrator while its ``configure_solver`` runs.

    A member asks its integrator for what its own dynamics need, as a
    crystallizer asks for a dense linear solver and a step cap. Inside a
    ConcurrentVessel the member is not integrated by its own backend, so the
    requests are recorded here and merged by ``ConcurrentVessel`` into one
    request for the whole system. Any other call is accepted and ignored.

    Attributes
    ----------
    linear_solver : str or None
        Last neutral linear-solver name requested (``'dense'``,
        ``'krylov'``, ``'sparse'``), or None.
    max_step : float or None
        Last step cap requested [s], or None.
    """

    def __init__(self):
        """Start with no request recorded."""
        self.linear_solver = None
        self.max_step = None  # [s]

    def set_linear_solver(self, kind):
        """
        Record a linear-solver request.

        Parameters
        ----------
        kind : str
            Neutral linear-solver name, as ``IntegratorBackend`` takes it.
        """
        self.linear_solver = kind

    def request_max_step(self, max_step):
        """
        Record a step-cap request.

        Parameters
        ----------
        max_step : float
            Longest integrator step [s].
        """
        self.max_step = float(max_step)  # [s]

    def __getattr__(self, name):
        """
        Accept any other public call and ignore it.

        Parameters
        ----------
        name : str
            Attribute looked up.

        Returns
        -------
        callable
            A function that takes any arguments and returns None.

        Raises
        ------
        AttributeError
            For a private or special name, so that protocols such as
            copying are not answered by the no-op.
        """
        if name.startswith('_'):
            raise AttributeError(name)

        return self._ignore

    @staticmethod
    def _ignore(*args, **kwargs):
        """
        Do nothing.

        Parameters
        ----------
        *args, **kwargs
            Anything.

        Returns
        -------
        None
        """
        return None


class ConcurrentVessel:
    """
    Several MultiPhaseVessels solved as one system. See the module docstring.

    Parameters
    ----------
    members : dict
        {name: vessel}. Names must be valid identifiers; each member is also
        reachable as an attribute (``cv.R01``). Configure every member's own
        feeds before building the ConcurrentVessel: replacing a member's
        inlets afterwards disconnects its links.
    links : sequence of StreamLink, optional
        The streams between members. A tuple (source, sink) or
        (source, sink, fraction) is accepted in place of a StreamLink.
    integrator : IntegratorBackend, optional
        Integrates the whole system. Defaults to
        ``PharmaPy.IntegratorBackends.default_integrator()``: CVode when
        Assimulo is installed, otherwise SciPy LSODA, as a MultiPhaseVessel
        built without one gets. The members' own integrators are not used.
    tear_mode : {'iterate', 'algebraic'}, optional
        How recycles are closed. Default 'iterate'.
    order : sequence of str, optional
        Evaluation order. By default the members are visited depth-first in
        the order given, which evaluates an acyclic system upstream first and
        tears each loop on the link that returns to an earlier member.
    entry, entry_inlet : str and int, optional
        The member, and its inlet connection, that a flowsheet feed arrives
        through. Default: the first member, at its first inlet that no link
        feeds (a new one if there is none).
    exit : str, optional
        The member whose outlet a flowsheet receives. Default: the last
        member in evaluation order whose outlet is not sent entirely round a
        link.
    dae_integrator : IntegratorBackend, optional
        A DAE backend to fall back to if iteration fails and the configured
        integrator only solves ODEs.
    tear_tol : float, optional
        Relative tolerance on each tear field in iterate mode [-]. Default
        ``DEFAULT_TEAR_TOL``.
    max_tear_sweeps : int, optional
        Sweeps allowed per evaluation before iteration is declared failed.
        Default ``DEFAULT_MAX_TEAR_SWEEPS``.
    wegstein_bounds : (float, float), optional
        Bounds on the Wegstein acceleration factor [-]. The lower bound sets
        how strong a recycle can be accelerated: a loop gain r needs
        q = r / (r - 1), so the default ``WEGSTEIN_Q_MIN`` = -100 covers r up
        to about 0.99.
    sync_members : bool, optional
        Bring every member to the evaluated state before any balance runs,
        so a controller can read another member. Default True; turning it off
        saves one phase update per member per evaluation when no member
        looks at another.

    Raises
    ------
    PharmaPyTypeError
        If ``members`` is not a non-empty dict, or a member is not a
        MultiPhaseVessel.
    PharmaPyValueError
        If a member name is not an identifier or collides with an attribute,
        a vessel is listed twice, or ``tear_mode``, ``max_tear_sweeps`` or
        ``wegstein_bounds`` is invalid.
    PharmaPySpecificationError
        If a member's class overrides ``MultiPhaseVessel.solve_unit`` or
        ``retrieve_results``: the ConcurrentVessel integrates its members
        and assembles their results itself, so an override would be skipped.
    KeyError
        If ``entry`` or ``exit`` is not a member.
    KeyError, IndexError, PharmaPyNonImplementedError
        From ``add_link``, for an invalid link.

    Notes
    -----
    The solver state vector is the members' own vectors laid end to end in
    evaluation order, each in its own states' units, followed in algebraic
    tear mode by the scaled tear values [-].

    As a flowsheet node it offers what SimulationExec and Connections read
    off a unit, from its entry member on the receiving side (``Inlet``,
    ``Phases``, ``inlet_oper_mode``, ``names_states_in``) and from its exit
    member on the discharging side (``Outlet``, ``outputs``, ``oper_mode``,
    ``is_continuous``, ``names_states_out``); see the module docstring.
    """

    TEAR_MODES = ('iterate', 'algebraic')

    # Connections.PassPhases sets this on a semibatch destination charged
    # with an upstream unit's holdup, as on any refactored vessel.
    material_from_upstream = False

    # The MultiPhaseVessel methods a ConcurrentVessel does not call on its
    # members: it integrates them itself and assembles their results with
    # the steps retrieve_results takes. A member that overrides one of them
    # would lose whatever the override adds.
    BYPASSED_MEMBER_METHODS = ('solve_unit', 'retrieve_results')

    def __init__(self, members, links=(), integrator=None,
                 tear_mode='iterate', order=None, entry=None,
                 entry_inlet=None, exit=None, dae_integrator=None,
                 tear_tol=DEFAULT_TEAR_TOL,
                 max_tear_sweeps=DEFAULT_MAX_TEAR_SWEEPS,
                 wegstein_bounds=(WEGSTEIN_Q_MIN, WEGSTEIN_Q_MAX),
                 sync_members=True):
        """
        Build the system; see the class docstring for the parameters.

        Parameters
        ----------
        members : dict
            ``{name: MultiPhaseVessel}``.
        links : sequence of StreamLink or tuple, optional
            The streams between members.
        integrator : IntegratorBackend, optional
            Backend for the whole system.
        tear_mode : {'iterate', 'algebraic'}, optional
            How recycles are closed.
        order : sequence of str, optional
            Evaluation order.
        entry : str, optional
            Member a flowsheet feed arrives through.
        entry_inlet : int, optional
            Inlet connection of the entry member that feed replaces.
        exit : str, optional
            Member whose outlet a flowsheet receives.
        dae_integrator : IntegratorBackend, optional
            DAE fallback backend.
        tear_tol : float, optional
            Relative tear tolerance [-].
        max_tear_sweeps : int, optional
            Sweeps allowed per evaluation.
        wegstein_bounds : (float, float), optional
            Bounds on the Wegstein factor [-].
        sync_members : bool, optional
            Sync every member before any balance runs.

        Raises
        ------
        PharmaPyTypeError, PharmaPyValueError, PharmaPySpecificationError
            See the class docstring.
        KeyError
            If ``entry`` or ``exit`` is not a member.
        """

        if not isinstance(members, dict) or not members:
            raise PharmaPyTypeError(
                "members must be a non-empty dict of {name: vessel}.")

        owners = {}

        for name, member in members.items():

            if not isinstance(name, str) or not name.isidentifier():
                raise PharmaPyValueError(
                    f"Member name {name!r} is not a valid identifier. Members "
                    "are reachable as attributes, so name them like "
                    "flowsheet units ('R01', 'CR01').")

            if not isinstance(member, MultiPhaseVessel):
                raise PharmaPyTypeError(
                    f"Member {name!r} is a {type(member).__name__}. Only "
                    "units built on MultiPhaseVessel can be integrated "
                    "concurrently; keep older unit operations in the "
                    "sequential part of the flowsheet.")

            self._refuse_bypassed_overrides(name, member)

            if id(member) in owners:
                raise PharmaPyValueError(
                    f"Members {owners[id(member)]!r} and {name!r} are the "
                    "same vessel object. Each member must be its own vessel.")

            owners[id(member)] = name

        if tear_mode not in self.TEAR_MODES:
            raise PharmaPyValueError(
                f"tear_mode must be one of {self.TEAR_MODES}, got "
                f"{tear_mode!r}.")

        if int(max_tear_sweeps) < 1:
            raise PharmaPyValueError("max_tear_sweeps must be at least 1.")

        if wegstein_bounds[0] > wegstein_bounds[1]:
            raise PharmaPyValueError(
                f"wegstein_bounds must be (low, high), got {wegstein_bounds}.")

        self.members = dict(members)

        for role, name in (('entry', entry), ('exit', exit)):
            if name is not None and name not in self.members:
                raise KeyError(
                    f"{role} {name!r} is not a member. Members are "
                    f"{list(self.members)}.")

        self.integrator = (default_integrator() if integrator is None
                           else integrator)
        self.dae_integrator = dae_integrator

        self.tear_mode = tear_mode

        # What the solves actually use. Starts as tear_mode and becomes
        # 'algebraic' for good if iteration ever fails.
        self.active_tear_mode = tear_mode

        # True when this system has to be integrated as a DAE. tear_fallback
        # records why, when it is because iteration failed.
        self.requires_dae = False
        self.tear_fallback = None

        self.tear_tol = float(tear_tol)  # [-]
        self.max_tear_sweeps = int(max_tear_sweeps)
        self.wegstein_bounds = tuple(
            float(bound) for bound in wegstein_bounds)  # [-]
        self.sync_members = bool(sync_members)

        self._requested_order = None if order is None else list(order)
        self._entry = entry
        self._entry_inlet = entry_inlet
        self._exit = exit

        # Where SimulationExec's steady_state_di puts its steady-state event.
        # The system locates its members' events only, so solve_unit refuses
        # anything put here.
        self.state_event_list = []

        # Runtime state, laid out by compile_structure.
        self.result = None
        self.derivatives = None
        self.solver_state_collection = None
        self.order = None
        self.tears = []
        self.tear_statistics = {'evaluations': 0, 'sweeps': 0,
                                'max_sweeps': 0}

        self._member_slices = {}
        self._loop_start = 0
        self._tear_layouts = {}
        self._tear_slices = {}
        self._tear_blocks = {}
        self._tear_scales = None
        self._tear_residuals = {}
        self._tear_failure = None
        self._rate_buffer = None
        self._compiled_events = None
        self._event_owners = ()
        self._event_cache_key = None
        self._event_cache_values = None
        self._eval_key = None
        self._resume = None

        self.links = []

        for link in links:
            self.add_link(link)

        for name in self.members:
            if name in self.__dict__ or hasattr(type(self), name):
                raise PharmaPyValueError(
                    f"Member name {name!r} collides with a ConcurrentVessel "
                    "attribute. Choose another name.")

    # =================================================================
    # Construction
    # =================================================================

    def _refuse_bypassed_overrides(self, name, member):
        """
        Refuse a member whose class overrides a method this class bypasses.

        Parameters
        ----------
        name : str
            Member name, for the message.
        member : MultiPhaseVessel
            The member.

        Raises
        ------
        PharmaPySpecificationError
            If ``type(member)`` overrides any of
            ``BYPASSED_MEMBER_METHODS``. The ConcurrentVessel integrates the
            member and builds its result itself, so what the override adds
            (a guard before solving, a post-processing step) would be
            skipped silently.
        """

        for method in self.BYPASSED_MEMBER_METHODS:

            if getattr(type(member), method) is getattr(MultiPhaseVessel,
                                                        method):
                continue

            raise PharmaPySpecificationError(
                f"Member {name!r} is a {type(member).__name__}, which "
                f"overrides MultiPhaseVessel.{method}. A ConcurrentVessel "
                "integrates its members and assembles their results itself, "
                f"without calling {method}, so what the override adds would "
                "be skipped silently. Solve this unit on its own instead.")

    def add_link(self, link):
        """
        Connect two members.

        Parameters
        ----------
        link : StreamLink or tuple
            The link, or ``(source, sink)`` / ``(source, sink, fraction)``.

        Returns
        -------
        StreamLink
            The link, with ``coupling`` and ``inlet_index`` filled in.

        Raises
        ------
        KeyError
            If the source or the sink is not a member.
        PharmaPyValueError
            If a member would feed itself, the label is taken, the fraction
            is outside (0, 1], or the sink inlet is already fed by a link.
        PharmaPyTypeError
            If the source is not a continuous unit with an outlet, or the
            sink is a batch unit.
        PharmaPyNonImplementedError
            If the link would carry a QMOM population
            (``QMOMPopulationBalance``) out of the source or into the sink,
            which has never been exercised over a link.
        IndexError
            If ``link.inlet`` is not an inlet connection of the sink.

        Notes
        -----
        The sink receives a copy of the source's outlet stream, as
        Connections hands a downstream unit a copy of the upstream Outlet,
        with a ``CoupledInlet`` as the DynamicInlet of each of its phases.
        """

        if not isinstance(link, StreamLink):
            link = StreamLink(*link)

        for role in ('source', 'sink'):
            name = getattr(link, role)
            if name not in self.members:
                raise KeyError(
                    f"Link {role} {name!r} is not a member. Members are "
                    f"{list(self.members)}.")

        if link.source == link.sink:
            raise PharmaPyValueError(
                f"{link.source} cannot feed itself: a well-mixed vessel's "
                "outlet returned to its own inlet changes nothing.")

        if any(other.label == link.label for other in self.links):
            raise PharmaPyValueError(
                f"A link labelled {link.label!r} already exists; give one of "
                "them a name.")

        # 0 is allowed: a shut split that the source's controller opens.
        if not 0.0 <= link.fraction <= 1.0:
            raise PharmaPyValueError(
                f"Link {link.label} fraction must be in [0, 1], got "
                f"{link.fraction}.")

        source = self.members[link.source]
        sink = self.members[link.sink]

        if source.oper_mode != 'Continuous' or not source.outlet_connections:
            raise PharmaPyTypeError(
                f"{link.source} is a {source.oper_mode or 'non-continuous'} "
                f"{type(source).__name__} with no outlet stream, so it cannot "
                f"feed {link.sink} while both run. Only a continuous unit "
                "discharges a stream.")

        if sink.oper_mode == 'Batch':
            raise PharmaPyTypeError(
                f"{link.sink} is a batch unit and cannot be fed directly from "
                f"{link.source}: a flow has to be accumulated into a charge "
                "first. Put a holding vessel between them.")

        self._refuse_qmom_population(link, source, sink)

        # The sink receives a copy of the source's outlet stream, as
        # Connections hands a downstream unit a copy of the upstream Outlet.
        stream = copy.deepcopy(source.outlet_connections[0].stream)
        connection = sink.make_stream_connection(stream)

        coupling = CoupledInlet(source, link.fraction, link.split_key)

        for phase in connection.stream:
            phase.DynamicInlet = coupling

        connections = list(sink.inlet_connections)

        if link.inlet is None:
            connections.append(connection)
            link.inlet_index = len(connections) - 1
        else:
            if not 0 <= link.inlet < len(connections):
                raise IndexError(
                    f"{link.sink} has {len(connections)} inlet connection(s); "
                    f"link {link.label} cannot replace index {link.inlet}.")

            if link.inlet in self._coupled_inlet_indices(link.sink):
                raise PharmaPyValueError(
                    f"{link.sink} inlet {link.inlet} is already fed by "
                    "another link.")

            connections[link.inlet] = connection
            link.inlet_index = link.inlet

        sink.inlet_connections = connections

        link.coupling = coupling
        self.links.append(link)

        self.solver_state_collection = None
        self._eval_key = None

        return link

    @staticmethod
    def _qmom_mechanisms(vessel):
        """
        Return the QMOM population balances on a vessel's solid phases.

        Parameters
        ----------
        vessel : MultiPhaseVessel
            A member.

        Returns
        -------
        list of QMOMPopulationBalance
            In phase order; empty for a vessel without one.
        """

        return [
            mechanism
            for phase in vessel.Phases.Phases
            if phase.phase_family == 'solid'
            for mechanism in getattr(phase, 'mechanisms', None) or ()
            if isinstance(mechanism, QMOMPopulationBalance)
        ]

    def _refuse_qmom_population(self, link, source, sink):
        """
        Refuse a link that would carry a QMOM population.

        Parameters
        ----------
        link : StreamLink
            The link being added.
        source, sink : MultiPhaseVessel
            Its source and sink members.

        Raises
        ------
        PharmaPyNonImplementedError
            If the source publishes a population state
            (``_population_state_names``) and either member carries it with
            a ``QMOMPopulationBalance``. Moments and FVM populations are
            exercised over links; QMOM has not been, so a link that would
            move one is refused rather than trusted. A link that carries
            only liquid into a QMOM crystallizer passes, as any liquid feed
            does.
        """

        if not source._population_state_names():
            return

        for member_name, vessel, direction in (
                (link.source, source, 'out of'), (link.sink, sink, 'into')):

            qmom = self._qmom_mechanisms(vessel)

            if not qmom:
                continue

            raise PharmaPyNonImplementedError(
                f"Link {link.label} would carry a crystal population "
                f"{direction} {member_name}, which carries its crystals with "
                f"{type(qmom[0]).__name__}. A QMOM population has not been "
                "tested over a ConcurrentVessel link; use "
                "MomentsPopulationBalance or OneDFVMMechanism for crystals "
                "that cross a link.")

    def _coupled_inlet_indices(self, member_name):
        """
        Return the inlet connections of a member that links feed.

        Parameters
        ----------
        member_name : str
            Member name.

        Returns
        -------
        set of int
            Inlet connection indices.
        """
        return {link.inlet_index for link in self.links
                if link.sink == member_name}

    def _check_links(self):
        """
        Refuse a layout the links no longer describe.

        Raises
        ------
        RuntimeError
            If a sink's inlet connections were replaced after it was linked,
            so a link no longer reaches it.
        PharmaPyValueError
            If the links from one source take more than all of its outlet,
            beyond ``FRACTION_SUM_TOL``.
        """

        for link in self.links:

            sink = self.members[link.sink]
            connections = sink.inlet_connections

            attached = (
                link.inlet_index < len(connections)
                and any(getattr(phase, 'DynamicInlet', None) is link.coupling
                        for phase in connections[link.inlet_index].stream)
            )

            if not attached:
                raise RuntimeError(
                    f"{link.sink}'s inlet connections were replaced after it "
                    f"was linked to {link.source}, so link {link.label} no "
                    "longer reaches it. Configure each member's own feeds "
                    "before building the ConcurrentVessel.")

        for name in self.members:
            sent = 1.0 - self.product_fraction_of(name)  # [-]

            if sent > 1.0 + FRACTION_SUM_TOL:
                raise PharmaPyValueError(
                    f"Links take {sent:.6g} of {name}'s outlet; at most all "
                    "of it can be sent on.")

    def product_fraction_of(self, member_name):
        """
        Return the share of a member's outlet that no link takes.

        Parameters
        ----------
        member_name : str
            Member name.

        Returns
        -------
        float
            ``1 - sum(link.fraction)`` over the links it is the source of
            [-]: what leaves the system from this member's outlet.
        """

        return 1.0 - sum(link.fraction for link in self.links
                         if link.source == member_name)

    def product_share_history(self, member_name=None):
        """
        Return the share of a member's outlet that no link took, over time.

        Parameters
        ----------
        member_name : str, optional
            Member name. Defaults to the exit member (``_exit_name``).

        Returns
        -------
        float or numpy.ndarray
            Before a solve, ``product_fraction_of(member_name)`` [-]. After
            one, ``1 - sum`` of the shares its outlet links applied, as
            recorded in ``result.couplings[label]['fraction']``, over
            ``result.time``, shape ``(num_times,)``, floored at 0 [-]. A
            split set by the source's controller is accounted for.

        Raises
        ------
        PharmaPyValueError
            From ``_exit_name``, if no member is named and there is no exit
            member.
        """

        if member_name is None:
            member_name = self._exit_name()

        if self.result is None:
            return self.product_fraction_of(member_name)

        num_times = len(self.result.time)

        # Summed as product_fraction_of sums the fixed fractions, so an
        # uncontrolled split gives the same number.
        taken = sum(
            np.ravel(self.result.couplings[link.label]['fraction'])
            if 'fraction' in self.result.couplings.get(link.label, {})
            else np.full(num_times, link.fraction)
            for link in self.links if link.source == member_name)  # [-]

        # A member no link leaves keeps its whole outlet at every point.
        return np.maximum(np.broadcast_to(1.0 - taken, (num_times,)), 0.0)

    # =================================================================
    # Structure
    # =================================================================

    def _evaluation_order(self):
        """
        Return the order in which members are evaluated.

        Returns
        -------
        list of str
            The requested ``order``, if one was given. Otherwise the reverse
            postorder of a depth-first visit in the order the members were
            given: upstream first for an acyclic system, and in a loop every
            link pointing back to an earlier member is a back edge -- the
            fewest tears this visiting order allows.

        Raises
        ------
        PharmaPyValueError
            If a requested order does not name every member exactly once.
        """

        names = list(self.members)

        if self._requested_order is not None:
            order = list(self._requested_order)

            if sorted(order) != sorted(names):
                raise PharmaPyValueError(
                    f"order must name every member exactly once: got {order}, "
                    f"members are {names}.")

            return order

        successors = {name: [] for name in names}

        for link in self.links:
            successors[link.source].append(link.sink)

        visited = set()
        postorder = []

        def visit(name):
            """
            Visit a member and, depth-first, those it feeds.

            Parameters
            ----------
            name : str
                Member name.
            """
            visited.add(name)

            for successor in successors[name]:
                if successor not in visited:
                    visit(successor)

            postorder.append(name)

        for name in names:
            if name not in visited:
                visit(name)

        # Reverse postorder: upstream first for an acyclic system, and in a
        # loop every link pointing back to an earlier member is a DFS back
        # edge -- the fewest tears this visiting order allows.
        return postorder[::-1]

    def compile_structure(self):
        """
        Compile every member, then lay out the combined system.

        Like MultiPhaseVessel.compile_structure, this runs at the top of
        every solve. It fixes the evaluation order, marks the tears, lays
        out the combined state vector (``_compile_layout``) and collects the
        members' events.

        Raises
        ------
        PharmaPyValueError
            If the members' elapsed times differ by more than
            ``START_TIME_RTOL`` of the time scale, or from ``_check_links``
            and ``_evaluation_order``.
        RuntimeError
            From ``_check_links`` and ``_compile_layout``.
        """

        times = [float(member.elapsed_time)
                 for member in self.members.values()]  # [s]

        if max(times) - min(times) > START_TIME_RTOL * max(1.0,
                                                           abs(max(times))):
            raise PharmaPyValueError(
                "Members are at different times "
                f"({dict(zip(self.members, times))}). A ConcurrentVessel "
                "advances its members together, so they must start together.")

        self._check_links()

        for member in self.members.values():
            member.compile_structure()

        self.order = self._evaluation_order()

        position = {name: index for index, name in enumerate(self.order)}

        for link in self.links:
            link.is_tear = position[link.source] >= position[link.sink]

        self.tears = [link for link in self.links if link.is_tear]

        # Members ahead of every tear's sink cannot depend on a tear, so a
        # repeat sweep starts here.
        self._loop_start = min(
            (position[link.sink] for link in self.tears),
            default=len(self.order),
        )

        self._tear_layouts = {
            link.label: self._tear_layout(link) for link in self.tears
        }

        self._tear_scales = None
        self._tear_failure = None

        self.tear_statistics = {'evaluations': 0, 'sweeps': 0,
                                'max_sweeps': 0}

        self._compile_layout()
        self.compile_events()

        self.requires_dae = self.has_algebraic_balance

        self._eval_key = None

    def _tear_layout(self, link):
        """
        Return the fields a tear carries and their sizes.

        Parameters
        ----------
        link : StreamLink
            A tear.

        Returns
        -------
        list of (str, int)
            ``(field, dim)`` for each field of the source's outlet
            (``_outlet_fields``) that the source holds as a solver or output
            state, in that order.
        """

        source = self.members[link.source]
        layout = []

        for field, key in source._outlet_fields().items():

            variable = (source.solver_state_collection.states.get(key)
                        or source.output_state_collection.states.get(key))

            if variable is not None:
                layout.append((field, int(variable.dim)))

        return layout

    def _compile_layout(self):
        """
        One state collection over every member, plus any algebraic tears.

        Member blocks are copies of each member's own layout, in evaluation
        order and with the member's name prefixed, so the combined vector is
        the members' vectors laid end to end. Each copied state keeps the
        member's units and ``abs_tol``. In algebraic tear mode each tear
        field follows as an algebraic state named ``tear[label].field``,
        scaled to O(1) [-] (``_choose_tear_scales``).

        Raises
        ------
        RuntimeError
            If the collection's size disagrees with the blocks laid out.
        """

        collection = StateCollection()
        start = 0

        self._member_slices = {}

        for name in self.order:

            member_collection = self.members[name].solver_state_collection

            for key, state in member_collection.states.items():
                variable = copy.copy(state)
                variable.name = f"{name}.{state.name}"
                variable.phaseref = key.phaseref
                collection.add(variable, error_on_conflict=True)

            dim = member_collection.dim
            self._member_slices[name] = slice(start, start + dim)
            start += dim

        self._tear_slices = {}
        self._tear_blocks = {}

        if self.active_tear_mode == 'algebraic':

            for link in self.tears:

                block_start = start
                slices = {}

                for field, dim in self._tear_layouts[link.label]:
                    collection.add(
                        StateVariable(
                            name=f"tear[{link.label}].{field}",
                            dim=dim,
                            units="scaled",
                            state_type=StateCollection.ALGEBRAIC_STATE_TYPE,
                            limit_negative_inventory=False,
                        ),
                        error_on_conflict=True,
                    )

                    slices[field] = slice(start, start + dim)
                    start += dim

                self._tear_slices[link.label] = slices
                self._tear_blocks[link.label] = slice(block_start, start)

        collection.compile()

        if collection.dim != start:
            raise RuntimeError(
                f"Combined layout has {collection.dim} states but the member "
                f"and tear blocks add up to {start}.")

        self.solver_state_collection = collection

        # Each state's units per second; [-] on the tear residual rows.
        self._rate_buffer = np.zeros(start)

    @property
    def has_algebraic_balance(self):
        """
        Return whether the combined system carries algebraic states.

        Returns
        -------
        bool
            True when a member declares algebraic states or the tears are
            algebraic; False before the layout is compiled.
        """
        if self.solver_state_collection is None:
            return False

        return self.solver_state_collection.has_algebraic

    @property
    def concurrent_members(self):
        """
        Return the members, under the name CheckModule looks for.

        Returns
        -------
        dict
            ``{name: MultiPhaseVessel}``, the ``members`` themselves.
            ``CheckModule.check_modeling_objects`` checks each of them in
            place of the ConcurrentVessel, which holds no modeling objects
            of its own.
        """
        return self.members

    @property
    def elapsed_time(self):
        """
        Return the time the members have reached.

        Returns
        -------
        float
            The first member's ``elapsed_time`` [s]; ``compile_structure``
            refuses members that are not together.
        """
        return next(iter(self.members.values())).elapsed_time

    @elapsed_time.setter
    def elapsed_time(self, value):
        """
        Set every member's elapsed time.

        Parameters
        ----------
        value : float
            Time [s].
        """
        for member in self.members.values():
            member.elapsed_time = value

    def __getitem__(self, name):
        """
        Return a member by name.

        Parameters
        ----------
        name : str
            Member name.

        Returns
        -------
        MultiPhaseVessel
            The member.

        Raises
        ------
        KeyError
            If there is no such member.
        """
        return self.members[name]

    def __getattr__(self, name):
        """
        Return a member by name, as an attribute.

        Parameters
        ----------
        name : str
            Attribute name; only reached for a name that is not a real
            attribute.

        Returns
        -------
        MultiPhaseVessel or object
            The member of that name, or the value of a property whose getter
            raised AttributeError, re-run so that its own message gets
            through.

        Raises
        ------
        AttributeError
            If ``name`` is neither an attribute nor a member.
        """
        # Only reached for a name that is not a real attribute.
        members = self.__dict__.get('members')

        if members is not None and name in members:
            return members[name]

        # A property whose getter raises AttributeError looks to Python like
        # a missing attribute, which would bury the getter's explanation
        # under a bare name. Re-run it so its own message gets through.
        descriptor = getattr(type(self), name, None)

        if isinstance(descriptor, property) and descriptor.fget is not None:
            return descriptor.fget(self)

        raise AttributeError(
            f"{type(self).__name__} has no attribute or member {name!r}")

    def __repr__(self):
        """
        Return a one-line description of the system.

        Returns
        -------
        str
            Members with their classes, links, and the active tear mode.
        """
        members = ', '.join(f"{name} ({type(member).__name__})"
                            for name, member in self.members.items())
        links = ', '.join(repr(link) for link in self.links)

        return (f"ConcurrentVessel(members=[{members}], links=[{links}], "
                f"tear_mode={self.active_tear_mode!r})")

    # =================================================================
    # Integrator protocol
    # =================================================================

    def reset(self):
        """
        Return every member and coupling to the start of a solve.

        Notes
        -----
        Every backend's ``compile_integrator`` calls this. Each member is
        reset (``MultiPhaseVessel.reset``). A solve restarted part-way, by
        the fallback to algebraic tears, then puts the members back to the
        state and time it began from (``_resume``) rather than their initial
        charge. Every coupling's override, frozen value and record are
        cleared, as are the result and the evaluation and event memos.
        """

        for member in self.members.values():
            member.reset()

        # A solve restarted part-way (the fallback to algebraic tears) resumes
        # from where it began, not from the members' initial charge.
        if self._resume is not None:
            for name, (elapsed, state) in self._resume.items():
                member = self.members[name]
                member.update_phases_from_state(
                    member.complete_state(dict(state), elapsed))
                member.elapsed_time = elapsed

        for link in self.links:
            link.coupling.override = None
            link.coupling.frozen = None
            link.coupling.last_served = None

        self.result = None
        self._eval_key = None
        self._event_cache_key = None

    def _snapshot(self):
        """
        Return every member's state now, for resuming a restarted solve.

        Returns
        -------
        dict
            ``{member name: (elapsed time [s], {StateKey: numpy.ndarray})}``,
            each solver state in its own units.
        """

        snapshot = {}

        for name, member in self.members.items():
            state = member.solver_state_collection.unpack(
                member.create_solver_init_states())

            snapshot[name] = (
                member.elapsed_time,
                {key: np.array(value, dtype=float)
                 for key, value in state.items()},
            )

        return snapshot

    def configure_solver(self):
        """
        Ask the integrator for what the members would ask for standalone.

        Each member's own ``configure_solver`` runs with its integrator
        replaced by a recorder (``_member_solver_requests``), and the
        requests are merged into one for the whole system:

        - linear solver (``_merged_linear_solver``): ``'dense'`` if any
          member asks for it or the tears are algebraic; otherwise the kind
          every member asked for, if they all asked for the same; ``'dense'``
          if they disagree; and no request if no member asks;
        - step cap (``_merged_max_step``): the tightest cap any member would
          get standalone, a member that asks for none counting as the
          backend's own default cap; no request if no member asks.

        Notes
        -----
        The backends call this after building the solver, as they call a
        vessel's. An explicit ``maxh`` in the backend's options still wins
        over the step-cap request, as it does over a vessel's
        (``_AssimuloOptions.request_max_step``); the SciPy backend records a
        request and applies none.
        """

        requests = self._member_solver_requests()

        kind = self._merged_linear_solver(requests)

        if kind is not None:
            self.integrator.set_linear_solver(kind)

        max_step = self._merged_max_step(requests)  # [s]

        if max_step is not None:
            self.integrator.request_max_step(max_step)

    def _member_solver_requests(self):
        """
        Record what each member's ``configure_solver`` asks its integrator.

        Returns
        -------
        dict
            ``{member name: _SolverRequestRecorder}``, in evaluation order.

        Notes
        -----
        The member's own integrator is put back whatever happens, so the
        member can still be solved on its own afterwards.
        """

        requests = {}

        for name in self.order:

            member = self.members[name]
            recorder = _SolverRequestRecorder()
            integrator = member.integrator

            member.integrator = recorder

            try:
                member.configure_solver()
            finally:
                member.integrator = integrator

            requests[name] = recorder

        return requests

    def _merged_linear_solver(self, requests):
        """
        Merge the members' linear-solver requests into one.

        Parameters
        ----------
        requests : dict
            ``{member name: _SolverRequestRecorder}``.

        Returns
        -------
        str or None
            ``'dense'`` when the tears are algebraic or any member asks for
            it; the kind every member asked for when they all asked for the
            same; ``'dense'`` when they disagree, a member asking for nothing
            counting as disagreeing, since standalone it would get the
            backend's own solver; None when no member asks.

        Notes
        -----
        A member's request describes its own ODE. Algebraic tear states make
        a different Newton system, one an unpreconditioned Krylov solve
        handles badly: on a crystallizer recycle, IDA with GMRES had reached
        t=1.7e-4 s after 72000 right-hand sides, where a dense solve covered
        300 s in 40 s. So those systems are solved densely. A dense direct
        solve is also what CVode and IDA use when nothing is asked, and the
        crystallizers ask for it because Krylov settles on a wrong
        trajectory far more often across nucleation onset, so it is the
        answer whenever the members do not agree.
        """

        if self._tear_slices:
            return 'dense'

        kinds = [recorder.linear_solver for recorder in requests.values()]

        if 'dense' in kinds:
            return 'dense'

        asked = {kind for kind in kinds if kind is not None}

        if not asked:
            return None

        if len(asked) == 1 and None not in kinds:
            return asked.pop()

        return 'dense'

    def _merged_max_step(self, requests):
        """
        Merge the members' step-cap requests into one.

        Parameters
        ----------
        requests : dict
            ``{member name: _SolverRequestRecorder}``.

        Returns
        -------
        float or None
            The smallest cap [s] over the members, where a member that asks
            for none counts as the backend's default cap
            (``_backend_default_max_step``), or as no cap on a backend
            without one. None when no member asks, which leaves the backend
            as it is.
        """

        default = self._backend_default_max_step()  # [s] or None

        caps = []  # [s]
        requested = False

        for recorder in requests.values():

            if recorder.max_step is not None:
                caps.append(recorder.max_step)
                requested = True
            elif default is not None:
                caps.append(default)

        if not requested:
            return None

        return min(caps)

    def _backend_default_max_step(self):
        """
        Return the step cap the integrator applies when nothing asks for one.

        Returns
        -------
        float or None
            ``DEFAULT_OPTIONS['maxh']`` [s] of a backend that declares one,
            1 s on CVode and IDA; None for a backend that applies no cap of
            its own, such as the SciPy backend.
        """

        options = getattr(self.integrator, 'DEFAULT_OPTIONS', None) or {}

        if 'maxh' not in options:
            return None

        return float(options['maxh'])  # [s]

    def solver_absolute_tolerances(self, default):
        """
        Absolute integration tolerances, one per solver state, in solver order.

        Parameters
        ----------
        default : float or array-like
            Tolerance the backend would otherwise apply, in each state's own
            units. A scalar applies to every state; an array must already
            have one entry per solver state of the combined system.

        Returns
        -------
        numpy.ndarray or None
            Shape ``(num_solver_states,)``: in each member's slice what the
            member's own ``solver_absolute_tolerances`` declares, which is a
            state's ``StateVariable.abs_tol`` where it has one and the
            default elsewhere, and ``default`` on the algebraic tear states.
            None when no member declares one, so the backend keeps its own
            setting untouched, as it would for each member standalone.

        Notes
        -----
        The contract of ``MultiPhaseVessel.solver_absolute_tolerances``,
        which the CVode and SciPy backends read through
        ``IntegratorBackend.declared_absolute_tolerances``. Without it a
        crystallizer member's number density would be held to the backend's
        1e-6 [#/(um m**3 slurry)] instead of the tolerance it declares, and
        the member would no longer be integrated as it is on its own: on
        the case-study continuous crystallizer CVode then took 1474 steps
        over its first 300 s instead of 530, and ended elsewhere.
        """

        collection = self.solver_state_collection

        # [each state's own units]
        tolerances = np.array(np.broadcast_to(
            np.asarray(default, dtype=float), (collection.dim,)))

        declared = False

        for name in self.order:

            member_slice = self._member_slices[name]

            member_tolerances = self.members[name].solver_absolute_tolerances(
                tolerances[member_slice])

            if member_tolerances is not None:
                tolerances[member_slice] = member_tolerances
                declared = True

        return tolerances if declared else None

    def create_solver_init_states(self):
        """
        Return the initial solver vector of the combined system.

        Returns
        -------
        numpy.ndarray
            The members' initial vectors in evaluation order, each in its
            own states' units, followed in algebraic tear mode by the scaled
            initial tear values [-] (``_initial_tear_states``).
        """

        parts = [
            np.asarray(self.members[name].create_solver_init_states(),
                       dtype=float)
            for name in self.order
        ]

        if self._tear_slices:
            parts.append(self._initial_tear_states(np.concatenate(parts)))

        return np.concatenate(parts)

    def save_initial_solver_state(self, states=None, time=None):
        """
        Save each member's initial solver state.

        Parameters
        ----------
        states : numpy.ndarray, optional
            Combined solver vector; ``create_solver_init_states()`` by
            default.
        time : float, optional
            Time of the state [s]; ``elapsed_time`` by default.
        """

        if states is None:
            states = self.create_solver_init_states()

        if time is None:
            time = self.elapsed_time  # [s]

        for name in self.order:
            self.members[name].save_initial_solver_state(
                states[self._member_slices[name]], time)

    def unit_model(self, time, states, params=None, sw=None):
        """
        Return the right-hand side of the combined system.

        Parameters
        ----------
        time : float
            Time [s].
        states : array-like
            Combined solver vector, shape ``(num_solver_states,)``.
        params : object, optional
            Unused; accepted for the backend calling convention.
        sw : object, optional
            Unused; accepted for the backend calling convention.

        Returns
        -------
        numpy.ndarray
            Shape ``(num_solver_states,)``: each member's derivatives in its
            slice, in its states' units per second, and each algebraic tear's
            residual [-] in its block. A buffer that the next evaluation
            overwrites, as a MultiPhaseVessel's is; under a trace, a new
            traced array.
        """

        states = np.asarray(states, dtype=float)

        self._evaluate(time, states)

        rates = self._rate_buffer

        for name in self.order:
            rates = np.set_at(rates, self._member_slices[name],
                              self.members[name].derivatives)

        for label, block in self._tear_blocks.items():
            rates = np.set_at(rates, block, self._tear_residuals[label])

        self.derivatives = rates

        return rates

    # =================================================================
    # Evaluation
    # =================================================================

    def _split(self, states):
        """
        Split the combined vector into the members' vectors.

        Parameters
        ----------
        states : numpy.ndarray
            Combined solver vector.

        Returns
        -------
        dict
            ``{member name: numpy.ndarray}``, views of ``states`` in
            evaluation order.
        """
        return {name: states[self._member_slices[name]]
                for name in self.order}

    def _sync(self, time, member_states):
        """
        Bring every member's phases to the state being evaluated.

        Parameters
        ----------
        time : float
            Time [s].
        member_states : dict
            ``{member name: solver vector}``, as ``_split`` returns.
        """

        for name in self.order:
            member = self.members[name]
            completed = member.complete_state(
                member.solver_state_collection.unpack(member_states[name]),
                time)
            member.update_phases_from_state(completed)

    def _sweep(self, time, member_states, start=0):
        """
        Evaluate members in order, each reading those already evaluated.

        Parameters
        ----------
        time : float
            Time [s].
        member_states : dict
            ``{member name: solver vector}``, as ``_split`` returns.
        start : int, optional
            Position in the evaluation order to start from. Default 0.
        """

        for name in self.order[start:]:
            member = self.members[name]
            member.invalidate_inlet_cache()
            member.unit_model(time=time, states=member_states[name])

    def _evaluate(self, time, states):
        """
        Bring every member, and every coupling, to (time, states).

        Memoized on the exact point: the backends commonly ask for the
        right-hand side and the events at the same state, and the members
        already hold it.

        Parameters
        ----------
        time : float
            Time [s].
        states : array-like
            Combined solver vector.

        Raises
        ------
        TearConvergenceError
            From ``_iterate``, if a recycle does not converge.
        PharmaPyNonImplementedError
            If the point is traced and a recycle is converged by iteration,
            because the number of sweeps depends on the values.

        Notes
        -----
        A traced point has no value to compare with the last one, so it is
        always evaluated, and it leaves no memo for the next call to match.
        """

        states = np.asarray(states, dtype=float)

        if np.is_traced((time, states)):
            key = None

            if self.tears and not self._tear_slices:
                raise PharmaPyNonImplementedError(
                    "A recycle converged by iteration cannot be compiled: "
                    "the number of sweeps depends on the values. Build the "
                    "ConcurrentVessel with tear_mode='algebraic', which "
                    "carries the recycle as algebraic states.")
        else:
            key = (float(time), states.tobytes())

            if key == self._eval_key:
                return

        self._eval_key = None

        member_states = self._split(states)

        if self.sync_members:
            self._sync(time, member_states)

        if self._tear_slices:

            for link in self.tears:
                link.coupling.override = self._unpack_tear(link, states)

            self._sweep(time, member_states)

            for link in self.tears:
                computed = self._pack_tear(link, link.coupling.live_values())
                self._tear_residuals[link.label] = (
                    states[self._tear_blocks[link.label]] - computed)  # [-]

        elif self.tears:
            self._iterate(time, member_states)

        else:
            self._sweep(time, member_states)

        self._eval_key = key

    def _iterate(self, time, member_states, raise_on_failure=True):
        """
        Converge every tear by substitution, accelerated with Wegstein.

        Each tear starts from the value it converged to at the previous
        evaluation, which is close, so a few sweeps are usually enough.

        Parameters
        ----------
        time : float
            Time [s].
        member_states : dict
            ``{member name: solver vector}``, as ``_split`` returns.
        raise_on_failure : bool, optional
            Raise when ``max_tear_sweeps`` sweeps do not converge every tear
            to ``tear_tol``. Default True; False records the failure and
            returns.

        Returns
        -------
        int
            Sweeps taken, the establishing sweep of an unseeded tear not
            counted.

        Raises
        ------
        TearConvergenceError
            If iteration fails and ``raise_on_failure`` is True.
        """

        low, high = self.wegstein_bounds  # [-]

        start = 0

        for link in self.tears:
            if link.coupling.override is None:
                link.coupling.override = self._priming_values(link)

        # A tear seeded without its source's outlet has nothing to be
        # compared against, so one sweep establishes it and does not count
        # towards max_tear_sweeps.
        if any(not self._tear_complete(link) for link in self.tears):

            self._sweep(time, member_states)
            start = self._loop_start

            for link in self.tears:
                link.coupling.override = link.coupling.live_values()

        history = {}
        worst = np.inf  # [-]

        for sweep in range(1, self.max_tear_sweeps + 1):

            self._sweep(time, member_states, start)
            start = self._loop_start

            worst = 0.0  # [-]

            for link in self.tears:
                worst = max(worst,
                            self._update_tear(link, history, low, high))

            if worst <= self.tear_tol:
                break

        else:
            return self._tear_iteration_failed(
                time, worst, sweep, raise_on_failure)

        self._tear_failure = None

        stats = self.tear_statistics
        stats['evaluations'] += 1
        stats['sweeps'] += sweep
        stats['max_sweeps'] = max(stats['max_sweeps'], sweep)

        return sweep

    def _tear_complete(self, link):
        """
        Return whether a tear's guess holds every field it carries.

        Parameters
        ----------
        link : StreamLink
            A tear.

        Returns
        -------
        bool
            True when the coupling's override has every field of the tear's
            layout.
        """
        override = link.coupling.override

        return override is not None and all(
            field in override for field, _ in self._tear_layouts[link.label])

    def _tear_iteration_failed(self, time, worst, sweeps, raise_on_failure):
        """
        Record, and unless asked not to raise, report a failed iteration.

        Parameters
        ----------
        time : float
            Time of the evaluation [s].
        worst : float
            Largest relative tear residual after the last sweep [-].
        sweeps : int
            Sweeps taken.
        raise_on_failure : bool
            Raise rather than return.

        Returns
        -------
        int
            ``sweeps``, when ``raise_on_failure`` is False.

        Raises
        ------
        TearConvergenceError
            When ``raise_on_failure`` is True.

        Notes
        -----
        The failure is kept as ``_tear_failure`` (time [s], residual [-],
        sweeps and link labels), which ``solve_unit`` reads to fall back to
        algebraic tears.
        """

        failure = {
            'time': float(time),  # [s]
            'residual': float(worst),  # [-]
            'sweeps': sweeps,
            'links': [link.label for link in self.tears],
        }

        self._tear_failure = failure

        if raise_on_failure:
            raise TearConvergenceError(
                f"Recycle {', '.join(failure['links'])} did not converge "
                f"at t={time:g}: tear residual {worst:.2e} (tolerance "
                f"{self.tear_tol:.0e}) after {sweeps} sweeps.")

        return sweeps

    def _priming_values(self, link):
        """
        A first guess for a tear whose source has not been evaluated yet.

        No flow: the sink starts from its template composition with nothing
        arriving, and the first sweep replaces the guess with what the
        source actually discharges.

        Parameters
        ----------
        link : StreamLink
            A tear.

        Returns
        -------
        dict
            The source's live outlet values if it has an evaluated point,
            otherwise ``{'vol_flow': 0.0}`` [m**3/s].
        """

        try:
            return link.coupling.live_values()
        except RuntimeError:
            return {'vol_flow': 0.0}

    def _update_tear(self, link, history, low, high):
        """
        One substitution step on a tear; returns its relative residual.

        Each field is measured against its own magnitude, so a flow of 1e-5
        m3/s is held to the same relative standard as a temperature of 300 K.

        Parameters
        ----------
        link : StreamLink
            A tear.
        history : dict
            ``{link label: (guess, computed)}`` of the previous sweep, as
            concatenated vectors in the fields' units; updated in place.
        low, high : float
            Bounds on the Wegstein factor [-].

        Returns
        -------
        float
            Largest relative difference between the guess and what the
            source now discharges, over the tear's fields [-]; inf when the
            guess lacked a field.

        Notes
        -----
        Past the first sweep, each element whose guess moved by more than
        ``SECANT_MIN_STEP`` of its field's magnitude is accelerated with the
        secant slope s of the loop: x_new = q * x + (1 - q) * g with
        q = s / (s - 1), clipped to ``(low, high)``, and q = 0 where s is
        within ``UNIT_SLOPE_GUARD`` of 1. The rest take plain substitution,
        x_new = g.
        """

        coupling = link.coupling
        computed = coupling.live_values()
        guess = coupling.override
        layout = self._tear_layouts[link.label]

        if guess is None or any(field not in guess for field, _ in layout):
            coupling.override = computed
            history.pop(link.label, None)
            return np.inf

        error = 0.0  # [-]
        x_parts, g_parts, scale_parts = [], [], []

        for field, dim in layout:
            # The guess and what the source now discharges [field units].
            x = np.atleast_1d(np.asarray(guess[field], dtype=float))
            g = np.atleast_1d(np.asarray(computed[field], dtype=float))

            # [field units]
            scale = max(float(np.max(np.abs(x))), float(np.max(np.abs(g))),
                        np.finfo(float).tiny)

            error = max(error, float(np.max(np.abs(g - x))) / scale)

            x_parts.append(x)
            g_parts.append(g)
            scale_parts.append(np.full(dim, scale))

        if error <= self.tear_tol:
            # The freshest value warm-starts the next evaluation.
            coupling.override = computed
            history.pop(link.label, None)
            return error

        x = np.concatenate(x_parts)
        g = np.concatenate(g_parts)
        scale = np.concatenate(scale_parts)

        new = g.copy()
        previous = history.get(link.label)

        if previous is not None:
            x_old, g_old = previous
            dx = x - x_old

            # Below this the secant slope is round-off, and accelerating it
            # would amplify noise rather than converge.
            active = np.abs(dx) > SECANT_MIN_STEP * scale

            if active.any():
                slope = (g[active] - g_old[active]) / dx[active]  # [-]

                with np.errstate(divide='ignore', invalid='ignore'):
                    q = np.where(np.abs(slope - 1.0) > UNIT_SLOPE_GUARD,
                                 slope / (slope - 1.0), 0.0)  # [-]

                q = np.clip(q, low, high)
                new[active] = q * x[active] + (1.0 - q) * g[active]

        history[link.label] = (x, g)
        coupling.override = self._fields_from_vector(link, new)

        return error

    def _fields_from_vector(self, link, vector):
        """
        Split a tear's concatenated vector back into its fields.

        Parameters
        ----------
        link : StreamLink
            A tear.
        vector : numpy.ndarray
            The tear's fields laid end to end, in the fields' units.

        Returns
        -------
        dict
            ``{field: value}``, a float for a one-element field and an array
            otherwise.
        """
        values = {}
        position = 0

        for field, dim in self._tear_layouts[link.label]:
            block = vector[position:position + dim]
            values[field] = float(block[0]) if dim == 1 else block.copy()
            position += dim

        return values

    # ----- algebraic tears ----------------------------------------------

    def _pack_tear(self, link, values):
        """
        A tear's fields as its scaled block of the solver vector.

        Parameters
        ----------
        link : StreamLink
            A tear.
        values : dict
            ``{field: value}`` in the fields' units.

        Returns
        -------
        numpy.ndarray
            Each field divided by its scale (``_tear_scales``) [-], laid end
            to end in the tear's layout.

        Raises
        ------
        KeyError
            If a field of the layout is missing.
        PharmaPyValueError
            If a field has the wrong number of values.
        """

        scales = self._tear_scales[link.label]
        parts = []

        for field, dim in self._tear_layouts[link.label]:

            if field not in values:
                raise KeyError(
                    f"Link {link.label} carried no {field!r}; its source "
                    f"publishes {sorted(values)}.")

            # [field units]
            value = np.atleast_1d(np.asarray(values[field], dtype=float))

            if value.size != dim:
                raise PharmaPyValueError(
                    f"Link {link.label} field {field!r} has {value.size} "
                    f"values; the layout expects {dim}.")

            parts.append(value / scales[field])

        return np.concatenate(parts)

    def _unpack_tear(self, link, states):
        """
        A tear's block of the solver vector, back in physical units.

        Parameters
        ----------
        link : StreamLink
            A tear.
        states : numpy.ndarray
            Combined solver vector.

        Returns
        -------
        dict
            ``{field: value}`` in the fields' units, a float (under a trace,
            a traced scalar) for a one-element field and an array otherwise.
        """

        scales = self._tear_scales[link.label]
        values = {}

        for field, dim in self._tear_layouts[link.label]:
            block = (states[self._tear_slices[link.label][field]]
                     * scales[field])  # [field units]
            values[field] = (np.as_float(block[0]) if dim == 1
                             else block.copy())  # [field units]

        return values

    def _initial_tear_states(self, member_vector):
        """
        Starting values for the algebraic tears, scaled.

        Found by iterating at the starting point, as far as iteration gets;
        a DAE backend makes them consistent before it takes a step.

        Parameters
        ----------
        member_vector : numpy.ndarray
            The members' part of the initial combined vector.

        Returns
        -------
        numpy.ndarray
            The tears' scaled blocks [-], in tear order. The scales are
            chosen here on first use (``_choose_tear_scales``).
        """

        time = self.elapsed_time  # [s]
        member_states = self._split(member_vector)

        if self.sync_members:
            self._sync(time, member_states)

        self._iterate(time, member_states, raise_on_failure=False)
        self._eval_key = None

        values = {link.label: link.coupling.override for link in self.tears}

        if self._tear_scales is None:
            self._tear_scales = self._choose_tear_scales(values)

        return np.concatenate([
            self._pack_tear(link, values[link.label]) for link in self.tears
        ])

    @property
    def tear_scales(self):
        """
        Return the scales of the algebraic tear states.

        Returns
        -------
        numpy.ndarray
            One scale per field of each tear, in tear and layout order, each
            in its field's units. Empty without algebraic tears.

        Raises
        ------
        RuntimeError
            If they have not been chosen since ``compile_structure``;
            ``create_solver_init_states`` does that.

        Notes
        -----
        They depend on the starting values of the recycle, so every solve may
        have others. A compiled model therefore takes them as inputs.
        """
        if not self._tear_slices:
            return np.zeros(0)

        if self._tear_scales is None:
            raise RuntimeError(
                "The tear scales are chosen by create_solver_init_states(), "
                "which has not run since compile_structure().")

        return np.array([self._tear_scales[link.label][field]
                         for link in self.tears
                         for field, _ in self._tear_layouts[link.label]])

    @tear_scales.setter
    def tear_scales(self, values):
        """
        Set the scales of the algebraic tear states.

        Parameters
        ----------
        values : numpy.ndarray or traced array
            As the getter returns them.
        """
        position = 0
        scales = {}

        for link in self.tears:
            scales[link.label] = {}

            for field, _ in self._tear_layouts[link.label]:
                scales[link.label][field] = values[position]
                position += 1

        self._tear_scales = scales

    def _choose_tear_scales(self, values):
        """
        One scale per field, so every algebraic tear state is O(1).

        Integrators judge convergence with absolute tolerances too, and an
        unscaled flow of 1e-5 m3/s would sit below a default atol of 1e-6.
        A field that starts at zero borrows the magnitude of the same field
        on another link, or 1.

        Parameters
        ----------
        values : dict
            ``{link label: {field: value}}``, the starting tear values in
            the fields' units.

        Returns
        -------
        dict
            ``{link label: {field: scale}}``, each scale in its field's
            units: the field's largest magnitude at the start.
        """

        magnitudes = {}  # {field: [field units] per link}

        for link in self.tears:
            for field, _ in self._tear_layouts[link.label]:
                magnitude = float(np.max(np.abs(np.atleast_1d(
                    values[link.label][field]))))  # [field units]
                magnitudes.setdefault(field, []).append(magnitude)

        scales = {}

        for link in self.tears:
            scales[link.label] = {}

            for field, _ in self._tear_layouts[link.label]:
                magnitude = float(np.max(np.abs(np.atleast_1d(
                    values[link.label][field]))))  # [field units]

                if magnitude <= 0.0:
                    magnitude = max(magnitudes[field])

                # Unscaled, an identity, when the field is zero everywhere.
                scales[link.label][field] = (magnitude if magnitude > 0.0
                                             else 1.0)

        return scales

    @contextmanager
    def _frozen_couplings(self):
        """
        Pin every coupling at the value the last evaluation served.

        Yields
        ------
        None
            While the context is open, every coupling serves its
            ``last_served`` values; they are released on exit.
        """

        for link in self.links:
            link.coupling.frozen = link.coupling.last_served

        try:
            yield
        finally:
            for link in self.links:
                link.coupling.frozen = None

    # =================================================================
    # Events
    # =================================================================

    def compile_events(self):
        """
        Every member's switching surfaces, in evaluation order.

        Returns
        -------
        tuple of StateEvent
            The members' compiled events, concatenated; each one's owner and
            local index are kept in ``_event_owners``.
        """

        events = []
        owners = []

        for name in self.order:
            for index, event in enumerate(self.members[name].compiled_events):
                events.append(event)
                owners.append((name, index))

        self._compiled_events = tuple(events)
        self._event_owners = tuple(owners)
        self._event_cache_key = None
        self._event_cache_values = None

        return self._compiled_events

    @property
    def compiled_events(self):
        """
        Return the members' events, compiling them on first use.

        Returns
        -------
        tuple of StateEvent
            As ``compile_events`` returns.
        """
        if self._compiled_events is None:
            self.compile_events()

        return self._compiled_events

    @property
    def has_events(self):
        """
        Return whether any member has a switching surface.

        Returns
        -------
        bool
            True when ``compiled_events`` is not empty.
        """
        return len(self.compiled_events) > 0

    def evaluate_events(self, time, states):
        """
        Evaluate every member's events at (time, states).

        The whole system is evaluated first, because an event function may
        resolve its vessel's inlets, and a coupled inlet is only valid once
        the member feeding it has been evaluated at this point.

        Parameters
        ----------
        time : float
            Time [s].
        states : array-like
            Combined solver vector.

        Returns
        -------
        numpy.ndarray
            One value per compiled event, in the units each event function
            returns, memoized on the exact (time, states).
        """

        events = self.compiled_events

        if not events:
            return np.zeros(0)

        states = np.asarray(states, dtype=float)
        cache_key = (float(time), states.tobytes())

        if self._event_cache_key == cache_key:
            return self._event_cache_values

        self._evaluate(time, states)

        # In the units each event function returns.
        values = np.empty(len(events))
        position = 0

        with self._frozen_couplings():
            for name in self.order:

                member = self.members[name]
                count = len(member.compiled_events)

                if not count:
                    continue

                member._event_cache_key = None
                member.invalidate_inlet_cache()

                values[position:position + count] = member.evaluate_events(
                    time, states[self._member_slices[name]])

                position += count

        self._event_cache_key = cache_key
        self._event_cache_values = values

        return values

    def handle_event(self, time, event_indices):
        """
        Hand each located event to its member.

        Parameters
        ----------
        time : float
            Time of the event [s].
        event_indices : sequence of int
            Positions in ``compiled_events`` of the events located.

        Returns
        -------
        bool
            True when a member asks for the run to stop.
        """

        stop = False

        for index in event_indices:
            name, local = self._event_owners[index]
            stop = bool(self.members[name].handle_event(time, [local])) or stop

        return stop

    # =================================================================
    # Solve
    # =================================================================

    def _dae_capable_integrator(self):
        """
        Return a backend that can integrate algebraic states, if any.

        Returns
        -------
        IntegratorBackend or None
            The configured integrator if it supports algebraic states,
            otherwise ``dae_integrator`` if that does, otherwise None.
        """
        for candidate in (self.integrator, self.dae_integrator):
            if candidate is not None and candidate.supports_algebraic:
                return candidate

        return None

    def solve_unit(self, runtime=None, time_grid=None, **kwargs):
        """
        Integrate the whole system.

        Parameters
        ----------
        runtime : float, optional
            Duration to integrate [s].
        time_grid : array-like, optional
            Output times [s].
        **kwargs
            Passed to the backend's ``solve``, e.g. ``verbose`` or
            ``parameters``.

        Returns
        -------
        tuple
            ``(time, states)`` as the backend returns them: the output times
            [s] and the combined solver vector at each.

        Raises
        ------
        TearConvergenceError
            If a recycle cannot be iterated and no DAE backend is available.
        PharmaPyNonImplementedError
            If ``state_event_list`` holds an event, before anything is
            integrated. SimulationExec's ``steady_state_di`` puts its
            steady-state event there, but the system locates its members'
            events only, so the event would be ignored and the run would go
            on to ``runtime`` instead of stopping at steady state.

        Notes
        -----
        A system with algebraic states is handed to a backend that can
        integrate them when one was supplied. If iterating a recycle fails,
        the solve restarts with algebraic tears (``_fall_back_to_algebraic``).
        """

        if self.state_event_list:
            raise PharmaPyNonImplementedError(
                f"{len(self.state_event_list)} event(s) were added to this "
                "ConcurrentVessel's state_event_list, as SimulationExec's "
                "steady_state_di adds its steady-state event, but a "
                "ConcurrentVessel locates its members' events only, so the "
                "run would not stop at steady state. Steady-state detection "
                "of a ConcurrentVessel is not supported: leave it out of "
                "steady_state_di, give it a runtime, empty state_event_list, "
                "and give a StateEvent to the member it concerns instead.")

        self.compile_structure()

        if self.has_algebraic_balance:
            # Prefer a DAE backend the caller supplied over refusing; with
            # none, the configured backend refuses and says why.
            capable = self._dae_capable_integrator()

            if capable is not None:
                self.integrator = capable

        resume = self._snapshot() if self.elapsed_time > 0 else None

        try:
            return self.integrator.solve(
                self, runtime=runtime, time_grid=time_grid, **kwargs)

        except Exception as error:

            failure = self._tear_failure

            if (failure is None or self.active_tear_mode != 'iterate'
                    or not self.tears):
                raise

            return self._fall_back_to_algebraic(
                failure, error, resume, runtime, time_grid, kwargs)

    def _fall_back_to_algebraic(self, failure, error, resume, runtime,
                                time_grid, kwargs):
        """
        Restart this solve with the tears as algebraic states.

        Parameters
        ----------
        failure : dict
            The recorded iteration failure (``_tear_iteration_failed``).
        error : Exception
            What the failed solve raised.
        resume : dict or None
            ``_snapshot`` of the members where the solve began, or None for
            a solve from time 0 [s].
        runtime : float or None
            Duration to integrate [s].
        time_grid : array-like or None
            Output times [s].
        kwargs : dict
            Passed to the backend's ``solve``.

        Returns
        -------
        tuple
            ``(time, states)`` of the restarted solve.

        Raises
        ------
        TearConvergenceError
            If no backend can integrate algebraic states; ``requires_dae``
            is set all the same.

        Warns
        -----
        RuntimeWarning
            When it restarts, naming the recycle and the backend.
        """

        self.tear_fallback = dict(failure)
        self.active_tear_mode = 'algebraic'
        self.requires_dae = True

        labels = ', '.join(failure['links'])
        integrator = self._dae_capable_integrator()

        if integrator is None:
            raise TearConvergenceError(
                f"Recycle {labels} did not converge by iteration inside the "
                f"right-hand side at t={failure['time']:g} (tear residual "
                f"{failure['residual']:.2e} after {failure['sweeps']} "
                "sweeps), so it has to be solved with the recycle as "
                "algebraic states, and "
                f"{type(self.integrator).__name__} integrates ODEs only. Use "
                "a DAE backend -- integrator=AssimuloDAEBackend() or "
                "DiffeqpyBackend() -- or pass dae_integrator=... to have this "
                "fallback happen automatically. requires_dae is now set."
            ) from error

        warnings.warn(
            f"Recycle {labels} did not converge by iteration at "
            f"t={failure['time']:g} (tear residual {failure['residual']:.2e} "
            f"after {failure['sweeps']} sweeps). Restarting this solve with "
            f"the recycle as algebraic states on {type(integrator).__name__}.",
            RuntimeWarning,
            stacklevel=3,  # the caller of solve_unit
        )

        self.integrator = integrator
        self._resume = resume

        try:
            self.compile_structure()
            integrator.invalidate()

            return integrator.solve(
                self, runtime=runtime, time_grid=time_grid, **kwargs)
        finally:
            self._resume = None

    # =================================================================
    # Results: the same steps as MultiPhaseVessel.retrieve_results, run
    # for every member together
    # =================================================================

    def retrieve_results(self, time, solver_states):
        """
        Store a finished solve as each member's result and the system's.

        Parameters
        ----------
        time : array-like
            Accepted output times [s], shape ``(num_times,)``.
        solver_states : array-like
            Combined solver vectors at those times, shape
            ``(num_times, num_solver_states)``.

        Returns
        -------
        ConcurrentResult
            The members' results, also stored on each member and as
            ``self.result``.

        Notes
        -----
        The steps of ``MultiPhaseVessel.retrieve_results``, taken for every
        member together: solver histories, a joint replay of the outputs
        (``find_output_states_from_replay``), the final state and final
        conditions, and each member's result, which its own
        ``review_results`` then reviews.
        """

        time = np.asarray(time, dtype=float).reshape(-1)  # [s]
        solver_states = np.asarray(solver_states, dtype=float).reshape(
            time.size, -1)

        solver_history = self.build_solver_history(time, solver_states)

        output_history, coupling_history = (
            self.find_output_states_from_replay(time, solver_states))

        completed_state = self.update_final_state(solver_history)

        self.update_final_conditions(
            completed_state, time, solver_states, output_history)

        self.result = self.build_dynamic_result(
            time, solver_history, output_history, coupling_history)

        return self.result

    def retrieve_sensitivities(self, time, solver_states, sensitivities,
                               parameters, output_tangents=None):
        """
        Add each member's solver-state sensitivities to its result.

        Parameters
        ----------
        time : array-like
            Output times [s], shape ``(num_times,)``.
        solver_states : array-like
            Combined solver vectors, shape ``(num_times,
            num_solver_states)``.
        sensitivities : array-like
            d(solver state)/d(free parameter), shape ``(num_times,
            num_solver_states, num_free)``, each in its state's units per
            unit of its parameter.
        parameters : PharmaPy.Parameters.Parameters
            The declaration the sensitivities were taken for.
        output_tangents : callable, optional
            Not used: see Warns.

        Returns
        -------
        dict
            ``{member name: {field: array}}``, also stored as
            ``result.sensitivities``; each member's dict is its own
            ``result.sensitivities``, laid out as in
            ``MultiPhaseVessel.retrieve_sensitivities``.

        Warns
        -----
        RuntimeWarning
            That the members' output states get no sensitivities: one
            member's output states depend on the others through the
            couplings, and the joint replay that computes them is not
            differentiated.
        """
        time = np.asarray(time, dtype=float).reshape(-1)  # [s]
        sensitivities = np.asarray(sensitivities, dtype=float).reshape(
            time.size, np.shape(solver_states)[-1], -1)

        fields = {}

        for name in self.order:
            member = self.members[name]
            collection = member.solver_state_collection
            block = sensitivities[:, self._member_slices[name], :]
            member_fields = {}

            for key, state_slice, state in zip(collection.keys,
                                               collection.slices.values(),
                                               collection.state_values):
                values = block[:, state_slice, :]

                if state.dim == 1:
                    values = values[:, 0, :]

                member_fields[collection.format_key(key)] = values

            member.result.sensitivities = member_fields
            member.result.param_names = parameters.free_names
            fields[name] = member_fields

        self.result.sensitivities = fields
        self.result.param_names = parameters.free_names

        warnings.warn(
            "A ConcurrentVessel's sensitivities cover its members' solver "
            "states only: their output states depend on each other through "
            "the couplings, and the joint replay that computes them is not "
            "differentiated.", RuntimeWarning, stacklevel=4)

        return fields

    def build_solver_history(self, time, solver_states):
        """
        Return each member's solver history.

        Parameters
        ----------
        time : numpy.ndarray
            Output times [s], shape ``(num_times,)``.
        solver_states : numpy.ndarray
            Combined solver vectors, shape ``(num_times, num_solver_states)``.

        Returns
        -------
        dict
            ``{member name: {StateKey: numpy.ndarray}}``, as each member's
            ``build_solver_history`` returns it, with the times under
            ``'time'``.
        """
        return {
            name: self.members[name].build_solver_history(
                time, solver_states[:, self._member_slices[name]])
            for name in self.order
        }

    def create_pseudo(self, memo=None):
        """
        Independent copies of every member, for the joint replay.

        The members are copied through one shared memo, with an empty
        pseudo registered for each before anything is copied. A reference
        from one member to another -- a coupling's source, a controller
        watching a neighbour -- therefore lands on that neighbour's pseudo,
        which the replay keeps at the right state, rather than on a frozen
        copy of the real vessel taken at the end of the run.

        Parameters
        ----------
        memo : dict, optional
            ``copy.deepcopy`` memo to fill in, so that the caller can look up
            the copy of any object inside, as ``Parameters.bind`` does. None,
            the default, starts a fresh one.

        Returns
        -------
        ConcurrentVessel
            A copy with every member's pseudo (``create_pseudo(memo)``) and
            no integrator, result or derivatives.
        """

        if memo is None:
            memo = {}

        for member in self.members.values():
            memo[id(member)] = object.__new__(type(member))

        members = {name: member.create_pseudo(memo)
                   for name, member in self.members.items()}

        pseudo = object.__new__(type(self))
        memo[id(self)] = pseudo

        excluded = {'integrator', 'dae_integrator', 'result', 'derivatives',
                    'members'}

        for name, value in self.__dict__.items():
            if name in excluded:
                continue

            pseudo.__dict__[name] = copy.deepcopy(value, memo)

        pseudo.members = members
        pseudo.integrator = None
        pseudo.dae_integrator = None
        pseudo.result = None
        pseudo.derivatives = None
        pseudo._eval_key = None

        return pseudo

    def find_output_states_from_replay(self, time, solver_states):
        """
        Replay the accepted trajectory with every member together.

        At each point the whole system is evaluated first, so each coupled
        inlet carries what it carried during the run and every member is at
        the point's state. Each member's output states are then computed by
        its own MultiPhaseVessel.output_states_at -- the step a standalone
        replay takes -- with the couplings pinned.

        Parameters
        ----------
        time : numpy.ndarray
            Output times [s], shape ``(num_times,)``.
        solver_states : numpy.ndarray
            Combined solver vectors, shape ``(num_times, num_solver_states)``.

        Returns
        -------
        tuple of dict
            ``({member: {StateKey: numpy.ndarray}}, {link label: {field:
            numpy.ndarray}})``: each member's output histories in their
            states' units, and what each linked inlet received, in the
            source's outlet units, NaN where a field was not served, with
            ``'fraction'``, the share of the source's outlet the link took
            (``CoupledInlet.share``) [-].
        """

        pseudo = self.create_pseudo()

        # Start the tears where the integration started them, rather than
        # at the values they converged to at the end of the run.
        for link in pseudo.links:
            link.coupling.override = None

        output_history = {
            name: {key: [] for key in member.output_state_collection.states}
            for name, member in pseudo.members.items()
        }

        coupling_rows = {link.label: [] for link in pseudo.links}

        for index, t in enumerate(time):

            states = solver_states[index]

            pseudo._evaluate(t, states)

            for link in pseudo.links:
                # The share the link took is recorded with what it carried:
                # with a controlled split it is the only record of the
                # manipulated variable, and the product follows it.
                row = dict(link.coupling.last_served or {})
                row['fraction'] = link.coupling.share()  # [-]
                coupling_rows[link.label].append(row)

            with pseudo._frozen_couplings():
                for name in pseudo.order:

                    member = pseudo.members[name]
                    member.invalidate_inlet_cache()

                    solver_state = member.solver_state_collection.unpack(
                        states[pseudo._member_slices[name]])

                    outputs = member.output_states_at(t, solver_state)

                    for key, value in outputs.items():
                        output_history[name][key].append(value)

        for history in output_history.values():
            for key in history:
                history[key] = np.asarray(history[key])

        coupling_history = {
            label: self._stack_rows(rows)
            for label, rows in coupling_rows.items()
        }

        return output_history, coupling_history

    @staticmethod
    def _stack_rows(rows):
        """
        Stack per-point records into arrays over time.

        Parameters
        ----------
        rows : list of dict or None
            ``{field: value}`` per time point, as a coupling served it.

        Returns
        -------
        dict
            ``{field: numpy.ndarray}`` over the points, shape
            ``(num_times,)`` or ``(num_times, dim)`` in the field's units,
            NaN where a point lacks the field.
        """

        fields = []

        for row in rows:
            for field in row or {}:
                if field not in fields:
                    fields.append(field)

        stacked = {}

        for field in fields:
            sample = next(np.asarray(row[field], dtype=float)
                          for row in rows if row and field in row)

            stacked[field] = np.array([
                np.asarray(row[field], dtype=float)
                if row and field in row else np.full(sample.shape, np.nan)
                for row in rows
            ])

        return stacked

    def update_final_state(self, solver_history):
        """
        Move each member's phases to its final state.

        Parameters
        ----------
        solver_history : dict
            ``{member name: solver history}``, as ``build_solver_history``
            returns.

        Returns
        -------
        dict
            ``{member name: {StateKey: value}}``, each member's final solver
            state as its ``update_final_state`` returns it.
        """
        return {
            name: self.members[name].update_final_state(solver_history[name])
            for name in self.order
        }

    def update_final_conditions(self, completed_state, time, solver_states,
                                output_history):
        """
        Each member's final conditions, with the whole system at the final
        point and every coupling pinned at what it carried there.

        Parameters
        ----------
        completed_state : dict
            ``{member name: final solver state}``, as
            ``update_final_state`` returns.
        time : numpy.ndarray
            Output times [s].
        solver_states : numpy.ndarray
            Combined solver vectors, shape ``(num_times, num_solver_states)``.
        output_history : dict
            ``{member name: output histories}``.

        Notes
        -----
        Each member's ``update_final_conditions`` sets its final outlets and
        elapsed time. The evaluation and event memos are cleared afterwards,
        because the members have been moved.
        """

        self._eval_key = None
        self._evaluate(time[-1], solver_states[-1])

        with self._frozen_couplings():
            for name in self.order:
                member = self.members[name]
                member.invalidate_inlet_cache()
                member.update_final_conditions(
                    completed_state[name], time, None, output_history[name])

        self._eval_key = None
        self._event_cache_key = None

    def build_dynamic_result(self, time, solver_history, output_history,
                             coupling_history):
        """
        Build and review each member's result, and the system's.

        Parameters
        ----------
        time : numpy.ndarray
            Output times [s].
        solver_history : dict
            ``{member name: solver history}``.
        output_history : dict
            ``{member name: output histories}``.
        coupling_history : dict
            ``{link label: {field: numpy.ndarray}}``.

        Returns
        -------
        ConcurrentResult
            The members' results by name, with the couplings.

        Notes
        -----
        Each member's result is built by its own ``build_dynamic_result``,
        stored as ``member.result`` and then handed to its own
        ``review_results``, as ``MultiPhaseVessel.retrieve_results`` does,
        so a crystallizer member's review of its trajectory, with any
        warning it raises, is not skipped.
        """

        results = {}

        for name in self.order:
            member = self.members[name]
            member.result = member.build_dynamic_result(
                time, solver_history[name], output_history[name])
            member.review_results(member.result)

        for name, member in self.members.items():
            results[name] = member.result

        return ConcurrentResult(time, results, coupling_history)

    # =================================================================
    # Flowsheet node: what SimulationExec and Connections read
    # =================================================================

    @property
    def entry(self):
        """
        Return the member a flowsheet feed arrives through.

        Returns
        -------
        str
            ``entry`` if one was given, otherwise the first member.
        """

        if self._entry is not None:
            return self._entry

        return next(iter(self.members))

    @property
    def exit(self):
        """
        Return the member whose outlet a flowsheet receives.

        Returns
        -------
        str or None
            ``exit`` if one was given; otherwise the last member, in
            evaluation order, whose outlet is not sent entirely round links
            (its ``product_fraction_of`` exceeds ``FRACTION_SUM_TOL``); None
            when every member's outlet is.

        Raises
        ------
        PharmaPyValueError
            From ``_evaluation_order``, if a requested order does not name
            every member exactly once.
        """

        if self._exit is not None:
            return self._exit

        order = (self.order if self.order is not None
                 else self._evaluation_order())

        for name in reversed(order):
            if self.product_fraction_of(name) > FRACTION_SUM_TOL:
                return name

        return None

    @property
    def product_fraction(self):
        """
        Return the share of the exit member's outlet that leaves the system.

        Returns
        -------
        float
            ``product_fraction_of(exit)`` [-]: above ``FRACTION_SUM_TOL``
            for the default exit, and as low as 0 for an ``exit`` given
            whose outlet links take entirely.

        Raises
        ------
        PharmaPyValueError
            If there is no exit member (``_exit_name``).
        """
        return self.product_fraction_of(self._exit_name())

    def _exit_name(self):
        """
        Return the exit member, refusing a system that discharges nothing.

        Returns
        -------
        str
            ``exit``.

        Raises
        ------
        PharmaPyValueError
            If every member's outlet is sent round a link.
        """

        name = self.exit

        if name is None:
            raise PharmaPyValueError(
                "Every member's outlet is sent round a link, so nothing "
                "leaves this ConcurrentVessel for a downstream unit to "
                "receive.")

        return name

    @property
    def oper_mode(self):
        """
        Return the operating mode the system discharges in.

        Returns
        -------
        str
            The members' mode when they share one, otherwise the exit
            member's (``outlet_oper_mode``): ``'Batch'``, ``'Semibatch'`` or
            ``'Continuous'``. Either way it is the discharging side's mode,
            which is what Connections takes a source's mode to be.

        Notes
        -----
        Members of different modes always leave an exit member: only a
        continuous member can send its whole outlet round links.
        """

        modes = {member.oper_mode for member in self.members.values()}

        if len(modes) == 1:
            return modes.pop()

        return self.outlet_oper_mode

    @property
    def inlet_oper_mode(self):
        """
        Return the operating mode the system receives in.

        Returns
        -------
        str
            The entry member's ``oper_mode``. Connections routes matter into
            the system by it rather than by ``oper_mode``, because the entry
            and exit members need not share a mode.
        """
        return self.members[self.entry].oper_mode

    @property
    def outlet_oper_mode(self):
        """
        Return the exit member's operating mode.

        Returns
        -------
        str
            The exit member's ``oper_mode``.

        Raises
        ------
        PharmaPyValueError
            If there is no exit member (``_exit_name``).
        """
        return self.members[self._exit_name()].oper_mode

    @property
    def is_continuous(self):
        """
        Return whether the system discharges a stream.

        Returns
        -------
        bool
            True when the exit member is continuous; Connections then hands
            a downstream unit the whole outlet trajectory, a flow [m**3/s],
            and otherwise the final holdup, an amount.

        Raises
        ------
        PharmaPyValueError
            If there is no exit member (``_exit_name``).
        """
        return self.outlet_oper_mode == 'Continuous'

    @property
    def names_states_in(self):
        """
        Return the inlet state names, in the vocabulary of NameAnalyzer.

        Returns
        -------
        list of str
            The entry member's ``names_states_in``.
        """
        return self.members[self.entry].names_states_in

    @property
    def names_states_out(self):
        """
        Return the outlet state names, in the vocabulary of NameAnalyzer.

        Returns
        -------
        list of str
            The exit member's ``names_states_out``.

        Raises
        ------
        PharmaPyValueError
            If there is no exit member (``_exit_name``).
        """
        return self.members[self._exit_name()].names_states_out

    def _entry_inlet_index(self):
        """
        Return the entry member's inlet connection a flowsheet feed takes.

        Returns
        -------
        int
            ``entry_inlet`` if one was given; otherwise the first inlet
            connection no link feeds, or the number of connections (a new
            one) when links feed them all.

        Raises
        ------
        PharmaPyValueError
            If ``entry_inlet`` is fed by a link.
        IndexError
            If ``entry_inlet`` is neither an inlet connection of the entry
            member nor the next new one.
        """

        member = self.members[self.entry]
        coupled = self._coupled_inlet_indices(self.entry)
        count = len(member.inlet_connections)

        if self._entry_inlet is not None:

            if self._entry_inlet in coupled:
                raise PharmaPyValueError(
                    f"entry_inlet {self._entry_inlet} of {self.entry} is fed "
                    "by a link; a flowsheet feed needs an inlet of its own.")

            if not 0 <= self._entry_inlet <= count:
                raise IndexError(
                    f"{self.entry} has {count} inlet connection(s); "
                    f"entry_inlet {self._entry_inlet} is out of range.")

            return self._entry_inlet

        for index in range(count):
            if index not in coupled:
                return index

        return count

    @property
    def Inlet(self):
        """
        Refuse to be read, as a MultiPhaseVessel's ``Inlet`` does.

        Raises
        ------
        AttributeError
            Always: ``Inlet`` only feeds the entry member. A member's feeds
            are its ``inlet_connections``.

        Notes
        -----
        SimulationExec's raw-material accounting finds the feeds it charges
        by reading a unit's ``Inlet``, and its initial charge by reading
        ``__original_phase__``. A ConcurrentVessel node offers neither, so
        ``GetRawMaterials`` and ``GetOPEX`` leave it out without a warning:
        no member's raw feed or initial charge is charged. ``GetStreamTable``
        still lists the node's outlet, its product. A MultiPhaseVessel node
        is left out in the same way; the gap is shared.
        """
        raise AttributeError(
            "Inlet is a convenience API for feeding the entry member; read "
            "inlet_connections on the member instead.")

    @Inlet.setter
    def Inlet(self, inlet):
        """
        Feed the entry member, leaving its linked inlets in place.

        Parameters
        ----------
        inlet : MixedStream or BaseStream, or a list or tuple of one
            The feed, as Connections hands a continuous or semibatch
            destination an upstream unit's outlet, with its flow [m**3/s]
            and any upstream trajectory it carries.

        Raises
        ------
        PharmaPyValueError
            If more than one stream, or none, is given, or from
            ``_entry_inlet_index``.
        IndexError
            From ``_entry_inlet_index``.

        Notes
        -----
        The stream gets the entry member's default connection
        (``MultiPhaseVessel.make_stream_connection``) at
        ``_entry_inlet_index``, replacing the connection there or appending
        one. The connections links feed are kept, so the recycle and every
        other coupling stay attached, and a repeated transfer replaces the
        feed the last one installed.
        """

        streams = inlet if isinstance(inlet, (list, tuple)) else [inlet]

        if len(streams) != 1:
            raise PharmaPyValueError(
                "A ConcurrentVessel takes one flowsheet feed, through its "
                f"entry member; got {len(streams)}.")

        member = self.members[self.entry]
        index = self._entry_inlet_index()

        connections = list(member.inlet_connections)
        connection = member.make_stream_connection(streams[0])

        if index == len(connections):
            connections.append(connection)
        else:
            connections[index] = connection

        member.inlet_connections = connections

        self._eval_key = None

    @property
    def Phases(self):
        """
        Return the entry member's phases, which a batch charge arrives into.

        Returns
        -------
        MixedPhase or None
            The entry member's ``Phases``.
        """
        return self.members[self.entry].Phases

    @Phases.setter
    def Phases(self, phases):
        """
        Charge the entry member, as Connections charges a batch unit.

        Parameters
        ----------
        phases : BasePhase, MixedPhase or sequence of BasePhase
            Passed to the entry member's ``Phases`` setter: a holdup [kg]
            transferred from an upstream unit supersedes the entry member's
            phase of each family it brings, anything else replaces its
            phases.
        """
        self.members[self.entry].Phases = phases
        self._eval_key = None

    @property
    def Outlet(self):
        """
        Return the exit member's outlet, less what links take from it.

        Returns
        -------
        MixedStream, BaseStream or MixedPhase
            The exit member's ``Outlet`` itself when no link takes any of it;
            otherwise a copy whose phases' ``vol_flow`` [m**3/s] is scaled
            by the share no link took, since a split leaves composition and
            temperature unchanged: ``product_fraction`` [-] before a solve,
            and after one the share at its last point
            (``product_share_history``), which follows a split the exit
            member's controller set.

        Raises
        ------
        PharmaPyValueError
            If there is no exit member (``_exit_name``).
        """

        name = self._exit_name()
        outlet = self.members[name].Outlet
        share = (self.product_fraction if self.result is None
                 else float(self.product_share_history(name)[-1]))  # [-]

        if share == 1.0:
            return outlet

        outlet = copy.deepcopy(outlet)
        phases = outlet if hasattr(outlet, 'Phases') else [outlet]

        for phase in phases:
            phase.updatePhase(vol_flow=phase.vol_flow * share)  # [m**3/s]

        return outlet

    @property
    def outputs(self):
        """
        Return the exit member's outlet trajectory, less what links take.

        Returns
        -------
        dict or None
            The exit member's ``outputs``, ``{name: numpy.ndarray}`` over
            ``result.time`` [s], with ``'vol_flow'`` [m**3/s] scaled by
            the share no link took at each point (``product_share_history``)
            [-] when links take part of the outlet; None before a solve.

        Raises
        ------
        PharmaPyValueError
            If there is no exit member (``_exit_name``).
        """

        name = self._exit_name()
        outputs = self.members[name].outputs

        if outputs is None:
            return None

        share = self.product_share_history(name)  # [-]

        if np.any(share != 1.0) and 'vol_flow' in outputs:
            outputs = dict(outputs)
            outputs['vol_flow'] = outputs['vol_flow'] * share  # [m**3/s]

        return outputs

    @property
    def states_di(self):
        """
        Return the combined solver states, in the shape the old units use.

        Returns
        -------
        dict or None
            ``{name: {'dim', 'units', 'type', 'depends_on'[, 'index']}}``
            for every solver state of the combined system, in solver order:
            each member's states under ``'<member>.<state>'``, in the
            member's units and of ``'type'`` ``'diff'`` or ``'alg'``, then
            in algebraic tear mode the tear states
            ``'tear[<link>].<field>'`` (``'alg'``, scaled [-]). None before
            ``compile_structure``, as on a MultiPhaseVessel.

        Notes
        -----
        ``Results.SimulationResult`` reads it to count a flowsheet unit's
        differential and algebraic equations.
        """

        if self.solver_state_collection is None:
            return None

        return {
            StateCollection.format_key(key): state.as_dict()
            for key, state in self.solver_state_collection.states.items()
        }

    def flatten_states(self):
        """
        Return the result, which needs no flattening.

        Returns
        -------
        ConcurrentResult or None
            ``result``. SimulationExec calls this after every solve. The old
            units stack their per-run state arrays here; a ConcurrentVessel,
            like a MultiPhaseVessel, already holds one array per state.
        """
        return self.result
