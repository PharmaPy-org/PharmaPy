"""How a ConcurrentVessel integrates its members: as each would be alone.

Scope: what the ConcurrentVessel takes from, or refuses in, its members and
backend. A single-member system must be the member solved on its own, bit
for bit (the fidelity anchor); the members' ``configure_solver`` requests
are merged into one for the whole system (``configure_solver``); their
declared absolute tolerances apply to their own states
(``solver_absolute_tolerances``); their results are reviewed
(``review_results``); members that override ``solve_unit`` or
``retrieve_results`` and links that would carry a QMOM population are
refused; the default backend is a vessel's; user input is refused with
PharmaPy errors; and a recycle that stops converging falls back to
algebraic tears on the configured DAE backend even when that backend has
already been compiled for the iterated layout.

Fixtures: the continuous reactors of ``test_concurrent_vessel.py``; the
supersaturated, crystal-free continuous crystallizer of
``test_outlet_flow_reporting.py``, built here with a chosen backend; the
crowded batch crystallizer of ``test_fvm_kernels.py``; and the moment and
QMOM continuous crystallizers of ``test_qmom_population_balance.py``. All
use the five-species ``tests/Flowsheet/data`` database. Construction and
configuration tests run without a solve. A reactor solve takes seconds and
a crystallizer solve about ten, nearly all of it in its nucleation burst.
The CVode and IDA cases need Assimulo.

Units: time [s], vol_flow [m**3/s], mass_conc [kg/m**3], temp [K],
x_grid [um], distribution [#/(um m**3 slurry)].
"""

import os
import warnings

import numpy as np
import pytest

from PharmaPy.ConcurrentVessel import ConcurrentVessel, StreamLink
from PharmaPy.CrystallizationKernels import ConstantKernel
from PharmaPy.Crystallizers_Refactored import ContinuousCrystallizer
from PharmaPy.Errors import (PharmaPyNonImplementedError,
                             PharmaPySpecificationError, PharmaPyTypeError,
                             PharmaPyValueError)
from PharmaPy.IntegratorBackends import ScipyBackend, default_integrator
from PharmaPy.Kinetics import CrystKinetics
from PharmaPy.Mechanisms import (MomentsPopulationBalance, OneDFVMMechanism,
                                 QMOMPopulationBalance)
from PharmaPy.Phases_Refactored import LiquidPhase, SolidPhase
from PharmaPy.ProcessControl_Refactored import ContinuousVesselController
from PharmaPy.Reactors_Refactored import ContinuousReactor
from PharmaPy.Streams_Refactored import LiquidStream
from PharmaPy.Utilities import CoolingWater
import test_concurrent_vessel as control
import test_fvm_kernels as kernels
import test_outlet_flow_reporting as reporting
import test_qmom_population_balance as qmom

# Long enough to cross the crystallizer's nucleation onset, which takes
# most of its steps in the first two seconds, and to reach steps longer
# than CVode's 1 s default cap (4 s by 100 s, measured), so that a lost
# request for the crystallizer's 10 s cap changes the trajectory. Reported
# every 10 s, which is all a bit-for-bit comparison needs.
IDENTITY_RUNTIME = 100.0  # [s]
IDENTITY_GRID = np.linspace(0.0, IDENTITY_RUNTIME, 11)  # [s]

# CVode's own step cap when nothing asks for another, which
# _AssimuloOptions.DEFAULT_OPTIONS declares.
CVODE_DEFAULT_CAP = 1.0  # [s]
# A cap the caller sets, unequal to the default and to the crystallizer's.
CALLER_CAP = 2.0  # [s]

# A per-state default unequal everywhere, so a tolerance put in the wrong
# slot shows: 1e-6, 2e-6, ... one per solver state.
DEFAULT_STEP = 1e-6  # [state units]

# Recycle of the fallback test: half of R02's outlet back to R01, as in
# tests/Flowsheet/test_concurrent_vessel_flowsheet.py. Each solve covers
# FALLBACK_RUNTIME; the second fails to iterate at its first evaluation, at
# 60 s, after R01's [A] has already fallen from 0.33 to 0.30 kmol/m**3 (0.27
# by 120 s, measured). Only final states are compared, so each solve
# reports at FALLBACK_POINTS points.
RECYCLE = 0.5  # [-]
FALLBACK_RUNTIME = 60.0  # [s]
FALLBACK_POINTS = 4
# The algebraic continuation and an uninterrupted iterated solve agree to
# integration error, which on each species may reach a few times the
# backends' default relative tolerance of 1e-6 (the two take different
# steps). Measured: 1.05e-6 at most, on the scarcest species, D.
FALLBACK_RTOL = 1e-5  # [-]

# Feed of the moment-form crystallizers, as fast as the QMOM module's
# steady MSMPR case, and how long their linked pair is solved.
MOMENT_FEED_MASS_FLOW = qmom.FAST_FEED  # [kg/s]
MOMENT_RUNTIME = 60.0  # [s]
# What the link carried and what the source reports are the same numbers.
# Measured: identical.
HANDOVER_RTOL = 1e-12  # [-]


def _crystallizer(integrator=None):
    """Return the supersaturated, crystal-free continuous crystallizer.

    Parameters
    ----------
    integrator : IntegratorBackend, optional
        The crystallizer's own backend; None leaves the vessel's default.

    Returns
    -------
    ContinuousCrystallizer
        As ``test_outlet_flow_reporting._continuous_crystallizer``: fed with
        its own liquid, level held by its outlet, temperature held at
        ``reporting.TEMP``, a FVM population on ``reporting.X_GRID``.
    """
    unit = ContinuousCrystallizer(
        integrator=integrator, h_conv=reporting.H_CONV,
        diam=reporting.DIAMETER,
        controller=ContinuousVesselController(
            temp_func=lambda t: reporting.TEMP))

    solid = SolidPhase(reporting.DATA_PATH, mass=0.0,
                       mass_frac=[0, 0, 1, 0, 0])
    solid.mechanisms = OneDFVMMechanism(
        solid, target_components='C', solvent_name='solvent',
        x_grid=reporting.X_GRID,
        distrib_init=np.zeros_like(reporting.X_GRID))

    unit.Phases = [LiquidPhase(reporting.DATA_PATH, temp=reporting.TEMP,
                               mass_conc=reporting.CONC,
                               vol=reporting.VOLUME, name_solv='solvent'),
                   solid]
    unit.CrystKinetics = CrystKinetics(
        reporting.SOLUBILITY, nucl_prim=reporting.NUCL_PRIM,
        nucl_sec=reporting.NUCL_SEC, growth=reporting.GROWTH,
        dissolution=reporting.DISSOLUTION)
    unit.Inlet = LiquidStream(reporting.DATA_PATH, temp=reporting.TEMP,
                              mass_conc=reporting.CONC,
                              vol_flow=reporting.FEED_VOLFLOW,
                              name_solv='solvent')
    unit.Utility = CoolingWater(mass_flow=reporting.UTILITY_FLOW,
                                temp_in=reporting.TEMP)

    return unit


def _reactor(integrator=None, fed=True, vessel_cls=ContinuousReactor):
    """Return a continuous reactor of ``test_concurrent_vessel.py``.

    Parameters
    ----------
    integrator : IntegratorBackend, optional
        The reactor's own backend; None leaves the vessel's default.
    fed : bool, optional
        Give it its own fresh feed. Default True.
    vessel_cls : type, optional
        ContinuousReactor or a subclass of it.

    Returns
    -------
    ContinuousReactor
        Level held by its outlet, temperature held at ``control.TEMP``.
    """
    return control._reactor(control._level_and_temperature(), fed=fed,
                            integrator=integrator, vessel_cls=vessel_cls)


def _scipy():
    """Return the SciPy backend a vessel gets without Assimulo: LSODA."""
    return ScipyBackend(method='LSODA')


def _cvode():
    """Return a CVode backend with its default options.

    Skips when Assimulo is not installed.
    """
    pytest.importorskip('assimulo', reason='AssimuloBackend needs assimulo')
    from PharmaPy.IntegratorBackends import AssimuloBackend

    return AssimuloBackend()


def _ida():
    """Return an IDA backend with its default options.

    Skips when Assimulo is not installed.
    """
    pytest.importorskip('assimulo',
                        reason='AssimuloDAEBackend needs assimulo')
    from PharmaPy.IntegratorBackends import AssimuloDAEBackend

    return AssimuloDAEBackend()


def _result_fields(result):
    """Return every numeric field of a DynamicResult.

    Parameters
    ----------
    result : DynamicResult
        A solved member's result.

    Returns
    -------
    dict
        ``{field name: numpy.ndarray}`` over the result's times, in each
        field's own units, the times included.
    """
    fields = {}

    for name, value in vars(result).items():
        if name in ('di_states', 'di_fstates'):
            continue

        fields[name] = np.asarray(value, dtype=float)

    return fields


def _compiled(cv):
    """Compile a system's structure and its backend's solver, unsolved.

    Parameters
    ----------
    cv : ConcurrentVessel
        The system.

    Returns
    -------
    IntegratorBackend
        ``cv.integrator``, compiled for ``cv``; ``configure_solver`` has
        run.
    """
    cv.compile_structure()
    cv.integrator.compile_integrator(cv, verbose=False)

    return cv.integrator


# ---------------------------------------------------------------------------
# The fidelity anchor
# ---------------------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.parametrize('make_backend', [
    _scipy, pytest.param(_cvode, marks=pytest.mark.assimulo),
], ids=['scipy', 'cvode'])
@pytest.mark.parametrize('build', [_reactor, _crystallizer],
                         ids=['reactor', 'crystallizer'])
def test_a_single_member_is_the_unit_solved_alone(make_backend, build):
    """One member, no links: the very numbers of a standalone solve.

    The ConcurrentVessel hands the backend the member's own state vector,
    asks for the member's own linear solver and step cap, applies its own
    absolute tolerances and replays it with the same steps, so every field
    of the result agrees bit for bit, times included.
    """
    alone = build(make_backend())
    alone.solve_unit(time_grid=IDENTITY_GRID, verbose=False)

    member = build()
    cv = ConcurrentVessel({'U01': member}, integrator=make_backend())
    cv.solve_unit(time_grid=IDENTITY_GRID, verbose=False)

    ours = _result_fields(member.result)
    theirs = _result_fields(alone.result)

    assert list(ours) == list(theirs)

    for name in theirs:
        np.testing.assert_array_equal(ours[name], theirs[name],
                                      err_msg=name)


# ---------------------------------------------------------------------------
# The members' solver requests
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_a_crystallizer_member_asks_for_dense_and_its_step_cap():
    """The crystallizer's own requests reach the system's backend."""
    backend = _scipy()
    cv = ConcurrentVessel({'CR01': _crystallizer()}, integrator=backend)

    cv.compile_structure()
    cv.configure_solver()

    assert backend.linear_solver == 'dense'
    assert (backend.max_step_request
            == ContinuousCrystallizer.NUCLEATION_STEP_CAP)


@pytest.mark.assimulo
@pytest.mark.parametrize('members, options, expected_request, expected_cap', [
    ({'CR01': _crystallizer}, None,
     ContinuousCrystallizer.NUCLEATION_STEP_CAP,
     ContinuousCrystallizer.NUCLEATION_STEP_CAP),
    ({'R01': _reactor, 'R02': _reactor}, None, None, CVODE_DEFAULT_CAP),
    ({'CR01': _crystallizer, 'R01': _reactor}, None, CVODE_DEFAULT_CAP,
     CVODE_DEFAULT_CAP),
    ({'CR01': _crystallizer}, {'maxh': CALLER_CAP},
     ContinuousCrystallizer.NUCLEATION_STEP_CAP, CALLER_CAP),
], ids=['crystallizer', 'reactors', 'crystallizer_and_reactor',
        'caller_cap'])
def test_the_compiled_cvode_solver_takes_the_merged_requests(
        members, options, expected_request, expected_cap):
    """CVode ends up with the step cap the merge and its precedence give.

    A crystallizer alone asks for and gets its 10 s; reactors ask for
    nothing, so they leave CVode's 1 s default and make no request; a
    reactor beside a crystallizer would get 1 s standalone, the tighter cap,
    which is what the system asks for; an explicit maxh of the caller
    outranks the request.
    """
    pytest.importorskip('assimulo')
    from PharmaPy.IntegratorBackends import AssimuloBackend

    backend = AssimuloBackend(options=options)
    cv = ConcurrentVessel({name: build() for name, build in members.items()},
                          integrator=backend)

    solver = _compiled(cv)._solver

    assert backend.max_step_request == expected_request
    assert solver.maxh == pytest.approx(expected_cap)

    if any(name.startswith('CR') for name in members):
        assert backend.linear_solver == 'dense'
        assert solver.linear_solver == 'DENSE'
    else:
        assert backend.linear_solver is None


@pytest.mark.unit
def test_a_member_without_a_request_does_not_cap_scipy():
    """SciPy applies no cap of its own, so only the crystallizer's counts."""
    backend = _scipy()
    cv = ConcurrentVessel({'CR01': _crystallizer(), 'R01': _reactor()},
                          integrator=backend)

    cv.compile_structure()
    cv.configure_solver()

    assert (backend.max_step_request
            == ContinuousCrystallizer.NUCLEATION_STEP_CAP)
    assert 'max_step' not in backend.translate_options()


def _recycle_pair(**kwargs):
    """Return R01 -> R02 with RECYCLE of R02's outlet back to R01.

    Parameters
    ----------
    **kwargs
        Passed to ConcurrentVessel.

    Returns
    -------
    ConcurrentVessel
        Unsolved; R01 has its own feed, R02 none.
    """
    return ConcurrentVessel(
        {'R01': _reactor(), 'R02': _reactor(fed=False)},
        [StreamLink('R01', 'R02'),
         StreamLink('R02', 'R01', fraction=RECYCLE)],
        **kwargs)


@pytest.mark.unit
@pytest.mark.parametrize('tear_mode, expected', [
    ('algebraic', 'dense'), ('iterate', None),
], ids=['algebraic', 'iterate'])
def test_algebraic_tears_ask_for_a_dense_solver(tear_mode, expected):
    """Tear states make a Newton system of their own: solved densely.

    The reactors ask for nothing, so iterated tears leave the backend's
    solver alone.
    """
    backend = _scipy()
    cv = _recycle_pair(tear_mode=tear_mode, integrator=backend)

    cv.compile_structure()
    cv.configure_solver()

    assert backend.linear_solver == expected


class _FailingConfiguration(ContinuousReactor):
    """A reactor whose solver configuration fails after asking for dense."""

    def configure_solver(self):
        """Ask for a dense solver, then fail.

        Raises
        ------
        RuntimeError
            Always, with the message 'configuration failed'.
        """
        self.integrator.set_linear_solver('dense')
        raise RuntimeError('configuration failed')


@pytest.mark.unit
def test_members_keep_their_own_integrators():
    """Each member's own backend is back in place, even after a failure."""
    reactor_backend = _scipy()
    crystallizer_backend = _scipy()
    reactor = _reactor(reactor_backend)
    crystallizer = _crystallizer(crystallizer_backend)

    cv = ConcurrentVessel({'R01': reactor, 'CR01': crystallizer},
                          integrator=_scipy())
    cv.compile_structure()
    cv.configure_solver()

    assert reactor.integrator is reactor_backend
    assert crystallizer.integrator is crystallizer_backend
    # The member's request went to the system, not to its own backend.
    assert crystallizer_backend.linear_solver is None
    assert crystallizer_backend.max_step_request is None

    failing_backend = _scipy()
    failing = _reactor(failing_backend, vessel_cls=_FailingConfiguration)

    cv = ConcurrentVessel({'R01': failing}, integrator=_scipy())
    cv.compile_structure()

    with pytest.raises(RuntimeError, match='configuration failed'):
        cv.configure_solver()

    assert failing.integrator is failing_backend
    assert failing_backend.linear_solver is None


# ---------------------------------------------------------------------------
# The members' absolute tolerances
# ---------------------------------------------------------------------------


def _expected_tolerances(cv, default):
    """Return the tolerances the declarations call for, state by state.

    Parameters
    ----------
    cv : ConcurrentVessel
        Compiled system.
    default : numpy.ndarray
        One default per combined solver state [state units].

    Returns
    -------
    numpy.ndarray
        ``OneDFVMMechanism.DEFAULT_ABS_TOL`` [#/(um m**3 slurry)] on each
        crystallizer member's number density, found by its prefixed name,
        and ``default`` everywhere else, tear states included.
    """
    collection = cv.solver_state_collection
    expected = np.array(default, dtype=float)

    for key in collection.keys:
        member, _, state = key.name.partition('.')

        if member.startswith('CR') and state == 'distrib':
            expected[collection.slices[key]] = (
                OneDFVMMechanism.DEFAULT_ABS_TOL)

    return expected


@pytest.mark.unit
@pytest.mark.parametrize('order', [['R01', 'CR01'], ['CR01', 'R01']],
                         ids=['reactor_first', 'crystallizer_first'])
def test_tolerances_are_the_members_own_in_joint_order(order):
    """Each member's declared tolerances land on its own states."""
    cv = ConcurrentVessel({'R01': _reactor(), 'CR01': _crystallizer()},
                          integrator=_scipy(), order=order)
    cv.compile_structure()

    dim = cv.solver_state_collection.dim
    default = DEFAULT_STEP * np.arange(1, dim + 1)  # [state units]

    tolerances = cv.solver_absolute_tolerances(default)

    assert cv.order == order
    np.testing.assert_array_equal(tolerances,
                                  _expected_tolerances(cv, default))
    assert np.count_nonzero(
        tolerances == OneDFVMMechanism.DEFAULT_ABS_TOL) == len(
            reporting.X_GRID)


@pytest.mark.unit
def test_algebraic_tear_states_take_the_default():
    """A tear carrying a distribution is not given the member's tolerance."""
    cv = ConcurrentVessel(
        {'CR01': _crystallizer(), 'CR02': _crystallizer()},
        [StreamLink('CR01', 'CR02', inlet=0),
         StreamLink('CR02', 'CR01', fraction=RECYCLE)],
        integrator=_scipy(), tear_mode='algebraic')
    cv.compile_structure()

    collection = cv.solver_state_collection
    tear_keys = [key for key in collection.keys
                 if key.name.startswith('tear[')]
    assert 'tear[CR02->CR01].distrib' in [key.name for key in tear_keys]

    default = DEFAULT_STEP * np.arange(1, collection.dim + 1)
    tolerances = cv.solver_absolute_tolerances(default)

    np.testing.assert_array_equal(tolerances,
                                  _expected_tolerances(cv, default))


@pytest.mark.unit
def test_no_declaration_leaves_the_backend_its_own_tolerance():
    """Reactors declare none, so the backend keeps its own setting."""
    cv = _recycle_pair(integrator=_scipy())
    cv.compile_structure()

    assert cv.solver_absolute_tolerances(DEFAULT_STEP) is None


# ---------------------------------------------------------------------------
# The members' results
# ---------------------------------------------------------------------------


def _crowding_backend():
    """Return the LSODA backend of ``test_fvm_kernels``' crowded case.

    Returns
    -------
    ScipyBackend
        LSODA at ``kernels.SOLVER_TOL`` and ``kernels.SOLVER_ATOL``.
    """
    return ScipyBackend(method='LSODA',
                        options={'rtol': kernels.SOLVER_TOL,
                                 'atol': kernels.SOLVER_ATOL})


def _crowded_crystallizer():
    """Return the batch crystallizer whose last size class gets crowded.

    Its own backend is ``_crowding_backend()``.

    Returns
    -------
    BatchCrystallizer
        ``test_fvm_kernels``' short-grid agglomeration case: crystals up to
        ``SEED_MAX_SIZE`` on ``CROWDED_NUM_CELLS`` cells ending at
        ``CROWDED_TOP``, where agglomeration to tau = 10 leaves 0.187 % of
        the crystal volume in the last cell.
    """
    sizes = np.geomspace(1.0, kernels.CROWDED_TOP,
                         kernels.CROWDED_NUM_CELLS)  # [um]
    counts = np.where(sizes <= kernels.SEED_MAX_SIZE,
                      kernels._spread_counts(sizes), 0.0)  # [#/m**3]
    beta = kernels.FINAL_TAU / (np.sum(counts) * kernels.RUNTIME)  # [m**3/s]
    vessel, _, _ = kernels._build(counts, ConstantKernel(beta), sizes=sizes,
                                  integrator=_crowding_backend())

    return vessel


def _crowding_reports(solve):
    """Run a solve and return the crowded-last-cell warnings it raised.

    Parameters
    ----------
    solve : callable
        Runs the solve.

    Returns
    -------
    list of warnings.WarningMessage
        The warnings naming the last size class.
    """
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        solve()

    return [warning for warning in caught
            if 'last size class held' in str(warning.message)]


@pytest.mark.integration
def test_a_member_result_is_reviewed_as_a_standalone_one():
    """A crystallizer member's crowded last cell is reported.

    The ConcurrentVessel builds each member's result itself; the review the
    member's retrieve_results would have run still runs, once, in the same
    words as after a standalone solve, attributed to the caller.
    """
    alone = _crowded_crystallizer()
    standalone = _crowding_reports(
        lambda: alone.solve_unit(runtime=kernels.RUNTIME, verbose=False))
    assert len(standalone) == 1

    cv = ConcurrentVessel({'CR01': _crowded_crystallizer()},
                          integrator=_crowding_backend())
    reports = _crowding_reports(
        lambda: cv.solve_unit(runtime=kernels.RUNTIME, verbose=False))

    assert len(reports) == 1
    assert reports[0].category is RuntimeWarning
    assert str(reports[0].message) == str(standalone[0].message)
    assert os.path.samefile(reports[0].filename, __file__)


# ---------------------------------------------------------------------------
# Members and links that are refused
# ---------------------------------------------------------------------------


class _GuardedSolve(ContinuousReactor):
    """A reactor that adds a step to solve_unit."""

    def solve_unit(self, runtime=None, time_grid=None, **kwargs):
        """Solve as a MultiPhaseVessel does.

        Parameters
        ----------
        runtime : float, optional
            Duration [s].
        time_grid : array-like, optional
            Output times [s].
        **kwargs
            Passed on.

        Returns
        -------
        tuple
            ``(time, states)``.
        """
        return super().solve_unit(runtime=runtime, time_grid=time_grid,
                                  **kwargs)


class _CheckedResults(ContinuousReactor):
    """A reactor that adds a step to retrieve_results."""

    def retrieve_results(self, time, solver_states):
        """Store the result as a MultiPhaseVessel does.

        Parameters
        ----------
        time : array-like
            Output times [s].
        solver_states : numpy.ndarray
            Solver states at those times.

        Returns
        -------
        DynamicResult
            The result.
        """
        return super().retrieve_results(time, solver_states)


@pytest.mark.unit
@pytest.mark.parametrize('cls, method', [
    (_GuardedSolve, 'solve_unit'), (_CheckedResults, 'retrieve_results'),
], ids=['solve_unit', 'retrieve_results'])
def test_a_member_whose_bypassed_method_is_overridden_is_refused(cls,
                                                                  method):
    """What the override adds would be skipped, so the member is refused."""
    with pytest.raises(PharmaPySpecificationError,
                       match=rf"Member 'R02' is a {cls.__name__}, which "
                             rf"overrides MultiPhaseVessel\.{method}"):
        ConcurrentVessel({'R01': _reactor(),
                          'R02': _reactor(vessel_cls=cls)})


@pytest.mark.unit
def test_a_member_overriding_other_methods_is_accepted():
    """The crystallizer overrides configure_solver and review_results only."""
    cv = ConcurrentVessel({'CR01': _crystallizer(), 'R01': _reactor()},
                          integrator=_scipy())

    assert list(cv.members) == ['CR01', 'R01']


def _moment_crystallizer(mechanism_cls):
    """Return a continuous crystallizer carrying its crystals as moments.

    Parameters
    ----------
    mechanism_cls : type
        ``MomentsPopulationBalance`` or ``QMOMPopulationBalance``.

    Returns
    -------
    ContinuousCrystallizer
        ``test_qmom_population_balance``' crystal-free crystallizer with
        size-independent growth, fed with its own liquid at
        ``MOMENT_FEED_MASS_FLOW``.
    """
    vessel, _, _ = qmom._build(np.zeros(qmom.NUM_MOM), None,
                               mechanism_cls=mechanism_cls,
                               vessel_cls=ContinuousCrystallizer,
                               feed_mass_flow=MOMENT_FEED_MASS_FLOW,
                               integrator=_scipy())
    return vessel


@pytest.mark.unit
@pytest.mark.parametrize('source_cls, sink_cls, direction, member', [
    (QMOMPopulationBalance, MomentsPopulationBalance, 'out of', 'U01'),
    (MomentsPopulationBalance, QMOMPopulationBalance, 'into', 'U02'),
], ids=['qmom_source', 'qmom_sink'])
def test_a_link_carrying_a_qmom_population_is_refused(source_cls, sink_cls,
                                                      direction, member):
    """QMOM has never been exercised over a link, either way."""
    members = {'U01': _moment_crystallizer(source_cls),
               'U02': _moment_crystallizer(sink_cls)}

    with pytest.raises(PharmaPyNonImplementedError,
                       match=rf"Link U01->U02 would carry a crystal "
                             rf"population {direction} {member}, which "
                             rf"carries its crystals with "
                             rf"QMOMPopulationBalance"):
        ConcurrentVessel(members, [StreamLink('U01', 'U02', inlet=0)])


class _UnlinkedMoments(MomentsPopulationBalance):
    """Moments that declare, as QMOM does, that they cannot cross a link."""

    refuses_linked_crystals = True


@pytest.mark.unit
def test_a_link_is_refused_by_what_the_mechanism_declares():
    """The vessel asks the mechanism; it does not test for a class."""
    members = {'U01': _moment_crystallizer(MomentsPopulationBalance),
               'U02': _moment_crystallizer(_UnlinkedMoments)}

    with pytest.raises(PharmaPyNonImplementedError,
                       match=r"into U02, which carries its crystals with "
                             r"_UnlinkedMoments"):
        ConcurrentVessel(members, [StreamLink('U01', 'U02', inlet=0)])


@pytest.mark.unit
def test_a_liquid_link_into_a_qmom_crystallizer_is_accepted():
    """A reactor's outlet carries no population, as any liquid feed."""
    cv = ConcurrentVessel(
        {'R01': _reactor(),
         'U02': _moment_crystallizer(QMOMPopulationBalance)},
        [StreamLink('R01', 'U02')], integrator=_scipy())

    assert [link.label for link in cv.links] == ['R01->U02']


@pytest.mark.integration
def test_a_moment_population_still_crosses_a_link():
    """The moments a source holds are what its linked sink receives."""
    source = _moment_crystallizer(MomentsPopulationBalance)
    cv = ConcurrentVessel(
        {'U01': source,
         'U02': _moment_crystallizer(MomentsPopulationBalance)},
        [StreamLink('U01', 'U02', inlet=0)], integrator=_scipy())

    cv.solve_unit(runtime=MOMENT_RUNTIME, verbose=False)

    carried = cv.result.couplings['U01->U02']['mu_n']
    held = np.maximum(np.asarray(source.result.mu_n_solid0), 0.0)

    assert np.max(held[-1]) > 0.0  # crystals were made and handed on
    np.testing.assert_allclose(carried, held, rtol=HANDOVER_RTOL)


# ---------------------------------------------------------------------------
# Defaults and user input
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_the_default_backend_is_the_one_a_vessel_gets():
    """Without an integrator, the system gets default_integrator()'s."""
    expected = default_integrator()
    cv = ConcurrentVessel({'R01': _reactor()})

    assert type(cv.integrator) is type(expected)
    assert (getattr(cv.integrator, 'method', None)
            == getattr(expected, 'method', None))


@pytest.mark.unit
@pytest.mark.parametrize('arguments, error, message', [
    ({'members': []}, PharmaPyTypeError, 'non-empty dict'),
    ({'members': {'1R': 'reactor'}}, PharmaPyValueError,
     'not a valid identifier'),
    ({'members': {'R01': 'reactor'}}, PharmaPyTypeError,
     'built on MultiPhaseVessel'),
    ({'tear_mode': 'newton'}, PharmaPyValueError, 'tear_mode must be'),
    ({'max_tear_sweeps': 0}, PharmaPyValueError, 'at least 1'),
    ({'wegstein_bounds': (0.0, -1.0)}, PharmaPyValueError, r'\(low, high\)'),
    ({'links': [('R01', 'R01')]}, PharmaPyValueError, 'cannot feed itself'),
    ({'links': [('R01', 'R02', 1.5)]}, PharmaPyValueError,
     r'must be in \[0, 1\]'),
], ids=['members_not_a_dict', 'name', 'member_type', 'tear_mode',
        'sweeps', 'wegstein', 'self_feed', 'fraction'])
def test_invalid_input_raises_pharmapy_errors(arguments, error, message):
    """User input is refused with PharmaPy's own error classes."""
    kwargs = {'members': {'R01': _reactor(), 'R02': _reactor(fed=False)}}
    kwargs.update(arguments)

    with pytest.raises(error, match=message):
        ConcurrentVessel(**kwargs)


# ---------------------------------------------------------------------------
# Falling back to algebraic tears on an already compiled DAE backend
# ---------------------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.assimulo
def test_the_fallback_recompiles_a_dae_backend_already_in_use():
    """The configured IDA backend is recompiled for the tear states.

    The first solve iterates the recycle on IDA, which leaves that backend
    compiled for the iterated layout. The continued solve, allowed one sweep
    per evaluation, cannot converge it, falls back to algebraic tears on the
    same backend and must compile it afresh for the longer state vector,
    then resume where the first solve ended.
    """
    first = np.linspace(0.0, FALLBACK_RUNTIME, FALLBACK_POINTS)  # [s]
    backend = _ida()
    cv = _recycle_pair(integrator=backend)
    cv.solve_unit(time_grid=first, verbose=False)
    iterated_dim = cv.solver_state_collection.dim

    cv.max_tear_sweeps = 1

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        cv.solve_unit(time_grid=first + FALLBACK_RUNTIME, verbose=False)

    fallbacks = [warning for warning in caught
                 if issubclass(warning.category, RuntimeWarning)
                 and 'algebraic states on AssimuloDAEBackend'
                 in str(warning.message)]
    assert len(fallbacks) == 1

    assert cv.integrator is backend
    assert cv.active_tear_mode == 'algebraic'
    assert cv.solver_state_collection.dim > iterated_dim
    assert cv.result.time[0] == pytest.approx(FALLBACK_RUNTIME)
    assert cv.result.time[-1] == pytest.approx(2 * FALLBACK_RUNTIME)

    reference = _recycle_pair(integrator=_ida())
    reference.solve_unit(
        time_grid=np.linspace(0.0, 2 * FALLBACK_RUNTIME,
                              2 * FALLBACK_POINTS - 1),
        verbose=False)

    for name in ('R01', 'R02'):
        np.testing.assert_allclose(
            np.asarray(cv[name].result.mole_conc_liquid0)[-1],
            np.asarray(reference[name].result.mole_conc_liquid0)[-1],
            rtol=FALLBACK_RTOL)
