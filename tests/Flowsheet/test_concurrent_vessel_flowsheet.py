"""ConcurrentVessel stages: several flowsheet units integrated as one system.

Staged like ``test_flowsheet_refactored.py`` and built from its units, so
that a failure here is attributable to the coupling rather than to the unit
models:

    Stage 1  R01 -> R02 solved concurrently == the same pair through
             SimulationExec
    Stage 2  a recycle, converged inside the right-hand side: mass closes,
             levels hold, the recycled flow is the share asked for
    Stage 3  the same recycle with the members listed the other way round,
             so the loop is torn on the other link
    Stage 4  the recycle as algebraic states on a DAE backend == iterated
    Stage 5  iteration that cannot converge: refused on an ODE-only backend,
             restarted with algebraic tears when a DAE backend is supplied
    Stage 7  crystallizer pairs, whose link carries a size distribution ==
             SimulationExec
    Stage 10 a crystallizer recycle, whose tear carries a size distribution:
             exact recycle, either tear, iterated or algebraic

Control across units, across a pair and in a cascade, is tested in
``tests/test_concurrent_vessel.py``. Every vessel's backend comes from
``test_flowsheet_refactored.make_integrator`` (CVode capped at 10 s, or
SciPy under ``PHARMAPY_BACKEND=scipy``); the DAE stages use IDA with the same
cap. Every run is as short as its checks allow, and each setting says what
still happens in it. A reactor solve takes seconds. A crystallizer solve
costs about the same whatever its length, almost all of it spent in the
nucleation burst of its first two seconds, so the crystallizer stages take
up to a minute each and the module about six minutes on a busy workstation.

Units: time [s], vol [m**3], vol_flow [m**3/s], mass [kg], mass_flow
[kg/s], mole_conc [kmol/m**3], distribution [#/(um m**3 slurry)].
"""

import importlib.util
import warnings

import numpy as np
import pytest
from scipy.integrate import trapezoid

import test_flowsheet_refactored as fr
from PharmaPy.ConcurrentVessel import (ConcurrentVessel, StreamLink,
                                       TearConvergenceError)
from PharmaPy.IntegratorBackends import ScipyBackend
from PharmaPy.Mechanisms import OneDFVMMechanism
from PharmaPy.SimExec import SimulationExec

HAS_ASSIMULO = importlib.util.find_spec("assimulo") is not None
pytestmark = [
    pytest.mark.assimulo,
    pytest.mark.integration,
    pytest.mark.slow,
    pytest.mark.skipif(
        not HAS_ASSIMULO,
        reason="assimulo is not installed; solver-backed integration tests "
               "skipped",
    ),
]

# Stage 1 runs ten minutes: R02's [A] falls from 0.33 to 0.12 kmol/m**3 as
# it follows R01's outlet, so both solves cross the reactions' main
# transient.
PAIR_RUN = 600.0  # [s]

# Half of R02's outlet goes back to R01.
RECYCLE = 0.5  # [-]
# The recycle stages also run ten minutes. The level loops' coupled start-up
# settles within the first 200 s; afterwards the recycle carries about the
# feed back (1.06 of it at the end), doubling R02's discharge, and the tear
# takes 3.2 sweeps per evaluation on average, 13 at most (measured). The
# output is every 2 s through the start-up, so that the trapezoidal rule of
# _mass_closure resolves it, and every 10 s after: reported at the
# integrator's own steps instead, the start-up's quadrature error alone
# reached 2.3e-4 of the feed over a 30-minute run (measured).
RECYCLE_RUN = 600.0  # [s]
STARTUP = 200.0  # [s]
STARTUP_OUTPUT_STEP = 2.0  # [s]
LATER_OUTPUT_STEP = 10.0  # [s]
RECYCLE_GRID = np.concatenate([
    np.arange(0.0, STARTUP, STARTUP_OUTPUT_STEP),
    np.arange(STARTUP, RECYCLE_RUN + LATER_OUTPUT_STEP / 2,
              LATER_OUTPUT_STEP)])  # [s]
# At steady state R02 discharges twice the feed and half of it returns: the
# feed again. Half of that shows the recycle at work. Measured: 1.06.
RECYCLE_MIN_FEED_SHARE = 0.5  # [-]

# Two solves of the same pair on the same integrator settings, which differ
# only in how the units are coupled (stage 1, against SimulationExec) or in
# the evaluation order (stage 3), agree to the integrators' default relative
# tolerance of 1e-6. Measured: 2.5e-10 (R01) and 4.8e-10 (R02) in stage 1,
# 2.2e-9 in stage 3.
SAME_SOLVER_RTOL = 1e-6  # [-]
# The algebraic recycle on IDA against the iterated one on CVode: two
# integrators, each at the default relative tolerance of 1e-6, may differ
# by a few times it. Measured: 2.1e-9 in stages 4 and 5. Dropping the
# recycle would move the final composition by 1.1e-4 (measured), so the
# comparisons cannot pass with a recycle that does nothing.
CROSS_SOLVER_RTOL = 1e-5  # [-]
# What a link carried and what its source reports discharging are the same
# numbers when no tear lies between them. Measured: identical.
HANDOVER_RTOL = 1e-12  # [-]
# Set to catch a leak, not integration error. R02 discharges twice the
# feed, so a recycled share off by 5e-5 already unbalances 1e-4 of it.
# Measured: 4.0e-6 for the iterated recycle on CVode, 5.1e-6 for the
# algebraic one on IDA.
MASS_CLOSURE_TOL = 1e-4  # [-], share of the feed over the run
# The level controllers hold each vessel's volume to 0.1 %. Measured, still
# settling at the end of the run: R01 drifts 1.4e-4, R02 1.3e-4.
LEVEL_DRIFT_TOL = 1e-3  # [-]

# Stage 7 runs ten minutes. U01 nucleates within milliseconds and sends
# crystals downstream from then on; U02 ends holding 3.4e10 (continuous) or
# 2.1e8 (semibatch) #/(um m**3) at its largest class (measured). The
# sequential U02 follows U01's outlet interpolated between U01's recorded
# steps through that burst, whose share of what U02 holds shrinks as the run
# goes on: at 300 s the semibatch gap below was still 7.5e-4. The concurrent
# solve and the sequential U02 report on a 50 s grid, since only their final
# state is compared; the sequential U01 reports every step, which is what
# U02 interpolates.
CRYST_PAIR_RUN = 600.0  # [s]
CRYST_PAIR_GRID = np.linspace(0.0, CRYST_PAIR_RUN, 13)  # [s]
# A crystallizer fed by another, concurrently against sequentially, final
# state. Measured: liquid 1.7e-7 and distribution 3.0e-5 (continuous ->
# continuous), liquid 8.4e-7 and distribution 9.9e-5 (continuous ->
# semibatch).
CRYST_PAIR_RTOL = 1e-3  # [-]

# The crystallizer recycle: half of CR02's slurry goes back to CR01, from a
# crystal-free start. Its cost is the nucleation burst: about 300 CVode
# steps in the first two seconds whatever the run, each paying several
# joint evaluations of both crystallizers, a tear iterated to convergence
# in each. A minute covers the burst, the outlet throttling that comes with
# it and the recycle carrying crystals afterwards.
CRYST_RECYCLE = 0.5  # [-]
CRYST_RUN = 60.0  # [s]
# Eight size classes over the case-study range instead of 35: each joint
# Jacobian needs one evaluation per state, and the coarser grid cut the
# evaluations of the burst 2.2-fold (measured). It still nucleates 2.5e10
# #/(um m**3) within milliseconds, and the positivity limiter still
# throttles CR02's outlet, by up to 39 % between 0.3 and 2 s (measured).
CRYST_RECYCLE_X_GRID = np.geomspace(1.0, 1500.0, num=8)  # [um]
# Output log-spaced from 1 ms, so the replayed flows the recycle check
# compares sample the throttled outlet (at 0.50, 0.81 and 1.31 s).
CRYST_RECYCLE_GRID = np.concatenate([
    [0.0], np.geomspace(1e-3, CRYST_RUN, 24)])  # [s]
# Other tear, or algebraic tears on IDA, against the iterated recycle: the
# runs cross the nucleation burst on different integration paths. Measured:
# 1.7e-5 (other tear) and 8.1e-6 (algebraic), on the distributions.
CRYST_RECYCLE_RTOL = 1e-4  # [-]

# Floor of rel's denominator: far below any value compared here, so it only
# keeps a reference of zeros from dividing by zero.
REL_DENOMINATOR_FLOOR = 1e-30  # [units of the values compared]


def rel(ours, reference):
    """Return the largest difference relative to the largest reference value.

    Parameters
    ----------
    ours, reference : array-like
        Values of the same shape, in the same units.

    Returns
    -------
    float
        ``max|ours - reference| / max|reference|`` [-]; the denominator is
        floored at ``REL_DENOMINATOR_FLOOR``.
    """
    ours = np.asarray(ours, dtype=float)
    reference = np.asarray(reference, dtype=float)

    return float(np.max(np.abs(ours - reference))
                 / max(np.max(np.abs(reference)), REL_DENOMINATOR_FLOOR))


def make_dae_integrator():
    """Return an IDA backend capped like ``fr.make_integrator``'s.

    Returns
    -------
    AssimuloDAEBackend
        With ``maxh`` = ``fr.MAX_STEP`` [s].
    """
    pytest.importorskip("assimulo", reason="AssimuloDAEBackend needs it")
    from PharmaPy.IntegratorBackends import AssimuloDAEBackend

    return AssimuloDAEBackend(options={'maxh': fr.MAX_STEP})


def _fed_reactor():
    """Return a continuous reactor with nothing of its own coming in.

    Returns
    -------
    ContinuousReactor
        Level held by its outlet, temperature at ``fr.TEMP_INIT``.
    """
    return fr._new_reactor(
        fr.NewContReactor,
        controller=fr.ContinuousVesselController(
            temp_func=lambda t: fr.TEMP_INIT))


def _recycle_pair(fraction=RECYCLE, first='R01', **kwargs):
    """Return R01 (fresh feed) -> R02, with a share of R02 back to R01.

    Parameters
    ----------
    fraction : float, optional
        Share of R02's outlet recycled [-].
    first : {'R01', 'R02'}, optional
        Member listed first, which decides the link the loop is torn on.
    **kwargs
        Passed to ConcurrentVessel; the integrator defaults to
        ``fr.make_integrator()``.

    Returns
    -------
    ConcurrentVessel
        Unsolved.
    """
    members = {'R01': fr._continuous_reactor(), 'R02': _fed_reactor()}

    if first == 'R02':
        members = {'R02': members['R02'], 'R01': members['R01']}

    links = [StreamLink('R01', 'R02'),
             StreamLink('R02', 'R01', fraction=fraction)]

    kwargs.setdefault('integrator', fr.make_integrator())

    return ConcurrentVessel(members, links, **kwargs)


def _mass_closure(cv, fraction=RECYCLE):
    """Return |change in holdup - integral(feed - purge)| per unit feed.

    The purge is what R02 discharges and the link does not take back, at
    R02's own density: the outlet leaves at the vessel's state.

    Parameters
    ----------
    cv : ConcurrentVessel
        A solved recycle pair.
    fraction : float, optional
        Share of R02's outlet recycled [-].

    Returns
    -------
    float
        The gap as a share of the mass fed over the run [-].
    """
    r1, r2 = cv.R01, cv.R02
    time = np.asarray(cv.result.time)  # [s]

    held = (np.asarray(r1.result.Total_m_in_vessel)
            + np.asarray(r2.result.Total_m_in_vessel))  # [kg]
    density = (np.asarray(r2.result.Total_m_in_vessel)
               / np.asarray(r2.result.vessel_vol))  # [kg/m**3]
    purge = ((1 - fraction) * np.ravel(r2.result.outlet_vol_flow)
             * density)  # [kg/s]
    feed = float(fr._new_feed().mass_flow)  # [kg/s]

    gap = (held[-1] - held[0]) - trapezoid(feed - purge, time)  # [kg]

    return abs(gap) / (feed * time[-1])


def _final_gap(cv, reference):
    """Return how far two recycle pairs end apart in composition.

    Parameters
    ----------
    cv, reference : ConcurrentVessel
        Solved recycle pairs.

    Returns
    -------
    float
        The larger of R01's and R02's ``rel`` gaps in final mole_conc [-].
    """
    return max(rel(np.asarray(cv[name].result.mole_conc_liquid0)[-1],
                   np.asarray(reference[name].result.mole_conc_liquid0)[-1])
               for name in ('R01', 'R02'))


@pytest.fixture(scope='module')
def iterated_recycle():
    """Stage 2's system, solved once and shared with the stages after it."""
    cv = _recycle_pair()
    cv.solve_unit(time_grid=RECYCLE_GRID, verbose=False)

    return cv


# =====================================================================
# Stage 1 -- with no recycle the concurrent solve is the sequential one,
# minus the interpolation of the upstream trajectory.
# =====================================================================
def test_stage1_acyclic_pair_matches_simexec():
    """R01 -> R02 concurrently equals the pair solved by SimulationExec."""
    flst = SimulationExec(fr.PATH, flowsheet='R01 --> R02')
    flst.R01 = fr._continuous_reactor()
    flst.R02 = fr._continuous_reactor()
    flst.SolveFlowsheet(kwargs_run=fr.quiet({'R01': {'runtime': PAIR_RUN},
                                             'R02': {'runtime': PAIR_RUN}}),
                        verbose=False)

    r1, r2 = fr._continuous_reactor(), fr._continuous_reactor()

    # inlet=0 replaces R02's placeholder feed, as Connections does.
    cv = ConcurrentVessel({'R01': r1, 'R02': r2},
                          [StreamLink('R01', 'R02', inlet=0)],
                          integrator=fr.make_integrator())
    cv.solve_unit(runtime=PAIR_RUN, verbose=False)

    assert not cv.tears, 'an acyclic pair was given a tear'
    assert len(r2.inlet_connections) == 1, (
        'inlet=0 added a connection instead of replacing the placeholder')

    for ours, theirs in ((r1, flst.R01), (r2, flst.R02)):
        assert rel(np.asarray(ours.result.mole_conc_liquid0)[-1],
                   np.asarray(theirs.result.mole_conc_liquid0)[-1]
                   ) < SAME_SOLVER_RTOL

    # What R02 received is what R01 reports it discharged.
    received = cv.result.couplings['R01->R02']['vol_flow']
    sent = np.ravel(r1.result.outlet_vol_flow)

    assert rel(received, sent) < HANDOVER_RTOL


# =====================================================================
# Stage 2 -- a recycle, iterated inside every right-hand side evaluation.
# =====================================================================
def test_stage2_recycle_iterated_in_the_rhs(iterated_recycle):
    """Mass closes, levels hold, and the recycle is the share asked for."""
    cv = iterated_recycle

    assert [link.label for link in cv.tears] == ['R02->R01']
    assert not cv.requires_dae and not cv.has_algebraic_balance, (
        'an iterated recycle should stay an ODE')

    assert _mass_closure(cv) < MASS_CLOSURE_TOL

    for name in ('R01', 'R02'):
        vol = np.asarray(cv[name].result.vessel_vol)  # [m**3]
        assert abs(vol[-1] - vol[0]) / vol[0] < LEVEL_DRIFT_TOL, name

    # The link carries the tear's last guess, which iteration converged to
    # within tear_tol of R02's discharge. Measured: 6.4e-16.
    recycled = cv.result.couplings['R02->R01']['vol_flow']
    discharged = np.ravel(cv.R02.result.outlet_vol_flow)

    assert rel(recycled, RECYCLE * discharged) <= cv.tear_tol

    # The recycle is doing something: it returns about the feed, and
    # closing it takes more than one sweep per evaluation.
    assert recycled[-1] > RECYCLE_MIN_FEED_SHARE * fr.FEED_VOLFLOW
    assert cv.tear_statistics['sweeps'] > cv.tear_statistics['evaluations']


# =====================================================================
# Stage 3 -- the tear is an artefact of evaluation order, not of the
# physics: listing the members the other way tears the other link and must
# give the same answer.
# =====================================================================
def test_stage3_tearing_the_other_link_gives_the_same_answer(
        iterated_recycle):
    """Listing R02 first tears R01 -> R02 instead; the answer stays."""
    cv = _recycle_pair(first='R02')
    cv.solve_unit(time_grid=RECYCLE_GRID, verbose=False)

    assert [link.label for link in cv.tears] == ['R01->R02']
    assert _final_gap(cv, iterated_recycle) < SAME_SOLVER_RTOL


# =====================================================================
# Stage 4 -- the recycle as algebraic states, solved by the integrator.
# =====================================================================
def test_stage4_recycle_as_algebraic_states(iterated_recycle):
    """Tear states on IDA close mass and match the iterated recycle."""
    cv = _recycle_pair(tear_mode='algebraic',
                       integrator=make_dae_integrator())
    cv.solve_unit(time_grid=RECYCLE_GRID, verbose=False)

    assert cv.requires_dae, 'algebraic tears did not set requires_dae'

    algebraic = [key.name
                 for key in cv.solver_state_collection.algebraic_keys]

    assert algebraic, 'no algebraic states'
    assert all(name.startswith('tear[') for name in algebraic), algebraic

    assert _mass_closure(cv) < MASS_CLOSURE_TOL
    assert _final_gap(cv, iterated_recycle) < CROSS_SOLVER_RTOL


# =====================================================================
# Stage 5 -- iteration that cannot converge (one sweep allowed).
# =====================================================================
def test_stage5a_failed_iteration_needs_a_dae_backend():
    """With nothing to fall back on, the solve says a DAE backend is needed."""
    cv = _recycle_pair(integrator=ScipyBackend(options={'maxh': fr.MAX_STEP}),
                       max_tear_sweeps=1)

    with pytest.raises(TearConvergenceError, match='DAE backend'):
        cv.solve_unit(time_grid=RECYCLE_GRID, verbose=False)

    assert cv.requires_dae


def test_stage5b_failed_iteration_falls_back_to_algebraic(iterated_recycle):
    """With a DAE backend supplied, it warns, switches and finishes."""
    cv = _recycle_pair(max_tear_sweeps=1,
                       dae_integrator=make_dae_integrator())

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        cv.solve_unit(time_grid=RECYCLE_GRID, verbose=False)

    warned = [warning for warning in caught
              if issubclass(warning.category, RuntimeWarning)
              and 'algebraic' in str(warning.message)]

    assert warned, 'fell back without warning'
    assert cv.active_tear_mode == 'algebraic' and cv.requires_dae, (
        'did not record the switch to algebraic tears')
    assert cv.tear_fallback is not None, (
        'tear_fallback does not say why it switched')

    assert _final_gap(cv, iterated_recycle) < CROSS_SOLVER_RTOL


# =====================================================================
# Stage 7 -- a slurry link: the coupling carries a crystal size
# distribution, owned by a mechanism rather than by the phase.
# =====================================================================
@pytest.mark.parametrize('make_down', [fr._continuous_cryst,
                                       fr._semibatch_cryst],
                         ids=['continuous_to_continuous',
                              'continuous_to_semibatch'])
def test_stage7_crystallizer_pair_matches_simexec(make_down):
    """The downstream crystallizer ends where SimulationExec puts it."""
    flst = SimulationExec(fr.PATH, flowsheet='U01 --> U02')
    flst.U01 = fr._continuous_cryst()
    flst.U02 = make_down()
    flst.SolveFlowsheet(
        kwargs_run=fr.quiet({'U01': {'runtime': CRYST_PAIR_RUN},
                             'U02': {'time_grid': CRYST_PAIR_GRID}}),
        verbose=False)

    up, down = fr._continuous_cryst(), make_down()
    cv = ConcurrentVessel({'U01': up, 'U02': down},
                          [StreamLink('U01', 'U02', inlet=0)],
                          integrator=fr.make_integrator())
    cv.solve_unit(time_grid=CRYST_PAIR_GRID, verbose=False)

    carried = cv.result.couplings['U01->U02']
    assert 'distrib' in carried, sorted(carried)

    liquid = rel(np.asarray(down.result.mass_j_liquid0)[-1],
                 np.asarray(flst.U02.result.mass_j_liquid0)[-1])
    distrib = rel(np.asarray(down.result.distrib_solid0)[-1],
                  np.asarray(flst.U02.result.distrib_solid0)[-1])

    assert liquid < CRYST_PAIR_RTOL
    assert distrib < CRYST_PAIR_RTOL


# =====================================================================
# Stage 10 -- a crystallizer recycle: half of CR02's slurry goes back to
# CR01, so the tear carries a size distribution as well as a flow, and both
# members nucleate from a crystal-free start while it circulates.
# =====================================================================
def _recycle_cryst_solid():
    """Return a crystal-free solid on the stage-10 size grid.

    Returns
    -------
    SolidPhase
        As ``fr._cryst_solid``, pure C with an empty FVM population, on
        ``CRYST_RECYCLE_X_GRID`` [um].
    """
    solid = fr.NewSolidPhase(fr.PATH, mass=0.0, mass_frac=fr.MASSFRAC_SOLID)
    solid.mechanisms = OneDFVMMechanism(
        solid, target_components='C', solvent_name='solvent',
        x_grid=CRYST_RECYCLE_X_GRID,
        distrib_init=np.zeros_like(CRYST_RECYCLE_X_GRID))

    return solid


def _cryst_recycle(first='CR01', **kwargs):
    """Solve CR01 -> CR02 with a share of CR02's slurry back to CR01.

    Parameters
    ----------
    first : {'CR01', 'CR02'}, optional
        Member listed first, which decides the link the loop is torn on.
    **kwargs
        Passed to ConcurrentVessel; the integrator defaults to
        ``fr.make_integrator()``.

    Returns
    -------
    ConcurrentVessel
        Solved over CRYST_RUN, reported on CRYST_RECYCLE_GRID.
    """
    members = {'CR01': fr._continuous_cryst(solid_fn=_recycle_cryst_solid),
               'CR02': fr._continuous_cryst(solid_fn=_recycle_cryst_solid)}

    if first == 'CR02':
        members = {'CR02': members['CR02'], 'CR01': members['CR01']}

    links = [StreamLink('CR01', 'CR02', inlet=0),
             StreamLink('CR02', 'CR01', fraction=CRYST_RECYCLE)]

    kwargs.setdefault('integrator', fr.make_integrator())

    cv = ConcurrentVessel(members, links, **kwargs)
    cv.solve_unit(time_grid=CRYST_RECYCLE_GRID, verbose=False)

    return cv


def _cryst_gap(cv, reference):
    """Return the largest relative difference in a final state.

    Parameters
    ----------
    cv, reference : ConcurrentVessel
        Solved crystallizer recycles.

    Returns
    -------
    float
        The largest ``rel`` gap over both members' final liquid species
        masses and crystal distributions [-].
    """
    gaps = []

    for name in ('CR01', 'CR02'):
        for field in ('mass_j_liquid0', 'distrib_solid0'):
            gaps.append(rel(np.asarray(getattr(cv[name].result, field))[-1],
                            np.asarray(getattr(reference[name].result,
                                               field))[-1]))

    return max(gaps)


@pytest.fixture(scope='module')
def crystallizer_recycle():
    """Stage 10's iterated recycle, solved once for its three tests."""
    return _cryst_recycle()


def test_stage10_recycle_carries_crystals(crystallizer_recycle):
    """CR01 receives CR02's slurry, crystals included, at the share asked for.

    A density per m**3 of slurry, which a split does not change, and over
    the whole run, start-up included: while nucleation starts, the
    positivity limiter throttles CR02's outlet, and CR02's reported flow
    must be the throttled one the link carried, not the level controller's
    request (tests/test_outlet_flow_reporting.py).
    """
    cv = crystallizer_recycle
    carried = cv.result.couplings['CR02->CR01']

    assert 'distrib' in carried, sorted(carried)

    held = np.maximum(np.asarray(cv.CR02.result.distrib_solid0), 0.0)
    discharged = np.ravel(cv.CR02.result.outlet_vol_flow)  # [m**3/s]

    # The link carries the tear's last guess, which iteration converged to
    # within tear_tol of CR02's outlet. Measured: distribution identical,
    # flow 3.2e-13, over 4.5 sweeps per evaluation on average.
    assert rel(carried['distrib'], held) <= cv.tear_tol
    assert rel(carried['vol_flow'], CRYST_RECYCLE * discharged) <= cv.tear_tol

    assert np.any(carried['distrib'][-1] > 0), 'no crystals were recycled'


def test_stage10_recycle_torn_on_the_other_link(crystallizer_recycle):
    """Listing CR02 first tears CR01 -> CR02 instead; the answer stays."""
    reordered = _cryst_recycle(first='CR02')

    assert [link.label for link in reordered.tears] == ['CR01->CR02']
    assert _cryst_gap(reordered, crystallizer_recycle) < CRYST_RECYCLE_RTOL


def test_stage10_recycle_as_algebraic_states(crystallizer_recycle):
    """Tear states carrying a distribution, on IDA, match the iterated run."""
    algebraic = _cryst_recycle(tear_mode='algebraic',
                               integrator=make_dae_integrator())

    tear_fields = [key.name for key in
                   algebraic.solver_state_collection.algebraic_keys]

    assert 'tear[CR02->CR01].distrib' in tear_fields
    assert _cryst_gap(algebraic, crystallizer_recycle) < CRYST_RECYCLE_RTOL
