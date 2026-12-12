"""A ConcurrentVessel as one node of a SimulationExec flowsheet.

Stage 8 of the ConcurrentVessel stages: ``R00 --> CV01 --> R03``, where
CV01 holds the R01 <-> R02 recycle of ``test_concurrent_vessel_flowsheet.py``.
R00's stream replaces R01's own feed beside the recycle, and the half of
R02's outlet the recycle leaves is CV01's product, which feeds the
semibatch R03. The node must end where the three reactors integrated
together as one ConcurrentVessel end, hand R03 exactly the product share,
and be read by SimulationExec as one unit (``states_di``,
``flatten_states``). Raw-material accounting must leave it out as it leaves
out its MultiPhaseVessel neighbours, while the stream table lists its
product, and a steady-state event, which a ConcurrentVessel does not
support, must be refused rather than ignored.
Without a solve: where a feed goes when links feed every inlet of the entry
member, and that a repeated transfer replaces it; the refusal of a
misconfigured node; and the layout ``states_di`` publishes.

Fixtures: the reactors of ``test_flowsheet_refactored.py``, each solved on
CVode capped at ``fr.MAX_STEP`` where Assimulo is installed, as
``fr.make_integrator`` builds it, and on SciPy LSODA with the same cap
otherwise. The flowsheet is solved once for the five tests that read it;
with the reference system, the module takes about ten seconds.

Units: time [s], vol_flow [m**3/s], mole_conc [kmol/m**3].
"""

import importlib.util
import warnings

import numpy as np
import pytest

import test_flowsheet_refactored as fr
from PharmaPy.ConcurrentVessel import ConcurrentVessel, StreamLink
from PharmaPy.Errors import PharmaPyNonImplementedError, PharmaPyValueError
from PharmaPy.IntegratorBackends import ScipyBackend
from PharmaPy.SimExec import SimulationExec

HAS_ASSIMULO = importlib.util.find_spec("assimulo") is not None

# Half of R02's outlet goes back to R01, as in
# test_concurrent_vessel_flowsheet.py; the other half is CV01's product.
RECYCLE = 0.5  # [-]
# Five minutes: long enough for R00's outlet to leave its charge and for the
# recycle to change R01, yet a twentieth of either reactor's residence time
# (fr.VOL_INIT / fr.FEED_VOLFLOW = 6000 s), to keep the module short.
RUNTIME = 300.0  # [s]
# The node and the three reactors integrated together differ only in how
# R00's outlet reaches R01: interpolated between the points R00's own solve
# recorded, or live. Each solve holds its error to the backends' default
# relative tolerance of 1e-6 along its own steps, so they may differ by a
# few times it. Measured, final mole_conc: 5.9e-7 (R02) and 2.1e-7 (R01) on
# CVode, 2.7e-10 and 1.1e-10 on SciPy LSODA.
NODE_RTOL = 1e-5  # [-]
# R03's feed rate and the product share of R02's discharge are the same
# numbers scaled by the same share. Measured: identical.
SHARE_RTOL = 1e-12  # [-]


def _backend():
    """Return a fresh backend for one unit or system.

    Returns
    -------
    IntegratorBackend
        ``fr.make_integrator()`` where Assimulo is installed, otherwise SciPy
        LSODA with the same ``maxh`` of ``fr.MAX_STEP`` [s].
    """
    if HAS_ASSIMULO:
        return fr.make_integrator()

    return ScipyBackend(options={'maxh': fr.MAX_STEP})


def _on_backend(unit):
    """Give a unit its own ``_backend()``.

    Parameters
    ----------
    unit : MultiPhaseVessel
        A unit of ``test_flowsheet_refactored.py``.

    Returns
    -------
    MultiPhaseVessel
        The same unit.
    """
    unit.integrator = _backend()

    return unit


def _fed_reactor():
    """Return a continuous reactor with nothing of its own coming in.

    Returns
    -------
    ContinuousReactor
        Level held by its outlet, temperature at ``fr.TEMP_INIT`` [K].
    """
    return fr._new_reactor(
        fr.NewContReactor,
        controller=fr.ContinuousVesselController(
            temp_func=lambda t: fr.TEMP_INIT))


def _recycle_pair(**kwargs):
    """Return R01 (own feed) -> R02, with RECYCLE of R02's outlet to R01.

    Parameters
    ----------
    **kwargs
        Passed to ConcurrentVessel; the integrator defaults to
        ``_backend()``.

    Returns
    -------
    ConcurrentVessel
        Unsolved.
    """
    kwargs.setdefault('integrator', _backend())

    return ConcurrentVessel(
        {'R01': fr._continuous_reactor(), 'R02': _fed_reactor()},
        [StreamLink('R01', 'R02'),
         StreamLink('R02', 'R01', fraction=RECYCLE)], **kwargs)


@pytest.fixture(scope='module')
def flowsheet():
    """Solve R00 --> CV01 --> R03 once for the tests that read it.

    Returns
    -------
    tuple
        The solved SimulationExec, and the warnings its solve raised.
    """
    flst = SimulationExec(fr.PATH, flowsheet='R00 --> CV01 --> R03')
    flst.R00 = _on_backend(fr._continuous_reactor())
    flst.CV01 = _recycle_pair()
    flst.R03 = _on_backend(
        fr._new_reactor(fr.NewSemiReactor, inlet=fr._new_feed()))

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        flst.SolveFlowsheet(
            kwargs_run=fr.quiet({name: {'runtime': RUNTIME}
                                 for name in ('R00', 'CV01', 'R03')}),
            verbose=False)

    return flst, caught


@pytest.mark.integration
def test_the_feed_replaces_the_entry_members_own_beside_the_recycle(
        flowsheet):
    """R00's stream takes R01's own feed's place; the recycle stays."""
    flst, caught = flowsheet
    cv = flst.CV01
    feed, recycle = cv.R01.inlet_connections[0], cv.links[1]

    assert len(cv.R01.inlet_connections) == 2
    assert feed.stream is flst.connections['CONN1'].transferred_matter
    assert recycle.inlet_index == 1
    assert all(phase.DynamicInlet is recycle.coupling
               for phase in cv.R01.inlet_connections[1].stream)
    assert not [str(warning.message) for warning in caught
                if 'modeling objects' in str(warning.message)]


@pytest.mark.integration
def test_the_node_ends_where_the_three_reactors_solved_together_do(
        flowsheet):
    """Handing R00's trajectory over equals integrating R00 in the system."""
    flst, _ = flowsheet
    whole = ConcurrentVessel(
        {'R00': fr._continuous_reactor(), 'R01': fr._continuous_reactor(),
         'R02': _fed_reactor()},
        [StreamLink('R00', 'R01', inlet=0), StreamLink('R01', 'R02'),
         StreamLink('R02', 'R01', fraction=RECYCLE)],
        integrator=_backend())
    whole.solve_unit(runtime=RUNTIME, verbose=False)

    for name in ('R01', 'R02'):
        ours = np.asarray(flst.CV01[name].result.mole_conc_liquid0)[-1]
        reference = np.asarray(whole[name].result.mole_conc_liquid0)[-1]

        np.testing.assert_allclose(
            ours, reference, rtol=0,
            atol=NODE_RTOL * np.abs(reference).max(), err_msg=name)


@pytest.mark.integration
def test_the_next_unit_is_fed_the_product_share(flowsheet):
    """R03 receives the half of R02's outlet that the recycle leaves."""
    flst, _ = flowsheet
    cv = flst.CV01
    discharged = np.ravel(cv.R02.result.outlet_vol_flow)  # [m**3/s]
    received = flst.R03.inlet_connections[0].stream.y_inlet

    np.testing.assert_allclose(received['vol_flow'],
                               (1 - RECYCLE) * discharged, rtol=SHARE_RTOL)
    np.testing.assert_allclose(cv.Outlet.vol_flow,
                               (1 - RECYCLE) * cv.R02.Outlet.vol_flow,
                               rtol=SHARE_RTOL)


@pytest.mark.integration
def test_simulation_exec_reads_the_node_as_one_unit(flowsheet):
    """Its result, run time and equation count are the whole system's."""
    flst, _ = flowsheet
    cv = flst.CV01
    rows = {line.split()[0]: line.split()[1:]
            for line in flst.result.out_uos
            if line.split()[:1] in (['R00'], ['CV01'])}

    assert cv.flatten_states() is cv.result
    assert flst.time_processing['CV01'] == pytest.approx(RUNTIME)
    # Each member is a ContinuousReactor like R00.
    assert rows['CV01'] == [str(2 * int(rows['R00'][0])), '0', 'ODE',
                            'ConcurrentVessel']


@pytest.mark.integration
def test_raw_material_accounting_leaves_the_node_out_like_its_neighbours(
        flowsheet):
    """No raw rows for CV01, as for R00 and R03; its product is listed.

    Provisional: raw-material accounting reads a unit's ``Inlet`` and
    ``__original_phase__``, which no MultiPhaseVessel node offers, so it
    charges none of the nodes here: R00's raw feed and every initial charge
    are missing alike. An upstream issue tracks this gap. Once it is fixed,
    the table must charge R00, R03 and CV01's members, and this test must
    assert their rows instead of an empty table.
    """
    flst, _ = flowsheet
    table = flst.result.GetStreamTable()
    product = table.loc['CV01'].loc['Outlet', 'vol_flow']  # [m**3/s]

    assert flst.GetRawMaterials().empty
    np.testing.assert_allclose(
        np.asarray(product, dtype=float),
        (1 - RECYCLE) * flst.CV01.R02.Outlet.vol_flow, rtol=SHARE_RTOL)


@pytest.mark.unit
def test_a_steady_state_event_is_refused_before_solving():
    """The node would ignore steady_state_di's event and run on."""
    flst = SimulationExec(fr.PATH, flowsheet='CV01')
    flst.CV01 = _recycle_pair()

    with pytest.raises(PharmaPyNonImplementedError, match='steady_state_di'):
        flst.SolveFlowsheet(
            kwargs_run=fr.quiet({'CV01': {'runtime': RUNTIME}}),
            steady_state_di={'CV01': {}}, verbose=False)

    assert flst.CV01.result is None


@pytest.mark.unit
def test_a_feed_takes_a_new_inlet_and_a_repeated_one_replaces_it():
    """With every inlet linked the feed is added once, beside the link."""
    cv = _recycle_pair(entry='R02')  # R02's only inlet is the R01 link
    feeds = [fr._new_feed(), fr._new_feed()]

    for feed in feeds:
        cv.Inlet = feed

    inlets = cv.R02.inlet_connections
    fed = list(inlets[1].stream)

    assert len(inlets) == 2
    assert len(fed) == 1 and fed[0] is feeds[1]
    cv.compile_structure()  # refuses a link no longer attached


def _closed_loop():
    """Return R01 <-> R02, each outlet sent entirely to the other.

    Returns
    -------
    ConcurrentVessel
        Unsolved, and without an exit member.
    """
    return ConcurrentVessel(
        {'R01': fr._continuous_reactor(), 'R02': _fed_reactor()},
        [StreamLink('R01', 'R02'), StreamLink('R02', 'R01')])


@pytest.mark.unit
@pytest.mark.parametrize('misuse, error, message', [
    (lambda: _recycle_pair(entry='R09'), KeyError, 'entry'),
    (lambda: _recycle_pair(exit='R09'), KeyError, 'exit'),
    (lambda: setattr(_recycle_pair(entry_inlet=1), 'Inlet',
                     fr._new_feed()), PharmaPyValueError, 'fed by a link'),
    (lambda: setattr(_recycle_pair(entry_inlet=3), 'Inlet',
                     fr._new_feed()), IndexError,
     'entry_inlet 3 is out of range'),
    (lambda: setattr(_recycle_pair(), 'Inlet', [fr._new_feed()] * 2),
     PharmaPyValueError, 'one flowsheet feed'),
    (lambda: _closed_loop().is_continuous, PharmaPyValueError,
     'nothing leaves'),
], ids=['unknown_entry', 'unknown_exit', 'linked_entry_inlet',
        'entry_inlet_out_of_range', 'two_feeds', 'no_exit'])
def test_a_misconfigured_node_is_refused(misuse, error, message):
    """Each mistake is named rather than wiring the feed somewhere else."""
    with pytest.raises(error, match=message):
        misuse()


@pytest.mark.unit
def test_states_di_lists_the_members_states_then_the_tears():
    """Each member's states under its name, then the algebraic tears."""
    cv = _recycle_pair(tear_mode='algebraic')

    assert cv.states_di is None

    cv.compile_structure()
    states = cv.states_di
    members = {f'{name}.{key}': entry for name in ('R01', 'R02')
               for key, entry in cv[name].states_di.items()}
    tears = list(states)[len(members):]

    assert list(states)[:len(members)] == list(members)
    assert all(states[key] == entry for key, entry in members.items())
    assert tears and all(key.startswith('tear[R02->R01].')
                         and states[key]['type'] == 'alg' for key in tears)
