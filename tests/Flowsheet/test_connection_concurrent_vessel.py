"""Connections route matter into a ConcurrentVessel by its receiving side.

A ConcurrentVessel receives through its entry member and discharges through
its exit member, which need not share an operating mode. Its ``oper_mode``
is the discharging side's, which is what a source's mode means; what
arrives must be routed by the entry member's mode, ``inlet_oper_mode``
(``Connection._inlet_mode``). Three systems whose two sides differ:

* semibatch entry, continuous exit: a batch reactor's holdup [kg] charges
  the entry member, which a continuous destination would refuse;
* continuous entry, semibatch exit: the same holdup is refused, as by any
  continuous unit, which a semibatch destination would take;
* continuous entry, batch exit: a continuous reactor's stream [m**3/s] feeds
  the entry member, its trajectory converted to the entry's inlet names,
  which a batch destination would refuse.

The ConcurrentVessel also counts as a refactored unit
(``Connection.REFACTORED_MODULES``), so refactored matter reaches its
members unconverted.

Fixtures: the reactors of ``test_flowsheet_refactored.py``. Each source is
solved for SOURCE_RUNTIME on ``test_concurrent_vessel_node._backend()``; the
destinations are only built. Under a second each.

Units: time [s], mass [kg], vol_flow [m**3/s].
"""

import numpy as np
import pytest

import test_concurrent_vessel_node as node
import test_flowsheet_refactored as fr
from PharmaPy.ConcurrentVessel import ConcurrentVessel, StreamLink
from PharmaPy.Connections import Connection
from PharmaPy.Errors import PharmaPyValueError

pytestmark = pytest.mark.integration

# A minute of reaction, so what a source hands over is no longer the charge
# it started from.
SOURCE_RUNTIME = 60.0  # [s]
# A transfer hands over the source's own numbers. Measured: identical.
HANDOVER_RTOL = 1e-12  # [-]


def _solved(unit):
    """Solve a source unit for SOURCE_RUNTIME on a fresh backend.

    Parameters
    ----------
    unit : MultiPhaseVessel
        A unit of ``test_flowsheet_refactored.py``.

    Returns
    -------
    MultiPhaseVessel
        The same unit, solved.
    """
    node._on_backend(unit).solve_unit(runtime=SOURCE_RUNTIME, verbose=False)

    return unit


@pytest.fixture(scope='module')
def batch_source():
    """Return a batch reactor solved for SOURCE_RUNTIME.

    Returns
    -------
    BatchReactor
        Whose holdup is the matter handed over.
    """
    return _solved(fr._new_reactor(fr.NewBatchReactor))


def test_a_holdup_charges_a_semibatch_entry(batch_source):
    """A system that discharges a stream is still charged at its entry."""
    cv = ConcurrentVessel(
        {'S01': fr._new_reactor(fr.NewSemiReactor),
         'R02': fr._continuous_reactor()},
        [StreamLink('R02', 'S01', fraction=node.RECYCLE)], exit='R02')

    assert (cv.inlet_oper_mode, cv.oper_mode) == ('Semibatch', 'Continuous')

    connection = Connection(batch_source, cv)
    connection.transfer_data()
    charged = cv.S01.Phases.Liquids[0]

    assert charged is connection.transferred_matter.Phases[0]
    np.testing.assert_allclose(charged.mass_j,
                               batch_source.Phases.Liquids[0].mass_j,
                               rtol=HANDOVER_RTOL)
    assert cv.material_from_upstream


def test_a_holdup_is_refused_by_a_continuous_entry(batch_source):
    """A system that discharges a holdup still takes only a stream."""
    cv = ConcurrentVessel(
        {'R01': fr._continuous_reactor(),
         'S02': fr._new_reactor(fr.NewSemiReactor)},
        [StreamLink('R01', 'S02')])
    charge = cv.R01.Phases

    assert (cv.inlet_oper_mode, cv.oper_mode) == ('Continuous', 'Semibatch')

    with pytest.raises(PharmaPyValueError, match='BatchToFlowConnector'):
        Connection(batch_source, cv).transfer_data()

    assert cv.R01.Phases is charge


def test_a_stream_feeds_a_continuous_entry():
    """A system that discharges a batch holdup is still fed a stream."""
    source = _solved(fr._continuous_reactor())
    cv = ConcurrentVessel(
        {'R01': fr._continuous_reactor(),
         'B02': fr._new_reactor(fr.NewBatchReactor)}, exit='B02')

    assert (cv.inlet_oper_mode, cv.oper_mode) == ('Continuous', 'Batch')

    connection = Connection(source, cv)
    connection.transfer_data()
    inlets = cv.R01.inlet_connections
    converted = connection.transferred_matter.y_inlet or {}

    assert len(inlets) == 1
    assert inlets[0].stream is connection.transferred_matter
    assert 'vol_flow' in converted
    np.testing.assert_allclose(converted['vol_flow'],
                               source.outputs['vol_flow'],
                               rtol=HANDOVER_RTOL)
