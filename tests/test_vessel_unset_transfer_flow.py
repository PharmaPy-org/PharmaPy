"""How MultiPhaseVessel reads the volumetric flow of a resolved transfer.

The inlet and dilution terms sum the volumetric flows of resolved transfers
and read a flow that is not set (None) as zero. ``_flow_or_zero`` does that
for them, so that the same line also runs on traced flows (``AGENTS.md``,
"Traceable right-hand-side code"). These tests pin its numeric contract,
which is exactly ``vol_flow or 0.0``, so the vessel balances are unchanged:
None and every zero read as the float +0.0, and any other flow is returned
itself. The traced branch needs JAX, so it is not exercised here. All tests
take milliseconds.
"""

import math

import numpy as np
import pytest

from PharmaPy.MultiPhaseVessel import _flow_or_zero

pytestmark = pytest.mark.unit

FEED_VOL_FLOW = 2.5e-4  # [m**3/s], a feed of 0.9 m**3/h


def test_an_unset_flow_reads_as_float_zero():
    flow = _flow_or_zero(None)  # [m**3/s]

    assert type(flow) is float
    assert flow == 0.0


@pytest.mark.parametrize(
    'zero', [0, 0.0, -0.0, np.float64(-0.0)],
    ids=['int', 'float', 'negative_zero', 'numpy_negative_zero'])
def test_every_zero_flow_reads_as_positive_float_zero(zero):
    flow = _flow_or_zero(zero)  # [m**3/s]

    assert type(flow) is float
    assert flow == 0.0
    assert math.copysign(1.0, flow) == 1.0


@pytest.mark.parametrize(
    'vol_flow',
    [FEED_VOL_FLOW, -FEED_VOL_FLOW, np.float64(FEED_VOL_FLOW), math.nan],
    ids=['positive', 'negative', 'numpy', 'nan'])
def test_a_set_flow_is_returned_itself(vol_flow):
    assert _flow_or_zero(vol_flow) is vol_flow
