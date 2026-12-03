"""Validate native vessel look-ahead horizons without optional solver execution.

Zero is the explicit bypass; finite positive values set the depletion window
in seconds. Invalid signs or nonfinite values must not disable the limiter.
The real SciPy backend makes construction independent of optional Assimulo.
"""

import numpy as np
import pytest

from PharmaPy.IntegratorBackends import ScipyBackend
from PharmaPy.MultiPhaseVessel import MultiPhaseVessel


pytestmark = pytest.mark.unit


# Public constructor boundary: no synthetic vessel or phase substitutes.
@pytest.mark.parametrize('horizon', [0.0, 0.25, 1.0])
def test_vessel_accepts_nonnegative_finite_horizon(horizon):
    """Keep explicit bypass, subsecond and default-scale configurations.

    Parameters
    ----------
    horizon : float
        Depletion look-ahead [s], including the zero bypass.
    """
    vessel = MultiPhaseVessel(integrator=ScipyBackend(),
                             positivity_horizon=horizon)
    assert vessel.positivity_horizon == horizon


@pytest.mark.parametrize('horizon', [-1.0, -0.25, np.nan, np.inf, -np.inf])
def test_vessel_rejects_invalid_horizon(horizon):
    """Reject configurations that cannot define a forward depletion window.

    Parameters
    ----------
    horizon : float
        Invalid depletion look-ahead [s].
    """
    with pytest.raises(ValueError,
                       match='^positivity_horizon must be finite and nonnegative$'):
        MultiPhaseVessel(integrator=ScipyBackend(),
                         positivity_horizon=horizon)
