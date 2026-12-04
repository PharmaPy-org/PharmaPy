"""Run the standalone synthetic reconciliation example against closed-form populations."""
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

pytestmark = pytest.mark.integration
ROOT = Path(__file__).parents[2]
EXAMPLE_TIMEOUT_S = 60  # [s], bounded example-process watchdog; not a solver setting


def test_reconciled_example_executes_with_analytical_population_outputs():
    """Constant declared rates have exponential viable/dead/product solutions."""
    result = subprocess.run(
        [sys.executable, '-m', 'examples.bioreactors.reconciled_culture.run'],
        cwd=ROOT, capture_output=True, text=True, timeout=EXAMPLE_TIMEOUT_S)
    assert result.returncode == 0, result.stdout + result.stderr
    observed = {line.split(': ')[0]: float(line.split(': ')[1].split()[0])
                for line in result.stdout.splitlines() if ': ' in line}
    duration = .1  # [day], the canonical example's declared runtime
    growth = .4  # [1/day], the synthetic chain's stated specific growth
    death = .1  # [1/day], the explicitly assumed death rate
    product_rate = .016  # [g/(million cells day)], .16 mmol times 100 g/mol / 1000
    net_growth = growth - death  # [1/day]
    population_exposure = np.expm1(net_growth*duration)/net_growth  # [million cells day], initial 1 million
    expected = {
        'Final time': duration*86400.,  # [s], exact day-to-second conversion
        'viable_cells_million_liquid0': np.exp(net_growth*duration),  # [million cells]
        'dead_cells_million_liquid0': death*population_exposure,  # [million cells]
        'product_g_liquid0': product_rate*population_exposure,  # [g]
    }
    # The example prints eight significant digits (at most 5e-8 relative
    # rounding); 1e-7 also covers its declared 1e-10 adaptive integration budget.
    for name, value in expected.items():
        assert observed[name] == pytest.approx(value, rel=1e-7, abs=0.)
