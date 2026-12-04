"""Independent primal optimum and lower-bound checks for a two-flux quadratic."""
import numpy as np
import pytest
from PharmaPy.Metabolic.closures.reconciled import ReconciliationTarget, _make_terms
from PharmaPy.Metabolic.closures._recovery import _objective_gap
from .test_reconciliation_declarations import chain_network


# With inlet=outlet=v, the objective is (v-2)^2+v^2=2(v-1)^2+2.
def test_certificate_distinguishes_exact_optimum_from_feasible_wrong_answer():
    network = chain_network()
    targets = [ReconciliationTarget('inlet', 2., 1.)]  # [mmol/h], target and residual scale
    terms = _make_terms(network, ('outlet',), targets, 1.)  # [mmol/h], internal residual scale
    inequality = np.empty((0, 2))  # [-], no additional linear inventory constraints
    capacity = np.empty(0)  # [mmol/h], no capacities
    allowance = 1.e-12  # [-], roundoff-scale qualification for exact small-integer case
    gap, defect, objective = _objective_gap(network.stoichiometric_matrix,
        network.lower_bounds, network.upper_bounds, terms, inequality, capacity,
        np.array([1., 1.]))  # [mmol/h], independently derived minimizer
    assert objective == pytest.approx(2., rel=0., abs=allowance)  # [-], completed-square minimum
    assert abs(gap) <= allowance
    assert abs(defect) <= allowance
    gap, defect, objective = _objective_gap(network.stoichiometric_matrix,
        network.lower_bounds, network.upper_bounds, terms, inequality, capacity,
        np.array([0., 0.]))  # [mmol/h], feasible but suboptimal point
    assert objective == pytest.approx(4., rel=0., abs=allowance)  # [-], objective at zero
    assert gap >= 2. - allowance  # [-], objective exceeds the known minimum by two
    assert abs(defect) <= allowance
