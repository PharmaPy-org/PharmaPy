"""Public native inlet/outlet-rate handoff and opt-in compatibility.

The fixed supply-driven conversion is a minimal implementation of the new
mechanism boundary: no existing non-biological native mechanism consumes these
optional rates. It uses actual phases, streams, controller, solver and result
objects; it is not a configurable substitute. Biological consumer lanes are
baseline configured transport, pathway supply tests and reconciled growth/supply
qualification. This native prerequisite must not import those later packages.
"""

from pathlib import Path
from typing import Optional

import numpy as np
import pytest

from PharmaPy.DataClasses import IntraPhaseProcess, PhaseRef, StateKey, TransferResult
from PharmaPy.IntegratorBackends import FixedStepBackend
from PharmaPy.Mechanisms import Mechanism
from PharmaPy.Phases_Refactored import LiquidPhase
from PharmaPy.Reactors_Refactored import ContinuousReactor
from PharmaPy.Streams_Refactored import LiquidStream


THERMO = Path(__file__).parent / 'fixtures/native_four_species.json'
INITIAL = np.array([.1, .2, .3, .4])  # [kg], 1 kg asymmetric native charge
FEED_FRACTIONS = np.array([.4, .1, .2, .3])  # [-], distinct from charge composition
FEED_RATE = .02  # [kg/s], 50 s residence time; one-second step far from depletion
RATE_RTOL = 1.e-12  # [-], algebraic vector reconstruction allowance, no ODE approximation


# Fixed physical equations exercise native collaborators without replacement.
class PassiveMaterial(Mechanism):
    """Zero reaction source with the established signature and no transport flags."""

    def get_overrides(self, name: Optional[str] = None) -> Optional[dict]:
        """Preserve the native phase-property contract.

        Parameters
        ----------
        name : str or None
            Requested property or full mapping.

        Returns
        -------
        dict or None
            No property overrides.
        """
        return {} if name is None else None

    def get_solver_state_rates(self, process: IntraPhaseProcess, phase: LiquidPhase,
                               time: float, completed_state: dict) -> TransferResult:
        """Return zero reaction without accepting unrequested transport keywords.

        Parameters
        ----------
        process : IntraPhaseProcess
            Native phase reference.
        phase : LiquidPhase
            Live species masses [kg].
        time : float
            Evaluation time [s].
        completed_state : dict
            Native state, with component masses [kg].

        Returns
        -------
        TransferResult
            Zero native species rates [kg/s].
        """
        return TransferResult({StateKey('mass_j', process.phaseref):
                               np.zeros(phase.num_species)}, {}, 0.)


class SupplyConversion(PassiveMaterial):
    """Convert one quarter of the incoming first species into the second by mass.

    This exact design assumption gives a constant mass-conserving source and
    an independently calculable one-step solution. Signed outlet rates are
    retained as diagnostics so their native ordering and basis can be checked.
    """

    requires_inlet_rates = True
    requires_outlet_rates = True

    def get_solver_state_rates(self, process: IntraPhaseProcess, phase: LiquidPhase,
                               time: float, completed_state: dict,
                               inlet_rates: dict, outlet_rates: dict) -> TransferResult:
        """Return the supply-driven conversion and actual transport diagnostics.

        Parameters
        ----------
        process : IntraPhaseProcess
            Native phase reference.
        phase : LiquidPhase
            Live species masses [kg].
        time : float
            Evaluation time [s].
        completed_state : dict
            Native component masses [kg].
        inlet_rates, outlet_rates : dict
            Signed native material vectors [kg/s], keyed by StateKey.

        Returns
        -------
        TransferResult
            Mass-conserving reaction source [kg/s] and transport diagnostics.
        """
        key = StateKey('mass_j', process.phaseref)
        converted = inlet_rates[key][0] / 4.  # [kg/s], declared quarter-feed conversion
        rates = np.array([-converted, converted, 0., 0.])  # [kg/s]
        return TransferResult({key: rates}, {
            'inlet': inlet_rates, 'outlet': outlet_rates,
            'mass': phase.mass_j.copy()}, 0.)


def transport_reactor(mechanism: Mechanism) -> ContinuousReactor:
    """Assemble a native four-species continuously fed and drained tank.

    Parameters
    ----------
    mechanism : Mechanism
        Fixed native-boundary implementation under test.

    Returns
    -------
    ContinuousReactor
        Real vessel with 1 kg charge, 0.02 kg/s feed and native volume control.
    """
    # The constant positive outlet never switches sign on this one-step grid.
    unit = ContinuousReactor(isothermal=True, integrator=FixedStepBackend(), emit_events=False)
    unit.Phases = LiquidPhase(THERMO, mass=INITIAL.sum(), mass_frac=INITIAL,
                             verbose=False)
    unit.Inlet = LiquidStream(THERMO, mass_flow=FEED_RATE,
                             mass_frac=FEED_FRACTIONS, verbose=False)
    unit.intraphase_processes = [IntraPhaseProcess(PhaseRef('liquid', 0), mechanism)]
    return unit


# Public solve verifies both transport payloads and the resulting physical state.
@pytest.mark.integration
def test_opt_in_native_transport_vectors_and_public_solution():
    """Check signed kg/s vectors, species order and independently derived state."""
    unit = transport_reactor(SupplyConversion())
    unit.solve_unit(time_grid=[0., 1.], verbose=False)  # [s], one explicit integration step
    np.testing.assert_allclose(unit.result.mass_j_liquid0[-1], [.104, .200, .298, .398],
                               rtol=RATE_RTOL, atol=0.)  # [kg], independent component accounting
    buffer = unit._material_contributions
    aux, = buffer.aux[buffer.INTRAPHASE]
    key = StateKey('mass_j', PhaseRef('liquid', 0))
    assert set(aux['inlet']) == {key} and set(aux['outlet']) == {key}
    np.testing.assert_allclose(aux['inlet'][key], [.008, .002, .004, .006],
                               rtol=RATE_RTOL, atol=0.)  # [kg/s], 0.02 times feed fractions
    np.testing.assert_allclose(aux['outlet'][key], -.02 * aux['mass'],
                               rtol=RATE_RTOL, atol=0.)  # [kg/s], well-mixed 1 kg tank
    np.testing.assert_allclose(unit.result.mass_j_liquid0.sum(axis=1), 1.,
                               rtol=RATE_RTOL, atol=0.)  # [kg], no created or lost reaction mass


@pytest.mark.integration
def test_unrequested_native_transport_keywords_preserve_default_signature():
    """A mechanism without flags receives no new keyword and preserves mixing."""
    unit = transport_reactor(PassiveMaterial())
    unit.solve_unit(time_grid=[0., 1.], verbose=False)  # [s]
    np.testing.assert_allclose(unit.result.mass_j_liquid0[-1], [.106, .198, .298, .398],
                               rtol=RATE_RTOL, atol=0.)  # [kg], inlet minus initial mixed outlet
