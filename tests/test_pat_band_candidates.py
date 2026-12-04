"""Bands proposed for the band height from spectra of known states.

The spectra are built by hand: a sloped solvent baseline with one strong
solvent band, and triangular solute bands of known height on top, so every
expected value follows from the construction.
"""
import numpy as np
import pytest

from PharmaPy import PATSignals

pytestmark = pytest.mark.unit

AXIS = 2000.0 - 4.0 * np.arange(251)  # [cm-1], decreasing from 2000 to 1000 as the instrument writes it


def tent(center, half_width):
    """Return a triangular band of unit height [-] at ``center`` [cm-1], zero from ``half_width`` [cm-1] away."""
    return np.clip(1.0 - np.abs(AXIS - center) / half_width, 0.0, None)


# Solvent alone: a baseline rising by 1e-4 per cm-1 and a band of 0.5 at 1640 cm-1.
SOLVENT = 0.2 + 1e-4 * (AXIS - 1000.0) + 0.5 * tent(1640.0, 40.0)  # [-]
FREE_BAND, SMALL_BAND, ON_SOLVENT_BAND = tent(1700.0, 24.0), tent(1236.0, 32.0), tent(1640.0, 12.0)
# Charge dissolved: bands of 0.04 at 1700, 0.01 at 1236 and 0.03 on top of the solvent
# band at 1640 cm-1, and one of 0.02 at 1008 cm-1 that is still falling where the axis ends.
DISSOLVED = SOLVENT + 0.04 * FREE_BAND + 0.01 * SMALL_BAND + 0.03 * ON_SOLVENT_BAND + 0.02 * tent(1008.0, 16.0)  # [-]
CONTACT = np.array([-1.0, 0.0, 1.0])  # [-] spectrum-to-spectrum change of one state, in units of its amplitude


def steady(free, small, on_solvent):
    """Return three spectra of the dissolved state whose bands scatter by the given amplitudes [-].

    Each spectrum also carries an offset and a tilt, which a band height does not see.
    """
    scatter = CONTACT[:, np.newaxis] * (free * FREE_BAND + small * SMALL_BAND + on_solvent * ON_SOLVENT_BAND)
    return DISSOLVED + scatter + np.array([[0.01], [-0.02], [0.03]]) + np.array([[2e-5], [0.0], [-1e-5]]) * (AXIS - 1500.0)


# Amplitudes -a, 0, +a have a sample standard deviation of a.
QUIET_FREE_BAND = steady(free=2e-4, small=4e-4, on_solvent=3e-3)
NOISY_FREE_BAND = steady(free=2e-3, small=1e-4, on_solvent=3e-3)
TEMPERATURE = np.array([310.0, 314.0, 318.0])  # [K]
# Clear solution: per kelvin the free band grows by 1e-4 and the small one falls by 5e-5,
# while the whole spectrum shifts and tilts.
CLEAR = DISSOLVED + (TEMPERATURE - 314.0)[:, np.newaxis] * (
    1e-4 * FREE_BAND - 5e-5 * SMALL_BAND + 2e-3 + 1e-6 * (AXIS - 1500.0))


def test_bands_are_found_with_their_anchors_and_ranked_by_signal_over_noise():
    found = PATSignals.band_candidates(AXIS, SOLVENT, DISSOLVED, QUIET_FREE_BAND, clear_solution=CLEAR, temperature=TEMPERATURE)

    assert [candidate.peak for candidate in found] == [1700.0, 1236.0, 1640.0]
    assert [candidate.baseline for candidate in found] == [(1676.0, 1724.0), (1204.0, 1268.0), (1628.0, 1652.0)]
    np.testing.assert_allclose([candidate.step for candidate in found], [0.04, 0.01, 0.03], rtol=1e-12)
    np.testing.assert_allclose([candidate.noise for candidate in found], [2e-4, 4e-4, 3e-3], rtol=1e-9)
    np.testing.assert_allclose([candidate.signal_to_noise for candidate in found], [200.0, 25.0, 10.0], rtol=1e-9)
    # Absorbance at the peak: baseline 0.27, 0.2236 and 0.264, the solvent band of 0.5 at 1640, and the solute band.
    np.testing.assert_allclose([candidate.level for candidate in found], [0.31, 0.2336, 0.794], rtol=1e-12)
    # Solvent alone: the flank of its band lifts the anchor at 1676 by 0.05, so the line
    # under 1700 lies 0.025 high; at 1640 its band stands 0.15 above the anchors.
    np.testing.assert_allclose([candidate.low_height for candidate in found], [-0.025, 0.0, 0.15], atol=1e-12)
    np.testing.assert_allclose([candidate.per_kelvin for candidate in found], [1e-4, -5e-5, 0.0], atol=1e-12)


def test_a_larger_band_ranks_lower_when_it_is_noisier():
    found = PATSignals.band_candidates(AXIS, SOLVENT, DISSOLVED, NOISY_FREE_BAND)

    assert [candidate.peak for candidate in found] == [1236.0, 1700.0, 1640.0]
    np.testing.assert_allclose([candidate.signal_to_noise for candidate in found], [100.0, 20.0, 10.0], rtol=1e-9)
    assert all(np.isnan(candidate.per_kelvin) for candidate in found)  # no clear-solution spectra were given


def test_window_and_absorbance_limit_leave_bands_out():
    in_window = PATSignals.band_candidates(AXIS, SOLVENT, DISSOLVED, QUIET_FREE_BAND, window=(1100.0, 1400.0))
    below_limit = PATSignals.band_candidates(AXIS, SOLVENT, DISSOLVED, QUIET_FREE_BAND, maximum_absorbance=0.7)

    assert [candidate.peak for candidate in in_window] == [1236.0]
    assert [candidate.peak for candidate in below_limit] == [1700.0, 1236.0]  # 0.794 at 1640 cm-1 is above the limit


def test_the_direction_of_the_axis_does_not_matter():
    found = PATSignals.band_candidates(AXIS, SOLVENT, DISSOLVED, QUIET_FREE_BAND, clear_solution=CLEAR, temperature=TEMPERATURE)
    reversed_axis = PATSignals.band_candidates(AXIS[::-1], SOLVENT[::-1], DISSOLVED[::-1], QUIET_FREE_BAND[:, ::-1],
                                               clear_solution=CLEAR[:, ::-1], temperature=TEMPERATURE)

    assert [(candidate.peak, candidate.baseline) for candidate in reversed_axis] == [
        (1700.0, (1676.0, 1724.0)), (1236.0, (1204.0, 1268.0)), (1640.0, (1628.0, 1652.0))]
    for name in ("step", "noise", "low_height", "level", "per_kelvin"):
        np.testing.assert_allclose([getattr(candidate, name) for candidate in reversed_axis],
                                   [getattr(candidate, name) for candidate in found], rtol=1e-9, atol=1e-15, err_msg=name)


def test_a_candidate_is_what_band_height_reads():
    first = PATSignals.band_candidates(AXIS, SOLVENT, DISSOLVED, QUIET_FREE_BAND)[0]

    height = PATSignals.band_height(AXIS, np.stack((SOLVENT, DISSOLVED)), first.peak, first.baseline)

    np.testing.assert_allclose(height, [-0.025, 0.015], atol=1e-12)  # solvent alone, then 0.04 more
    assert height[1] - height[0] == pytest.approx(first.step, rel=1e-12)


def test_states_without_a_band_or_without_scatter():
    assert PATSignals.band_candidates(AXIS, SOLVENT, SOLVENT, QUIET_FREE_BAND) == []
    # The dissolved state is the lower one here, so its bands are dips, not peaks.
    assert PATSignals.band_candidates(AXIS, DISSOLVED, SOLVENT, QUIET_FREE_BAND) == []
    still = PATSignals.band_candidates(AXIS, SOLVENT, DISSOLVED, np.stack((DISSOLVED, DISSOLVED)))
    assert [candidate.peak for candidate in still] == [1700.0, 1640.0, 1236.0]  # the order of the axis
    assert all(candidate.noise == 0.0 and candidate.signal_to_noise == float("inf") for candidate in still)


def test_inputs_that_do_not_fit_are_refused():
    with pytest.raises(ValueError, match=r"Shapes disagree: axis \(251,\), low \(250,\), high \(251,\)"):
        PATSignals.band_candidates(AXIS, SOLVENT[1:], DISSOLVED, QUIET_FREE_BAND)
    with pytest.raises(ValueError, match=r"two or more of 251 points each; got shape \(1, 251\)"):
        PATSignals.band_candidates(AXIS, SOLVENT, DISSOLVED, QUIET_FREE_BAND[:1])
    with pytest.raises(ValueError, match=r"two or more of 251 points each; got shape \(251,\)"):
        PATSignals.band_candidates(AXIS, SOLVENT, DISSOLVED, DISSOLVED)
    with pytest.raises(ValueError, match="clear-solution spectra and their temperatures together"):
        PATSignals.band_candidates(AXIS, SOLVENT, DISSOLVED, QUIET_FREE_BAND, clear_solution=CLEAR)
    with pytest.raises(ValueError, match="clear-solution spectra and their temperatures together"):
        PATSignals.band_candidates(AXIS, SOLVENT, DISSOLVED, QUIET_FREE_BAND, temperature=TEMPERATURE)
    with pytest.raises(ValueError, match=r"one temperature each; got \(3, 251\) and \(2,\)"):
        PATSignals.band_candidates(AXIS, SOLVENT, DISSOLVED, QUIET_FREE_BAND, clear_solution=CLEAR, temperature=TEMPERATURE[:2])
    with pytest.raises(ValueError, match="must span at least two temperatures"):
        PATSignals.band_candidates(AXIS, SOLVENT, DISSOLVED, QUIET_FREE_BAND, clear_solution=CLEAR,
                                   temperature=np.full(3, 314.0))
    with pytest.raises(ValueError, match="window limits must increase; got 1400 to 1100 cm-1"):
        PATSignals.band_candidates(AXIS, SOLVENT, DISSOLVED, QUIET_FREE_BAND, window=(1400.0, 1100.0))
