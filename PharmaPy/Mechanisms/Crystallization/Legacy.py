"""Rebuilding a population balance from a pre-refactor phase.
"""
from __future__ import annotations
from PharmaPy.Mechanisms.Crystallization.FVM import OneDFVMMechanism
from PharmaPy.Mechanisms.Crystallization.Moments import (
    MomentsPopulationBalance)


# The mechanisms that can own the state of a pre-refactor phase, in the order
# BasePhase.from_legacy asks them.
LEGACY_PHASE_MECHANISMS = (OneDFVMMechanism, MomentsPopulationBalance)


def mechanism_from_legacy_phase(legacy_phase, owning_phase,
                                **mechanism_kwargs):
    """
    Rebuild the mechanism that owns a pre-refactor phase's state.

    Parameters
    ----------
    legacy_phase : object
        The pre-refactor phase, such as a ``PharmaPy.Phases.SolidPhase``.
    owning_phase : BasePhase
        The refactored phase built from it, which the mechanism is for.
    **mechanism_kwargs
        Passed to the mechanism's ``from_legacy_phase``.

    Returns
    -------
    Mechanism or None
        The first of ``LEGACY_PHASE_MECHANISMS`` that claims the phase, built
        from it; None when none claims it.

    Raises
    ------
    NotImplementedError
        If a mechanism claims the phase but cannot rebuild itself from it.
    """
    for candidate in LEGACY_PHASE_MECHANISMS:

        if not candidate.claims_legacy_phase(legacy_phase):
            continue

        built = candidate.from_legacy_phase(legacy_phase, owning_phase,
                                            **mechanism_kwargs)

        if built is None:
            raise NotImplementedError(
                f"{candidate.__name__} claims this "
                f"{type(legacy_phase).__name__} but could not rebuild itself "
                "from it"
            )

        return built

    return None
