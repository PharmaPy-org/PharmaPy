"""Reactions within one phase.
"""
from __future__ import annotations
from PharmaPy import xp as np
from PharmaPy.DataClasses import StateKey, IntraPhaseProcess, TransferResult
from PharmaPy.Mechanisms.Base import Mechanism


# Reaction rates are in kmol/(m**3 s), i.e. mol/(L s), and reaction enthalpies
# in J/mol, so a rate times an enthalpy needs this exact factor to give W/m**3.
MOL_PER_KMOL = 1e3  # [mol/kmol]


class ReactionMechanism(Mechanism):
    """
    Computes intraphase material generation or consumption.

    Returns
    -------
    species_mass_rates : ndarray
        Species generation/consumption rates.

    aux : dict
        Cached reaction information required by
        get_heat_generation().
    """
    def __init__(
        self,
        kinetics,
        owning_phase,
        molarity_in_L=True
    ):
        super().__init__()
        self.kinetics = kinetics
        self.molarity_in_L = molarity_in_L
        self.owning_phase=owning_phase
    def get_solver_state_rates(
            self,
            process:IntraPhaseProcess,
            phase,
            time,
            completed_state
        )->TransferResult:
        """Species mass rates from the reactions in ``phase``.

        Parameters
        ----------
        process : IntraPhaseProcess
            Process this mechanism serves; its ``phaseref`` keys the rates.
        phase : BasePhase
            Reacting phase, with ``mole_conc`` [kmol/m**3], ``mw``
            [kg/kmol] and ``vol`` [m**3].
        time : float
            Integration time [s], unused here.
        completed_state : dict
            Solver and derived states, unused here.

        Returns
        -------
        TransferResult
            Species mass rates [kg/s], shape ``(phase.num_species,)``, and an
            ``aux`` payload with the ``phase``, the per-reaction
            ``rxn_rates`` [kmol/(m**3 s)] and the ``process``, which
            ``get_heat_generation`` reads.
        """
        temp = phase.temp

        mask = np.array([
            species in self.kinetics.partic_species
            for species in phase.name_species
        ])

        conc = np.maximum(phase.mole_conc,0.0) #sanitize input incase integrator gave slightly negative
        deltah_rxn = None

        if self.kinetics.keq_params is not None:
            deltah_rxn = phase.getHeatOfRxn(
                self.kinetics.stoich_matrix,
                temp,
                mask,
                self.kinetics.delta_hrxn,
                self.kinetics.tref_hrxn
            )


        reaction_rates,species_rates = self.kinetics.get_rxn_rates(
            conc[mask],
            temp,
            return_both=True,
            delta_hrxn = deltah_rxn,
            # The same window the vessel's own positivity limiter uses, so
            # the two guards agree on how far ahead they are looking.
            limiter_dt=self.positivity_horizon,
        )

        species_massPerVol_rates = np.zeros(phase.num_species)
        species_massPerVol_rates = np.set_at(
            species_massPerVol_rates, mask, species_rates)  # [kmol/(m**3 s)]
        species_massPerVol_rates *= phase.mw
        species_mass_rates = species_massPerVol_rates* phase.vol   # kmol/(m3 s) * kg/kmol * m3 = kg/s
        state_rates = {StateKey('mass_j',process.phaseref):species_mass_rates}
        aux = {
                "phase": phase,
                "rxn_rates": reaction_rates,
                "process":process
                }
        result = TransferResult(state_rates=state_rates,aux=aux,net_mass_rate=species_mass_rates.sum())
        return result
    
    def get_heat_generation(self, aux, completed_state, time):
        """Heat released by the reactions in the owning phase.

        Parameters
        ----------
        aux : dict
            Payload from ``get_solver_state_rates``: the ``phase`` and its
            per-reaction ``rxn_rates`` [kmol/(m**3 s)], shape ``(n_rxns,)``.
        completed_state : dict
            Solver and derived states, unused here.
        time : float
            Integration time [s], unused here.

        Returns
        -------
        float
            Heat generation rate [W], positive when the reactions release
            heat (negative reaction enthalpy).
        """
        phase = aux['phase']
        temp = phase.temp
        rk = self.kinetics
        mask = np.array([
            species in rk.partic_species
            for species in phase.name_species
        ])

        deltah_rxn = (
            phase.getHeatOfRxn(
                rk.stoich_matrix,
                temp,
                mask,
                rk.delta_hrxn,
                rk.tref_hrxn
            ))  # [J/mol]
        # rxn_rates are per extent of each reaction divided by its first
        # reactant's coefficient, so the enthalpy, per reaction as written,
        # goes on that basis too, as the legacy reactors do (#22).
        deltah_rate_basis = (
            deltah_rxn / rk.stoich_normalization
        )  # [J/mol of normalized extent]
        heat_density = (
            -(deltah_rate_basis * aux["rxn_rates"]).sum() * MOL_PER_KMOL
        )  # [W/m**3]
        q = heat_density * phase.vol  # [W]
        return q
