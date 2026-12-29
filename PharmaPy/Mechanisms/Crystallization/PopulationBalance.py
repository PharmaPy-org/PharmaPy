"""What every crystal population balance shares, whatever its numerical method.
"""
from __future__ import annotations
import warnings
from PharmaPy import xp as np
from PharmaPy.DataClasses import (
    StateVariable, PhaseConnection, StateKey, TransferResult, StateEvent)
from PharmaPy.Phases_Refactored import BasePhase
from PharmaPy.Errors import PharmaPySpecificationError
from time import perf_counter
from PharmaPy.Mechanisms.Base import CrossPhaseTransferMechanism


def growth_size_factor(sizes, growth_params):
    """Size factor of the growth rate, G(L) = G0 * (1 + beta*L)**alpha.

    Parameters
    ----------
    sizes : float or numpy.ndarray
        Crystal sizes L [um].
    growth_params : array-like
        Growth parameters of ``CrystKinetics``; entries 3 and 4 are alpha
        [-] and beta [1/um].

    Returns
    -------
    float or numpy.ndarray
        ``(1 + beta*L)**alpha`` [-], shaped like ``sizes``.
    """
    alpha, beta = np.asarray(growth_params, dtype=float)[3:5]  # [-], [1/um]
    return (1 + beta * np.asarray(sizes, dtype=float)) ** alpha


class PopulationBalanceMechanism(CrossPhaseTransferMechanism):
    """
    Base class for crystallization population balance mechanisms.

    Responsibilities
    ----------------
    * Evaluate crystallization kinetics.
    * Compute supersaturation/solubility.
    * Compute distribution moments.
    * Convert crystal growth into species transfer rates.
    * Define common output variables.

    Child classes are responsible only for solving the population
    balance equation (FVM, MOM, QMOM, etc.).
    """

    def __init__(
        self,
        owning_phase:BasePhase,
        target_components:str|list,
        solvent_name:str,
        kinetics=None,
        density=None,
        kv=1,
        fraction=None
    ):
        """
        owning_phase: BasePhase the instance of the phase that owns the population balance (e.g. the solid phase for a crystallization)
            the owning_phase.mass_frac should be the mass_frac of the resulting members. for multiple mass_frac
            you will need multiple mechanisms
        kinetics: the kinetics object that describes how the mechanism takes place. If it is not present, 
            the mechanism only exists to track state properties not dynamics
        kv: float the volumetric shape factor
            
        """
        super().__init__()
        self._mechanism_kinetics = kinetics
        self.owning_phase = owning_phase
        if isinstance(target_components, str):
            target_components = [target_components]
        self.target_components = target_components
        self.solvent_name =solvent_name
        
        self._density = density

        if self.target_components is not None:
            self.target_ind = []
            for tc in self.target_components:
                name_bool = [name == tc for name in self.owning_phase.name_species] #TODO check that it selects correctly
                self.target_ind.append(np.where(name_bool)[0][0])
        self.solvent_ind = self.owning_phase.name_species.index(self.solvent_name)
        self._bind_kinetics_target(kinetics)

        
        self.kv = kv
        self.output_states=[StateVariable(name="supersat",dim=len(self.target_ind),units="-",state_type="post", compute_value=self.compute_supersat_output),
                    StateVariable(name="solubility",dim=len(self.target_ind),units="kg/m3",state_type="post",compute_value=self.compute_solubility_output),
                    StateVariable(name="mu_n",dim=4,index=[0, 1, 2, 3],units="m**n",state_type="post", compute_value=self.compute_moments_output)]
        if fraction is None:
            fraction = np.zeros(self.owning_phase.num_species)
            fraction[self.target_ind] = np.full(len(self.target_components),1/len(self.target_components))
        self.fraction = fraction

        # Set on every right-hand side evaluation; see _slurry_volume.
        self.slurry_volume = None

        # The liquid this population is suspended in, set when the vessel
        # wires its phase connections. Needed to turn an intensive population
        # into an inventory at any point, not just after a solve.
        self.liquid_phase = None

        self._timers = {}

    def _bind_kinetics_target(self, kinetics):
        """Default ``kinetics.target_idx`` to the mechanism's first target index.

        Parameters
        ----------
        kinetics : CrystKinetics or None
            Kinetics instance being attached to the mechanism.
        """
        if (kinetics is not None
                and getattr(kinetics, "target_idx", None) is None
                and getattr(self, "target_ind", None)):
            kinetics.target_idx = self.target_ind[0]

    @property
    def mechanism_kinetics(self):
        if self._mechanism_kinetics is not None:
            return self._mechanism_kinetics
        raise AttributeError("No kinetics were specified")
    
    @mechanism_kinetics.setter
    def mechanism_kinetics(self,value):
        if value is not None:
            self._bind_kinetics_target(value)
            self._mechanism_kinetics = value
            

    def getDensity(self):
        return self.density
    
    @property
    def density(self):
        if self._density is not None:
            return self._density
        return self.owning_phase.density
    
    def get_overrides(self):
        overrides = {
            "mass": self.get_mass,
            "set_mass": self.set_mass,
        }

        if self._density is not None:
            overrides["getDensity"] = self.getDensity

        return overrides
    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    # x_grid is in microns. Moments are reported in m**n, one factor of this
    # per moment order, matching SolidPhase.getMoments.
    MOMENT_UNIT_FACTOR = 1e-6

    @staticmethod
    def _per_slurry_volume(population, vol_slurry):
        """An old total (or flow) population as a density per m3 of slurry.

        Parameters
        ----------
        population : array-like
            Population of an old solid: a total in the vessel for a phase, or
            a flow for a stream, in any per-size or per-moment unit.
        vol_slurry : float or None
            Slurry volume [m**3] of the phase, or slurry volumetric flow
            [m**3/s] of the stream.

        Returns
        -------
        numpy.ndarray
            The population per m**3 of slurry.

        Raises
        ------
        ValueError
            If the population is not empty and ``vol_slurry`` is missing or
            not positive.
        """
        population = np.asarray(population, dtype=float)

        if not np.any(population):
            return population

        if vol_slurry is None or not vol_slurry > 0:
            raise ValueError(
                "Converting an old solid needs the volume, or volumetric "
                "flow, of the slurry it belongs to: its crystals are a total "
                "or a flow, and this stack stores them per m3 of slurry. "
                "Convert the whole slurry with MixedPhase.from_legacy.")

        return population / vol_slurry

    def compute_moments(
        self,
        distrib,
        x_grid,
    ):
        """
        Compute moments from a number density distribution, in m**n.

        ``x_grid`` is in microns, so the raw integral is in micron**n. The
        conversion to metres is what SolidPhase.getMoments applies, and the
        original crystallizer relies on it: its kinetics and its
        ``vol_solid = mu_n[3] * kv`` both expect m**n. Returning the raw
        micron-based integral instead silently rescaled mu_1 by 1e6, mu_2 by
        1e12 and mu_3 by 1e18.

        Use compute_second_moment / compute_third_moment where a micron-based
        integral is wanted instead.

        Parameters
        ----------
        distrib : numpy.ndarray
            Number density [#/(um m3 slurry)], shape ``(num_grid,)``.
        x_grid : numpy.ndarray
            Size grid [um], shape ``(num_grid,)``.

        Returns
        -------
        numpy.ndarray
            Moments mu_0..mu_3 [m**n/m3 slurry], shape ``(4,)``.
        """

        moments = np.zeros(4)  # [um**n/m3 slurry]

        for n in range(4):
            moments = np.set_at(
                moments, n,
                self.integrate_over_size(distrib * x_grid**n, x_grid))

        return moments * self.MOMENT_UNIT_FACTOR ** np.arange(4)

    def integrate_over_size(self, integrand, x_grid=None):
        """Quadrature for a moment integral.

        A scheme that carries cell averages must integrate them the same way
        it advances them, or its moments do not obey its own conservation
        law. Subclasses override this; the generic rule is the trapezoid.
        """
        return np.trapezoid(integrand, self.x_grid if x_grid is None
                            else x_grid)

    
    def liquid_in_solubility_basis(self, liquid):
        """Liquid composition converted into the kinetics' declared basis.

        A solubility correlation is just numbers; which composition basis it
        was fitted in lives only in the person who fitted it. CrystKinetics
        now states it, and this converts the liquid to match, so the
        supersaturation and the solubility are always compared like for like.

        Previously this was hard-coded to mass per volume of *pure solvent*
        while original PharmaPy feeds solubility_temp a mass concentration on
        a *solution* basis -- a silent ~5% offset on concentration that the
        exponents amplified to ~13% on growth and ~31% on nucleation.
        """
        basis = getattr(self.mechanism_kinetics, 'solubility_basis',
                        'mass_per_volume_solution')

        if basis == 'mass_per_volume_solution':
            return liquid.mass_conc

        if basis == 'mole_per_volume_solution':
            return liquid.mole_conc

        if basis == 'mass_per_mass_solution':
            return liquid.mass_frac

        if basis == 'mole_frac':
            return liquid.mole_frac

        mass_solvent = liquid.mass_j[self.solvent_ind]

        if basis == 'mass_per_mass_solvent':
            return liquid.mass_j / mass_solvent

        if basis == 'mass_per_volume_solvent':
            solvent_weights = np.zeros(liquid.num_species, dtype=bool)
            solvent_weights[self.solvent_ind] = True
            rho_solvent = liquid.getDensityPure(
                'liquid', liquid.temp,
                weights=solvent_weights)[0][self.solvent_ind]  # [kg/m**3]
            return liquid.mass_j / mass_solvent * rho_solvent

        raise ValueError(
            f"Unknown solubility basis {basis!r}. Valid bases are "
            f"{list(getattr(self.mechanism_kinetics, 'SOLUBILITY_BASES', ()))}"
        )
    def compute_supersaturation(
        self,
        liquid,
    ):
        """Evaluate concentration, supersaturation driving force, and solubility.

        Parameters
        ----------
        liquid : BasePhase
            Liquid phase containing the crystallizing species and solvent.

        Returns
        -------
        conc : ndarray
            Species concentrations in the declared solubility basis.
        supersat : float or ndarray
            Supersaturation driving force on the declared ``sup_sat_type``
            basis (``c - c_sat`` for ``'absolute'``, ``(c - c_sat) / c_sat``
            for ``'relative'`` and deprecated ``'ratio'``).
        solubility : float or ndarray
            Equilibrium solubility in the declared solubility basis.
        """
        conc = self.liquid_in_solubility_basis(liquid)
        # An index array, because a traced array refuses a list.
        conc_target = conc.T[
            np.asarray(self.target_ind)]  # [units of the solubility basis]
        solubility = self.mechanism_kinetics.get_solubility(liquid.temp, conc)
        supersat = self.mechanism_kinetics._driving_force(conc_target, solubility)

        return conc, supersat, solubility

    # ------------------------------------------------------------------
    # Crystal -> liquid coupling
    # ------------------------------------------------------------------

    def compute_species_transfer(
        self,
        crystal_mass_rate,
        liquid,
    ):
        """
        Convert crystal growth (kg crystal/s)
        into species transfer.

        Positive crystal growth removes material
        from the liquid.

        Parameters
        ----------
        crystal_mass_rate : float
            Mass rate into the crystals [kg/s], negative for dissolution.
        liquid : BasePhase
            Liquid the crystals are suspended in.

        Returns
        -------
        numpy.ndarray
            Mass rates of the liquid species [kg/s], shape
            ``(num_species,)``: ``-crystal_mass_rate`` split equally over the
            target components, and zero for every other species.
        """

        rates = np.zeros(liquid.num_species)  # [kg/s]

        mask = self.target_ind

        # Assume equal split unless overridden later.
        rates = np.set_at(rates, np.asarray(mask),
                          -crystal_mass_rate / len(mask))  # [kg/s]

        return rates

    def transfer_volume_rate(self, crystal_mass_rate, species_rates, liquid):
        """Rate at which the transfer changes the slurry volume.

        Parameters
        ----------
        crystal_mass_rate : float
            Mass rate into the crystals [kg/s], negative for dissolution.
        species_rates : ndarray
            Mass rates of the liquid species [kg/s], shape
            ``(num_species,)``, as ``compute_species_transfer`` returns them.
        liquid : BasePhase
            Liquid the crystals are suspended in.

        Returns
        -------
        float
            Rate of change of the slurry volume [m**3/s]: the crystal volume
            gained at the crystal density plus the liquid volume lost at the
            pure-species liquid densities.

        Notes
        -----
        Exact for the ideal-volume mixing rule of
        ``ThermoModule.getDensityMix``, under which the liquid volume is
        ``sum(mass_i / rho_i)``, at constant temperature. The population is
        carried per m**3 of slurry, so this volume change dilutes or
        concentrates it; see ``get_dilution_contributions``. With the crystal
        density equal to the solute's liquid density the two terms cancel,
        which is why an equal-density fixture never showed the missing term.

        Only the species that move need a liquid density. A trace cannot
        say which those are, so it uses every species, and one that does not
        move adds zero volume. Every species then needs ``rho_liq`` data, as
        for any traced composition (``_check_species_rows``).
        """
        rates = np.asarray(species_rates, dtype=float)  # [kg/s] per species
        active = rates != 0.0
        vol_rate_solid = crystal_mass_rate / self.density  # [m**3/s]

        if np.is_traced((rates, vol_rate_solid)):
            rho_liquid_pure, _ = liquid.getDensityPure(
                'liquid', liquid.temp)  # [kg/m**3] per species
            return vol_rate_solid + np.sum(
                rates / rho_liquid_pure)  # [m**3/s]

        if not np.any(active):
            return float(vol_rate_solid)

        rho_liquid_pure, _ = liquid.getDensityPure(
            'liquid', liquid.temp, weights=active)  # [kg/m**3] per species
        vol_rate_liquid = float(np.sum(
            rates[active] / rho_liquid_pure[active]))  # [m**3/s]

        return float(vol_rate_solid + vol_rate_liquid)

    # ------------------------------------------------------------------
    # API for child classes
    # ------------------------------------------------------------------

    def solve_population_balance(
        self,
        liquid:BasePhase,
        solid:BasePhase,
        completed_state:dict[StateKey],
        time:float,
    )->TransferResult:
        """
        Child classes implement this.

        Returns
        -------
        distribution_rate
        crystal_mass_rate
        aux
        """

        raise NotImplementedError

    # ------------------------------------------------------------------
    # Vessel interface
    # ------------------------------------------------------------------

    def get_solver_state_rates(
        self,
        source_phase:BasePhase,
        sink_phase:BasePhase,
        connection:PhaseConnection,
        completed_state:dict[StateKey],
        time:float,
    )->tuple[dict[StateKey],dict]:
        """
        Called by the vessel.

        Crystallization runs liquid -> solid, but dissolution is wired as a
        second connection running solid -> liquid, so source and sink swap
        roles between the two. The population balance is written in terms of
        liquid and solid, not source and sink, so identify them by phase
        family rather than by connection direction. Reading them positionally
        bound the solid to the liquid slot on the dissolution connection,
        where its all-zero mass_j produced 0/0 and poisoned the whole
        right-hand side with NaN.
        """
        liquid_phase, solid_phase = self._orient_phases(source_phase,
                                                        sink_phase)

        t0 = perf_counter()
        result= self.solve_population_balance(liquid_phase,solid_phase,completed_state,time,connection)
        self._timers['pop_balance_solve_total'] = self._timers.get('pop_balance_solve_total',0)+perf_counter()-t0
        if not hasattr(self,"liquid_phase_ref"):
            self.liquid_phase_ref = self._liquid_phaseref(connection)

        result.aux.update(
            {
                "connection": connection,
                "state_rates": result.state_rates,
                "liquid_phase": liquid_phase,
                "solid_phase": solid_phase,
            }
        )
        return result

    @staticmethod
    def _orient_phases(source_phase, sink_phase):
        """Return (liquid, solid) regardless of connection direction."""
        if getattr(source_phase, 'phase_family', None) == 'solid':
            return sink_phase, source_phase

        return source_phase, sink_phase

    def _liquid_phaseref(self, connection):
        """The PhaseRef naming the liquid side of this connection."""
        if connection.source_phaseref.phase_type == 'solid':
            return connection.sink_phaseref

        return connection.source_phaseref

    # ------------------------------------------------------------------
    # Heat generation
    # ------------------------------------------------------------------

    def get_heat_generation(
        self,
        aux,
        completed_state,
        time,
    ):
        """
        Heat of crystallization.

        Default assumes none.
        """

        return 0.0

    def get_events(self, unit):
        """
        Crystallization changes regime when supersaturation changes sign:
        growth and primary nucleation above zero, dissolution below. The
        kinetics branch there, so the right-hand side is only piecewise
        smooth, and the integrator has to be told where the corner is instead
        of hunting for it with short steps.
        """

        if self._mechanism_kinetics is None:
            return []

        liquid_ref = getattr(self, "liquid_phase_ref", None)

        if liquid_ref is None:
            return []

        def supersaturation_sign(time, completed_state, unit):
            liquid = unit.Phases.get_phase_from_ref(liquid_ref)
            supersat = np.atleast_1d(self.compute_supersaturation(liquid)[1])
            return np.as_float(supersat[0])

        # Growth, dissolution and nucleation all vanish at zero
        # supersaturation, so the rates are continuous across it.
        return [
            StateEvent(
                name=f"supersaturation_sign[{type(self).__name__}]",
                function=supersaturation_sign,
                direction=0,
                terminal=False,
                source=self,
                continuous_rates=True,
            )
        ]

    def compute_supersat_output(
        self,
        state_var,
        time,
        completed_state,
        context,
        resolved_inlets=None,
        resolved_outlets=None,
        operating_conditions=None,
    ):
        """
        Compute supersaturation from the current replay state.

        This is the StateVariable.compute_value interface. The mechanism
        itself is the context during replay.
        """

        liquid = context.Phases.get_phase_from_ref(
            self.liquid_phase_ref
        )


        return self.compute_supersaturation(liquid)[1]

    def compute_solubility_output(
        self,
        state_var,
        time,
        completed_state,
        context,
        resolved_inlets=None,
        resolved_outlets=None,
        operating_conditions=None,
    ):
        """
        Compute solubility from the current replay state.
        """

        liquid = context.Phases.get_phase_from_ref(
            self.liquid_phase_ref
        )

        return self.compute_supersaturation(liquid)[2]

    def compute_moments_output(
        self,
        state_var,
        time,
        completed_state,
        context,
        resolved_inlets=None,
        resolved_outlets=None,
        operating_conditions=None,
    ):
        distribution = completed_state[
            StateKey(
                self.distribution_state_name,
                self.owning_phase_ref,
            )
        ]

        return self.compute_moments(
            distribution,
            self.x_grid,
        )
    
    # ---------------- basis helpers ----------------
    #
    # The population state is a number DENSITY per m3 of slurry. The slurry
    # volume therefore appears at exactly two boundaries, where an intensive
    # quantity becomes an extensive one: the mass transfer leaving the
    # population balance, and the solid inventory. Nowhere else -- in
    # particular NOT on the nucleation rate, which is already #/(s m3 slurry).
    #
    # The old `scale` argument was meant as numerical conditioning, but it
    # multiplied the state without being divided back out of the moments, so
    # it acted as a nucleation multiplier and moved a batch answer by 1e8
    # between scale=1 and scale=1e-9. It is accepted and ignored now; solver
    # tolerances do this job.

    @staticmethod
    def _reject_scale(scale):
        if scale is None or scale == 1:
            return

        warnings.warn(
            'scale= is deprecated and ignored. It was meant as numerical '
            'conditioning but leaked into the physics, acting as a '
            'nucleation multiplier. The population balance is now written so '
            'that no conditioning factor is needed.',
            DeprecationWarning,
            stacklevel=3,
        )

    def true_state(self, state):
        """Kept so callers written against the scaled state still work."""
        return np.asarray(state, dtype=float)

    def slurry_volume_from(self, liquid, true_state):
        """Slurry volume implied by the liquid volume and the solid fraction.

        Under the intensive basis kv * mu_3 is a volume FRACTION (m3 of
        crystal per m3 of slurry), not a volume, so the old
        ``vol_liquid + kv*mu_3`` no longer makes sense dimensionally:
        vol_slurry = vol_liquid / (1 - phi).

        Takes the TRUE (unscaled) population state and asks
        solid_volume_fraction for phi, so there is one convention for the
        fraction rather than one helper wanting micron-based moments and
        another metre-based ones.

        Parameters
        ----------
        liquid : BasePhase
            Liquid the crystals are suspended in, with its volume ``vol``
            [m**3].
        true_state : numpy.ndarray
            Population per m**3 of slurry: a number density
            [#/(um m3 slurry)] or moments [um**k/m3 slurry].

        Returns
        -------
        float or traced array
            Slurry volume [m**3], also kept in ``self.slurry_volume``.

        Notes
        -----
        phi is clipped to [0, 1 - 1e-12] so that the division stays finite
        and positive. A traced fraction or volume has no number for ``min``,
        ``max`` and ``float``, so ``np.clip`` clips it.
        """
        phi = self.solid_volume_fraction(true_state)  # [-]
        vol_liquid = liquid.vol  # [m**3]

        if np.is_traced((phi, vol_liquid)):
            vol_slurry = vol_liquid / (
                1.0 - np.clip(phi, 0.0, 1.0 - 1e-12))  # [m**3]
        else:
            phi = min(max(phi, 0.0), 1.0 - 1e-12)  # [-]
            vol_slurry = float(vol_liquid) / (1.0 - phi)  # [m**3]

        self.slurry_volume = vol_slurry

        return vol_slurry

    def _slurry_volume(self, true_state=None):
        """Slurry volume for the inventory accessors.

        The inventory is read DURING a right-hand side evaluation -- the
        solid's vol setter calls set_mass -- and that can happen before
        solve_population_balance has run and cached a volume. So compute it
        from the liquid phase when one is known, and only fall back to the
        cache. Raising here instead surfaced as an opaque
        'repeated recoverable right-hand side errors' from CVode.

        Parameters
        ----------
        true_state : numpy.ndarray, optional
            Population per m**3 of slurry: a number density
            [#/(um m3 slurry)] or moments [um**k/m3 slurry]. None reads the
            cache.

        Returns
        -------
        float or traced array
            Slurry volume [m**3]: from ``slurry_volume_from`` when the liquid
            and the population are known, otherwise the last one it found,
            and 0.0 when there is none.

        Raises
        ------
        AttributeError, TypeError, ValueError
            From ``slurry_volume_from``, under a trace only. An operation a
            tracer refuses raises a TypeError, and falling back to the cache
            would fix the slurry volume of one past point into the recorded
            right-hand side.
        """
        liquid = getattr(self, 'liquid_phase', None)

        if liquid is not None and true_state is not None:
            try:
                return self.slurry_volume_from(liquid, true_state)
            except (AttributeError, TypeError, ValueError):
                if np.is_traced((true_state, getattr(liquid, 'mass', None))):
                    raise

        if self.slurry_volume is not None:
            return self.slurry_volume

        return 0.0

    # ---------------- flow terms ----------------
    #
    # MultiPhaseVessel calls these for every resolved transfer whose
    # vessel-side phase owns this mechanism. Neither was implemented, so
    # both fell through to Mechanism's empty dict and crystals never
    # entered through a feed nor left with the product: a continuous
    # crystallizer was a batch crystallizer with liquid flowing past it.
    #
    # Reference is old MSMPR.material_balances (Crystallizers.py), which
    # writes the same expression for both discretisations:
    #
    #     tau_inv    = input_flow / vol
    #     flow_state = tau_inv * (input_state - state)
    #
    # for a per-slurry-volume population n, which is exactly the basis
    # these mechanisms carry, so it applies unchanged:
    #
    #     dn/dt = (Q / vol) * n_in  -  (Q / vol) * n
    #
    # the first term being the inlet half and the second the outlet half.
    #
    # SIGN CONVENTION: both hooks return a positive magnitude. The vessel
    # adds inlet contributions and SUBTRACTS outlet ones
    # (MultiPhaseVessel.add_outlet_terms does '-= value', matching how it
    # treats species_flow), so returning a negative rate here would feed
    # crystals back in rather than withdrawing them.
    #
    # Both terms are exactly zero for a vessel with no connections, which
    # keeps a batch crystallizer untouched. They live on the base class so
    # a resolved distribution and a set of moments behave identically --
    # the moments path having silently had no flow terms at all.

    # Populations are carried in micron-based units, so a third moment
    # needs this to become m3.
    VOLUME_UNIT_FACTOR = 1e-18

    @property
    def flow_state_name(self):
        """The population state that travels with the stream."""
        for attr in ('distribution_state_name', 'moments_state_name'):

            name = getattr(self, attr, None)

            if name:
                return name

        return None

    def _flow_state_key(self):
        return StateKey(self.flow_state_name, self.owning_phase_ref)

    def _validate_inlet_state(self, value):
        """Hook for a subclass to reject a feed it cannot accept."""
        return value

    def solid_volume_fraction(self, value):
        """Solid volume per m3 of slurry, from a per-slurry-volume state.

        Used to split a slurry feed's volumetric flow between its phases.
        """
        raise NotImplementedError

    @staticmethod
    def _per_volume(vol_flow, volume):
        """Return a flow per volume held, zero where nothing is held.

        Parameters
        ----------
        vol_flow : float or traced array
            Volumetric flow [m**3/s].
        volume : float or traced array
            Volume it enters, leaves or dilutes [m**3].

        Returns
        -------
        numpy.ndarray or traced array
            ``vol_flow / volume`` [1/s], and 0 for a volume of zero or less.

        Notes
        -----
        The traced form of the flow terms, which on numbers return no rate
        at all for a volume of zero or less. The division takes a volume of
        1 there, so the quotient ``np.where`` discards stays finite.
        """
        holding = volume > 0

        return np.where(
            holding, vol_flow / np.where(holding, volume, 1.0), 0.0)  # [1/s]

    @staticmethod
    def _rescale_factor(target, current, known=True):
        """Return the factor that takes a third moment to a target.

        Parameters
        ----------
        target : float or traced array
            Third moment to reach [um**3/m3 slurry].
        current : float or traced array
            Third moment of the population [um**3/m3 slurry].
        known : bool or traced array, optional
            Whether the slurry volume behind ``target`` is known. Default
            True.

        Returns
        -------
        numpy.ndarray or traced array
            ``target / current`` [-]; 0 for a zero target, which empties the
            population; and NaN for a nonzero target of a population whose
            third moment is not positive. Without a known volume, 1 for a
            zero target, which leaves the population unchanged, and NaN for
            any other.

        Notes
        -----
        The traced form of the branches of ``set_mass`` and
        ``set_third_moment``, which raise where this gives NaN: a traced
        value cannot raise, and the integrator stops on the NaN. Only the
        factor is selected, not the rescaled population, so that no NaN of a
        discarded case reaches a derivative of the population.
        """
        holding = current > 0
        ratio = target / np.where(holding, current, 1.0)  # [-]
        rescaled = np.where(target == 0, 0.0,
                            np.where(holding, ratio, np.nan))  # [-]

        return np.where(known, rescaled,
                        np.where(target == 0, 1.0, np.nan))  # [-]

    def _inlet_population_density(self, stream_phase):
        """Feed population per m3 of feed slurry.

        Parameters
        ----------
        stream_phase : BasePhase
            Feed phase whose population mechanism, if it has one, publishes
            the crystals the feed carries.

        Returns
        -------
        numpy.ndarray or None
            Feed population in this mechanism's flow state: a number density
            [#/(um m3 of feed slurry)] or moments [um**k/m3 of feed slurry].
            None for a feed without crystals, which has no population
            mechanism or no population state.

        Raises
        ------
        PharmaPySpecificationError
            If the feed carries its crystals in a population state with
            another name: moments into a vessel that resolves the size
            distribution, or the same form under another state name. The
            feed is read by state name, so skipping that state would lose
            every crystal in the feed without a word.

        Notes
        -----
        The population is per m3 of slurry because MultiPhaseVessel.outputs
        publishes it in that basis, which is how the legacy crystallizers
        moved it between units.
        """
        name = self.flow_state_name

        for mechanism in getattr(stream_phase, 'mechanisms', None) or ():
            feed_state_name = getattr(mechanism, 'flow_state_name', None)

            if feed_state_name is None:
                continue

            if feed_state_name != name:
                raise PharmaPySpecificationError(
                    'A feed carrying its crystals as %s state %r cannot '
                    'enter this vessel, whose %s carries them as %r. The '
                    'vessel reads the feed population by state name, so '
                    'those crystals would be lost. A size distribution and '
                    'moments cannot share a name: moments do not determine a '
                    'size distribution, and a distribution is not converted '
                    'into moments. Give both units the same population form '
                    'and state name.'
                    % (type(mechanism).__name__, feed_state_name,
                       type(self).__name__, name))

            value = getattr(mechanism, name, None)

            if value is None:
                continue

            return self._validate_inlet_state(
                np.asarray(value, dtype=float))

        return None

    def get_inlet_contributions(self, stream_phase, vessel_phase, amount,
                                completed_state):
        """Crystal inflow carried by a slurry feed.

        Parameters
        ----------
        stream_phase : BasePhase
            Feed phase whose population mechanism publishes the feed
            population per m**3 of feed slurry.
        vessel_phase : BasePhase
            Solid phase of the vessel, which owns this mechanism.
        amount : float
            Volumetric flow of the whole feed slurry [m**3/s].
        completed_state : dict
            Solver and derived states keyed by ``StateKey``.

        Returns
        -------
        dict
            ``{flow state key: (amount / V_slurry) * n_in}``, in the
            population's units per second; empty when there is no feed, no
            feed population or no slurry volume.

        Notes
        -----
        A trace cannot ask whether a feed or a volume is zero, so it always
        gives the rate, which is zero in both cases (``_per_volume``).
        """
        if not np.is_traced(amount) and not amount:
            return {}

        density = self._inlet_population_density(stream_phase)

        if density is None:
            return {}

        # 'amount' is the WHOLE slurry flow of the feed (MultiPhaseVessel.
        # add_inlet_terms), so it is divided by the vessel's SLURRY volume,
        # not by the volume of the solid phase that owns this mechanism (the
        # crystal volume). Dividing by the latter overstated the crystal
        # inflow by 1/phi, and gave none at all into a vessel without
        # crystals yet. Intensive state, so this is the MSMPR form directly:
        #     dn/dt = (Q/V_slurry) * (n_in - n)
        key = self._flow_state_key()
        state = completed_state.get(key)

        if state is None:
            state = getattr(self, self.flow_state_name)

        vol_slurry = self._slurry_volume(
            self.true_state(np.asarray(state, dtype=float)))  # [m**3]

        if np.is_traced((amount, vol_slurry)):
            return {key: self._per_volume(amount, vol_slurry) * density}

        if vol_slurry <= 0:
            return {}

        return {key: (amount / vol_slurry) * density}

    def get_outlet_contributions(self, stream_phase, vessel_phase, amount,
                                 completed_state):
        """Crystal outflow carried by the product.

        Parameters
        ----------
        stream_phase : BasePhase
            Solid phase of the outlet stream, unused here.
        vessel_phase : BasePhase
            Solid phase of the vessel, which owns this mechanism, with its
            volume ``vol`` [m**3].
        amount : float
            Volumetric flow drawn from ``vessel_phase`` [m**3/s].
        completed_state : dict
            Solver and derived states keyed by ``StateKey``.

        Returns
        -------
        dict
            ``{flow state key: (amount / vol) * n}``, in the population's
            units per second, as a positive magnitude that the vessel
            subtracts; empty when nothing is drawn or the phase holds no
            volume.

        Notes
        -----
        A trace cannot ask whether the flow or the volume is zero, so it
        always gives the rate, which is zero in both cases
        (``_per_volume``).
        """

        if not np.is_traced(amount) and not amount:
            return {}

        vol = getattr(vessel_phase, 'vol', 0.0)  # [m**3]
        traced = np.is_traced((amount, vol))

        if traced:
            vol = 0.0 if vol is None else vol  # [m**3]
        else:
            vol = vol or 0.0  # [m**3]

        if not traced and vol <= 0:
            # Nothing held, so nothing to withdraw. The population is zero
            # here in any case, so the term would vanish anyway; the guard
            # is only to keep amount/vol finite.
            return {}

        key = self._flow_state_key()
        state = completed_state.get(key)

        if state is None:
            state = getattr(self, self.flow_state_name)

        if traced:
            return {key: self._per_volume(amount, vol)
                    * np.asarray(state, dtype=float)}

        return {key: (amount / vol) * np.asarray(state, dtype=float)}

    def get_dilution_contributions(self, net_vol_flow, completed_state):
        """Dilution of the population as the slurry volume changes.

        Parameters
        ----------
        net_vol_flow : float
            Rate of change of the slurry volume [m**3/s]: the volumetric
            inflow minus outflow, plus the volume the cross-phase transfers
            create or consume (``transfer_volume_rate``).
        completed_state : dict
            Solver and derived states keyed by ``StateKey``.

        Returns
        -------
        dict
            ``{flow state key: -(net_vol_flow / V_slurry) * n}``, in the
            population's units per second; empty when the volume is constant
            or unknown.

        Notes
        -----
        The state n is per m3 of slurry, so from d(n V)/dt = Q_in n_in - Q_out n

            dn/dt = (Q_in n_in - Q_out n) / V  -  n (dV/dt) / V

        The inlet and outlet hooks give the first term. This one is the
        second, with dV/dt = Q_in - Q_out + dV_transfer/dt (``net_vol_flow``).
        It vanishes in an MSMPR whose volume is held, but in a semibatch
        crystallizer fed with liquid it is what keeps the growing volume
        from multiplying the crystal mass, and in a closed batch it is what
        keeps the crystal mass equal to the liquid's loss: solute leaving the
        liquid at its liquid density and arriving as crystals at the crystal
        density changes the slurry volume, and without this term the solid
        mass reconstructed from the per-volume population drifted from the
        liquid loss by ``phi / (1 - phi) * (1 - rho_crystal / rho_solute)``
        of the transfer rate.

        The flow part, Q_in - Q_out, holds while the slurry density does not
        change, so n V is conserved exactly for a feed of the vessel's own
        liquid. A feed of another density and a temperature change are not
        counted in dV/dt.

        A trace cannot ask whether the volume changes or is known, so it
        always gives the rate, which is zero when the volume is constant or
        zero (``_per_volume``).
        """
        if not np.is_traced(net_vol_flow) and not net_vol_flow:
            return {}

        key = self._flow_state_key()
        state = completed_state.get(key)

        if state is None:
            state = getattr(self, self.flow_state_name)

        state = np.asarray(state, dtype=float)
        vol_slurry = self._slurry_volume(self.true_state(state))  # [m**3]

        if np.is_traced((net_vol_flow, vol_slurry)):
            return {key: -self._per_volume(net_vol_flow, vol_slurry) * state}

        if vol_slurry <= 0:
            return {}

        return {key: -(net_vol_flow / vol_slurry) * state}
