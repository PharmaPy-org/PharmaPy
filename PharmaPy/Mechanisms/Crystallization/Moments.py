"""The method of moments, for size-independent growth.
"""
from __future__ import annotations
import warnings
from PharmaPy import xp as np
from PharmaPy.DataClasses import StateVariable, StateKey, TransferResult
from PharmaPy.Errors import PharmaPyNonImplementedError, PharmaPyValueError
from PharmaPy.Mechanisms.Base import eps, _user_stacklevel
from PharmaPy.Mechanisms.Crystallization.PopulationBalance import (
    PopulationBalanceMechanism)


class MomentsPopulationBalance(PopulationBalanceMechanism):
    """Method of moments, ported from Crystallizers.py::method_of_moments.

    Tracks mu_0..mu_{n-1} rather than a resolved distribution. Moments are
    carried in micron**n as the original does; kinetics are handed them in
    m**n per m**3 of suspension, and the mass transfer carries the
    (1e-6)**3 conversion.

    Caveat inherited from the original: the moment form was only ever
    exercised on the volume basis in the batch crystallizer. It was still
    part-built for the reactive crystallizer, which was the first move to a
    mass basis, so the mass-basis path here is unproven.
    """

    # Secondary nucleation scaling as (kv*mu_3)**s_2 with s_2 below this
    # switches on and off at mu_3 = 0, and with nuclei born at zero size the
    # crystal count then follows the integrator's step pattern (#529). This is
    # what the case-study crystallizer showed over CVode step caps of 0.5 to
    # 30 s, not a general bound: up to 17-25 % for s_2 <= 0.01, at most
    # 0.001 % for s_2 >= 0.1 (29 Oct 2026).
    SWITCH_LIKE_SECONDARY_ORDER = 0.1  # [-]

    def __init__(
        self,
        owning_phase,
        target_components,
        solvent_name,
        moments_init,
        kinetics=None,
        density=None,
        kv=1,
        rad=0.0,
        scale=None,
        moments_state_name='mu_n',
        abs_tol=None,
    ):
        """Population balance carried as its leading moments.

        Parameters
        ----------
        owning_phase : BasePhase
            Solid phase whose crystals the moments describe.
        target_components : str or list of str
            Species that crystallize.
        solvent_name : str
            Name of the solvent species.
        moments_init : array-like
            Initial moments mu_0..mu_{n-1} [um**k/m3 slurry], shape
            ``(num_mom,)``.
        kinetics : CrystKinetics, optional
            Crystallization kinetics, usually set later through the vessel's
            ``CrystKinetics`` property. Growth must be size independent.
        density : float, optional
            Crystal density [kg/m3]. None uses the owning phase's density.
        kv : float, optional
            Volume shape factor [-]. Defaults to 1.
        rad : float, optional
            Nucleus size [um]. Defaults to 0.
        scale : float, optional
            Deprecated and ignored; see ``_reject_scale``.
        moments_state_name : str, optional
            Name of the moments state. Defaults to ``'mu_n'``.
        abs_tol : float or array-like, optional
            Absolute integration tolerance per moment [um**k/m3 slurry], a
            scalar or one value per moment. None, the default, keeps the
            integrator's own tolerance.

        Raises
        ------
        PharmaPyNonImplementedError
            If ``kinetics`` has size-dependent growth.

        Warns
        -----
        RuntimeWarning
            If ``kinetics`` can make the crystal count follow the integrator's
            step pattern; see ``_warn_if_onset_follows_steps``.

        Notes
        -----
        Unlike ``OneDFVMMechanism``, the moments declare no tolerance of
        their own. Secondary nucleation switches on once the third moment is
        positive, so the onset must be resolved near zero. A tolerance scaled
        to the final moments let CVode hold the third moment just below zero
        on a leaner case-study feed, and that batch never crystallized.
        """
        # The base class stores kinetics without going through the setter.
        if kinetics is not None:
            self._reject_size_dependent_growth(kinetics)

        super().__init__(
            owning_phase=owning_phase,
            target_components=target_components,
            solvent_name=solvent_name,
            kinetics=kinetics,
            density=density,
            kv=kv,
        )

        moments_init = np.atleast_1d(np.asarray(moments_init, dtype=float))

        self.moments_state_name = moments_state_name
        self.num_mom = len(moments_init)

        # rad is the nucleus size. It lived on the old unit operation as
        # rad_zero (default 0), never on the phase, so it must be supplied.
        self.rad = rad

        if kinetics is not None:
            self._warn_if_onset_follows_steps(kinetics)

        self._reject_scale(scale)
        self.scale = 1

        setattr(self, moments_state_name, moments_init)

        # PopulationBalanceMechanism registers a derived 'mu_n' output,
        # computed by integrating a resolved distribution. Here the
        # moments ARE the solver state, so that output both duplicates it
        # and collides with it by name -- the vessel then has one name
        # meaning two different things.
        self.output_states = [state for state in self.output_states
                              if state.name != moments_state_name]

        self.solver_states = (
            StateVariable(
                name=moments_state_name,
                dim=self.num_mom,
                index=list(range(self.num_mom)),
                units='micron**n',
                state_type='diff',
                limit_negative_inventory=False,
                abs_tol=abs_tol,
            ),
        )

        self._update_exposed_attributes()

    @PopulationBalanceMechanism.mechanism_kinetics.setter
    def mechanism_kinetics(self, value):
        """Attach crystallization kinetics the moment closure can carry.

        Parameters
        ----------
        value : CrystKinetics or None
            Kinetics to attach; None leaves the current ones.

        Raises
        ------
        PharmaPyNonImplementedError
            If ``value`` has size-dependent growth.

        Warns
        -----
        RuntimeWarning
            If ``value`` can make the crystal count follow the integrator's
            step pattern; see ``_warn_if_onset_follows_steps``.
        """
        if value is not None:
            self._reject_size_dependent_growth(value)
            self._bind_kinetics_target(value)
            self._mechanism_kinetics = value
            self._warn_if_onset_follows_steps(value)

    @staticmethod
    def _reject_size_dependent_growth(kinetics):
        """Refuse kinetics whose growth rate depends on crystal size.

        Parameters
        ----------
        kinetics : CrystKinetics
            Kinetics to check through ``has_size_dependent_growth``. Growth
            entries past the first three are the size factor
            ``(1 + beta*L)**alpha`` that ``OneDFVMMechanism`` applies:
            alpha [-], then beta [1/um]. An object without the predicate is
            accepted.

        Raises
        ------
        PharmaPyNonImplementedError
            If those entries are all nonzero, so the size factor is not
            identically one.

        Notes
        -----
        ``dmu_k/dt = k*G*mu_(k-1) + B*rad**k`` closes only for a growth rate G
        that does not depend on size; a size-dependent G brings in the
        integral of L**(k-1)*G(L)*n(L), which the moments do not carry. The
        moment form used to ignore alpha and beta without a warning. With
        either of them zero the factor is exactly one, so that growth is
        still size independent.
        """
        is_size_dependent = getattr(kinetics, 'has_size_dependent_growth',
                                    None)

        if is_size_dependent is not None and is_size_dependent():
            size_factor = np.asarray(kinetics.params['growth'],
                                     dtype=float)[3:5]  # alpha [-], beta [1/um]
            raise PharmaPyNonImplementedError(
                'MomentsPopulationBalance cannot carry size-dependent growth '
                '(alpha, beta = %s): the moment equations close only for a '
                'size-independent growth rate. Use QMOMPopulationBalance or '
                'OneDFVMMechanism for size-dependent growth, or give growth '
                'only its first three parameters.' % size_factor.tolist())

    def _warn_if_onset_follows_steps(self, kinetics):
        """Warn when the crystal count can follow the integrator's steps.

        Parameters
        ----------
        kinetics : CrystKinetics
            Kinetics being attached.

        Warns
        -----
        RuntimeWarning
            If nuclei are born at zero size (``rad`` = 0) and built-in
            secondary nucleation is active with an order ``s_2`` [-] on the
            crystal moment below ``SWITCH_LIKE_SECONDARY_ORDER``.

        Notes
        -----
        The factor ``(kv*max(0, mu_k))**s_2`` is then close to one for any
        positive moment and zero otherwise. Just after onset the moment grows
        from zero, far below the integrator's absolute tolerance, so
        integration error decides when secondary nucleation is on (#529).
        Nuclei of finite size made CVode fail outright at larger step caps
        instead, which is not silent, so they do not warn. Secondary
        nucleation counts as inactive with a zero prefactor or the default
        parameters, as in ``CrystKinetics.get_kinetics``. The warning is
        attributed to the first line outside PharmaPy, whichever way the
        kinetics arrive (``_user_stacklevel``).
        """
        if self.rad != 0 or 'nucl_sec' in getattr(kinetics, 'custom_mechanisms', {}):
            return

        params = np.atleast_1d(np.asarray(
            getattr(kinetics, 'params', {}).get('nucl_sec', ()), dtype=float))
        if params.size < 4:
            return

        reformulated = getattr(kinetics, 'reformulate_kin', False)
        default = np.zeros_like(params)
        if reformulated:
            default[0] = np.log(eps)  # log of a zero prefactor, as CrystKinetics stores it
        if np.allclose(params, default) or (not reformulated and params[0] == 0):
            return

        order = params[3]  # s_2 [-]
        if order < self.SWITCH_LIKE_SECONDARY_ORDER:
            warnings.warn(
                'Secondary nucleation scales as (kv*mu_%d)**s_2 with s_2 = %g, '
                'below %g, so it switches on and off at mu_%d = 0. With nuclei '
                'born at zero size (rad = 0), the crystal count of this moment '
                'form can then follow the integrator\'s step pattern at '
                'nucleation onset, by up to 25 %% on the case study (PharmaPy '
                'issue #529). Prefer OneDFVMMechanism, or check the result '
                'against a solve with another step cap.'
                % (getattr(kinetics, 'mu_sec_nucl', 3), order,
                   self.SWITCH_LIKE_SECONDARY_ORDER,
                   getattr(kinetics, 'mu_sec_nucl', 3)),
                RuntimeWarning,
                stacklevel=_user_stacklevel(),
            )

    # ---------------- legacy conversion ----------------

    @classmethod
    def claims_legacy_phase(cls, legacy_phase):
        """An old SolidPhase built from moments rather than a distribution."""
        return (getattr(legacy_phase, 'moments', None) is not None
                and getattr(legacy_phase, 'distrib', None) is None)

    def to_legacy_state(self):
        """The moments, spelled the way an old SolidPhase holds them.

        Returns
        -------
        dict
            Keyword arguments for ``PharmaPy.Phases.SolidPhase``:
            ``moments``, the total moments in the vessel [m**k], shape
            ``(num_mom,)``; ``num_mom``; and ``kv``, the volume shape
            factor [-].

        Raises
        ------
        ValueError
            If the population is not empty but no slurry volume is known, so
            the moments cannot be turned into totals.

        Notes
        -----
        This mechanism stores moments per m3 of slurry in microns
        [um**k/m3], but the old SolidPhase holds total moments in metres
        [m**k]: its mass is kv * rho * mu_3 with no volume factor. Copying
        the array unchanged misstated mu_3 by a factor of 1e18 / V_slurry.
        """
        moments = self.true_state(np.asarray(
            getattr(self, self.moments_state_name),
            dtype=float))  # [um**k/m3 slurry]
        vol_slurry = self._slurry_volume(moments)  # [m3]

        if vol_slurry <= 0 and np.any(moments != 0):
            raise ValueError(
                'Cannot express the crystal moments as totals for the '
                'pre-refactor SolidPhase: the slurry volume is unknown. '
                'Attach the solid to a vessel with a liquid phase.')

        orders = np.arange(len(moments))

        return {
            'moments': (moments * vol_slurry
                        * self.MOMENT_UNIT_FACTOR ** orders),  # [m**k]
            'num_mom': self.num_mom,
            'kv': self.kv,  # [-]
        }

    @classmethod
    def from_legacy_phase(cls, legacy_phase, owning_phase, vol_slurry=None,
                          **kwargs):
        """Rebuild the mechanism from an old solid that carries only moments.

        Parameters
        ----------
        legacy_phase : SolidPhase or SolidStream
            Old solid. Its ``moments`` are totals in the vessel [m**k] for a
            phase, or flows [m**k/s] for a stream.
        owning_phase : SolidPhase
            Refactored solid that will own the mechanism.
        vol_slurry : float, optional
            Slurry volume [m**3] of the phase, or slurry volumetric flow
            [m**3/s] of the stream, from
            ``MixedPhase.legacy_slurry_volume``. Needed unless there are no
            crystals.
        **kwargs
            Passed to the constructor, e.g. ``target_components``.

        Returns
        -------
        MomentsPopulationBalance or None
            Mechanism holding the moments [um**k/m**3 slurry], or None when
            the old solid does not carry moments alone.

        Raises
        ------
        ValueError
            If there are crystals and ``vol_slurry`` is missing.
        """
        if not cls.claims_legacy_phase(legacy_phase):
            return None

        moments = np.asarray(legacy_phase.moments, dtype=float)  # [m**k]
        orders = np.arange(len(moments))
        moments_um = moments / cls.MOMENT_UNIT_FACTOR ** orders  # [um**k]

        return cls(
            owning_phase=owning_phase,
            moments_init=cls._per_slurry_volume(
                moments_um, vol_slurry),  # [um**k/m**3]
            kv=getattr(legacy_phase, 'kv', 1),
            **kwargs,
        )

    # ---------------- population balance ----------------

    def get_mass(self):
        """Solid mass implied by the third moment."""
        moments = np.asarray(getattr(self, self.moments_state_name))

        if len(moments) < 4:
            return 0.0

        return (self.density * self.kv * self.true_state(moments)[3] * 1e-18
                * self._slurry_volume(self.true_state(moments)))

    def set_mass(self, value):
        """Rescale the moments to a crystal mass, keeping their ratios.

        Parameters
        ----------
        value : float
            Crystal mass in the vessel [kg].

        Raises
        ------
        ValueError
            If fewer than four moments are carried, if the slurry volume is
            unknown for a nonzero mass, or if a nonzero mass is asked of
            moments whose third moment is not positive.

        Notes
        -----
        With a slurry volume known, a zero mass empties the population, for
        the reason given in ``OneDFVMMechanism.set_third_moment``. Without
        one, a zero mass leaves the moments unchanged.

        A traced mass, volume or moment cannot raise for its value: the
        moments become NaN instead, so the integrator stops on them.
        """
        moments = np.asarray(getattr(self, self.moments_state_name),
                             dtype=float)

        if len(moments) < 4:
            raise ValueError(
                'Setting mass needs at least four moments (mu_0..mu_3)')

        vol_slurry = self._slurry_volume(self.true_state(moments))

        if np.is_traced((value, vol_slurry, moments)):
            known = vol_slurry > 0
            target_mu3 = value / (
                self.density * self.kv * 1e-18
                * np.where(known, vol_slurry, 1.0))  # [um**3/m3 slurry]
            factor = self._rescale_factor(
                target_mu3, self.true_state(moments)[3], known)  # [-]
            setattr(self, self.moments_state_name,
                    moments * factor)  # [um**k/m3 slurry]
            return

        if vol_slurry <= 0:
            if value == 0:
                return
            raise ValueError(
                'Cannot set a crystal mass without knowing the slurry '
                'volume; the moments are per m3 of slurry.')

        target_mu3 = value / (self.density * self.kv * 1e-18 * vol_slurry)
        current = self.true_state(moments)[3]

        if target_mu3 == 0:
            setattr(self, self.moments_state_name,
                    np.zeros_like(moments))  # [um**k/m3 slurry]
            return

        if current <= 0:
            raise ValueError(
                'Cannot scale moments with a zero third moment.')

        setattr(self, self.moments_state_name,
                moments * (target_mu3 / current))  # ratio is scale-invariant

    # ---------------- flow terms ----------------
    #
    # Inherited from PopulationBalanceMechanism. Old
    # MSMPR.material_balances applies the identical expression to the
    # moment set that it applies to a resolved distribution:
    #
    #     input_distrib = u_inputs['Inlet']['mu_n'] * (1e6)**arange(n)
    #     flow_distrib  = tau_inv * (input_distrib - distrib)
    #
    # so only the volume fraction differs, mu_3 being available directly
    # rather than needing to be integrated.

    def _validate_inlet_state(self, value):
        """Accept a feed only if it carries this vessel's number of moments.

        Parameters
        ----------
        value : numpy.ndarray
            Feed moments [um**k/m3 of feed slurry].

        Returns
        -------
        numpy.ndarray
            ``value``, unchanged.

        Raises
        ------
        PharmaPyValueError
            If ``value`` does not have shape ``(num_mom,)``.
        """
        if value.shape != (self.num_mom,):
            raise PharmaPyValueError(
                'A feed carrying %d moments cannot enter this vessel, which '
                'carries %d; the missing moments cannot be recovered. Give '
                'both units the same number of moments.'
                % (value.size, self.num_mom))

        return value

    def solid_volume_fraction(self, value):
        """Solid volume per m3 of slurry, from the third moment.

        Parameters
        ----------
        value : array-like
            Moments mu_0..mu_{n-1} [um**k/m3 slurry], shape ``(num_mom,)``.

        Returns
        -------
        float or traced array
            ``kv * mu_3`` [m3 of crystal/m3 of slurry], and 0.0 with fewer
            than four moments. Traced moments give a traced fraction.
        """
        moments = np.atleast_1d(np.asarray(value, dtype=float))

        if len(moments) < 4:
            return 0.0

        return np.as_float(self.kv * moments[3] * self.VOLUME_UNIT_FACTOR)

    def _growth_integrals(self, moments, orders):
        """Integrals of L**k * G(L)/G0 * n(L) over size, for the growth terms.

        Parameters
        ----------
        moments : numpy.ndarray
            Moments mu_0..mu_{n-1} [um**k/m3 slurry], shape ``(num_mom,)``.
        orders : numpy.ndarray of int
            Orders k wanted, each below ``num_mom``.

        Returns
        -------
        numpy.ndarray
            The integrals [um**k/m3 slurry], shaped like ``orders``. Growth
            is size independent here, G(L) = G0, so they are the moments
            mu_k themselves.
        """
        return moments[orders]

    def solve_population_balance(
        self,
        liquid,
        solid,
        completed_state,
        time,
        connection,
    ):
        """Moment rates and the solute transfer of crystallization.

        Parameters
        ----------
        liquid : BasePhase
            Liquid the crystals are suspended in.
        solid : BasePhase
            Solid phase owning the moments.
        completed_state : dict
            Solver and derived states keyed by ``StateKey``.
        time : float
            Time [s].
        connection : PhaseConnection
            Connection the transfer runs along.

        Returns
        -------
        TransferResult
            d(mu_k)/dt [um**k/(m3 slurry s)] of the kinetics alone, the
            liquid species rates [kg/s], the crystal mass rate [kg/s] and
            the slurry volume rate [m**3/s] of the transfer.

        Raises
        ------
        PharmaPyNonImplementedError
            If ``set_params`` has made the attached growth law size
            dependent since it was attached.

        Notes
        -----
        dmu_0/dt = B and, for k >= 1,
        dmu_k/dt = k (G0 I_(k-1) + D mu_(k-1)) + B rad**k, with
        I_k = integral of L**k G(L)/G0 n(L) dL from ``_growth_integrals``
        and the dissolution rate D size independent. The crystal mass rate
        is rho kv (3 (G0 I_2 + D mu_2) + B rad**3) per m**3 of slurry.
        """
        self._reject_size_dependent_growth(self.mechanism_kinetics)

        statekey = StateKey(self.moments_state_name, self.owning_phase_ref)
        mu = np.asarray(completed_state[statekey], dtype=float)

        conc, supersat, solubility = self.compute_supersaturation(liquid)

        # Intensive basis: mu is already per m3 of slurry, so the kinetics
        # need only the micron -> metre conversion, with no volume division.
        # The volume returns on the mass transfer below.
        mu_true = self.true_state(mu)
        mu_susp = mu_true * (1e-6) ** np.arange(len(mu_true))
        vol_slurry = self.slurry_volume_from(liquid, mu_true)

        nucl, growth, dissol = self.mechanism_kinetics.get_kinetics(
            conc, liquid.temp, self.kv, mu_susp)

        nucl_intensive = nucl
        nucl = nucl_intensive
        growth = growth * self.mechanism_kinetics.alpha_fn(conc)

        ind_mom = np.arange(1, len(mu))

        # Orders 0..n-2 for the moment rates and 2 for the mass transfer.
        orders = np.arange(max(len(mu_true) - 1, 3))
        growth_integrals = self._growth_integrals(mu_true, orders)  # [um**k/m3]

        dmu_zero_dt = np.atleast_1d(nucl)
        dmu_1on_dt = (ind_mom * (growth * growth_integrals[:len(mu) - 1]
                                 + dissol * mu_true[:-1])
                      + nucl * self.rad ** ind_mom)

        dmu_dt = np.concatenate((dmu_zero_dt, dmu_1on_dt))

        # Per m3 of slurry, then made extensive. mu_2 is micron**2 and
        # growth micron/s, so (1e-6)**3 converts to m3/s. The true moments
        # and the unscaled nucleation rate, not the conditioned state.
        mass_transfer = np.as_float(np.atleast_1d(
            self.density * self.kv
            * (3 * (growth * growth_integrals[2] + dissol * mu_true[2])
               + nucl_intensive * self.rad ** 3)
        )[0]) * (1e-6) ** 3 * vol_slurry  # [kg/s]

        species_rates_out = self.compute_species_transfer(mass_transfer,
                                                          liquid)

        # The transfer changes the slurry volume, which dilutes the
        # per-volume moments; the vessel adds it to the flow terms.
        vol_rate = self.transfer_volume_rate(
            mass_transfer, species_rates_out, liquid)  # [m**3/s]

        aux = {
            'supersat': supersat,
            'solubility': solubility,
            'growth': growth,
            'dissolution': dissol,
            'nucleation': nucl,
        }

        state_rates = {
            StateKey(self.moments_state_name, self.owning_phase): dmu_dt,
            StateKey('mass_j', self._liquid_phaseref(connection)):
                species_rates_out,
        }

        return TransferResult(state_rates=state_rates, aux=aux,
                              net_mass_rate=mass_transfer,
                              net_vol_rate=vol_rate)
