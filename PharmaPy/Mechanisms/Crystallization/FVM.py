"""The finite-volume population balance and its flux limiters and kernel terms.
"""
from __future__ import annotations
import warnings
from PharmaPy import xp as np
from PharmaPy.DataClasses import (
    StateVariable, PhaseConnection, StateKey, TransferResult)
from PharmaPy.Phases_Refactored import BasePhase
from PharmaPy.Errors import PharmaPyValueError
from time import perf_counter
from PharmaPy.Mechanisms.Base import eps, _user_stacklevel
from PharmaPy.Mechanisms.Crystallization.PopulationBalance import (
    growth_size_factor, PopulationBalanceMechanism)
from PharmaPy.Mechanisms.Crystallization.Kernels import KernelSources


def van_leer_limiter(theta):
    """Van Leer's flux limiter.

    Parameters
    ----------
    theta : numpy.ndarray
        Ratio of neighbouring differences of the number density [-].

    Returns
    -------
    numpy.ndarray
        phi(theta) = (theta + |theta|) / (1 + |theta|) [-].

    Notes
    -----
    Second order and TVD, but |theta| puts a kink at theta = 0: the limited
    slope's derivative jumps where neighbouring differences change sign, at
    the peak of a distribution and at the edge of its support.
    """
    return (np.abs(theta) + theta) / (1 + np.abs(theta))


def van_albada_limiter(theta):
    """Van Albada's flux limiter.

    Parameters
    ----------
    theta : numpy.ndarray
        Ratio of neighbouring differences of the number density [-].

    Returns
    -------
    numpy.ndarray
        phi(theta) = (theta**2 + theta) / (theta**2 + 1) [-].

    Notes
    -----
    Second order like van Leer's, and smooth everywhere: the limited slope
    phi(a/b) * b = (a**2 b + a b**2) / (a**2 + b**2) is a rational function
    of the neighbouring differences a and b, with no kink where they change
    sign. That suits derivative-based estimation. It is not strictly TVD:
    for -1 < theta < 0, phi dips to -0.21 where van Leer's is zero, so a
    small overshoot is possible at an extremum.
    """
    return (theta ** 2 + theta) / (theta ** 2 + 1)


# The flux limiters ``OneDFVMMechanism(limiter=...)`` takes, by name.
FLUX_LIMITERS = {
    "van_leer": van_leer_limiter,
    "van_albada": van_albada_limiter,
}


class OneDFVMMechanism(PopulationBalanceMechanism):
    """Finite-volume population balance on a fixed one-dimensional size grid.

    Carries the number density n [#/(um m3 slurry)] as cell averages on
    ``x_grid``. Growth and dissolution move crystals between cells through a
    limited flux, van Leer's by default or van Albada's (``limiter``,
    ``FLUX_LIMITERS``); nuclei enter the first cell through the boundary
    flux, and moments and the crystal mass sum over the cells
    (``integrate_over_size``). Agglomeration and breakage kernels add the
    terms of ``FVMKernelSources`` through ``kernel_sources``.
    """

    # Absolute integration tolerance on the number density [#/(um m3 slurry)].
    # A numerical design choice, checked on the case-study crystallizer
    # (35 geometric cells over 1-1500 um, CVode with a dense linear solver):
    # crystal count and L4,3 agree to five significant figures for values from
    # 1e2 to 1e4 at rtol 1e-6 and 1e-8, and with SciPy LSODA, while 1e6 moves
    # the count by 0.04 % and 1e8 by 0.7 %. Over that whole grid it admits at
    # most 1.5e7 crystals per m3, against the 5e10 the batch makes. The
    # solver default of 1e-6 made CVode fail at nucleation onset. Lower it for
    # populations far more dilute than this.
    DEFAULT_ABS_TOL = 1e4

    def __init__(
        self,
        owning_phase:BasePhase,
        target_components:str|list,
        solvent_name:str,
        x_grid,
        distrib_init:np.ndarray|None,
        kinetics=None,
        density=None,
        kv=1,
        distribution_state_name="distrib",
        scale=None,
        rad=None,
        abs_tol=None,
        agglomeration=None,
        breakage=None,
        fragments=None,
        limiter="van_leer",
    ):
        """Finite-volume population balance on a fixed size grid.

        Parameters
        ----------
        owning_phase : BasePhase
            Solid phase whose crystals the distribution describes.
        target_components : str or list of str
            Species that crystallize.
        solvent_name : str
            Name of the solvent species.
        x_grid : array-like
            Size grid [um], shape ``(num_grid,)``, strictly increasing.
            Uniform and geometric grids are both supported.
        distrib_init : numpy.ndarray
            Initial number density [#/(um m3 slurry)], shape ``(num_grid,)``.
        kinetics : CrystKinetics, optional
            Crystallization kinetics, usually set later through the vessel's
            ``CrystKinetics`` property.
        density : float, optional
            Crystal density [kg/m3]. None uses the owning phase's density.
        kv : float, optional
            Volume shape factor [-]. Defaults to 1.
        distribution_state_name : str, optional
            Name of the distribution state. Defaults to ``'distrib'``.
        scale : float, optional
            Deprecated and ignored; see ``_reject_scale``.
        rad : float, optional
            Nucleus size [um]. Defaults to the first grid node, where the
            boundary condition injects nuclei.
        abs_tol : float or array-like, optional
            Absolute integration tolerance on the number density
            [#/(um m3 slurry)], a scalar or one value per size class.
            Defaults to ``DEFAULT_ABS_TOL``.
        agglomeration : callable, optional
            Agglomeration kernel ``beta(L_i, L_j, conditions)`` [m**3/s], as
            in ``PharmaPy.CrystallizationKernels``, evaluated on the grid
            nodes; see ``FVMKernelSources``. None, the default, means no
            agglomeration.
        breakage : callable, optional
            Selection function ``a(L, conditions)`` [1/s], the frequency at
            which a crystal of size L breaks, evaluated on the grid nodes.
            None, the default, means no breakage. Given with ``fragments``.
        fragments : object, optional
            Fragment distribution whose ``grid_counts(grid_sizes)`` gives the
            fragments [-] at each node of one parent at each node, as the
            built-in distributions of ``PharmaPy.CrystallizationKernels`` do.
            Given with ``breakage``.
        limiter : str, optional
            Flux limiter of the second-order upwind reconstruction, a key of
            ``FLUX_LIMITERS``: ``'van_leer'``, the default, or
            ``'van_albada'``, the smooth one (see ``van_albada_limiter``).
            Chosen at construction.

        Raises
        ------
        ValueError
            If the grid has fewer than two nodes or is not strictly
            increasing, or if ``limiter`` is not a key of ``FLUX_LIMITERS``.
        PharmaPyTypeError
            If ``agglomeration`` or ``breakage`` is neither None nor
            callable, or ``fragments`` has no ``grid_counts`` method.
        PharmaPyValueError
            If only one of ``breakage`` and ``fragments`` is given; if a
            kernel or selection function is infinite at zero size (its
            ``needs_finite_nuclei`` is true) and ``rad`` is not positive; or
            if the fragments on this grid fail the checks of
            ``FVMKernelSources``.
        """
        super().__init__(
            owning_phase=owning_phase,
            target_components=target_components,
            solvent_name=solvent_name,
            kinetics=kinetics,
            density=density,
            kv=kv)

        self.x_grid = np.asarray(x_grid)

        if len(self.x_grid) < 2:
            raise ValueError(
                'A size grid needs at least two nodes to have a cell width.')

        if np.any(np.diff(self.x_grid) <= 0):
            raise ValueError(
                'The size grid must be strictly increasing.')

        if limiter not in FLUX_LIMITERS:
            raise ValueError(
                f"limiter={limiter!r} is not one of {sorted(FLUX_LIMITERS)}.")

        self.limiter = limiter

        self.x_grid_sq = self.x_grid**2
        self.x_grid_cu = self.x_grid**3
        self.dx = self._cell_widths(self.x_grid)
        self._growth_size_params = None
        self._growth_size_factor = None
        self._update_growth_size_factor()
        # Nucleus size for the nucleation MASS term. This must equal the size
        # at which the boundary condition injects nuclei, which for this
        # discretisation is the first grid node: the flux at the left face is
        # G*n(0) = B, so the population gains B*x_grid[0]**3 of volume per
        # second. Accounting for it as B*rad_zero**3 with rad_zero = 0 -- as
        # the original does -- means the crystals gain mass the liquid never
        # gave up. Measured on an empty vessel, the population balance grew
        # mu_3 at 8.5e-5 kg/s while the mass transfer reported 6e-18 kg/s.
        #
        # Overridable for a genuinely different nucleus size, but it should
        # track the grid unless you know why it should not.
        self.rad = self.x_grid[0] if rad is None else rad
        FVMKernelSources.check_arguments(agglomeration, breakage, fragments, self.rad)
        self.distribution_state_name = distribution_state_name
        assert len(distrib_init)==len(x_grid), "x_grid and distrib must be the same length"
        setattr(self,distribution_state_name,distrib_init)
        # self.x_grid is in microns and distrib is counts per micron-bin per m3
        self.solver_states = (
            StateVariable(
                name=distribution_state_name,
                phaseref=None,
                dim=len(self.x_grid),
                units="#/(micron m3 slurry)",
                state_type="diff",
                limit_negative_inventory=False,
                abs_tol=self.DEFAULT_ABS_TOL if abs_tol is None else abs_tol,
            ),
        )

        self._reject_scale(scale)
        self.scale = 1
        self._update_exposed_attributes()
        self.expose('x_grid')

        self.kernel_sources = (
            FVMKernelSources(self, agglomeration, breakage, fragments)
            if agglomeration is not None or breakage is not None else None)

    def add_solver_state_variables(self, collection, overwrite=False,
                                   phase_ref=None):
        """Register the distribution, and forget any earlier kernel registration.

        Parameters
        ----------
        collection : StateCollection
            The vessel's solver states.
        overwrite : bool, optional
            Passed on to the base class.
        phase_ref : PhaseRef, optional
            Phase owning the distribution.

        Notes
        -----
        The vessel registers phase and connection mechanisms before its
        intraphase processes, so ``kernel_sources`` is marked attached again
        only if it is still one of them.
        """
        if self.kernel_sources is not None:
            self.kernel_sources.attached = False

        super().add_solver_state_variables(collection, overwrite, phase_ref)

    # ---------------- legacy conversion ----------------

    @classmethod
    def claims_legacy_phase(cls, legacy_phase):
        """An old SolidPhase built from a distribution belongs here."""
        return getattr(legacy_phase, 'distrib', None) is not None \
            and getattr(legacy_phase, 'x_distrib', None) is not None

    def to_legacy_state(self):
        """The distribution, spelled the way an old SolidPhase holds it.

        Returns
        -------
        dict
            Keyword arguments for ``PharmaPy.Phases.SolidPhase``:
            ``x_distrib``, the size grid [um], shape ``(num_grid,)``;
            ``distrib``, the total crystal count in the vessel per micron
            [#/um], same shape; and ``kv``, the volume shape factor [-].

        Raises
        ------
        ValueError
            If the population is not empty but no slurry volume is known, so
            the density cannot be turned into a count.

        Notes
        -----
        This mechanism stores a number density per m3 of slurry
        [#/(um m3)], but the old SolidPhase holds the total count in the
        vessel [#/um]: its mass is kv * rho * mu_3 with no volume factor.
        The slurry volume [m3] converts one into the other. Copying the array
        unchanged handed the old Filter a 0.06 m3 batch's crystals as
        1/0.06, about 17 times, their mass.

        The caller builds the old phase with ``mass=0``, which makes it take
        the array as a number distribution instead of rescaling it.
        """
        density = np.asarray(getattr(self, self.distribution_state_name),
                             dtype=float)  # [#/(um m3 slurry)]
        vol_slurry = self._slurry_volume(self.true_state(density))  # [m3]

        if vol_slurry <= 0 and np.any(density != 0):
            raise ValueError(
                'Cannot express the crystal distribution as a total count '
                'for the pre-refactor SolidPhase: the slurry volume is '
                'unknown. Attach the solid to a vessel with a liquid phase.')

        return {
            'x_distrib': np.asarray(self.x_grid),  # [um]
            'distrib': density * vol_slurry,  # [#/um], total in the vessel
            'kv': self.kv,  # [-]
        }

    @classmethod
    def from_legacy_phase(cls, legacy_phase, owning_phase, vol_slurry=None,
                          **kwargs):
        """Rebuild the mechanism from an old SolidPhase or SolidStream.

        Parameters
        ----------
        legacy_phase : SolidPhase or SolidStream
            Old solid. Its ``distrib`` is the total count in the vessel
            [#/um] for a phase, or the crystal flow [#/(um s)] for a stream.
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
        OneDFVMMechanism or None
            Mechanism holding the number density [#/(um m**3 slurry)], or
            None when the old solid carries no distribution.

        Raises
        ------
        ValueError
            If there are crystals and ``vol_slurry`` is missing.
        """
        if not cls.claims_legacy_phase(legacy_phase):
            return None

        density = cls._per_slurry_volume(
            legacy_phase.distrib, vol_slurry)  # [#/(um m**3)]

        return cls(
            owning_phase=owning_phase,
            x_grid=np.asarray(legacy_phase.x_distrib),
            distrib_init=density,
            kv=getattr(legacy_phase, 'kv', 1),
            **kwargs,
        )

    def integrate_over_size(self, integrand, x_grid=None):
        """Rectangle rule, because this scheme stores CELL AVERAGES.

        ``dcsd_dt = -diff(flux)/dx`` advances cell averages, so the moment
        consistent with that conservation law is ``sum(n * x**k * dx)``, with
        dx the per-cell width -- a scalar on a uniform grid, an array on a
        geometric one, broadcasting either way. The
        trapezoid rule gives the first and last nodes half weight -- and the
        nucleation boundary condition injects every nucleus into exactly the
        first cell, so the population balance gained mu_3 at twice the rate
        the mass transfer removed solute from the liquid. Measured as a clean
        0.5000 ratio over 400 samples before this changed.

        The original carries the same mismatch: SolidPhase.getMoments is a
        trapezoid over the same cell averages.
        """
        return np.sum(integrand * self.dx)

    def compute_second_moment(
            self,
            distrib,
        ):
            """
            Compute second moment from a number density distribution.
            """
    
            return self.integrate_over_size(distrib * self.x_grid_sq)
    def compute_third_moment(
            self,
            distrib,
        ):
        """
        Compute third moment from a number density distribution.
        """
        return self.integrate_over_size(distrib * self.x_grid_cu)
    # compute_third_moment integrates over x_grid in microns, so its result is
    # in micron**3 and this converts it to m**3. The solid inventory is then
    # density * kv * mu_3, with no volume factor: the original crystallizer
    # scales nucleation by the slurry volume, which makes the distribution an
    # absolute count rather than a per-volume density
    # (Crystallizers.py: "mu_3 is total, not by volume").
    VOLUME_UNIT_FACTOR = 1e-18

    def get_mass(self):
        # mu_3 is now m3 of crystal per m3 of slurry, so the inventory needs
        # the slurry volume to become a mass.
        distribution = self.true_state(
            getattr(self,self.distribution_state_name))
        m3 = self.compute_third_moment(distribution)
        return (
            self.getDensity()
            * self.kv
            * m3
            * self.VOLUME_UNIT_FACTOR
            * self._slurry_volume(distribution)
        )
    def set_mass(self, mass):
        """Rescale the distribution to a crystal mass, keeping its shape.

        Parameters
        ----------
        mass : float or None
            Crystal mass in the vessel [kg]. None leaves the distribution
            unchanged.

        Raises
        ------
        ValueError
            If the slurry volume is unknown for a nonzero mass, or if a
            nonzero mass is asked of a distribution whose third moment is
            not positive (from ``set_third_moment``).

        Notes
        -----
        With a slurry volume known, the mass fixes the third moment
        ``mass / (rho * kv * V_slurry)`` that ``set_third_moment`` rescales
        to. Without one, a zero mass leaves the distribution unchanged. A
        traced mass or volume cannot raise: the distribution becomes NaN
        instead, so the integrator stops on it.
        """

        if mass is None:
            return

        vol_slurry = self._slurry_volume(
            self.true_state(getattr(self,self.distribution_state_name)))

        if np.is_traced((mass, vol_slurry)):
            distribution = getattr(
                self, self.distribution_state_name)  # [#/(um m3 slurry)]
            known = vol_slurry > 0
            target_m3 = mass / (
                self.getDensity()
                * self.kv
                * self.VOLUME_UNIT_FACTOR
                * np.where(known, vol_slurry, 1.0)
            )  # [um**3/m3 slurry]
            factor = self._rescale_factor(
                target_m3,
                self.compute_third_moment(self.true_state(distribution)),
                known)  # [-]
            setattr(self, self.distribution_state_name,
                    distribution * factor)  # [#/(um m3 slurry)]
            return

        if vol_slurry <= 0:
            if mass == 0:
                return
            raise ValueError(
                'Cannot set a crystal mass without knowing the slurry volume; '
                'the distribution is a number density per m3 of slurry.')

        target_m3 = mass / (
            self.getDensity()
            * self.kv
            * self.VOLUME_UNIT_FACTOR
            * vol_slurry
        )

        self.set_third_moment(target_m3)
    def _update_growth_size_factor(self, gparams=None):
        """Return and cache the size-dependent growth multiplier on ``x_grid``.

        Parameters
        ----------
        gparams : sequence of float, optional
            Growth parameter vector ``(k_g, E_g, g[, alpha, beta])``. Defaults
            to the attached kinetics' ``params['growth']``.

        Returns
        -------
        numpy.ndarray or None
            Size factor ``(1 + beta * x_grid) ** alpha`` [-], shape
            ``x_grid.shape``, when ``gparams`` has more than three entries;
            ``None`` otherwise.

        Notes
        -----
        Traced growth parameters have no value to key the cache on, so their
        factor is computed and not kept.
        """
        if gparams is None:
            if self._mechanism_kinetics is None:
                self._growth_size_params = None
                self._growth_size_factor = None
                return None
            gparams = self._mechanism_kinetics.params['growth']

        if np.is_traced(gparams):
            return (growth_size_factor(self.x_grid, gparams)
                    if len(gparams) > 3 else None)  # [-]

        if len(gparams) > 3:
            alpha = float(gparams[3])  # [-]
            beta = float(gparams[4])  # [1/um]
            key = (alpha, beta)
            if (getattr(self, '_growth_size_params', None) != key
                    or getattr(self, '_growth_size_factor', None) is None):
                self._growth_size_params = key
                self._growth_size_factor = growth_size_factor(
                    self.x_grid, gparams)  # [-]
        else:
            self._growth_size_params = None
            self._growth_size_factor = None

        return self._growth_size_factor

    @PopulationBalanceMechanism.mechanism_kinetics.setter
    def mechanism_kinetics(self,value):
        """Attach crystallization kinetics and tabulate the growth size factor.

        Parameters
        ----------
        value : CrystKinetics or None
            Kinetics to attach; None leaves the current ones. A growth law
            past three entries has the size factor of
            ``growth_size_factor``, cached on ``x_grid`` by
            ``_update_growth_size_factor``.
        """
        if value is not None:
            self._bind_kinetics_target(value)
            self._mechanism_kinetics = value
            if hasattr(self, 'x_grid'):
                self._update_growth_size_factor(value.params['growth'])
    def set_third_moment(self, target_m3):
        """Rescale the distribution to a given third moment, keeping its shape.

        Parameters
        ----------
        target_m3 : float
            Third moment to reach [um**3/m3 slurry].

        Raises
        ------
        ValueError
            If a nonzero target is asked of a distribution whose third moment
            is not positive, so there is no shape to rescale.

        Notes
        -----
        A zero target empties the population. An integrator holds a
        just-nucleating population only to its absolute tolerance, so the
        distribution can carry small negative densities whose third moment is
        negative; asking such a population for no crystals must give none,
        not an error.

        A traced target or distribution cannot raise: the distribution
        becomes NaN instead (``_rescale_factor``), so the integrator stops
        on it.
        """
        distribution = getattr(self,self.distribution_state_name)

        if np.is_traced((target_m3, distribution)):
            factor = self._rescale_factor(
                target_m3, self.compute_third_moment(
                    self.true_state(distribution)))  # [-]
            setattr(self, self.distribution_state_name,
                    distribution * factor)  # [#/(um m3 slurry)]
            return

        if target_m3 == 0:
            setattr(self, self.distribution_state_name,
                    np.zeros_like(distribution))  # [#/(um m3 slurry)]
            return

        # target_m3 is a TRUE moment, so compare against the true state; the
        # ratio is then applied to the conditioned state, which is what is
        # actually stored.
        current_m3 = self.compute_third_moment(self.true_state(distribution))
        if current_m3 <= 0:
            raise ValueError("Cannot scale a distribution with zero third moment.")

        factor = target_m3 / current_m3

        setattr(self,self.distribution_state_name,distribution * factor)

    @staticmethod
    def _cell_widths(x_grid):
        """Width of the finite volume cell around each grid node.

        A uniform grid gives one scalar. A geometric grid -- which is the
        natural choice here, because it resolves the small sizes where
        nucleation happens -- gives an array, with cell faces at the
        geometric mean of adjacent nodes and the outer two extrapolated by
        the grid ratio.

        This mirrors Phases.getDistribution and the Slurry setup in
        MixedPhases, which is where the original computes exactly the same
        thing; the refactor had reduced it to ``x_grid[1] - x_grid[0]``, a
        single scalar applied to every cell. On geomspace(1, 1500, 35) that
        is 0.24 micron standing in for cells up to 323 micron wide -- a 1347x
        misweighting of the largest cells, in both the flux divergence and
        the moment integrals.

        Parameters
        ----------
        x_grid : numpy.ndarray
            Size grid [um], shape ``(num_grid,)``, strictly increasing.

        Returns
        -------
        float or numpy.ndarray
            Cell widths [um]: the node spacing on a uniform grid, otherwise
            the differences of ``_cell_faces``, shape ``(num_grid,)``.
        """
        widths = np.diff(x_grid)

        if np.allclose(widths, widths[0], rtol=OneDFVMMechanism.UNIFORM_GRID_RTOL):
            return widths[0]

        return np.diff(OneDFVMMechanism._cell_faces(x_grid))

    # A grid is uniform when its node spacings agree to this relative
    # tolerance. A design choice: far above the rounding of a linspace grid,
    # about 1e-15, and far below any spacing change a grid is built with.
    UNIFORM_GRID_RTOL = 1e-8  # [-]

    @staticmethod
    def _cell_faces(x_grid):
        """Faces of the finite volume cells around the grid nodes.

        Parameters
        ----------
        x_grid : numpy.ndarray
            Size grid [um], shape ``(num_grid,)``, strictly increasing.

        Returns
        -------
        numpy.ndarray
            Cell faces [um], shape ``(num_grid + 1,)``. On a uniform grid
            they lie midway between nodes, and half a spacing beyond the
            outer two; on any other grid, at the geometric mean of adjacent
            nodes, with the outer two extrapolated by the ratio of the first
            two nodes, as ``_cell_widths`` describes.
        """
        widths = np.diff(x_grid)

        if np.allclose(widths, widths[0], rtol=OneDFVMMechanism.UNIFORM_GRID_RTOL):
            half_width = widths[0] / 2  # [um]
            return np.append(x_grid - half_width, x_grid[-1] + half_width)

        ratio = x_grid[1] / x_grid[0]  # [-]
        interior = np.sqrt(x_grid[1:] * x_grid[:-1])  # [um]

        return np.concatenate(([interior[0] / ratio], interior, [interior[-1] * ratio]))

    # ---------------- flow terms ----------------
    #
    # The inlet and outlet halves live on PopulationBalanceMechanism so
    # this and the moments form behave identically. Only the two pieces
    # that genuinely differ are here.

    def _validate_inlet_state(self, value):
        """A feed distribution must be on this vessel's own size grid."""
        if value.shape != self.x_grid.shape:
            raise ValueError(
                'An inlet crystal size distribution has %d bins but this '
                'vessel discretises size into %d. Feeding a distribution '
                'between different grids would need interpolation, which '
                'is not implemented -- give both units the same x_grid.'
                % (value.size, self.x_grid.size))

        return value

    def solid_volume_fraction(self, value):
        """Solid volume per m3 of slurry, from a number density.

        Parameters
        ----------
        value : numpy.ndarray
            Number density [#/(um m3 slurry)], shape ``(num_grid,)``.

        Returns
        -------
        float or traced array
            ``kv * mu_3`` [m3 of crystal/m3 of slurry]; a traced density
            gives a traced fraction.
        """
        return np.as_float(self.kv
                           * self.compute_third_moment(value)
                           * self.VOLUME_UNIT_FACTOR)
    def solve_population_balance(
        self,
        liquid:BasePhase,
        solid:BasePhase,
        completed_state:dict[StateKey],
        time:float,
        connection:PhaseConnection
    ) -> TransferResult:
        """Distribution and liquid rates of growth, nucleation and dissolution.

        Parameters
        ----------
        liquid : BasePhase
            Liquid the crystals grow from.
        solid : BasePhase
            The solid, unused: the distribution is read from
            ``completed_state``.
        completed_state : dict
            Solver and derived states keyed by ``StateKey``.
        time : float
            Time [s], unused.
        connection : PhaseConnection
            Connection being solved; names the liquid.

        Returns
        -------
        TransferResult
            d(n)/dt [#/(um m3 slurry s)], shape ``(num_grid,)``, the liquid's
            species rates [kg/s], the crystallized mass rate [kg/s] and the
            slurry volume rate [m**3/s].

        Raises
        ------
        PharmaPySpecificationError
            If this population balance has an agglomeration or breakage
            kernel but its ``kernel_sources`` is not an intra-phase process
            of the vessel.

        Notes
        -----
        The limiter's slope ratio is taken from the upwind side, which the
        sign of the growth rate decides. A traced growth rate has no sign to
        test, so both ratios are formed and ``np.where`` selects one.
        """
        if self.kernel_sources is not None:
            self.kernel_sources.require_attached()

        t0=perf_counter()
        # The distribution lives on the phase that owns this mechanism (the
        # solid), not on the connection's sink. For crystallization the two
        # coincide, but the dissolution connection runs solid -> liquid, so
        # keying off the sink looked for 'distrib' on the liquid and raised
        # KeyError. Any crystallizer given dissolution kinetics hit this.
        statekey =  StateKey(self.distribution_state_name,self.owning_phase_ref)
        csd = completed_state[statekey]
        self._timers['statekey_construct'] = self._timers.get('statekey_construct',0)+perf_counter()-t0
        t0 = perf_counter()
        # Physics reads the true population, never the conditioned state.
        csd_true = self.true_state(csd)
        moms = self.compute_moments(csd_true,self.x_grid)
        self._timers['pop_balance_compute_moments'] = self._timers.get('pop_balance_compute_moments',0)+perf_counter()-t0

        # mu_2 is in m**2, matching the original's getMoments basis. The
        # size-dependent branch below needs the micron-based integral instead.
        mu2 = moms[2] #total surface area
        t0 = perf_counter()
        conc, supersat, solubility = self.compute_supersaturation(liquid)
        self._timers['pop_balance_compute_supersat'] = self._timers.get('pop_balance_compute_supersat',0)+perf_counter()-t0

        t0 = perf_counter()
        nucl, growth, dissol = (
            self.mechanism_kinetics.get_kinetics(
                conc,
                liquid.temp,
                self.kv,
                moms,
            )
        )
        self._timers['pop_balance_compute_kinetics'] = self._timers.get('pop_balance_compute_kinetics',0)+perf_counter()-t0
        # nucl is #/(s m3 slurry) and the distribution is a number density on
        # that same basis, so there is NO volume factor here. Multiplying by
        # vol_slurry made the distribution an absolute count, which in turn
        # made the moments fed back into get_kinetics extensive -- so
        # secondary nucleation, which depends on magma density, scaled with
        # vessel size. The volume returns once, on the mass transfer below.
        vol_slurry = self.slurry_volume_from(liquid, csd_true)
        nucl_intensive = nucl
        nucl = nucl_intensive
        impurity_factor = self.mechanism_kinetics.alpha_fn(conc) #TODO check if con is the right units
        growth *= impurity_factor
        t0 = perf_counter()
        gparams = self.mechanism_kinetics.params["growth"]

        boundary = nucl / np.maximum(growth, eps)
        # Arrays rather than lists, because a traced concatenation refuses
        # a list among its parts.
        f_aug = np.concatenate((np.array([boundary, boundary]), csd,
                                np.array([csd[-1]])))  # [#/(um m3 slurry)]
        self._timers['pop_balance_compute_boundary'] = self._timers.get('pop_balance_compute_boundary',0)+perf_counter()-t0
        t0 = perf_counter()
        # Flux source terms
        f_diff = np.diff(f_aug)
        if np.is_traced(growth):
            theta = np.where(growth > 0,
                             f_diff[:-1] / (f_diff[1:] + eps * 10),
                             f_diff[1:] / (f_diff[:-1] + eps * 10))  # [-]
        elif growth > 0:
            theta = (f_diff[:-1]/ (f_diff[1:] + eps * 10))
        else:
            theta = (f_diff[1:]/ (f_diff[:-1] + eps * 10))

        # Flux limiter: van Leer's unless the mechanism was built otherwise
        limiter = np.zeros_like(f_diff)
        limiter = np.set_at(
            limiter, slice(None, -1),
            FLUX_LIMITERS[self.limiter](theta))  # [-]
        self._timers['pop_balance_compute_limiter'] = self._timers.get('pop_balance_compute_limiter',0)+perf_counter()-t0

        # t0 = perf_counter()
        # Constant growth
        if len(gparams) == 3:

            growth_term = growth* (f_aug[1:-1]+ 0.5 * f_diff[1:] * limiter[:-1])
            dissol_term = dissol* (f_aug[2:]- 0.5 * f_diff[1:] * limiter[1:])
            growth_int = growth * self.compute_second_moment(csd_true)

        # Size-dependent growth
        else:

            t0 = perf_counter()
            growth_dep = growth * self._update_growth_size_factor(gparams)
            self._timers['pop_balance_compute_growth_dep'] = self._timers.get('pop_balance_compute_growth_dep',0)+perf_counter()-t0
            t0 = perf_counter()
            growth_pad = np.append(growth_dep,growth_dep[-1],)
            self._timers['pop_balance_compute_growth_dissol_pad'] = self._timers.get('pop_balance_compute_growth_dissol_pad',0)+perf_counter()-t0
            t0 = perf_counter()
            growth_term = growth_pad* (f_aug[1:-1]+ 0.5 * f_diff[1:] * limiter[:-1])
            dissol_term = dissol* (f_aug[2:]- 0.5 * f_diff[1:] * limiter[1:])
            self._timers['pop_balance_compute_growth_dissol_term'] = self._timers.get('pop_balance_compute_growth_dissol_term',0)+perf_counter()-t0
            t0 = perf_counter()
            growth_int = self.integrate_over_size(
                growth_dep * csd_true * self.x_grid_sq)
            self._timers['pop_balance_compute_growth_dissol_int'] = self._timers.get('pop_balance_compute_growth_dissol_int',0)+perf_counter()-t0

        t0 = perf_counter()
        # d(mu_3)/dt = 3*G*mu_2 + B*rad**3, so the 3 belongs to the growth
        # and dissolution terms ONLY -- it used to distribute over the
        # nucleation term as well. Every term is micron-based here, so one
        # VOLUME_UNIT_FACTOR converts the lot (the original applied 1e-6 to a
        # metre-based mu_2 and to a micron-based rad**3 together, leaving the
        # nucleation term wrong by 1e12).
        #
        # This is a rate per m3 of slurry; vol_slurry makes it extensive.
        dissol_int = dissol * self.compute_second_moment(csd_true)

        mass_transfer = (
            self.density * self.kv
            * (3 * (growth_int + dissol_int) + nucl_intensive * self.rad**3)
            * self.VOLUME_UNIT_FACTOR
            * vol_slurry
        )
        self._timers['pop_balance_compute_mass_transfer'] = self._timers.get('pop_balance_compute_mass_transfer',0)+perf_counter()-t0
        # self._timers['pop_balance_handle_growth'] = self._timers.get('pop_balance_handle_growth',0)+perf_counter()-t0
        t0 = perf_counter()
        flux = growth_term + dissol_term
        self._timers['pop_balance_flux_sum'] = self._timers.get('pop_balance_flux_sum',0)+perf_counter()-t0
        t0 = perf_counter()
        dcsd_dt = -np.diff(flux) / self.dx
        self._timers['pop_balance_compute_dcsd_dt'] = self._timers.get('pop_balance_compute_dcsd_dt',0)+perf_counter()-t0
        t0 = perf_counter()
        aux = {
            "supersaturation": supersat,
            "solubility": solubility,
            "moments": moms,
            "growth": growth,
            "dissolution": dissol,
            "nucleation": nucl,
            "flux": flux,
        }
        self._timers['pop_balance_compute_flux'] = self._timers.get('pop_balance_compute_flux',0)+perf_counter()-t0
        t0 = perf_counter()
        species_rates_out = self.compute_species_transfer(mass_transfer,liquid)
        self._timers['pop_balance_compute_species_transfer'] = self._timers.get('pop_balance_compute_species_transfer',0)+perf_counter()-t0
        # The transfer changes the slurry volume, which dilutes the
        # per-volume population; the vessel adds it to the flow terms.
        vol_rate = self.transfer_volume_rate(
            mass_transfer, species_rates_out, liquid)  # [m**3/s]
        t0 = perf_counter()
        state_rates = {StateKey(self.solver_states[0].name,self.owning_phase): dcsd_dt} #if phaseref is a phase instead of a PhaseRef, the vessel will determine the phaseref
        # Species leave or enter the LIQUID, which is the connection's source
        # for crystallization but its sink for dissolution. Keying off the
        # source unconditionally would return dissolved mass to the solid.
        state_rates.update({StateKey('mass_j',self._liquid_phaseref(connection)):species_rates_out})
        result = TransferResult(state_rates=state_rates,aux=aux,net_mass_rate=mass_transfer,
                                net_vol_rate=vol_rate)
        self._timers['pop_balance_format'] = self._timers.get('pop_balance_format',0)+perf_counter()-t0
        return result


class FVMKernelSources(KernelSources):
    """Agglomeration and breakage terms of a finite-volume population balance.

    Works on the crystal count of each cell, N_i = n_i dx_i [#/m3 slurry],
    every crystal of cell i having its node's volume v_i = L_i**3 [um**3];
    the shape factor scales every volume alike, so it cancels from the
    split. Each pair of cells i <= j agglomerates at beta_ij N_i N_j, halved
    for i = j. Following the cell average technique (Kumar et al., 2006,
    Chem. Eng. Sci. 61:3327-3342), the agglomerates are collected in the cell
    whose faces bracket their volume v_i + v_j, then split between that
    cell's node and its neighbour on the side of their mean volume, keeping
    both their number and their volume. The population balance's mu_3,
    sum N_i L_i**3, is therefore conserved to rounding.

    Agglomerates whose mean volume lies above the last node stay in the last
    cell with their volume: the cell gains their volume over v_last in
    crystals, so the crystal mass stays exact while their size is capped at
    the last node. After a solve, ``review_solution`` warns when that cell
    held more than ``TOP_CELL_VOLUME_SHARE`` of the crystal volume.

    Breakage follows the fixed pivot (Kumar and Ramkrishna, 1996, Chem. Eng.
    Sci. 51:1311-1332): the cells break at a(L_i) N_i, and the fragment
    distribution's ``grid_counts`` places their fragments on the nodes once
    for the grid, keeping their number and volume, so d(N)/dt =
    F (a N) - a N. Fragments below the first node keep their volume there.

    The kernel and selection function see each node at no less than the
    nucleus size ``rad``, as in ``QMOMKernelSources``.

    Parameters
    ----------
    population_balance : OneDFVMMechanism
        Population balance whose distribution the terms act on.
    agglomeration : callable, optional
        Kernel ``beta(L_i, L_j, conditions)`` [m**3/s].
    breakage : callable, optional
        Selection function ``a(L, conditions)`` [1/s], with ``fragments``.
    fragments : object, optional
        Fragment distribution with ``grid_counts(grid_sizes)``.

    Raises
    ------
    PharmaPyValueError
        If the fragments on the grid fail the checks of
        ``_checked_fragment_counts``.
    """

    FRAGMENT_METHOD = 'grid_counts'
    FRAGMENT_CALL = 'grid_counts(grid_sizes)'

    # Share of the crystal volume the last cell may hold before a solve
    # warns, a design choice (10 Nov 2026). A grid that reaches past the
    # population leaves that cell all but empty (below 1e-100 in the Scott
    # solves of test_fvm_kernels), while agglomerates kept there are capped
    # at the last node's size; at 0.1 % of the volume the grid should be
    # extended well before such crystals shape the distribution.
    TOP_CELL_VOLUME_SHARE = 1e-3  # [-]

    def __init__(self, population_balance, agglomeration=None, breakage=None,
                 fragments=None):
        super().__init__(population_balance, agglomeration, breakage, fragments)

        volumes = population_balance.x_grid ** 3  # [um**3]
        face_volumes = population_balance._cell_faces(population_balance.x_grid) ** 3  # [um**3]
        num_grid = len(volumes)

        # Every unordered pair of cells once, its agglomerate's volume, and
        # the cell whose faces bracket it. The agglomerate holds at least the
        # larger parent's volume, so the cell is never below that parent's;
        # one past the last face is kept in the last cell.
        self._left, self._right = np.triu_indices(num_grid)
        self._merged_volumes = volumes[self._left] + volumes[self._right]  # [um**3]
        self._pair_weights = np.where(self._left == self._right, 0.5, 1.0)  # [-]
        self._birth_cells = np.minimum(
            np.searchsorted(face_volumes, self._merged_volumes, side='right') - 1,
            num_grid - 1)
        self._volumes = volumes
        self._fragment_counts = (self._checked_fragment_counts()
                                 if fragments is not None else None)  # [-]

    def _checked_fragment_counts(self):
        """Place the fragments on the grid once, and check them.

        Returns
        -------
        numpy.ndarray
            F [-], shape ``(num_grid, num_grid)``: entry [i, k] is the
            fragments at node i of one parent at node k.

        Raises
        ------
        PharmaPyValueError
            If the counts have another shape or are negative or not finite,
            or if any parent's fragments do not hold its volume,
            sum_i F[i, k] v_i = v_k, to ``FRAGMENT_VOLUME_RTOL``.
        """
        grid = self.population_balance.x_grid  # [um]
        num_grid = len(grid)
        counts = np.asarray(self.fragments.grid_counts(grid), dtype=float)

        if counts.shape != (num_grid, num_grid):
            raise PharmaPyValueError(
                'The fragment distribution must return grid counts of shape %s '
                '(nodes, parents), got %s.' % ((num_grid, num_grid), counts.shape))

        if not np.all(np.isfinite(counts)) or np.any(counts < 0):
            raise PharmaPyValueError(
                'The fragment distribution must return finite, non-negative '
                'grid counts, got %s.' % counts.tolist())

        placed_volume = self._volumes @ counts  # [um**3], per parent
        if np.any(np.abs(placed_volume - self._volumes)
                  > self.FRAGMENT_VOLUME_RTOL * self._volumes):
            raise PharmaPyValueError(
                'The fragments must hold their parent\'s volume: they place %s '
                'for parents of L**3 = %s.' % (placed_volume.tolist(), self._volumes.tolist()))

        return counts

    def get_solver_state_rates(self, process, phase, time, completed_state):
        """Distribution rates of agglomeration and breakage at the current state.

        Parameters
        ----------
        process : IntraPhaseProcess
            Process this mechanism serves; its ``phaseref`` names the solid.
        phase : BasePhase
            The solid, unused: the distribution is read from
            ``completed_state``.
        time : float
            Time [s], unused.
        completed_state : dict
            Solver and derived states keyed by ``StateKey``.

        Returns
        -------
        TransferResult
            d(n)/dt [#/(um m3 slurry s)], shape ``(num_grid,)``, keyed by the
            distribution state, with no mass or volume transfer.

        Raises
        ------
        PharmaPyValueError
            If the kernel or selection function returns values that fail the
            checks of ``_kernel_values`` or ``_selection_rates``, or the
            population balance has no liquid or kinetics to evaluate the
            kernel conditions with.
        PharmaPyNonImplementedError
            If the state is traced (``_refuse_trace``).
        """
        balance = self.population_balance
        key = StateKey(balance.distribution_state_name, process.phaseref)
        self._refuse_trace(completed_state[key])
        density = balance.true_state(completed_state[key])  # [#/(um m3 slurry)]
        counts = density * balance.dx  # [#/m3 slurry]
        conditions = self._conditions(
            balance.compute_moments(density, balance.x_grid))  # moments [m**k/m3]
        sizes = np.maximum(balance.x_grid, balance.rad)  # [um]

        rates = np.zeros_like(counts)  # [#/(m3 slurry s)]
        if self.agglomeration is not None:
            rates += self._agglomeration_count_rates(
                counts, self._kernel_values(sizes, conditions))

        if self.breakage is not None:
            broken = self._selection_rates(sizes, conditions) * counts  # [#/(m3 s)]
            rates += self._fragment_counts @ broken - broken

        return TransferResult(state_rates={key: rates / balance.dx},
                              aux={'process': process}, net_mass_rate=0.0)

    def review_solution(self, process, solver_history):
        """Warn when the last size class held too much of the crystal volume.

        Parameters
        ----------
        process : IntraPhaseProcess
            Process this mechanism served; its ``phaseref`` names the solid.
        solver_history : dict
            Solved states over time keyed by ``StateKey``, with the times
            [s] under ``'time'``.

        Warns
        -----
        RuntimeWarning
            If at any reported time the last cell held more than
            ``TOP_CELL_VOLUME_SHARE`` of the crystal volume, naming the
            largest share and when it occurred. The warning is attributed
            to the first line outside PharmaPy (``_user_stacklevel``).
        """
        balance = self.population_balance
        key = StateKey(balance.distribution_state_name, process.phaseref)
        density = np.atleast_2d(balance.true_state(solver_history[key]))  # [#/(um m3 slurry)]
        cell_volumes = density * balance.dx * self._volumes  # [um**3/m3 slurry], per cell
        total = cell_volumes.sum(axis=1)  # [um**3/m3 slurry]
        share = np.divide(cell_volumes[:, -1], total, out=np.zeros_like(total),
                          where=total > 0)  # [-]
        worst = int(np.argmax(share))

        if share[worst] > self.TOP_CELL_VOLUME_SHARE:
            warnings.warn(
                'The last size class held %.3g %% of the crystal volume at t = %.6g s, '
                'above the %.3g %% that FVMKernelSources.TOP_CELL_VOLUME_SHARE allows. '
                'Agglomerates past the last node, %.6g um, are kept there at its size; '
                'extend x_grid to larger sizes.'
                % (100 * share[worst], np.asarray(solver_history['time'])[worst],
                   100 * self.TOP_CELL_VOLUME_SHARE, balance.x_grid[-1]),
                RuntimeWarning, stacklevel=_user_stacklevel())

    def _agglomeration_count_rates(self, counts, kernel_values):
        """Cell-count rates of cell-average agglomeration.

        Parameters
        ----------
        counts : numpy.ndarray
            Crystals in each cell, N_i [#/m3 slurry], shape ``(num_grid,)``.
        kernel_values : numpy.ndarray
            beta(L_i, L_j) [m**3/s], shape ``(num_grid, num_grid)``.

        Returns
        -------
        numpy.ndarray
            d(N_i)/dt [#/(m3 slurry s)], shape ``(num_grid,)``.

        Notes
        -----
        With B_i agglomerates collected in cell i and V_i their volume, the
        excess E_i = V_i - B_i v_i [um**3] places them: E_i / (v_{i+1} - v_i)
        move to node i + 1 when E_i >= 0, and -E_i / (v_i - v_{i-1}) to node
        i - 1 otherwise, which keeps their number and volume. The excess is
        linear in the counts' products, so the split never divides by B_i.
        The first cell has no deficit to move down: every agglomerate holds
        at least twice the first node's volume. Only integrator noise in the
        counts could make one, and its crystals then stay in the first cell.
        """
        num_grid = len(counts)
        volumes = self._volumes  # [um**3]
        events = (self._pair_weights * kernel_values[self._left, self._right]
                  * counts[self._left] * counts[self._right])  # [#/(m3 s)]

        born = np.bincount(self._birth_cells, events, num_grid)  # [#/(m3 s)]
        born_volume = np.bincount(self._birth_cells, events * self._merged_volumes,
                                  num_grid)  # [um**3/(m3 s)]
        excess = born_volume - born * volumes  # [um**3/(m3 s)]
        above = excess >= 0
        spacing = np.diff(volumes)  # [um**3], v_{i+1} - v_i

        moved_up = np.zeros(num_grid)  # [#/(m3 s)]
        moved_up[:-1] = np.where(above[:-1], excess[:-1] / spacing, 0.0)
        moved_down = np.zeros(num_grid)  # [#/(m3 s)]
        moved_down[1:] = np.where(above[1:], 0.0, -excess[1:] / spacing)

        rates = born - moved_up - moved_down
        rates[1:] += moved_up[:-1]
        rates[:-1] += moved_down[1:]
        # Above the last node: its volume stays in the last cell.
        if above[-1]:
            rates[-1] += excess[-1] / volumes[-1]

        lost = (np.bincount(self._left, events, num_grid)
                + np.bincount(self._right, events, num_grid))  # [#/(m3 s)]

        return rates - lost
