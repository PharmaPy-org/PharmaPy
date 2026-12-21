# -*- coding: utf-8 -*-
"""
Created on Wed May 13 02:03:18 2020

@author: huri

References
----------
Destro et al. (2021), Chemical Engineering Science, 244, 116803,
https://doi.org/10.1016/j.ces.2021.116803.
See repository-level REFERENCES.md for the full citation.
"""

from typing import Callable, Optional, Union

import numpy as np
from numpy.typing import ArrayLike
from PharmaPy._assimulo import CVode, Explicit_Problem
from PharmaPy.Commons import (_real_float_array, high_resolution_fvm,
                              series_erfc, trapezoidal_rule)
from PharmaPy.Phases import classify_phases
from PharmaPy.MixedPhases import Slurry, Cake
from PharmaPy.Presence import SpeciesPresence

from PharmaPy.Commons import (unpack_states, reorder_pde_outputs,
                              eval_state_events, handle_events,
                              unpack_discretized, TerminateSimulation)
from PharmaPy.Connections import get_inputs_new
from PharmaPy.Results import DynamicResult
from PharmaPy.NameAnalysis import get_dict_states

import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator
from matplotlib.animation import FuncAnimation
from matplotlib.animation import FFMpegWriter
import copy
import warnings

from scipy.special import erfc, erfcx

eps = np.finfo(float).eps * 1.1
grav = 9.8  # m/s**2
# Retain the existing epsilon regularization of the capillary reciprocal power.
# Shared by initialization and the RHS so a zero reduced saturation is avoided.
DELIQUORING_SATURATION_FLOOR = eps  # [-], numerical floor, not residual pore filling


def upwind_fvm(f, boundary_cond):
    """Prepend the inlet-face value to first-order upwind face values.

    Parameters
    ----------
    f : numpy.ndarray, shape (num_nodes,) or (num_nodes, num_columns)
        Values assigned to the downstream face of each cell, ordered from
        the inlet (z = 0) to the outlet, in the units of the transported
        quantity.
    boundary_cond : float or numpy.ndarray, shape (num_columns,)
        Value on the inlet face, in the units of ``f``.

    Returns
    -------
    numpy.ndarray, shape (num_nodes + 1,) or (num_nodes + 1, num_columns)
        Face values in the units of ``f``: index 0 is the inlet face and
        index i + 1 is the downstream face of cell i, which takes the value
        of cell i (the upwind donor for flow toward increasing z).

    Notes
    -----
    This is not interchangeable with ``PharmaPy.Commons.upwind_fvm``, which
    returns ``np.diff`` of this augmented array, i.e. num_nodes face
    differences. ``DeliquoringStep.material_balance`` multiplies these face
    values by the face liquid flux before differencing, so substituting the
    Commons helper would change the discrete species balance.
    """
    f_aug = np.concatenate(([boundary_cond], f))

    return f_aug


def get_alpha(solid_phase, porosity: float, sphericity: float,
              rho_sol: float, csd=None) -> float:
    """Estimate the cake specific resistance from the particle-size grid.

    Parameters
    ----------
    solid_phase : SolidPhase
        Solid phase containing ``x_distrib`` [um], ``distrib`` [#/m**3/um],
        and density information [kg/m**3].
    porosity : float
        Cake porosity [-].
    sphericity : float
        Particle sphericity [-]. Accepted for the legacy API; the current
        implementation uses the solid phase's volumetric shape factor.
    rho_sol : float
        Solid density [kg/m**3]. Accepted for the legacy API; the current
        implementation reads density from ``solid_phase``.
    csd : ndarray, optional
        Crystal-size distribution [#/m**3/um]. Accepted for the legacy API;
        the current implementation reads the distribution from ``solid_phase``.

    Returns
    -------
    float
        Cake specific resistance [m/kg].

    Notes
    -----
    ``SolidPhase.x_distrib`` is stored in micrometers [um] and converted to
    meters [m] before the Carman-Kozeny-style resistance is evaluated.
    The coefficient 180 is the Carman (1937), Equation 10 value with Kozeny
    constant 5 for granular beds (doi:10.1016/S0263-8762(97)80003-2).
    The phase-owned scalar ``kv`` [-] cancels from normalized volume weights;
    resistance is independent of it at fixed porosity.
    """
    csd = solid_phase.distrib  # [common number basis/um]
    rho_sol = solid_phase.getDensity()
    x_grid = solid_phase.x_distrib * 1e-6

    kv = solid_phase.kv  # [-], phase-owned volumetric shape factor

    del_x_dist = np.diff(x_grid)
    node_x_dist = (x_grid[:-1] + x_grid[1:]) / 2
    node_CSD = (csd[:-1] + csd[1:]) / 2

    # Volume of crystals in each bin
    vol_cry = node_CSD * del_x_dist * (kv * node_x_dist**3)
    # Normalize volume weights; their common scalar kv cancels exactly.
    vol_frac = vol_cry/ np.sum(vol_cry)
    x_grid = node_x_dist
    alpha_x = 180 * (1 - porosity) / porosity**3 / x_grid**2 / rho_sol
    alpha = np.sum(alpha_x * vol_frac)

    return alpha


def get_sat_inf(x_vec, csd, deltaP: float, porosity: float, height: float,
                mu_zero: float, props):
    """Estimate irreducible cake saturation from a particle-size distribution.

    Parameters
    ----------
    x_vec : ndarray
        Particle diameter grid supplied to the capillary correlation [m].
    csd : ndarray
        Crystal-size distribution on the stored grid [#/m**3/um].
    deltaP : float
        Pressure drop through the cake used in the capillary number [Pa].
    porosity : float
        Cake porosity [-].
    height : float
        Cake height [m].
    mu_zero : float
        Zeroth number-distribution moment [#/m**3]. Accepted for the legacy
        API; this volume-weighted implementation does not use it directly.
    props : tuple
        Surface tension [N/m] and liquid density [kg/m**3].

    Returns
    -------
    float or ndarray
        Irreducible saturation clipped to the physically admissible interval
        ``0 <= S_inf <= 1`` [-]. Scalar property inputs return a scalar;
        array-valued property inputs return one saturation per property node.

    Notes
    -----
    The threshold-pressure and irreducible-saturation correlations follow
    Destro et al. (2021), Equations 16-18
    (doi:10.1016/j.ces.2021.116803), which adapt Wakeman's mono-sized-cake
    correlations to a particle-size distribution with additive
    volume-fraction weighting. The common scalar volume shape factor
    cancels exactly: ``kv*w_i / sum(kv*w) = w_i / sum(w)``. This function
    therefore needs no phase-owned shape factor or change to its callers.
    """
    surf_tens, rho_liq = props

    del_x_dist = np.diff(x_vec)
    node_x_dist = (x_vec[:-1] + x_vec[1:]) / 2
    node_CSD = (csd[:-1] + csd[1:]) / 2

    x_vec = node_x_dist
    if isinstance(surf_tens, float) or isinstance(rho_liq, float):
        capillary_number = porosity**3 * x_vec**2 * \
            (rho_liq*grav*height + deltaP) / (1 - porosity)**2 / height / surf_tens
    else:
        capillary_number = np.outer(
            porosity**3 * x_vec**2,
            (rho_liq*grav*height + deltaP)/(1 - porosity)**2 / height / surf_tens
            )
    # kv is common to all bin volumes: kv*w_i / sum(kv*w) = w_i/sum(w).
    # No phase collaborator or shape-factor handoff is needed here.
    vol_cry = node_CSD * del_x_dist * node_x_dist**3  # [proportional volume]

    s_inf = 0.155 * (1 + 0.031*capillary_number**(-0.49))
    s_inf = np.where(s_inf > 1, 1, s_inf)

    # Calculate irreducible saturation in weighted csd (volume based)
    vol_frac = vol_cry/ np.sum(vol_cry)

    if np.ndim(s_inf) == 1:
        s_inf = np.sum(vol_frac * s_inf)
    else:
        s_inf = np.sum(vol_frac[:, np.newaxis] * s_inf, axis=0)

    s_inf = np.clip(s_inf, 0, 1)  # [-]

    return s_inf


def _validate_irreducible_saturation(s_inf, deltaP, size_grid_m, operation):
    """Validate that reduced-saturation coordinates are well defined.

    Parameters
    ----------
    s_inf : float or ndarray
        Irreducible saturation predicted by ``get_sat_inf`` [-].
    deltaP : float
        Pressure drop used in the irreducible-saturation estimate [Pa].
    size_grid_m : ndarray
        Particle diameter grid supplied to ``get_sat_inf`` [m].
    operation : str
        Unit-operation name included in the error message [-].

    Returns
    -------
    None
        The function returns only when ``s_inf`` is finite and below one.

    Raises
    ------
    ValueError
        If ``s_inf`` is non-finite or greater than or equal to one, making the
        reduced-saturation mapping ``(S - S_inf) / (1 - S_inf)`` undefined.
    """
    s_inf_array = np.asarray(s_inf)  # [-]
    size_grid_m = np.asarray(size_grid_m)  # [m]

    if (
            not np.all(np.isfinite(s_inf_array))
            or np.any(s_inf_array >= 1)):
        size_min = np.min(size_grid_m)  # [m]
        size_max = np.max(size_grid_m)  # [m]
        raise ValueError(
            f"{operation} irreducible saturation s_inf={s_inf} must be "
            "finite and less than 1 for the reduced-saturation mapping; "
            f"deltaP={deltaP} Pa, particle size grid spans "
            f"{size_min} to {size_max} m."
        )


def _validate_deliquoring_runtime(runtime) -> float:
    """Return a deliquoring duration as a float, or reject it.

    Parameters
    ----------
    runtime : float
        Requested physical duration [s].

    Returns
    -------
    float
        The duration [s], finite and nonnegative.

    Raises
    ------
    ValueError
        If ``runtime`` is not one real number (for example None, a string,
        a boolean or an array), or is NaN, infinite or negative.
    """
    message = ("DeliquoringStep runtime must be one finite, nonnegative "
               f"duration [s]; got {runtime!r}. Zero returns the initialized "
               "cake without integration.")
    duration = _real_float_array(runtime, message)  # [s]
    if duration.ndim != 0 or not np.isfinite(duration) or duration < 0:
        raise ValueError(message)

    return float(duration)


class Carousel:

    def __init__(self, Phases=None, num_chambers=None, cycle_time=None):
        self._Phases = Phases
        self.uo_instances = {}

    def __CollectInstances(self):
        for key, value in self.__dict__.items():
            module = getattr(value, '__module__', None)
            if module == 'SolidLiqSep':
                self.uo_instances[key] = value


def _remap_cake_fields(cake, z_after: np.ndarray, num_species: int,
                       span_rtol: float = 1e-9) -> tuple:
    """Linearly remap cake fields with endpoint holding and domain warnings.

    Parameters
    ----------
    cake : Cake
        Source saturation [-], mass_concentr [kg/m**3], and coordinates [m].
        If mass_concentr is absent, use the attached liquid concentration.
    z_after : numpy.ndarray
        Receiving coordinates [m], in increasing order.
    num_species : int
        Number of liquid species, in the attached phase's species order.
    span_rtol : float, optional
        Domain comparison tolerance [-], relative to the source cake height.
        The default 1e-9 allows coordinate roundoff only.

    Returns
    -------
    saturation, concentration : numpy.ndarray
        Saturation [-] of shape (len(z_after),) and concentration [kg/m**3]
        of shape (len(z_after), num_species), with independent storage.

    Raises
    ------
    ValueError
        If coordinates, shapes, tolerance, or concentrations are invalid.

    Warns
    -----
    UserWarning
        If a nonconstant field is sampled outside [0, source cake_height]
        beyond the tolerance. Ordinary cell refinement does not warn.

    Notes
    -----
    Separation producers store cake_height [m] on the cake. For legacy cakes
    without it, symmetric endpoint or cell-center grids imply height =
    z_external[0] + z_external[-1] [m]. No geometric rescaling is inferred.
    This interpolation is bounded but not conservative. Deliquoring records
    the remapped initial inventory difference as liquid_initial_adjustment.
    Negative concentrations are clipped only within the first-order
    species-sum roundoff allowance, num_species * float64_epsilon *
    max(abs(concentration)) [kg/m**3]; larger negative values raise.
    """
    if not np.isfinite(span_rtol) or span_rtol < 0:
        raise ValueError("span_rtol must be finite and nonnegative")
    source_grid = np.asarray(cake.z_external, dtype=float)  # [m]
    saturation = np.atleast_1d(cake.saturation)  # [-]
    concentration = getattr(cake, 'mass_concentr', None)
    if concentration is None:
        concentration = cake.Liquid_1.mass_conc  # [kg/m**3]
    concentration = np.asarray(concentration, dtype=float)  # [kg/m**3]
    if (source_grid.ndim != 1 or source_grid.size == 0
            or not np.all(np.isfinite(source_grid))
            or np.any(np.diff(source_grid) <= 0)):
        raise ValueError("Cake z_external must be finite, increasing coordinates [m]")
    if (saturation.ndim != 1 or saturation.size not in (1, source_grid.size)
            or not np.all(np.isfinite(saturation))):
        raise ValueError("Cake saturation must be finite and scalar or match z_external")
    if (concentration.shape not in ((num_species,), (source_grid.size, num_species))
            or not np.all(np.isfinite(concentration))):
        raise ValueError("Cake concentration must be finite and have "
                         "species columns with optional z_external rows")
    concentration_tolerance = (num_species * np.finfo(float).eps
                               * np.max(np.abs(concentration)))  # [kg/m**3]
    if np.any(concentration < -concentration_tolerance):
        raise ValueError("Cake concentration must be nonnegative [kg/m**3]")
    concentration = np.maximum(concentration, 0)  # [kg/m**3], roundoff only
    varying = (np.any(saturation != saturation[0]) or
               (concentration.ndim == 2 and np.any(concentration != concentration[0])))
    source_height = getattr(cake, 'cake_height', source_grid[0] + source_grid[-1])  # [m]
    tolerance = span_rtol * source_height  # [m]
    if varying and (z_after[0] < -tolerance or z_after[-1] > source_height + tolerance):
        warnings.warn("Receiving span exceeds upstream cake domain; holding endpoint "
                      "values outside the source grid.", UserWarning, stacklevel=3)
    if saturation.size == 1:
        sat_initial = np.full(len(z_after), saturation.item())  # [-]
    else:
        sat_initial = np.interp(z_after, source_grid, saturation)  # [-]
    if concentration.ndim == 1:
        conc_initial = np.tile(concentration, (len(z_after), 1))  # [kg/m**3]
    else:
        conc_initial = np.column_stack([
            np.interp(z_after, source_grid, column) for column in concentration.T
        ])  # [kg/m**3]
    return sat_initial, conc_initial


class DeliquoringStep:
    def __init__(self, num_nodes, diam_unit=0.01,
                 resist_medium=1e9):

        """

        Parameters
        ----------
        number_nodes : float
            Number of apatial discretization of the cake along the axial
            coordinate.
        diam_unit : float (optional, default=0.01)
            Diameter of the dryer's cross section [m]
        resist_medium : float (optional, default=1e9)
            Mesh resistance of filter in dryer. [m**-1]

        """

        self.num_nodes = num_nodes
        self.diam_unit = diam_unit
        self.area_cross = np.pi/4 * diam_unit**2
        self.resist_medium = resist_medium

        # Phases output
        self._Phases = None

        self.nomenclature()
        self.oper_mode = 'Batch'
        self.is_continuous = False

        self.outputs = None

    @property
    def Phases(self):
        return self._Phases

    @Phases.setter
    def Phases(self, phases: Union[Cake, list, tuple]) -> None:
        """Attach a cake or construct one from liquid and solid phases.

        Parameters
        ----------
        phases : Cake or list or tuple
            Cake with external axial coordinates [m], or liquid and solid
            phases used to construct an initially saturated cake.

        Raises
        ------
        RuntimeError
            If the input is neither a cake nor a phase list or tuple.

        Notes
        -----
        The solver grid ``z_centers`` and ``z_grid`` uses z/height [-].
        External cake fields use dimensional coordinates [m].
        """
        if isinstance(phases, (list, tuple)):
            self._Phases = phases

            self.CakePhase = Cake(num_discr=self.num_nodes)
            self.CakePhase.Phases = list(phases)
        elif phases.__class__.__name__ == 'Cake':
            self.CakePhase = phases
            self._Phases = phases.Phases
        else:
            raise RuntimeError('Please provide a list or tuple of phases '
                               'objects')

        classify_phases(self)  # Enumerate phases: Liquid_1,..., Solid_1, ...

        self.cake_height = self.CakePhase.cake_vol / self.area_cross  # [m]

        z_grid_red = np.linspace(0, 1, self.num_nodes + 1)

        z_centers = (z_grid_red[1:] + z_grid_red[:-1]) / 2

        self.z_centers = z_centers
        if isinstance(phases, (list, tuple)):
            self.CakePhase.z_external = z_centers * self.cake_height  # [m]
            self.CakePhase.cake_height = self.cake_height  # [m], source domain
        self.z_grid = z_grid_red
        self.delta_z = np.diff(z_grid_red)

        self.__original_phase__ = copy.deepcopy(self.Liquid_1.__dict__)

        self.name_species = self.Liquid_1.name_species

        self.states_di = {
            'saturation' :{# 'index': index_z,
                           'dim': 1,
                           'units': '', 'type': 'diff'},
            'mass_conc' : {'index': self.name_species,
                         'dim':len(self.name_species), 'units': 'kg/m**3', 'type':'diff'} # Order of the states matters
                }

        self.fstates_di = {
            'mean_saturation_value' : {# 'index': index_z,
                     'dim': 1, 'units': '',}}

        self.name_states = list(self.states_di.keys())
        self.dim_states = [a['dim'] for a in self.states_di.values()]

        self.nomenclature()

    def nomenclature(self):
        self.names_states_in = ['mass', 'temp',
                                'mass_frac', 'total_distrib']  #from filter states_out
        self.names_states_out = self.names_states_in

    def get_inputs(self, time):
        pass

    def unit_model(self, theta, states):
        states_reord = states.reshape(-1, self.Liquid_1.num_species + 1)
        sat_red = states_reord[:, 0]
        mass_conc = states_reord[:, 1:]

        model_eqns = self.material_balance(theta, sat_red, mass_conc)

        return model_eqns

    def material_balance(self, theta: float, sat_star: np.ndarray,
                         conc_star: np.ndarray) -> np.ndarray:
        """Evaluate Wakeman's reduced saturation and concentration balances.

        Parameters
        ----------
        theta : float
            Non-dimensional deliquoring time [-]. The balance is autonomous.
        sat_star : numpy.ndarray, shape (num_nodes,)
            Reduced liquid saturation in each axial cake cell [-].
        conc_star : numpy.ndarray, shape (num_nodes, num_species)
            Reduced liquid-phase mass concentration in each cell and species
            [-].

        Returns
        -------
        numpy.ndarray, shape (num_nodes * (num_species + 1),)
            Interleaved reduced-saturation and concentration derivatives per
            unit non-dimensional time [-].

        Notes
        -----
        The underlying non-dimensional formulation follows the existing
        Wakeman deliquoring model. With ``z`` the height fraction z/height
        [-] and ``p_liq`` the liquid pressure over the threshold pressure
        [-], Darcy's law and liquid continuity read::

            q = -k_rl * d(p_liq)/dz
            d(sat_star)/d(theta) = -dq/dz

        for ``theta = t * k * p_thresh / (visc * porosity * (1 - sat_inf)
        * height**2)`` with ``k`` the cake permeability [m**2], the
        conversion ``solve_unit`` stores as ``theta_conv``. Both spatial
        derivatives therefore divide by the reduced cell width. Earlier
        releases left the pressure difference undivided, which scaled the
        flux by 1/num_nodes (issue #273).
        ``DELIQUORING_SATURATION_FLOOR`` [-] regularizes the reciprocal-power
        capillary expression at zero and negative reduced saturation, using
        the same numerical floor as initialization. It is not a physical
        irreducible-saturation parameter. The existing Wakeman exponents
        (5 for pore-size index and 3.4 for relative permeability) are retained.
        The first-order upwind finite-volume balance uses the same liquid flux
        at each face for saturation and every mobile-liquid species. This makes
        the discrete liquid-held solute inventory conservative at each right-
        hand-side evaluation. The integrated trajectory advances reduced
        saturation and concentration rather than solute holdup, so trajectory-
        level conservation remains subject to the integrator error tolerance.
        """

        lambd = 5  # [-], existing Wakeman pore-size index; see module citation
        sat_star = np.maximum(sat_star, DELIQUORING_SATURATION_FLOOR)  # [-]

        sat_aug = np.append(sat_star, sat_star[-1])  # [-]
        p_liq = (
            self.p_gas - self.p_thresh * sat_aug**(-1 / lambd)
        ) / self.p_thresh  # [-], liquid pressure normalized by threshold pressure

        # The grid is uniform, so the cell width is also the center spacing.
        dpliq_dz = np.diff(p_liq) / self.delta_z  # [-], gradient in z/height

        # Destro et al. (2021) retain Wakeman's 3.4 relative-permeability exponent.
        relative_permeability_exponent = 3.4  # [-]
        k_rl = sat_star**relative_permeability_exponent  # [-]

        q_liq = -k_rl * dpliq_dz  # Non-dimensional liquid flux

        sinf = self.sat_inf  # [-]
        saturation = sat_star * (1 - sinf) + sinf  # [-]

        # Inlet-face concentration [-]. Inert while the inlet liquid flux is
        # pinned to zero above, since flux_conc[0] = 0 * conc_bound; an
        # inlet-solute boundary condition has to change both.
        conc_bound = conc_star[0]

        flux_sat = upwind_fvm(q_liq, boundary_cond=0)  # [-]
        conc_faces = upwind_fvm(conc_star, boundary_cond=conc_bound)  # [-]
        flux_conc = flux_sat[:, np.newaxis] * conc_faces  # [-]

        dsat_star_dtheta = -np.diff(flux_sat) / self.delta_z  # [-]
        dsat_dtheta = (1 - sinf) * dsat_star_dtheta  # [-]
        dsolute_holdup_dtheta = (
            -(1 - sinf) * np.diff(flux_conc, axis=0)
            / self.delta_z[:, np.newaxis]
        )  # [-]
        dconc_dtheta = (
            dsolute_holdup_dtheta - conc_star * dsat_dtheta[:, np.newaxis]
        ) / saturation[:, np.newaxis]  # [-]

        return np.column_stack((dsat_star_dtheta, dconc_dtheta)).ravel()

    def initialize_states(self, span_rtol: float = 1e-9) -> np.ndarray:
        """Remap cake fields and construct the reduced deliquoring state.

        Parameters
        ----------
        span_rtol : float, optional
            Relative span comparison tolerance [-]. The default 1e-9 permits
            coordinate roundoff, not a physical extrapolation distance.
            The reference length is the source cake height, including the
            half cells outside the source centers.

        Returns
        -------
        numpy.ndarray
            Flattened node-wise reduced saturation followed by species
            concentrations [-], shape (num_nodes * (1 + num_species),).

        Raises
        ------
        ValueError
            If the span tolerance, upstream coordinates, or field shapes
            are invalid, or a concentration is negative or nonfinite.
        MissingPropertyError
            A subclass of ``AttributeError`` and ``ValueError``. If a
            species present in the initial field (see Notes) has no
            ``rho_liq``.

        Warns
        -----
        UserWarning
            If a nonconstant source field is sampled outside its cake domain
            [0, cake_height] by more than the relative tolerance, or if raising
            saturation to the residual floor exceeds 1e-9 [-].

        Notes
        -----
        ``sat_inf`` [-] must be configured before this call. Cake coordinates
        and receiving centers are dimensional [m]. Distributed saturation [-]
        and ``CakePhase.mass_concentr`` [kg/m**3], with node rows and species
        columns, use linear interpolation with endpoint holding. When the
        cake field is absent, use the attached liquid concentration; a uniform
        species vector is tiled. Legacy attached concentration profiles are
        also accepted. Saturation is clipped above sat_inf by
        DELIQUORING_SATURATION_FLOOR and capped at one after interpolation.
        The positive numerical floor prevents a singular capillary RHS.
        Raising a below-residual inlet assumes additional pore liquid; warn
        when this lift exceeds the 1e-9 [-] roundoff allowance, as for washing
        re-saturation. The initial adjustment accounts for this added inventory.
        Remapping is not conservative: liquid_initial_adjustment records
        the difference from the attached inlet inventory.
        No axial length rescaling is inferred from differing unit diameters.
        Negative concentration roundoff is clipped to zero only within
        num_species * float64_epsilon * max(abs(concentration)) [kg/m**3],
        the first-order species-sum roundoff allowance; larger negatives raise.

        Concentration reference values are cell-width averages [kg/m**3]
        over z/height [-], including the full first and last control volumes.
        A uniform pure component has zero reduction contrast; its reduced
        concentration is zero and reconstruction retains its pure density.

        Species presence (issue #425): a species whose concentration is
        exactly zero at every node of the remapped initial field is absent.
        Deliquoring only drains the pore liquid, so it stays absent. Its
        pure density is not evaluated, so it needs no ``rho_liq``, and
        ``rho_j`` holds a 0.0 placeholder for it: its reduction contrast
        and mean concentration are then zero, so its reduced concentration
        is zero and its reconstructed concentration, the published fields
        and the outlet liquid hold it at exactly zero, whatever its reduced
        state. The pure density of every present species is required.
        """
        z_dim = self.z_centers * self.cake_height  # [m]
        sat_initial, conc_initial = _remap_cake_fields(
            self.CakePhase, z_dim, self.Liquid_1.num_species, span_rtol)  # [-], [kg/m**3]
        saturation_minimum = min(1., self.sat_inf + DELIQUORING_SATURATION_FLOOR)  # [-]
        saturation_tolerance = 1e-9  # [-], same roundoff allowance as washing re-saturation
        if np.any(sat_initial < saturation_minimum - saturation_tolerance):
            warnings.warn("Deliquoring assumes saturation at or above the residual floor; "
                          "raising the inlet saturation to that floor.",
                          UserWarning, stacklevel=2)
        sat_initial = np.clip(sat_initial, saturation_minimum, 1)  # [-]
        sat_reduced = (sat_initial - self.sat_inf) / (1 - self.sat_inf)  # [-]
        presence = SpeciesPresence(self.Liquid_1.num_species)
        species_present = presence.record(conc_initial)  # [-], bool per species
        self.rho_j = self.Liquid_1.getDensityPure(
            weights=species_present.astype(float))[0]  # [kg/m**3], 0.0 if absent
        self.conc_mean_init = np.tile(
            self.delta_z @ conc_initial, (self.num_nodes, 1))  # [kg/m**3]
        contrast = self.rho_j - self.conc_mean_init  # [kg/m**3]
        conc_reduced = np.divide(
            conc_initial - self.conc_mean_init, contrast,
            out=np.zeros_like(conc_initial), where=contrast != 0)  # [-]
        return np.column_stack((sat_reduced, conc_reduced)).ravel()

    def solve_unit(self, deltaP, runtime, p_atm=101325,
                   verbose=True):
        """Initialize and integrate the deliquoring model.

        Parameters
        ----------
        deltaP : float
            Applied pressure drop across the cake and filter medium [Pa].
        runtime : float
            Physical duration to simulate [s], finite and nonnegative. Zero
            returns the initialized cake without integration.
        p_atm : float, optional
            Ambient pressure at the outlet face [Pa].
        verbose : bool, optional
            If False, suppress solver output [-].

        Returns
        -------
        theta : ndarray
            Non-dimensional solver time grid [-].
        states : ndarray
            Flattened reduced saturation and concentration state history [-].

        Raises
        ------
        ValueError
            If ``runtime`` is not one finite, nonnegative real number, before
            any state changes; or if the properties give a nonfinite or
            nonpositive ``theta_conv`` [1/s], which would reverse or void the
            time conversion.

        Notes
        -----
        ``runtime`` is integrated as given: ``theta = runtime * theta_conv``
        [-]. A zero duration publishes one row at 0 s holding the initialized
        state, with no liquid removed. Earlier releases replaced any
        non-dimensional duration below machine epsilon, including zero and
        negative runtimes, with one unit of non-dimensional time (issue #292).
        CVode itself returns only the initial row for a non-dimensional span
        below about 1e-14, so such a run also reports 0 s.

        ``Solid_1.x_distrib`` is stored on the PharmaPy solid grid in
        micrometers [um]. The capillary and threshold-pressure correlations use
        particle diameters in meters [m], while CSD-weighted averages integrate
        over the stored number distribution ``Solid_1.distrib`` [#/m**3/um] on
        the micrometer grid. Saturation [-] and liquid concentration
        [kg/m**3] are interpolated from the cake's external coordinates [m]
        onto the dimensional solver cell centers by ``initialize_states``.
        Linear interpolation holds endpoint values outside the upstream span;
        saturation is clipped above s_inf by the shared numerical floor and
        capped at one. Uniform fields are tiled. Remapping is not conservative;
        retrieval records its initial inventory adjustment separately.
        """
        runtime = _validate_deliquoring_runtime(runtime)  # [s]

        # Solid properties
        size_grid_um = self.Solid_1.x_distrib  # [um]
        diam_i = size_grid_um * 1e-6  # [m]
        csd = self.Solid_1.distrib  # [#/m**3/um]
        mom_zero = self.Solid_1.moments[0]  # [#/m**3]
        alpha = self.CakePhase.alpha  # [m/kg]

        # Irreducible saturation
        epsilon = self.Solid_1.getPorosity()

        rho_liq_per_node = self.Liquid_1.getDensity()
        rho_liq = np.mean(rho_liq_per_node)
        self.visc_liq_per_node = self.Liquid_1.getViscosity()
        self.visc_liq = np.mean(self.visc_liq_per_node)
        surf_tens_per_node = self.Liquid_1.getSurfTension()
        surf_tens = np.mean(surf_tens_per_node)
        s_inf = get_sat_inf(diam_i, csd, deltaP, epsilon, self.cake_height,
                            mom_zero, (surf_tens, rho_liq))
        _validate_irreducible_saturation(
            s_inf, deltaP, diam_i, "DeliquoringStep"
        )

        self.sat_inf = s_inf

        # Threshold pressure
        # Destro et al. (2021), Eq. 16, reports the Wakeman threshold
        # coefficient for completely wettable cakes.
        p_thresh_coeff = 4.6  # [-]
        p_thresh_i = (
            p_thresh_coeff * (1 - epsilon) * surf_tens / epsilon / diam_i
        )  # [Pa]
        p_thresh = (
            trapezoidal_rule(size_grid_um, p_thresh_i*csd) / mom_zero
        )  # [Pa]

        self.p_thresh = p_thresh

        rho_s = self.Solid_1.getDensity()
        k_perm = 1 / alpha / rho_s / (1 - epsilon)

        # Gas pressure
        deltaP_media = deltaP*self.resist_medium / \
            (alpha*rho_s*self.cake_height*(1 - epsilon) + self.resist_medium)

        pgas_out = p_atm + deltaP - deltaP_media

        self.p_gas = np.linspace(pgas_out, p_atm, self.num_nodes + 1)

        y_zero = self.initialize_states()  # [-], reduced solver state

        self.theta_conv = k_perm*p_thresh / \
            self.visc_liq/self.cake_height**2/epsilon/(1 - s_inf)  # [1/s]
        if not np.isfinite(self.theta_conv) or self.theta_conv <= 0:
            raise ValueError(
                "DeliquoringStep needs a finite, positive drainage rate "
                f"scale; got theta_conv={self.theta_conv} 1/s from "
                f"alpha={alpha} m/kg, liquid viscosity={self.visc_liq} Pa s, "
                f"threshold pressure={p_thresh} Pa, porosity={epsilon} and "
                f"cake height={self.cake_height} m.")

        t_final = runtime * self.theta_conv  # [-]

        if t_final == 0:
            # No elapsed time: publish the initialized state unadvanced.
            theta = np.zeros(1)  # [-]
            states = y_zero[np.newaxis].copy()  # [-]
        else:
            model = Explicit_Problem(self.unit_model, y0=y_zero, t0=0)
            model.name = 'Deliquoring PDE'
            sim = CVode(model)
            sim.linear_solver = 'SPGMR'
            if not verbose:
                sim.verbosity = 50

            theta, states = sim.simulate(t_final)

        self.rho_s = rho_s
        self.retrieve_results(theta, states)

        return theta, states

    def flatten_states(self):
        pass

    def retrieve_results(self, theta: np.ndarray, states: np.ndarray) -> None:
        """Store spatial results and reconcile retained and removed liquid.

        Parameters
        ----------
        theta : numpy.ndarray
            Reduced solver times [-], shape (num_times,).
        states : numpy.ndarray
            Reduced saturation and concentration [-], shape
            (num_times, num_nodes * (1 + num_species)); each node stores
            saturation followed by concentrations in liquid species order.

        Raises
        ------
        ValueError
            If retained inventory is nonfinite or nonpositive, or any species
            inventory is negative. No attached-inlet comparison is enforced.

        Notes
        -----
        Result coordinates retain z/height [-]. The outlet cake stores
        cell-center coordinates [m], saturation [-] of shape (num_nodes,),
        and ``mass_concentr`` [kg/m**3] of shape (num_nodes, num_species).
        Attached liquid composition remains a one-dimensional mass-fraction
        vector [-], weighted by the final species inventories:
        m_j = porosity * cake_vol * sum_i(delta_z_i * S_i * c_ij) [kg].
        Thus local mixture density is sum_j(c_ij) [kg/m**3]. A liquid whose
        concentrations are authoritative (``LiquidPhase.concentration_basis``,
        issues #439 and #463) is instead handed back as the pore liquid
        volume V = porosity * cake_vol * sum_i(delta_z_i * S_i) [m**3] with
        mass concentrations m_j / V [kg/m**3], so its volume equals the
        pores' and its concentrations their mean; earlier releases rebuilt
        it from mass and fractions on the ideal-mixing density. Fractions
        are kept for other liquids, whose ``name_solv`` a concentration
        update would re-complete.

        ``liquid_removed`` [kg] and ``liquid_removed_mass_frac`` [-] measure
        species inventory decreases from the REMAPPED initial field to the
        final field. ``result.mass_liquid_removed`` [kg] starts at zero.
        Only roundoff-sized negative removals are floored at zero. If a solved
        trajectory increases any discrete species inventory beyond roundoff,
        the run warns and sets ``removal_diagnostics_valid`` to false;
        ``liquid_removed_species`` and total/history retain signed decreases,
        while ``liquid_removed_mass_frac`` becomes NaN. This keeps invalid
        removal accounting visible instead of clipping it into a plausible
        physical result.

        Linear remapping is not conservative. The signed difference between
        attached inlet species masses and remapped initial species masses is
        published as ``liquid_initial_adjustment_species`` [kg], whose sum is
        ``liquid_initial_adjustment`` [kg]. Excess Filter liquid above the
        pores belongs to this adjustment, not to physical removal. Thus inlet
        = final + removed + adjustment per species, up to subtraction roundoff.
        The signed species adjustments can cancel in the total, so no
        adjustment mass fractions are defined. The species vector [kg] and
        signed total [kg] also appear on ``result``.
        Legacy attached profiles use the initial field's bulk composition.
        Zero removal has a zero composition vector. Each call accounts for its
        own initial field. ``outputs`` retains the reduced state array.
        Concentration dictionaries and outlet saturation have independent storage.
        """
        time = theta / self.theta_conv  # [s]
        indexes = {key: self.states_di[key].get('index', None)
                   for key in self.name_states}
        reduced = unpack_discretized(states, self.dim_states, self.name_states,
                                     indexes=indexes)
        saturation = (reduced['saturation'] * (1 - self.sat_inf)
                      + self.sat_inf)  # [-]
        contrast = self.rho_j - self.conc_mean_init  # [kg/m**3]
        concentrations = {
            name: (reduced['mass_conc'][name] * contrast[:, column]
                   + self.conc_mean_init[:, column])
            for column, name in enumerate(self.name_species)
        }  # [kg/m**3], time rows and node columns per species
        porosity = self.CakePhase.porosity  # [-]
        concentration_field = np.stack([
            concentrations[name] for name in self.name_species], axis=-1)  # [kg/m**3]
        mass_per_cake_volume = (porosity * saturation[:, :, None]
                               * concentration_field)  # [kg/m**3 cake]
        species_inventory = (self.CakePhase.cake_vol
                             * np.einsum('i,tij->tj', self.delta_z,
                                         mass_per_cake_volume))  # [kg]
        retained_mass = species_inventory.sum(axis=1)  # [kg]
        if (not np.all(np.isfinite(species_inventory))
                or np.any(species_inventory < 0) or np.any(retained_mass <= 0)):
            raise ValueError("Deliquoring requires a finite, positive retained liquid "
                             "inventory with nonnegative species masses [kg]")
        inlet_liquid = self.CakePhase.Liquid_1
        inlet_fractions = np.asarray(inlet_liquid.mass_frac)  # [-]
        if inlet_fractions.ndim == 2:
            inlet_fractions = species_inventory[0] / retained_mass[0]  # [-]
        adjustment_species = (inlet_liquid.mass * inlet_fractions
                              - species_inventory[0])  # [kg], signed basis adjustment
        self.liquid_initial_adjustment_species = adjustment_species.copy()  # [kg]
        self.liquid_initial_adjustment = float(adjustment_species.sum())  # [kg]
        removed_by_time = species_inventory[0] - species_inventory  # [kg], signed species decreases
        # At most eight arithmetic operations per cell enter each weighted
        # inventory; allow their accumulated float64 subtraction roundoff.
        removal_roundoff = 8 * len(self.delta_z) * eps * retained_mass[0]  # [kg]
        self.removal_diagnostics_valid = bool(np.all(removed_by_time >= -removal_roundoff))
        if not self.removal_diagnostics_valid:
            warnings.warn(
                "Deliquoring removal diagnostics are invalid: a species "
                "inventory increased beyond numerical roundoff. "
                "Signed removals are retained; removal mass fractions are NaN.",
                RuntimeWarning, stacklevel=2)
        roundoff_only = (removed_by_time < 0) & (removed_by_time >= -removal_roundoff)
        removed_by_time[roundoff_only] = 0  # [kg], only demonstrated roundoff excursions
        removed_species = removed_by_time[-1]  # [kg], may expose a model inventory increase
        self.liquid_removed_species = removed_species.copy()  # [kg]
        self.liquid_removed = float(removed_species.sum())  # [kg], signed net decrease
        if self.removal_diagnostics_valid:
            self.liquid_removed_mass_frac = np.divide(
                removed_species, self.liquid_removed,
                out=np.zeros_like(removed_species), where=self.liquid_removed != 0)  # [-]
        else:
            self.liquid_removed_mass_frac = np.full_like(removed_species, np.nan)  # [-], undefined physical composition
        removed_history = removed_by_time.sum(axis=1)  # [kg], same signed accounting as terminal removal
        self.mean_sat = saturation @ self.delta_z  # [-], full cell volumes
        self.timeProf = time  # [s]
        self.satProf = saturation  # [-]
        self.concPerSpecies = {name: values.copy() for name, values in concentrations.items()}  # [kg/m**3]
        self.concPerVolElement = {name: values.copy() for name, values in concentrations.items()}  # [kg/m**3]
        self.massCompPerCakeUnitVolume = {
            name: mass_per_cake_volume[:, :, column]
            for column, name in enumerate(self.name_species)
        }  # [kg species/m**3 cake]
        self.massjPerMassCake = {
            name: self.massCompPerCakeUnitVolume[name] / (
                (1 - porosity) * self.rho_s + porosity * saturation * self.rho_j[column])
            for column, name in enumerate(self.name_species)
        }  # [kg species/kg cake], existing per-species diagnostic basis
        self.fstates_di['mass_liquid_removed'] = {
            'dim': 1, 'units': 'kg', 'type': 'alg'}
        self.fstates_di['liquid_initial_adjustment'] = {
            'dim': 1, 'units': 'kg', 'type': 'alg'}
        self.result = DynamicResult(
            self.states_di, self.fstates_di, time=time, z=self.z_centers,
            saturation=saturation, mass_conc=concentrations,
            mean_saturation_value=self.mean_sat, mass_liquid_removed=removed_history,
            liquid_initial_adjustment=self.liquid_initial_adjustment,
            liquid_initial_adjustment_species=adjustment_species.copy(),
            removal_diagnostics_valid=self.removal_diagnostics_valid,
            liquid_removed_species=self.liquid_removed_species.copy())
        self.mass_conc = concentration_field[-1].copy()  # [kg/m**3]
        if self.Liquid_1.concentration_basis:
            # Authoritative concentrations (issue #463): hand the pore liquid
            # back as its own volume and mean concentrations.
            pore_volume = (porosity * self.CakePhase.cake_vol
                           * float(self.delta_z @ saturation[-1]))  # [m**3]
            self.Liquid_1.updatePhase(
                mass_conc=species_inventory[-1] / pore_volume,  # [kg/m**3]
                vol=pore_volume)
        else:
            bulk_fractions = species_inventory[-1] / retained_mass[-1]  # [-]
            self.Liquid_1.updatePhase(mass=float(retained_mass[-1]),
                                      mass_frac=bulk_fractions)
        liquid_out = copy.deepcopy(self.Liquid_1)
        solid_out = copy.deepcopy(self.Solid_1)
        self.Outlet = self.CakePhase
        self.CakePhase.mass_concentr = self.mass_conc  # [kg/m**3]
        self.CakePhase.saturation = saturation[-1].copy()  # [-]
        self.CakePhase.z_external = self.z_centers * self.cake_height  # [m]
        self.CakePhase.cake_height = self.cake_height  # [m], source domain
        self.Outlet.Phases = (liquid_out, solid_out)
        self.outputs = states  # [-], original reduced solver layout

    def plot_profiles(self, fig_size=None, mean_sat=True,
                      time=None, z_star=None, jump=20, pick_comp=None):
        """

        Parameters
        ----------
        fig_size : tuple (optional, default = None)
            Size of the figure to be populated.
        mean_sat : bool (optional, default = True)
            Boolean value indicating whether the
            averaged saturation value is plotted over the time.
        time : float (optional, default = None)
            Integer value indicating the time in which
            axial saturation value is calculated.
        z_star : float (optional, default = None)
            The axial coordinate of cake of interest to be calculated.
        jump : int (optional, default = 20)
            The number of sample to be skipped on the plot.
        pick_comp : list (optional, default = None)
            List contains the index of compounds of interest
            in the liquid phase to be calculated.

        """
        fig, axis = plt.subplots(2, 1, figsize=fig_size, sharex=True)

        if pick_comp is None:
            pick_comp = np.arange(len(self.Liquid_1.name_species))

        if mean_sat:
            axis[0].plot(self.timeProf, self.mean_sat)
            axis[0].set_xlabel('time (s)')
            axis[0].set_ylabel(r'$\bar{S}$')

            # axis[1].plot()

        elif time is None and z_star is None:
            # Saturation
            sat_plot = self.satProf.T[:, ::jump]
            num_lines = sat_plot.shape[1]
            axis[0].plot(self.z_centers, sat_plot)

            scale = np.linspace(0, 1, num_lines)
            colors = plt.cm.YlGnBu(scale)

            [line.set_color(color) for line, color in zip(axis[0].lines, colors)]

            axis[0].set_ylabel('$S$')

            # Concentration
            my_colors = plt.rcParams['axes.prop_cycle']()
            alphas = np.linspace(0.1, 1, num_lines)
            for ind in pick_comp:
                conc = self.concPerSpecies[ind]
                color = next(my_colors)
                axis[1].plot(self.z_centers, conc[::jump].T, **color)

                [line.set_alpha(alphas[idx])
                 for idx, line in enumerate(axis[1].lines[-num_lines:])]

                axis[1].lines[-1].set_label(self.Liquid_1.name_species[ind])

            axis[1].legend(loc='best')
            axis[1].set_ylabel('$C$ $(\mathregular{kg \ m^{-3}})$')
            axis[1].set_xlabel('$z/L$')

        elif time is not None:

            idx_time = np.argmin(abs(self.timeProf - time))
            profiles = [self.concPerSpecies[ind][idx_time]
                        for ind in range(self.Liquid_1.num_species)]

            axis[1].plot(self.z_centers, np.column_stack(profiles))

            axis[1].legend(self.Liquid_1.name_species, loc='best')

            axis[1].set_xlabel('$z/L$')
            axis[1].set_ylabel('$C_j$ ($\mathregular{kg \ m^{-3}}$)')
            axis[1].text(1, 1.04, '$t = %.1f$ s' % self.timeProf[idx_time],
                      ha='right', transform=axis[1].transAxes)

        elif z_star is not None:
            idx_z = np.argmin(abs(self.z_centers - z_star))
            profiles = self.concPerVolElement[idx_z]

            axis[1].plot(self.timeProf, profiles)
            axis[1].set_xlabel('time (s)')
            axis[1].set_ylabel('$C_j$ ($\mathregular{kg \ m^{-3}}$)')
            axis[1].text(1, 1.04, '$z^* = %.1f$' % self.z_centers[idx_z],
                         ha='right', transform=axis.transAxes)

        for ax in axis:
            ax.xaxis.set_minor_locator(AutoMinorLocator(2))
            ax.yaxis.set_minor_locator(AutoMinorLocator(2))

        return fig, axis

    def animate_unit(self, filename=None, title=None, pick_idx=None,
                     step_data=2, fps=5):
        if self.timeProf is None:
            raise RuntimeError

        if pick_idx is None:
            pick_idx = np.arange(self.Liquid_1.num_species)
            names = self.name_species
        else:
            pick_idx = pick_idx
            names = [self.name_species[ind] for ind in pick_idx]

        fig_anim, (ax_anim, ax_sat) = plt.subplots(2, 1, figsize=(4, 5))
        ax_anim.set_xlim(0, self.z_grid.max())
        fig_anim.suptitle(title)

        fig_anim.subplots_adjust(left=0, bottom=0, right=1, top=1,
                                 wspace=None, hspace=None)

        conc_min = np.vstack(self.concPerVolElement)[:, pick_idx].min()
        conc_max = np.vstack(self.concPerVolElement)[:, pick_idx].max()

        conc_diff = conc_max - conc_min

        ax_anim.set_ylim(conc_min - 0.03*conc_diff, conc_max + conc_diff*0.03)

        ax_anim.set_xlabel('$z/L$')
        ax_anim.set_ylabel('$C_j$ (mol/L)')

        sat = self.satProf
        sat_diff = sat.max() - sat.min()
        ax_sat.set_xlim(0, self.z_grid.max())
        ax_sat.set_ylim(sat.min() - sat_diff*0.03, sat.max() + sat_diff*0.03)

        ax_sat.set_xlabel('$z/L$')
        ax_sat.set_ylabel('$S$')

        def func_data(ind):
            conc_species = []
            for comp in pick_idx:
                conc_species.append(self.concPerSpecies[comp][ind])

            conc_species = np.column_stack(conc_species)
            return conc_species

        lines_conc = ax_anim.plot(self.z_centers, func_data(0))
        line_temp, = ax_sat.plot(self.z_centers, sat[0])

        time_tag = ax_anim.text(
            1, 1.04, '$time = {:.2f}$ s'.format(self.timeProf[0]),
            horizontalalignment='right',
            transform=ax_anim.transAxes)

        def func_anim(ind):
            f_vals = func_data(ind)
            for comp, line in enumerate(lines_conc):
                line.set_ydata(f_vals[:, comp])
                line.set_label(names[comp])

            line_temp.set_ydata(sat[ind])

            ax_anim.legend()
            fig_anim.tight_layout()

            time_tag.set_text('$t = {:.2f}$ s'.format(self.timeProf[ind]))

        frames = np.arange(0, len(self.timeProf), step_data)
        animation = FuncAnimation(fig_anim, func_anim, frames=frames,
                                  repeat=True)

        writer = FFMpegWriter(fps=fps, metadata=dict(artist='Me'),
                              bitrate=-1)

        suff = '.mp4'

        animation.save(filename + suff, writer=writer)

        return animation, fig_anim, (ax_anim, ax_sat)


class Filter:
    def __init__(self, station_diam: float,
                 alpha: Optional[Union[float, Callable[[float], float]]] = None,
                 resist_medium: Union[float, Callable[[float], float]] = 1e9,
                 log_params: bool = False) -> None:
        """Configure a batch filter with physical resistance parameters.

        Parameters
        ----------

        station_diam : float
            Diameter of the filter's cross section [m]
        alpha : float or callable, optional
            Specific cake resistance [m/kg], or a function of pressure drop
            [Pa] returning [m/kg]. None estimates resistance from the solid.
        resist_medium : float or callable, optional
            Medium resistance [1/m], or a function of pressure drop [Pa]
            returning [1/m]. Default 1e9 [1/m] is the existing medium value.
        log_params : bool, optional
            Interpret only estimation model_params as natural logarithms of
            SI numerical values. Constructor values and callable results
            always use physical SI units, including when this is True.

        Raises
        ------
        ValueError
            If numeric alpha is nonfinite or nonpositive, or numeric medium
            resistance is nonfinite or negative. Zero medium resistance is
            accepted for constructor compatibility, but the zero-filtrate
            initial condition makes the current ODE singular at startup.
            Estimation seeds therefore require positive medium resistance.
        """
        if alpha is not None and not callable(alpha) and (not np.isfinite(alpha) or alpha <= 0):
            raise ValueError("Cake resistance alpha [m/kg] must be finite and strictly positive.")
        if not callable(resist_medium) and (not np.isfinite(resist_medium) or resist_medium < 0):
            raise ValueError("Medium resistance [1/m] must be finite and nonnegative.")
        self._Phases = None
        self.material_from_upstream = False

        self.r_medium = resist_medium
        self.station_diam = station_diam
        self.area_filt = station_diam**2 * np.pi/4  # [m^2]

        self.nomenclature()

        self.oper_mode = 'Batch'
        self.is_continuous = False

        self.alpha = alpha

        self.log_params = log_params

        self.elapsed_time = 0

        self.name_params = ['alpha', 'Rm']
        self.mask_params = [True, True]
        self.states_uo = ['mass_filtrate', 'mass_retained']

        self.deltaP = None
        self.outputs = None

    def _validate_solid_population(self) -> None:
        """Require a current distribution for population-dependent filtration.

        Raises
        ------
        ValueError
            If the size distribution is absent or inconsistent with the
            attached moments [m**n] or solid mass [kg]. A moment-mode
            crystallizer may retain its original seed distribution; choosing
            a replacement distribution from its evolved moments requires an
            explicit reconstruction model outside Filter's contract.
        """
        solid = self.Solid_1
        message = ("Filter requires a size distribution consistent with current solid "
                   "moments and mass; moment-mode crystallizers may retain a stale "
                   "seed. Supply a validated reconstruction or a distribution-mode output.")
        if solid.x_distrib is None or solid.distrib is None:
            raise ValueError(message)
        population_moments = solid.getMoments(mom_num=range(len(solid.moments)))  # [m**n]
        distribution_mass = solid.kv * population_moments[3] * solid.getDensity()  # [kg]
        population_rtol = np.sqrt(np.finfo(float).eps)  # [-], accumulated conversion roundoff allowance
        if (not np.allclose(population_moments, solid.moments, rtol=population_rtol, atol=0)
                or not np.isclose(distribution_mass, solid.mass, rtol=population_rtol, atol=0)):
            raise ValueError(message)

    @property
    def Phases(self):
        return self._Phases

    @Phases.setter
    def Phases(self, phases) -> None:
        """Attach the slurry and retain physical filtration parameters.

        Parameters
        ----------
        phases : Slurry or sequence of phase objects
            Slurry or liquid/solid phases with attached inventories [kg].

        Notes
        -----
        params retains alpha [m/kg] and medium resistance [1/m], or their
        pressure-dependent callables, until solve_unit resolves them. The
        log_params option transforms only supplied estimation parameters.

        The slurry is kept as a deep copy, ``__original_phase__``, the
        initial-holdup snapshot that ``SimulationExec.get_holdup`` reports
        per phase as raw materials, skipping phases transferred from an
        upstream unit (``transferred_from_uo``), whose source is charged
        instead. Earlier releases kept no snapshot, so a user charge was
        missing from ``GetRawMaterials`` and ``GetOPEX`` (issue #456).

        Raises
        ------
        RuntimeError
            If phases is neither a Slurry nor a phase sequence.
        ValueError
            If a retained distribution is missing or inconsistent with the
            current solid moments/mass. Supply a validated reconstruction
            or a distribution-mode crystallizer output.
        """
        if isinstance(phases, (list, tuple)):
            self._Phases = phases

            self.SlurryPhase = Slurry()
            self.SlurryPhase.Phases = list(phases)
        elif phases.__class__.__name__ == 'Slurry':
            self.SlurryPhase = phases
            self._Phases = phases.Phases
        else:
            raise RuntimeError('Please provide a list or tuple of phases '
                               'objects')
        classify_phases(self)  # Enumerate phases: Liquid_1,..., Solid_1, ...

        if self.Solid_1.mass <= 0:
            raise ValueError("Filter requires positive solid mass [kg]; "
                             "use a liquid transfer for a zero-solid feed.")
        self._validate_solid_population()
        epsilon = self.Solid_1.getPorosity(diam_filter=self.station_diam)
        dens_sol = self.Solid_1.getDensity()
        if self.alpha is None:
            self.alpha = get_alpha(self.Solid_1, sphericity=1,
                                    porosity=epsilon,
                                    rho_sol=dens_sol)

        self.params = (self.alpha, self.r_medium)  # [m/kg, 1/m] or callables

        self.states_di = {
            'mass_filtrate': {'dim': 1, 'units': 'kg', 'type': 'diff'},
            'mass_liquid': {'dim': 1, 'units': 'kg', 'type': 'diff'},
            }

        self.fstates_di = {
            'mass_cake_dry': {'dim': 1, 'units': 'kg', 'type': 'alg'},
            'mass_cake_wet': {'dim': 1, 'units': 'kg', 'type': 'alg'}

            }

        self.name_states = list(self.states_di.keys())
        self.dim_states = [a['dim'] for a in self.states_di.values()]

        self.nomenclature()

        self.__original_phase__ = copy.deepcopy(self.SlurryPhase)

    def nomenclature(self):
        self.names_states_in = ['mass', 'temp', 'mass_frac', 'total_distrib']
        self.names_states_out = self.names_states_in

    def get_inputs(self):
        self.Inlet

    def unit_model(self, time, states, sw):
        if self.oper_mode == 'Batch':
            mass_liquid = states
            material_balance = self.material_balance(time, mass_liquid,
                                                     self.deltaP)

        # print(material_balance)
        # print(time)
        # print(mass_liquid)

        return material_balance

    def material_balance(self, time, masses, dP):
        mass_filtr, mass_up = masses
        rho, visc, tens, rho_s = self.physical_props
        c_solids = self.c_solids

        alpha, resist = self.params

        cake_term = alpha * c_solids * mass_filtr / (self.area_filt * rho)**2
        filt_term = resist / (self.area_filt * rho)

        deriv = dP / visc / (cake_term + filt_term)

        dmass_dt = [deriv, -deriv]

        return dmass_dt

    def __state_event(self, time, states, switch):
        events = []
        if switch[0]:
            event_mass = self.mass_crit - states[0]
            events.append(event_mass)

        return np.array(events)

    def __handle_event(self, solver, event_info):
        state_event = event_info[0]

        if state_event:
            raise TerminateSimulation

    @property
    def param_seed(self) -> np.ndarray:
        """Return numeric resistances in the optimizer's parameter space.

        Returns
        -------
        ndarray
            Seed with shape (2,), ordered as alpha and medium resistance.
            With log_params=False, units are [m/kg] and [1/m]. With
            log_params=True, entries are natural logarithms of the SI
            numerical values [-]. Uses configured alpha and r_medium,
            independently of params from prior optimizer evaluations.

        Raises
        ------
        ValueError
            If a configured resistance is callable or nonfinite, alpha is
            nonpositive, or medium resistance is nonpositive. Positive medium
            resistance is required for the zero-filtrate ODE startup in either
            parameterization.

        Notes
        -----
        A prior solve may have resolved a callable into numeric params;
        the underlying callable still makes that resistance non-estimable.
        The rules are those of ``validate_param_seed``.
        """
        # Reject callables before converting the configured values.
        self._check_estimation_resistances(None)
        physical_params = np.array((self.alpha, self.r_medium), dtype=float)  # [m/kg, 1/m]
        self._check_estimation_resistances(physical_params)
        return np.log(physical_params) if self.log_params else physical_params

    def _check_estimation_resistances(self, physical_params: Optional[np.ndarray]) -> None:
        """Apply the Filter's estimability and seed-domain rules.

        Parameters
        ----------
        physical_params : ndarray or None
            Seed resistances in physical units, shape (2,): alpha [m/kg]
            and medium resistance [1/m]. None checks only estimability.

        Raises
        ------
        ValueError
            If a configured resistance (alpha or r_medium) is callable,
            or a seed resistance is nonfinite or nonpositive.

        Notes
        -----
        Callable resistances depend on the pressure drop and cannot be
        represented by a constant estimation parameter. Positive medium
        resistance is required for the zero-filtrate ODE startup in either
        parameterization; positive alpha is a physical requirement.
        """
        if any(callable(value) for value in (self.alpha, self.r_medium)):
            raise ValueError(
                "Callable resistances are not estimable; configure numeric "
                "alpha [m/kg] and medium resistance [1/m] before estimation.")
        if physical_params is None:
            return
        if (not np.all(np.isfinite(physical_params)) or physical_params[0] <= 0
                or physical_params[1] <= 0):
            raise ValueError(
                "Estimation seeds require finite alpha [m/kg] (strictly positive) "
                "and medium resistance [1/m] (strictly positive); positive medium "
                "resistance is required for the zero-filtrate startup in either "
                "parameterization; "
                f"received {physical_params}.")

    def validate_param_seed(self, param_seed: ArrayLike) -> None:
        """Validate an explicit estimation seed on the declared basis.

        Parameters
        ----------
        param_seed : array-like
            Real (integer or floating-point) seed with shape (2,), ordered
            as alpha and medium resistance. With log_params=False, units
            are [m/kg] and [1/m]. With log_params=True, entries are natural
            logarithms of the SI numerical values [-]. The seed is neither
            modified nor converted for the caller.

        Returns
        -------
        None

        Raises
        ------
        ValueError
            If the seed is ragged or not real numbers (for example a
            dictionary, strings, booleans or complex numbers, which are not
            coerced), does not have shape (2,), a configured resistance is
            callable, or the seed's physical resistances (the seed itself,
            or its exponential when log_params is True) are nonfinite or
            nonpositive. The last two are the rules of ``param_seed``,
            applied to a supplied seed instead of the configured
            resistances. No other exception type is raised for the seed.

        Notes
        -----
        The configured alpha and r_medium are consulted only to reject
        callable resistances; their values are not read as a seed and are
        not changed. Logarithms that overflow or underflow on
        exponentiation are rejected, as in ``solve_unit``.
        """
        message = ("Filter estimation seeds hold alpha and medium resistance "
                   "as two real numbers, shape (2,); received "
                   f"{param_seed!r}.")
        seed = _real_float_array(param_seed, message)  # [m/kg, 1/m] or [-]
        if seed.shape != (2,):
            raise ValueError(message)
        with np.errstate(over='ignore', under='ignore'):
            physical_params = np.exp(seed) if self.log_params else seed  # [m/kg, 1/m]
        self._check_estimation_resistances(physical_params)

    def reset(self) -> None:
        """Reset the batch clock while preserving physical parameters.

        Notes
        -----
        log_params affects only the estimation-parameter transform in
        solve_unit; resetting does not logarithmically transform params.
        """
        self.elapsed_time = 0  # [s]

    def solve_unit(self, runtime: Optional[float] = None,
                   time_grid: Optional[ArrayLike] = None, deltaP: float = 1e5,
                   slurry_div: float = 1, verbose: bool = True,
                   model_params: Optional[ArrayLike] = None,
                   sundials_opts: Optional[dict] = None) -> tuple:
        """Integrate a batch with pressure-resolved filtration parameters.

        Parameters
        ----------
        runtime : float, optional
            Batch duration [s]. Without model_params, an omitted duration
            integrates to cake completion. Estimation requires a bounded
            runtime or time_grid; times beyond completion hold the plateau.
        time_grid : array-like, optional
            Output times relative to this batch's start [s], shape (num_times,).
            Takes precedence over runtime; caller data is not modified. With
            model_params, return exactly these samples or raise RuntimeError
            if CVode omits any. The initial condition is returned only if requested.
        deltaP : float, optional
            Pressure drop [Pa], default 1e5 Pa (one bar).
        slurry_div : float, optional
            Number of equal feed portions [-], default one (the full batch).
        verbose : bool, optional
            Enable solver output.
        model_params : array-like, optional
            Override (alpha [m/kg], medium resistance [1/m]). When log_params
            is True, these are natural logarithms of the SI numerical values.
            Overrides take precedence over the constructor's parameters.
        sundials_opts : dict, optional
            CVode options, including relative [-] and absolute [kg] tolerances.

        Returns
        -------
        time : ndarray
            Absolute output times [s], shape (num_times,).
        states : ndarray
            Filtrate and remaining liquid masses [kg], shape (num_times, 2).

        Raises
        ------
        ValueError
            If the feed has no positive solid mass, or lacks enough liquid
            to saturate the packed cake and leave positive filtrate volume.
            These feed checks precede changes to deltaP and params. Also
            raised before any mutation if estimation supplies neither runtime
            nor time_grid, or pressure/resolved resistances/completion time
            leave their physical finite domains.
        RuntimeError
            If CVode omits requested estimation samples. Tighten rtol/atol
            in sundials_opts; output-grid coverage depends on solver tolerances.

        Notes
        -----
        Each call filters a fresh portion of the attached slurry, starting at
        elapsed_time. Callable resistances receive deltaP [Pa] and return SI
        values even when log_params is True; they are retained for later
        batches at different pressures. Only model_params supplied for
        estimation are exponentiated when log_params is True.
        The numeric tuple in params is the one used by the balance and the
        analytical completion-time calculation. Estimation integrates only
        up to completion and holds later requested samples at mass_crit [kg]
        of filtrate and the remaining cake liquid [kg]. This permits optimizer
        trials that finish before the last observation. Relative durations
        come directly from the input grid, avoiding cancellation against
        elapsed_time. No warning is emitted for the physical plateau. CVode
        can omit samples inside its final step, especially on dense grids at
        default tolerances. Estimation checks exact time coverage before
        returning; callers may need tighter rtol/atol in sundials_opts.
        Physical-parameter optimizers must constrain alpha > 0 and Rm >= 0.
        Use the existing log_params=True option for unconstrained positive
        trials; invalid physical trials raise instead of producing a plateau.
        """
        if not np.isscalar(deltaP) or not np.isfinite(deltaP) or deltaP <= 0:
            raise ValueError("Filter deltaP must be finite and strictly positive [Pa]")
        if model_params is not None and runtime is None and time_grid is None:
            raise ValueError("Filter estimation requires runtime or time_grid; "
                             "an unbounded estimation solve is not supported.")
        self._validate_solid_population()
        if self.Solid_1.mass <= 0:
            raise ValueError(
                "Filter requires positive solid mass [kg]; "
                "use a liquid transfer for a zero-solid feed.")
        epsilon = self.Solid_1.getPorosity(diam_filter=self.station_diam)  # [-]
        dens_sol = self.Solid_1.getDensity()  # [kg/m**3]

        solid_conc = self.SlurryPhase.getSolidsConcentr()
        solid_conc = max(0, solid_conc)

        # Initial state
        vol_slurry = self.SlurryPhase.vol / slurry_div
        frac_liq = self.SlurryPhase.getFractions()[0]

        vol_liq_cake = vol_slurry * solid_conc/dens_sol * epsilon/(1 - epsilon)
        vol_liq_slur = vol_slurry * frac_liq

        vol_filtrate = vol_liq_slur - vol_liq_cake  # [m**3]
        if vol_filtrate <= 0:
            raise ValueError(
                "Slurry liquid must saturate the packed cake and leave "
                "positive filtrate volume; "
                f"slurry liquid volume={vol_liq_slur} m**3, "
                f"cake liquid volume={vol_liq_cake} m**3. "
                "Add liquid or reduce solids.")

        if model_params is not None:
            with np.errstate(over='ignore', under='ignore', invalid='ignore'):
                resolved_params = (np.exp(model_params) if self.log_params
                                   else model_params)  # [m/kg, 1/m]
        else:
            resolved_params = (
                self.alpha(deltaP) if callable(self.alpha) else self.alpha,
                self.r_medium(deltaP) if callable(self.r_medium) else self.r_medium,
            )  # [m/kg, 1/m]
        resolved_params = np.asarray(resolved_params, dtype=float)  # [m/kg, 1/m]
        if (resolved_params.shape != (2,) or not np.all(np.isfinite(resolved_params))
                or resolved_params[0] <= 0 or resolved_params[1] < 0):
            raise ValueError("Filter resistances require finite positive alpha [m/kg] "
                             "and finite nonnegative medium resistance [1/m]")
        self.params = tuple(resolved_params)  # [m/kg, 1/m]
        alpha, resistance = self.params  # [m/kg], [1/m]

        self.deltaP = deltaP  # [Pa]

        self.c_solids = vol_slurry * solid_conc / vol_filtrate

        # Physical properties. dens_liq converts this liquid's own volumes
        # to masses (filtrate, holdup, cake), so it is the inventory density:
        # sum(mass_conc) for authoritative concentrations, else ideal mixing
        # as before (issue #439).
        dens_liq = self.Liquid_1.getInventoryDensity()  # [kg/m**3]
        visc_liq = self.Liquid_1.getViscosityMix()
        surf_liq = self.Liquid_1.getSurfTension()

        self.physical_props = [dens_liq, visc_liq, surf_liq, dens_sol]
        self.mass_crit = vol_filtrate * dens_liq

        # Initial values
        mass_filtr_init = 0
        mass_up_init = vol_liq_slur * dens_liq

        mass_init = [mass_filtr_init, mass_up_init]

        self.time_filt = visc_liq/self.deltaP * (
            alpha*self.c_solids/2 * (vol_filtrate/self.area_filt)**2 +
            resistance * (vol_filtrate/self.area_filt))  # [s]
        if not np.isfinite(self.time_filt) or self.time_filt <= 0:
            raise ValueError("Filter completion time must be finite and strictly positive [s]; "
                             "check pressure, resistances, feed, and viscosity")

        # Solve ODE
        problem = Explicit_Problem(self.unit_model, y0=mass_init,
                                   t0=self.elapsed_time, sw0=[True])

        # State event
        if model_params is None:
            problem.state_events = self.__state_event
            problem.handle_event = self.__handle_event

        solver = CVode(problem)

        if not verbose:
            solver.verbosity = 50

        if sundials_opts is not None:
            for name, val in sundials_opts.items():
                setattr(solver, name, val)

                if name == 'time_limit':
                    solver.report_continuously = True

        relative_grid = None  # [s], caller's batch-relative output times
        if time_grid is not None:
            relative_grid = np.asarray(time_grid, dtype=float)  # [s]
            duration = relative_grid[-1]  # [s], before adding the batch clock
            time_grid = relative_grid + self.elapsed_time  # [s], absolute output times
            final_time = time_grid[-1]  # [s]
        elif runtime is None:
            final_time = 1e10  # [s], existing event-driven integration horizon
        else:
            duration = runtime  # [s]
            final_time = runtime + self.elapsed_time  # [s]

        holds_plateau = model_params is not None and duration >= self.time_filt
        integration_grid = time_grid  # [s]
        integration_end = final_time  # [s]
        if holds_plateau:
            integration_end = self.elapsed_time + self.time_filt  # [s]
            if relative_grid is not None:
                before_completion = relative_grid < self.time_filt
                # Only requested observations before completion need integration.
                # Appending a nearby completion point can make CVode omit the
                # preceding observation; the exact plateau needs no ODE sample.
                integration_grid = time_grid[before_completion]  # [s]
                integration_end = (integration_grid[-1] if len(integration_grid)
                                   else self.elapsed_time)  # [s]

        if integration_end == self.elapsed_time:
            time = np.array([self.elapsed_time])  # [s], initial condition only
            states = np.array([mass_init])  # [kg]
        else:
            time, states = solver.simulate(integration_end, ncp_list=integration_grid)
        time = np.asarray(time, dtype=float)  # [s], consistent return type on all routes
        states = np.asarray(states, dtype=float)  # [kg]
        if model_params is not None and relative_grid is not None:
            requested_indices = np.searchsorted(time, integration_grid)
            if (np.any(requested_indices == len(time)) or
                    not np.array_equal(time[requested_indices], integration_grid)):
                raise RuntimeError(
                    "CVode did not return every requested Filter output time; "
                    "set tighter rtol/atol in sundials_opts to cover the grid.")
            # Exclude CVode's unrequested initial row, including an empty
            # pre-completion grid that will be filled entirely by the plateau.
            time = time[requested_indices]  # [s]
            states = states[requested_indices]  # [kg]
        if holds_plateau:
            plateau = np.array([self.mass_crit, mass_up_init - self.mass_crit])  # [kg, kg]
            if relative_grid is not None:
                plateau_times = time_grid[~before_completion]  # [s], preserve caller sampling
                time = np.concatenate((time, plateau_times))  # [s]
                states = np.vstack((states, np.tile(plateau, (len(plateau_times), 1))))  # [kg]
            else:
                states[-1] = plateau
                if duration > self.time_filt:
                    time = np.append(time, final_time)  # [s], bounded runtime endpoint
                    states = np.vstack((states, plateau))  # [kg]
        if model_params is not None:
            # Cap numerical overshoot while preserving total liquid inventory.
            states[:, 0] = np.minimum(states[:, 0], self.mass_crit)  # [kg]
            states[:, 1] = mass_up_init - states[:, 0]  # [kg]

        self.retrieve_results(time, states, dens_liq, dens_sol, epsilon,
                              mass_solids=self.Solid_1.mass / slurry_div)

        return time, states

    def retrieve_results(self, time: ArrayLike, states: np.ndarray,
                         dens_liq: float, dens_sol: float,
                         epsilon: float, mass_solids: float) -> None:
        """Store filtrate histories and the recovered cake inventory.

        Parameters
        ----------
        time : array-like
            Absolute output times [s], shape (num_times,).
        states : ndarray
            Filtrate and remaining liquid masses [kg], shape (num_times, 2).
        dens_liq, dens_sol : float
            Liquid inventory density (``LiquidPhase.getInventoryDensity``)
            and solid mixture density [kg/m**3].
        epsilon : float
            Packed-cake porosity [-].
        mass_solids : float
            Solid inventory in this feed portion [kg]. Recovery is the
            filtrate fraction of mass_crit, capped at one.

        Notes
        -----
        Scale the feed's total particle population [#/um] by the recovered
        solid mass fraction. This preserves particle sizes while reconciling
        attached mass and distribution for divided or incomplete batches.
        The attached liquid is the remaining batch liquid; incomplete
        filtration may still leave liquid above the cake. Recovered dry mass
        is capped at the attached solid inventory, so solver-tolerance
        overshoot cannot make the recovered population fraction exceed one.
        The outlet cake's external grid stores cell centers [m] over the
        recovered cake height, computed with the filter cross-sectional area.
        """
        self.timeProf = np.array(time)
        self.massProf = states

        dp = unpack_states(states, self.dim_states, self.name_states)
        dp['time'] = np.asarray(time)

        portion_recovery = np.minimum(states[:, 0] / self.mass_crit, 1.)  # [-]
        cake_dry = mass_solids * portion_recovery  # [kg], exact inventory on the plateau
        cake_wet = cake_dry * (1 + epsilon/(1 - epsilon) * dens_liq/dens_sol)

        dp['mass_cake_dry'] = cake_dry
        dp['mass_cake_wet'] = cake_wet

        self.result = DynamicResult(self.states_di, self.fstates_di, **dp)

        solid_cake = copy.deepcopy(self.Solid_1)
        recovered_fraction = cake_dry[-1] / self.Solid_1.mass  # [-]
        cake_distribution = self.Solid_1.distrib * recovered_fraction  # [#/um]
        solid_cake.updatePhase(mass=cake_dry[-1], distrib=cake_distribution)

        liquid_cake = copy.deepcopy(self.Liquid_1)
        # Deferred outlet/inventory work: the filtrate outlet is not constructed;
        # incomplete filtration can leave liquid above the cake.
        liquid_cake.updatePhase(mass=self.massProf[-1, 1])

        self.Outlet = Cake()
        self.Outlet.Phases = (liquid_cake, solid_cake)
        cake_height = self.Outlet.cake_vol / self.area_filt  # [m]
        self.Outlet.cake_height = cake_height  # [m], source domain
        num_cells = len(self.Outlet.z_external)
        self.Outlet.z_external = (
            (np.arange(num_cells) + 0.5) * cake_height / num_cells)  # [m], cell centers

        self.outputs = np.concatenate(([states[-1, 1], self.Liquid_1.temp],
                                       self.Liquid_1.mass_frac,
                                       solid_cake.distrib))  # [kg], [K], [-], [#/um]

        self.outputs = np.atleast_2d(self.outputs)

        self.elapsed_time = time[-1]  # [s], absolute batch endpoint

    def flatten_states(self):
        pass

    def paramest_wrapper(self, params: ArrayLike, time_vals: ArrayLike,
                         modify_phase=None, modify_controls=None,
                         run_args: dict = {}) -> np.ndarray:
        """Evaluate filtrate masses using estimation-space parameters.

        Parameters
        ----------
        params : array-like
            Optimizer vector (alpha, medium resistance), shape (2,).
            With log_params=False, units are [m/kg] and [1/m]; otherwise
            supply natural logarithms of the SI numerical values [-].
            param_seed provides this representation from configured resistances.
        time_vals : array-like
            Requested output times relative to batch start [s], shape
            (num_times,). No unrequested initial-condition row is returned.
        modify_phase, modify_controls : dict, optional
            Only None or empty mappings are supported; non-empty modifiers
            are rejected because this wrapper does not apply them.
        run_args : dict, optional
            Additional solve_unit options. May override a resolved deltaP
            [Pa] and default verbose=False, or supply slurry_div [-] and
            sundials_opts. time_grid and model_params are supplied by this
            wrapper. The mapping is not modified. An unresolved or explicitly
            None deltaP is omitted, selecting the solve_unit default (1e5 Pa).

        Returns
        -------
        ndarray
            Filtrate mass history [kg], shape (num_times,).

        Raises
        ------
        ValueError
            If modify_phase or modify_controls is non-empty.
        RuntimeError
            If CVode omits a requested time. Supply tighter rtol/atol via
            run_args['sundials_opts'] (wrapper_kwargs['sundials_opts'] in SimExec).

        Notes
        -----
        Each evaluation resets the batch clock. solve_unit transforms the
        optimizer vector into physical resistances exactly once. Exact
        output-grid coverage depends on CVode tolerances and is verified
        before residual calculation; omitted samples raise an actionable error.
        """
        for name, modifier in (('modify_phase', modify_phase),
                               ('modify_controls', modify_controls)):
            if modifier:
                raise ValueError(
                    f"{name} is not supported by Filter.paramest_wrapper; "
                    "configure the Filter phases directly and pass solve options "
                    "through wrapper_kwargs/run_args instead.")
        self.reset()
        solve_options = {'verbose': False}
        if self.deltaP is not None:
            solve_options['deltaP'] = self.deltaP  # [Pa], previously resolved pressure
        solve_options.update(run_args)
        if solve_options.get('deltaP') is None:
            solve_options.pop('deltaP', None)
        _, states = self.solve_unit(time_grid=time_vals, model_params=params,
                                    **solve_options)
        return states[:, 0]

    def plot_profiles(self, time_div=1, black_white=False, **fig_kwargs):
        """

        Parameters
        ----------

        fig_size : tuple (optional, default = None)
            Size of the figure to be populated.
        time_div : float (optional, default = 1)
            The float value used to scale time value in
            plotting by dividing the simulated time.
        black_white : bool (optional, default = False)
            Boolean value indicating whether the figure
            is presented in black and white style.

        """

        mass_filtr, mass_up = self.massProf.T
        time_plot = self.timeProf / time_div

        fig, ax = plt.subplots(1, 2, **fig_kwargs, sharex=True)

        # Liquid mass
        if black_white:
            ax[0].plot(time_plot, mass_filtr, time_plot, mass_up, '--',
                       color='k')
            ax[1].plot(time_plot, self.cake_dry, time_plot, self.cake_wet,
                       '--', color='k')
        else:
            ax[0].plot(time_plot, mass_filtr, time_plot, mass_up, '--')
            ax[1].plot(time_plot, self.result.mass_cake_dry,
                       time_plot, self.result.mass_cake_wet,
                       '--')

        ax[0].set_ylabel('mass liquid (kg)')
        ax[0].legend(('filtrate', 'hold-up'))

        # Cake
        ax[1].set_ylabel('mass cake (kg)')
        ax[1].legend(('dry cake', 'wet cake'), loc='best')

        for axis in ax:
            axis.spines['top'].set_visible(False)
            axis.spines['right'].set_visible(False)

            axis.xaxis.set_minor_locator(AutoMinorLocator(2))
            axis.yaxis.set_minor_locator(AutoMinorLocator(2))

        if time_div == 1:
            ax[1].set_xlabel('time (s)')

        return fig, ax


def _exp_erfc(exponent: ArrayLike, argument: ArrayLike) -> np.ndarray:
    """Evaluate exp(exponent)*erfc(argument) without spurious overflow.

    Parameters
    ----------
    exponent, argument : array-like
        Dimensionless exponent and erfc argument [-], broadcastable together.

    Returns
    -------
    ndarray
        Product [-], with the broadcast shape of the inputs.

    Notes
    -----
    For b >= 0, use erfcx(b)*exp(a-b**2), since
    erfcx(b) = exp(b**2)*erfc(b). For b < 0, use the complementary
    identity erfc(b) = 2-erfc(-b), keeping its erfc argument nonnegative.
    This also avoids evaluating erfcx at negative arguments. The two washing
    callers have b >= 0 and a-b**2 <= 0, so no residual exponential overflow
    occurs there; the negative branch is retained only for generality.
    Underflow in vanishing exponential tails is allowed to yield zero or
    subnormal values; overflow of the product itself remains an error when
    enabled by the caller. These are algebraic identities, not fitted limits.
    """
    exponent, argument = np.broadcast_arrays(
        np.asarray(exponent, dtype=float), np.asarray(argument, dtype=float))  # [-]
    product = np.empty(exponent.shape)  # [-]
    nonnegative = argument >= 0
    negative = ~nonnegative
    with np.errstate(under='ignore'):
        product[nonnegative] = erfcx(argument[nonnegative]) * np.exp(
            exponent[nonnegative] - argument[nonnegative]**2)
        product[negative] = np.exp(exponent[negative]) * (2 - erfc(-argument[negative]))
    return product


class DisplacementWashing:
    def __init__(self, solvent_idx, num_nodes, diam_unit=None,
                 resist_medium=1e9, k_ads=0):

        """

        Parameters
        ----------

        solvent_idx : int
            Integer value indicating the index of the compounds
            used as solvent. Index correpond to the coumpounds
            order in the physical properties .json file.
        number_nodes : float
            Number of apatial discretization of the cake along the axial
            coordinate.
        diam_unit : float (optional, default=0.01)
            Diameter of the dryer's cross section [m]
        resist_medium : float (optional, default=2.22e9)
            Mesh resistance of filter in dryer. [m**-1]
        k_ads : float (optional, default = 0)
            Equilibirum coefficient between main flow concentration
            and overall partical concentration.Used to calculate adsoprtion
            factor.The default value '0' means no adsorption occurs on the solid phase.
            (Lapidus and Amundson, 1952)

        """
        self.max_exp = np.log(np.finfo('d').max)
        self.satur = 1  # [-], fixed filled-pore assumption of displacement washing
        self.num_nodes = num_nodes

        self.solvent_idx = solvent_idx
        self.k_ads = k_ads
        self.cross_area = np.pi / 4 * diam_unit**2
        self.diam_unit = diam_unit

        self.resist_medium = resist_medium

        self._Phases = None
        self._Inlet = None

        self.oper_mode = 'Batch'
        self.is_continuous = False

        self.nomenclature()

        self.outputs = None

    @property
    def Phases(self):
        return self._Phases

    @Phases.setter
    def Phases(self, phases: Union[Cake, list, tuple]) -> None:
        """Attach an upstream cake or construct a saturated washing cake.

        Parameters
        ----------
        phases : Cake or list or tuple
            Upstream cake with coordinates [m], or liquid and solid phases.
            Newly constructed cakes use the washing output grid [m].

        Raises
        ------
        RuntimeError
            If the input is neither a cake nor a phase list or tuple.

        Notes
        -----
        Existing cake coordinates are retained for interpolation; phase-list
        construction places the uniform initial fields on the output grid.
        """
        if isinstance(phases, (list, tuple)):
            self._Phases = phases

            self.CakePhase = Cake(num_discr=self.num_nodes)
            self.CakePhase.Phases = list(phases)
        elif phases.__class__.__name__ == 'Cake':
            self.CakePhase = phases
            self._Phases = phases.Phases
        else:
            raise RuntimeError('Please provide a list or tuple of phases '
                               'objects')

        classify_phases(self)  # Enumerate phases: Liquid_1,..., Solid_1, ...

        if isinstance(phases, (list, tuple)):
            cake_height = self.CakePhase.cake_vol / self.cross_area  # [m]
            self.CakePhase.cake_height = cake_height  # [m], source domain
            self.CakePhase.z_external = np.linspace(
                0, cake_height, self.num_nodes)  # [m], washing output coordinates

        self.__original_phase__ = copy.deepcopy(self.Liquid_1.__dict__)

        self.name_species = self.Liquid_1.name_species

        self.states_di = {
            'mass_conc' : {'index': self.name_species,
                         'dim':len(self.name_species), 'units': 'kg/m**3', 'type':'algebraic'}} # Order of the states matters

        self.fstates_di = {
            'mean_mass_conc' : {'index': self.name_species,
                     'dim': len(self.name_species), 'units': 'kg/m**3', 'type': 'alg'},
            'washing_time' : {#'index': index_z,
                              'dim':1, 'units': 's', 'type': 'alg'}}

        self.name_states = list(self.states_di.keys())
        self.dim_states = [a['dim'] for a in self.states_di.values()]

        self.nomenclature()
    @property
    def Inlet(self):
        return self._Inlet

    @Inlet.setter
    def Inlet(self, inlet):
        self._Inlet = inlet

    def get_diffusivity(self, vel: float, diff_pure: np.ndarray,
                        cake_height: Optional[float] = None) -> np.ndarray:
        """Evaluate axial dispersion from the volume-weighted Peclet number.

        Parameters
        ----------
        vel : float
            Superficial liquid velocity [m/s].
        diff_pure : ndarray
            Molecular diffusivity for each species [m**2/s].
        cake_height : float, optional
            Test hook overriding cake height [m] to isolate correlation
            branches. Production calls derive thickness from attached cake
            volume divided by the unit cross-sectional area.

        Returns
        -------
        ndarray
            Effective axial diffusivity by species [m**2/s].

        Raises
        ------
        ValueError
            If the particle population has no positive volume to normalize.

        Notes
        -----
        Destro's thesis (2021), section 4.3.5, Eq. 4.27 averages
        bin Peclet numbers ``vel * particle_size / diff_pure`` [-] with
        particle size in metres [m]. Eq. 4.26 is then applied ONCE to that
        average for each species; averaging bin diffusivities would change
        the nonlinear correlation. The corresponding article is Destro
        et al. (2021), doi:10.1016/j.ces.2021.116803, also cited by
        get_alpha and get_sat_inf.

        As in those helpers, midpoint bin volumes approximate
        ``integral(kv * L**3 * n(L) dL)``. Normalization cancels a common
        population scale and the scalar shape factor kv [-], so kv is omitted
        from the proportional-volume weights as in get_sat_inf. The stored
        size grid [um] is converted to particle sizes [m]; bin counts use
        the matching distribution [#/um] and bin widths [um].

        Eq. 4.26 attributes the dimensionless constants 1/sqrt(2), 55.5,
        0.96 and 1.75 to Wakeman and Tarleton (2005). Re*Sc <= 1 uses
        1/sqrt(2), retaining the existing equality convention. For Re*Sc > 1,
        add 55.5*(Re*Sc)**0.96 for cake heights at or below 0.10 m and
        1.75*Re*Sc above 0.10 m. The 10 cm threshold is the source's stated
        limit; assigning exact height equality to the thin-cake branch closes
        the source's unspecified equality case.

        References
        ----------
        Destro, F. (2021). Digitalizing pharmaceutical development and
        manufacturing: advanced mathematical modeling for operation design,
        process monitoring and process control. Ph.D. thesis, University
        of Padova, section 4.3.5, Eqs. 4.26-4.27.
        https://www.research.unipd.it/retrieve/e14fb26f-d5f2-3de1-e053-1705fe0ac030/Dissertation_Destro.pdf
        """
        distr = self.Solid_1.distrib  # [#/um], total population density
        size = self.Solid_1.x_distrib  # [um]
        micrometre_to_metre = 1e-6  # [m/um], exact SI prefix conversion
        bin_sizes = (size[:-1] + size[1:]) / 2 * micrometre_to_metre  # [m]
        bin_counts = (distr[:-1] + distr[1:]) / 2 * np.diff(size)  # [-], particle counts
        bin_volumes = bin_sizes**3 * bin_counts  # [m**3], proportional volume; kv cancels
        total_bin_volume = bin_volumes.sum()  # [m**3], same proportional basis
        if total_bin_volume <= 0:
            raise ValueError("Washing diffusivity requires a nonzero particle "
                             "population with positive particle volume.")
        volume_fractions = bin_volumes / total_bin_volume  # [-]
        bin_peclet = vel * bin_sizes[:, np.newaxis] / diff_pure  # [-], bin/species
        re_sc = np.sum(volume_fractions[:, np.newaxis] * bin_peclet, axis=0)  # [-]
        diff_ratio = np.ones_like(re_sc) * 1/np.sqrt(2)  # [-], Eq. 4.26
        if cake_height is None:
            cake_height = self.CakePhase.cake_vol / self.cross_area  # [m]
        thin_cake_limit = 0.10  # [m], Destro thesis Eq. 4.26: 10 cm

        for i in range(len(re_sc)):
            if re_sc[i] > 1:
                if cake_height > thin_cake_limit:
                    diff_ratio[i] += 1.75 * re_sc[i]  # [-], thick-cake branch, Eq. 4.26
                else:
                    diff_ratio[i] += 55.5 * re_sc[i]**0.96

        diff_eff = diff_ratio * diff_pure  # [m**2/s]

        return diff_eff

    def nomenclature(self):
        self.names_states_in = ['mass_conc', 'temp',
                                'mass_frac', 'total_distrib']  #from filter states_out
        self.names_states_out = self.names_states_in

    def get_inputs(self, time):
        pass

    def material_balance(self, z_pos: ArrayLike, time: ArrayLike, vel: float,
                         diff: np.ndarray, lambd: float) -> np.ndarray:
        """Evaluate the transient analytical washing profile.

        Parameters
        ----------
        z_pos : array-like
            Axial positions [m], shape (num_nodes,).
        time : array-like
            Positive washing times [s], shape (num_times,).
        vel : float
            Superficial liquid velocity [m/s].
        diff : ndarray
            Effective axial diffusivities [m**2/s], shape (num_evaluated,):
            one entry per evaluated species, the present species from
            ``solve_unit`` (issue #425).
        lambd : float
            Adsorption correction [-].

        Returns
        -------
        ndarray
            Normalized concentration [-], shape (num_nodes, num_times,
            num_evaluated), in the order of ``diff``, with one representing
            the initial liquid. ``solve_unit`` scatters it back to
            num_species columns, with absent species exactly zero.

        Notes
        -----
        The Lapidus-Amundson exponential-erfc product is evaluated by
        _exp_erfc to avoid overflow followed by multiplication by zero.
        """
        arg_one = 0.5 * np.sqrt(lambd*vel**2*np.einsum('i,j->ij', time,
                                                       1/diff))  # [-], time/species
        arg_two = 0.5 * np.sqrt(1/lambd) * np.einsum(
            'i,j,k->ijk', z_pos, 1/np.sqrt(time), 1/np.sqrt(diff))  # [-], position/time/species
        arg_exp = vel * np.einsum('i,j->ij', z_pos, 1/diff)  # [-], position/species

        first = erfc(arg_one - arg_two)  # [-]
        second = _exp_erfc(arg_exp[:, None, :], arg_one + arg_two)  # [-]
        with np.errstate(under='ignore'):  # vanishing profile tails
            conc_star = 0.5 * (first - second)  # [-]

        return conc_star

    def material_bce(self, z_pos: ArrayLike, wash_ratio: float, vel: float,
                     l_total: float, diff: np.ndarray, lambd: float) -> np.ndarray:
        """Evaluate the analytical profile at a specified washing ratio.

        Parameters
        ----------
        z_pos : array-like
            Axial positions [m], shape (num_nodes,).
        wash_ratio : float
            Displacement distance divided by cake height [-], positive.
        vel : float
            Superficial liquid velocity [m/s].
        l_total : float
            Cake height [m].
        diff : ndarray
            Effective axial diffusivities [m**2/s], shape (num_evaluated,):
            one entry per evaluated species, the present species from
            ``solve_unit`` (issue #425).
        lambd : float
            Adsorption correction [-].

        Returns
        -------
        ndarray
            Normalized concentration [-], shape (num_nodes, num_evaluated),
            in the order of ``diff``, with one representing the initial
            liquid. ``solve_unit`` scatters it back to num_species columns,
            with absent species exactly zero.

        Notes
        -----
        This is the Lapidus-Amundson solution at time wash_ratio*l_total/vel
        [s]. _exp_erfc evaluates its exponential-erfc product without the
        overflowing intermediate exponential.
        """
        root = np.sqrt(vel*l_total / diff)  # [-]
        z_adim = np.asarray(z_pos) / l_total  # [-]
        lambd_wash = lambd * wash_ratio  # [-]
        arg_one = (z_adim - lambd_wash)/2/np.sqrt(lambd_wash)  # [-]
        arg_two = (z_adim + lambd_wash)/2/np.sqrt(lambd_wash)  # [-]
        arg_exp = vel * np.outer(z_pos, 1/diff)  # [-]

        with np.errstate(under='ignore'):  # vanishing profile tails
            conc_star = 1 - 0.5 * (
                erfc(np.outer(arg_one, root)) +
                _exp_erfc(arg_exp, np.outer(arg_two, root))
                )  # [-]

        return conc_star

    def solve_unit(self, deltaP: float, wash_ratio: float = 1,
                   time_vals: Optional[ArrayLike] = None,
                   dynamic: bool = True, verbose: bool = True) -> tuple:
        """Calculate a displacement-washing profile on the cake's axial grid.

        Parameters
        ----------
        deltaP : float
            Pressure drop through cake and medium [Pa].
        wash_ratio : float, optional
            Displacement distance divided by cake height [-], default one.
        time_vals : array-like, optional
            Dynamic output times [s]; defaults to the full washing interval.
        dynamic : bool, optional
            If True, store the time series. If False, evaluate the final
            analytical profile and store it with one time at washing completion.
        verbose : bool, optional
            Reserved output option; currently unused.

        Returns
        -------
        tuple of ndarray
            Final concentration [kg/m**3] and normalized final concentration
            [-], both with shape (num_nodes, num_species), followed by retained
            and effluent bulk concentrations [kg/m**3], both with shape
            (num_species,).

        Raises
        ------
        RuntimeError
            If the requested final time exceeds the total washing time.
        ValueError
            If time_vals is supplied with dynamic=False, which computes only
            the profile at the washing-completion time.
        MissingPropertyError
            A subclass of ``AttributeError`` and ``ValueError``. If a
            present species (see Notes) has no ``diffusivity`` with respect
            to the solvent, or the solvent has no ``rho_liq``.

        Notes
        -----
        Stored concProf has axes (position [m], time [s], species), with
        concentration values [kg/m**3]. Static output has a singleton time axis.
        Vanishing tails may underflow to zero or subnormal values during
        profile assembly; other floating-point errors retain caller settings.
        The initial spatial concentration comes from Cake.mass_concentr when
        available, otherwise the attached liquid. Bounded linear interpolation
        holds endpoints; nonconstant fields warn outside the source cake domain.
        This remap is not conservative. Subsequent deliquoring publishes its
        initial inventory adjustment separately from physical liquid removal.
        The dimensionless analytical solution is exact for a uniform initial
        field and is applied node-wise otherwise. Retained concentration is
        the trapezoidal height average of the reconstructed concentration;
        the effluent balance uses the same average of the initial field for
        the initial pore inventory. For uniform c_zero, this reduces exactly
        to (c_zero - c_inlet) * integral(conc_star dz) / cake_height + c_inlet;
        its initial height average is c_zero, recovering the previous effluent
        expression as well. Wash volume is wash_ratio * cake volume [m**3],
        while initial/final pore volumes include porosity and saturation.
        The attached Cake owns the packing porosity, cake volume, and specific
        resistance. Use that same porosity for adsorption, Darcy flow, and
        effluent and retained inventories. The washing diameter sets area and
        height without repacking the attached cake.

        Species presence (issue #425): a species is present if its initial
        concentration is nonzero at some node of the remapped field, or if
        it is the solvent, which the wash liquid supplies as the pure
        solvent at its density ``rho_liq`` [kg/m**3]. An absent species has
        no initial or inlet concentration, so its profile is exactly zero
        whatever its dispersion: the analytical solution is evaluated for
        the present species only, an absent species needs no
        ``diffusivity`` and is returned at exactly zero, also in the
        normalized profile, whose ratio (c - c_in) / (c_0 - c_in) is
        undefined for it. Earlier releases required the diffusivity of
        every species and returned a data-dependent normalized profile for
        an absent one.
        """
        if not dynamic and time_vals is not None:
            raise ValueError("time_vals cannot be supplied with dynamic=False; "
                             "static washing returns the completion profile.")
        # ---------- Initial field and species presence (issue #425)
        num_species = self.Liquid_1.num_species  # [-]
        cake_height = self.CakePhase.cake_vol / self.cross_area  # [m]
        z_vals = np.linspace(0, cake_height, self.num_nodes)  # [m], axial node positions
        _, c_zero = _remap_cake_fields(
            self.CakePhase, z_vals, num_species)  # [-], [kg/m**3]
        wash_species = np.zeros(num_species)  # [-], 1 for the wash solvent
        wash_species[self.solvent_idx] = 1.0
        presence = SpeciesPresence(num_species)
        present = presence.record(c_zero, wash_species)  # [-], bool per species

        # ---------- Physical properties
        # Liquid
        visc_liq_per_node = self.Liquid_1.getViscosity()
        visc_liq = np.mean(visc_liq_per_node)
        diff_pure = self.Liquid_1.getDiffusivityPure(
            wrt=self.solvent_idx,
            weights=present.astype(float))  # [m**2/s], 0.0 if absent
        epsilon = self.CakePhase.porosity  # [-], same packing as cake volume and resistance
        lambd_ads = 1 / (1 - self.k_ads + self.k_ads/epsilon)

        # Solid
        dens_sol = self.Solid_1.getDensity()
        alpha = self.CakePhase.alpha

        # Cake
        vel_liq = deltaP / visc_liq / (alpha * dens_sol * cake_height *
                                       (1 - epsilon) + self.resist_medium)
        diff = self.get_diffusivity(vel_liq, diff_pure[present])  # [m**2/s], present species

        c_inlet = np.zeros(num_species)  # [kg/m**3]
        c_inlet[self.solvent_idx] = self.Liquid_1.getDensityPure(
            weights=wash_species)[0][self.solvent_idx]  # [kg/m**3], pure wash solvent

        # ---------- Solve
        time_total = wash_ratio * cake_height / vel_liq

        if time_vals is None:
            time_vals = np.linspace(eps, time_total)
        elif time_vals[-1] > time_total:
            raise RuntimeError('Final time higher than total time')

        self.num_z = len(z_vals)
        self.num_t = len(time_vals)

        if dynamic:
            conc_adim_present = self.material_balance(
                z_vals, time_vals, vel_liq, diff, lambd_ads)  # [-]
        else:
            conc_adim_present = self.material_bce(
                z_vals, wash_ratio, vel_liq, cake_height, diff,
                lambd_ads)  # [-]

        # Absent species keep their zero normalized profile.
        conc_adim = np.zeros(conc_adim_present.shape[:-1]
                             + (num_species,))  # [-]
        conc_adim[..., present] = conc_adim_present
        conc_star = conc_adim[:, -1] if dynamic else conc_adim  # [-]

        with np.errstate(under='ignore'):  # assembly may round vanishing tails to zero
            conc = conc_star * (c_zero - c_inlet) + c_inlet
            if dynamic:
                conc_all = (conc_adim * (c_zero - c_inlet)[:, None, :]
                            + c_inlet)  # [kg/m**3], position/time/species
            else:
                conc_all = conc[:, None, :]  # [kg/m**3], final profile with one time
                time_vals = np.array([time_total])  # [s], actual static output time
                self.num_t = 1

            # Average final concentration and material balance
            c_cake = trapezoidal_rule(z_vals, conc) / cake_height  # [kg/m**3]
            c_initial_mean = trapezoidal_rule(z_vals, c_zero) / cake_height  # [kg/m**3]

            sat_zero = self.satur

            c_effl = (epsilon/wash_ratio * (sat_zero * c_initial_mean - c_cake) + c_inlet) / \
                (1 + epsilon/wash_ratio * (sat_zero - 1))  # [kg/m**3]

        self.retrieve_results(z_vals, time_vals, conc_all)
        self.cake_height = cake_height
        self.conc_cake = c_cake
        self.conc_effl = c_effl

        return conc, conc_star, c_cake, c_effl

    def retrieve_results(self, z_coord: np.ndarray, time_coord: np.ndarray,
                         conc: np.ndarray) -> None:
        """Store washing concentrations and saturated cake coordinates.

        Parameters
        ----------
        z_coord : numpy.ndarray
            Axial coordinates [m], shape (num_nodes,).
        time_coord : numpy.ndarray
            Output times [s], shape (num_times,).
        conc : numpy.ndarray
            Liquid mass concentrations [kg/m**3], shape
            (num_nodes, num_times, num_species).

        Raises
        ------
        ValueError
            If the retained liquid inventory is nonfinite or nonpositive [kg].

        Notes
        -----
        The displacement-washing solution assumes saturated pores
        (``self.satur = 1`` [-]). Store that saturation on the same output
        grid as the concentration field, including when the inlet cake used
        a different grid. This represents the model's filled-pore state.
        Warn if inlet saturation is below one by more than 1e-9 [-], a
        numerical roundoff allowance, since re-saturation supplies liquid
        outside the deliquoring model's inventory accounting.
        Attached liquid mass [kg] and one-dimensional bulk fractions [-] use
        this washing grid's pore inventory; a liquid whose concentrations are
        authoritative (``LiquidPhase.concentration_basis``, issues #439 and
        #463) is handed back instead as the pore volume
        porosity * cake_vol * sum(cell_widths * satur) [m**3] with the mean
        mass concentrations [kg/m**3], so its volume equals the pores'.
        Cell faces lie halfway between
        nodes, with exterior faces at 0 and cake_height [m]; endpoint nodes
        therefore have half-width control volumes. The spatial field remains
        on Cake.mass_concentr [kg/m**3]. No conservation is assumed during
        spatial remapping; deliquoring carries its initial adjustment explicitly.
        ``result.mass_conc`` maps liquid species names to independent arrays
        [kg/m**3] with shape (num_times, num_nodes), including a singleton
        time axis for static output.
        """
        dp = {'mass_conc': {
            name: conc[:, :, column].T.copy()
            for column, name in enumerate(self.name_species)
        }}  # [kg/m**3], time rows and node columns in liquid species order

        self.zProf = z_coord
        self.timeProf = time_coord
        self.concProf = conc

        dp['time'] = np.asarray(self.timeProf)
        dp['z'] = self.zProf

        self.result = DynamicResult(self.states_di, self.fstates_di, **dp)

        if conc.ndim == 3:
            concPerVolElem = []
            for ind in range(self.num_z):
                concPerVolElem.append(conc[ind].copy())

            concPerSpecies = []
            for ind in range(self.num_t):
                concPerSpecies.append(conc[:, ind].copy())

            self.concPerVolElem = concPerVolElem
            self.concPerSpecies = concPerSpecies

        saturation_tolerance = 1e-9  # [-], roundoff allowance at the filled-pore limit
        if np.any(np.asarray(self.CakePhase.saturation) < 1 - saturation_tolerance):
            warnings.warn("Displacement washing assumes saturated pores; re-saturating "
                          "the inlet cake to saturation one.", UserWarning, stacklevel=2)
        self.CakePhase.mass_concentr = self.concPerSpecies[-1].copy()  # [kg/m**3]
        self.CakePhase.z_external = self.zProf  # [m]
        self.CakePhase.saturation = np.full_like(
            self.zProf, self.satur, dtype=float)  # [-], saturated washing model

        last_state = self.concPerSpecies[-1]  # [kg/m**3]
        cake_height = self.CakePhase.cake_vol / self.cross_area  # [m]
        self.CakePhase.cake_height = cake_height  # [m], source domain
        cell_edges = np.concatenate(([0.], (z_coord[:-1] + z_coord[1:]) / 2,
                                     [cake_height]))  # [m], half cells at endpoints
        cell_widths = np.diff(cell_edges) / cake_height  # [-]
        species_mass = (self.CakePhase.porosity * self.CakePhase.cake_vol
                        * (cell_widths * self.satur) @ last_state)  # [kg]
        liquid_mass = float(species_mass.sum())  # [kg]
        if not np.isfinite(liquid_mass) or liquid_mass <= 0:
            raise ValueError("DisplacementWashing requires a finite, positive retained "
                             "liquid inventory [kg]")
        if self.Liquid_1.concentration_basis:
            # Authoritative concentrations (issue #463): the pore liquid's
            # own volume and mean concentrations.
            pore_volume = (self.CakePhase.porosity * self.CakePhase.cake_vol
                           * float(np.sum(cell_widths * self.satur)))  # [m**3]
            self.Liquid_1.updatePhase(mass_conc=species_mass / pore_volume,
                                      vol=pore_volume)  # [kg/m**3], [m**3]
        else:
            self.Liquid_1.updatePhase(mass=liquid_mass,
                                      mass_frac=species_mass / liquid_mass)

        liquid_out = copy.deepcopy(self.Liquid_1)
        solid_out = copy.deepcopy(self.Solid_1)

        self.Outlet = self.CakePhase
        self.Outlet.Phases = (liquid_out, solid_out)
        if conc.ndim == 3:
            self.outputs = concPerVolElem[-1]

    def flatten_states(self):
        pass

    def plot_profiles(self, fig_size=None, z_val=None, time=None,
                      pick_idx=None):

        """

        Parameters
        ----------

        fig_size : tuple (optional, default = None)
            Size of the figure to be populated.
        z_val : int (optional, default=None)
            Integer value indicating the axial position of cake coordniate
            at which calculated washing outputs to be plotted.
        time : int (optional, default=None)
            Integer value indicating the time on which calculated washing
            outputs to be plotted.
        pick_idx : tuple of lists (optional, default=None)
            List of index of components to include in plotting.
            Length of tuple is 2. Index 0 and 1 corresponds to index of compounds
            in liquid phase and gas phase respectively.
            If None, all the existing components are plotted

        """

        fig, ax = plt.subplots(figsize=fig_size)

        if pick_idx is None:
            pick_idx = np.arange(self.Liquid_1.num_species)
        else:
            pick_idx = list(pick_idx)

        if self.concProf.ndim == 2:
            t_idx = np.argmin(abs(self.timeProf - time))
            ax.plot(washer.z_grid, self.concProf)
            ax.set_xlabel('$z$ (m)')
            ax.text(1, 1.04, '$t = %.0f$ s' % self.timeProf[t_idx],
                    ha='right', transform=ax.transAxes)
        else:
            if z_val is not None:
                z_idx = np.argmin(abs(self.zProf - z_val))

                ax.plot(self.t_grid, self.concPerVolElem[z_idx])
                ax.set_xlabel('time (s)')
                ax.text(1, 1.04, '$z = %.2e$ m' % self.zProf[z_idx],
                        ha='right', transform=ax.transAxes)

            if time is not None:
                t_idx = np.argmin(abs(self.timeProf - time))
                conc_plot = self.concPerSpecies[t_idx][:, pick_idx]

                ax.plot(self.zProf, conc_plot)
                ax.set_xlabel('$z$ (m)')
                ax.text(1, 1.04, '$t = %.0f$ s' % self.timeProf[t_idx],
                        ha='right', transform=ax.transAxes)

        ax.set_ylabel('$C_i$ $(\mathregular{kg \ m^{-3}})$')

        for ind in pick_idx:
            ax.legend(self.Liquid_1.name_species[ind], loc='best')

        ax.xaxis.set_minor_locator(AutoMinorLocator(2))
        ax.yaxis.set_minor_locator(AutoMinorLocator(2))

        return fig, ax


if __name__ == '__main__':
    plt.style.use(
        '../../../publications/2021_CACE/source/cace_palatino.mplstyle')

    case = 1
    washer = DisplacementWashing()
    wratio = 0.2

    if case == 1:

        concentr, cstar, conc_cake, conc_receiver = washer.solve_unit(
            1.01325e5, wash_ratio=wratio, dynamic=False)

        figw, axw = washer.plot_profiles(fig_size=(4, 2.8), time=100)
                                         # z_val=0.05)

        axw.text(0, 1.1, '$C_{0, A} = C_{0, B} = 2$,   '
                 '$W = %.1f$, $C_{in, A} = C_{in, B} = 0$' % wratio,
                 transform=axw.transAxes)

    elif case == 2:  # Based on Lapidus and
        length = 0.05  # m
        vel = 0.001  # m/s
        diff = np.array([1e-5, 1e-5]) * 1e-4**0  # m**2/s
        time_total = wratio*length / vel

        length = 50
        vel = 400
        diff = vel / np.array([1, 2, 10, 100])  # m**2/s
        time_total = 2400 / vel
        times = np.linspace(1e-6, time_total, 100)

        z_vals = np.linspace(0, length, 50)

        cstar = washer.material_balance(z_vals, times, vel, diff)
        c_zero = 2
        c_in = 0

        conc_real = cstar * (c_zero - c_in) + c_in

        figw, axw = plt.subplots(1, 2, figsize=(6, 2))

        volume = vel * times * 1
        axw[0].plot(volume, cstar[-1, :, :-1])

        axw[0].set_xlabel(r'$t$')
        axw[0].set_ylabel('$\dfrac{C - C_0}{C_{in} - C_0}$')

        axw[1].plot(z_vals, conc_real[:, -1, :-1])
        axw[1].set_xlabel('$z$')
        axw[1].set_ylabel('$\dfrac{C - C_0}{C_{in} - C_0}$')
