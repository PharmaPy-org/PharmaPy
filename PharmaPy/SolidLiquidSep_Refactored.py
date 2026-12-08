# -*- coding: utf-8 -*-
"""
Solid-liquid separation on the MultiPhaseVessel architecture.

The legacy `SolidLiquidSep` module predates the vessel refactor: each class
there re-implements its own `Phases` setter, state declaration, solver call,
event handling and result assembly, and none of them share a base. This module
puts the ones that fit onto `MultiPhaseVessel` instead, so they inherit the
state collections, the phase/connection machinery, the controller protocol, the
event handling and every integrator backend.

Not all of them fit, and this module does not pretend otherwise:

- `Filter` is a 0-D batch unit with an explicit ODE and one terminal event. It
  is a vessel child, and its physics is unchanged from the original.
- `DeliquoringStep` is a vessel too, with its 1-D cake profile living in a
  mechanism the way the crystallizer's distribution does. It keeps the
  original's dimensionless states, because the governing equations are written
  against them, but it integrates in seconds rather than in a dimensionless
  time - the vessel has no way to be told otherwise, and the change of
  variable is one constant.
- `DisplacementWashing` has no state vector and no integration at all - it
  evaluates a closed-form `erfc` solution on a mesh. A vessel child cannot
  express that, so it will keep its own solve and merely adopt this stack's
  I/O contract. Not yet ported.

`Carousel` is not carried over: it was an 11-line stub whose only method tested
`__module__ == 'SolidLiqSep'`, a module name that has not existed for some
time.

The cake correlations (`get_alpha`, `get_sat_inf`) and the deliquoring helpers
(`upwind_fvm`, `DELIQUORING_SATURATION_FLOOR`,
`_validate_irreducible_saturation`, `_validate_deliquoring_runtime`) are
imported from the legacy `PharmaPy.SolidLiquidSep` rather than copied, so both
stacks evaluate them with one implementation. So is that module's `eps`, the
threshold of the original's removal-roundoff check reproduced here.
"""

import warnings
from types import SimpleNamespace

import numpy as np
from numpy.typing import ArrayLike

from PharmaPy.SolidLiquidSep import (DELIQUORING_SATURATION_FLOOR,
                                     _validate_deliquoring_runtime,
                                     _validate_irreducible_saturation,
                                     get_alpha, get_sat_inf, upwind_fvm)
from PharmaPy.SolidLiquidSep import eps as LEGACY_EPS
from PharmaPy.Commons import trapezoidal_rule
from PharmaPy.DataClasses import IntraPhaseProcess, OperatingKey
from PharmaPy.DataClasses import PhaseMapping, PhaseRef, StateEvent
from PharmaPy.DataClasses import StateKey, StateVariable, StreamConnection
from PharmaPy.DataClasses import TransferResult
from PharmaPy.Mechanisms import Mechanism, PopulationBalanceMechanism
from PharmaPy.MultiPhaseVessel import MultiPhaseVessel
from PharmaPy.Phases import packed_bed_porosity
from PharmaPy.Presence import SpeciesPresence
from PharmaPy.ProcessControl_Refactored import Controller
from PharmaPy.Results import DynamicResult

# Roundoff allowance [-] below the residual floor before raising the initial
# saturation to it warns. The value of the local `saturation_tolerance` in
# SolidLiquidSep.DeliquoringStep.initialize_states, which uses it for the
# same check (there called the washing re-saturation roundoff allowance).
SATURATION_LIFT_TOLERANCE = 1e-9  # [-]

# Arithmetic operations per cake cell that enter one weighted species
# inventory of SolidLiquidSep.DeliquoringStep.retrieve_results. An inventory
# increase no larger than their accumulated float64 subtraction roundoff,
# REMOVAL_ROUNDOFF_OPERATIONS * num_nodes * LEGACY_EPS * initial retained
# mass [kg], is read there as no change; a larger one invalidates the
# removal diagnostics. The original's count, reproduced.
REMOVAL_ROUNDOFF_OPERATIONS = 8  # [-]

# The original's message when a solid carries no usable size distribution
# (SolidLiquidSep.Filter._validate_solid_population).
SOLID_POPULATION_MESSAGE = (
    "Filter requires a size distribution consistent with current solid "
    "moments and mass; moment-mode crystallizers may retain a stale "
    "seed. Supply a validated reconstruction or a distribution-mode output.")


def _size_distribution(solid):
    """Crystal size distribution of a refactored solid, from its mechanism.

    Parameters
    ----------
    solid : PharmaPy.Phases_Refactored.SolidPhase
        Solid whose crystals are described by a population-balance
        mechanism on a size grid, such as ``OneDFVMMechanism``.

    Returns
    -------
    types.SimpleNamespace
        ``x_distrib``, the size grid [um], shape (num_sizes,);
        ``distrib``, the number density [#/(um m**3)] per m**3 of slurry,
        shape (num_sizes,); ``moments``, moments 0 to 3 [m**k/m**3] by the
        mechanism's own quadrature; ``kv``, the volumetric shape factor
        [-]; and ``getDensity``, the solid's density method [kg/m**3].

    Raises
    ------
    ValueError
        If the solid has no population-balance mechanism with a size grid
        and a distribution on it; the original Filter's message.

    Notes
    -----
    On this stack the distribution belongs to the solid's population-balance
    mechanism. The cake correlations of ``PharmaPy.SolidLiquidSep`` read a
    legacy ``SolidPhase``, so the fields carry that class's names. Reading
    them here, instead of adding those names to the solid, leaves code that
    tells a legacy solid from a refactored one by those names unaffected.
    """
    mechanism = solid.get_mechanism(PopulationBalanceMechanism)

    state_name = getattr(mechanism, 'distribution_state_name', None)
    distrib = None if state_name is None else getattr(mechanism, state_name,
                                                      None)  # [#/(um m**3)]

    if getattr(mechanism, 'x_grid', None) is None or distrib is None:
        raise ValueError(SOLID_POPULATION_MESSAGE)

    x_grid = np.asarray(mechanism.x_grid, dtype=float)  # [um]
    distrib = np.asarray(distrib, dtype=float)  # [#/(um m**3)]

    return SimpleNamespace(
        x_distrib=x_grid,  # [um]
        distrib=distrib,  # [#/(um m**3)]
        moments=mechanism.compute_moments(distrib, x_grid),  # [m**k/m**3]
        kv=mechanism.kv,  # [-]
        getDensity=solid.getDensity,
    )


def _cake_porosity(solid, diam_filter=1):
    """Packed-bed porosity of a refactored solid's crystals.

    Parameters
    ----------
    solid : PharmaPy.Phases_Refactored.SolidPhase
        Solid whose crystals are described by a population-balance
        mechanism on a size grid; see ``_size_distribution``.
    diam_filter : float, optional
        Filter diameter [m]; default 1 m, as in ``SolidPhase.getPorosity``.

    Returns
    -------
    float
        Pore fraction of the packed bed [-].

    Notes
    -----
    The original's ``SolidPhase.getPorosity`` model, called directly through
    ``PharmaPy.Phases.packed_bed_porosity``: the method of that name on the
    refactored solid is deprecated, because the distribution belongs to the
    population-balance mechanism. The moments are the mechanism's, per m**3
    of slurry; only their ratio, the mean size, enters the model.
    """
    size = _size_distribution(solid)

    return packed_bed_porosity(
        size.x_distrib, size.distrib, size.moments[0], size.moments[1],
        size.kv, diam_filter=diam_filter)  # [-]


class _BaseSolidLiquidSep(MultiPhaseVessel):
    """
    Shared scaffolding for the cake-forming separations.

    What these units have in common is a fixed filtration area and a solid
    phase that is retained rather than consumed: no mechanism creates or
    destroys crystals here, so only the liquid carries a differential
    inventory.
    """

    # Forwarded wholesale rather than re-declared, for the reason given in
    # Reactors_Refactored: repeating the base signature means every parameter
    # later added to MultiPhaseVessel silently stops reaching this unit.
    def __init__(self, *args, **kwargs):
        """
        Set up the vessel with the base's arguments, unchanged.

        Parameters
        ----------
        *args, **kwargs
            Passed to ``MultiPhaseVessel.__init__``, which documents them.
        """

        super().__init__(*args, **kwargs)

    def default_diff_states_from_phases(self):
        """
        Only the liquid holds a differential inventory.

        The base marks the basis state of *every* phase differential, which
        for a separation would give the solid a `mass_j` rate that nothing
        supplies: the cake neither grows nor dissolves, it is only drained.
        Narrowing to the first liquid is the same move the crystallizer makes
        for the same reason - there the solid's inventory is the population
        balance's `distrib` rather than a species mass.
        """

        if any(
            state.state_type == "diff"
            for phasestate in self.phase_states
            for state in self.phase_states[phasestate.phaseref].states.values()
        ):
            return

        for phasestatevar in self.phase_states:
            if (phasestatevar.state.name == self.basis
                    and phasestatevar.phaseref == PhaseRef("liquid", 0)):
                phasestatevar.state.update_variable("state_type", "diff")

    def _material_state_definition(self):
        """
        The phase inventory, opted out of the generic positivity limiter.

        These units stop on a terminal event - the filter at the point where
        the expressible liquid is gone - and that event *is* the guard against
        draining a phase past what it holds. The vessel's limiter is a second,
        cruder one: it throttles the outlet whenever an inventory would not
        survive `positivity_horizon` seconds, and with the default one-second
        horizon that bites long before the event does.

        Measured on a charge that filters in 4.25 s: the limiter stretched it
        to 6.07 s, a 43% error that did not shrink with the grid, while the
        constants behind it agreed to 6e-5. On a slower charge filtering over
        229 s the same default was invisible. So it is not a tolerance to
        tune - the original has no limiter at all, and reproducing it means
        opting out rather than picking a horizon.

        Set here rather than on the compiled states because
        `define_solver_states` deep-copies these, so a later mutation of
        `phase_states` never reaches the copy the limiter actually reads.

        Returns
        -------
        StateVariable
            The base's material state, the phase inventory in the units of
            ``basis`` (species masses ``mass_j`` [kg] by default), one entry
            per species, with ``limit_negative_inventory`` False.
        """

        state = super()._material_state_definition()
        state.update_variable("limit_negative_inventory", False)

        return state

    def get_heat_transfer_area(self):
        """
        The filtration area, which is fixed by the housing.

        The base computes `4*vol/diam + area_base`, which is the wetted wall
        of a stirred tank and has nothing to do with a filter; it also raises
        when `diam` is zero, which it is here.

        Returns
        -------
        float
            Filtration area ``area_filt`` [m**2], the unit's cross section.
        """

        return self.area_filt

    # ------------------------------------------------------------------
    # The crystals of the cake
    # ------------------------------------------------------------------

    def record_cake_crystals(self) -> PopulationBalanceMechanism | None:
        """
        Count the crystals against this unit's liquid, and record them.

        The crystals are a number density per m**3 of slurry, and the slurry
        volume comes from the liquid they are suspended in,
        ``V_liquid / (1 - phi)`` with ``phi`` [-] the crystal volume
        fraction. A crystallizer wires its population balance to its liquid
        in its CrystKinetics setter, which a separation never calls; without
        this the crystal mass of the charge reads zero.

        Returns
        -------
        PopulationBalanceMechanism or None
            The solid's population balance, now wired to the liquid; None if
            the solid has none.

        Notes
        -----
        Records the slurry volume ``_vol_slurry_init`` [m**3] and the
        crystal volume ``_vol_crystals`` [m**3] of the charge, for
        ``conserve_cake_crystals``. Both come from the population balance
        itself, whose quadrature its crystal mass uses.
        """

        liquid = self.Phases.get_phase_from_ref(PhaseRef("liquid", 0))
        solid = self.Phases.get_phase_from_ref(PhaseRef("solid", 0))
        pbm = solid.get_mechanism(PopulationBalanceMechanism)

        self._vol_slurry_init = self._vol_crystals = None  # [m**3]

        if pbm is None:
            return None

        pbm.liquid_phase = liquid

        if pbm.flow_state_name is not None:
            state = pbm.true_state(  # [#/(um m**3)] or [um**k/m**3]
                np.asarray(getattr(pbm, pbm.flow_state_name), dtype=float))
            self._vol_slurry_init = pbm.slurry_volume_from(
                liquid, state)  # [m**3]
            self._vol_crystals = (pbm.solid_volume_fraction(state)
                                  * self._vol_slurry_init)  # [m**3]

        return pbm

    def conserve_cake_crystals(self) -> None:
        """
        Keep the crystals of the cake when the liquid around them changes.

        The population is a number density per m**3 of slurry and is not a
        solver state here (no separation creates or destroys crystals), so
        as liquid leaves - the filtrate, or the pore liquid a deliquoring
        gas blows out - the same density over the smaller slurry volume
        would describe fewer crystals. Rescaling it by
        ``V_slurry,initial / (V_liquid,final + V_crystals)`` keeps the
        count, and with it the crystal mass the cake hands on.

        Returns
        -------
        None

        Notes
        -----
        Uses what ``record_cake_crystals`` recorded at compile time, and
        rescales once per charge: a second call does nothing.
        """

        vol_crystals = getattr(self, "_vol_crystals", None)  # [m**3]

        if not vol_crystals:
            return

        liquid = self.Phases.get_phase_from_ref(PhaseRef("liquid", 0))
        solid = self.Phases.get_phase_from_ref(PhaseRef("solid", 0))
        pbm = solid.get_mechanism(PopulationBalanceMechanism)

        if pbm is None or pbm.flow_state_name is None:
            return

        pbm.liquid_phase = liquid
        factor = (self._vol_slurry_init
                  / (float(liquid.vol) + vol_crystals))  # [-]
        state = np.asarray(getattr(pbm, pbm.flow_state_name),
                           dtype=float)  # [#/(um m**3)] or [um**k/m**3]
        setattr(pbm, pbm.flow_state_name,
                state * factor)  # [#/(um m**3)] or [um**k/m**3]

        # Only once per charge: a second call must not rescale again.
        self._vol_crystals = None


class FiltrationController(Controller):
    """
    Drives the filtrate draw from Darcy's law.

    The filtrate rate is not a free operating condition - it is set by the
    pressure drop against the resistance of a cake that thickens as filtrate
    leaves. Expressing it as an operating condition rather than as an
    algebraic state is what keeps the unit an ordinary ODE, so it runs on
    every backend; a `state_type='alg'` formulation would confine it to the
    two backends that solve DAEs.
    """

    def actuate(self, time, completed_state, unit,
                resolved_inlets=None, resolved_outlets=None):
        """
        Set the filtrate draw to the rate Darcy's law gives.

        Parameters
        ----------
        time : float
            Simulation time [s]; unused, as the rate depends on the state
            alone.
        completed_state : dict
            Solver and derived states keyed by ``StateKey``; the filter's
            liquid species masses ``mass_j`` [kg] are read.
        unit : Filter
            The filter being solved.
        resolved_inlets : StreamConditions, optional
            The resolved inlets; None on the first of the two passes.
        resolved_outlets : StreamConditions, optional
            Unused; part of the ``Controller`` protocol.

        Returns
        -------
        None
            On the second pass, sets the outlet ``vol_flow`` [m**3/s] of
            connection ``unit.filtrate_connection`` in
            ``operating_conditions`` to ``unit.filtrate_volumetric_flow``.
        """

        # Outlet conditions are set on the second pass, once the inlet is
        # resolved - the protocol MultiPhaseVessel.get_operating_conditions
        # documents. A filter has no inlet, but the two passes run regardless.
        if resolved_inlets is None:
            return

        self.operating_conditions[
            OperatingKey(
                "vol_flow",
                connection=unit.filtrate_connection,
                port="outlet",
            )
        ] = unit.filtrate_volumetric_flow(completed_state)  # [m**3/s]


class Filter(_BaseSolidLiquidSep):
    """
    Dead-end cake filtration.

    The model is classic cake-filtration theory and is unchanged from
    `SolidLiquidSep.Filter`:

        dV/dt = dP / [mu * (alpha*c*V/A**2 + Rm/A)]

    written on masses rather than volumes. What changed is everything around
    it: the cumulative filtrate is no longer a state of its own, because the
    vessel already integrates the liquid inventory and the filtrate is what
    has left it. The original encoded exactly that relation as
    `dmass_dt = [deriv, -deriv]`, i.e. two states constrained to sum to a
    constant; here the constraint is structural instead.

    Parameters
    ----------
    station_diam : float
        Diameter of the filter cross section [m].
    deltaP : float, optional
        Pressure drop across cake and medium [Pa]. A constructor argument
        rather than a `solve_unit` keyword: the vessel's `solve_unit` forwards
        unknown keywords to the integrator, where a stray `deltaP` would land
        in the solver options. Checked at every solve, as the original checks
        the `deltaP` its `solve_unit` is given.
    alpha : float or callable, optional
        Specific cake resistance [m/kg], or a function of the pressure drop
        [Pa] returning it. Computed from the crystal size distribution when
        omitted, at the first solve, and kept. A callable is kept and
        evaluated at `deltaP` at every solve, as in the original.
    resist_medium : float or callable, optional
        Filter medium resistance [1/m], or a function of the pressure drop
        [Pa] returning it, evaluated at `deltaP` at every solve.
    slurry_div : float, optional
        Divides the charge into this many equal filtration cycles. As in
        `SolidLiquidSep.Filter`, the simulated time is that of one cycle;
        the whole charge is still filtered (the cycles run side by side).

    Raises
    ------
    ValueError
        With the original's messages: at construction if a numeric `alpha`
        is not finite and positive or a numeric `resist_medium` not finite
        and nonnegative; when the phases are set or at a solve if the solid
        holds no crystals or no size distribution; at a solve if `deltaP`
        is not finite and positive, the liquid does not fill the cake pores,
        a resolved resistance is out of range, or the completion time
        ``time_filt`` [s] is not finite and positive.

    Notes
    -----
    A solve publishes the original's results besides the vessel's: the
    resistances it used, ``params`` (alpha [m/kg], medium resistance
    [1/m]); the completion time ``time_filt`` [s]; and the dry and wet cake
    mass, ``result.mass_cake_dry`` and ``result.mass_cake_wet`` [kg].

    ``slurry_div`` splits the charge into that many cycles, which this filter
    drains side by side: a solve takes as long as one cycle alone, and the
    filtrate, the reported cake and the outlet are the whole charge's. The
    original ``SolidLiquidSep.Filter`` instead filters one portion per call
    and hands on that portion only.
    """

    oper_mode = "Batch"

    # The cake leaves as the retained contents; the filtrate is the flowing
    # outlet. Connections unwraps a dict outlet through this name.
    default_output = "cake"

    filtrate_connection = 0

    def __init__(self, station_diam, deltaP=1e5, alpha=None,
                 resist_medium=1e9, slurry_div=1, **kwargs):
        """
        Check the resistances, then set up the vessel.

        The parameters other than ``**kwargs`` are documented on the class.

        Parameters
        ----------
        **kwargs
            Passed to ``MultiPhaseVessel.__init__``. ``isothermal`` defaults
            to True and ``controller`` to a new ``FiltrationController``,
            which sets the filtrate draw: a controller given instead must
            set it too, or no filtrate leaves.

        Raises
        ------
        ValueError
            If a numeric ``alpha`` [m/kg] is not finite and positive, or a
            numeric ``resist_medium`` [1/m] is not finite and nonnegative;
            the original's messages.
        """

        # The original's constructor checks. A callable is checked when it
        # is resolved, at a solve.
        if (alpha is not None and not callable(alpha)
                and (not np.isfinite(alpha) or alpha <= 0)):
            raise ValueError("Cake resistance alpha [m/kg] must be finite "
                             "and strictly positive.")
        if not callable(resist_medium) and (
                not np.isfinite(resist_medium) or resist_medium < 0):
            raise ValueError("Medium resistance [1/m] must be finite and "
                             "nonnegative.")

        # A filter exchanges no heat and the base energy balance would demand
        # a Cp for the whole cake; the original had no energy balance at all.
        kwargs.setdefault("isothermal", True)
        kwargs.setdefault("controller", FiltrationController())

        super().__init__(**kwargs)

        self.station_diam = station_diam  # [m]
        self.area_filt = station_diam**2 * np.pi / 4  # [m**2]

        self.deltaP = deltaP  # [Pa]
        self.alpha = alpha  # [m/kg], or a callable of deltaP
        self.r_medium = resist_medium  # [1/m], or a callable of deltaP
        self.slurry_div = slurry_div  # [-], number of filtration cycles

        # The resistances the balance uses: alpha [m/kg] and medium
        # resistance [1/m]. As given until a solve resolves them at deltaP,
        # as the original's `params`.
        self.params = (alpha, resist_medium)

        self._filtration_ready = False

    # ------------------------------------------------------------------
    # Filtration constants
    # ------------------------------------------------------------------

    def compile_structure(self):
        """
        Compile the vessel, then compute the filtration constants.

        Returns
        -------
        None

        Raises
        ------
        ValueError
            From ``compute_filtration_constants``, with the original's
            messages.
        """

        super().compile_structure()

        # Derived from the charge, so they are fixed once the phases are
        # known. compile_structure runs at the top of every solve, which is
        # also when the original recomputed them.
        self.compute_filtration_constants()

    def validate_charge(self) -> None:
        """
        The original's checks on the solid of a charge.

        Wires the crystals to this filter's liquid first
        (``record_cake_crystals``): the crystal mass of a population counted
        per m**3 of slurry is only known once they are.

        Returns
        -------
        None

        Raises
        ------
        ValueError
            If the solid holds no crystals [kg], or has no size distribution
            for the cake correlations to read; the original's messages.

        Notes
        -----
        ``SolidLiquidSep.Filter`` makes both checks when its slurry is
        attached and again at every solve. Its ``_validate_solid_population``
        also compares the distribution with the moments and mass an old
        solid stores beside it. On this stack both are computed from the
        distribution, so only its absence can fail.
        """

        self.record_cake_crystals()

        solid = self.Phases.get_phase_from_ref(PhaseRef("solid", 0))

        if solid.mass is None or solid.mass <= 0:
            raise ValueError("Filter requires positive solid mass [kg]; "
                             "use a liquid transfer for a zero-solid feed.")

        _size_distribution(solid)  # raises the original's message if absent

    def _post_set_phases(self) -> None:
        """
        Check the charge when it is attached, as the original's setter does.

        Returns
        -------
        None

        Raises
        ------
        ValueError
            From ``validate_charge``.
        """

        super()._post_set_phases()

        self.validate_charge()

    def compute_filtration_constants(self) -> None:
        """
        The constants the filtration rate is written against.

        Reproduces `SolidLiquidSep.Filter.solve_unit` term for term, checks
        included. The two slurry quantities the legacy `Slurry` supplied as
        methods - `getSolidsConcentr()` and `getFractions()[0]` - are inlined
        here from the third moment, which is how `MixedPhases.Slurry`
        computed them: the solid volume fraction is `mu_3 * kv`.

        Returns
        -------
        None

        Raises
        ------
        ValueError
            With the original's messages: if ``deltaP`` is not a finite
            positive scalar [Pa]; from ``validate_charge``; if the
            liquid does not fill the pores of the cake, leaving no filtrate
            [m**3]; if a resolved resistance is not finite, or alpha [m/kg]
            not positive or the medium resistance [1/m] negative; or if the
            completion time ``time_filt`` [s] is not finite and positive.

        Notes
        -----
        Sets ``params``, the resistances the balance uses, resolved at
        ``deltaP``: a callable ``alpha`` or ``r_medium`` is evaluated afresh
        at every solve and kept, as in the original. An omitted ``alpha`` is
        computed from the size distribution at the first solve and kept,
        where the original computes it when the slurry is attached. Also
        sets ``porosity`` [-], ``dens_sol`` [kg/m**3], ``mass_solids`` [kg],
        the crystals of one cycle, and ``time_filt`` [s], the analytical
        completion time of the cake filtration law.
        """

        if (not np.isscalar(self.deltaP) or not np.isfinite(self.deltaP)
                or self.deltaP <= 0):
            raise ValueError(
                "Filter deltaP must be finite and strictly positive [Pa]")

        self.validate_charge()

        liquid = self.Phases.get_phase_from_ref(PhaseRef("liquid", 0))
        solid = self.Phases.get_phase_from_ref(PhaseRef("solid", 0))

        epsilon = _cake_porosity(solid, diam_filter=self.station_diam)  # [-]
        dens_sol = solid.getDensity()  # [kg/m**3]

        if self.alpha is None:
            self.alpha = get_alpha(_size_distribution(solid), sphericity=1,
                                   porosity=epsilon,
                                   rho_sol=dens_sol)  # [m/kg]

        size = _size_distribution(solid)
        vol_frac_solid = float(size.moments[3] * size.kv)  # [-]
        solid_conc = max(0.0, vol_frac_solid * dens_sol)  # [kg/m**3 of slurry]
        frac_liq = 1.0 - vol_frac_solid  # [-], liquid volume fraction

        # The slurry volume comes from the liquid and the solid fraction, the
        # way PopulationBalanceMechanism.slurry_volume_from derives it. The
        # solid's own `vol` is derived from the slurry volume in turn, and
        # reading it before the mechanism was wired to the liquid made the
        # slurry 2% too small, an error that carried into c_solids,
        # vol_filtrate and the terminal event.
        vol_slurry = (liquid.vol / (1.0 - vol_frac_solid)
                      / self.slurry_div)  # [m**3], slurry of one cycle

        vol_liq_cake = (vol_slurry * solid_conc / dens_sol
                        * epsilon / (1 - epsilon))  # [m**3]
        vol_liq_slur = vol_slurry * frac_liq  # [m**3]

        vol_filtrate = vol_liq_slur - vol_liq_cake  # [m**3]
        if vol_filtrate <= 0:
            raise ValueError(
                "Slurry liquid must saturate the packed cake and leave "
                "positive filtrate volume; "
                f"slurry liquid volume={vol_liq_slur} m**3, "
                f"cake liquid volume={vol_liq_cake} m**3. "
                "Add liquid or reduce solids.")

        resolved_params = np.asarray((
            self.alpha(self.deltaP) if callable(self.alpha) else self.alpha,
            self.r_medium(self.deltaP) if callable(self.r_medium)
            else self.r_medium,
        ), dtype=float)  # [m/kg, 1/m]
        if (resolved_params.shape != (2,)
                or not np.all(np.isfinite(resolved_params))
                or resolved_params[0] <= 0 or resolved_params[1] < 0):
            raise ValueError(
                "Filter resistances require finite positive alpha [m/kg] "
                "and finite nonnegative medium resistance [1/m]")
        self.params = tuple(resolved_params)  # [m/kg, 1/m]
        alpha, resistance = self.params  # [m/kg], [1/m]

        self.c_solids = (
            vol_slurry * solid_conc / vol_filtrate
        )  # [kg/m**3], dry solids per volume of filtrate

        self.dens_liq = liquid.getDensity()  # [kg/m**3]
        self.visc_liq = liquid.getViscosityMix()  # [Pa*s]

        # The run ends when this much liquid has been expressed from one
        # cycle: what is left is held in the cake pores and no pressure drop
        # will remove it.
        self.mass_crit = vol_filtrate * self.dens_liq  # [kg], one cycle

        # The vessel holds the WHOLE charge, so the filtrate is counted
        # against all of its liquid (filtrate_mass divides it back into one
        # cycle). Counting it against one cycle's liquid, as before, made the
        # filtrate negative for slurry_div > 1 and the filter never drained.
        self.mass_liquid_init = (vol_liq_slur * self.dens_liq
                                 * self.slurry_div)  # [kg], whole charge

        # The integrated cake filtration law at V = vol_filtrate, as the
        # original computes and checks it.
        self.time_filt = self.visc_liq / self.deltaP * (
            alpha * self.c_solids / 2 * (vol_filtrate / self.area_filt)**2
            + resistance * (vol_filtrate / self.area_filt))  # [s]
        if not np.isfinite(self.time_filt) or self.time_filt <= 0:
            raise ValueError(
                "Filter completion time must be finite and strictly "
                "positive [s]; check pressure, resistances, feed, and "
                "viscosity")

        # What the cake masses of one cycle are written against.
        self.porosity = epsilon  # [-]
        self.dens_sol = dens_sol  # [kg/m**3]
        self.mass_solids = solid.mass / self.slurry_div  # [kg]

        self._filtration_ready = True

    # ------------------------------------------------------------------
    # Rates
    # ------------------------------------------------------------------

    def filtrate_mass(self, completed_state):
        """Cumulative filtrate of one cycle, from the liquid that has left.

        Parameters
        ----------
        completed_state : dict
            Solver and derived states keyed by ``StateKey``; the liquid
            species masses ``mass_j`` [kg], shape ``(num_species,)``, are
            read.

        Returns
        -------
        float
            Filtrate of one cycle [kg]: the liquid the whole charge started
            with, ``mass_liquid_init`` [kg], less the liquid the vessel
            still holds, divided by ``slurry_div``.
        """

        held = np.sum(
            np.asarray(
                completed_state[StateKey("mass_j", PhaseRef("liquid", 0))],
                dtype=float)
        )  # [kg], liquid the vessel still holds

        return (self.mass_liquid_init - held) / self.slurry_div

    def filtrate_mass_flow(self, completed_state: dict) -> float:
        """
        Darcy's law through cake plus medium, verbatim from the original.

        `SolidLiquidSep.Filter.material_balance`, with the resistances
        resolved at this solve's pressure drop, ``params``:
            cake_term = alpha * c_solids * mass_filtr / (area_filt*rho)**2
            filt_term = resist / (area_filt*rho)
            deriv     = dP / visc / (cake_term + filt_term)

        Parameters
        ----------
        completed_state : dict
            Solver and derived states keyed by ``StateKey``; the liquid
            species masses [kg] are read.

        Returns
        -------
        float
            Filtrate mass flow of one cycle [kg/s].
        """

        mass_filtr = self.filtrate_mass(completed_state)  # [kg]
        alpha, resist = self.params  # [m/kg], [1/m]

        cake_term = (alpha * self.c_solids * mass_filtr
                     / (self.area_filt * self.dens_liq)**2)  # [1/kg]
        filt_term = resist / (self.area_filt * self.dens_liq)  # [1/kg]

        return self.deltaP / self.visc_liq / (cake_term + filt_term)

    def cake_mass_history(
            self, filtrate: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
        """
        Dry and wet cake of one cycle, as the original reports them.

        ``SolidLiquidSep.Filter.retrieve_results``: the cake holds the
        crystals of one cycle in the proportion the filtrate has reached its
        end point, capped at one so that a solver overshoot past the end
        point cannot report more crystals than the cycle holds, and the wet
        cake adds the pore liquid of a saturated cake.

        Parameters
        ----------
        filtrate : array-like
            Cumulative filtrate of one cycle [kg], shape ``(num_times,)``.

        Returns
        -------
        cake_dry : numpy.ndarray
            Crystals in the cake [kg], shape ``(num_times,)``.
        cake_wet : numpy.ndarray
            Crystals plus saturated pore liquid [kg], shape
            ``(num_times,)``.
        """

        portion_recovery = np.minimum(
            np.asarray(filtrate, dtype=float) / self.mass_crit, 1.)  # [-]
        cake_dry = self.mass_solids * portion_recovery  # [kg]
        cake_wet = cake_dry * (
            1 + self.porosity / (1 - self.porosity)
            * self.dens_liq / self.dens_sol)  # [kg]

        return cake_dry, cake_wet

    def filtrate_volumetric_flow(self, completed_state):
        """The controller sets a volumetric draw; the model gives a mass one.

        Darcy's law gives the rate of one cycle; the vessel drains all
        `slurry_div` cycles of its charge at once.

        Parameters
        ----------
        completed_state : dict
            Solver and derived states keyed by ``StateKey``; the liquid
            species masses ``mass_j`` [kg] are read.

        Returns
        -------
        float
            Filtrate volumetric flow of the whole charge [m**3/s]:
            ``slurry_div`` times the mass flow of one cycle
            (``filtrate_mass_flow``) [kg/s], over the liquid density
            ``dens_liq`` [kg/m**3].
        """

        return (self.slurry_div * self.filtrate_mass_flow(completed_state)
                / self.dens_liq)

    # ------------------------------------------------------------------
    # Vessel hooks
    # ------------------------------------------------------------------

    def configure_default_connections(self):
        """
        One flowing outlet, carrying the liquid only.

        The cake does not flow: it is what remains when the run ends, and the
        `Outlet` property below hands it over as the default output. Mapping
        the solid here instead would drain crystals through the filter medium.
        """

        if len(self.outlet_connections) > 0:
            return

        stream = self.Phases.to_stream()

        self.outlet_connections = [
            StreamConnection(
                stream=stream,
                phase_mappings=[
                    PhaseMapping(
                        source_phaseref=PhaseRef("liquid", 0),
                        sink_phaseref=PhaseRef("liquid", 0),
                    )
                ],
            )
        ]

    def get_events(self):
        """
        Stop when the expressible liquid is gone.

        The original raised TerminateSimulation from a hand-rolled
        `__state_event`/`__handle_event` pair; this is the same surface
        written against the shared event contract, so the integrator
        root-finds it and every backend handles it the same way.

        Returns
        -------
        list of StateEvent
            The base's events, then the terminal ``filtrate_exhausted``,
            which fires as the filtrate still to come from one cycle,
            ``mass_crit - filtrate_mass`` [kg], falls through zero
            (``direction=-1``). It is added even when ``emit_events`` is
            False and the base adds none.
        """

        events = list(super().get_events())

        def filtrate_exhausted(time, completed_state, unit):
            """
            Filtrate still to come from one cycle.

            Parameters
            ----------
            time : float
                Simulation time [s]; unused.
            completed_state : dict
                Solver and derived states keyed by ``StateKey``; the
                liquid species masses ``mass_j`` [kg] are read.
            unit : Filter
                The filter being solved.

            Returns
            -------
            float
                ``mass_crit - filtrate_mass`` [kg]: positive while the
                cycle still holds expressible liquid, zero when it is gone.
            """

            return unit.mass_crit - unit.filtrate_mass(completed_state)

        events.append(
            StateEvent(
                name="filtrate_exhausted",
                function=filtrate_exhausted,
                direction=-1,
                terminal=True,
                source=self,
            )
        )

        return events

    # ------------------------------------------------------------------
    # Outlets
    # ------------------------------------------------------------------

    @property
    def Outlet(self):
        """
        Both outlets, named.

        The original returned only the cake and dropped the filtrate on the
        floor - the source carries a literal `# TODO: the other outlet` where
        this is built. A filter has two products, so both are offered here.
        `default_output` keeps the cake as what a flowsheet picks up when it
        does not ask, so existing connections are unaffected.

        Returns
        -------
        dict
            ``"cake"``: the filter's ``Phases``; after a solve, the crystals
            and the liquid still in the filter. ``"filtrate"``: the stream
            of the filtrate outlet, as resolved at the final time after a
            solve and the connection's template before one; None while the
            filter has no outlet connection.
        """

        conditions = self.outlet_conditions

        filtrate = None

        if conditions is not None and conditions.streams:
            filtrate = conditions.streams[0].stream
        elif self.outlet_connections:
            filtrate = self.outlet_connections[0].stream

        return {"cake": self.Phases, "filtrate": filtrate}

    @Outlet.setter
    def Outlet(self, outlet):
        """
        Replace the outlet connections with filtrate connections.

        Redefined because overriding the getter replaces the whole
        property. Each template stream becomes one connection, as the base's
        setter makes it, but only its liquid is mapped onto the filter's
        liquid, as in ``configure_default_connections``: crystals do not
        pass the filter medium. A slurry template is therefore accepted, and
        its solid ignored, rather than splitting the Darcy draw between the
        phases and asking the cake for an outflow of crystals.

        Parameters
        ----------
        outlet : stream or sequence of streams
            Template outlet streams, one connection each; the first,
            connection ``filtrate_connection``, carries the filtrate draw.
        """

        outlet = outlet if isinstance(outlet, (list, tuple)) else [outlet]
        self._create_default_connections("outlet_connections", outlet)

        for connection in self.outlet_connections:
            connection.phase_mappings = [
                mapping for mapping in connection.phase_mappings
                if mapping.source_phaseref.phase_type == "liquid"]

    # ------------------------------------------------------------------
    # Legacy result aliases
    # ------------------------------------------------------------------

    def retrieve_results(self, time: ArrayLike,
                         solver_states: np.ndarray) -> DynamicResult:
        """
        Store the solution, the original's cake masses, and the cake.

        Parameters
        ----------
        time : array-like
            Integration times [s], shape ``(num_times,)``.
        solver_states : numpy.ndarray
            Solver states at those times, shape ``(num_times, num_states)``:
            the liquid species masses [kg].

        Returns
        -------
        DynamicResult
            The vessel's result, with the original's ``mass_cake_dry`` and
            ``mass_cake_wet`` [kg] added for the whole charge, ``slurry_div``
            times a cycle's (``cake_mass_history``), and described in
            ``di_fstates`` as the original does.

        Notes
        -----
        Also keeps the crystal count of the cake as the filtrate leaves
        (``conserve_cake_crystals``).
        """

        result = super().retrieve_results(time, solver_states)

        # Every existing assertion against a Filter reads timeProf[-1]; the
        # flowsheet tests do nothing else with it. The original's massProf,
        # (filtrate, liquid held) of one portion, is not published: the
        # states here are the species masses of the whole charge, and the
        # same name with another layout would be misread silently.
        self.timeProf = np.asarray(time)  # [s]

        # The filtrate of each output row, through the expression the rate
        # and the terminal event use.
        liquid_key = StateKey("mass_j", PhaseRef("liquid", 0))
        held_history = np.reshape(
            self.build_solver_history(time, solver_states)[liquid_key],
            (len(self.timeProf), -1))  # [kg], times by species
        filtrate = np.array([self.filtrate_mass({liquid_key: held})
                             for held in held_history])  # [kg]

        # The original filters one portion per call and reports its cake.
        # This filter drains all slurry_div cycles of its charge side by
        # side and hands the whole cake on, so it reports that cake.
        cake_dry, cake_wet = self.cake_mass_history(filtrate)  # [kg], a cycle
        result.mass_cake_dry = self.slurry_div * cake_dry  # [kg]
        result.mass_cake_wet = self.slurry_div * cake_wet  # [kg]
        result.di_fstates.update({
            "mass_cake_dry": {"dim": 1, "units": "kg", "type": "alg"},
            "mass_cake_wet": {"dim": 1, "units": "kg", "type": "alg"},
        })

        self.conserve_cake_crystals()

        return result


class DeliquoringMechanism(Mechanism):
    """
    Wakeman deliquoring of a filter cake, as a profile-owning mechanism.

    The cake is discretised into ``num_nodes`` axial cells and the mechanism
    carries two differential states over them, exactly as the population
    balance carries a crystal distribution: a reduced saturation and a
    reduced concentration per species. That is what puts this model on the
    vessel at all - a unit's own states are per phase, and these are per
    depth.

    Both states are the original's dimensionless ones. Reduced saturation is
    ``(S - s_inf)/(1 - s_inf)`` and reduced concentration is
    ``(C - C_mean)/(rho_j - C_mean)``, with ``C_mean`` the cell-width average
    of the initial field and ``rho_j`` a 0.0 placeholder for an absent species,
    whose reduced concentration is then zero. They are kept that way rather
    than re-dimensionalised because the governing equations are written
    against them; re-deriving the model in SI would change the numbers, which
    is the one thing a refactor of this kind must not do. The unit converts
    them back with ``saturation_profile`` and ``concentration_profile``.

    What does change is the independent variable. The original marches in a
    dimensionless time ``theta``; the vessel integrates in seconds and has no
    way to be told otherwise. Since ``theta = t * theta_conv`` with
    ``theta_conv`` a constant of the cake, the conversion is one multiply on
    the right-hand side.

    The constants come from the unit, which is the only thing that knows both
    phases and the applied pressure drop.
    """

    SATURATION_STATE = "sat_red"
    CONCENTRATION_STATE = "conc_star"

    # Wakeman's pore size distribution index and relative permeability
    # exponent, as in the original.
    PORE_INDEX = 5  # [-], Wakeman pore-size index; Destro et al. (2021)
    # Destro et al. (2021) retain Wakeman's 3.4 relative-permeability
    # exponent.
    PERMEABILITY_EXPONENT = 3.4  # [-]

    def __init__(self, owning_phase, num_nodes, num_species):
        """
        Declare the two profiles, uniform until the unit sets them.

        Parameters
        ----------
        owning_phase : LiquidPhase
            The cake's pore liquid, whose profiles this mechanism carries.
        num_nodes : int
            Number of axial cells through the cake [-].
        num_species : int
            Number of liquid species [-]; every cell carries a reduced
            concentration for each.

        Notes
        -----
        The reduced saturation ``sat_red`` [-], shape ``(num_nodes,)``,
        starts at one, a full cake, and the reduced concentration
        ``conc_star`` [-], ``num_nodes * num_species`` values cell by cell,
        at zero, a uniform field; ``DeliquoringStep.set_initial_profiles``
        replaces both. The constants of the balance, ``p_gas`` [Pa] on the
        cell faces, ``p_thresh`` [Pa], ``sat_inf`` [-], ``delta_z`` [-] and
        ``theta_conv`` [1/s], stay None until
        ``DeliquoringStep.compute_deliquoring_constants`` sets them.
        """

        super().__init__()

        self.owning_phase = owning_phase
        self.num_nodes = int(num_nodes)  # [-], axial cells
        self.num_species = int(num_species)  # [-], liquid species

        setattr(self, self.SATURATION_STATE, np.ones(self.num_nodes))  # [-]
        setattr(self, self.CONCENTRATION_STATE,
                np.zeros(self.num_nodes * self.num_species))  # [-]

        self.solver_states = (
            StateVariable(
                name=self.SATURATION_STATE,
                dim=self.num_nodes,
                units="",
                state_type="diff",
                # A saturation profile is not an inventory the vessel can
                # run out of, and the positivity limiter would read it as
                # one. The population balance opts out for the same reason.
                limit_negative_inventory=False,
            ),
            StateVariable(
                name=self.CONCENTRATION_STATE,
                dim=self.num_nodes * self.num_species,
                units="",
                state_type="diff",
                limit_negative_inventory=False,
            ),
        )

        self._update_exposed_attributes()

        # Filled in by the unit at compile time.
        self.p_gas = None  # [Pa], gas pressure on the cell faces
        self.p_thresh = None  # [Pa], threshold pressure
        self.sat_inf = None  # [-], irreducible saturation
        self.delta_z = None  # [-], cell widths in z/height
        self.theta_conv = None  # [1/s], theta = t * theta_conv

    def get_overrides(self):
        """This mechanism takes over none of the phase's own attributes.

        Returns
        -------
        dict
            Phase attribute names mapped to the callables that replace
            them, the form a refactored phase merges from each mechanism in
            its ``mechanisms``; empty.
        """
        return {}

    # ------------------------------------------------------------------
    # Physics
    # ------------------------------------------------------------------

    def material_balance(self, sat_star, conc_star):
        """
        The original's reduced saturation and concentration balances.

        Term for term `SolidLiquidSep.DeliquoringStep.material_balance`. The
        rates stay on the dimensionless time, so the caller applies
        ``theta_conv``; keeping that conversion outside is what lets this
        remain the original's expression.

        Parameters
        ----------
        sat_star : numpy.ndarray, shape (num_nodes,)
            Reduced liquid saturation per axial cell, inlet (z = 0) first
            [-].
        conc_star : numpy.ndarray, shape (num_nodes, num_species)
            Reduced liquid mass concentration per cell (rows) and species
            (columns) [-].

        Returns
        -------
        numpy.ndarray, shape (num_nodes, 1 + num_species)
            Rates per unit dimensionless time [-], one row per cell:
            d(sat_star)/d(theta) in column 0 and d(conc_star)/d(theta) per
            species in the remaining columns. The original returns the same
            numbers raveled row by row.

        Notes
        -----
        With ``z`` the height fraction z/height [-] and ``p_liq`` the liquid
        pressure over the threshold pressure [-], Darcy's law and liquid
        continuity read ``q = -k_rl * d(p_liq)/dz`` and
        ``d(sat_star)/d(theta) = -dq/dz``. Both spatial derivatives divide by
        the reduced cell width ``delta_z`` [-], as the original's do since
        issue #273, so the flux is a pressure gradient and the drainage
        converges as ``num_nodes`` grows.

        ``DELIQUORING_SATURATION_FLOOR`` [-] replaces any reduced saturation
        below it, zero included, before the capillary term
        ``sat_star**(-1/PORE_INDEX)`` is evaluated, which a zero would make
        infinite. It is a numerical floor, not a residual saturation.

        The species balance is conservative: each species crosses a face with
        the liquid flux of that face, so the solute held in the liquid,
        ``S * conc_star``, changes only by face fluxes, and the concentration
        rate is that holdup rate less the dilution by the saturation rate,
        divided by the saturation ``S`` [-]. The inlet face carries no
        liquid, so its boundary concentration does not act.
        """

        lambd = self.PORE_INDEX  # [-]

        sat_star = np.maximum(sat_star, DELIQUORING_SATURATION_FLOOR)  # [-]

        sat_aug = np.append(sat_star, sat_star[-1])  # [-]
        p_liq = (
            self.p_gas - self.p_thresh * sat_aug**(-1 / lambd)
        ) / self.p_thresh  # [-], liquid pressure over threshold pressure

        # The grid is uniform, so the cell width is also the centre spacing.
        dpliq_dz = np.diff(p_liq) / self.delta_z  # [-], gradient in z/height

        k_rl = sat_star**self.PERMEABILITY_EXPONENT  # [-]

        q_liq = -k_rl * dpliq_dz  # [-], liquid flux through each outlet face

        sinf = self.sat_inf  # [-]
        saturation = sat_star * (1 - sinf) + sinf  # [-]

        conc_bound = conc_star[0]  # [-], inert: the inlet face flux is zero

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

        return np.column_stack((dsat_star_dtheta, dconc_dtheta))

    # ------------------------------------------------------------------
    # Vessel interface
    # ------------------------------------------------------------------

    def get_solver_state_rates(self, process, phase, time, completed_state):
        """
        Rates of the two reduced profiles per second, keyed by state.

        Parameters
        ----------
        process : IntraPhaseProcess
            The process this mechanism runs in; its ``phaseref``, the
            liquid, keys the states read and the rates returned.
        phase : LiquidPhase
            The liquid of that process; only passed on in ``aux``.
        time : float
            Simulation time [s]; unused, as the balance is autonomous.
        completed_state : dict
            Solver and derived states keyed by ``StateKey``; read are the
            reduced saturation ``sat_red`` [-], shape ``(num_nodes,)``, and
            the reduced concentration ``conc_star`` [-],
            ``num_nodes * num_species`` values cell by cell.

        Returns
        -------
        TransferResult
            ``state_rates``: d(sat_red)/dt and d(conc_star)/dt [1/s], in
            the layouts of the states: the d/d(theta) rates [-] of
            ``material_balance`` times ``theta_conv`` [1/s]. ``aux``: the
            phase and the process. ``net_mass_rate``: 0.0 [kg/s].

        Raises
        ------
        RuntimeError
            If ``theta_conv`` is not set yet; the unit's
            ``compile_structure`` computes it.
        """

        if self.theta_conv is None:
            raise RuntimeError(
                "The deliquoring constants have not been computed. They come "
                "from the unit, which does it in compile_structure."
            )

        saturation = np.asarray(
            completed_state[StateKey(self.SATURATION_STATE, process.phaseref)],
            dtype=float,
        )  # [-], reduced saturation per cell

        concentration = np.asarray(
            completed_state[StateKey(self.CONCENTRATION_STATE,
                                     process.phaseref)],
            dtype=float,
        ).reshape(self.num_nodes, self.num_species)  # [-], cells by species

        rates = self.material_balance(saturation, concentration)  # [-]

        # d/dtheta to d/dt. theta = t * theta_conv, and theta_conv is fixed by
        # the cake, so this is the whole of the change of variable.
        rates = rates * self.theta_conv  # [1/s]

        state_rates = {
            StateKey(self.SATURATION_STATE, process.phaseref): rates[:, 0],
            StateKey(self.CONCENTRATION_STATE, process.phaseref):
                rates[:, 1:].reshape(-1),
        }  # [1/s]

        return TransferResult(
            state_rates=state_rates,
            aux={"phase": phase, "process": process},
            # Nothing crosses a phase boundary here: the liquid redistributes
            # within the cake and leaves through the outlet, so the mechanism
            # itself creates and destroys no mass.
            net_mass_rate=0.0,
        )


class DeliquoringStep(_BaseSolidLiquidSep):
    """
    Gas-blow deliquoring of a filter cake.

    A pressure drop is applied across a cake that a filter has already
    formed, and gas displaces liquid from the pores until the saturation
    reaches its irreducible value. The model is Wakeman's, unchanged from
    `SolidLiquidSep.DeliquoringStep`; what changed is that the profile now
    lives in a mechanism and the unit integrates in seconds.

    The cake geometry is given rather than read off a `Cake` container: the
    refactored phase stack has no `Cake`, and the geometry is a property of
    the filtration that produced the cake rather than of the phases in it.

    Parameters
    ----------
    num_nodes : int
        Axial cells through the cake.
    cake_vol : float
        Volume of the cake, solids plus pore liquid [m**3].
    alpha : float
        Specific cake resistance [m/kg].
    deltaP : float, optional
        Pressure drop applied across the cake [Pa].
    diam_unit : float, optional
        Diameter of the cross section [m].
    resist_medium : float, optional
        Filter medium resistance [1/m].
    saturation_init : float, optional
        Pore saturation the cake starts at, uniform over its depth [-].
        Defaults to a full cake. Must be finite. As in the original, a value
        below ``s_inf + DELIQUORING_SATURATION_FLOOR`` is raised to it with a
        UserWarning, and a value above one is capped at one.
    p_atm : float, optional
        Ambient pressure downstream of the cake [Pa].

    Notes
    -----
    The phases are the cake: its crystals and its liquid, which fills the
    pores with the liquid's concentration at ``saturation_init`` and may
    exceed what they hold - a filter cake handed on with liquid above it.
    As in the original, liquid the pores cannot hold is not deliquored: it
    is reported as ``liquid_initial_adjustment`` [kg] and not handed on.

    A solve publishes the original's results (see ``retrieve_results``) and
    leaves the phases holding what the original's outlet cake holds: the
    crystals, their count kept, and the pore liquid the cake retains, at its
    mean composition. ``Outlet`` hands those phases on, as it does any
    batch vessel's; a refactored ``Filter``'s ``Outlet["cake"]`` is a set
    of phases of the same form, so it can be this unit's ``Phases``. The
    saturation and concentration profiles stay on the unit
    (``satProf``, ``mass_conc``): the phases have no axial coordinate to
    carry them, where the original's outlet ``Cake`` does.
    """

    oper_mode = "Batch"

    # Wakeman threshold-pressure coefficient for completely wettable cakes,
    # as Destro et al. (2021), Eq. 16, report it and the original uses it.
    P_THRESH_COEFF = 4.6  # [-]

    # The original integrates with CVode's default step limit, which is none
    # (maxh = 0). The backends' 1 s default cap is sized for crystallizer
    # nucleation. Deliquoring runs for 1e4 to 1e7 s, so under that cap CVode
    # takes a step per second for the same answer: 115416 steps where the
    # original takes 110, on the fidelity tests' cake at theta = 10.
    MAX_STEP = np.inf  # [s]

    def __init__(self, num_nodes, cake_vol, alpha, deltaP=1e5,
                 diam_unit=0.01, resist_medium=1e9, saturation_init=1.0,
                 p_atm=101325, **kwargs):
        """
        Set up the vessel and the geometry of the cake.

        The parameters other than ``**kwargs`` are documented on the class.

        Parameters
        ----------
        **kwargs
            Passed to ``MultiPhaseVessel.__init__``, with ``isothermal``
            defaulting to True.

        Notes
        -----
        Sets the cross section ``area_cross`` [m**2], which is also the
        filtration area ``area_filt``; the cake height ``cake_height`` [m];
        and the dimensionless depth z/height [-] of the cell faces
        ``z_grid``, shape ``(num_nodes + 1,)``, and of the cell centres
        ``z_centers``, with the cell widths ``delta_z`` [-], both of shape
        ``(num_nodes,)``.
        """

        # The original has no energy balance, and a cake has no stirred-tank
        # heat transfer area for the base one to use.
        kwargs.setdefault("isothermal", True)

        super().__init__(**kwargs)

        self.num_nodes = int(num_nodes)  # [-], axial cells
        self.cake_vol = cake_vol  # [m**3], solids plus pore liquid
        self.alpha = alpha  # [m/kg]
        self.deltaP = deltaP  # [Pa]

        self.diam_unit = diam_unit  # [m]
        self.area_cross = np.pi / 4 * diam_unit**2  # [m**2]
        self.area_filt = self.area_cross  # [m**2]

        self.resist_medium = resist_medium  # [1/m]
        self.saturation_init = saturation_init  # [-]
        self.p_atm = p_atm  # [Pa]

        self.cake_height = cake_vol / self.area_cross  # [m]

        # Dimensionless depth, cell centres and faces, as the original.
        z_faces = np.linspace(0, 1, self.num_nodes + 1)  # [-], z/height

        self.z_grid = z_faces  # [-], cell faces
        self.z_centers = (z_faces[1:] + z_faces[:-1]) / 2  # [-], cell centres
        self.delta_z = np.diff(z_faces)  # [-], cell widths

        self._mechanism = None

    # ------------------------------------------------------------------
    # Wiring
    # ------------------------------------------------------------------

    def default_diff_states_from_phases(self):
        """
        No phase inventory is integrated here.

        The original evolves the profile and nothing else - it never carries
        a liquid mass as a state - so marking `mass_j` differential would
        give the solver a state no balance supplies a rate for. The
        mechanism's two profiles are the whole state vector.
        """

        return

    def _post_set_phases(self):
        """
        Give the liquid of a new charge its deliquoring mechanism.

        Builds a ``DeliquoringMechanism`` of ``num_nodes`` cells with one
        reduced concentration per liquid species, and makes it the unit's
        only intraphase process, replacing any from an earlier charge.

        Returns
        -------
        None
        """

        super()._post_set_phases()

        liquid_ref = PhaseRef("liquid", 0)
        liquid = self.Phases.get_phase_from_ref(liquid_ref)

        mechanism = DeliquoringMechanism(
            owning_phase=liquid,
            num_nodes=self.num_nodes,
            num_species=liquid.num_species,
        )

        self._mechanism = mechanism

        self.intraphase_processes = [
            IntraPhaseProcess(phaseref=liquid_ref, mechanism=mechanism)
        ]

    def define_output_states(self, overwrite=False):
        """
        Drop outputs that need a phase inventory this unit has no state for.

        `mole_conc` is computed from `mass_j`, and
        `default_diff_states_from_phases` above deliberately declares no
        `mass_j`: the original evolves the cake profile and never carries a
        liquid mass. Leaving the output declared makes the results replay
        raise a KeyError the moment a solve finishes.

        The profiles themselves are recovered through `saturation_profile`
        and `concentration_profile`, which undo the reduction the states are
        stored in.

        Parameters
        ----------
        overwrite : bool, optional
            Passed to ``MultiPhaseVessel.define_output_states``: replace
            existing entries of ``output_state_collection``. Default False.

        Returns
        -------
        None
        """

        super().define_output_states(overwrite)

        states = self.output_state_collection.states

        for key in [key for key in states if key.name == "mole_conc"]:
            states.pop(key)

    def configure_solver(self):
        """
        Ask for the original's linear solver and step limit.

        One state per node per species makes the problem large and sparse,
        the shape the crystallizer's distribution makes, so the Krylov solver
        (CVode's SPGMR, which the original sets) is requested. The step cap
        is lifted to ``MAX_STEP`` [s], the original's unlimited CVode
        default; an explicit ``maxh`` in the backend's options still wins.

        Returns
        -------
        None
        """
        self.integrator.set_linear_solver("krylov")
        self.integrator.request_max_step(self.MAX_STEP)

    def solve_unit(self, runtime: float | None = None,
                   time_grid: ArrayLike | None = None, **kwargs) -> tuple:
        """
        Integrate for the requested duration, as the original does.

        Parameters
        ----------
        runtime : float, optional
            Duration [s], one finite, nonnegative real number, integrated as
            given. Zero returns the initialized cake without integration.
            None integrates to the last of ``time_grid``; with no
            ``time_grid`` it is refused, as the original refuses it.
        time_grid : array-like, optional
            Output times [s], handed to the integrator unchanged; the
            original takes no output grid.
        **kwargs
            Passed to the integrator backend's ``solve``.

        Returns
        -------
        tuple
            Times [s] and solver states [-], as from
            ``MultiPhaseVessel.solve_unit``. For a zero ``runtime``, one time,
            the unit's ``elapsed_time`` (0 s on a fresh unit), and one row,
            shape ``(1, num_states)``, holding the initialized state.

        Raises
        ------
        ValueError
            If ``runtime`` is not one finite, nonnegative real number, unless
            it is None and ``time_grid`` is given, before any state changes,
            with the original's message; or, from ``compile_structure``, if
            the constants are invalid, ``theta_conv`` [1/s] included.

        Notes
        -----
        ``runtime`` is checked by the original's
        ``_validate_deliquoring_runtime`` before the structure is compiled,
        here rather than in ``MultiPhaseVessel.solve_unit``, so a refused
        duration changes nothing. A zero duration publishes the compiled
        initial state through ``retrieve_results``, with no liquid removed,
        and never calls the integrator, as the original publishes one row at
        0 s without building its solver (issue #292).
        """

        if runtime is not None or time_grid is None:
            runtime = _validate_deliquoring_runtime(runtime)  # [s]

        self.compile_structure()

        if runtime == 0:
            time = np.array([self.elapsed_time], dtype=float)  # [s]
            states = self.create_solver_init_states()[np.newaxis].copy()  # [-]
            self.retrieve_results(time, states)

            return time, states

        return self.integrator.solve(self, runtime=runtime,
                                     time_grid=time_grid, **kwargs)

    # ------------------------------------------------------------------
    # Constants
    # ------------------------------------------------------------------

    def compile_structure(self):
        """
        Compile the vessel, then compute the deliquoring constants.

        ``solve_unit`` calls this first, so every solve starts from
        ``saturation_init`` and the phases as they are at that solve.

        Returns
        -------
        None

        Raises
        ------
        ValueError
            From ``compute_deliquoring_constants``, if the irreducible
            saturation ``sat_inf`` [-] is not finite or not below one or
            ``theta_conv`` [1/s] is not finite and positive, or from
            ``set_initial_profiles``, if it rejects the initial saturation
            or the liquid's concentration.
        MissingPropertyError
            From ``set_initial_profiles``, if a species present in the
            liquid has no ``rho_liq``.
        """

        super().compile_structure()

        self.compute_deliquoring_constants()

    def compute_deliquoring_constants(self) -> None:
        """
        Everything `DeliquoringStep.solve_unit` computed before integrating.

        Sets the irreducible saturation ``sat_inf`` [-], threshold pressure
        ``p_thresh`` [Pa], porosity ``porosity`` [-], time conversion
        ``theta_conv`` [1/s], liquid viscosity ``visc_liq`` [Pa*s] and solid
        density ``rho_s`` [kg/m**3] on the unit, hands the mechanism the gas
        pressure on the cell faces ``p_gas`` [Pa], and sets the initial
        profiles. Wires the crystals to the liquid and records them
        (``record_cake_crystals``), so that the cake hands them on.

        Returns
        -------
        None

        Raises
        ------
        ValueError
            If ``sat_inf`` is non-finite or not below one, which leaves the
            reduced saturation ``(S - s_inf)/(1 - s_inf)`` undefined; raised
            by the original's ``_validate_irreducible_saturation``. Or if
            ``theta_conv`` is not finite and positive, which would reverse or
            void the time conversion; the original's check and message,
            raised before the mechanism's constants, the initial profiles
            and every constant of the unit but ``visc_liq`` are set.

        Notes
        -----
        Every expression is the original's. The correlations take particle
        diameters in metres [m] and integrate the number density over the
        stored micrometre grid [um], as the original does since the
        particle-size unit fix (#74). The two that touch the crystal size
        distribution - the irreducible saturation and the threshold pressure
        - are both ratios in the distribution, so they are unchanged by this
        stack storing a density per m**3 of slurry where the original stored
        a total count. The porosity is not: ``_cake_porosity`` reads the
        mean size ``mu_1/mu_0`` from the mechanism's moments, a rectangle
        rule over its cell averages where the original's ``getMoments`` is a
        trapezoid, so every constant inherits that quadrature difference.
        """

        liquid = self.Phases.get_phase_from_ref(PhaseRef("liquid", 0))
        solid = self.Phases.get_phase_from_ref(PhaseRef("solid", 0))

        self.record_cake_crystals()

        size = _size_distribution(solid)
        csd = size.distrib  # [#/(um m**3)], per m**3 of slurry
        size_grid_um = size.x_distrib  # [um]
        diam_i = size_grid_um * 1e-6  # [m], exact um-to-m conversion

        # mu_0 by the trapezoid rule, not the mechanism's moments[0].
        #
        # It is used below only as the denominator that turns
        # int(p_thresh * csd) dx into a distribution-weighted average, and the
        # numerator is a trapezoid. This stack's `moments` come from the
        # rectangle rule, because the FVM stores cell averages, so taking mu_0
        # from there would divide a trapezoid by a rectangle. On the 1/x**4
        # integrand here that mismatch is not a rounding difference: it moved
        # p_thresh by a factor of 1.7 and theta_conv with it.
        mom_zero = trapezoidal_rule(size_grid_um, csd)  # [#/m**3]

        epsilon = _cake_porosity(solid)  # [-]

        rho_liq = np.mean(liquid.getDensity())  # [kg/m**3]
        self.visc_liq = np.mean(liquid.getViscosity())  # [Pa*s]
        surf_tens = np.mean(liquid.getSurfTension())  # [N/m]

        sat_inf = get_sat_inf(diam_i, csd, self.deltaP, epsilon,
                              self.cake_height, mom_zero,
                              (surf_tens, rho_liq))  # [-]
        _validate_irreducible_saturation(
            sat_inf, self.deltaP, diam_i, "DeliquoringStep")

        # Threshold pressure, averaged over the number distribution.
        p_thresh_i = (self.P_THRESH_COEFF * (1 - epsilon) * surf_tens
                      / epsilon / diam_i)  # [Pa], per size class
        p_thresh = (trapezoidal_rule(size_grid_um, p_thresh_i * csd)
                    / mom_zero)  # [Pa]

        rho_s = solid.getDensity()  # [kg/m**3]
        k_perm = 1 / self.alpha / rho_s / (1 - epsilon)  # [m**2]

        deltaP_media = (self.deltaP * self.resist_medium
                        / (self.alpha * rho_s * self.cake_height
                           * (1 - epsilon) + self.resist_medium))  # [Pa]

        pgas_out = self.p_atm + self.deltaP - deltaP_media  # [Pa]

        # Seconds to the dimensionless time the balance is written in.
        theta_conv = (k_perm * p_thresh / self.visc_liq
                      / self.cake_height**2 / epsilon
                      / (1 - sat_inf))  # [1/s]
        if not np.isfinite(theta_conv) or theta_conv <= 0:
            raise ValueError(
                "DeliquoringStep needs a finite, positive drainage rate "
                f"scale; got theta_conv={theta_conv} 1/s from "
                f"alpha={self.alpha} m/kg, liquid viscosity={self.visc_liq} "
                f"Pa s, threshold pressure={p_thresh} Pa, "
                f"porosity={epsilon} and cake height={self.cake_height} m.")

        mechanism = self._mechanism

        mechanism.p_gas = np.linspace(pgas_out, self.p_atm,
                                      self.num_nodes + 1)  # [Pa], cell faces
        mechanism.p_thresh = p_thresh  # [Pa]
        mechanism.sat_inf = sat_inf  # [-]
        mechanism.delta_z = self.delta_z  # [-], cell widths in z/height
        mechanism.theta_conv = theta_conv  # [1/s]

        self.sat_inf = sat_inf  # [-]
        self.p_thresh = p_thresh  # [Pa]
        self.porosity = epsilon  # [-]
        self.theta_conv = mechanism.theta_conv  # [1/s]
        self.rho_s = rho_s  # [kg/m**3]

        self.set_initial_profiles(liquid)

    def set_initial_profiles(self, liquid) -> None:
        """
        The initial reduced saturation and concentration, as the original's.

        Reproduces `SolidLiquidSep.DeliquoringStep.initialize_states` for the
        uniform cake this unit is given: ``saturation_init`` [-] and the
        liquid's ``mass_conc`` [kg/m**3] in every cell, which is what the
        original's remapping produces from a uniform cake. Sets ``rho_j``
        [kg/m**3], shape ``(num_species,)``, ``conc_mean_init`` [kg/m**3],
        shape ``(num_nodes, num_species)``, and the mechanism's two states.

        Parameters
        ----------
        liquid : LiquidPhase
            Pore liquid; its ``mass_conc`` [kg/m**3], shape
            ``(num_species,)``, is the concentration of every cell.

        Returns
        -------
        None

        Raises
        ------
        ValueError
            If ``saturation_init`` is not a finite scalar [-], or if the
            liquid's concentration [kg/m**3] is not finite, one per species,
            or is negative beyond roundoff; the last two with the original's
            messages.
        MissingPropertyError
            If a species present in the liquid has no ``rho_liq``.

        Warns
        -----
        UserWarning
            If ``saturation_init`` lies below ``sat_inf +
            DELIQUORING_SATURATION_FLOOR`` by more than
            ``SATURATION_LIFT_TOLERANCE`` [-]; it is raised to that floor.

        Notes
        -----
        The concentration is checked as the original's ``_remap_cake_fields``
        checks a cake's, after the saturation and before the floor: a
        negative value no larger than the species-sum roundoff
        ``num_species * float64 epsilon * max(abs(concentration))``
        [kg/m**3] is set to zero, a larger one raises.

        The saturation is clipped to ``[min(1, sat_inf + floor), 1]`` before it
        is reduced, so the reduced saturation is positive and the capillary
        term finite. The reference concentration ``conc_mean_init`` is the
        cell-width average over z/height [-], full end cells included, so a
        uniform field reduces to zero; where the contrast
        ``rho_j - conc_mean_init`` is zero, as for a uniform pure component,
        the reduced concentration is set to zero. A species with no
        concentration anywhere is absent (issue #425): its pure density is
        not evaluated and ``rho_j`` holds a 0.0 placeholder, so its contrast
        and its reduced concentration are zero.
        """

        mechanism = self._mechanism

        saturation_init = np.asarray(self.saturation_init, dtype=float)  # [-]
        if saturation_init.ndim != 0 or not np.isfinite(saturation_init):
            raise ValueError(
                "DeliquoringStep saturation_init must be a finite scalar "
                f"saturation [-]; got {self.saturation_init!r}.")

        concentration = np.asarray(liquid.mass_conc, dtype=float)  # [kg/m**3]
        if (concentration.shape != (liquid.num_species,)
                or not np.all(np.isfinite(concentration))):
            raise ValueError("Cake concentration must be finite and have "
                             "one entry per liquid species [kg/m**3]")
        concentration_tolerance = (
            liquid.num_species * np.finfo(float).eps
            * np.max(np.abs(concentration)))  # [kg/m**3]
        if np.any(concentration < -concentration_tolerance):
            raise ValueError(
                "Cake concentration must be nonnegative [kg/m**3]")
        concentration = np.maximum(
            concentration, 0)  # [kg/m**3], roundoff only

        saturation_minimum = min(
            1., self.sat_inf + DELIQUORING_SATURATION_FLOOR)  # [-]
        sat_initial = np.full(self.num_nodes, float(saturation_init))  # [-]
        saturation_threshold = (saturation_minimum
                                - SATURATION_LIFT_TOLERANCE)  # [-]
        if np.any(sat_initial < saturation_threshold):
            warnings.warn(
                "Deliquoring assumes saturation at or above the residual "
                "floor; raising the inlet saturation to that floor.",
                UserWarning, stacklevel=2)
        sat_initial = np.clip(sat_initial, saturation_minimum, 1)  # [-]
        sat_red = (sat_initial - self.sat_inf) / (1 - self.sat_inf)  # [-]

        conc_init = np.tile(concentration, (self.num_nodes, 1))  # [kg/m**3]

        presence = SpeciesPresence(liquid.num_species)
        species_present = presence.record(conc_init)  # [-], bool per species
        self.rho_j = liquid.getDensityPure(
            weights=species_present.astype(float)
        )[0]  # [kg/m**3], 0.0 placeholder for an absent species

        self.conc_mean_init = np.tile(
            self.delta_z @ conc_init, (self.num_nodes, 1))  # [kg/m**3]
        contrast = self.rho_j - self.conc_mean_init  # [kg/m**3]
        conc_star = np.divide(
            conc_init - self.conc_mean_init, contrast,
            out=np.zeros_like(conc_init), where=contrast != 0)  # [-]

        setattr(mechanism, mechanism.SATURATION_STATE, sat_red)  # [-]
        setattr(mechanism, mechanism.CONCENTRATION_STATE,
                conc_star.reshape(-1))  # [-]

    # ------------------------------------------------------------------
    # Dimensional profiles
    # ------------------------------------------------------------------

    def saturation_profile(self, sat_red):
        """Reduced saturation back to a saturation.

        Parameters
        ----------
        sat_red : array-like
            Reduced saturation ``(S - s_inf)/(1 - s_inf)`` [-], of any
            shape: ``(num_nodes,)`` for one time, ``(num_times, num_nodes)``
            for a history.

        Returns
        -------
        numpy.ndarray
            Saturation ``S`` [-], the fraction of the pore volume that
            liquid fills, of the shape of ``sat_red``:
            ``sat_red * (1 - sat_inf) + sat_inf``, with ``sat_inf`` [-] the
            irreducible saturation.
        """

        return (np.asarray(sat_red, dtype=float) * (1 - self.sat_inf)
                + self.sat_inf)

    def concentration_profile(self, conc_star):
        """Reduced concentration back to kg/m**3.

        Parameters
        ----------
        conc_star : array-like
            Reduced liquid concentration ``(C - C_mean)/(rho_j - C_mean)``
            [-] at one time: ``num_nodes * num_species`` values cell by
            cell, as the solver holds them, or shape
            ``(num_nodes, num_species)``.

        Returns
        -------
        numpy.ndarray
            Liquid mass concentration ``C`` [kg/m**3] per cell (rows) and
            species (columns), shape ``(num_nodes, num_species)``:
            ``conc_star * (rho_j - conc_mean_init) + conc_mean_init``, with
            ``rho_j`` and ``conc_mean_init`` [kg/m**3] as
            ``set_initial_profiles`` sets them.
        """

        conc_star = np.asarray(conc_star, dtype=float).reshape(
            self.num_nodes, -1)  # [-], cells by species

        return (conc_star * (self.rho_j - self.conc_mean_init)
                + self.conc_mean_init)

    # ------------------------------------------------------------------
    # Results and the outlet cake
    # ------------------------------------------------------------------

    def retrieve_results(self, time: ArrayLike,
                         solver_states: np.ndarray) -> DynamicResult:
        """
        Store the solution, account for the liquid, and hand on the cake.

        Reproduces `SolidLiquidSep.DeliquoringStep.retrieve_results` for this
        unit's uniform cake, under the original's names.

        Parameters
        ----------
        time : array-like
            Integration times [s], shape ``(num_times,)``.
        solver_states : numpy.ndarray
            Reduced saturation and concentration [-] at those times, shape
            ``(num_times, num_nodes * (1 + num_species))``, in this unit's
            solver layout.

        Returns
        -------
        DynamicResult
            The vessel's result, with the original's fields added and
            described in ``di_fstates``: ``z`` [-], the cell centres in
            z/height; ``saturation`` [-], shape ``(num_times, num_nodes)``;
            ``mass_conc``, a dict of concentrations [kg/m**3] per species,
            each of shape ``(num_times, num_nodes)``;
            ``mean_saturation_value`` [-] and ``mass_liquid_removed`` [kg],
            shape ``(num_times,)``; and the final
            ``liquid_initial_adjustment`` [kg],
            ``liquid_initial_adjustment_species`` [kg],
            ``liquid_removed_species`` [kg] and
            ``removal_diagnostics_valid``.

        Raises
        ------
        ValueError
            If a species inventory is not finite or is negative, or the
            retained liquid is not positive [kg]; the original's message.

        Warns
        -----
        RuntimeWarning
            If a species inventory increases beyond float64 roundoff, which
            invalidates the removal diagnostics, as in the original.

        Notes
        -----
        The liquid the cake holds at time t is, per species,
        ``m_j(t) = porosity * cake_vol * sum_i(delta_z_i * S_i(t) * c_ij(t))``
        [kg]. What its pores held at the start, ``m_j(0)``, is accounted
        against what the cake was given, the liquid's ``mass * mass_frac``
        [kg]; the difference is ``liquid_initial_adjustment_species`` [kg]:
        liquid the pores cannot hold at ``saturation_init`` (positive), or
        that the cake lacked (negative). The removal is ``m_j(0) - m_j(t)``,
        so per species given = retained + removed + adjustment, to
        subtraction roundoff. An increase no larger than
        ``REMOVAL_ROUNDOFF_OPERATIONS * num_nodes * LEGACY_EPS * sum_j
        m_j(0)`` [kg] counts as no change and is set to zero; a larger one
        is kept, signed, and makes ``liquid_removed_mass_frac`` NaN.

        Also published on the unit, under the original's names:
        ``timeProf`` [s], ``satProf`` [-], ``concPerSpecies`` and
        ``concPerVolElement`` [kg/m**3], ``massCompPerCakeUnitVolume``
        [kg/m**3 of cake], ``massjPerMassCake`` [kg/kg of cake],
        ``mean_sat`` [-], ``mass_conc`` [kg/m**3] (the final field, cells by
        species), ``liquid_removed`` [kg], ``liquid_removed_species`` [kg],
        ``liquid_removed_mass_frac`` [-], ``liquid_initial_adjustment`` [kg],
        ``liquid_initial_adjustment_species`` [kg] and
        ``removal_diagnostics_valid``.

        Finally the liquid becomes the pore liquid the cake retains,
        ``sum_j m_j`` [kg] at the final time at its mean composition, as the
        original updates its liquid, and the crystal count is kept
        (``conserve_cake_crystals``): the phases are then the outlet cake.
        The original's branch for a liquid on its authoritative
        concentration basis has no counterpart, as this stack's liquid has
        no such basis.
        """

        result = super().retrieve_results(time, solver_states)

        liquid_ref = PhaseRef("liquid", 0)
        liquid = self.Phases.get_phase_from_ref(liquid_ref)
        names = list(liquid.name_species)
        mechanism = self._mechanism

        self.timeProf = np.asarray(time, dtype=float)  # [s]
        num_times = len(self.timeProf)  # [-]

        history = self.build_solver_history(time, solver_states)
        sat_red = np.reshape(
            history[StateKey(mechanism.SATURATION_STATE, liquid_ref)],
            (num_times, self.num_nodes))  # [-]
        conc_star = np.reshape(
            history[StateKey(mechanism.CONCENTRATION_STATE, liquid_ref)],
            (num_times, self.num_nodes, -1))  # [-]

        saturation = self.saturation_profile(sat_red)  # [-], times by cells
        concentration_field = (
            conc_star * (self.rho_j - self.conc_mean_init)
            + self.conc_mean_init)  # [kg/m**3], times by cells by species

        porosity = self.porosity  # [-]
        mass_per_cake_volume = (porosity * saturation[:, :, np.newaxis]
                                * concentration_field)  # [kg/m**3 of cake]
        species_inventory = self.cake_vol * np.einsum(
            'i,tij->tj', self.delta_z, mass_per_cake_volume)  # [kg]
        retained_mass = species_inventory.sum(axis=1)  # [kg]

        if (not np.all(np.isfinite(species_inventory))
                or np.any(species_inventory < 0)
                or np.any(retained_mass <= 0)):
            raise ValueError(
                "Deliquoring requires a finite, positive retained liquid "
                "inventory with nonnegative species masses [kg]")

        # What the cake was given, read before the liquid becomes the
        # retained one below.
        given_species = liquid.mass * np.asarray(liquid.mass_frac)  # [kg]
        adjustment_species = given_species - species_inventory[0]  # [kg]
        self.liquid_initial_adjustment_species = (
            adjustment_species.copy())  # [kg]
        self.liquid_initial_adjustment = float(
            adjustment_species.sum())  # [kg]

        removed_by_time = species_inventory[0] - species_inventory  # [kg]
        removal_roundoff = (REMOVAL_ROUNDOFF_OPERATIONS * len(self.delta_z)
                            * LEGACY_EPS * retained_mass[0])  # [kg]
        self.removal_diagnostics_valid = bool(
            np.all(removed_by_time >= -removal_roundoff))
        if not self.removal_diagnostics_valid:
            warnings.warn(
                "Deliquoring removal diagnostics are invalid: a species "
                "inventory increased beyond numerical roundoff. "
                "Signed removals are retained; removal mass fractions "
                "are NaN.", RuntimeWarning, stacklevel=2)
        roundoff_only = ((removed_by_time < 0)
                         & (removed_by_time >= -removal_roundoff))
        removed_by_time[roundoff_only] = 0  # [kg]
        removed_species = removed_by_time[-1]  # [kg]
        self.liquid_removed_species = removed_species.copy()  # [kg]
        self.liquid_removed = float(removed_species.sum())  # [kg]
        if self.removal_diagnostics_valid:
            self.liquid_removed_mass_frac = np.divide(
                removed_species, self.liquid_removed,
                out=np.zeros_like(removed_species),
                where=self.liquid_removed != 0)  # [-]
        else:
            self.liquid_removed_mass_frac = np.full_like(
                removed_species, np.nan)  # [-], no physical composition
        removed_history = removed_by_time.sum(axis=1)  # [kg]

        concentrations = {
            name: concentration_field[:, :, column]
            for column, name in enumerate(names)}  # [kg/m**3]
        self.mean_sat = saturation @ self.delta_z  # [-]
        self.satProf = saturation  # [-]
        self.concPerSpecies = {
            name: values.copy()
            for name, values in concentrations.items()}  # [kg/m**3]
        self.concPerVolElement = {
            name: values.copy()
            for name, values in concentrations.items()}  # [kg/m**3]
        self.massCompPerCakeUnitVolume = {
            name: mass_per_cake_volume[:, :, column]
            for column, name in enumerate(names)}  # [kg/m**3 of cake]
        # The original's per-species basis: the cake mass counts the pore
        # liquid at the pure density of the species in question.
        self.massjPerMassCake = {
            name: self.massCompPerCakeUnitVolume[name] / (
                (1 - porosity) * self.rho_s
                + porosity * saturation * self.rho_j[column])
            for column, name in enumerate(names)}  # [kg/kg of cake]
        self.mass_conc = concentration_field[-1].copy()  # [kg/m**3]

        published = {
            "z": self.z_centers,  # [-], z/height
            "saturation": saturation,  # [-]
            "mass_conc": concentrations,  # [kg/m**3]
            "mean_saturation_value": self.mean_sat,  # [-]
            "mass_liquid_removed": removed_history,  # [kg]
            "liquid_initial_adjustment":
                self.liquid_initial_adjustment,  # [kg]
            "liquid_initial_adjustment_species":
                adjustment_species.copy(),  # [kg]
            "removal_diagnostics_valid": self.removal_diagnostics_valid,
            "liquid_removed_species":
                self.liquid_removed_species.copy(),  # [kg]
        }

        for name, value in published.items():
            setattr(result, name, value)

        result.di_fstates.update({
            "saturation": {"dim": 1, "units": "", "type": "post"},
            "mass_conc": {"index": names, "dim": len(names),
                          "units": "kg/m**3", "type": "post"},
            "mean_saturation_value": {"dim": 1, "units": ""},
            "mass_liquid_removed": {"dim": 1, "units": "kg", "type": "alg"},
            "liquid_initial_adjustment": {"dim": 1, "units": "kg",
                                          "type": "alg"},
        })

        # The outlet cake: the pore liquid retained, at its mean
        # composition, and the same crystals.
        bulk_fractions = species_inventory[-1] / retained_mass[-1]  # [-]
        liquid.updatePhase(mass_frac=bulk_fractions,
                           mass=float(retained_mass[-1]))  # [-], [kg]
        self.conserve_cake_crystals()

        return result
