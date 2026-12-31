"""Construct input-declared biological processes with native PharmaPy objects.

``build_bioreactor`` converts generic mappings into a ``LiquidPhase``, a
biological ``Mechanism``, and a native ``BatchReactor``,
``SemiBatchReactor`` or ``ContinuousReactor``. Scheduled material operations are applied between
ordinary native ``solve_unit`` calls.
"""

from operator import itemgetter
from functools import partial
import json
from copy import deepcopy
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Union

import numpy as np
from numpy.typing import ArrayLike

from PharmaPy.DataClasses import IntraPhaseProcess, PhaseRef
from PharmaPy.IntegratorBackends import AssimuloBackend, FixedStepBackend, ScipyBackend
from PharmaPy.Metabolic import MetabolicNetworkDefinition
from PharmaPy.Phases_Refactored import LiquidPhase
from PharmaPy.ProcessControl_Refactored import ContinuousVesselController, DefaultContinuousVesselVolume
from PharmaPy.Reactors_Refactored import BatchReactor, SemiBatchReactor, ContinuousReactor
from PharmaPy.Streams_Refactored import LiquidStream

from .mechanisms import ConfiguredRates, PathwayMetabolism, RateReconciledCulture, WorkingVolume, DeclaredStreamDensity
from .input_format import _finite_number, _numeric_vector, normalize_forward_inputs
from .numerical import inventory_limits
from .culture import _validate_references
from .rate_providers import RuleGraphRateProvider
from .construction_checks import consistent_quantity, density_contract, reaction_contract
from .kinetic_units import unit_audit
from .BioreactorUnitConverter import BioreactorUnitConverter
from .thermal import (attach_utility, check_heat_capacity, mixed_temperature,
                      positive_temperature, thermal_options)


_TIME_FACTORS = BioreactorUnitConverter.TIME  # [s per declared time unit]
_REACTORS = {
    "batch": BatchReactor,
    "continuous": ContinuousReactor,
    "fed-batch": SemiBatchReactor,
    "semibatch": SemiBatchReactor,
}


# Continue the incoming balance to the native terminal event.
class _ConstrainedScipyBackend(ScipyBackend):
    """Differentiate on the feasible face of a stationary exhausted pool."""

    def controlled_jacobian(self, num_states):
        """Use native differences tangential to binding inventory constraints.

        Parameters
        ----------
        num_states : int
            Number of packed states.

        Returns
        -------
        callable or None
            Jacobian [state_i/(state_j s)] when controlled differences are enabled.
        """
        jacobian = super().controlled_jacobian(num_states)
        if jacobian is None:
            return None
        return partial(self._face_jacobian, jacobian)

    def _face_jacobian(self, jacobian, time, states):
        """Remove normal probes that switch a depleted pool to a finite sink.

        Parameters
        ----------
        jacobian : callable
            Native controlled differences.
        time : float
            Solver time [s].
        states : ndarray
            Packed native inventories and auxiliary states [state units].

        Returns
        -------
        ndarray
            Tangential Jacobian [state_i/(state_j s)]. Neither the residual
            nor the depletion events are modified. Refill remains unrestricted.
        """
        matrix = jacobian(time, states)
        empty = [j for j in self._material_columns if states[j] == 0. and matrix[j, j] < 0.]
        if empty:
            rates = self._rhs(time, states)  # [state units/s]
            for j in empty:
                if rates[j] == 0.:
                    matrix[:, j] = 0.
        return matrix


class _ReconciledScipyBackend(_ConstrainedScipyBackend):
    """Keep the incoming inventory branch until SciPy locates a depletion root."""

    _depleting = ()

    def _solve_segment(self, unit, start, end, initial, grid, options,
                       rearm_at_tol: Optional[set] = None):
        """Track the positive material columns with native depletion events.

        Parameters
        ----------
        unit : MultiPhaseVessel
            Compiled vessel.
        start, end : float
            Segment endpoints [s].
        initial : ndarray
            Packed initial values [native state units].
        grid : ndarray or None
            Requested output times [s].
        options : dict
            Native solver tolerances and step controls.
        rearm_at_tol : set of int, optional
            Material columns that rearm at full tolerance after depletion.

        Returns
        -------
        tuple
            Native solution and event functions.
        """
        self._depleting = [i for i in self._material_columns if initial[i] > 0.]
        try:
            return super()._solve_segment(
                unit, start, end, initial, grid, options, rearm_at_tol=rearm_at_tol)
        finally:
            self._depleting = ()

    def _scipy_rates(self, unit, time: float, states: np.ndarray) -> np.ndarray:
        """Evaluate the positive-side limit for trial crossings only.

        Parameters
        ----------
        unit : MultiPhaseVessel
            Compiled vessel.
        time : float
            Trial time [s].
        states : ndarray
            Signed trial vector [native state units].

        Returns
        -------
        ndarray
            Coupled rates [native state units/s].
        """
        crossing = [i for i in self._depleting if states[i] <= 0.]
        if crossing:
            # A normal positive float survives the mass-to-amount conversion.
            # Root finding and accepted inventories retain the signed vector.
            states = states.copy()
            states[crossing] = np.finfo(float).tiny  # [kg]
        return super()._scipy_rates(unit, time, states)


# Fixed steps evaluate outlet flow on the grid without adaptive root finding.
class _FixedStepVolumeControl(DefaultContinuousVesselVolume):
    """Keep native volume control and omit only its optional outlet switch."""

    def get_events(self, unit: ContinuousReactor) -> list:
        """Preserve other events for the native fixed-step rejection check.

        Parameters
        ----------
        unit : ContinuousReactor
            Vessel controlled by this outlet.

        Returns
        -------
        list of StateEvent
            Controller events other than the nonterminal outlet-flow hint.
        """
        return [event for event in super().get_events(unit)
                if event.terminal or event.name != 'outlet_flow_sign']


class _FixedStepProfileControl(ContinuousVesselController, _FixedStepVolumeControl):
    """Keep native temperature and level control with the same fixed-step event filter."""


# Validate declarations and convert only explicitly declared physical units.
def _require_keys(mapping, required, name, optional=()):
    """Reject missing and inactive configuration fields at each input boundary.

    Parameters
    ----------
    mapping : object
        Candidate declaration.
    required : Iterable[str]
        Fields that must be present.
    name : str
        Section label for error messages.
    optional : Iterable[str], optional
        Fields that may be present. Default none.

    Raises
    ------
    ValueError
        ``mapping`` is not a mapping, or a required field is missing, or an
        unsupported field is present.
    """
    if not isinstance(mapping, Mapping):
        raise ValueError(f"{name} must be a mapping")
    keys = set(mapping)
    required = set(required)
    allowed = required | set(optional)
    missing = required - keys
    unknown = keys - allowed
    if missing or unknown:
        details = []
        if missing:
            details.append(f"missing {sorted(missing)}")
        if unknown:
            details.append(f"unsupported {sorted(unknown)}")
        raise ValueError(f"{name} has " + " and ".join(details))


def _positive_number(value, name):
    """Validate a strictly positive scalar before conversion.

    Parameters
    ----------
    value : object
        Physical quantity or tolerance in the field's declared units.
    name : str
        Input field for error reporting.

    Returns
    -------
    float
        Validated value in the same units.

    Raises
    ------
    ValueError
        The input is not a finite, positive real number.
    """
    if not _finite_number(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return float(value)


def _quantity_seconds(quantity, name):
    """Convert a ``{'unit', 'value'}`` time quantity to seconds.

    Parameters
    ----------
    quantity : Mapping
        Time quantity with a ``TIME`` unit.
    name : str
        Field label for error messages.

    Returns
    -------
    float
        Duration [s].

    Raises
    ------
    ValueError
        The quantity is malformed, the unit unsupported, or the value is not
        finite and positive.
    """
    if not isinstance(quantity, Mapping) or set(quantity) != {"unit", "value"}:
        raise ValueError(f"{name} must contain exactly unit and value")
    unit = quantity["unit"]
    if unit not in _TIME_FACTORS:
        raise ValueError(f"unsupported {name} time unit {unit!r}")
    value = _positive_number(quantity["value"], name)  # [declared time unit]
    return BioreactorUnitConverter.convert(value, unit, "s")


def _quantity_liters(quantity, name):
    """Convert a ``{'unit', 'value'}`` volume quantity to liters.

    Parameters
    ----------
    quantity : Mapping
        Volume quantity with a ``VOLUME`` unit.
    name : str
        Field label for error messages.

    Returns
    -------
    float
        Volume [L].

    Raises
    ------
    ValueError
        The quantity is malformed, the unit unsupported, or the value is not
        finite and positive.
    """
    if not isinstance(quantity, Mapping) or set(quantity) != {"unit", "value"}:
        raise ValueError(f"{name} must contain exactly unit and value")
    factors = BioreactorUnitConverter.VOLUME
    if quantity["unit"] not in factors:
        raise ValueError(f"unsupported {name} volume unit {quantity['unit']!r}")
    volume = _positive_number(quantity["value"], name)  # [declared volume unit]
    value = BioreactorUnitConverter.convert(volume, quantity["unit"], "L")  # [L]
    if not np.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be finite and positive")
    return value


# Construct native phases and biological mechanisms from normalized inputs.
def _phase(thermo_path, mass_kg, species_amounts, amount_scale, carrier_species,
           temperature_k=298.15, amount_unit=None):
    """Build the native liquid phase from declared initial solute amounts.

    Solute masses are computed from the declared amounts and native molecular
    weights; the carrier (solvent) mass closes the declared total mass.

    Parameters
    ----------
    thermo_path : path-like
        Native thermodynamic JSON file defining the phase species.
    mass_kg : float
        Total initial liquid mass [kg].
    species_amounts : Mapping[str, float]
        Initial amount of every non-carrier species, in ``amount_unit`` or in
        the basis implied by ``amount_scale``.
    amount_scale : float or None
        Factor from the declared amount times ``mw`` [g/mol] to [kg]: ``1e-3``
        for [mol] and ``1e-6`` for [mmol]. Ignored when ``amount_unit`` is set.
    carrier_species : str
        Solvent species name.
    temperature_k : float, optional
        Phase temperature [K]. Default 298.15 K (25 degC), the native reference
        temperature.
    amount_unit : str, optional
        Declared amount unit converted with ``BioreactorUnitConverter``.

    Returns
    -------
    LiquidPhase
        Native phase with the requested composition.

    Raises
    ------
    ValueError
        The mass is not positive, the carrier is absent, species do not match
        the phase solutes, amounts are invalid, or solutes exceed the total mass.
    """
    if not np.isfinite(mass_kg) or mass_kg <= 0.0:
        raise ValueError("initial_mass_kg must be finite and positive")
    with Path(thermo_path).open() as stream:
        thermo_names = tuple(json.load(stream))
    probe = LiquidPhase(
        thermo_path, mass=1.0, temp=temperature_k,
        mass_frac=np.full(len(thermo_names), 1.0 / len(thermo_names)),
        verbose=False,
    )
    names = tuple(probe.name_species)
    if carrier_species not in names:
        raise ValueError(f"carrier species {carrier_species!r} is absent from phase")
    solute_names = tuple(name for name in names if name != carrier_species)
    if set(species_amounts) != set(solute_names):
        raise ValueError(
            "initial species identifiers must exactly match non-solvent phase species"
        )
    amounts = np.asarray([species_amounts[name] for name in solute_names], dtype=float)  # [declared amount unit; amount_scale converts amount x g/mol to kg]
    if not np.isfinite(amounts).all() or np.any(amounts < 0.0):
        raise ValueError("initial species amounts must be finite and nonnegative")
    molecular_weights = np.asarray(  # [g/mol]
        [probe.mw[names.index(name)] for name in solute_names], dtype=float
    )
    solute_mass = (amounts * molecular_weights * amount_scale if amount_unit is None else  # [kg]
                   BioreactorUnitConverter.convert(amounts, amount_unit, 'kg',
                                                  molecular_weight_g_mol=molecular_weights))
    solvent_mass = mass_kg - float(solute_mass.sum())  # [kg]
    if solvent_mass < 0.0:
        raise ValueError("declared solute mass exceeds initial phase mass")
    mass = np.zeros(len(names), dtype=float)  # [kg]
    for name, value in zip(solute_names, solute_mass):
        mass[names.index(name)] = value  # [kg]
    mass[names.index(carrier_species)] = solvent_mass  # [kg]
    phase = LiquidPhase(thermo_path, mass=mass_kg, temp=temperature_k,
                        mass_frac=mass / mass_kg, verbose=False)
    return phase


def _pathway_mechanism(definition, phase, operation, conditions):
    """Build a ``PathwayMetabolism`` mechanism from normalized inputs.

    Parameters
    ----------
    definition : Mapping
        Normalized pathway mechanism declaration.
    phase : LiquidPhase
        Native phase whose solutes must equal the pathway states.
    operation : Mapping
        Case operation section; supplies ``carrier_species``.
    conditions : Mapping[str, float]
        Declared operating conditions.

    Returns
    -------
    PathwayMetabolism
        Configured mechanism.

    Raises
    ------
    ValueError
        States do not match the phase, transport is incomplete, or the flux
        time unit is missing.
    """
    model = dict(definition["model"])
    flux_basis = model.pop('flux_basis', None)
    rule_graph = model.pop('rule_graph', ())
    constants = model.pop('constants', {})
    state = definition["state"]
    phase_species = set(phase.name_species) - {operation["carrier_species"]}
    if set(model["state_ids"]) != phase_species:
        raise ValueError("pathway state_ids must exactly match phase solutes")
    transport = definition.get("transport")
    transfers = () if transport is None else (transport,)
    flux_unit = definition.get("flux_time_unit")
    if flux_unit is None:
        raise ValueError("pathway mechanism must explicitly declare flux_time_unit")
    mechanism = PathwayMetabolism(
        model, state["biomass_kg"], flux_time_unit=flux_unit,
        mass_transfer=transfers, flux_basis=flux_basis,
        rate_provider=definition.get('rate_provider'), rule_graph=rule_graph,
        constants=constants, conditions=conditions,
    )
    return mechanism


def _reconciled_mechanism(definition, conditions):
    """Build a ``RateReconciledCulture`` mechanism from normalized inputs.

    Parameters
    ----------
    definition : Mapping
        Normalized rate-reconciled declaration.
    conditions : Mapping[str, float]
        Declared operating conditions; each must lie within its declared
        ``condition_bounds``.

    Returns
    -------
    RateReconciledCulture
        Configured mechanism.

    Raises
    ------
    ValueError
        A bounded condition is missing, nonfinite or outside its bounds.
    """
    model = dict(definition["model"])
    model["parameters"] = definition["parameters"]
    state = definition["state"]
    network = MetabolicNetworkDefinition.from_mapping(definition["network"])
    for name, limits in model.get("condition_bounds", {}).items():
        if name not in conditions:
            raise ValueError(f"required operating condition {name!r} is absent")
        value = float(conditions[name])  # [declared operating-condition unit]
        lower, upper = map(float, limits)  # [declared operating-condition unit]
        if not np.isfinite(value) or not lower <= value <= upper:
            raise ValueError(
                f"operating condition {name!r} lies outside its declared bounds"
            )
    required_state = ({'biomass_kg': state['biomass_kg'], 'product_g': state['product_g']}
                      if state.get('biomass_kg') is not None else {
        "viable_cells_million": state["viable_cells_million"],
        "dead_cells_million": state["dead_cells_million"],
        "product_g": state["product_g"],
        "ivcd_million_cell_day_per_ml": state["integral"],
    })
    return RateReconciledCulture(
        model, network, required_state, conditions=conditions,
        rate_provider=definition["rate_provider"],
    )


# Keep numerical grids and backend choices separate from physical operations.
def _time_grid(operation, numerics):
    """Build the reporting grid from the runtime and step.

    Parameters
    ----------
    operation : Mapping
        Case operation section with ``runtime``.
    numerics : Mapping
        Case numerics section with ``step``.

    Returns
    -------
    ndarray
        Grid [s] from 0 to the runtime in steps of ``step``; the last point is
        the runtime exactly.
    """
    runtime = _quantity_seconds(operation["runtime"], "runtime")  # [s]
    step = _quantity_seconds(numerics["step"], "step")  # [s]
    count = int(np.floor(runtime / step))
    grid = np.arange(count + 1, dtype=float) * step  # [s]
    if grid[-1] < runtime:
        grid = np.r_[grid, runtime]
    else:
        grid[-1] = runtime
    return grid


def _integrator(numerics, *, reconciled: bool = False, pathway: bool = False):
    """Build the native integrator selected in the case numerics.

    Parameters
    ----------
    numerics : Mapping
        ``backend`` (``'fixed-step'``, ``'scipy'`` or ``'assimulo'``).
        Adaptive solvers require
        ``relative_tolerance`` [-] and ``absolute_tolerance`` [state units]
        and accept ``maximum_step``. SciPy additionally accepts ``method``
        (BDF by default; an existing solve_ivp method) and the paired
        ``jacobian_relative_step`` [-] and ``jacobian_state_scale``
        [state units].
        Optional ``inventory_acceptance`` declares named absolute error budgets
        with units, validated against compiled state metadata before solving.
    reconciled : bool
        Use the positive-side rate limit during SciPy depletion root searches.
    pathway : bool, optional
        Use the constrained Jacobian for a pathway flux model.

    Returns
    -------
    IntegratorBackend
        Existing native backend. Adaptive backends opt into the shared
        inventory-rate feasibility contract instead of the fixed vessel
        limiter horizon. SciPy also locates depletion boundaries; CVode checks
        returned inventories without projecting them to zero.

    Raises
    ------
    ValueError
        The backend is unsupported, or its fields are missing or unknown.
    """
    backend = numerics["backend"]
    if backend == "fixed-step":
        _require_keys(numerics, {"backend", "step"}, "fixed-step numerics")
        return FixedStepBackend()
    if backend in ("scipy", "assimulo"):
        optional = {"maximum_step", "inventory_acceptance"}
        if backend == "scipy":
            optional.update({"method", "jacobian_relative_step", "jacobian_state_scale"})
        _require_keys(
            numerics,
            {"backend", "step", "relative_tolerance", "absolute_tolerance"},
            f"{backend} numerics",
            optional,
        )
        options = {
            "rtol": _positive_number(numerics["relative_tolerance"], "relative_tolerance"),  # [-]
            "atol": _positive_number(numerics["absolute_tolerance"], "absolute_tolerance"),  # [native state units]
        }
        if "maximum_step" in numerics:
            options["max_step" if backend == "scipy" else "maxh"] = _quantity_seconds(  # [s]
                numerics["maximum_step"], "maximum_step"
            )
        for name in ("jacobian_relative_step", "jacobian_state_scale"):
            if name in numerics:
                value = numerics[name]  # [-] relative step or [native state units] scale
                if name == 'jacobian_state_scale' and np.ndim(value):
                    value = _numeric_vector(value, name)
                    if np.any(value <= 0.):
                        raise ValueError(f'{name} must be positive')
                else:
                    value = _positive_number(value, name)
                options[name] = value
        if backend == "assimulo":
            # Native CVode's continuous reporting retains every requested row;
            # otherwise Assimulo 3.4.3 can omit a point near the final step.
            options['report_continuously'] = True
            return AssimuloBackend(options, inventory_boundaries=True)
        method = numerics.get("method", "BDF")
        if method not in ("BDF", "Radau", "LSODA", "RK45", "RK23", "DOP853"):
            raise ValueError("scipy method must be BDF, Radau, LSODA, RK45, RK23 or DOP853")
        backend_type = _ReconciledScipyBackend if reconciled else ScipyBackend
        if pathway:
            backend_type = _ConstrainedScipyBackend
        return backend_type(options, method=method, inventory_boundaries=True)
    raise ValueError(f"unsupported native bioreactor backend {backend!r}")


# Normalize scheduled operations and their physical material handoffs.
def _event_time_seconds(event, time_unit):
    """Return a recipe event time in seconds.

    Parameters
    ----------
    event : Mapping
        Recipe event with ``time`` (number or ``{'unit', 'value'}``).
    time_unit : str or None
        Explicit recipe time unit for numeric times; None requires a quantity
        with its own unit on every event.

    Returns
    -------
    float
        Event time [s].

    Raises
    ------
    ValueError
        No time is declared, or the time is negative or nonfinite.
    """
    if "time" in event:
        quantity = event['time']
        if isinstance(quantity, Mapping):
            _require_keys(quantity, {'unit', 'value'}, 'event time')
            time_unit, quantity = quantity['unit'], quantity['value']
    else:
        raise ValueError("recipe event must declare time")
    if time_unit is None:
        raise ValueError('recipe.time_unit is required for numeric event times')
    if not _finite_number(quantity) or quantity < 0.0:
        raise ValueError("recipe event time must be finite and nonnegative")
    return BioreactorUnitConverter.convert(quantity, time_unit, 's')


def _ordered_events(events, time_unit) -> list:
    """Order physical operations by time, retaining recipe order for ties.

    Parameters
    ----------
    events : sequence
        Normalized recipe operations.
    time_unit : str or None
        Default time unit for bare event times.

    Returns
    -------
    list
        Pairs of time [s] and operation.
    """
    return sorted(((_event_time_seconds(event, time_unit), event) for event in events),
                  key=itemgetter(0))


def _normalize_event(event, phase):
    """Validate canonical recipe fields and convert explicit quantities once.

    Parameters
    ----------
    event : Mapping
        Recipe event. ``volume``, ``volume_flow`` and ``density`` quantities
        become ``volume_l`` [L], ``volume_l_h`` [L/h] and ``density_kg_l``
        [kg/L]; feed concentrations become ``concentrations_mmol_l`` [mmol/L].
    phase : LiquidPhase
        Native phase supplying species names and ``mw`` [g/mol].

    Returns
    -------
    dict
        Event with null fields removed and quantities converted.

    Raises
    ------
    ValueError
        Fields are unknown, required quantities are missing, species names or
        feed volume bases are invalid, or a target_concentration event lacks
        working-volume.
        Unit-suffixed legacy inputs require explicit migration.
    """
    fields = {
        'sample': ({'volume'}, set()),
        'feed': ({'volume', 'concentrations'}, {'composition', 'volume_basis', 'density', 'temperature_k'}),
        'flow': ({'volume_flow'}, {'inlet', 'concentrations', 'density', 'composition', 'temperature_k'}),
        'stock_to_target': ({'concentrations', 'target_species', 'target_concentration'},
                            {'composition', 'density', 'temperature_k'}),
        'target_concentration': ({'target_species', 'target_concentration'}, set()),
    }
    if not isinstance(event, Mapping) or event.get('event_type') not in fields:
        raise ValueError('recipe event_type must name a supported material operation')
    if (event['event_type'] == 'target_concentration'
            and phase.get_mechanism(WorkingVolume) is None):
        raise ValueError('target_concentration requires working-volume; use stock_to_target '
                         'or a volume-defined feed for native-volume additions')
    required, optional = fields[event['event_type']]
    _require_keys(event, {'time', 'event_type'} | required, 'recipe event', optional)
    if any(event[key] is None for key in required):
        raise ValueError('required recipe event quantities cannot be null')
    event = {key: value for key, value in event.items() if value is not None}
    if event['event_type'] == 'feed':
        event.setdefault('volume_basis', 'solution')
        if event['volume_basis'] not in ('carrier', 'solution'):
            raise ValueError('feed volume_basis must be carrier or solution')
    for name, normalized, target in (('volume', 'volume_l', 'L'),
                                     ('volume_flow', 'volume_l_h', 'L/h'),
                                     ('density', 'density_kg_l', 'kg/L')):
        if name in event:
            quantity = event.pop(name)
            _require_keys(quantity, {'unit', 'value'}, name)
            if not _finite_number(quantity['value']):
                raise ValueError(f'{name} must be a finite number')
            event[normalized] = BioreactorUnitConverter.convert(quantity['value'], quantity['unit'], target)
    names = list(phase.name_species)
    if 'concentrations' in event:
        declaration = event.pop('concentrations')
        _require_keys(declaration, {'unit', 'values'}, 'feed concentrations')
        unit, values = declaration['unit'], declaration['values']
        if not isinstance(values, Mapping) or set(values) - set(names):
            raise ValueError('feed concentrations must name phase species')
        if not all(_finite_number(value) for value in values.values()):
            raise ValueError('feed concentrations must be finite numbers')
        event['concentrations_mmol_l'] = {  # [mmol/L]
            name: BioreactorUnitConverter.convert(value, unit, 'mmol/L',
                                                  molecular_weight_g_mol=phase.mw[names.index(name)])
            for name, value in values.items()}
    if 'target_concentration' in event:
        declaration = event.pop('target_concentration')
        _require_keys(declaration, {'unit', 'value'}, 'target concentration')
        if not _finite_number(declaration['value']):
            raise ValueError('target concentration must be a finite number')
        species = event['target_species']
        if species not in names:
            raise ValueError('target concentration must name a phase species')
        event['target_concentration_mmol_l'] = BioreactorUnitConverter.convert(  # [mmol/L]
            declaration['value'], declaration['unit'], 'mmol/L',
            molecular_weight_g_mol=phase.mw[names.index(species)])

    return event


# Build feed compositions before applying material and sensible-heat events.
def _feed_composition(event):
    """Validate completeness metadata without inventing unreported nutrients.

    Parameters
    ----------
    event : Mapping
        Recipe event with optional ``composition`` and
        ``concentrations_mmol_l`` [mmol/L].

    Returns
    -------
    str
        ``'supplied'``, ``'nutrient-free'``, ``'unknown'`` or
        ``'unspecified'``.

    Raises
    ------
    ValueError
        The status is unsupported or inconsistent with the declared
        concentrations, or concentrations are negative or nonfinite.
    """
    status = event.get("composition", "unspecified")
    if status not in {"supplied", "nutrient-free", "unknown", "unspecified"}:
        raise ValueError("feed composition must be supplied, nutrient-free, or unknown")
    if "composition" in event and event["event_type"] not in {"feed", "stock_to_target", "flow"}:
        raise ValueError("composition applies only to feed and stock additions")
    concentrations = event.get("concentrations_mmol_l", {})  # [mmol/L]
    if not isinstance(concentrations, Mapping) or any(
            not np.isfinite(float(x)) or float(x) < 0. for x in concentrations.values()):
        raise ValueError("feed concentrations must be a mapping of finite nonnegative values")
    if status == "nutrient-free" and any(float(x) != 0. for x in concentrations.values()):
        raise ValueError("nutrient-free additions cannot contain declared solutes")
    if status == "supplied" and not concentrations:
        raise ValueError("supplied composition requires concentrations; use nutrient-free for solvent")
    return status



def _apply_material_event(phase: LiquidPhase, event: Mapping,
                          carrier_density_kg_l: float, carrier_species: str,
                          nonisothermal: bool = False) -> None:
    """Apply one scheduled feed, sample or target addition to the phase.

    Parameters
    ----------
    phase : LiquidPhase
        Native phase, updated in place.
    event : Mapping
        Normalized event: ``feed``, ``sample``, ``stock_to_target`` or
        ``target_concentration``.
    carrier_density_kg_l : float
        Carrier density [kg/L], unless the event declares ``density_kg_l``.
    carrier_species : str
        Solvent species name.
    nonisothermal : bool, optional
        Conserve sensible enthalpy for additions when True. Default False
        preserves historical isothermal event handling.

    Raises
    ------
    ValueError
        The event is unsupported or malformed, a quantity is invalid, or an
        addition is inconsistent with the declared density, or the incoming
        liquid has invalid heat capacity during energy accounting.

    Notes
    -----
    Feeds add ``C V mw 1e-6`` [kg] per solute (mmol/L x L x g/mol x 1e-6
    kg/mg). A ``carrier`` volume basis adds the carrier mass for the full
    volume and the solute volume at carrier density; a ``solution`` basis
    subtracts solute mass from the solution mass. Samples remove the same
    volume fraction from every species and from mechanism extensive states.
    Stock additions assume constant density and additive volumes,
    ``n + C_s dV = C_t (V + dV)``.
    """
    _feed_composition(event)
    carrier_density_kg_l = float(event.get("density_kg_l", carrier_density_kg_l))  # [kg/L]
    if not np.isfinite(carrier_density_kg_l) or carrier_density_kg_l <= 0.:
        raise ValueError("feed density_kg_l must be finite and positive")
    initial_mass = np.asarray(phase.mass_j, dtype=float).copy()  # [kg]
    initial_temperature = float(phase.temp)  # [K]
    feed_temperature = positive_temperature(event.get("temperature_k", initial_temperature))  # [K]
    mass = initial_mass.copy()  # [kg]
    volume_increment_l = 0.  # [L]
    names = tuple(phase.name_species)
    event_type = event["event_type"]
    if event_type == 'sample':
        _require_keys(event, {'time', 'event_type', 'volume_l'}, 'sample event')
        withdrawn = BioreactorUnitConverter.convert(event['volume_l'], 'L', 'm3')  # [m3]
        if withdrawn < 0. or withdrawn >= phase.vol:
            raise ValueError('sample volume must be nonnegative and smaller than liquid volume')
        fraction = 1. - withdrawn / phase.vol  # [-]
        mass *= fraction
        for mechanism in phase.mechanisms:
            for name in getattr(mechanism, 'extensive_states', ()):
                setattr(mechanism, name, getattr(mechanism, name) * fraction)
        volume_increment_l = -float(event['volume_l'])  # [L]
    elif event_type == "feed":
        _require_keys(
            event, {"time", "event_type", "volume_l", "concentrations_mmol_l"},
            "feed event",
            optional={"composition", "volume_basis", "density_kg_l", "temperature_k"},
        )
        volume_l = float(event["volume_l"])  # [L]
        if not np.isfinite(volume_l) or volume_l < 0.0:
            raise ValueError("feed volume_l must be finite and nonnegative")
        concentrations = event["concentrations_mmol_l"]  # [mmol/L]
        unknown = set(concentrations) - set(names)
        if unknown:
            raise ValueError(f"feed references unknown species {sorted(unknown)}")
        solute_mass = 0.  # [kg]
        for species, concentration in concentrations.items():
            concentration = float(concentration)  # [mmol/L]
            if not np.isfinite(concentration) or concentration < 0.0:
                raise ValueError("feed concentrations must be finite and nonnegative")
            index = names.index(species)
            addition = BioreactorUnitConverter.convert(  # [kg]
                concentration * volume_l, 'mmol', 'kg',
                molecular_weight_g_mol=phase.mw[index])
            mass[index] += addition
            solute_mass += addition
        basis = event['volume_basis']
        carrier_mass = volume_l * carrier_density_kg_l  # [kg]
        if basis == "solution":
            if carrier_species in concentrations:
                raise ValueError("solution feed concentrations must exclude the carrier")
            carrier_mass -= solute_mass
            if carrier_mass < 0.:
                raise ValueError("feed solute mass exceeds declared solution density")
        mass[names.index(carrier_species)] += carrier_mass
        volume_increment_l = volume_l  # [L]
        if basis == "carrier":
            volume_increment_l += solute_mass / carrier_density_kg_l
    elif event_type == "stock_to_target":
        _require_keys(
            event, {"time", "event_type", "concentrations_mmol_l",
                    "target_species", "target_concentration_mmol_l"},
            "stock-to-target event",
            optional={"composition", "density_kg_l", "temperature_k"},
        )
        concentrations = event["concentrations_mmol_l"]  # [mmol/L]
        if set(concentrations) - (set(names) - {carrier_species}):
            raise ValueError("stock must reference known non-carrier species")
        species = event["target_species"]
        if species not in concentrations:
            raise ValueError("target species must be present in stock")
        stock = np.zeros(len(names))  # [mmol/L]
        for name, value in concentrations.items():
            stock[names.index(name)] = float(value)  # [mmol/L]
        target = float(event["target_concentration_mmol_l"])  # [mmol/L]
        index = names.index(species)
        if (not np.isfinite(stock).all() or np.any(stock < 0.0)
                or not np.isfinite(target) or target < 0.0
                or stock[index] <= target):
            raise ValueError("stock concentrations must be nonnegative and exceed the target")
        stock_mass = BioreactorUnitConverter.convert(  # [kg/L] of stock
            stock, 'mmol/L', 'kg/L', molecular_weight_g_mol=phase.mw)
        carrier_mass = carrier_density_kg_l - stock_mass.sum()  # [kg/L] of stock
        if carrier_mass < 0.0:
            raise ValueError("stock solute mass exceeds declared solution density")
        stock_mass[names.index(carrier_species)] = carrier_mass  # [kg/L]
        # Constant-density, additive-volume mixing: n + Cs*dV = Ct*(V + dV).
        initial_volume_l = BioreactorUnitConverter.convert(phase.vol, 'm3', 'L')  # [L]
        current_mmol = BioreactorUnitConverter.convert(  # [mmol]
            mass[index], 'kg', 'mmol', molecular_weight_g_mol=phase.mw[index])
        deficit = target * initial_volume_l - current_mmol  # [mmol]
        if deficit <= 0. or consistent_quantity(target * initial_volume_l, current_mmol):
            return
        volume_l = deficit / (stock[index] - target)  # [L]
        mass += stock_mass * volume_l
        volume_increment_l = volume_l  # [L]
    elif event_type == "target_concentration":
        _require_keys(
            event,
            {"time", "event_type", "target_species",
             "target_concentration_mmol_l"},
            "target-concentration event",
        )
        species = event["target_species"]
        if species not in names:
            raise ValueError(f"target references unknown species {species!r}")
        target = float(event["target_concentration_mmol_l"])  # [mmol/L]
        if not np.isfinite(target) or target < 0.0:
            raise ValueError("target concentration must be finite and nonnegative")
        index = names.index(species)
        volume_l = BioreactorUnitConverter.convert(phase.vol, 'm3', 'L')  # [L]
        current_mmol = BioreactorUnitConverter.convert(  # [mmol]
            mass[index], 'kg', 'mmol', molecular_weight_g_mol=phase.mw[index])
        addition_mmol = target * volume_l - current_mmol  # [mmol]
        if consistent_quantity(target * volume_l, current_mmol):
            return
        if addition_mmol < 0.0:
            raise ValueError(
                f"target concentration for {species} cannot be reached by addition"
            )
        mass[index] += BioreactorUnitConverter.convert(
            addition_mmol, 'mmol', 'kg', molecular_weight_g_mol=phase.mw[index])
    else:
        raise ValueError(f"unsupported material event {event_type!r}")
    volume = phase.get_mechanism(WorkingVolume)
    volume_increment_m3 = BioreactorUnitConverter.convert(volume_increment_l, 'L', 'm3')  # [m3]
    if volume is None and volume_increment_l > 0.:
        trial = deepcopy(phase)
        trial.updatePhase(mass_j=mass)
        expected_volume = phase.vol + volume_increment_m3  # [m3]
        if not consistent_quantity(float(trial.vol), float(expected_volume),
                                   operations=phase.num_species + 8):
            raise ValueError("addition density disagrees with native additive volume; supply consistent properties or select working-volume")
    # Validate the incoming liquid and solve the mixing balance before adding it.
    temperature = None
    if nonisothermal and event_type != "sample":
        temperature = mixed_temperature(phase, initial_temperature, mass - initial_mass,
                                        feed_temperature, initial_mass=initial_mass)  # [K]
    if volume is not None:
        volume.set_volume(volume.get_volume() + volume_increment_m3)
    phase.updatePhase(mass_j=mass)
    if temperature is not None:
        phase.updatePhase(temp=temperature)




# Preserve saved-time and event-side reporting contracts.
def _report_grid(time_grid, report_times, fixed_step):
    """Merge requested report times into the native output grid.

    Parameters
    ----------
    time_grid : ndarray
        Native reporting grid [s], strictly increasing.
    report_times : array_like or None
        Additional absolute reporting times [s], such as measurement sampling
        times. Order and repetition are irrelevant.
    fixed_step : bool
        True when the integrator is ``FixedStepBackend``, whose grid defines the
        numerical method rather than only the reported samples.

    Returns
    -------
    ndarray
        Strictly increasing grid [s]. Only exactly equal times are merged;
        nearby distinct observations retain their requested coordinates.

    Raises
    ------
    ValueError
        Times must be a numeric scalar or vector. A time is nonfinite or
        outside the grid, or, for fixed-step
        propagation, does not coincide with a grid point. Inserting a point
        there would change the step sequence and therefore the solution.
    """
    if report_times is None:
        return time_grid
    requested = np.asarray(report_times, dtype=object)  # [s] preserve mixed Boolean entries
    times = _numeric_vector(np.atleast_1d(requested), 'report times')  # [s]
    if np.any(times < time_grid[0]) or np.any(times > time_grid[-1]):
        raise ValueError("report times must lie within the simulated time grid")
    new = np.setdiff1d(times, time_grid)  # [s], exact identity preserves distinct observations
    if fixed_step and new.size:
        raise ValueError("fixed-step report times must coincide with the time grid; "
                         "change numerics.step or use the scipy backend")
    return np.union1d(time_grid, new)


# Coordinate native segment solves and scheduled state transitions.
@dataclass
class NativeBioreactorAssembly:
    """Hold a native reactor and the input-declared schedule used to solve it.

    Attributes
    ----------
    unit : BatchReactor, SemiBatchReactor or ContinuousReactor
        Native reactor.
    phase : LiquidPhase
        Reactor liquid phase.
    mechanism : Mechanism
        Biological mechanism.
    time_grid : ndarray
        Reporting grid [s].
    events : tuple of dict
        Normalized recipe events.
    event_time_unit : str or None
        Default unit for numeric event times.
    carrier_density_kg_l : float
        Carrier density [kg/L].
    carrier_species : str
        Solvent species name.
    require_complete_inputs : bool
        Reject additions with unknown composition.
    thermo_path : str
        Native thermodynamic file, used to build inlet streams.
    inventory_acceptance : dict, optional
        Named absolute negative-error budgets with explicit units. Omission
        uses the default budgets. Accepted solver output is preserved.
    construction : dict
        Initial assumptions, defaults, physical-basis declarations and numerical
        settings. Returned by input_audit as a defensive copy; this records
        construction, not subsequent mutations of native objects.
    """

    unit: object
    phase: LiquidPhase
    mechanism: object
    time_grid: np.ndarray
    events: tuple
    event_time_unit: Optional[str]
    carrier_density_kg_l: float
    carrier_species: str
    require_complete_inputs: bool = False
    thermo_path: str = ''
    _inlets: dict = field(default_factory=dict, repr=False)
    inventory_acceptance: Optional[dict] = None
    construction: dict = field(default_factory=dict)
    _reset_required: bool = field(default=False, init=False, repr=False)
    _applied_endpoint_time: Optional[float] = field(default=None, init=False, repr=False)  # [s]

    def reset(self) -> None:
        """Restore initial inventories and clear the assembly's scheduled inlets."""
        self._inlets.clear()
        self.unit.inlet_connections = []
        volume = self.phase.get_mechanism(WorkingVolume)
        if volume is not None:
            volume.inlet_connections = ()
            volume.volume_rate = 0.  # [m3/s]
        self.unit.reset()
        self._reset_required = False
        self._applied_endpoint_time = None  # [s]

    def _set_inlet(self, event: Mapping) -> None:
        """Start, change or stop one continuous inlet flow.

        Parameters
        ----------
        event : Mapping
            ``flow`` event with ``volume_l_h`` [L/h] and optional ``inlet`` name,
            ``concentrations_mmol_l`` [mmol/L], ``density_kg_l`` [kg/L],
            ``composition`` and ``temperature_k`` [K]. An omitted temperature
            uses the liquid temperature when the flow event is applied.

        Raises
        ------
        ValueError
            The reactor does not support continuous inlets, the flow is negative, the inlet name is
            invalid, solutes are unknown, or the composition exceeds the declared
            density, disagrees with the native volume, or has invalid heat
            capacity during energy accounting.
        """
        _require_keys(event, {'time', 'event_type', 'volume_l_h'}, 'flow event',
                      {'inlet', 'concentrations_mmol_l', 'density_kg_l', 'composition', 'temperature_k'})
        if not isinstance(self.unit, (SemiBatchReactor, ContinuousReactor)):
            raise ValueError('continuous feed requires fed-batch or continuous operation')
        flow = BioreactorUnitConverter.convert(event['volume_l_h'], 'L/h', 'm3/s')  # [m3/s]
        if flow < 0.:
            raise ValueError('inlet flow must be nonnegative')
        name = event.get('inlet', 'inlet')
        if not isinstance(name, str) or not name.strip():
            raise ValueError('inlet identifier must be a nonempty string')
        if flow == 0.:
            if name not in self._inlets:
                raise ValueError(f"cannot stop unknown inlet {name!r}")
            del self._inlets[name]
        else:
            names = list(self.phase.name_species)
            concentrations = event.get('concentrations_mmol_l', {})  # [mmol/L]
            if set(concentrations) - (set(names) - {self.carrier_species}):
                raise ValueError('inlet solutes must name non-carrier phase species')
            density = BioreactorUnitConverter.convert(  # [kg/m3]
                event.get('density_kg_l', self.carrier_density_kg_l), 'kg/L', 'kg/m3')
            conc = BioreactorUnitConverter.convert(  # [kg/m3]
                [concentrations.get(n, 0.) for n in names], 'mmol/L', 'kg/m3',
                molecular_weight_g_mol=self.phase.mw)
            if density <= 0. or np.any(conc < 0.) or conc.sum() > density:
                raise ValueError('invalid inlet concentrations or solution density')
            conc[names.index(self.carrier_species)] = density - conc.sum()  # [kg/m3]
            stream = LiquidStream(self.thermo_path, mass_flow=density*flow,
                                  mass_frac=conc/density,
                                  temp=positive_temperature(event.get("temperature_k", self.phase.temp)))
            if (self.phase.get_mechanism(DeclaredStreamDensity) is not None
                    or self.phase.get_mechanism(WorkingVolume) is not None):
                stream.mechanisms = [DeclaredStreamDensity(density)]
            if (self.phase.get_mechanism(WorkingVolume) is None
                    and not consistent_quantity(float(stream.vol_flow), float(flow),
                                                operations=self.phase.num_species + 8)):
                raise ValueError('inlet density disagrees with native volume; supply consistent properties or select working-volume')
            if self.unit.has_energy_balance:
                check_heat_capacity(stream, "feed")
            self._inlets[name] = (stream, flow)
        self.unit.inlet_connections = []
        if self._inlets:
            self.unit.Inlet = [stream for stream, _ in self._inlets.values()]
        volume = self.phase.get_mechanism(WorkingVolume)
        if volume is not None:
            volume.inlet_connections = tuple(self.unit.inlet_connections)
            volume.volume_rate = sum(flow for _, flow in self._inlets.values())  # [m3/s]

    def _schedule(self) -> list:
        """Normalize event instants once for consistent auditing and execution.

        Returns
        -------
        list
            Pairs of time [s] and event, including both run endpoints.
            Exact simultaneous events retain recipe order; nearby distinct
            events remain distinct. Only the current solve window is returned.

        Notes
        -----
        Construction validates every event against the declared runtime. A
        continuation may narrow ``time_grid``; future validated events remain
        in the recipe for later solves rather than becoming invalid inputs.
        """
        return [(time, event) for time, event in _ordered_events(self.events, self.event_time_unit)
                if self.time_grid[0] <= time <= self.time_grid[-1]]

    def input_audit(self) -> dict:
        """Report construction assumptions and missing feed composition.

        Returns
        -------
        dict
            ``feed_composition`` (``'COMPLETE'`` or ``'INCOMPLETE'``) and the list
            of in-window additions with unknown composition (``time_s`` [s]).
            ``construction`` records initial model choices and qualification
            scopes; it is independent of subsequent solver state mutations.
        """
        return self._input_audit(self._schedule())

    def _input_audit(self, scheduled) -> dict:
        """Check the composition of additions in a selected schedule.

        Parameters
        ----------
        scheduled : iterable
            Pairs of time [s] and normalized operation.

        Returns
        -------
        dict
            Construction assumptions and incompletely specified additions.
        """
        incomplete = []
        for time, event in scheduled:  # [s], operation
            if event['event_type'] not in {'feed', 'stock_to_target', 'flow'}:
                continue
            if event.get('volume_l_h') == 0.:
                continue
            composition = _feed_composition(event)
            if composition in {'unknown', 'unspecified'}:
                incomplete.append(dict(time_s=time, composition=composition))
        return {"feed_composition": "INCOMPLETE" if incomplete else "COMPLETE",
                "incomplete_additions": incomplete, 'construction': deepcopy(self.construction)}

    def balance_report(self, histories, **evidence) -> dict:
        """Apply the existing inventory ledger audit to this assembly.

        Parameters
        ----------
        histories : sequence
            Accepted native histories, masses [kg] and times [s].
        **evidence : dict
            Independently supplied ledger [kg/s], jumps [kg], integration-error
            bounds [kg], budgets [kg], and optional invariant coefficients and
            budgets in the units documented by ``diagnostics.inventory_report``.

        Returns
        -------
        dict
            Existing passed/failed/unresolved/not-assessable accounting report.
            Missing sources or composition are never inferred from endpoints.

        Raises
        ------
        ValueError
            Ledger shapes, signs, units-by-contract, invariant definitions, or
            budgets are invalid, as validated by ``diagnostics.inventory_report``.
        """
        from .diagnostics import inventory_report
        return inventory_report(self, histories, **evidence)

    def _apply_event(self, event: Mapping) -> None:
        """Apply one operation in declared order using existing material tools.

        Parameters
        ----------
        event : Mapping
            Normalized material or flow event with its declared units.

        Raises
        ------
        ValueError
            The existing event implementation rejects an infeasible operation.
        """
        if event['event_type'] == 'flow':
            self._set_inlet(event)
        else:
            _apply_material_event(self.phase, event, self.carrier_density_kg_l,
                                  self.carrier_species, nonisothermal=self.unit.has_energy_balance)
            self.mechanism.thermal_temperature(self.phase)

    def diagnostics(self, histories: tuple, *, depletion_tolerance_mmol: float = 1e-9) -> dict:
        """Inspect saved inventories; no additional reactor solves or rate changes.

        Parameters
        ----------
        histories : tuple
            Native results returned by ``solve``. The feed audit includes
            operations whose post-event state appears in these histories.
        depletion_tolerance_mmol : float, optional
            Amount at or below which a previously positive species counts as
            depleted [mmol]. Default 1e-9 mmol. This is a reporting threshold
            only; it changes no rate or constraint, so set it below the
            smallest inventory considered physically meaningful.

        Returns
        -------
        dict
            Input audit, conservation audit, last optimization diagnostics, volume
            basis, first depletion of each species, and, for rate-reconciled
            cultures, population rates and structural dependency hints.

        Raises
        ------
        ValueError
            The tolerance is invalid or a history contains nonfinite inventories.
        """
        from .diagnostics import _boundary_rows, _segments

        if not _finite_number(depletion_tolerance_mmol) or depletion_tolerance_mmol < 0.:
            raise ValueError("depletion tolerance must be finite and nonnegative")
        names = tuple(self.phase.name_species)
        segments = _segments(histories, 'mass_j_liquid0', names)
        boundaries = _boundary_rows(histories, segments)
        recipe = _ordered_events(self.events, self.event_time_unit)
        report = self._input_audit((time, event) for time, event in recipe
                                   if (time, 'post') in boundaries)
        seen_positive, depleted = set(), {}
        for times, masses in segments:
            amounts = BioreactorUnitConverter.convert(  # [mmol]
                masses, 'kg', 'mmol', molecular_weight_g_mol=self.phase.mw)
            for time, row in zip(times, amounts):
                for name, amount in zip(names, row):
                    if name == self.carrier_species:
                        continue
                    if amount > depletion_tolerance_mmol:
                        seen_positive.add(name)
                    elif name in seen_positive and name not in depleted:
                        depleted[name] = dict(species=name, first_depletion_time_s=float(time),
                                              amount_mmol=float(amount))
        report["conservation"] = self.mechanism.audit_conservation()
        solution = getattr(self.mechanism, 'last_solution', None)
        report['optimization'] = None if solution is None else solution.diagnostics()
        report['optimization_scope'] = 'Last evaluated closure only; not a trajectory-wide feasibility audit.'
        report['volume_basis'] = ('Working volume: declared inlet flows and scheduled material operations.'
                                  if self.phase.get_mechanism(WorkingVolume) is not None else
                                  'Native phase mass and density; biological state inventories are separate.')
        if isinstance(self.mechanism, RateReconciledCulture):
            network = self.mechanism.network
            outputs = self.mechanism.definition.kinetic_outputs
            report['population_rates'] = self.mechanism.last_population_rates
            report['population_rates_scope'] = 'Last rate evaluation only, not a trajectory-wide audit.'
            provider = self.mechanism.last_provider_result
            report['kinetics_validity'] = (None if provider is None else dict(
                provider=provider.provider_id, inside_validity_domain=provider.inside_validity_domain))
            mapped = {item['reaction'] for item in self.mechanism.definition.exchange_mappings}
            mapped.update((self.mechanism.definition.product_mapping['reaction'],
                           outputs.get('growth_reaction')))
            report['tie_break_reactor_reactions'] = ([] if solution is None or solution.tie_break is None else
                [name for name in solution.tie_break['changed_reactions'] if name in mapped])
            for name, item in depleted.items():
                exchanges = [mapping["reaction"] for mapping in self.mechanism.definition.exchange_mappings
                             if mapping["species"] == name]
                metabolites = {metabolite for reaction in network.reactions
                               if reaction.reaction_id in exchanges
                               for metabolite in reaction.stoichiometry}
                item["mapped_exchanges"] = exchanges
                item["potential_consuming_reactions"] = [
                    reaction.reaction_id for reaction in network.reactions
                    if reaction.reaction_id not in network.exchange_reaction_ids
                    and any((coefficient < 0. and reaction.upper_bound > 0.)
                            or (coefficient > 0. and reaction.lower_bound < 0.)
                            for metabolite, coefficient in reaction.stoichiometry.items()
                            if metabolite in metabolites)]
        report["depletions"] = list(depleted.values())
        report["depletion_scope"] = (
            "First recorded depletion after a positive inventory; times have output-grid resolution. "
            "Reaction dependencies are structural possibilities, not proof of active flux limitation.")
        return report

    def _snapshot(self, time: float, side: str):
        """Record one event side through the native result pipeline.

        Parameters
        ----------
        time : float
            Endpoint time [s].
        side : str
            Position before (pre) or after (post) the operation.

        Returns
        -------
        DynamicResult
            One native row with the current inventories [kg] and volume [m3].
        """
        state = self.unit.complete_state({}, time)  # [native state units]
        packed = self.unit.solver_state_collection.pack(state)  # [native state units]
        result = self.unit.retrieve_results(np.array([time]), packed[None, :])
        result.event_side = side
        return result

    def solve(self, *, verbose: bool = False,
              report_times: Optional[ArrayLike] = None) -> tuple:
        """Execute scheduled operations between native reactor solves.

        Parameters
        ----------
        verbose : bool, optional
            Print solver and audit messages. Default False.
        report_times : array_like, optional
            Extra absolute reporting times [s], such as measurement sampling
            times, merged into the native grid. Adaptive SciPy steps are not
            changed by reporting; fixed-step grids must already contain them.

        Returns
        -------
        tuple
            Native results, one per interval between scheduled events. A time
            equal to an event time appears at the end of one result (pre-event)
            and the start of the next (post-event).

        Raises
        ------
        ValueError
            Complete inputs are required and an addition has unknown
            composition, an operation is infeasible, or report times are invalid.
        RuntimeError
            A previous solve failed. Call ``reset()`` before retrying.

        Notes
        -----
        Event coordinates use physical declarations, independently of output
        spacing. Only exactly equal event times share an instant; recipe order
        is preserved within that instant.
        One-point results retain the initial state before material operations
        and the final state after terminal operations. Adjacent solve windows
        share an endpoint only when the prior window completed and applied its
        terminal events; an event-stopped window leaves coincident events
        pending for continuation. Call reset before replaying.
        """
        if self.unit.result is not None and self.time_grid[0] != self.unit.elapsed_time:
            raise RuntimeError("Continue from the last endpoint or call reset() before replaying.")
        if self._reset_required:
            raise RuntimeError("Incomplete solve. Call reset() before retrying.")
        audit = self.input_audit()
        if self.require_complete_inputs and audit["incomplete_additions"]:
            raise ValueError("complete feed compositions are required; unknown or unspecified additions remain")
        if verbose and audit["incomplete_additions"]:
            print("Incomplete feed composition: only declared solutes will be added.")
        time_grid = _report_grid(self.time_grid, report_times,
                                 isinstance(self.unit.integrator, FixedStepBackend))  # [s]
        if not self.unit.integrator._compiled:
            self.unit.compile_integrator(verbose=False)
        if self.inventory_acceptance is not None:
            self.unit.integrator.inventory_limits = inventory_limits(self.unit, self.inventory_acceptance)
        scheduled = self._schedule()
        initial_time = float(time_grid[0])  # [s]
        if (self.unit.result is not None
                and self.unit.elapsed_time == initial_time
                and self._applied_endpoint_time == initial_time):
            # The previous window already applied its terminal events.
            scheduled = [(time, event) for time, event in scheduled if time > initial_time]
        final_time = float(time_grid[-1])  # [s]
        boundaries = sorted({initial_time, final_time,  # [s]
                             *(time for time, _ in scheduled)})
        # A snapshot or partial event sequence can update native state before
        # failure. Only a completed window is safe to continue without reset.
        self._reset_required = True
        self._applied_endpoint_time = None  # [s]
        histories = []
        if any(time == initial_time and event['event_type'] != 'flow' for time, event in scheduled):
            histories.append(self._snapshot(initial_time, 'pre'))
        for start, end in zip(boundaries[:-1], boundaries[1:]):
            for time, event in scheduled:
                if time == start:
                    self._apply_event(event)
            grid = np.r_[start, time_grid[  # [s]
                (time_grid > start) & (time_grid < end)], end]
            self.unit.solve_unit(time_grid=grid, verbose=verbose)
            # A final integration step has no subsequent RHS evaluation.
            self.mechanism.thermal_temperature(self.phase)
            histories.append(self.unit.result)
            if self.unit.stopped_by_event or self.unit.elapsed_time < end:
                self._reset_required = False
                self._applied_endpoint_time = None  # [s]
                return tuple(histories)
        terminal = [event for time, event in scheduled if time == final_time]
        if terminal:
            for event in terminal:
                self._apply_event(event)
            if any(event['event_type'] == 'flow' for event in terminal):
                self.unit._compile_stream_workspaces()
            histories.append(self._snapshot(final_time, 'post'))
        self._reset_required = False
        self._applied_endpoint_time = final_time  # [s]
        return tuple(histories)


# Assemble the validated declarations through the existing native reactor API.
def build_bioreactor(case: Mapping, definition: Optional[Mapping] = None,
                    thermo_path: Optional[Union[str, Path]] = None) -> NativeBioreactorAssembly:
    """Build one input-declared process as an ordinary native reactor object.

    Parameters
    ----------
    case : Mapping
        Canonical combined schema-3 declaration.
    definition : Mapping, optional
        Reserved compatibility argument; supplying it raises an actionable migration error.
    thermo_path : path-like
        Native thermodynamic JSON file.

    Returns
    -------
    NativeBioreactorAssembly
        Native reactor, phase, mechanism, grid and schedule.

    Raises
    ------
    ValueError
        Inputs are malformed or inconsistent: unknown mode, mechanism or
        recipe; invalid temperature or density; or initial mass, volume and
        density that disagree beyond scale-relative arithmetic roundoff.

    Notes
    -----
    The default temperature 298.15 K is used only when ``temperature_k`` is
    absent. Omitted ``operation.thermal`` preserves isothermal operation;
    explicit adiabatic or heat-transfer modes use the native energy balance.
    Prescribed-temperature mode uses the native temperature controller instead
    of integrating that balance, including the native continuous level control.
    Combined inputs use ``build_bioreactor(document, thermo_path=path)``.
    Separate case/mechanism documents must be migrated to the combined schema;
    no runtime legacy translation is performed.
    """
    if thermo_path is None:
        raise ValueError('thermo_path is required')
    kinetic_unit_report = unit_audit(case, definition)
    case, definition = normalize_forward_inputs(case, definition)
    _require_keys(case, {"biology", "numerics", "operation", "recipe"}, "case")
    _require_keys(case["biology"], {"conditions", "mechanism"}, "biology")
    _require_keys(
        case["operation"],
        {"carrier_density_kg_l", "carrier_species", "initial_mass_kg",
         "initial_volume", "mode", "runtime"},
        "operation", optional={"temperature_k", "volume_policy", "density", "conservation", "material_limiter", "thermal"},
    )
    _require_keys(case["recipe"], {"name"}, "recipe", {"require_complete_inputs", "time_unit"})
    complete = case["recipe"].get("require_complete_inputs", False)
    if not isinstance(complete, bool):
        raise ValueError("require_complete_inputs must be boolean")
    if case["biology"]["mechanism"] != definition["mechanism"]:
        raise ValueError("case and mechanism declarations do not agree")
    operation = case["operation"]
    temperature_k = operation.get("temperature_k")  # [K; None selects the native default]
    if temperature_k is None:
        temperature_k = 298.15  # [K]; native LiquidPhase default
    temperature_k = _positive_number(temperature_k, "temperature_k")  # [K]
    mode = operation["mode"]
    if mode not in _REACTORS:
        raise ValueError(f"unsupported native reactor mode {mode!r}")
    mass_kg = _positive_number(operation["initial_mass_kg"], "initial_mass_kg")  # [kg]
    density = _positive_number(operation["carrier_density_kg_l"], "carrier_density_kg_l")  # [kg/L]
    initial_volume_l = _quantity_liters(  # [L]
        operation["initial_volume"], "initial_volume"
    )
    state = definition["state"]
    carrier_species = str(operation["carrier_species"])
    mechanism_name = definition["mechanism"]
    if mechanism_name == "pathway-lp":
        _require_keys(
            definition,
            {"mechanism", "transport", "flux_time_unit", "model", "recipes",
             "state"},
            "pathway mechanism input",
            {'rate_provider'},
        )
        if not consistent_quantity(BioreactorUnitConverter.convert(state['liquid_volume_m3'], 'm3', 'L'),
                                   initial_volume_l):
            raise ValueError("pathway state volume disagrees with case initial_volume")
        phase = _phase(
            thermo_path, mass_kg, state["species_mol"], None,
            carrier_species, temperature_k, amount_unit="mol",
        )
    elif mechanism_name == "rate-reconciled-culture":
        _require_keys(
            definition,
            {"mechanism", "model", "network", "parameters", "rate_provider",
             "recipes", "state"},
            "rate-reconciled mechanism input",
        )
        if not consistent_quantity(float(state["volume_l"]), initial_volume_l):
            raise ValueError("culture state volume disagrees with case initial_volume")
        phase = _phase(
            thermo_path, mass_kg, state["species_mmol"], None,
            carrier_species, temperature_k, amount_unit="mmol",
        )
    elif mechanism_name == 'configured-kinetics':
        _require_keys(definition, {'mechanism', 'model', 'parameters', 'recipes', 'state'},
                      'configured kinetic input', {'rate_provider'})
        _require_keys(definition['model'], {'rule_graph', 'species_mass_rates', 'rate_unit'},
                      'configured kinetics', {'constants', 'reported_rates'})
        phase = _phase(thermo_path, mass_kg, state['species']['amounts'], None,
                       carrier_species, temperature_k, amount_unit=state['species']['unit'])
    else:
        raise ValueError(f"unsupported biological mechanism {mechanism_name!r}")

    density_mechanism, density_report = density_contract(operation, phase)
    conservation_report = reaction_contract(operation.get('conservation'), phase)
    conditions = dict(case["biology"]["conditions"])
    if mechanism_name == "pathway-lp":
        mechanism = _pathway_mechanism(definition, phase, operation, conditions)
    elif mechanism_name == 'configured-kinetics':
        mechanism = ConfiguredRates(phase, definition['model'], definition['parameters'], conditions,
                                    rate_provider=definition.get('rate_provider'))
    else:
        mechanism = _reconciled_mechanism(definition, conditions)
        mechanism.owning_phase = phase
    # Only native rule graphs use these liquid snapshot fields. Other
    # providers own their input contracts, including any extra state.
    if not isinstance(mechanism, RateReconciledCulture):
        pathway = isinstance(mechanism, PathwayMetabolism)
        provider = mechanism.uptake_provider if pathway else mechanism.rate_provider
        if isinstance(provider, RuleGraphRateProvider):
            graph = provider.definition
            states = {"volume_l", "temperature_k"}
            if pathway:
                states.add("biomass_kg")
            for rule in graph.rule_graph:
                _validate_references(rule["expression"], rule["identifier"], ref=None,
                                     state=states, condition=conditions, parameter=graph.parameters,
                                     constant=graph.constants, concentration=phase.name_species)
    policy = operation.get("volume_policy", "native")
    if policy not in {"native", "working-volume"}:
        raise ValueError("volume_policy must be native or working-volume")
    if isinstance(mechanism, (PathwayMetabolism, RateReconciledCulture)) and policy != "working-volume":
        raise ValueError("auxiliary population/product inventories require volume_policy=working-volume")
    mechanisms = [mechanism]
    if density_mechanism is not None:
        mechanisms.append(density_mechanism)
    if policy == "working-volume":
        initial_volume_m3 = BioreactorUnitConverter.convert(initial_volume_l, 'L', 'm3')  # [m3]
        mechanisms.append(WorkingVolume(phase, initial_volume_m3, allow_outlets=mode == "continuous"))
    native_volume_l = BioreactorUnitConverter.convert(phase.vol, 'm3', 'L')  # [L], before overrides
    phase.mechanisms = mechanisms
    integrator = _integrator(case["numerics"], reconciled=isinstance(mechanism, RateReconciledCulture),
                             pathway=isinstance(mechanism, PathwayMetabolism))
    fixed_level = mode == 'continuous' and isinstance(integrator, FixedStepBackend)
    thermal_kwargs, utility = thermal_options(
        operation, definition, phase, mechanism,
        continuous_controller=_FixedStepProfileControl if fixed_level else ContinuousVesselController)
    if fixed_level and 'controller' not in thermal_kwargs:
        thermal_kwargs['controller'] = _FixedStepVolumeControl()
    unit = _REACTORS[mode](integrator=integrator,
                           limiter_policy=operation.get("material_limiter", "smooth"), **thermal_kwargs)
    unit.Phases = phase
    attach_utility(unit, utility)
    if mode == 'continuous':
        # Only requesting metabolic mechanisms receive signed outlet rates.
        mechanism.requires_outlet_rates = bool(getattr(mechanism, 'requires_inlet_rates', False))
        unit.controller.target_volume = phase.vol  # [m3]; explicit, reproducible level target
        if policy == 'working-volume' or density_mechanism is not None:
            outlet = LiquidStream(thermo_path, mass_flow=0., mass_frac=phase.mass_frac, temp=phase.temp)
            source = PhaseRef('liquid', 0) if policy == 'working-volume' else None
            outlet.mechanisms = [DeclaredStreamDensity(phase.mass / phase.vol, source)]
            unit.Outlet = outlet
    unit.intraphase_processes = [
        IntraPhaseProcess(PhaseRef("liquid", 0), item) for item in mechanisms
    ]

    recipe_name = case["recipe"]["name"]
    if recipe_name not in definition["recipes"]:
        raise ValueError(f"mechanism input has no recipe {recipe_name!r}")
    events = tuple(_normalize_event(event, phase) for event in definition["recipes"][recipe_name])
    for event in events:
        _feed_composition(event)
        if event.get('volume_l', 0.) < 0. or event.get('volume_l_h', 0.) < 0.:
            raise ValueError('volume and flow must be nonnegative')
        if event.get('density_kg_l', density) <= 0.:
            raise ValueError('density must be positive')
        if carrier_species in event.get('concentrations_mmol_l', {}):
            raise ValueError('feed concentrations must exclude the carrier')
        if event['event_type'] == 'flow':
            if mode == 'batch':
                raise ValueError('continuous feed requires fed-batch or continuous operation')
            event_density = BioreactorUnitConverter.convert(  # [kg/m3]
                event.get('density_kg_l', density), 'kg/L', 'kg/m3')
            concentrations = event.get('concentrations_mmol_l', {})  # [mmol/L]
            solute_conc = BioreactorUnitConverter.convert(  # [kg/m3]
                [concentrations.get(name, 0.) for name in phase.name_species],
                'mmol/L', 'kg/m3', molecular_weight_g_mol=phase.mw)
            if np.any(solute_conc < 0.) or solute_conc.sum() > event_density:
                raise ValueError('invalid inlet concentrations or solution density')
            if (event['volume_l_h'] > 0. and policy == 'native' and density_mechanism is not None
                    and not consistent_quantity(event_density, density_mechanism.density)):
                raise ValueError('inlet density disagrees with native volume')
        if "temperature_k" in event:
            if event["event_type"] not in {"flow", "feed", "stock_to_target"}:
                raise ValueError("event temperature_k applies only to physical feeds")
            positive_temperature(event["temperature_k"])
    time_unit = case['recipe'].get('time_unit')
    if time_unit is not None and time_unit not in _TIME_FACTORS:
        raise ValueError('unsupported recipe time_unit')
    runtime_s = _quantity_seconds(operation['runtime'], 'runtime')  # [s]
    active_inlets = set()
    for event_time, event in _ordered_events(events, time_unit):  # [s], operation
        if event_time > runtime_s:
            raise ValueError('recipe event time exceeds the declared runtime')
        if event['event_type'] != 'flow':
            continue
        name = event.get('inlet', 'inlet')
        if not isinstance(name, str) or not name.strip():
            raise ValueError('inlet identifier must be a nonempty string')
        if event['volume_l_h'] > 0.:
            active_inlets.add(name)
        elif name in active_inlets:
            active_inlets.remove(name)
        else:
            raise ValueError(f"cannot stop unknown inlet {name!r}")
    return NativeBioreactorAssembly(
        unit, phase, mechanism, _time_grid(operation, case["numerics"]),
        events, time_unit, density, carrier_species, complete, str(thermo_path),
        inventory_acceptance=case['numerics'].get('inventory_acceptance'),
        construction={
            'reactor': type(unit).__name__, 'mechanism': mechanism_name,
            'phase_species': list(phase.name_species), 'species_mass_unit': 'kg',
            'auxiliary_material_states': list(getattr(mechanism, 'extensive_states', ())),
            'auxiliary_material_scope': ('Separate from native liquid mass and thermal holdup; '
                                         'working volume does not certify mass or elemental closure.'),
            'density': density_report, 'volume_policy': policy,
            'initial_mass_kg': mass_kg, 'initial_volume_l': initial_volume_l,
            'native_initial_volume_l': native_volume_l,  # [L]
            'temperature_k': temperature_k,
            'material_limiter': unit.limiter_policy,
            'thermal_mode': (operation.get('thermal') or {}).get('mode', 'isothermal'),
            'defaulted': [name for name in ('temperature_k', 'thermal', 'volume_policy', 'density')
                          if operation.get(name) is None],
            'conservation': conservation_report,
            'kinetic_units': kinetic_unit_report,
            'mechanism_conservation': mechanism.audit_conservation(),
            'numerical': deepcopy(case['numerics']),
            'events': 'declared order at equal times; terminal post-state retained',
            'scope': 'represented phase pools; biological auxiliary inventories require separate closure',
        },
    )
