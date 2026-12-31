"""Construct input-declared biological processes with native PharmaPy objects.

``build_bioreactor`` converts generic mappings into a ``LiquidPhase``, a
biological ``Mechanism``, and a native ``BatchReactor``,
with an empty recipe. Scheduled operations and flow modes are introduced separately.
"""

from operator import itemgetter
import json
from copy import deepcopy
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Union

import numpy as np

from PharmaPy.DataClasses import IntraPhaseProcess, PhaseRef
from PharmaPy.IntegratorBackends import AssimuloBackend, FixedStepBackend, ScipyBackend
from PharmaPy.Phases_Refactored import LiquidPhase
from PharmaPy.Reactors_Refactored import BatchReactor

from .mechanisms import ConfiguredRates, WorkingVolume
from .input_format import _finite_number, _numeric_vector, normalize_forward_inputs
from .numerical import inventory_limits
from .construction_checks import density_contract, reaction_contract
from .BioreactorUnitConverter import BioreactorUnitConverter


_TIME_FACTORS = BioreactorUnitConverter.TIME  # [s per declared time unit]
_REACTORS = {
    "batch": BatchReactor,



}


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


def _integrator(numerics):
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
        return ScipyBackend(options, method=method, inventory_boundaries=True)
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
        value = float(quantity)  # [declared recipe time unit]
    else:
        raise ValueError("recipe event must declare time")
    if time_unit is None:
        raise ValueError('recipe.time_unit is required for numeric event times')
    if not np.isfinite(value) or value < 0.0:
        raise ValueError("recipe event time must be finite and nonnegative")
    return BioreactorUnitConverter.convert(value, time_unit, 's')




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
        A report time is nonfinite or outside the grid, or, for fixed-step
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

    def reset(self):
        """Restore initial inventories and clear the assembly's scheduled inlets."""
        self._inlets.clear()
        self.unit.inlet_connections = []
        volume = self.phase.get_mechanism(WorkingVolume)
        if volume is not None:
            volume.inlet_connections = ()
            volume.volume_rate = 0.  # [m3/s]
        self.unit.reset()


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
        scheduled = sorted(
            ((_event_time_seconds(event, self.event_time_unit), index, event)
             for index, event in enumerate(self.events)), key=itemgetter(0))
        return [(time, event) for time, _, event in scheduled
                if self.time_grid[0] <= time <= self.time_grid[-1]]

    def input_audit(self):
        """Report construction assumptions and missing feed composition.

        Returns
        -------
        dict
            ``feed_composition`` (``'COMPLETE'`` or ``'INCOMPLETE'``) and the list
            of in-window additions with unknown composition (``time_s`` [s]).
            ``construction`` records initial model choices and qualification
            scopes; it is independent of subsequent solver state mutations.
        """
        incomplete = [dict(time_s=time,
                           composition=_feed_composition(event))
                      for time, event in self._schedule()
                      if event["event_type"] in {"feed", "stock_to_target", "flow"}
                      and not (event['event_type'] == 'flow' and event['volume_l_h'] == 0.)
                      and _feed_composition(event) in {"unknown", "unspecified"}]
        return {"feed_composition": "INCOMPLETE" if incomplete else "COMPLETE",
                "incomplete_additions": incomplete, 'construction': deepcopy(self.construction)}




    def solve(self, *, verbose=False, report_times=None):
        """Execute one event-free batch through the native reactor solver.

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
            composition, or ``report_times`` are invalid (see ``_report_grid``).

        Notes
        -----
        This increment accepts only batch operation with an empty recipe.
        Reporting times retain the native fixed-step/adaptive distinction.
        """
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
        self.unit.solve_unit(time_grid=time_grid, verbose=verbose)
        return (self.unit.result,)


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
    absent; reactors are built isothermal.
    Combined inputs use ``build_bioreactor(document, thermo_path=path)``.
    Separate case/mechanism documents must be migrated to the combined schema;
    no runtime legacy translation is performed.
    """
    if thermo_path is None:
        raise ValueError('thermo_path is required')
    case, definition = normalize_forward_inputs(case, definition)
    _require_keys(case, {"biology", "numerics", "operation", "recipe"}, "case")
    _require_keys(case["biology"], {"conditions", "mechanism"}, "biology")
    _require_keys(
        case["operation"],
        {"carrier_density_kg_l", "carrier_species", "initial_mass_kg",
         "initial_volume", "mode", "runtime"},
        "operation", optional={"temperature_k", "volume_policy", "density", "conservation", "material_limiter"},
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
    if mechanism_name == 'configured-kinetics':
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
    mechanism = ConfiguredRates(phase, definition['model'], definition['parameters'], conditions,
                                rate_provider=definition.get('rate_provider'))
    policy = operation.get("volume_policy", "native")
    if policy not in {"native", "working-volume"}:
        raise ValueError("volume_policy must be native or working-volume")
    mechanisms = [mechanism]
    if density_mechanism is not None:
        mechanisms.append(density_mechanism)
    if policy == "working-volume":
        initial_volume_m3 = BioreactorUnitConverter.convert(initial_volume_l, 'L', 'm3')  # [m3]
        mechanisms.append(WorkingVolume(phase, initial_volume_m3, allow_outlets=mode == "continuous"))
    native_volume_l = BioreactorUnitConverter.convert(phase.vol, 'm3', 'L')  # [L], before overrides
    phase.mechanisms = mechanisms
    unit = _REACTORS[mode](integrator=_integrator(case["numerics"]),
                           isothermal=True, limiter_policy=operation.get("material_limiter", "smooth"))
    unit.Phases = phase
    unit.intraphase_processes = [
        IntraPhaseProcess(PhaseRef("liquid", 0), item) for item in mechanisms
    ]

    recipe_name = case["recipe"]["name"]
    if recipe_name not in definition["recipes"]:
        raise ValueError(f"mechanism input has no recipe {recipe_name!r}")
    if definition["recipes"][recipe_name]:
        raise ValueError("this batch assembly requires an empty recipe")
    events = ()
    time_unit = case['recipe'].get('time_unit')
    if time_unit is not None and time_unit not in _TIME_FACTORS:
        raise ValueError('unsupported recipe time_unit')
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
            'thermal_mode': 'isothermal',
            'defaulted': [name for name in ('temperature_k', 'volume_policy', 'density')
                          if operation.get(name) is None],
            'conservation': conservation_report,
            'mechanism_conservation': mechanism.audit_conservation(),
            'numerical': deepcopy(case['numerics']),
            'events': 'declared order at equal times; terminal post-state retained',
            'scope': 'represented phase pools; biological auxiliary inventories require separate closure',
        },
    )
