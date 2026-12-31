"""Generic biological mechanisms for native PharmaPy vessel balances.

The mechanisms translate input-declared biological closures into native
``Mechanism`` rate contributions without embedding organism, pathway-count,
species, or fitted-parameter assumptions.
"""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from numbers import Real
from types import SimpleNamespace
from typing import Optional
import numpy as np

from PharmaPy.DataClasses import IntraPhaseProcess, StateKey, StateVariable, TransferResult
from PharmaPy.Mechanisms import Mechanism
from PharmaPy.Phases_Refactored import LiquidPhase
from PharmaPy.Metabolic.closures.base import (
    MetabolicEnvironment,
    MetabolicInfeasibleError,
    MetabolicNumericalError,
)
from PharmaPy.Metabolic.closures.reconciled import (
    RateReconciledMFAClosure,
    ReconciliationTarget,
)
from PharmaPy.Metabolic.pathways import (
    ConfiguredPathwayModel,
    PathwayModelDefinition,
    _check_real_values,
)

from .culture import (CultureModelDefinition, CultureSnapshot,
                      _validate_graph, _evaluate, _references, _validate_references)
from .BioreactorUnitConverter import BioreactorUnitConverter
from .input_format import _finite_number
from .inventory import InventoryAvailability, LinearInventoryAvailability
from .rate_providers import RateProviderResult, RuleGraphRateProvider, build_rate_provider
from .thermal import ThermalBiology


# Keep auxiliary biological inventories separate from native liquid mass.
def biological_volume(phase: LiquidPhase) -> float:
    """Require a declared volume for populations outside the liquid inventory.

    Parameters
    ----------
    phase : LiquidPhase
        Native liquid phase with an explicit WorkingVolume mechanism.

    Returns
    -------
    float
        Physical working volume [m3], shared by every concentration consumer.

    Raises
    ------
    ValueError
        WorkingVolume is absent. Native mass/density volume cannot account for
        separately stored biomass, cell counts or product mass.

    Notes
    -----
    This volume convention does not add auxiliary mass to native thermal
    holdup or establish elemental conservation. Those require declared
    population mass and properties, not an assumed cell density.
    """
    if phase.get_mechanism(WorkingVolume) is None:
        raise ValueError('auxiliary population/product inventories require WorkingVolume')
    return float(phase.vol)


# Preserve declared stream density and physical working-volume behavior.
class DeclaredStreamDensity(Mechanism):
    """Use explicit solution density through native stream or phase hooks.

    Inlet density is fixed. For a working-volume outlet, density is the current
    vessel species mass divided by its liquid volume. No stream solver state is
    introduced, and biological inventories remain separate from phase species.
    On a reactor phase without ``source_phase``, this is a fixed mixture-density
    assumption; it supplies no material source of its own.
    """

    def __init__(self, density: float, source_phase=None, *, owning_phase: Optional[LiquidPhase] = None):
        """Declare a fixed inlet or state-dependent outlet density.

        Parameters
        ----------
        density : float
            Initial solution density [kg/m3].
        source_phase : PhaseRef, optional
            Vessel phase whose working-volume state sets outlet density.
        owning_phase : LiquidPhase, optional
            Optional source reference retained for compatibility. The receiving
            phase computes concentrations from its own composition.

        Raises
        ------
        ValueError
            Density is nonfinite or nonpositive.
        """
        super().__init__()
        if not _finite_number(density) or density <= 0.:
            raise ValueError('stream density must be finite and positive')
        self.density = float(density)  # [kg/m3]
        self.source_phase = source_phase
        self.owning_phase = owning_phase

    def get_overrides(self):
        """Return the native density hook.

        Returns
        -------
        dict
            Density property override; volume/flow setters remain native.
            Reactor mixtures also keep mass/molar concentrations consistent.
        """
        return {'density': self.get_density}

    def get_density(self) -> float:
        """Return the current stream density.

        Returns
        -------
        float
            Solution density [kg/m3].
        """
        return self.density

    def get_solver_state_rates(self, process, phase, **kwargs) -> TransferResult:
        """Leave balances unchanged when attached to a reactor liquid phase.

        Parameters
        ----------
        process : IntraPhaseProcess
            Native owner of this property-only mechanism.
        phase : LiquidPhase
            Native liquid phase whose density is overridden.
        **kwargs : dict
            Native solver context; no kinetic quantities are consumed.

        Returns
        -------
        TransferResult
            No material derivatives and zero net mass rate [kg/s]. The owner
            reference preserves the native zero-heat mechanism handoff.
            Density changes a property, never creates mass or energy.
        """
        return TransferResult({}, {'process': process}, 0.)

    def update_state(self, completed_state, **kwargs):
        """Refresh an outlet from accepted/trial vessel state before resolution.

        Parameters
        ----------
        completed_state : Mapping
            Native phase species mass [kg] and working volume [m3].
        **kwargs
            Native callback context, unused for a prescribed inlet density.
        """
        if self.source_phase is not None:
            volume = float(np.asarray(completed_state[StateKey('working_volume', self.source_phase)]).item())  # [m3]
            mass = np.asarray(completed_state[StateKey('mass_j', self.source_phase)]).sum()  # [kg]
            self.density = mass / volume  # [kg/m3]; same concentration basis as the vessel


def biological_outlet_contributions(self, stream_phase, vessel_phase, amount, completed_state):
    """Withdraw separately tracked, well-mixed biological inventories.

    Parameters
    ----------
    self : Mechanism
        Biological mechanism declaring extensive_states; exposure integrals are
        intentionally excluded from material withdrawal.
    stream_phase, vessel_phase : LiquidPhase
        Resolved stream and its source liquid, respectively.
    amount : float
        Resolved volumetric outlet flow [m3/s].
    completed_state : Mapping
        Native accepted/trial material inventories, in their declared units.

    Returns
    -------
    dict
        Positive outgoing inventory rates [state unit/s], subtracted by the
        native vessel and scaled together with the outlet if limiting engages.
    """
    dilution = amount / vessel_phase.vol  # [1/s]
    return {key: dilution * completed_state[key] for key in self.solver_state_keys
            if key.name in self.extensive_states}


class WorkingVolume(Mechanism):
    """Additive liquid volume through native phase hooks and declared inlet flows.

    Replaces the phase's density-based volume with an integrated working-volume
    state, ``dV/dt = sum(inlet volume flows) - sum(outlet volume flows)``.
    Scheduled feeds and samples change volume between solves. Assumes ideal
    additive mixing. Outlets require explicit opt-in; unmanaged phase
    connections remain unsupported.

    Parameters
    ----------
    phase : LiquidPhase
        Owning native phase whose volume and concentration hooks are replaced.
    volume : float
        Initial working volume [m3].
    """

    def __init__(self, phase, volume, *, allow_outlets=False):
        """Attach the working-volume state to a native phase.

        Parameters
        ----------
        phase : LiquidPhase
            Owning native phase.
        volume : float
            Initial working volume [m3].
        allow_outlets : bool, optional
            Enable native well-mixed withdrawal, default False.

        Raises
        ------
        ValueError
            ``volume`` is not finite and positive.
        """
        super().__init__()
        self.owning_phase = phase
        self.allow_outlets = bool(allow_outlets)
        self.inlet_connections = ()
        self.volume_rate = 0.  # [m3/s]
        self.set_volume(volume)
        self.solver_states = (StateVariable("working_volume", 1, "m3", state_type="diff"),)
        self._update_exposed_attributes()

    def get_overrides(self):
        """Return the phase property hooks this mechanism replaces.

        Returns
        -------
        dict[str, Callable]
            Overrides for ``vol``, ``set_vol``, ``mass_conc``, ``mole_conc``,
            ``set_mass_conc`` and ``set_mole_conc``.
        """
        return {"stream_mechanisms": self.stream_mechanisms,
                "vol": self.get_volume, "set_vol": self.set_volume,
                "mass_conc": self.get_mass_conc, "mole_conc": self.get_mole_conc,
                "set_mass_conc": self.set_mass_conc, "set_mole_conc": self.set_mole_conc}

    def stream_mechanisms(self) -> list:
        """Replace the vessel volume with the density of the withdrawn liquid.

        Returns
        -------
        list
            Mechanisms for a stream with the current mass-to-volume ratio
            [kg/m3]. Changing its flow must not change the reactor volume.
        """
        phase = self.owning_phase
        density = phase.mass / self.get_volume()  # [kg/m3]
        mechanisms = [item for item in phase.mechanisms
                      if item is not self and not isinstance(item, DeclaredStreamDensity)]
        return [*mechanisms, DeclaredStreamDensity(density)]

    # Keep explicit volume and native concentration properties consistent.
    def get_volume(self):
        """Return the working volume.

        Returns
        -------
        float
            Liquid volume [m3].
        """
        return float(np.asarray(self.working_volume).item())

    def set_volume(self, value):
        """Set the working volume.

        Parameters
        ----------
        value : float or array_like
            New liquid volume [m3]; a one-element array is accepted.

        Raises
        ------
        ValueError
            ``value`` is not finite and positive.
        """
        value = float(np.asarray(value).item())  # [m3]
        if not np.isfinite(value) or value <= 0.:
            raise ValueError("working volume must be finite and positive")
        self.working_volume = value  # [m3]

    def get_mass_conc(self):
        """Return species mass concentrations on the working-volume basis.

        Returns
        -------
        ndarray, shape (n_species,)
            Mass concentrations [kg/m3].
        """
        return self.owning_phase.mass_j / self.get_volume()

    def get_mole_conc(self):
        """Return species molar concentrations on the working-volume basis.

        Returns
        -------
        ndarray, shape (n_species,)
            Molar concentrations [mol/L], equal to [kmol/m3]: [kg/m3] divided
            by ``mw`` [g/mol]. This matches the native ``mole_conc`` basis in
            ``ThermoModule.frac_to_conc``.
        """
        return self.get_mass_conc() / self.owning_phase.mw

    def set_mass_conc(self, value):
        """Set phase species masses from concentrations at the working volume.

        Parameters
        ----------
        value : array_like, shape (n_species,)
            Mass concentrations [kg/m3].

        Raises
        ------
        ValueError
            The shape is wrong, or values are nonfinite, negative or all zero.
        """
        value = np.asarray(value, dtype=float)  # [kg/m3]
        if (value.shape != (self.owning_phase.num_species,)
                or not np.isfinite(value).all() or np.any(value < 0.) or not value.any()):
            raise ValueError("supply finite nonnegative concentrations for every phase species")
        self.owning_phase.mass_j = value * self.get_volume()  # [kg]

    def set_mole_conc(self, value):
        """Set phase species masses from molar concentrations at the working volume.

        Parameters
        ----------
        value : array_like, shape (n_species,)
            Molar concentrations [mol/L], the native ``mole_conc`` basis.

        Raises
        ------
        ValueError
            The shape is wrong, or the derived mass concentrations are invalid.
        """
        value = np.asarray(value, dtype=float)  # [mol/L]
        if value.shape != (self.owning_phase.num_species,):
            raise ValueError("supply concentrations for every phase species")
        self.set_mass_conc(value * self.owning_phase.mw)

    def update_state(self, completed_state, unit=None, **kwargs):
        """Accept a completed solver state after checking the unit's connections.

        Parameters
        ----------
        completed_state : Mapping
            Native completed state passed to ``Mechanism.update_state``.
        unit : MultiPhaseVessel, optional
            Owning unit, used to verify connections.
        **kwargs
            Forwarded to ``Mechanism.update_state``.

        Raises
        ------
        ValueError
            The unit's inlets differ from the declared flows, outlets lack opt-in,
            phase connections are present, or the updated volume is invalid.
        """
        if unit is not None and (tuple(unit.inlet_connections) != self.inlet_connections or (unit.outlet_connections and not self.allow_outlets)
                                 or unit.phase_connections):
            raise ValueError("working-volume requires declared inlet flows, enabled outlets and no phase connections")
        super().update_state(completed_state, **kwargs)
        self.set_volume(self.working_volume)

    # Hand physical outflow and biological state rates to the native vessel.
    def get_outlet_contributions(self, stream_phase, vessel_phase, amount, completed_state):
        """Remove the resolved outlet volume through the native material buffer.

        Parameters
        ----------
        stream_phase, vessel_phase : LiquidPhase
            Resolved outlet and owning liquid phase.
        amount : float
            Outgoing flow [m3/s]; any limiter scales this with species withdrawal.
        completed_state : Mapping
            Native state, unused because volume withdrawal equals outlet flow.

        Returns
        -------
        dict
            Working-volume withdrawal [m3/s] when outlets are enabled.
        """
        return {self.solver_state_keys[0]: amount} if self.allow_outlets else {}

    def get_solver_state_rates(self, **kwargs) -> TransferResult:
        """Return the working-volume derivative.

        Parameters
        ----------
        **kwargs
            Native arguments; ``process`` is retained for the native energy
            balance handoff. The volume mechanism contributes no heat.

        Returns
        -------
        TransferResult
            ``d(working_volume)/dt`` [m3/s]; no species mass is transferred.
        """
        return TransferResult(state_rates={self.solver_state_keys[0]: self.volume_rate},
                              aux={"process": kwargs.get("process")}, net_mass_rate=0.)


# Share native output registration without adding differential state variables.
class ReportedRates:
    """Register input-declared algebraic rates without modifying material balances."""

    def _set_reported_rates(self, reports: Mapping, *, expressions: bool = False) -> None:
        """Validate named diagnostic declarations.

        Parameters
        ----------
        reports : Mapping
            Output name to rule identifier, unit and physical basis.
        expressions : bool, optional
            Allow post-reconciliation expressions instead of kinetic rules.

        Raises
        ------
        ValueError
            A declaration lacks a valid name, rule, unit or basis.
        """
        self.reported_rates = dict(reports)
        for name, entry in self.reported_rates.items():
            if (not isinstance(name, str) or not name.isidentifier()
                    or not isinstance(entry, dict)
                    or any(not isinstance(entry.get(key), str) or not entry[key]
                           for key in ('unit', 'basis'))):
                raise ValueError('reported_rates require named rule, unit and physical basis')
            if expressions and set(entry) == {'expression', 'unit', 'basis'}:
                if not isinstance(entry['expression'], dict):
                    raise ValueError('reported expression must be a mapping')
            elif (set(entry) != {'rule', 'unit', 'basis'}
                  or not isinstance(entry['rule'], str) or not entry['rule']):
                raise ValueError('reported_rates require named rule, unit and physical basis')

    def add_output_state_variables(self, state_collection, overwrite=False, *, process) -> None:
        """Register optional rate diagnostics through native output-state hooks.

        Parameters
        ----------
        state_collection : StateCollection
            Native output collection; solver states are not modified.
        overwrite : bool, optional
            Native duplicate-key policy. Defaults to False.
        process : IntraPhaseProcess
            Owner supplying the phase reference.
        """
        phase = self.owning_phase
        reserved = phase.amount_names | phase.composition_names | set(state_collection.names())
        reserved.update(state.name for mechanism in phase.mechanisms
                        for state in mechanism.solver_states)
        suffix = f"_{process.phaseref.phase_type}{process.phaseref.index}"
        for name, entry in self.reported_rates.items():
            if name.removesuffix(suffix) in reserved:
                raise ValueError(f"reported_rates name {name!r} conflicts with a native state")
            state_collection.add(StateVariable(
                name, 1, entry['unit'], state_type='post', phaseref=process.phaseref,
                compute_value=self.compute_reported_rate), overwrite)

class ConfiguredRates(ReportedRates, ThermalBiology):
    """Map user-defined volumetric kinetic rules to native species mass balances.

    Each phase species named in ``species_mass_rates`` receives the volumetric
    rate of its rule, converted from ``rate_unit`` to [kg/(m3 s)] and
    multiplied by liquid volume to give [kg/s]. Unnamed species receive zero.
    No elemental balance is declared, so conservation is reported as not
    checked.

    Parameters
    ----------
    phase : LiquidPhase
        Owning native phase.
    model : Mapping
        ``rule_graph``, ``species_mass_rates`` (species -> rule) and
        ``rate_unit`` (volumetric, such as ``'mmol/(L h)'``); optional
        ``constants`` and ``reported_rates`` (native output name -> rule, unit,
        basis). Reported rates are algebraic diagnostics, not material sources.
    parameters : Mapping[str, float]
        Flattened named parameters.
    conditions : Mapping[str, float]
        Declared operating conditions.
    rate_provider : Mapping, optional
        Alternative provider declaration; it must return material sources in
        ``rate_unit`` and diagnostics in their respective declared units.
    """

    def __init__(self, phase, model, parameters, conditions, *, rate_provider=None):
        """Validate the rule graph and build the declared rate provider.

        Parameters
        ----------
        phase : LiquidPhase
            Owning native phase.
        model : Mapping
            Configured-kinetics model section.
        parameters : Mapping[str, float]
            Flattened named parameters.
        conditions : Mapping[str, float]
            Declared operating conditions.
        rate_provider : Mapping, optional
            Provider declaration; defaults to the built-in rule graph.

        Raises
        ------
        ValueError
            Outputs reference unknown species or rules, or the rate unit is not a
            supported volumetric rate.
        """
        super().__init__()
        self.owning_phase = phase
        if not all(_finite_number(value) for value in conditions.values()):
            raise ValueError('conditions must be finite real numbers')
        self.conditions = dict(conditions)
        self.definition = SimpleNamespace(rule_graph=model['rule_graph'],
                                          parameters=parameters, constants=model.get('constants', {}))
        self._set_reported_rates(model.get('reported_rates', {}))
        rules = (*model['species_mass_rates'].values(),
                 *(entry['rule'] for entry in self.reported_rates.values()))
        _validate_graph(self.definition, () if rate_provider is not None else rules)
        self.outputs = dict(model['species_mass_rates'])
        if not set(self.outputs) <= set(phase.name_species):
            raise ValueError('Rate outputs must map phase species to declared rules.')
        self.rate_scale = BioreactorUnitConverter.convert(  # [kg/(m3 s) per rate_unit]
            np.ones(len(phase.mw)), model['rate_unit'], 'kg/(m3 s)', molecular_weight_g_mol=phase.mw)

        units = {name: model['rate_unit'] for name in self.outputs.values()}
        for entry in self.reported_rates.values():
            if entry['rule'] in units and units[entry['rule']] != entry['unit']:
                raise ValueError('a rule cannot have conflicting source and reported units')
            units[entry['rule']] = entry['unit']
        declaration = rate_provider if rate_provider is not None else {
            'type': 'rule-graph', 'output_units': units}
        self.rate_provider = build_rate_provider(declaration, self.definition, tuple(units))
        # Only the built-in direct graph consumes this fixed snapshot contract.
        if declaration['type'] == 'rule-graph':
            fields = {'concentration': set(phase.name_species), 'condition': set(conditions),
                      'state': {'volume_l', 'temperature_k'}}
            for rule in self.definition.rule_graph:
                for field, names in fields.items():
                    missing = _references(rule['expression'], field) - names
                    if missing:
                        raise ValueError(f"unknown {field} names {sorted(missing)}")
        self.expected_rate_units = units
        self.last_provider_result = None

    # Evaluate input-declared rates before constructing reported and native outputs.
    def _evaluate_rates(self, phase):
        """Evaluate declared sources and diagnostics at one native phase state.

        Parameters
        ----------
        phase : LiquidPhase
            Current phase; concentration [kg/m3], volume [m3], weights [g/mol]
            and live temperature [K]. Non-isothermal calculations require
            finite, positive specific heat [J/(kg K)].

        Returns
        -------
        RateProviderResult
            Finite named rates in exactly the declared units and physical bases.

        Raises
        ------
        ValueError
            Provider units do not match the declared outputs.
        """
        snapshot = SimpleNamespace(concentrations_mmol_l=dict(zip(
            phase.name_species, BioreactorUnitConverter.convert(
                phase.mass_conc, 'kg/m3', 'mmol/L', molecular_weight_g_mol=phase.mw))),
            volume_l=BioreactorUnitConverter.convert(phase.vol, 'm3', 'L'),
            temperature_k=self.thermal_temperature(phase))
        result = self.rate_provider.evaluate(snapshot, self.conditions)
        if dict(result.units) != self.expected_rate_units:
            raise ValueError('provider output units disagree with configured volumetric rates')
        return result

    def compute_reported_rate(self, state_var: StateVariable, time: float,
                              completed_state: Mapping, context, **kwargs) -> float:
        """Evaluate a diagnostic on the replay vessel's accepted phase state.

        Parameters
        ----------
        state_var : StateVariable
            Native output field with declared units and phase identity.
        time : float
            Reporting time [s]; phase state has already been reconstructed.
        completed_state : Mapping
            Accepted native state; the replay context has applied it to phases.
        context : MultiPhaseVessel
            Native result-replay vessel, never the live solve's phase.
        **kwargs
            Native output context (resolved flows and operating conditions).

        Returns
        -------
        float
            Algebraic rate in the field's declared unit/basis. This is not an
            integrated oxygen inventory or a prediction of oxygen limitation.

        Raises
        ------
        ValueError
            Provider values or units are invalid.
        """
        phase = context.phase_states.get_phase(state_var.phaseref)
        result = self._evaluate_rates(phase)
        return result.rates[self.reported_rates[state_var.name]['rule']]

    def audit_conservation(self):
        """Report that configured rules carry no elemental balance.

        Returns
        -------
        dict
            ``{'status': 'NOT_CHECKED', 'reason': ...}``.
        """
        return {'status': 'NOT_CHECKED', 'reason': 'Configured kinetic rules do not declare elemental balances.'}

    # Construct accepted species and biological auxiliary source terms.
    def get_solver_state_rates(self, phase: LiquidPhase, process: IntraPhaseProcess,
                               **kwargs) -> TransferResult:
        """Evaluate the provider and return native species mass rates.

        Parameters
        ----------
        phase : LiquidPhase
            Current phase; supplies ``mass_conc`` [kg/m3], ``mw`` [g/mol] and
            ``vol`` [m3].
        process : IntraPhaseProcess
            Native process holding the phase reference.
        **kwargs
            Native mechanism arguments; unused.

        Returns
        -------
        TransferResult
            Species mass rates [kg/s]. ``aux`` retains the native ``process``,
            provider result and named ``source_rates_kg_s`` [kg/s] so the
            energy hook uses the same accepted material evaluation.

        Raises
        ------
        ValueError
            The provider returns units other than the configured rate unit.
        """
        result = self._evaluate_rates(phase)
        self.last_provider_result = result
        rates = result.rates  # [declared provider output units]
        mass_rates = np.array([rates[self.outputs[n]] if n in self.outputs else 0.  # [kg/s]
                               for n in phase.name_species]) * self.rate_scale * phase.vol
        return TransferResult({StateKey('mass_j', process.phaseref): mass_rates},
                              {'rate_provider': result, 'process': process,
                               'source_rates_kg_s': dict(zip(phase.name_species, mass_rates))},
                              float(mass_rates.sum()))


# Preserve exact stationarity when two resolved flows cancel at an empty pool.
def _balance_supply(mass, source, transport, flux_count, step, transfer=0.):
    """Close an adaptive supply balance in place and retain its signed roundoff.

    Parameters
    ----------
    mass : ndarray
        Species inventories [kg].
    source : ndarray
        Mechanism rates including transfer [kg/s], updated in place.
    transport : ndarray
        Net inlet and outlet rates [kg/s].
    flux_count : int
        Number of fluxes contributing to the source reconstruction.
    step : float or None
        Fixed time step [s], zero or None for adaptive integration.
    transfer : ndarray or float, optional
        Physical transfer included in the source [kg/s], zero by default.

    Returns
    -------
    ndarray
        Signed cancellation [kg/s]. Fixed steps retain discrete availability.
    """
    # Use the projected-direction roundoff budget of 32 eps per flux
    # coordinate, scaled by the smaller opposing flow, never a solver tolerance.
    precision = 32 * np.finfo(float).eps * flux_count  # [-]
    supply = transport + transfer  # [kg/s]
    demand = transfer - source  # [kg/s]
    residual = source + transport  # [kg/s]
    bound = precision * np.minimum(supply, demand)  # [kg/s]
    balanced = ((not step) & (mass == 0.) & (supply > 0.) & (demand > 0.)
                & (abs(residual) <= bound))
    source[balanced] = -transport[balanced]
    return np.where(balanced, residual, 0.)


# Hand configured pathway rates to the native material and energy balances.
class PathwayMetabolism(ThermalBiology):
    """Couple an arbitrary input-declared pathway LP to a native liquid phase.

    At each rate evaluation the pathway LP is solved for the current
    concentrations and biomass. Accepted pathway fluxes give species amount
    rates ``biomass * exchange_scale * per_second * S @ v`` [mol/s] and
    specific growth ``g @ v`` [1/flux time]. Inventory constraints prevent
    uptake from an exhausted pool beyond its actual supply.

    Parameters
    ----------
    definition : PathwayModelDefinition or Mapping
        Pathway LP declaration.
    biomass_kg : float
        Initial dry biomass [kgDW].
    flux_time_unit : str, optional
        Pathway flux time unit. Default ``'1/h'``.
    mass_transfer : Sequence[Mapping], optional
        Gas-liquid transfer terms with ``species``, ``kla_per_s`` [1/s] and
        ``saturation_mol_m3`` [mol/m3].
    flux_basis : Mapping, optional
        Declared ``exchange`` and ``growth`` bases.
    rate_provider : Mapping, optional
        Provider for ``provider``-type uptake limits.
    rule_graph : Sequence, optional
        Rules used by the uptake provider.
    constants : Mapping, optional
        Constants used by the uptake provider.
    conditions : Mapping, optional
        Operating conditions passed to the provider.
    """

    get_outlet_contributions = biological_outlet_contributions

    extensive_states = ('biomass_kg',)

    requires_inlet_rates = True

    def __init__(self, definition, biomass_kg, *, flux_time_unit="1/h",
                 mass_transfer=(), flux_basis=None, rate_provider=None, rule_graph=(),
                 constants=None, conditions=None):
        """Validate the pathway declaration, transport and optional uptake provider.

        Parameters
        ----------
        definition : PathwayModelDefinition or Mapping
            Pathway LP declaration.
        biomass_kg : float
            Initial dry biomass [kgDW].
        flux_time_unit : str, optional
            Pathway flux time unit. Default ``'1/h'``.
        mass_transfer : Sequence[Mapping], optional
            Transfer terms (``kla_per_s`` [1/s], ``saturation_mol_m3`` [mol/m3]).
        flux_basis : Mapping, optional
            Declared exchange and growth bases.
        rate_provider : Mapping, optional
            Uptake-limit provider declaration.
        rule_graph : Sequence, optional
            Provider rules.
        constants : Mapping, optional
            Provider constants.
        conditions : Mapping, optional
            Operating conditions.

        Raises
        ------
        TypeError
            ``definition`` has the wrong type.
        ValueError
            Biomass, transport fields or coefficients, provider pairing or a transfer-cap
            declaration is invalid. A transfer cap must equal
            ``kLa * C_sat`` within relative 1e-12, which allows only roundoff
            between the two declarations of the same product.
        """
        super().__init__()
        if isinstance(definition, Mapping):
            definition = PathwayModelDefinition.from_mapping(definition)
        if not isinstance(definition, PathwayModelDefinition):
            raise TypeError("definition must be a PathwayModelDefinition or mapping")
        _check_real_values(biomass_kg, "biomass_kg")
        biomass_kg = float(biomass_kg)  # [kgDW]
        if not np.isfinite(biomass_kg) or biomass_kg < 0.0:
            raise ValueError("biomass_kg must be finite and nonnegative")

        self.unit_converter = BioreactorUnitConverter(flux_time_unit=flux_time_unit, flux_basis=flux_basis)
        self.model = ConfiguredPathwayModel(definition, exchange_scale=self.unit_converter.exchange_scale)
        outputs = tuple(dict.fromkeys(r['output'] for r in definition.uptake_constraints
                                      if r['type'] == 'provider'))
        if bool(outputs) != (rate_provider is not None):
            raise ValueError('provider uptake rules and rate_provider must be supplied together')
        self.conditions = dict(conditions or {})
        provider_definition = SimpleNamespace(rule_graph=rule_graph, constants=constants or {},
                                              parameters=definition.parameters)
        _validate_graph(provider_definition, ())
        self.uptake_provider = (build_rate_provider(rate_provider, provider_definition, outputs)
                                if outputs else None)
        self.uptake_outputs = outputs
        self.biomass_kg = biomass_kg  # [kgDW]
        self.flux_time_unit = flux_time_unit
        transfers = []
        required = {'species', 'kla_per_s', 'saturation_mol_m3'}
        for transfer in mass_transfer:
            if not isinstance(transfer, Mapping) or set(transfer) != required:
                raise ValueError(f"transport must declare exactly {sorted(required)}")
            if transfer['species'] not in definition.state_ids:
                raise ValueError('transport species must be a declared pathway state')
            values = (transfer['kla_per_s'], transfer['saturation_mol_m3'])  # [1/s, mol/m3]
            _check_real_values(values, 'transport coefficients')
            if any(not isinstance(value, Real) or not np.isfinite(value) or value < 0.
                   for value in values):
                raise ValueError('transport coefficients must be finite and nonnegative')
            transfers.append(dict(transfer))
        self.mass_transfer = tuple(transfers)
        for rule in definition.uptake_constraints:
            if rule['type'] != 'transfer-cap':
                continue
            transfers = [item for item in self.mass_transfer if item['species'] == rule['species']]
            if transfers:
                parameters = definition.parameters
                expected = (parameters[rule['mass_transfer_parameter']]  # [mol/(m3 s)]
                            * parameters[rule['saturation_parameter']] * self.unit_converter.per_second)
                actual = sum(item['kla_per_s'] * item['saturation_mol_m3'] for item in transfers)  # [mol/(m3 s)]
                if not np.isclose(expected, actual, rtol=1e-12, atol=0.):
                    raise ValueError('transfer-cap supply disagrees with actual transport; update both declarations')
        self._step_s = None  # [s; None selects instantaneous rates]
        self.last_solution = None
        self.last_provider_result = None
        self.solver_states = (
            StateVariable("biomass_kg", 1, "kgDW", state_type="diff"),
        )
        self._update_exposed_attributes()
        self._timers = {}

    # Preserve native properties and reset/step lifecycle hooks.
    def prepare_step(self, step_s):
        """Declare the fixed propagation interval used for end-inventory constraints.

        Parameters
        ----------
        step_s : float
            Next fixed step [s].
        """
        self._step_s = float(step_s)  # [s]

    def reset(self) -> None:
        """Clear the step, pathway solution and rate-provider result."""
        self._step_s = None  # [s; None selects instantaneous rates]
        self.last_solution = None
        self.last_provider_result = None

    def audit_conservation(self):
        """Report the scope of conservation evidence for the reduced pathway map.

        Returns
        -------
        dict
            Status fields stating that stoichiometric and elemental balances are
            not assessed, the flux basis source, the closed-uptake screen, and
            whether fixed-step or boundary inventory constraints are active.
        """
        return dict(stoichiometric_consistency='NOT_ASSESSED', elemental_balance='NOT_ASSESSED',
                    flux_basis='DECLARED' if self.unit_converter.flux_basis else 'FIXED_CONTRACT', representation='reduced',
                    scope='Reduced exchange/growth map; intracellular and elemental balance are not verified.',
                    closed_uptake=self.model.audit_closed_uptake(),
                    inventory_constraints='FIXED_STEP' if self._step_s else 'BOUNDARY',
                    growth_coupled_to_flux=True, untracked_exchanges=None)

    def __deepcopy__(self, memo):
        """Copy runtime state while sharing the immutable pathway definition.

        Parameters
        ----------
        memo : dict
            ``copy.deepcopy`` memo dictionary.

        Returns
        -------
        PathwayMetabolism
            Independent mechanism with fresh timers.
        """
        duplicate = object.__new__(type(self))
        memo[id(self)] = duplicate
        # Preserve read-only aliases used by the solver and uptake provider.
        definition = self.model.definition
        for shared in (definition, definition.parameters, definition.exchange_matrix,
                       definition.growth_coefficients):
            memo[id(shared)] = shared
        duplicate.__dict__ = deepcopy(self.__dict__, memo)
        duplicate._timers = {}
        return duplicate

    # Solve the real pathway problem before returning material and heat payloads.
    def get_solver_state_rates(self, *, phase: LiquidPhase, completed_state: Mapping,
                               **kwargs) -> TransferResult:
        """Optimize pathway use and return native species-mass and biomass rates.

        Parameters
        ----------
        phase : LiquidPhase
            Current phase; supplies ``mass_j`` [kg], ``mw`` [g/mol], ``vol``
            [m3] and live ``temp`` [K].
        completed_state : Mapping
            Native completed state; supplies ``biomass_kg`` [kgDW].
        **kwargs
            ``inlet_rates`` maps the phase ``mass_j`` key to inlet mass rates
            [kg/s], counted as actual supply in inventory constraints. Optional
            signed ``outlet_rates`` use the same mapping and reserve withdrawal.

        Returns
        -------
        TransferResult
            Species mass rates [kg/s], biomass rate [kgDW/s], and the pathway
            solution and rate-provider result in ``aux``. The material rate error
            budget [kg/s] bounds arithmetic only and preserves signed rates.
            Zero biomass leaves only physical gas transfer active.
            ``aux`` also retains the native ``process`` and accepted named
            ``source_rates_kg_s`` [kg/s] for the energy hook.

        Raises
        ------
        ValueError
            WorkingVolume is absent, the volume is not positive, a pathway
            state is absent, or provider uptake units disagree with mol/(kgDW time).
        MetabolicInfeasibleError
            The LP has no feasible flux.
        """
        temperature_k = self.thermal_temperature(phase)  # [K]
        phase_ref = self.solver_state_keys[0].phaseref
        biomass = float(completed_state[StateKey("biomass_kg", phase_ref)])  # [kgDW]
        volume = biological_volume(phase)  # [m3], auxiliary biomass is outside native mass
        if volume <= 0.0:
            raise ValueError("bioreactor liquid volume must be positive")

        # Native mass inventory -> mol/m3, aligned by declared species name.
        concentrations_all = {  # [mol/m3]
            name: float(mass / mw * 1000.0 / volume)
            for name, mass, mw in zip(phase.name_species, phase.mass_j, phase.mw)
        }
        try:
            concentrations = {  # [mol/m3]
                name: concentrations_all[name] for name in self.model.state_names
            }
        except KeyError as error:
            raise ValueError(
                f"pathway state {error.args[0]!r} is absent from the owning phase"
            ) from error

        indices = [phase.name_species.index(name) for name in self.model.state_names]
        amounts = np.array([concentrations[name] * volume for name in self.model.state_names])  # [mol]
        transfer_rates = np.zeros(len(indices))  # [mol/s]
        for transfer in self.mass_transfer:
            index = self.model.state_names.index(transfer['species'])
            transfer_rates[index] += (transfer['kla_per_s']  # [mol/s]
                * (transfer['saturation_mol_m3'] - concentrations[transfer['species']]) * volume)
        if biomass == 0.:
            # A sterile culture has no metabolic source; declared physical gas
            # transfer remains active. Do not divide by biomass or invent cells.
            species_rate = np.zeros(phase.num_species)  # [kg/s]
            species_rate[indices] = transfer_rates * np.asarray(phase.mw)[indices] / 1000.  # [kg/s]
            self.last_solution = None
            self.last_provider_result = None
            return TransferResult(
                state_rates={StateKey('mass_j', phase_ref): species_rate,
                             StateKey('biomass_kg', phase_ref): 0.},
                aux={'population_status': 'absent', 'pathway_solution': None,
                     'process': kwargs.get('process'),
                     'source_rates_kg_s': dict(zip(phase.name_species, species_rate))},
                net_mass_rate=float(species_rate.sum()))
        inlet_mass = kwargs.get('inlet_rates', {}).get(StateKey('mass_j', phase_ref),  # [kg/s]
                                                      np.zeros(phase.num_species))
        supply = self.unit_converter.convert(np.asarray(inlet_mass)[indices], 'kg', 'mol',  # [mol/s]
                                             molecular_weight_g_mol=np.asarray(phase.mw)[indices])
        outlet_mass = kwargs.get('outlet_rates', {}).get(StateKey('mass_j', phase_ref),
                                                       np.zeros(phase.num_species))  # [kg/s], signed withdrawal
        supply += self.unit_converter.convert(np.asarray(outlet_mass)[indices], 'kg', 'mol',
                                              molecular_weight_g_mol=np.asarray(phase.mw)[indices])  # [mol/s]
        source_matrix = (self.model.source_matrix * self.unit_converter.exchange_scale  # [mol/s per flux unit]
                         * biomass * self.unit_converter.per_second)
        if self._step_s:
            availability = LinearInventoryAvailability(
                amounts, source_matrix * self._step_s, (transfer_rates + supply) * self._step_s)
        else:
            availability = LinearInventoryAvailability.boundary(amounts, source_matrix, transfer_rates + supply)
        uptake_result = None
        limits = None
        if self.uptake_provider is not None:
            snapshot = SimpleNamespace(concentrations_mmol_l=concentrations_all,
                                       volume_l=volume * 1000., biomass_kg=biomass,
                                       temperature_k=temperature_k)
            uptake_result = self.uptake_provider.evaluate(snapshot, self.conditions)
            expected_unit = f'mol/(kgDW {self.flux_time_unit[2:]})'
            if dict(uptake_result.units) != dict.fromkeys(self.uptake_outputs, expected_unit):
                raise ValueError('provider uptake units must be mol per kgDW per declared time unit')
            limits = {name: value / self.unit_converter.exchange_scale  # [flux unit]
                      for name, value in uptake_result.rates.items()}
        solution = self.model.solve_fluxes(concentrations, biomass / volume, availability=availability,
                                           uptake_limits=limits)
        self.last_solution = solution
        flux_time = self.flux_time_unit[2:]
        keys = self.model.exchange_keys('growth_rate')
        provider_result = RateProviderResult(
            rates={**dict(zip(keys,
                              solution.extracellular_rates * self.unit_converter.exchange_scale)),
                   "growth_rate": solution.growth_rate},
            units={**{name: f"mol/(kgDW {flux_time})"
                      for name in keys},
                   "growth_rate": f"1/{flux_time}"},
            provider_id="pathway-optimization",
            version="1",
            inside_validity_domain=(uptake_result.inside_validity_domain if uptake_result else True),
            diagnostics={"provider_type": "constraint-based",
                         "solver_status": solution.status,
                         "solver_message": solution.message, "uptake_provider": uptake_result},
        )
        self.last_provider_result = provider_result
        per_second = self.unit_converter.per_second  # [1/s per 1/flux time]

        # A dot product followed by one transfer addition has at most n+1
        # rounding stages per term. Bound cancellation before converting the
        # signed result to mass, using only the actual fluxes (not LP bounds).
        operations = (len(solution.fluxes) + 1) * np.finfo(float).eps  # [-]
        gamma = operations / (1. - operations)  # [-], standard gamma_(n+1)
        scale = abs(source_matrix) @ abs(solution.fluxes) + abs(transfer_rates)  # [mol/s]
        molecular_weights = np.asarray(phase.mw)[indices]  # [g/mol]
        species_mass_rate = np.zeros(phase.num_species)  # [kg/s]
        species_mass_rate[indices] = self.unit_converter.mass_rates(
            source_matrix @ solution.fluxes + transfer_rates, molecular_weights,
            amount_unit='mol', time_unit='s')
        budget = np.zeros_like(species_mass_rate)  # [kg/s]
        budget[indices] = self.unit_converter.mass_rates(
            gamma * scale, molecular_weights, amount_unit='mol', time_unit='s')
        transfer_mass = np.zeros_like(species_mass_rate)  # [kg/s]
        transfer_mass[indices] = self.unit_converter.mass_rates(
            transfer_rates, np.asarray(phase.mw)[indices], amount_unit='mol', time_unit='s')
        cancellation = _balance_supply(phase.mass_j, species_mass_rate, inlet_mass + outlet_mass,
                                       len(solution.fluxes), self._step_s, transfer_mass)  # [kg/s]
        biomass_rate = solution.growth_rate * biomass * per_second  # [kgDW/s]

        return TransferResult(
            state_rates={
                StateKey("mass_j", phase_ref): species_mass_rate,
                StateKey("biomass_kg", phase_ref): biomass_rate,
            },
            aux={"pathway_solution": solution, "rate_provider": provider_result,
                 "material_cancellation": {StateKey("mass_j", phase_ref): cancellation},
                 "material_rate_error_budget": {StateKey("mass_j", phase_ref): budget},
                 "process": kwargs.get("process"),
                 "source_rates_kg_s": dict(zip(phase.name_species, species_mass_rate))},
            net_mass_rate=float(species_mass_rate.sum() + biomass_rate),
        )


# Reconcile biological targets before constructing accepted source terms.
class RateReconciledCulture(ReportedRates, ThermalBiology):
    """Reconcile an arbitrary kinetic rule graph with an input-declared network.

    Kinetic rules predict exchange fluxes; a steady-state network closure
    reconciles them subject to ``S v = 0``, bounds and inventory feasibility.
    Accepted fluxes, times the population and ``exchange_scale``, give species
    sources. The population is cell count [10^6 cell] or dry biomass [kgDW];
    unit comments write either basis as [population].
    On fixed steps the population follows ``X exp((mu - kd) dt)`` and sources
    use the trapezoidal mean population.

    Parameters
    ----------
    definition : CultureModelDefinition or Mapping
        Kinetic and reconciliation declaration.
    network : MetabolicNetworkDefinition
        Steady-state reaction network.
    initial_state : Mapping[str, float]
        Initial population, product [g] and, for cell counts, dead cells and
        IVCD.
    conditions : Mapping[str, float]
        Declared operating conditions; required and nonempty.
    rate_provider : Mapping
        Kinetic provider declaration.
    target_floor : float, optional
        Legacy residual floor in network coordinates.
    """

    get_outlet_contributions = biological_outlet_contributions

    requires_inlet_rates = True
    extensive_states = ('viable_cells_million', 'dead_cells_million', 'product_g')

    def __init__(self, definition, network, initial_state, *, conditions,
                 rate_provider, target_floor=None):
        """Validate mappings, compile flux bases and initialize population states.

        Parameters
        ----------
        definition : CultureModelDefinition or Mapping
            Kinetic and reconciliation declaration.
        network : MetabolicNetworkDefinition
            Steady-state reaction network.
        initial_state : Mapping[str, float]
            Initial states: ``viable_cells_million``, ``dead_cells_million`` [10^6
            cell], ``product_g`` [g], ``ivcd_million_cell_day_per_ml`` [10^6 cell
            day/mL]; or ``biomass_kg`` [kgDW] and ``product_g``.
        conditions : Mapping[str, float]
            Declared operating conditions.
        rate_provider : Mapping
            Kinetic provider declaration.
        target_floor : float, optional
            Legacy residual floor in network coordinates.

        Raises
        ------
        ValueError
            Mappings reference unknown species or reactions, exchange roles
            disagree with the mappings, conditions are missing, a death increment
            is malformed, population states are mixed, or an initial state is
            negative or nonfinite.

        Notes
        -----
        The closure tolerance ``2e-7`` [-] is the relative balance and bound
        tolerance used to accept a reconciled flux; it is a numerical setting of
        this mechanism, not a biological parameter.
        """
        super().__init__()
        if isinstance(definition, Mapping):
            definition = CultureModelDefinition.from_mapping(definition)
        self.definition = definition
        self.network = network
        if definition.kinetic_outputs.get('death_increment') is not None and not definition.flux_basis:
            raise ValueError('death_increment requires declared flux_basis')
        self.population_state = ('biomass_kg' if initial_state.get('biomass_kg') is not None
                                 else 'viable_cells_million')
        self.unit_converter = BioreactorUnitConverter(definition, population_basis=(
            'kgDW' if self.population_state == 'biomass_kg' else '10^6 cell'))
        reactions = set(network.reaction_ids)
        referenced = (set(definition.internal_reactions)
                      | set(definition.kinetic_outputs["exchange_fluxes"])
                      | {definition.product_mapping["reaction"]})
        for mapping in definition.exchange_mappings:
            referenced.add(mapping["reaction"])
            if mapping["species"] not in definition.extracellular_species:
                raise ValueError("exchange mapping references an unknown extracellular species")
            if not np.isfinite(float(mapping["internal_coefficient"])):
                raise ValueError("exchange mapping coefficient must be finite")
        if referenced - reactions:
            raise ValueError(f"culture mappings reference unknown reactions: {sorted(referenced - reactions)}")
        mapped = {item["reaction"] for item in definition.exchange_mappings}
        mapped.add(definition.product_mapping["reaction"])
        mapped.add(definition.kinetic_outputs.get("growth_reaction"))
        for reaction, role in network.exchange_roles.items():
            if (role == "tracked") != (reaction in mapped):
                raise ValueError("exchange role disagrees with reactor inventory mapping")
        self.closure = RateReconciledMFAClosure(
            network, (() if definition.reconciliation_policy != "relative-regularized"
                      else definition.internal_reactions), tolerance=2e-7
        )
        if not isinstance(conditions, Mapping) or not conditions:
            raise ValueError("conditions must be supplied explicitly")
        self.conditions = dict(conditions)
        outputs = definition.kinetic_outputs
        states = set(CultureSnapshot.__annotations__) - {'concentrations_mmol_l'}
        states.add('viable_cell_density_million_ml')
        available = dict(state=states, condition=self.conditions, parameter=definition.parameters,
                         constant=definition.constants, concentration=definition.extracellular_species)
        self._set_reported_rates(outputs.get('reported_rates', {}), expressions=True)
        for name, entry in self.reported_rates.items():
            if 'expression' in entry:
                _validate_references(entry['expression'], f'reported_rates.{name}',
                                     ref=None, accepted_flux=reactions, **available)
                continue
            expected = self.unit_converter.expected_rate_units.get(entry['rule'], entry['unit'])
            if expected != entry['unit']:
                raise ValueError('a rule cannot have conflicting source and reported units')
        growth_reaction = outputs.get("growth_reaction")
        if growth_reaction is not None:
            if growth_reaction not in dict(outputs["exchange_fluxes"]):
                raise ValueError("growth_reaction must name a declared exchange target")
            conversion = self.unit_converter.growth_scale
            if not np.isfinite(conversion) or conversion <= 0.0:
                raise ValueError("growth_flux_to_per_day must be finite and positive")
        required_outputs = tuple(dict.fromkeys((
            outputs["growth"], outputs["death"],
            *(entry['rule'] for entry in self.reported_rates.values() if 'rule' in entry),
            *(rule for entry in self.reported_rates.values() if 'expression' in entry
              for rule in sorted(_references(entry['expression']))),
            *((outputs["dead_removal"],) if outputs.get("dead_removal") else ()),
            *dict(outputs["exchange_fluxes"]).values(),
            *(item["rate_output"] for item in definition.degradation_mappings),
        )))
        self.death_increment = outputs.get('death_increment')
        if self.death_increment is not None:
            declaration = self.death_increment
            if (not isinstance(declaration, Mapping) or set(declaration) != {'unit', 'expression'}
                    or declaration['unit'] != '1/day' or not definition.flux_basis):
                raise ValueError('death_increment requires expression, unit 1/day and declared flux_basis')
            expression = declaration['expression']
            try:
                flux_names = _references(expression, 'accepted_flux')
                _validate_references(expression, 'expression', ref=required_outputs,
                                     accepted_flux=None, **available)
            except ValueError as error:
                raise ValueError(f'death_increment: {error}') from error
            if flux_names - set(outputs['exchange_fluxes']):
                raise ValueError('death_increment references an undeclared exchange flux')
        self.rate_provider = build_rate_provider(
            rate_provider, definition, required_outputs
        )
        if isinstance(self.rate_provider, RuleGraphRateProvider):
            for rule in definition.rule_graph:
                _validate_references(rule['expression'], rule['identifier'], ref=None, **available)
        groups = {name: 'exchange' for name in outputs['exchange_fluxes']
                  if name not in definition.untargeted_exchanges}
        if definition.product_mapping['reaction'] in groups:
            groups[definition.product_mapping['reaction']] = 'product'
        if growth_reaction in groups:
            groups[growth_reaction] = 'growth'
        if definition.reconciliation_policy == 'unit-scaled':
            self.target_scales = self.unit_converter.reconciliation_target_scales(
                definition.reconciliation_scaling, groups)
        else:
            self.target_floors, self.target_floor, self.internal_scale = (
                self.unit_converter.reconciliation_scales(
                    definition.reconciliation_scaling, groups, target_floor))
        self.reset()

        state_names = (
            ("viable_cells_million", "10^6 cell"),
            ("dead_cells_million", "10^6 cell"),
            ("product_g", "g"),
            ("ivcd_million_cell_day_per_ml", "10^6 cell day/mL"),
        )
        if self.population_state == 'biomass_kg':
            if any(initial_state.get(name) is not None for name in (
                    'viable_cells_million', 'dead_cells_million', 'ivcd_million_cell_day_per_ml')):
                raise ValueError('declare either biomass or cell-count population states')
            cell_states = {'viable_cells_million', 'dead_cells_million',
                           'ivcd_million_cell_day_per_ml', 'viable_cell_density_million_ml'}
            if any(_references(rule['expression'], 'state') & cell_states
                   for rule in definition.rule_graph):
                raise ValueError('cell-count rules require a cell-count population')
            if definition.kinetic_outputs.get('dead_removal'):
                raise ValueError('dead-cell removal requires a cell-count population')
            state_names = (('biomass_kg', 'kgDW'), ('product_g', 'g'))
            self.extensive_states = ('biomass_kg', 'product_g')
        self.solver_states = tuple(
            StateVariable(name, 1, units, state_type="diff")
            for name, units in state_names
        )
        for name, _ in state_names:
            _check_real_values(initial_state[name], name)
            value = float(initial_state[name])  # [state-specific units declared in initial_state]
            if not np.isfinite(value) or value < 0.0:
                raise ValueError(f"initial {name} must be finite and nonnegative")
            setattr(self, name, value)
        self._update_exposed_attributes()
        self._timers = {}

    def _snapshot(self, phase: LiquidPhase, completed_state: Mapping) -> CultureSnapshot:
        """Build the same accepted-state view for kinetics and result replay.

        Parameters
        ----------
        phase : LiquidPhase
            Liquid masses [kg], volume [m3] and temperature [K].
        completed_state : Mapping
            Native state keys with declared population/product units.

        Returns
        -------
        CultureSnapshot
            Concentrations [mmol/L], volume [L], temperature [K] and populations.
        """
        values = {  # [declared population/product units], indexed by native state name.
            key.name: float(completed_state[key])
            for key in self.solver_state_keys
        }
        volume_l = biological_volume(phase) * 1000.0  # [L], auxiliary populations/product are separate
        concentrations = {  # [mmol/L]
            name: float(mass / mw * 1e6 / volume_l)
            for name, mass, mw in zip(phase.name_species, phase.mass_j, phase.mw)
            if name in self.definition.extracellular_species
        }
        snapshot_values = values
        if self.population_state == 'biomass_kg':
            snapshot_values = dict(viable_cells_million=0., dead_cells_million=0.,
                                   ivcd_million_cell_day_per_ml=0., **values)
        snapshot = CultureSnapshot(concentrations, volume_l, **snapshot_values,
                                   temperature_k=self.thermal_temperature(phase))
        return snapshot

    def compute_reported_rate(self, state_var: StateVariable, time: float,
                              completed_state: Mapping, context, **kwargs) -> float:
        """Report kinetic targets or expressions of accepted instantaneous fluxes.

        Parameters
        ----------
        state_var : StateVariable
            Output field carrying its declared unit and phase identity.
        time : float
            Reporting time [s].
        completed_state : Mapping
            Accepted native state, including population quantities.
        context : MultiPhaseVessel
            Isolated native replay vessel with accepted phase values.
        **kwargs
            Additional native output context.

        Returns
        -------
        float
            Diagnostic in its declared unit. A rule reports kinetic demand;
            an expression uses the accepted instantaneous fluxes at the replay
            state, including inlet/outlet supply. It does not reconstruct a
            past fixed-step average or assert transfer capacity.

        Raises
        ------
        ValueError
            Provider units disagree with the diagnostic declaration, or the
            expression produces a nonfinite value.
        MetabolicInfeasibleError, MetabolicNumericalError
            Native replay cannot accept the constrained flux solution.

        Notes
        -----
        ``accepted_flux`` leaves use original network coordinates without
        conversion, including each reaction's amount, population and time
        basis. Expressions must explicitly convert heterogeneous flux units.
        Native replay isolates these evaluations from the integration state.
        """
        phase = context.phase_states.get_phase(state_var.phaseref)
        snapshot = self._snapshot(phase, completed_state)
        entry = self.reported_rates[state_var.name]
        if 'expression' in entry:
            # Reuse native source assembly so inventory constraints see actual
            # inlet and withdrawal supply, rather than a separately solved model.
            _, buffer = context.material_balances(time, completed_state, limiter_dt=0.)  # [s]; instantaneous replay.
            auxiliary = next(item for item in buffer.aux[buffer.INTRAPHASE]
                             if item['process'].mechanism is self)
            solution = auxiliary['flux_solution']
            fluxes = dict(zip(solution.reaction_ids, solution.fluxes))  # [network flux units]
            value = float(_evaluate(entry['expression'], auxiliary['rate_provider'].rates,
                          self.definition, snapshot, self.conditions, fluxes))  # [entry unit]
            if not np.isfinite(value):
                raise ValueError('reported expression must produce a finite value')
            return value
        result = self.rate_provider.evaluate(snapshot, self.conditions)
        if result.units.get(entry['rule']) != entry['unit']:
            raise ValueError('provider output units disagree with reported rates')
        return result.rates[entry['rule']]

    # Report represented conservation and preserve native lifecycle behavior.
    def audit_conservation(self):
        """Report network consistency and exchanges without reactor inventories.

        Returns
        -------
        dict
            Network stoichiometric audit, flux-basis source, representation and
            scope statement, closed-uptake screen, boundary exchanges not mapped to
            reactor species, the active inventory-constraint mode, and whether
            growth and death are coupled to accepted fluxes.
        """
        report = self.network.audit_conservation()
        report["flux_basis"] = "DECLARED" if self.definition.flux_basis else "LEGACY_UNVERIFIED"
        report["representation"] = self.network.representation
        report["scope"] = ("Structural test of declared species, not complete chemical or elemental closure; "
                           "reduced networks can omit cofactor counterparts and other material pools.")
        report["closed_uptake"] = self.network.audit_closed_uptake()
        mapped = {item["reaction"] for item in self.definition.exchange_mappings}
        mapped.add(self.definition.product_mapping["reaction"])
        growth = self.definition.kinetic_outputs.get("growth_reaction")
        if growth is not None:
            mapped.add(growth)
        report["untracked_exchanges"] = [
            {"reaction": reaction.reaction_id,
             "stoichiometry": dict(reaction.stoichiometry),
             "role": self.network.exchange_roles.get(reaction.reaction_id, "unspecified"),
             "lower_bound": reaction.lower_bound,
             "upper_bound": reaction.upper_bound}
            for reaction in self.network.reactions
            if reaction.reaction_id in self.network.exchange_reaction_ids
            and reaction.reaction_id not in mapped]
        report["inventory_constraints"] = (
            "FIXED_STEP" if self._step_s is not None and self._step_s > 0.
            else "BOUNDARY")
        report["growth_coupled_to_flux"] = growth is not None
        report['post_reconciliation_death'] = self.death_increment is not None
        return report

    def __deepcopy__(self, memo):
        """Copy runtime state while sharing immutable network declarations.

        Parameters
        ----------
        memo : dict
            ``copy.deepcopy`` memo dictionary.

        Returns
        -------
        RateReconciledCulture
            Shallow-copied mechanism with its own closure and timers.
        """
        duplicate = object.__new__(type(self))
        memo[id(self)] = duplicate
        duplicate.__dict__ = self.__dict__.copy()
        duplicate.closure = RateReconciledMFAClosure(
            self.network, self.closure.internal_reaction_ids,
            tolerance=self.closure.tolerance,
        )
        duplicate._timers = {}
        return duplicate

    def reset(self) -> None:
        """Clear the warm start, step, provider results and reconciliation diagnostics."""
        self.closure.last_diagnostics = None
        self.last_reconciliation_relative_bound = None  # [-]
        self.previous_solution = None
        self.last_rates = None  # [declared provider output units; None before evaluation]
        self.last_solution = None
        self.last_provider_result = None
        self.last_population_rates = None  # [1/day for rate fields; None before evaluation]
        self._step_s = None  # [s; None selects instantaneous rates]

    def prepare_step(self, step_s):
        """Declare the fixed propagation interval for exact population updates.

        Parameters
        ----------
        step_s : float
            Next fixed step [s].
        """
        self._step_s = float(step_s)  # [s]

    # Build target rates and solve the actual constrained reconciliation.
    def _targets(self, exchange_fluxes):
        """Apply the declared reconciliation policy to the selected fluxes.

        Parameters
        ----------
        exchange_fluxes : Mapping[str, float]
            Kinetic target fluxes in network coordinates.

        Returns
        -------
        tuple of ReconciliationTarget
            Targets and residual scales in network flux units. Unit-scaled
            targets retain their relative weights, unweighted targets share
            a scale, and relative regularization uses a floor per reaction.
        """
        if self.definition.reconciliation_policy == 'unit-scaled':
            common = max(abs(value) / self.target_scales[reaction]  # [-]
                         for reaction, value in exchange_fluxes.items()) or 1.
            return tuple(ReconciliationTarget(reaction, value, self.target_scales[reaction] * common)
                         for reaction, value in exchange_fluxes.items())
        if self.definition.reconciliation_policy == "unweighted":
            # One common scale conditions the objective without changing its minimizer.
            scale = max(max(abs(value) for value in exchange_fluxes.values()), self.target_floor)  # [network flux]
            return tuple(ReconciliationTarget(reaction, value, scale)
                         for reaction, value in exchange_fluxes.items())
        targets = []
        for reaction, value in exchange_fluxes.items():
            scale = max(abs(value), self.target_floors[reaction])  # [network flux]
            targets.append(ReconciliationTarget(reaction, value, scale))
        return tuple(targets)

    def _solve(self, exchange_fluxes, availability=None):
        """Reconcile kinetic targets under the declared policy.

        Parameters
        ----------
        exchange_fluxes : Mapping[str, float]
            Kinetic target fluxes in network coordinates; untargeted exchanges are
            removed.
        availability : LinearInventoryAvailability, optional
            Inventory feasibility constraint.

        Returns
        -------
        FluxSolution
            Accepted network fluxes.

        Raises
        ------
        MetabolicInfeasibleError
            No target interval up to the declared maximum relative bound is
            feasible.

        Notes
        -----
        The relative-regularized policy widens each target interval from
        ``[0.5 v, 1.5 v]`` by ``reconciliation_bound_increment`` until
        ``reconciliation_relative_bound``; 0.5 is the fixed starting half-width
        [-] of that declared search.
        """
        exchange_fluxes = {reaction: value for reaction, value in exchange_fluxes.items()  # [declared network flux units]
                           if reaction not in self.definition.untargeted_exchanges}
        targets = self._targets(exchange_fluxes)
        if self.definition.reconciliation_policy != "relative-regularized":
            self.last_reconciliation_relative_bound = None
            return self.closure.solve(
                MetabolicEnvironment({}, self.conditions), self.previous_solution,
                targets=targets, internal_scale=1., availability=availability)

        exclusions = set(self.definition.normalization_exclusions)
        internal_scale = abs(sum(value for reaction, value in exchange_fluxes.items()  # [network flux]
                                 if reaction not in exclusions))
        internal_scale = (max(internal_scale, self.target_floor) if self.internal_scale is None  # [network flux units]
                          else self.internal_scale)
        maximum = self.definition.reconciliation_relative_bound  # [-], declared half-width cap
        increment = self.definition.reconciliation_bound_increment  # [-], search spacing
        last_fraction = maximum - 0.5  # [-], widening beyond the initial half-width
        fractions = np.append(np.arange(0.0, last_fraction, increment), last_fraction)  # [-]
        # Include the exact cap even when the increment does not divide its span;
        # never evaluate a more permissive interval than the user declared.
        last_error = None
        network_lower, network_upper = self.network.bounds({})  # [network flux units]
        positions = {name: i for i, name in enumerate(self.network.reaction_ids)}
        for fraction in fractions:
            bounds = {}  # [network flux units]
            for target in targets:
                ends = ((0.5 - fraction) * target.value,  # [network flux units]
                        (1.5 + fraction) * target.value)
                i = positions[target.reaction_id]
                bounds[target.reaction_id] = (max(min(ends), network_lower[i]),  # [network flux units]
                                              min(max(ends), network_upper[i]))
            if any(low > high for low, high in bounds.values()):
                last_error = MetabolicInfeasibleError(
                    'target interval conflicts with declared reaction bounds',
                    network_id=self.network.network_id, lower_bounds=network_lower,
                    upper_bounds=network_upper, status='conflicting-bounds')
                continue
            environment = MetabolicEnvironment(bounds, self.conditions)
            try:
                solution = self.closure.solve(
                    environment, self.previous_solution, targets=targets,
                    internal_scale=internal_scale, availability=availability,
                )
                self.last_reconciliation_relative_bound = 0.5 + float(fraction)  # [-]
                return solution
            except MetabolicInfeasibleError as error:
                last_error = error
        raise MetabolicInfeasibleError(
            "rate targets are infeasible within the explicitly declared "
            f"maximum relative reconciliation bound {maximum:g}",
            network_id=self.network.network_id,
            lower_bounds=last_error.lower_bounds,
            upper_bounds=last_error.upper_bounds,
            status=last_error.status,
            environment_context=self.conditions,
        ) from last_error

    # Derive actual available inventories on the configured physical bases.
    def _availability(self, phase, rules, values, matrix, other, supply):
        """Map all declared exchanges and degradation into joint inventory constraints.

        Parameters
        ----------
        phase : LiquidPhase
            Current phase; supplies ``mass_j`` [kg] and ``mw`` [g/mol].
        rules : Mapping[str, float]
            Provider rates, including growth and death [1/day] and degradation
            rates [1/day].
        values : Mapping[str, float]
            Current mechanism states; the population entry is used.
        matrix : ndarray, shape (n_species, n_reactions)
            Species change per unit network flux [-].
        other : ndarray, shape (n_species,)
            Degradation source rates [mmol/day] for boundary constraints.
        supply : ndarray, shape (n_species,)
            Inlet supply [mmol/day].

        Returns
        -------
        LinearInventoryAvailability, InventoryAvailability or None
            Boundary rate constraints without a fixed step; end-of-step inventory
            constraints with population exposure on a fixed step.
        """
        definition = self.definition
        reactions = list(self.network.reaction_ids)
        growth_reaction = definition.kinetic_outputs.get('growth_reaction')
        amounts = np.asarray(phase.mass_j) / np.asarray(phase.mw) * 1e6  # [mmol]
        if self._step_s is None or self._step_s <= 0.0:
            return LinearInventoryAvailability.boundary(
                amounts, matrix * values[self.population_state] * self.unit_converter.exchange_scale,
                other + supply, growth_index=None if growth_reaction is None else reactions.index(growth_reaction))
        step_day = self._step_s / definition.constants['seconds_per_day']  # [day]
        # Preserve the propagation scheme's established multiplication order;
        # near depletion, roundoff can select a different constrained optimum.
        increment = supply * step_day  # [mmol]
        species = list(phase.name_species)
        for mapping in definition.degradation_mappings:
            source = species.index(mapping['source'])
            loss = rules[mapping['rate_output']] * amounts[source] * step_day  # [mmol]
            increment[source] -= loss
            for product, coefficient in mapping['products'].items():
                increment[species.index(product)] += float(coefficient) * loss
        return InventoryAvailability(
            amounts, matrix, increment, viable=values[self.population_state],
            step_day=step_day, cell_flux_scale=self.unit_converter.exchange_scale,
            growth=rules[definition.kinetic_outputs['growth']],
            death=rules[definition.kinetic_outputs['death']],
            growth_index=None if growth_reaction is None else reactions.index(growth_reaction),
            growth_conversion=(1.0 if growth_reaction is None else
                               self.unit_converter.growth_scale))

    # Return accepted source rates and the existing native thermal handoff.
    def _evaluate_balance(self, phase: LiquidPhase, completed_state: Mapping, **kwargs) -> TransferResult:
        """Compute a full balance before publishing its rates and warm start.

        Parameters
        ----------
        phase : LiquidPhase
            Native liquid phase with species masses [kg] and volume [m3].
        completed_state : Mapping
            Native population, product and exposure states in declared units.
        **kwargs
            Signed inlet and outlet species rates [kg/s] by state key.

        Returns
        -------
        TransferResult
            Material [kg/s] and auxiliary state rates [state unit/s] with diagnostics.

        Raises
        ------
        ValueError, MetabolicInfeasibleError, MetabolicNumericalError
            Invalid rates, infeasible constraints or failed numerical checks.
        """
        phase_ref = self.solver_state_keys[0].phaseref
        snapshot = self._snapshot(phase, completed_state)
        values = {key.name: float(completed_state[key]) for key in self.solver_state_keys}
        volume_l = snapshot.volume_l  # [L].
        concentrations = snapshot.concentrations_mmol_l  # [mmol/L].
        provider_result = self.rate_provider.evaluate(snapshot, self.conditions)
        self.unit_converter.validate_rate_units(provider_result.units)
        rules = provider_result.rates
        outputs = self.definition.kinetic_outputs
        death = rules[outputs["death"]]  # [1/day]
        if not np.isfinite(death) or death < 0.:
            raise ValueError("basal death must be finite and nonnegative")
        exchange_fluxes = {  # [declared network flux units]
            reaction: rules[rule]
            for reaction, rule in dict(outputs["exchange_fluxes"]).items()
        }
        species_index = {name: i for i, name in enumerate(phase.name_species)}
        reaction_index = {name: i for i, name in enumerate(self.network.reaction_ids)}
        matrix = np.zeros((phase.num_species, len(reaction_index)))  # [-]
        for mapping in self.definition.exchange_mappings:
            matrix[species_index[mapping['species']], reaction_index[mapping['reaction']]] += (
                -float(mapping['internal_coefficient']))
        other = np.zeros(phase.num_species)  # [mmol/day]
        for mapping in self.definition.degradation_mappings:
            source = mapping['source']
            loss = rules[mapping['rate_output']] * concentrations[source] * volume_l  # [mmol/day]
            other[species_index[source]] -= loss
            for product, coefficient in mapping['products'].items():
                other[species_index[product]] += float(coefficient) * loss
        inlet_mass = kwargs.get('inlet_rates', {}).get(StateKey('mass_j', phase_ref),  # [kg/s]
                                                      np.zeros(phase.num_species))
        supply = self.unit_converter.convert(inlet_mass, 'kg', 'mmol',  # [mmol/day]
                                             molecular_weight_g_mol=phase.mw) * self.definition.constants['seconds_per_day']
        outlet_mass = kwargs.get('outlet_rates', {}).get(StateKey('mass_j', phase_ref),
                                                       np.zeros(phase.num_species))  # [kg/s], signed withdrawal
        supply += self.unit_converter.convert(outlet_mass, 'kg', 'mmol',
                    molecular_weight_g_mol=phase.mw) * self.definition.constants['seconds_per_day']  # [mmol/day]
        solution = self._solve(exchange_fluxes, self._availability(
            phase, rules, values, matrix, other, supply))
        fluxes = dict(zip(solution.reaction_ids, solution.fluxes))  # [declared network flux units]

        viable = values[self.population_state]  # [10^6 cell] or [kgDW]
        growth = rules[outputs["growth"]]  # [1/day]
        if outputs.get("growth_reaction") is not None:
            growth = (fluxes[outputs["growth_reaction"]]  # [1/day]
                      * self.unit_converter.growth_scale)
        extra_death = 0.0  # [1/day]
        if self.death_increment is not None:
            accepted = {name: fluxes[name] * self.unit_converter.exchange_scale  # [mmol/(population day)]
                        for name in outputs['exchange_fluxes']}
            product_reaction = self.definition.product_mapping['reaction']
            if product_reaction in accepted:
                accepted[product_reaction] = (fluxes[product_reaction]  # [g/(population day)]
                    * self.unit_converter.product_mass * self.unit_converter.product_scale)
            if outputs.get('growth_reaction') is not None:
                accepted[outputs['growth_reaction']] = growth  # [1/day]
            extra_death = float(_evaluate(self.death_increment['expression'], rules,  # [1/day]
                self.definition, snapshot, self.conditions, accepted))
            if not np.isfinite(extra_death) or extra_death < 0.0:
                raise ValueError('death_increment must be finite and nonnegative')
            # Recheck the smaller exposure: less biological production can
            # matter when it offsets an independent degradation source term.
            death += extra_death
            if self._step_s is not None and self._step_s > 0.0:
                actual_rules = dict(rules, **{outputs['death']: death})
                availability = self._availability(phase, actual_rules, values, matrix, other, supply)
                if not self.closure._acceptable(solution.fluxes, solution.lower_bounds,
                                               solution.upper_bounds, availability):
                    raise MetabolicNumericalError('post-reconciliation death invalidates step inventories; '
                                                 'reduce the step or use adaptive integration')
        population_rates = dict(growth=growth, basal_death=rules[outputs['death']],  # [rate fields: 1/day; growth_source: descriptive label]
            death_increment=extra_death, death=death, net_growth=growth-death,
            growth_source='accepted_flux' if outputs.get('growth_reaction') else 'kinetics')
        dead_removal = (rules[outputs["dead_removal"]]  # [1/day]
                        if outputs.get("dead_removal") else 0.0)
        if dead_removal < 0.0:
            raise ValueError("the configured dead-cell removal rate is negative")
        seconds_per_day = self.definition.constants["seconds_per_day"]  # [s/day]
        step_s = self._step_s  # [s]
        if step_s is None or step_s <= 0.0:
            viable_after = viable  # [population]
            average_viable = viable  # [population]
            viable_rate = viable * (growth - death) / seconds_per_day  # [population/s]
            dead_rate = (viable * death - values.get("dead_cells_million", 0.)  # [10^6 cell/s]
                         * dead_removal) / seconds_per_day
        else:
            step_day = step_s / seconds_per_day  # [day]
            viable_after = viable * np.exp((growth - death) * step_day)  # [population]
            average_viable = 0.5 * (viable + viable_after)  # [population]
            viable_rate = (viable_after - viable) / step_s  # [population/s]
            # Exact frozen system: X'=(growth-death)X, D'=death*X-removal*D.
            # expm1 preserves its continuous limit when growth-death+removal=0.
            combined_rate = growth - death + dead_removal  # [1/day]
            dead_survival = np.exp(-dead_removal * step_day)  # [-]
            if combined_rate == 0.:
                new_dead = death * viable * step_day * dead_survival  # [10^6 cell]
            elif combined_rate > 0.:
                new_dead = (death * viable_after
                            * (-np.expm1(-combined_rate * step_day))
                            / combined_rate)  # [10^6 cell]
            else:
                new_dead = (death * viable * dead_survival
                            * np.expm1(combined_rate * step_day)
                            / combined_rate)  # [10^6 cell]
            old_dead = values.get("dead_cells_million", 0.)  # [10^6 cell]
            dead_rate = (new_dead + old_dead * np.expm1(-dead_removal * step_day)) / step_s  # [10^6 cell/s]
        mmol_scale = self.unit_converter.exchange_scale  # [mmol/(population day) per flux unit]
        mmol_per_day = (matrix @ solution.fluxes) * average_viable * mmol_scale  # [mmol/day]
        material_key = StateKey('mass_j', phase_ref)
        inlet_rate = kwargs.get('inlet_rates', {}).get(material_key,
                                                      np.zeros(phase.num_species))  # [kg/s]
        outlet_rate = kwargs.get('outlet_rates', {}).get(material_key,
                                                        np.zeros(phase.num_species))  # [kg/s]
        transport_mass = abs(inlet_rate) + abs(outlet_rate)  # [kg/s]
        transport_scale = self.unit_converter.convert(transport_mass, 'kg', 'mmol',
            molecular_weight_g_mol=phase.mw) * seconds_per_day  # [mmol/day]
        source_scale = transport_scale + (abs(matrix) @ abs(solution.fluxes)) * average_viable * mmol_scale  # [mmol/day]
        species_rate = self.unit_converter.mass_rates(  # [kg/s]
            mmol_per_day, phase.mw, amount_unit='mmol', time_unit='s') / seconds_per_day
        for mapping in self.definition.degradation_mappings:
            source = mapping['source']
            rate = rules[mapping['rate_output']] * concentrations[source] * volume_l  # [mmol/day]
            index = species_index[source]
            species_rate[index] -= self.unit_converter.mass_rates(
                rate, phase.mw[index], amount_unit='mmol', time_unit='s') / seconds_per_day
            source_scale[index] += abs(rate)  # [mmol/day]
            for product, coefficient in mapping['products'].items():
                index = species_index[product]
                species_rate[index] += self.unit_converter.mass_rates(
                    rate * float(coefficient), phase.mw[index],
                    amount_unit='mmol', time_unit='s') / seconds_per_day
                source_scale[index] += abs(rate * float(coefficient))  # [mmol/day]

        # This metadata carries the same declared numerical feasibility budget
        # into the native material boundary; it is not a prediction uncertainty.
        # Audit the actual returned mass basis before advertising any allowance.
        operation_count = len(solution.fluxes) + 1  # [-], dot product plus reconstruction
        fraction = operation_count * np.finfo(float).eps  # [-], reconstruction dot arithmetic
        gamma = fraction / (1. - fraction)  # [-], conservative gamma_n allowance
        reference = np.maximum(abs(solution.lower_bounds), abs(solution.upper_bounds))  # [network flux]
        reconstruction = (abs(matrix) @ reference) * average_viable * mmol_scale  # [mmol/day]
        source_budget = self.closure.tolerance * source_scale + gamma * reconstruction  # [mmol/day]
        material_budget = self.unit_converter.mass_rates(
            source_budget, phase.mw, amount_unit='mmol', time_unit='s') / seconds_per_day  # [kg/s]
        if not np.isfinite(material_budget).all():
            raise MetabolicNumericalError('nonfinite original-unit material feasibility budget')
        net_source = species_rate + inlet_rate + outlet_rate  # [kg/s]
        if np.any((phase.mass_j <= 0.) & (net_source < -material_budget)):
            raise MetabolicNumericalError('accepted metabolic source exceeds its original-unit '
                                          'numerical feasibility budget at an empty inventory')

        cancellation = _balance_supply(phase.mass_j, species_rate, inlet_rate + outlet_rate,
                                       len(solution.fluxes), step_s)  # [kg/s]

        product = self.definition.product_mapping
        product_rate = (fluxes[product["reaction"]]  # [g/day]
            * self.unit_converter.product_mass * average_viable * self.unit_converter.product_scale)
        if product_rate < 0.0:
            raise ValueError("the configured cumulative-product rate is negative")
        state_rates = {  # [mass_j: kg/s; cells: 10^6 cell/s; product: g/s; IVCD: 10^6 cell day/(mL s)]
            StateKey("mass_j", phase_ref): species_rate,
            StateKey("viable_cells_million", phase_ref): viable_rate,
            StateKey("dead_cells_million", phase_ref): dead_rate,
            StateKey("product_g", phase_ref): product_rate / seconds_per_day,
            StateKey("ivcd_million_cell_day_per_ml", phase_ref): (
                0.5 * (viable + viable_after) / (volume_l * 1000.0) / seconds_per_day
            ),
        }
        if self.population_state == 'biomass_kg':
            state_rates = {key: value for key, value in state_rates.items()
                           if key.name in {'mass_j', 'product_g'}}
            state_rates[StateKey('biomass_kg', phase_ref)] = viable_rate  # [kgDW/s]
        result = TransferResult(
            state_rates,
            {"flux_solution": solution, "rate_provider": provider_result,
             "material_cancellation": {material_key: cancellation},
             "material_rate_error_budget": {material_key: material_budget},
             "process": kwargs.get("process"),
             "source_rates_kg_s": dict(zip(phase.name_species, species_rate))},
            float(species_rate.sum()),
        )
        self.previous_solution = self.last_solution = solution
        self.last_provider_result = provider_result
        self.last_rates = rules  # [declared provider output units]
        self.last_population_rates = population_rates
        return result

    def get_solver_state_rates(self, *, phase: LiquidPhase, completed_state: Mapping,
                               **kwargs) -> TransferResult:
        """Evaluate kinetics, reconcile fluxes, and return native culture balances.

        Parameters
        ----------
        phase : LiquidPhase
            Current phase; supplies ``mass_j`` [kg], ``mw`` [g/mol], ``vol``
            [m3] and live ``temp`` [K].
        completed_state : Mapping
            Native completed state with the population, product and IVCD states.
        **kwargs
            ``inlet_rates`` maps the phase ``mass_j`` key to inlet mass rates
            [kg/s], counted as supply in inventory constraints. Optional signed
            ``outlet_rates`` reserve withdrawal on the same species/basis.

        Returns
        -------
        TransferResult
            Species mass rates [kg/s]; population rates [10^6 cell/s] or
            [kgDW/s]; product rate [g/s]; IVCD rate [10^6 cell day/(mL s)]; and the
            flux solution and provider result in ``aux``.
            ``aux`` also retains the native ``process`` and accepted named
            ``source_rates_kg_s`` [kg/s] for the energy hook.

        Raises
        ------
        ValueError
            WorkingVolume is absent, provider units disagree with the flux
            basis, or a basal death rate, death increment, dead-cell removal or product rate
            is negative.
        MetabolicNumericalError
            A post-reconciliation death increment invalidates fixed-step
            inventories.
        MetabolicInfeasibleError
            Targets cannot be reconciled within the declared bounds.

        Notes
        -----
        With a fixed step, frozen viable and dead populations solve the coupled
        linear system exactly: ``X'=(growth-death)*X`` and
        ``D'=death*X-dead_removal*D``. Death includes newly formed viable cells.
        Exchange and product exposure retain the existing trapezoidal rule;
        changing kinetic coefficients still requires step refinement.

        At an empty pool the two opposing flows are balanced only within
        arithmetic roundoff. ``aux['material_cancellation']`` retains the signed
        discrepancy [kg/s] before this adjustment, by material key.
        ``aux['material_rate_error_budget']`` reports an explicitly audited
        numerical feasibility budget [kg/s] for each material species. The
        native vessel combines it with assembly roundoff at empty inventories;
        this never changes a returned rate or replaces independent inventory
        acceptance checks. It is not statistical/model uncertainty or a proven
        forward-error bound for arbitrarily ill-conditioned reconciliation.
        """
        # The closure records its own diagnostics before the vessel checks finish.
        diagnostics = self.closure.last_diagnostics
        bound = self.last_reconciliation_relative_bound  # [-]
        try:
            return self._evaluate_balance(phase, completed_state, **kwargs)
        except Exception:
            self.closure.last_diagnostics = diagnostics
            self.last_reconciliation_relative_bound = bound
            raise
