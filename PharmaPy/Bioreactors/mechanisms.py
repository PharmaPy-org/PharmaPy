"""Generic biological mechanisms for native PharmaPy vessel balances.

The mechanisms translate input-declared biological closures into native
``Mechanism`` rate contributions without embedding organism, pathway-count,
species, or fitted-parameter assumptions.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Optional
import numpy as np

from PharmaPy.DataClasses import StateKey, StateVariable, TransferResult
from PharmaPy.Mechanisms import Mechanism
from PharmaPy.Phases_Refactored import LiquidPhase
from .culture import _references, _validate_graph
from .BioreactorUnitConverter import BioreactorUnitConverter
from .input_format import _finite_number
from .rate_providers import build_rate_provider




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

    def get_solver_state_rates(self, **kwargs):
        """Return the working-volume derivative.

        Parameters
        ----------
        **kwargs
            Native mechanism arguments; unused.

        Returns
        -------
        TransferResult
            ``d(working_volume)/dt`` [m3/s]; no species mass is transferred.
        """
        return TransferResult(state_rates={self.solver_state_keys[0]: self.volume_rate},
                              aux={}, net_mass_rate=0.)


# Evaluate explicit biological rates on native phase states.
class ConfiguredRates(Mechanism):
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
        self.reported_rates = dict(model.get('reported_rates', {}))
        for name, entry in self.reported_rates.items():
            if (not isinstance(name, str) or not name.isidentifier()
                    or not isinstance(entry, dict) or set(entry) != {'rule', 'unit', 'basis'}
                    or any(not isinstance(value, str) or not value for value in entry.values())):
                raise ValueError('reported_rates require named rule, unit and physical basis')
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
                      'state': {'volume_l'}}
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
            Current phase; concentration [kg/m3], volume [m3], weights [g/mol].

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
            volume_l=BioreactorUnitConverter.convert(phase.vol, 'm3', 'L'))
        result = self.rate_provider.evaluate(snapshot, self.conditions)
        if dict(result.units) != self.expected_rate_units:
            raise ValueError('provider output units disagree with configured volumetric rates')
        return result

    def add_output_state_variables(self, state_collection, overwrite=False, *, process):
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

    def compute_reported_rate(self, state_var, time, completed_state, context, **kwargs):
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

    def get_overrides(self, name=None):
        """Declare that no phase property hooks are replaced.

        Parameters
        ----------
        name : str, optional
            Property name being queried.

        Returns
        -------
        dict or None
            Empty mapping for the full query; None for a named property.
        """
        return {} if name is None else None

    def audit_conservation(self):
        """Report that configured rules carry no elemental balance.

        Returns
        -------
        dict
            ``{'status': 'NOT_CHECKED', 'reason': ...}``.
        """
        return {'status': 'NOT_CHECKED', 'reason': 'Configured kinetic rules do not declare elemental balances.'}

    # Construct accepted species and biological auxiliary source terms.
    def get_solver_state_rates(self, phase, process, **kwargs):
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
            Species mass rates [kg/s] and the provider result in ``aux``.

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
                              {'rate_provider': result}, float(mass_rates.sum()))




# Reconcile biological targets before constructing accepted source terms.
