
"""
Created on Fri July 10 2026

@author: zhillma
Refactored the code by dcasasor
"""
from PharmaPy.Phases_Refactored import BasePhase
from PharmaPy.MixedPhases_Refactored import MixedPhase, MixedStream

from PharmaPy.ProcessControl_Refactored import Controller
from PharmaPy.Results import DynamicResult
from PharmaPy.IntegratorBackends import default_integrator
from PharmaPy.Connections import interpolate_inputs
from PharmaPy.Errors import InventoryTrialError, PharmaPyValueError



import copy
from collections.abc import Mapping
from typing import Optional
import numpy as np
import os
import warnings
from PharmaPy.DataClasses import *



eps = np.finfo(float).eps
# Conservative operation allowance per scaled write: six availability/ratio
# operations, six quadratic-saturation operations, three correction operations
# and one absolute-rate accumulation. Used only to distinguish arithmetic
# cancellation from empty-pool depletion; it is not a physical rate allowance.
_LIMITER_ROUNDOFF_OPERATIONS = 16  # [-]

class MultiPhaseVessel():

    # Declared on the class so a subclass can override it. Assigning it in
    # __init__ would shadow the subclass value with None on every instance,
    # and Connections and SimExec branch on it, so a shadowed value silently
    # takes a flowsheet down the wrong path. Spellings match the rest of
    # PharmaPy: 'Batch', 'Semibatch', 'Continuous'.
    oper_mode = None

    # Whether mechanism states carried per unit volume (a crystal population
    # per m3 of slurry) are diluted as the vessel volume changes. See
    # add_dilution_terms; the crystallizers switch it on.
    dilutes_intensive_states = False

    def __init__(self,integrator=None,temp_ref=273.15,
     isothermal=False, reset_states=False, controller=None, h_conv=0, 
      state_events={},
      adiabatic=False,Phases=None,
      basis='mass_j',ht_mode="jacket",diam=0,area_base=0,
      emit_events=True, positivity_horizon: float=1.0, limiter_policy: str="smooth"):
        """Set up the vessel; phases, kinetics and connections come later.

        Parameters
        ----------
        integrator : IntegratorBackend, optional
            Backend that solves the vessel. None, the default, gives
            ``default_integrator()``: CVode when Assimulo is installed,
            otherwise SciPy LSODA.
        temp_ref : float, optional
            Reference temperature of the enthalpies [K]. Defaults to 273.15.
        isothermal : bool, optional
            Hold the temperature fixed, with no energy balance.
        reset_states : bool, optional
            Passed to the state initialization.
        controller : Controller, optional
            Operating controller; a fresh ``Controller()`` by default.
        h_conv : float, optional
            Vessel-side heat-transfer coefficient [W/m**2/K], combined in
            series with the utility's own coefficient when a ``Utility`` is
            assigned. Defaults to 0, which only suits a vessel that never
            receives a utility; assigning one then raises
            ``PharmaPyValueError``. The legacy tanks default to 1000.
        state_events : list, optional
            State events the integrator should locate.
        adiabatic : bool, optional
            Exchange no heat with the utility.
        Phases : sequence of BasePhase, optional
            Initial phases; usually set later through ``Phases``.
        basis : str, optional
            Material state basis; ``'mass_j'`` (species masses [kg]).
        ht_mode : str, optional
            ``'jacket'``; a coil is not implemented.
        diam : float, optional
            Vessel diameter [m], for the jacket area.
        area_base : float, optional
            Base area [m**2], for the jacket area.
        emit_events : bool, optional
            Hand the mechanisms' and controller's switching surfaces to the
            integrator.
        positivity_horizon : float, optional
            Finite nonnegative window over which depletion is anticipated [s].
            Zero disables look-ahead throttling; the default is 1 s.

        limiter_policy : {"smooth", "hard"}, optional
            Transfer throttling policy. The native smooth default rounds the
            saturation transition; hard uses min(ratio, 1) and preserves exactly
            feasible withdrawals, introducing a derivative kink at ratio one.

        Raises
        ------
        ValueError
            ``positivity_horizon`` is negative or nonfinite, or the limiter policy is unknown.
        """

        if not np.isfinite(positivity_horizon) or positivity_horizon < 0.0:
            raise ValueError("positivity_horizon must be finite and nonnegative")

        # Built here rather than as a default argument: a default is
        # evaluated once at class-definition time, so every vessel in the
        # session would share one controller object, and a level controller's
        # target_volume would leak between unrelated vessels.
        if controller is None:
            controller = Controller()

        if isothermal and controller is not None:
            assert 'global_temp' not in controller.states and 'temp' not in controller.states, "Cannot change the temperature of an isothermal unit"

        self.basis = basis
        self.adiabatic = adiabatic
        self.isothermal = isothermal

        self.controller = controller #TODO ZZ refactor analyze_controls to give a Controls dataclass, an empty one if controls None

        
        # Phase init
        self._Phases = None
        self._phase_connections = []
        self._intraphase_processes = []

        #heat transfer
        if ht_mode == "coil":
            raise NotImplementedError(
                "ht_mode='coil' is not implemented; see issue #168"
            )
        if ht_mode not in ("jacket", "bath"):
            raise ValueError(
                f"Invalid ht_mode {ht_mode!r}; valid options are 'jacket', 'bath'"
            )
        self.area_ht = None
        self._Utility = None
        self.ht_mode = ht_mode
        self.h_conv = h_conv
        self.diam = diam
        self.area_base = area_base
        self.temp_ref = temp_ref #enthalpy ref

        #State events
        if state_events is None:
            state_events = []
        self.state_event_list = state_events
        self.stopped_by_event = False

        # Whether mechanisms and the controller hand their switching
        # surfaces to the integrator. Root-finding pays off when a surface
        # is actually crossed and the step size is limited by that crossing;
        # it is pure overhead when the step size is limited by something
        # else, and the cost is per-step (and heavier under diffeqpy, where
        # every condition evaluation crosses into Python). Measure before
        # assuming it helps.
        self.emit_events = emit_events

        #state initialization, all types
        self._initialize_states(reset_states)
        
        #port initialization
        self._inlet_connections = []
        self._outlet_connections = []

        if Phases is not None:
            self.Phases = Phases

        #Integrator
        self.integrator = (integrator if integrator is not None
                           else default_integrator())

        # Window over which depletion is anticipated, in seconds.
        #
        # Both positivity guards use it: calculate_scale throttles the outlet
        # and cross-phase terms so a phase inventory survives this long, and
        # RxnKinetics scales its reaction extents on the same window. It is
        # not the solver step -- it is a fixed look-ahead, so a species whose
        # inventory would not last this long is throttled no matter how short
        # a step the integrator is actually taking.
        #
        # Shrinking it throttles less and lets a species approach zero more
        # closely; 1.0 is the value every result on this branch was produced
        # with, so it stays the default.
        self.positivity_horizon = positivity_horizon  # [s]
        if not isinstance(limiter_policy, str) or limiter_policy not in {"smooth", "hard"}:
            raise ValueError("limiter_policy must be smooth or hard")
        self.limiter_policy = limiter_policy




    @property
    def Phases(self):
        return self._Phases
    
    @Phases.setter
    def Phases(self, phases):
        incoming = MixedPhase(self._as_phases(phases))

        # Connections stamps transferred_from_uo on material handed over by
        # an upstream unit. The old units merged that material into whatever
        # had already been configured -- a crystallizer is given its seed
        # solid and receives its liquid from upstream (Crystallizers.py
        # appends rather than replaces). Replacing outright would discard
        # the solid phase along with its population-balance mechanism, so
        # merge by phase family: an arriving phase supersedes the configured
        # one of the same family, and any family not present is added.
        if getattr(phases, 'transferred_from_uo', False) \
                and self._Phases is not None:

            incoming = MixedPhase(self._merge_by_family(incoming.Phases))

        self._Phases = incoming
        self._post_set_phases()

    def _as_phases(self, matter):
        """Accept held-up phases, or a stream to be converted into them.

        Connections hands a continuous unit's outlet -- a MixedStream --
        straight to the destination's Phases. A semibatch vessel accepts an
        incoming flow by definition, so converting the stream to its phase
        form is exactly right. A batch vessel does not: a continuous unit
        feeding a batch one needs a holding vessel between them to turn a
        flow into a charge, so say that rather than failing obscurely deep
        inside MixedPhase with "All phases must be PharmaPy Phase objects".
        """
        is_stream = getattr(matter, 'is_stream', False) or isinstance(
            matter, MixedStream)

        if not is_stream:
            return matter

        if self.oper_mode == 'Batch':
            raise TypeError(
                f"{type(self).__name__} is a batch unit and cannot be fed "
                "directly from a continuous one: a flow has to be "
                "accumulated into a charge first. Put a holding vessel "
                "(PharmaPy.Containers.DynamicCollector) between them."
            )

        return matter.to_phase()

    def _merge_by_family(self, arrivals):
        """Substitute arriving phases into the configured ones by family.

        Matching is positional within a family: the first arriving liquid
        replaces the first configured liquid, the second the second, and so
        on. Breaking on the first match of a family instead would let two
        arriving liquids overwrite the same slot and silently drop one.
        """
        merged = list(self._Phases.Phases)
        used = set()

        for arriving in arrivals:
            for idx, existing in enumerate(merged):
                if idx in used:
                    continue
                if existing.phase_family == arriving.phase_family:
                    merged[idx] = arriving
                    used.add(idx)
                    break
            else:
                merged.append(arriving)

        return merged
        
    

    def _basis_units(self):

        units = {
            "mass_j": "kg",
            "mass_conc": "kg/m3",
            "mole_j": "kmol",
            "mole_conc": "kmol/m3"
        }

        return units[self.basis]
    
    def _material_state_definition(self)->StateVariable:

        return StateVariable(
            name=self.basis,
            dim=self.Phases.num_species,
            units=self._basis_units(),
            index=self.Phases.name_species,
            
        )

    def _post_set_phases(self):
        self.define_material_states()
        self.initialize_default_states()
        self.configure_default_connections()
        self.nomenclature() 
    def configure_default_connections(self):
        """Hook for subclasses to create default outlet connections."""
        pass
    def initialize_default_states(self):
        """
        Assign the default differential states after phases are set.

        Returns
        -------
        None
            Updates ``phase_states`` in place through
            ``default_diff_states_from_phases``.
        """
        self.default_diff_states_from_phases()
    def _initialize_state_collections(self):

        self.phase_states = PhaseStateCollection()

        # States exposed to solver
        self.solver_state_collection = StateCollection()

        # States exposed as outputs
        self.output_state_collection = StateCollection()

    @property
    def Inlet(self):
        raise AttributeError("Inlet is a convenience API for setting inlet_connections")


    @Inlet.setter
    def Inlet(self, inlet):

        inlet= inlet if isinstance(inlet,(list,tuple)) else [inlet]

        self._create_default_connections('inlet_connections',inlet)
    
    @property
    def inlet_connections(self)->list[StreamConnection]:
        return self._inlet_connections


    @inlet_connections.setter
    def inlet_connections(self, connections):

        if not isinstance(connections, (list,tuple)):
            raise TypeError(
                "inlet_connections should be a list or tuple"
            )

        if not all(
            isinstance(c, StreamConnection)
            for c in connections
        ):
            raise TypeError(
                "inlet_connections must contain StreamConnection objects")

        self._inlet_connections = connections
    def _create_default_connections(self,connection_attr, inlet_streams):

        connections = []

        for stream in inlet_streams:

            if not isinstance(stream, MixedStream):
                stream = MixedStream(stream)

            mappings = []

            counts = {}

            for phase in stream:

                phase_type = (phase.phase_family.lower())

                idx = counts.get(phase_type, 0)
                counts[phase_type] = idx + 1

                ref = PhaseRef(phase_type, idx)

                mappings.append(
                    PhaseMapping(
                        source_phaseref=ref,
                        sink_phaseref=ref
                    )
                )

            connections.append(
                StreamConnection(
                    stream=stream,
                    phase_mappings=mappings
                )
            )
        setattr(self,connection_attr,connections)

    @property
    def outlet_connections(self)->list[StreamConnection]:
        return self._outlet_connections
    
    @outlet_connections.setter
    def outlet_connections(self,connections):

        if not isinstance(connections, (list,tuple)):
            raise TypeError("outlet_connections should be a list or tuple")
        
        if not all(isinstance(c, StreamConnection) for c in connections):
            raise TypeError(
                "outlet_connections must contain StreamConnection objects")

        self._outlet_connections = connections

    @property
    def Outlet(self):
        """
        The unit's single outlet stream.

        After a solve this is the resolved stream, carrying the flows and
        composition the vessel actually discharged. Before one it is the
        connection's stream, which still holds the configured template.

        AttributeError raised in a property is indistinguishable from a
        missing attribute, so Python falls through to __getattr__ and the
        caller sees a bare "Outlet" instead of the reason. Every message
        here therefore says what is actually wrong.
        """

        conditions = self.outlet_conditions

        if conditions is not None and conditions.streams:

            if len(conditions.streams) == 1:
                return conditions.streams[0].stream

            raise AttributeError(
                f"This unit resolved {len(conditions.streams)} outlet "
                "streams. Use outlet_conditions to pick one."
            )

        # Backward compatibility before solve
        if len(self.outlet_connections) == 1:
            return self.outlet_connections[0].stream

        if not self.outlet_connections:
            # A batch or semibatch vessel discharges its contents rather
            # than a stream, so it legitimately has no outlet connection.
            # The old units modelled this by setting Outlet to the final
            # phase (Reactors.py: 'self.Outlet = self.Liquid_1'), which is
            # what a downstream unit in a flowsheet expects to receive.
            if self.oper_mode != 'Continuous' and self._Phases is not None:
                return self.Phases

            raise AttributeError(
                f"{type(self).__name__} has no outlet connections. "
                "Continuous units define one in "
                "configure_default_connections; batch units have none."
            )

        raise AttributeError(
            "Multiple outlet connections exist. "
            "Use outlet_connections instead.")
    
    @Outlet.setter
    def Outlet(self,outlet):
        outlet = outlet if isinstance(outlet,(list,tuple)) else [outlet]
        self._create_default_connections('outlet_connections',outlet)

    # =================================================================
    # Legacy flowsheet protocol
    #
    # SimExec and Connections were written against the pre-refactor unit
    # operations and read a handful of attributes off every unit they
    # execute. They are supplied here so a MultiPhaseVessel can sit in a
    # flowsheet next to old units. None of this is used by the vessel
    # itself; it is a translation layer and should be deleted once the
    # remaining unit operations are ported.
    # =================================================================

    # Connections.PassPhases sets this on a Semibatch destination.
    material_from_upstream = False

    # Only meaningful for units with several named outlets (none yet).
    default_output = None

    # Populated by SimExec when it walks the graph.
    bipartite = None
    names_upstream = None

    @property
    def is_continuous(self):
        """Connections uses this to decide whether the downstream unit
        receives the whole outlet trajectory or only its final point."""
        return self.oper_mode == 'Continuous'

    @property
    def states_di(self):
        """Solver state description, in the shape the old units publish.

        Results.SimulationResult skips any unit whose states_di is None, so
        with every unit refactored the summary table came out empty and
        Results.pprint called max() on it -- raising at the very end of
        SolveFlowsheet, after all the physics had already run, and leaving
        flst.result and flst.connections unassigned.

        StateVariable.as_dict already emits dim/units/type/index, which is
        exactly what that summary reads.
        """
        if self.solver_state_collection is None:
            return None

        return {
            self.solver_state_collection.format_key(key): state.as_dict()
            for key, state in self.solver_state_collection.states.items()
        }

    def flatten_states(self):
        """No-op kept for SimExec, which calls this after every solve.

        Old units accumulate a list of per-run state arrays in
        profiles_runs and stack them here. The refactored vessel already
        stores one flat array per state in self.result, so there is
        nothing to stack."""
        return self.result

    def _population_state_names(self):
        """Population states the solid phases publish, e.g. distrib or mu_n.

        Named by the mechanism rather than hardcoded, so a crystallizer
        using moments publishes its moment set the way an FVM one
        publishes its distribution. Hardcoding 'distrib' meant a moments
        crystallizer advertised a state it never emitted, and a downstream
        unit received no population at all.
        """
        names = []

        for phase in self.Phases.Phases:

            if phase.phase_family != 'solid':
                continue

            for mechanism in getattr(phase, 'mechanisms', None) or ():

                name = getattr(mechanism, 'flow_state_name', None)

                if name and name not in names:
                    names.append(name)

        return names

    @property
    def names_states_out(self):
        """State names carried by the outlet, in the vocabulary the old
        NameAnalyzer expects. Mirrors the old CSTR/BatchReactor lists."""
        names = ['mole_conc']

        names.extend(self._population_state_names())

        names.append('temp')
        names.append('vol_flow' if self.is_continuous else 'vol')

        return names

    @property
    def names_states_in(self):
        """Inlet state names, in the vocabulary the old NameAnalyzer wants.

        Not simply names_states_out. A vessel's OUTLET carries an amount
        but its INLET carries a flow, whatever the vessel's own operating
        mode. A semibatch vessel used to advertise 'vol' here, so
        NameAnalyzer had nothing to map an upstream 'vol_flow' onto and
        quietly dropped it from y_inlet -- the trajectory then arrived
        without the one state that says how fast material is entering.

        Continuous vessels already say 'vol_flow', and a batch vessel is
        never fed (Connections only builds y_inlet when the destination is
        not Batch), so in practice this only changes semibatch inlets.
        """
        names = self.names_states_out

        if self.oper_mode != 'Batch':
            names = ['vol_flow' if name == 'vol' else name
                     for name in names]

        return names

    @property
    def outputs(self):
        """Outlet trajectory as {state name: array}, which Connections
        attaches to the transferred matter as y_upstream.

        Returns None before a solve, which is what the old units do and
        what SimExec tests for."""
        if self.result is None:
            return None

        out = {}

        conc = getattr(self.result, 'mole_conc_liquid0', None)
        if conc is not None:
            out['mole_conc'] = np.asarray(conc)

        for population_name in self._population_state_names():
            distrib = getattr(self.result,
                              population_name + '_solid0', None)
            if distrib is None:
                continue
            # The solver state is already a number DENSITY per m3 of
            # slurry, which is the basis old PharmaPy moved between units:
            # MSMPR.material_balances feeds the received
            # u_inputs['Inlet']['distrib'] straight into
            # tau_inv * (input_distrib - distrib). It used to be an absolute
            # count and was divided by the vessel volume here; that division
            # is now wrong twice over.
            distrib = np.asarray(distrib, dtype=float)

            out[population_name] = distrib

        temp = getattr(self.result, 'global_temp', None)
        if temp is not None:
            out['temp'] = np.asarray(temp)

        num_t = len(np.asarray(self.result.time))

        if self.is_continuous:
            flow = getattr(self.result, 'outlet_vol_flow', None)
            out['vol_flow'] = (np.full(num_t, getattr(self.Outlet, 'vol_flow', 0.0))
                               if flow is None else np.ravel(np.asarray(flow)))
        else:
            vol = getattr(self.result, 'vessel_vol', None)
            out['vol'] = (np.full(num_t, self.Phases.vol) if vol is None
                          else np.ravel(np.asarray(vol)))

        return out

    

    def define_material_states(self):


        material_state = self._material_state_definition()
        counts = {}
        for i, phase in enumerate(self.Phases):
            phase_type = phase.phase_family.lower()
            idx=counts.get(phase_type,0)
            counts[phase_type] = idx+1
            phase_ref = PhaseRef(
                phase_type=phase_type,
                index=idx
            )

            self.phase_states.add(
                phase_ref,
                copy.deepcopy(material_state)
            )

    def default_diff_states_from_phases(self):
        """
        Mark the default material state for every phase as differential.

        Unit operations that require different behavior should override this
        method or modify `phase_states` after phase initialization.
        """
        # do nothing if the phases are already marked diff
        if any(
            state.state_type == "diff"
            for phasestate in self.phase_states
            for state in self.phase_states[phasestate.phaseref].states.values()
        ):
            return
        for phasestatevar in self.phase_states:
            if phasestatevar.state.name==self.basis:
                phasestatevar.state.update_variable('state_type','diff')

    @property
    def phase_connections(self)->list[PhaseConnection]:
        return self._phase_connections
    
    @phase_connections.setter
    def phase_connections(self,connections:list):
        if not all([isinstance(c,PhaseConnection) for c in connections]):
            raise TypeError("phase_connections should all be PhaseConnection objects")
        if not isinstance(connections,list):
            raise TypeError("phase_connections is expected to be a list")
        self._phase_connections = connections
        self.nomenclature(overwrite=True)

    @property
    def intraphase_processes(self)->list[IntraPhaseProcess]:
        return self._intraphase_processes
    
    @intraphase_processes.setter
    def intraphase_processes(self, regions):

        if not isinstance(regions, list):
            raise TypeError(
                "reaction_regions is expected to be a list"
            )

        if not all(
            isinstance(r, IntraPhaseProcess)
            for r in regions
        ):
            raise TypeError(
                "reaction_regions should all be "
                "ReactionRegion objects"
            )

        self._intraphase_processes = regions

        self.nomenclature(overwrite=True)
    
    @property
    def Utility(self):
        return self._Utility

    @Utility.setter
    def Utility(self, utility):
        """Attach the heat-transfer utility and register the duty output.

        Parameters
        ----------
        utility : CoolingWater or compatible
            Utility carrying its own film coefficient ``h_conv`` [W/m**2/K]
            and inlet conditions.

        Raises
        ------
        PharmaPyValueError
            If the vessel's ``h_conv`` is not positive. The overall
            coefficient is the series combination
            ``1 / (1/h_conv + 1/utility.h_conv)``, which has no value for the
            constructor default ``h_conv=0``.
        """
        if not self.h_conv > 0:
            raise PharmaPyValueError(
                '%s was built with h_conv=%r; a positive vessel-side '
                'heat-transfer coefficient [W/m**2/K] is required before a '
                'Utility can be assigned.' % (type(self).__name__, self.h_conv))

        self.u_ht = 1 / (1 / self.h_conv + 1 / utility.h_conv)  # [W/m**2/K]
        self._Utility = utility
        self.output_state_collection.add(
            StateVariable(
                name="q_ht",
                dim=1,
                units="W",
                state_type="post",
                compute_value=self.compute_qht_value
            ),overwrite=True
        )
        

    
    def complete_state(self, state:dict, time:float)->dict[StateKey]:

        completed = state.copy()

        controlled = self.controller.compute_states(
            time=time,
            completed_state=completed,
            unit=self,
        )

        completed.update(controlled)

        required_states = (
            self.solver_state_collection.states
            | self.output_state_collection.states
        )

        for statekey, variable in required_states.items():

            if statekey in completed:
                continue

            
            # Pull from phases/state sources
            if statekey == StateKey("global_temp"):
                value = self.get_default_temperature()
            else:
                value = self.get_state_value(statekey)

            if value is not None:
                completed[statekey] = value

        return completed
    def get_phase_ref(self, phase):
        for phase_ref in self.phase_states.phasestates:

            if self.Phases.get_phase_from_ref(phase_ref) is phase:
                return phase_ref

        raise ValueError(
            "The phase associated with the mechanism is not a phase "
            "belonging to this vessel."
        )
    def get_default_temperature(self):
        return self.Phases[0].temp
    
    def get_state_value(self, statekey):

        # phase-associated state
        if statekey.phaseref is not None:

            phase = self.phase_states.get_phase(statekey.phaseref)

            value = getattr(phase, statekey.name, None)

            if value is not None:
                return value

            # A phase delegates to the mechanisms in its own `mechanisms`
            # list, but a mechanism attached to an intraphase process is not
            # in that list, so its states have to be found directly.
            return self.get_mechanism_state_value(statekey)

        # unit operation state
        value = getattr(self, statekey.name, None)

        if value is not None:
            return value

        return self.get_mechanism_state_value(statekey)

    def get_mechanism_state_value(self, statekey):
        """Initial value for a solver state owned by a mechanism."""

        for mechanism in self.iter_mechanisms():

            if mechanism.owns_state(statekey):
                return getattr(mechanism, statekey.name, None)

        return None
            
    def __getattr__(self, name):
        # For Backward compatability 
        # You should not use phase_# explicitly, 
        # everywhere should always iterate over all phases
        #Exception is setting the default phase_connections 
        # since those use the same assumptions as PharmaPy 1.0
        if name.startswith("Liquid_"):
            warnings.warn(
                f"Accessing {name!r} on {type(self).__name__} is deprecated; "
                "use self.Phases.Liquids or self.phase_states instead.",
                DeprecationWarning,
                stacklevel=2,
            )
            idx = int(name.split("_")[1]) - 1
            return self.Phases.Liquids[idx]

        if name.startswith("Solid_"):
            warnings.warn(
                f"Accessing {name!r} on {type(self).__name__} is deprecated; "
                "use self.Phases.Solids or self.phase_states instead.",
                DeprecationWarning,
                stacklevel=2,
            )
            idx = int(name.split("_")[1]) - 1
            return self.Phases.Solids[idx]

        if name.startswith("Vapor_"):
            warnings.warn(
                f"Accessing {name!r} on {type(self).__name__} is deprecated; "
                "use self.Phases.Vapors or self.phase_states instead.",
                DeprecationWarning,
                stacklevel=2,
            )
            idx = int(name.split("_")[1]) - 1
            return self.Phases.Vapors[idx]

        # A property whose getter raises AttributeError looks to Python
        # exactly like a missing attribute, so __getattr__ runs and the
        # explanation the getter raised is replaced by a bare name. Re-run
        # the getter so its own message reaches the caller.
        descriptor = getattr(type(self), name, None)

        if isinstance(descriptor, property) and descriptor.fget is not None:
            return descriptor.fget(self)

        raise AttributeError(
            f"{type(self).__name__!s} has no attribute {name!r}"
        )
       
    def _initialize_states(self,reset=False):

        self.reset_states = reset

        self.state_variables = StateCollection()

        self.input_states = StateCollection()

        self.output_states = StateCollection()

        self.elapsed_time = 0

        self.result = None
        self._initial_solver_state = None

        # Resolved outlet streams, available once the unit has been solved.
        self.outlet_conditions = None

        # Memo for evaluate_events, keyed on the exact (time, states).
        self._event_cache_key = None
        self._event_cache_values = None

        self._initialize_state_collections()

        
        
    def reset(self):

        self.controller.reset()

        self.elapsed_time = 0
        self.result = None
        self.stopped_by_event = False

        if self._initial_solver_state is not None:
            self.update_phases_from_state(self._initial_solver_state)

        for process in self.intraphase_processes:
            process.mechanism.reset()

        for connection in self.phase_connections:
            if connection.mechanism is not None:
                connection.mechanism.reset()
    
    @property
    def has_energy_balance(self):
        anytemp = any(StateKey('temp',phaseref) in self.controller.states for phaseref in self.phase_states.phasestates.keys())
        return (
            not self.isothermal
            and StateKey("global_temp") not in self.controller.states and not anytemp
        )
    @property
    def has_algebraic_balance(self):
        """
        True when some mechanism contributes a residual rather than a rate.

        Checked the way has_energy_balance is: when it is False the whole
        algebraic pass is skipped, so an ordinary ODE never pays for the
        machinery or allocates a vector of zeros to carry nothing.
        """
        return self.solver_state_collection.has_algebraic

    @property
    def has_utility_balance(self):
        return (
            self.has_energy_balance
            and self.Utility is not None
            and not self.adiabatic
        )
    
    def define_solver_states(self,overwrite=False):

        
        for phase_state in self.phase_states:
            if phase_state.state.state_type!='diff': 
                continue
            state_copy = copy.deepcopy(phase_state.state)
            state_copy.phaseref = (phase_state.phaseref)
            self.solver_state_collection.add(state_copy,overwrite)
        
        if self.has_energy_balance:

            self.solver_state_collection.add(
                StateVariable(
                    name="global_temp",
                    limit_negative_inventory=False,
                    dim=1,
                    units="K",
                    state_type='diff'
                ),overwrite
            )
            
        for connection in self.phase_connections:

            if connection.mechanism is not None:

                mechanism = connection.mechanism

                phase_ref = None

                if mechanism.owning_phase is not None:
                    phase_ref = self.get_phase_ref(mechanism.owning_phase)

                mechanism.add_solver_state_variables(
                    self.solver_state_collection,
                    overwrite=overwrite,
                    phase_ref=phase_ref,
                )

        for process in self.intraphase_processes:
            # An intraphase mechanism belongs to the phase its process runs
            # in, so that is the owner of any solver state it declares.
            process.mechanism.add_solver_state_variables(
                self.solver_state_collection,
                overwrite=overwrite,
                phase_ref=process.phaseref,
            )
    def define_output_states(self,overwrite=False):
        """Register post-solve output state variables in ``output_state_collection``.

        Parameters
        ----------
        overwrite : bool, optional
            If ``True``, replace existing entries in ``output_state_collection``;
            default ``False``.
        """
        self.recorded_output_history ={}
        self.output_state_collection.add(
            StateVariable(
                name="Total_m_in_vessel",
                dim=1,
                units="kg/s",
                state_type="post",
                compute_value=self.compute_total_mass_in_vessel
            ),overwrite
        )

        # Reported so that a downstream unit reading this unit's outputs
        # gets the real trajectory. These used to be fabricated as flat
        # arrays from the final value, which made a level-controlled outlet
        # look like a constant flow.
        self.output_state_collection.add(
            StateVariable(
                name="vessel_vol",
                dim=1,
                units="m3",
                state_type="post",
                compute_value=self.compute_vessel_volume,
            ),overwrite
        )

        if self.outlet_connections:
            self.output_state_collection.add(
                StateVariable(
                    name="outlet_vol_flow",
                    dim=1,
                    units="m3/s",
                    state_type="post",
                    compute_value=self.compute_outlet_volflow_value,
                ),overwrite
            )

        if not self.has_energy_balance:
            self.output_state_collection.add(
                StateVariable(
                                name="global_temp",
                                dim=1,
                                units="K",
                                state_type='post',
                            ),overwrite
                        )

        if self.Utility is not None:
            self.output_state_collection.add(
                StateVariable(
                    name="q_ht",
                    dim=1,
                    units="W",
                    state_type="post",
                    compute_value=self.compute_qht_value,
                ),
                overwrite,
            )
        
        # Every liquid phase reports its composition, whether or not it
        # happens to carry a reaction. This used to sit inside the
        # intraphase_processes loop below, so a crystallizer -- which has
        # no reaction -- registered no mole_conc output at all, even though
        # names_states_out advertises one. A downstream unit was then handed
        # an outlet trajectory with no liquid composition in it.
        counts = {}

        for phase in self.Phases.Phases:

            phase_type = phase.phase_family.lower()
            idx = counts.get(phase_type, 0)
            counts[phase_type] = idx + 1

            if phase_type != 'liquid':
                continue

            self.output_state_collection.add(
                StateVariable(
                    name="mole_conc",
                    dim=phase.num_species,
                    units="kmol/m3",
                    state_type="post",
                    index=phase.name_species,
                    phaseref=PhaseRef(phase_type, idx),
                    compute_value=self.compute_mole_conc_value
                ),
                overwrite
            )

        for process in self.intraphase_processes:

            process.mechanism.add_output_state_variables(
                self.output_state_collection,
                overwrite=overwrite,
                process=process
            )

        

        for conn in self.phase_connections:

            if conn.mechanism is not None:
                conn.mechanism.add_output_state_variables(
                    self.output_state_collection,overwrite
                )

    def nomenclature(self,overwrite=False):

        self.define_solver_states(overwrite)
        self.define_output_states(overwrite)
        self.name_states = self.solver_state_collection.names()
        self.dim_states = self.solver_state_collection.dims()


    @staticmethod
    def compute_total_mass_in_vessel(
            state_var,
            time,
            completed_state,
            context,
            resolved_inlets=None,
            resolved_outlets=None,
            operating_conditions=None,
        ):
        total_mass = 0
        for phase in context.Phases:
            total_mass+= phase.mass
        return total_mass
        
    @staticmethod
    def compute_vessel_volume(
            state_var,
            time,
            completed_state,
            context,
            resolved_inlets=None,
            resolved_outlets=None,
            operating_conditions=None,
        ):
        """Holdup volume at this time point.

        The replay updates the phases from the solver state before the
        output sweep runs, so reading phase.vol here gives the value at this
        time rather than at the end of the run.
        """
        return sum(phase.vol for phase in context.Phases)

    @staticmethod
    def compute_outlet_volflow_value(
            state_var,
            time,
            completed_state,
            context,
            resolved_inlets=None,
            resolved_outlets=None,
            operating_conditions=None,
        ):
        """Volumetric flow actually discharged at this time point.

        Taken from the resolved transfers rather than from the controller's
        request, so it reflects any rescaling the positivity limiter applied.
        """
        if resolved_outlets is None:
            return 0.0

        v_flow = 0.0

        for connection in resolved_outlets.streams:
            for transfer in connection:
                v_flow += transfer.vol_flow

        return v_flow
    @staticmethod
    def compute_outlet_massflow_value(
            state_var,
            time,
            completed_state,
            context,
            resolved_inlets=None,
            resolved_outlets=None,
            operating_conditions=None,
        ):

        if resolved_outlets is None:
            return 0.0

        m_flow = 0.0

        for connection in resolved_outlets.streams:
            for transfer in connection:
                m_flow += transfer.species_flow.sum()

        return m_flow
    
        
    def _get_utility_inputs(self, time):
        """Return utility inlet temperature and mass flow rate at ``time``.

        Parameters
        ----------
        time : float
            Integration time [s].

        Returns
        -------
        temp_in : float
            Utility inlet temperature [K].
        mass_flow : float
            Utility mass flow rate [kg/s].
        """
        if getattr(self.Utility, "DynamicInlet", None) is not None:
            utility_inputs = self.Utility.get_inputs(float(time))
            return (
                float(utility_inputs["temp_in"]),  # [K]
                float(utility_inputs["mass_flow"]),  # [kg/s]
            )
        return (
            float(self.Utility.temp_in),  # [K]
            float(self.Utility.mass_flow),  # [kg/s]
        )

    @staticmethod
    def compute_qht_value(
            state_var,
            time,
            completed_state,
            context,
            resolved_inlets=None,
            resolved_outlets=None,
            operating_conditions=None,
        ):
        """Compute utility heat-transfer rate at ``time``.

        Parameters
        ----------
        state_var : StateVariable
            Output state variable descriptor for ``q_ht``.
        time : float
            Integration time [s].
        completed_state : dict
            Completed state dictionary keyed by ``StateKey``.
        context : MultiPhaseVessel
            Vessel instance (or replay pseudo-vessel) owning the utility.
        resolved_inlets : StreamConditions, optional
            Resolved inlet conditions at ``time``.
        resolved_outlets : StreamConditions, optional
            Resolved outlet conditions at ``time``.
        operating_conditions : dict, optional
            Operating conditions evaluated at ``time``.

        Returns
        -------
        float
            Heat-transfer rate from the vessel to the utility [W].
        """
        if context.adiabatic or context.Utility is None:
            return 0.0  # [W]
        temp = completed_state[StateKey("global_temp")]  # [K]
        temp_ht, mass_flow_ht = context._get_utility_inputs(time)  # [K], [kg/s]

        qdot = context.get_heat_transfer_rate(
            temp,
            temp_ht,
        )  # [W]
        if mass_flow_ht > 0 and getattr(context.Utility, "cp", 0.0) > 0:
            context.Utility.temp_out = (
                temp_ht + qdot / (mass_flow_ht * context.Utility.cp)
            )  # [K]
        return qdot
    
    @staticmethod
    def compute_mole_conc_value(
            state_var,
            time,
            completed_state,
            context,
            resolved_inlets=None,
            resolved_outlets=None,
            operating_conditions=None,
        ):

        phase_ref = state_var.phaseref

        mass_key = StateKey(
            context.basis,
            phase_ref,
        )

        mass = completed_state[mass_key]

        phase = context.phase_states.get_phase(
            phase_ref
        )

        # kmol/m3
        return mass / phase.mw / phase.vol
    def update_phases_from_state(self, completed_state):

        global_temp = completed_state.get(StateKey("global_temp"))

        for phase_ref,collection in self.phase_states.phasestates.items():

            phase = self.phase_states.get_phase(phase_ref)

            updates = {}

            for variable in collection.states.values():
                key = StateKey(variable.name, phase_ref)

                if key in completed_state:
                    updates[variable.name] = completed_state[key]

            if global_temp is not None and "temp" not in updates:
                updates["temp"] = global_temp
            phase.update_from_solver_state(
                updates,
                completed_state,
                unit=self
            )

        for mechanism in getattr(self, "_workspace_mechanisms", ()):
            mechanism.update_state(completed_state, unit=self)

    def pack_state_rates(self, material_rates=None, global_rates=None,
                         algebraic_residuals=None):
        """Pack one vector the solver can consume.

        Differential slots carry the derivative; algebraic slots carry the
        residual g(y), which must be zero at a consistent solution. Keeping
        both in one vector of the same length means the backends differ only
        in how they interpret it (mass matrix, or an implicit residual), and
        unit_model's return shape never changes.

        Every solver state is visited, not just the phase-owned ones.
        Iterating the material keys alone leaves a state with no owning
        phase, currently the vessel temperature, at the zero the buffer was
        filled with, silently discarding the energy balance. material_rates
        is optional because unit_model requests the energy balance on its
        own, in which case only global_rates is supplied and the material
        slots stay zero.

        Parameters
        ----------
        material_rates : ndarray, optional
            Packed material rates [native state units/s].
        global_rates : dict, optional
            Rates of states without an owning phase, such as temperature [K/s].
        algebraic_residuals : dict, optional
            Residual per algebraic state key, in each constraint's units.

        Returns
        -------
        ndarray
            Shared work buffer in solver ordering.

        Raises
        ------
        KeyError
            An algebraic state has no residual, or a differential state has no
            rate while both rate sources are supplied.
        """

        buffer = self._solver_rate_buffer
        buffer.fill(0.0)

        material_slices = self.solver_state_collection.material_slices
        solver_slices = self.solver_state_collection.slices

        for key in self.solver_state_collection.keys:

            if key in self.solver_state_collection.algebraic_keys:
                if algebraic_residuals is not None:
                    if key not in algebraic_residuals:
                        raise KeyError(f"No algebraic residual was produced for {key}.")
                    buffer[solver_slices[key]] = np.asarray(
                        algebraic_residuals[key]
                    ).reshape(-1)
                continue

            if material_rates is not None and key in material_slices:
                buffer[solver_slices[key]] = material_rates[material_slices[key]]
                continue

            if global_rates is not None and key in global_rates:
                buffer[solver_slices[key]] = np.asarray(
                    global_rates[key]
                ).reshape(-1)
                continue

            # unit_model's diagnostic paths (mat_bce, enrgy_bce) deliberately
            # supply one half of the balances only, and the slots the other
            # half would have filled keep the zero the buffer was filled with.
            # When both halves were supplied, a key neither produced is a real
            # packing error and still raises.
            if material_rates is not None and global_rates is not None:
                raise KeyError(
                    f"No differential rate: StateKey {key} not found in material_rates or "
                    "global_rates"
                )

        return buffer

    def save_initial_solver_state(self, states=None, time=None):
        """
        Save the completed solver state corresponding to the initial condition.

        The state is saved only if an initial state has not already been
        established. This prevents subsequent solves from redefining the
        original state after the phases have mutated.
        """
        if hasattr(self, "_initial_solver_state") and self._initial_solver_state is not None:
            return self._initial_solver_state

        if states is None:
            states = self.create_solver_init_states()

        if time is None:
            time = self.elapsed_time

        unpacked_state = self.solver_state_collection.unpack(states)
        completed_state = self.complete_state(unpacked_state,time)

        self._initial_solver_state = completed_state

        return completed_state
    def unit_model(self, time, states, params=None, sw=None,
                    mat_bce=False, enrgy_bce=False,alg_bce=False, limiter_dt=None,
                    differential_only=False):
        """Evaluate the vessel right-hand side in solver ordering.

        Parameters
        ----------
        time : float
            Absolute simulation time [s].
        states : ndarray
            Packed solver states [native state units].
        params, sw : object, optional
            Native solver arguments; unused here.
        mat_bce, enrgy_bce : bool, optional
            Return only material or only energy rates. Default False.
        alg_bce : bool, optional
            Return only the algebraic residual mapping. Default False.
        limiter_dt : float, optional
            Inventory-limiting horizon [s]; defaults to ``positivity_horizon``.
            Zero disables rate throttling; negative or nonfinite values raise
            ``ValueError``.
        differential_only : bool, optional
            Skip algebraic constraints, used to initialize IDA derivatives.
            Default False.

        Returns
        -------
        ndarray or dict
            Rates [state units/s] with algebraic residuals in their slots, or
            the partial result requested by a ``*_bce`` flag.
        """
        if not hasattr(self, "model_call_count"):
            self.model_call_count = 0
        self.model_call_count += 1
        limiter_dt = (
            limiter_dt if limiter_dt is not None else self.positivity_horizon
        )
        unpacked_state = self.solver_state_collection.unpack(states)

        completed_state = self.complete_state(unpacked_state,time)

        self.update_phases_from_state(completed_state)
        # Balances
        material_rates, material_buffer = self.material_balances(
            time,completed_state, limiter_dt=limiter_dt)

        if mat_bce:
            return self.pack_state_rates(material_rates)
        global_rates = {}
        if self.has_energy_balance:
            energy_rates = self.energy_balances(time,completed_state, material_buffer)
            global_rates.update(energy_rates)

        # utility_rates = self.utility_energy_balance(
        #     time,completed_state)
        # global_rates.update(utility_rates)

        if enrgy_bce:
            return self.pack_state_rates(global_rates=global_rates)

        # Skipped entirely, like the energy balance, when no mechanism
        # declares an algebraic state: an ordinary ODE never builds or
        # carries a residual vector.
        algebraic_residuals = None

        if self.has_algebraic_balance and not differential_only:
            algebraic_residuals = self.algebraic_balances(time, completed_state)

            if alg_bce:
                return algebraic_residuals

        balances = self.pack_state_rates(material_rates=material_rates,
                                        global_rates=global_rates,
                                        algebraic_residuals=algebraic_residuals)
        assert len(balances) == len(states), (
            f"Returned {len(balances)} derivatives "
            f"for {len(states)} solver states."
        )

        self.derivatives = balances
        return balances

    def compile_structure(self):

        """Compiles the array-based representation of the unit operation's state variables and their relationships to the underlying phases and mechanisms.
        This method should be called after the unit operation's phases, mechanisms, and state variables have been defined, but before any simulation is run.
        It prepares the internal data structures for efficient numerical computation."""

        # State layouts
        self.solver_state_collection.compile()
        self.output_state_collection.compile()

        # Phase layouts
        self.phase_states.compile(self.Phases)

        # Mechanisms that run their own positivity guard read the horizon off
        # themselves rather than taking it as an argument, which would mean a
        # new keyword on every get_solver_state_rates signature. Refreshed
        # here rather than at construction because compile_structure runs at
        # the top of every solve, so a horizon changed after the mechanism was
        # built still reaches it.
        for mechanism in self.iter_mechanisms():
            mechanism.positivity_horizon = self.positivity_horizon

        # Persistent numerical buffers
        self._material_contributions = MaterialContributionBuffer(
            self.solver_state_collection.material_dim
        )

        self._solver_rate_buffer = np.empty(
            self.solver_state_collection.dim
        )

        # PhaseRef -> this phase's material inventory slice
        self._material_slice_by_phase = {}

        for key, material_slice in (
            self.solver_state_collection.material_slices.items()
        ):
            if key.name == self.basis:
                self._material_slice_by_phase[key.phaseref] = material_slice

        # Default cross-phase transfer mechanisms
        for connection in self._phase_connections:
            if connection.mechanism is None:
                connection.mechanism = DirectTransfer()

        self._compile_stream_workspaces()
        self._compile_positivity_layout()
        self.compile_events()

    def _compile_stream_workspaces(self):
        """
        Allocate one reusable stream per connection.

        Resolving a connection used to deep-copy its stream on every
        right-hand side evaluation. For a stream carrying a discretized
        phase that copy dominated the run time, so each connection now owns
        a single scratch stream that is overwritten in place instead. The
        copy still exists, so the user's connection stream is never mutated;
        it is just made once rather than tens of thousands of times.
        """

        self._inlet_workspaces = [
            copy.deepcopy(connection.stream)
            for connection in self.inlet_connections
        ]

        self._outlet_workspaces = [
            copy.deepcopy(connection.stream)
            for connection in self.outlet_connections
        ]

        # Which inlet fields a controller last overrode, per connection and
        # phase, so they can be put back when it stops overriding them.
        self._inlet_overrides_applied = {}

        # Upstream trajectory evaluated at one time, reused across the
        # several inlet resolutions that share it. Cleared here so a new
        # solve cannot read a value cached at the same time from the last.
        self._inlet_traj_cache = None

        # A stream phase shares its vessel phase's mechanisms by reference
        # (to_stream is a shallow copy), so the workspaces hold their own
        # copies and those copies have to be advanced alongside the vessel's.
        # Sharing the live mechanism instead would let resolving an outlet
        # write back into the vessel's own distribution.
        self._workspace_mechanisms = [
            mechanism
            for workspaces in (self._inlet_workspaces, self._outlet_workspaces)
            for workspace in workspaces
            for phase in workspace
            for mechanism in phase.mechanisms
        ]

    def _evaluate_inlet_trajectories(self, time):
        """Upstream inlet values at this time, or None if every feed is static.

        Connections faithfully records an upstream unit's outlet trajectory
        on the stream it hands over, but nothing here ever read it, so a
        downstream continuous unit ran on the upstream's *final* composition
        from t=0 onwards -- dimensionally sane, quietly wrong.

        Two traps. The trajectory lives on the inner phase: Inlet wraps the
        stream in a MixedStream, which declares y_upstream/y_inlet/
        time_upstream as class attributes, so reading them off the wrapper
        always yields None. And this runs twice per right-hand side
        evaluation, so the result is cached per time -- interpolate_inputs
        builds a fresh interpolant per key per call.
        """
        cached = self._inlet_traj_cache

        if cached is not None and cached[0] == time:
            return cached[1]

        out = None

        for connection_num, connection in enumerate(self.inlet_connections):

            for mapping in connection.phase_mappings:

                # Connections writes the trajectory onto whatever object it
                # was handed. When the upstream outlet is a MixedStream that
                # is the wrapper; when it is a bare stream it is the phase
                # itself. Check both rather than assuming which.
                inner = connection.stream.get_phase_from_ref(
                    mapping.source_phaseref)

                values = self._inlet_values_at(inner, time)

                if values is None:
                    values = self._inlet_values_at(connection.stream, time)

                if values is None:
                    continue

                out = {} if out is None else out
                out[(connection_num, mapping.source_phaseref)] = values

        self._inlet_traj_cache = (time, out)

        return out

    def _inlet_values_at(self, source, time):
        """Inlet field values at one time, or None when the feed is static."""
        dynamic = getattr(source, "DynamicInlet", None)

        if dynamic is not None:
            return dict(source.evaluate_inputs(time))

        if getattr(source, "y_upstream", None) is None:
            return None

        y_inlet = getattr(source, "y_inlet", None)

        if not y_inlet:
            return None

        # A crystal size distribution used to be refused here, because it
        # belongs to a mechanism rather than to the phase and so cannot go
        # through updatePhase. _apply_mechanism_inlet_states now routes it
        # to the owning mechanism instead, so it is interpolated with
        # everything else.
        times = getattr(source, "time_upstream", None)

        # A batch source reports a single time rather than a trajectory
        # (Connections.FeedConnection), so there is nothing to interpolate.
        if np.ndim(times) == 0:
            return dict(y_inlet)

        return {
            name: interpolate_inputs(time, times, values)
            for name, values in y_inlet.items()
        }

    def _apply_inlet_overrides(
        self,
        stream_phase,
        template_phase,
        ops,
        workspace_key,
        baseline=None,
    ):
        """
        Apply the upstream trajectory and controller overrides to a reused
        inlet stream.

        The workspace persists between calls, so a field the controller
        overrode on one evaluation and left alone on the next has to be
        restored. Restoring it from the connection's static template would
        overwrite the trajectory, so the trajectory is the baseline where one
        exists and the template supplies the rest. Controller overrides are
        applied last and still win.
        """
        baseline = baseline or {}

        # States owned by a mechanism cannot go through updatePhase, so
        # peel them off first and let the mechanism take them.
        baseline = self._apply_mechanism_inlet_states(stream_phase, baseline)
        ops = self._apply_mechanism_inlet_states(stream_phase, ops)

        previous = self._inlet_overrides_applied.get(workspace_key)

        if previous:

            stale = previous - ops.keys()

            if stale:
                stream_phase.updatePhase(
                    **{
                        name: (baseline[name] if name in baseline
                               else getattr(template_phase, name))
                        for name in stale
                    }
                )

        # One call, not one per field: updatePhase sets composition before
        # amount, and volume is converted to mass using the density implied
        # by that composition. Split across calls it would use a stale one.
        arriving = {name: value for name, value in baseline.items()
                    if name not in ops}

        if arriving:
            stream_phase.updatePhase(**arriving)

        if ops:
            stream_phase.updatePhase(**ops)

        self._inlet_overrides_applied[workspace_key] = set(ops)

    def _mechanism_state_names(self):
        """Names of solver states owned by a mechanism rather than a phase."""
        names = set()

        for phase in self.Phases.Phases:

            for mechanism in getattr(phase, 'mechanisms', None) or ():

                for attr in ('distribution_state_name',
                             'moments_state_name'):

                    name = getattr(mechanism, attr, None)

                    if name:
                        names.add(name)

        return names

    def _apply_mechanism_inlet_states(self, stream_phase, values):
        """Hand mechanism-owned inlet states to the mechanism.

        Returns the remaining states for the normal updatePhase path. Two
        things happen here: a state this phase's mechanism owns (a crystal
        size distribution) is applied to that mechanism, and a
        mechanism-owned state belonging to a DIFFERENT phase is dropped.
        The second matters because a trajectory is recorded per connection
        rather than per phase, so the liquid mapping is handed the solid's
        distribution as well, and updatePhase would reject it.
        """
        if not values:
            return values

        owned = {}

        for mechanism in getattr(stream_phase, 'mechanisms', None) or ():

            for attr in ('distribution_state_name', 'moments_state_name'):

                name = getattr(mechanism, attr, None)

                if name and name in values:
                    owned[name] = mechanism

        foreign = {name for name in values
                   if name in self._mechanism_state_names()
                   and name not in owned}

        # Same reason, the other way round: the solid mapping is handed
        # the liquid's concentration. A solid has no solvent, so its
        # mole_conc setter raises asking which species that is -- the
        # state simply is not the solid's to take.
        if getattr(stream_phase, 'phase_family', '').lower() != 'liquid':
            # vol_flow is a connection-level quantity describing the whole
            # stream -- resolve_inlets already skips it per phase for the
            # controller ops, for the same reason. Applied to a solid it
            # sets a volume the distribution does not support, and the
            # mechanism's set_mass override raises 'cannot scale a
            # distribution with zero third moment'. The solid's content
            # comes from its distribution, not from a volume.
            foreign |= {name for name in values
                        if name in ('mole_conc', 'mass_conc', 'vol_flow',
                                    'vol', 'mass_flow', 'mass')}

        if not owned and not foreign:
            return values

        for name, mechanism in owned.items():
            mechanism.apply_inlet_state(name, values[name])

        return {name: value for name, value in values.items()
                if name not in owned and name not in foreign}

    def _inlet_phase_shares(self, connection, trajectory):
        """Volumetric flow carried by each phase of a feed.

        An upstream unit publishes vol_flow for the WHOLE stream, so
        handing that value to every phase counts it once per phase. For a
        slurry feed that delivered liquid + solid = 1.55x the upstream
        outlet flow, and overstated the crystal feed by the same factor.
        Splitting it restores the invariant the rest of resolve_inlets
        assumes: each phase vol_flow is that phase share, and their sum is
        the stream flow.

        The solid share is its volume fraction, which the distribution
        gives directly: it is published per m3 of slurry, so
        kv * mu_3 * VOLUME_UNIT_FACTOR is already a fraction.

        Returns None when there is nothing to split -- a static feed, or a
        single-phase one whose share is the whole flow either way.
        """
        if not trajectory or 'vol_flow' not in trajectory:
            return None

        refs = [m.source_phaseref for m in connection.phase_mappings]

        if len(refs) < 2:
            return None

        total_flow = float(trajectory['vol_flow'])
        shares = {}
        solid_fraction = 0.0

        for ref in refs:

            if ref.phase_type == 'liquid':
                continue

            fraction = 0.0

            try:
                phase = self.phase_states.get_phase(ref)
            except KeyError:
                phase = None

            for mechanism in getattr(phase, 'mechanisms', None) or ():

                name = getattr(mechanism, 'flow_state_name', None)

                if name is None or name not in trajectory:
                    continue

                # The mechanism knows how to read its own population: an
                # integral over a resolved distribution, or mu_3 directly.
                fraction = mechanism.solid_volume_fraction(
                    np.asarray(trajectory[name], dtype=float))

            shares[ref] = max(fraction, 0.0)
            solid_fraction += shares[ref]

        solid_fraction = min(solid_fraction, 1.0)

        remaining = [ref for ref in refs if ref not in shares]

        if remaining:
            each = (1.0 - solid_fraction) / len(remaining)

            for ref in remaining:
                shares[ref] = each

        return {ref: share * total_flow for ref, share in shares.items()}

    def _get_inlet_workspace(self, connection_num, connection):

        workspaces = getattr(self, "_inlet_workspaces", None)

        if workspaces is None or connection_num >= len(workspaces):
            self._compile_stream_workspaces()
            workspaces = self._inlet_workspaces

        return workspaces[connection_num]

    def _get_outlet_workspace(self, connection_num, connection):

        workspaces = getattr(self, "_outlet_workspaces", None)

        if workspaces is None or connection_num >= len(workspaces):
            self._compile_stream_workspaces()
            workspaces = self._outlet_workspaces

        return workspaces[connection_num]

    def _compile_positivity_layout(self):
        """
        Precompute the flat layout used by the positivity limiter.

        The limiter runs on every right-hand side evaluation, so everything
        that depends on the state layout rather than on the state values is
        resolved once, here.
        """

        collection = self.solver_state_collection

        limited = np.zeros(collection.material_dim, dtype=bool)
        groups = []

        for key, material_slice in collection.material_slices.items():

            if not collection.states[key].limit_negative_inventory:
                continue

            limited[material_slice] = True
            groups.append((key, material_slice))

        self._positivity_limited = limited
        self._positivity_groups = tuple(groups)
        self._has_positivity_limits = bool(groups)

        self._inventory_buffer = np.zeros(collection.material_dim)
        self._scale_buffer = np.ones(collection.material_dim)

    def compile_integrator(self, **kwargs):
        self.compile_structure()
        return self.integrator.compile_integrator(
            self,
            **kwargs
        ) # TODO I don't think this gets called, though it may if the user wants to use fast solve and not solve_unit

    def configure_solver(self):
        pass

    def create_solver_init_states(self):
        return self.solver_state_collection.pack(
            self.complete_state({},0))

    def solver_absolute_tolerances(self, default):
        """Absolute integration tolerances, one per solver state, in solver order.

        Parameters
        ----------
        default : float or array-like
            Tolerance the backend would otherwise apply, in each state's own
            units. A scalar applies to every state; an array must already
            have one entry per solver state.

        Returns
        -------
        numpy.ndarray or None
            Shape ``(num_solver_states,)``: a state's declared
            ``StateVariable.abs_tol`` where it has one and ``default``
            elsewhere. None when no state declares one, so the backend keeps
            its own setting untouched.

        Notes
        -----
        One absolute tolerance cannot suit states that differ by ten orders of
        magnitude, such as a crystal number density of 1e10 #/(um m3) next to
        species masses of 1 kg. With the solver default of 1e-6 on the
        density, an empty size class must be resolved to a millionth of a
        crystal per micron and cubic metre, and CVode fails as soon as
        nucleation starts.
        """
        collection = self.solver_state_collection
        declared = [(collection.slices[key], collection.states[key].abs_tol)
                    for key in collection.keys
                    if collection.states[key].abs_tol is not None]

        if not declared:
            return None

        atol = np.array(np.broadcast_to(np.asarray(default, dtype=float),
                                        (collection.dim,)))

        for state_slice, abs_tol in declared:
            atol[state_slice] = abs_tol

        return atol
    def dae_residual(self, time, states, derivatives, sw=None):
        """Combine differential balances and algebraic constraints for IDA.

        Parameters
        ----------
        time : float
            Absolute simulation time [s].
        states : ndarray
            Native packed solver states, in metadata-declared units.
        derivatives : ndarray
            State derivatives [native state units/s], in solver ordering.
        sw : object, optional
            Native event switches passed to the balance evaluator.

        Returns
        -------
        ndarray
            Differential entries are derivative minus rate [state units/s];
            algebraic entries retain each constraint's declared units.

        Raises
        ------
        KeyError
            A declared solver state has no corresponding equation.
        """
        values = self.unit_model(time, states, sw=sw)
        return np.where(self.solver_state_collection.algebraic_mask,
                        values, derivatives - values)

    def create_solver_init_derivatives(self, states=None):
        """Initialize differential derivatives without evaluating constraints.

        Parameters
        ----------
        states : ndarray, optional
            Packed native initial states. Defaults to the current solver state.

        Returns
        -------
        ndarray
            Independent copy of differential rates [state units/s], with zero
            algebraic entries because their derivatives do not enter IDA.
        """
        if states is None:
            states = self.create_solver_init_states()
        return self.unit_model(self.elapsed_time, states, differential_only=True).copy()

    def solve_unit(
        self,
        runtime=None,
        time_grid=None,
        **kwargs,
    ):
        self.compile_structure()
        return self.integrator.solve(
            self,
            runtime=runtime,
            time_grid=time_grid,
            **kwargs,
        )

    
    def get_operating_conditions(self,time:float,completed_state:dict[StateKey])->tuple[StreamConditions,StreamConditions,dict[OperatingKey]]:
        # --------------------------------------------
        # Controller sees current vessel state
        # --------------------------------------------

        self.controller.observe(time,completed_state,self)

        operating_conditions=self.controller.compute_operating_conditions(
                time,
                completed_state,
                self
            )
        # --------------------------------------------
        # Resolve inlet after possible inlet control
        # --------------------------------------------
        inlet_inputs = self._evaluate_inlet_trajectories(time)

        resolved_inlets = self.resolve_inlets(completed_state,operating_conditions,inlet_inputs)
        # --------------------------------------------
        # Controller observes actual inlet
        # --------------------------------------------
        self.controller.observe(time,completed_state,self,resolved_inlets=resolved_inlets)


        operating_conditions.update(
            self.controller.compute_operating_conditions(
                time,completed_state,self,resolved_inlets=resolved_inlets))


        # Re-resolve inlet in case controller changed it
        resolved_inlets = self.resolve_inlets(completed_state,operating_conditions,inlet_inputs)

        return resolved_inlets,operating_conditions

    def resolve_current_inlets(
        self,
        time: float,
        completed_state: dict[StateKey],
    ) -> StreamConditions:
        """
        Resolve the inlets exactly as the right-hand side does at one point.

        For code that runs outside the right-hand side, chiefly state-event
        functions, which are handed no resolved streams. The inlet
        connections' own streams are only the configured templates, whereas
        the feed the balances use follows an upstream unit's outlet
        trajectory, a ``DynamicInlet`` and any controller override. It is
        resolved here by the same ``get_operating_conditions`` call that
        ``material_balances`` makes.

        Parameters
        ----------
        time : float
            Time at which the feed is evaluated [s].
        completed_state : dict[StateKey, Any]
            Vessel state at ``time`` as ``complete_state`` returns it: every
            solver and controller state, each in its own units. The vessel
            phases must already reflect it (``update_phases_from_state``),
            as they do inside ``evaluate_events``.

        Returns
        -------
        StreamConditions
            One ``ResolvedStreamConnection`` per inlet connection, in
            connection order. Each phase transfer carries the feed arriving
            at ``time``: ``vol_flow`` [m**3/s] and ``species_flow``, the
            per-species flow on the vessel basis (``mass_j_flow`` [kg/s] for
            the default ``basis='mass_j'``).

        Notes
        -----
        Side effects are those of every right-hand side evaluation, which
        runs the same call at each trial point the integrator tries: the
        controller's ``observe`` and ``compute_operating_conditions`` run
        twice, the inlet trajectories are evaluated at ``time`` (memoized
        per time), and the vessel's inlet workspace streams are overwritten
        in place. Outlets are not resolved, so the outlet workspaces and the
        positivity limiter are untouched. The operating conditions computed
        on the way are discarded.

        The returned streams are those workspaces, valid until the next
        inlet resolution; copy them to keep them.
        """

        resolved_inlets, _ = self.get_operating_conditions(
            time, completed_state)

        return resolved_inlets

    def iter_mechanisms(self):
        """
        Every mechanism attached to this vessel, each yielded once.

        A phase mechanism is commonly also reachable through a phase
        connection wrapped in a MechanismView, so identity is tracked through
        the wrapper to avoid registering the same events or residuals twice.
        """

        seen = set()

        for phase in self.Phases:

            for mechanism in getattr(phase, "mechanisms", ()) or ():

                if id(mechanism) not in seen:
                    seen.add(id(mechanism))
                    yield mechanism

        for connection in self.phase_connections:

            mechanism = connection.mechanism

            if mechanism is None:
                continue

            # MechanismView delegates attribute access, so unwrap before
            # testing identity against the phase's own mechanism list.
            underlying = getattr(mechanism, "mechanism", mechanism)

            if id(underlying) not in seen:
                seen.add(id(underlying))
                yield mechanism

        for process in self.intraphase_processes:

            if id(process.mechanism) not in seen:
                seen.add(id(process.mechanism))
                yield process.mechanism

    def get_events(self):
        """
        Switching surfaces declared by the controller and the mechanisms.

        Handing these to the integrator lets it locate a regime change by
        root-finding and restart cleanly there, instead of discovering it by
        failing steps. It does not make a step cap (maxh) unnecessary. Before
        nucleation nothing in a crystallizer changes, so the integrator
        lengthens its step, and the newborn population sits below its
        absolute tolerance, where the error test cannot see it. The step can
        then cross the burst whole: on the case-study crystallizer a 60 s cap
        miscounted the crystals on some feeds and a 10 s cap did not.
        """

        if not self.emit_events:
            return []

        events = list(self.controller.get_events(self))

        for mechanism in self.iter_mechanisms():
            events.extend(mechanism.get_events(self))

        # Events supplied directly to the constructor, when they use the
        # StateEvent contract rather than the legacy dictionary format that
        # Commons.eval_state_events consumes.
        for event in self.state_event_list or ():
            if isinstance(event, StateEvent):
                events.append(event)

        return events

    def compile_events(self) -> tuple:
        """Start a fresh event record for the next integration.

        Returns
        -------
        tuple
            Ordered state events used by the integrator.
        """
        self.stopped_by_event = False
        self._compiled_events = tuple(self.get_events())
        self._event_cache_key = None
        self._event_cache_values = None
        return self._compiled_events

    @property
    def compiled_events(self):
        events = getattr(self, "_compiled_events", None)

        if events is None:
            events = self.compile_events()

        return events

    @property
    def has_events(self):
        return len(self.compiled_events) > 0

    def evaluate_events(self, time, states):
        """
        Evaluate every event function at (time, states).

        The phases are brought up to date first, because event functions are
        written against the vessel (unit.Phases.vol, a mechanism's
        supersaturation) rather than against the raw solver vector. This runs
        once per solver step, not once per right-hand side evaluation.
        """

        events = self.compiled_events

        if not events:
            return np.zeros(0)

        states = np.asarray(states, dtype=float)

        # Every event is evaluated together and the result memoized against
        # the exact (time, state) it came from. SciML asks one callback at a
        # time, so without this a vessel with N events would rebuild the
        # phases N times per step to answer N questions about the same point.
        # Hashing the raw bytes is exact, and cheap next to complete_state.
        cache_key = (time, states.tobytes())

        if self._event_cache_key == cache_key:
            return self._event_cache_values

        unpacked = self.solver_state_collection.unpack(states)
        completed_state = self.complete_state(unpacked, time)
        self.update_phases_from_state(completed_state)

        values = np.empty(len(events))

        for index, event in enumerate(events):
            values[index] = event.function(time, completed_state, self)

        self._event_cache_key = cache_key
        self._event_cache_values = values

        return values

    def handle_event(self, time: float, event_indices) -> bool:
        """Record the solver's stop decision even at an exact segment endpoint.

        Parameters
        ----------
        time : float
            Located event time [s].
        event_indices : iterable of int
            Indices of triggered events in the compiled event list.

        Returns
        -------
        bool
            True if a terminal event stopped integration.
        """
        events = self.compiled_events

        self.stopped_by_event = any(
            events[index].terminal
            for index in event_indices
            if 0 <= index < len(events)
        )
        return self.stopped_by_event

    
    def algebraic_balances(self, time, completed_state):
        """
        Residuals for solver states defined by a constraint, not a rate.

        Each mechanism returns {StateKey: residual}; a consistent solution is
        one where every residual is zero. Only called when
        has_algebraic_balance is True.
        """

        residuals = {}

        for mechanism in self.iter_mechanisms():

            contribution = mechanism.get_solver_state_residuals(
                time=time,
                completed_state=completed_state,
                unit=self,
            )

            if contribution:
                residuals.update(contribution)

        missing = [
            key for key in self.solver_state_collection.algebraic_keys
            if key not in residuals
        ]

        if missing:
            raise KeyError(
                "No mechanism supplied a residual for algebraic state(s) "
                f"{[str(key) for key in missing]}. Every state registered "
                "with state_type='alg' must be returned by some mechanism's "
                "get_solver_state_residuals."
            )

        return residuals

    def material_balances(
        self,
        time:float,
        completed_state:dict[StateKey],
        limiter_dt=1.0
    ):

        resolved_inlets,operating_conditions = self.get_operating_conditions(time,completed_state)
        # --------------------------------------------
        # Material balances
        # --------------------------------------------
        buffer = self.limit_material_rates(time,completed_state,resolved_inlets,operating_conditions,limiter_dt=limiter_dt)


        rates = self.sum_material_contributions(buffer.contributions)

        return rates, buffer

    def gather_inventory(self, completed_state):
        """Pack the current phase inventories into the material layout."""

        inventory = self._inventory_buffer

        for state_key, material_slice in self._positivity_groups:
            inventory[material_slice] = completed_state[state_key]

        return inventory

    @staticmethod
    def soft_saturate(ratio, width=0.1):
        """
        C1-continuous stand-in for ``min(ratio, 1)``.

        A hard minimum puts a kink in the right-hand side, so the integrator
        has to cut its step every time the limiter engages or disengages and
        the Jacobian it extrapolates from is wrong on one side of the
        switch. This version equals ``ratio`` below ``1 - width`` and ``1``
        above ``1 + width``, bridged by a quadratic whose value and slope
        match at both ends, so the derivative stays continuous.
        """

        lower = 1.0 - width
        upper = 1.0 + width

        blended = ratio - (ratio - lower) ** 2 / (4.0 * width)

        return np.where(
            ratio <= lower,
            ratio,
            np.where(ratio >= upper, 1.0, blended),
        )

    def calculate_scale(
            self,
            buffer: MaterialContributionBuffer,
            completed_state: dict,
            limiter_dt: float=1.0,
        ) -> Optional[np.ndarray]:
        """Compute one throttling factor per phase inventory.

        Inlet and intraphase terms are treated as fixed; cross-phase and
        outlet terms compete for whatever inventory is left over
        ``limiter_dt`` and share a single factor per phase, which keeps an
        outlet composition consistent with the phase it drains. The explicit
        ``limiter_policy`` chooses either the native smooth transition or the
        hard minimum. Mechanism requests for outlet data do not select a policy.

        Parameters
        ----------
        buffer : MaterialContributionBuffer
            Material contributions by source [native state units/s].
        completed_state : dict
            Phase inventories keyed by state [native inventory units].
        limiter_dt : float, optional
            Depletion horizon [s]. Zero disables throttling; negative or
            nonfinite values are invalid.
            Default 1.0.

        Returns
        -------
        ndarray or None
            Scale factors [-] per material entry, or None when nothing needs
            throttling, so the common case costs one vectorized comparison and
            no allocation of scale vectors.

        Raises
        ------
        ValueError
            If the depletion horizon is negative or nonfinite or the policy is unknown.
        """

        if not isinstance(self.limiter_policy, str) or self.limiter_policy not in {"smooth", "hard"}:
            raise ValueError("limiter_policy must be smooth or hard")
        if not np.isfinite(limiter_dt) or limiter_dt < 0.0:
            raise ValueError("limiter_dt must be finite and nonnegative")
        if limiter_dt == 0.0:
            return None

        contributions = buffer.contributions

        inventory = self.gather_inventory(completed_state)

        fixed = (
            contributions[buffer.INLET]
            + contributions[buffer.INTRAPHASE]
        )

        scalable = (
            contributions[buffer.CROSSPHASE]
            + contributions[buffer.OUTLET]
        )

        available = inventory + fixed * limiter_dt
        demand = -scalable * limiter_dt

        active = self._positivity_limited & (demand > 0.0)

        if not active.any():
            return None

        scales = self._scale_buffer
        scales.fill(1.0)

        ratios = np.maximum(available[active], 0.0) / demand[active]  # [-]
        scales[active] = (np.minimum(ratios, 1.0) if self.limiter_policy == "hard"
                          else self.soft_saturate(ratios))

        engaged = False

        for _, material_slice in self._positivity_groups:

            phase_scale = scales[material_slice].min()

            if phase_scale < 1.0:
                engaged = True

            scales[material_slice] = phase_scale

        if not engaged:
            return None

        return scales


    def limit_material_rates(self, time: float, completed_state: dict, resolved_inlets,
                             operating_conditions: dict, limiter_dt: float = 1.0
                             ) -> MaterialContributionBuffer:
        """Assemble vessel rates and limit coupled withdrawals.

        Parameters
        ----------
        time : float
            Evaluation time [s].
        completed_state : dict
            Phase inventories and properties [native units per state].
        resolved_inlets : StreamConditions
            Inlet streams on the vessel basis.
        operating_conditions : dict
            Controller values [native units per operating key].
        limiter_dt : float, optional
            Transfer horizon [s].

        Returns
        -------
        MaterialContributionBuffer
            Contributions [inventory units/s] and associated transfer data.
        """
        outlets = self._resolve_outlets(completed_state, operating_conditions)
        buffer = self.calculate_material_contributions(
            time, completed_state, resolved_inlets, outlets)
        self.apply_rate_scaling(buffer, completed_state, limiter_dt, time=time)
        return buffer

    def apply_rate_scaling(
            self,
            buffer: MaterialContributionBuffer,
            completed_state: dict,
            limiter_dt: float=1.0,
            *, time: Optional[float] = None,
        ) -> bool:
        """Throttle consuming contributions to keep phase inventories positive.

        ``limiter_dt`` is the horizon over which depletion is anticipated.
        Phases and nonlinear mechanisms are not re-evaluated: each mechanism
        that drains a throttled phase is scaled down at both ends, so the
        transfer stays closed even while it is being limited.

        Parameters
        ----------
        buffer : MaterialContributionBuffer
            Material contributions, modified in place when throttled.
        completed_state : dict
            Native completed state. Material arrays use their declared
            inventory units (for example [kg]); these arrays are not modified.
        limiter_dt : float, optional
            Nonnegative finite transfer-limiting horizon [s]. Default 1.0;
            zero bypasses limiting and the empty-inventory diagnostic.
        time : float, optional
            Evaluation time [s]. Omitted and initial times use strict feasibility.

        Returns
        -------
        bool
            True when the limiter engaged.

        Raises
        ------
        ValueError
            ``limiter_dt`` is negative or nonfinite, or the accumulated
            material-rate error allowance is nonfinite.
        RuntimeError
            After transfer/outlet scaling, non-inlet contributions consume
            an empty inventory without sufficient supply,
            beyond the arithmetic-roundoff allowance and explicitly declared
            numerical source budgets.
        InventoryTrialError
            Nonfinite rate, consuming negative trial or empty trial during root location. An active
            Assimulo callback requests a new trial rather than treating that
            evaluation as proof of physical infeasibility.

        Notes
        -----
        This is a rate-feasibility check, not an acceptance test for solver
        states. Adaptive solvers can evaluate slightly negative trial states.
        Stationary or recovering negative trials do not raise this diagnostic;
        consuming negative trials request solver recovery. At an actual zero
        inventory a net sink remains a physical error. For positive inventories, fast
        non-scalable kinetics remain unchanged even when a forward Euler
        projection over the transfer-limiting horizon would be negative.
        The adaptive integrator controls its own steps and state accuracy.
        Neither states nor reaction rates are clipped by this diagnostic.
        Empty-pool cancellation is compared with ``gamma_n * sum_abs_rates``,
        where ``gamma_n = n*eps/(1-n*eps)`` and n counts the row summation plus
        the conservative per-write operation allowance declared above. This
        scale has rate units and no physical-unit floor. It accounts for
        arithmetic in this diagnostic. Audited intraphase sources may add an
        explicit ``material_rate_error_budget`` [native state units/s] for
        accepted numerical source residuals. Budgets add componentwise and do
        not modify contributions. They are not physical uncertainty or a global
        forward-error guarantee for the nonlinear model.
        Signed inlet data alone are not classified as local consumption.
        This method neither validates inlet trajectories nor certifies their
        physical admissibility; native input and solver-output contracts
        retain those responsibilities.
        """

        scales = self.calculate_scale(
            buffer,
            completed_state,
            limiter_dt=limiter_dt,
        )

        contributions = buffer.contributions  # [inventory units/s]
        operation_count = np.full(
            contributions.shape[1], contributions.shape[0], dtype=int,
        )  # [-], conservative operation count per material coordinate
        if scales is not None:
            # Check accepted writes before mutating the caller's buffer.
            contributions = contributions.copy()
            if buffer.aux[buffer.CROSSPHASE]:
                contributions[buffer.CROSSPHASE] = self._scaled_rates(buffer, scales, operation_count)
            if buffer.aux[buffer.OUTLET]:
                contributions[buffer.OUTLET] = self._withdrawal_rates(buffer, scales, operation_count)

        predicted_rates = contributions.sum(axis=0)  # [inventory units/s]
        rate_scale = np.abs(contributions).sum(axis=0)  # [inventory units/s]
        roundoff_fraction = (
            operation_count * eps / (1.0 - operation_count * eps)
        )  # [-], gamma_n arithmetic allowance
        source_budget = np.zeros_like(rate_scale)  # [inventory units/s]
        for aux in buffer.aux[buffer.INTRAPHASE]:
            for key, budget in aux.get('material_rate_error_budget', {}).items():
                state_slice = self.solver_state_collection.material_slices[key]
                source_budget[state_slice] += budget  # [native state units/s]
        if not np.isfinite(source_budget).all():
            raise ValueError('assembled material rate error budget must be finite')
        if (limiter_dt > 0. and getattr(self.integrator, 'supports_trial_recovery', False)
                and not np.isfinite(rate_scale).all()):
            raise InventoryTrialError("Nonfinite material rate during inventory evaluation")
        rate_roundoff = roundoff_fraction * rate_scale + source_budget  # [inventory units/s]
        self._material_rate_roundoff = rate_roundoff  # [native inventory units/s]
        if limiter_dt > 0.0:
            non_inlet_rates = predicted_rates - buffer.contributions[buffer.INLET]  # [inventory units/s]
            for key, state_slice in self._positivity_groups:
                inventory = np.asarray(completed_state[key])  # [native state units]
                consuming = non_inlet_rates[state_slice] < -rate_roundoff[state_slice]
                deficit = consuming & (predicted_rates[state_slice] < -rate_roundoff[state_slice])
                trial = getattr(self.integrator, "_trial_deficits", None)
                if trial is not None:
                    # A trial beyond the stop surface is needed to locate it.
                    # The backend checks the returned trajectory separately.
                    depleted = (inventory <= 0.) & deficit
                    if depleted.any():
                        trial[key] = trial.get(key, False) | depleted
                    continue
                if np.any((inventory == 0.0) & deficit):
                    # An exact-zero trial can bracket a positive terminal root.
                    # Keep the initial state and direct balance calls strict.
                    if (time is not None and time > self.elapsed_time
                            and getattr(self.integrator, "supports_trial_recovery", False)
                            and any(event.terminal for event in self.compiled_events)):
                        raise InventoryTrialError("Empty trial inventory during event location")
                    raise RuntimeError(
                        "Inventory depletion at an empty inventory cannot be "
                        "corrected by transfer/outlet scaling; constrain the "
                        "mechanism or provide sufficient supply.")
                if np.any((inventory < 0.0) & deficit):
                    raise InventoryTrialError(
                        "Inventory depletion at a negative trial requires a "
                        "smaller solver step.")
        if scales is None:
            return False

        self.scale_crossphase_transfers(buffer, scales)
        self.scale_outlet_transfers(buffer, scales, rates=contributions[buffer.OUTLET])
        if self.dilutes_intensive_states:
            self.add_dilution_terms(
                buffer,
                completed_state,
                (buffer.aux[buffer.INLET],),
                (buffer.aux[buffer.OUTLET],),
            )

        return True

    def _transfer_scale(self, scales, material_writes):
        """
        The factor a single mechanism may run at.

        A mechanism is held to the tightest limit among the phases it
        drains, so it can never take more from a phase than that phase's own
        factor allows.
        """

        factor = 1.0

        for material_slice, rate in material_writes:
            factor = min(factor, scales[material_slice.start])

        return factor

    def _scaled_rates(self, buffer, scales, operation_count=None) -> np.ndarray:
        """Sum accepted transfers without subtracting nearly equal gross rates.

        Parameters
        ----------
        buffer : MaterialContributionBuffer
            Paired material writes [inventory units/s].
        scales : ndarray
            Per-component limits [-].
        operation_count : ndarray, optional
            In-place operation counts [-] for the roundoff estimate.

        Returns
        -------
        ndarray
            Net cross-phase source [inventory units/s] in material order.
        """
        row = np.zeros_like(buffer.contributions[buffer.CROSSPHASE])  # [inventory units/s]
        for aux in buffer.aux[buffer.CROSSPHASE]:
            writes = aux.get("material_writes", ())
            factor = self._transfer_scale(scales, writes)  # [-]
            for part, rate in writes:
                row[part] += factor * rate
                if factor < 1. and operation_count is not None:
                    operation_count[part] += _LIMITER_ROUNDOFF_OPERATIONS
        return row

    def scale_crossphase_transfers(self, buffer: MaterialContributionBuffer, scales: np.ndarray) -> None:
        """Scale each cross-phase mechanism down by a single factor.

        Both ends of a transfer move together, so throttling the source
        drain also throttles what arrives in the sink. Scaling the flat
        contribution rows independently would credit the sink with material
        the source never gave up. The applied factor is recorded as
        ``aux['transfer_scale']`` so the energy balance scales the same transfer.

        Parameters
        ----------
        buffer : MaterialContributionBuffer
            Material contributions, modified in place.
        scales : ndarray
            Scale factor per material entry [-].
        """

        if not buffer.aux[buffer.CROSSPHASE]:
            return
        buffer.contributions[buffer.CROSSPHASE] = self._scaled_rates(buffer, scales)

        for aux in buffer.aux[buffer.CROSSPHASE]:

            material_writes = aux.get("material_writes")

            if not material_writes:
                continue

            factor = self._transfer_scale(scales, material_writes)  # [-]

            if factor >= 1.0:
                continue
            aux["transfer_scale"] = factor
            net_vol_rate = aux.get("net_vol_rate", 0.0)  # [m**3/s]
            if net_vol_rate:
                buffer.transfer_vol_rate -= (1.0 - factor) * net_vol_rate  # [m**3/s]
                aux["net_vol_rate"] = factor * net_vol_rate  # [m**3/s]

    def _withdrawal_rates(self, buffer, scales, operation_count):
        """Assemble accepted draws directly to retain very small transfers.

        Parameters
        ----------
        buffer : MaterialContributionBuffer
            Unscaled outlet species and auxiliary rates [inventory units/s].
        scales : ndarray
            Accepted phase fractions [-] in packed order.
        operation_count : ndarray
            Per-coordinate roundoff operation counts, updated in place.

        Returns
        -------
        ndarray
            Signed withdrawal rates [inventory units/s].
        """
        row = np.zeros_like(buffer.contributions[buffer.OUTLET])  # [inventory units/s]
        for transfer in buffer.aux[buffer.OUTLET]:
            part = self._material_slice_by_phase.get(transfer.mapping.sink_phaseref)
            factor = scales[part.start] if part is not None else 1.  # [-]
            if part is not None:
                row[part] -= factor * transfer.species_flow
                if factor < 1.:
                    operation_count[part] += _LIMITER_ROUNDOFF_OPERATIONS
            for state_slice, rate in transfer.material_writes:
                row[state_slice] -= factor * rate
                if factor < 1.:
                    operation_count[state_slice] += _LIMITER_ROUNDOFF_OPERATIONS
        return row

    def scale_outlet_transfers(self, buffer, scales, *, rates=None) -> None:
        """Scale the withdrawal row and outgoing streams together.

        Parameters
        ----------
        buffer : MaterialContributionBuffer
            Outlet transfers with native species flows [kg/s].
        scales : ndarray
            Accepted phase fractions [-] in packed material order.
        rates : ndarray, optional
            Previously checked withdrawal row [inventory units/s].
        """
        if rates is None:
            rates = self._withdrawal_rates(buffer, scales, np.zeros(len(scales), dtype=int))
        buffer.contributions[buffer.OUTLET] = rates
        for transfer in buffer.aux[buffer.OUTLET]:
            part = self._material_slice_by_phase.get(transfer.mapping.sink_phaseref)
            if part is not None and scales[part.start] < 1.:
                transfer.scale(scales[part.start], self.basis)

    def sum_material_contributions(self,contributions):
        return contributions.sum(axis=0)
    def resolve_outlet_flows(
        self,
        operating_conditions:dict[OperatingKey,Any],
    ):

        flows = {}
        for i, connection in enumerate(self.outlet_connections):
            key = OperatingKey("vol_flow",connection=i,port='outlet')
            if key in operating_conditions:
                flows[i] = operating_conditions[key]

        return flows
    
    def get_total_inlet_vol_flow(self,resolved_inlets:StreamConditions)->float:

        total = 0.0
        for inlet in resolved_inlets.streams:
            total += inlet.stream.vol_flow

        return total
    
    # Operating conditions that describe a whole connection rather than one
    # phase within it. A controller that asks for an outlet vol_flow means
    # the stream's total, which the caller distributes over the mapped
    # phases; handing the same number to every phase as its own flow would
    # multiply the draw by the number of phases.
    connection_level_operating_names = ("vol_flow",)

    def get_phase_operating_conditions(
        self,
        operating_conditions:dict[OperatingKey,Any],
        connection:int,
        phase_ref:PhaseRef,
        port:str,
        skip_connection_level=False,
    )->dict[OperatingKey,Any]:

        updates = {}
        port = port.lower()

        for key, value in operating_conditions.items():

            if key.connection != connection:
                continue

            if key.phaseref is None:
                if (skip_connection_level
                    and key.name in self.connection_level_operating_names):
                    continue
            elif key.phaseref != phase_ref:
                continue

            if (key.port is not None
                and key.port!=port):
                continue

            updates[key.name] = value

        return updates

    def compute_requested_phase_outlet_flow(
            self,
            vessel_phase,
            total_outlet_flow,
            connection,
        ):
        """Compute desired outlet flow for a vessel phase.

        The default implementation distributes the specified outlet
        connection flow among the mapped phases in proportion to their
        current volume within the vessel.

        If no total outlet flow is specified, no outlet flow is requested.
        """

        if total_outlet_flow is None:
            return 0.0

        total_vessel_flow = sum(
            self.phase_states.get_phase(m.sink_phaseref).vol
            for m in connection.phase_mappings)

        if total_vessel_flow <= 0:
            return 0.0

        fraction = vessel_phase.vol / total_vessel_flow

        return fraction * total_outlet_flow
    
    def compute_actual_phase_outlet_flow(
        self,
        vessel_phase,
        requested_flow,
    ):
        """
        Compute the physically achievable outlet flow for a vessel phase.

        The default implementation only rejects backflow. Draining a phase
        faster than it can supply is left to the positivity limiter, which
        throttles smoothly; clamping here would need a volumetric flow
        (m3/s) to be compared against a volume (m3), and the hard corner it
        introduced cost the integrator a step every time it was reached.

        Subclasses may override this to enforce additional constraints
        (e.g. settling, phase disengagement, hydraulics).
        """

        return max(requested_flow, 0.0)
    
    def _resolve_outlets(
        self,
        completed_state:dict,
        operating_conditions:dict[OperatingKey],
    )->StreamConditions:

        resolved = []

        outlet_flows = self.resolve_outlet_flows(operating_conditions)

        for connection_num, connection in enumerate(self.outlet_connections):# iterate over outlet streams

            outlet_stream = self._get_outlet_workspace(connection_num, connection)

            total_outlet_flow = outlet_flows.get(connection_num)
            transfers=[]
            for mapping in connection.phase_mappings: #iterate over each phase in that stream

                vessel_phase = self.phase_states.get_phase(mapping.sink_phaseref)
                outlet_phase = outlet_stream.get_phase_from_ref(mapping.source_phaseref)

                # Default outlet request
                requested_flow = self.compute_requested_phase_outlet_flow(vessel_phase,total_outlet_flow,connection)

                # Controller (or other operating conditions) may override the
                # request, but only a phase-specific vol_flow does: the
                # connection's total has already been distributed above.
                ops =self.get_phase_operating_conditions(
                    operating_conditions,
                    connection_num,
                    mapping.source_phaseref,
                    "outlet",
                    skip_connection_level=True,
                )
                requested_flow = ops.pop("vol_flow", requested_flow)

                # Apply physical limits once
                actual_flow = self.compute_actual_phase_outlet_flow(vessel_phase,requested_flow)

                # Only the intensive state is inherited from the vessel
                # phase: the amount is set by the resolved outlet flow, and
                # one composition basis fixes the rest. Reading the vessel
                # phase's full state_dict here evaluated every composition
                # representation just to discard all but one of them.
                composition_name = outlet_phase.default_composition_name

                updates = {
                    "temp": vessel_phase.temp,
                    "pres": vessel_phase.pres,
                    composition_name: getattr(vessel_phase, composition_name),
                }

                # Add any remaining operating-condition overrides
                updates.update(ops)

                # Physical limit always wins
                updates["vol_flow"] = actual_flow

                outlet_phase.updatePhase(**updates)
                species_flow = getattr(outlet_phase,self.basis+"_flow")
                transfers.append(
                    ResolvedPhaseTransfer(
                        connection=connection,
                        mapping=mapping,
                        vessel_phase=vessel_phase,
                        stream_phase=outlet_phase,
                        vol_flow=actual_flow,
                        species_flow=species_flow,
                        direction="outlet",
                    )
                )

            resolved.append(ResolvedStreamConnection(connection=connection,
                                                     transfers=transfers,
                                                     stream=outlet_stream))

        return StreamConditions(resolved)
        
    def resolve_inlets(self,completed_state,operating_conditions,inlet_inputs=None)->StreamConditions:

        resolved = []

        for connection_num, connection in enumerate(self.inlet_connections):

            inlet_stream = self._get_inlet_workspace(connection_num, connection)

            # The trajectory is recorded once per connection, so any
            # mapping entry carries the same connection-level states.
            trajectory = None

            for mapping in connection.phase_mappings:
                trajectory = (inlet_inputs or {}).get(
                    (connection_num, mapping.source_phaseref))

                if trajectory:
                    break

            phase_flows = self._inlet_phase_shares(connection, trajectory)

            transfers= []
            for mapping in connection.phase_mappings:
                stream_phase = inlet_stream.get_phase_from_ref(mapping.source_phaseref)

                try:
                    vessel_phase = self.phase_states.get_phase(
                        mapping.sink_phaseref)
                except KeyError:
                    # A slurry feed into a vessel with no matching phase.
                    # Without this it surfaced as a bare KeyError naming a
                    # PhaseRef, which says nothing about the flowsheet.
                    raise ValueError(
                        f'{type(self).__name__} is fed a '
                        f'{mapping.sink_phaseref.phase_type} phase but has '
                        'none to receive it. Give this vessel a '
                        f'{mapping.sink_phaseref.phase_type} phase, or put '
                        'a separation step upstream so it is not sent one.'
                    ) from None


                # As on the outlet side, a connection-level vol_flow
                # describes the whole stream. Handing it to each phase would
                # multiply a multi-phase feed by the number of phases.
                ops = self.get_phase_operating_conditions(
                    operating_conditions,
                    connection_num,
                    mapping.source_phaseref,
                    "inlet",
                    skip_connection_level=True,
                )

                workspace_key = (connection_num, mapping.source_phaseref)

                baseline = (inlet_inputs or {}).get(workspace_key)

                # Give this phase its share of the stream flow rather than
                # the whole of it, so the species_flow below is this phase
                # share too. The solid is deliberately left out: a vol_flow
                # on it drives set_mass, which would rescale the very
                # distribution just applied.
                if (phase_flows is not None and baseline
                        and 'vol_flow' in baseline
                        and mapping.source_phaseref.phase_type == 'liquid'):
                    baseline = dict(baseline)
                    baseline['vol_flow'] = phase_flows[
                        mapping.source_phaseref]

                self._apply_inlet_overrides(
                    stream_phase,
                    connection.stream.get_phase_from_ref(
                        mapping.source_phaseref
                    ),
                    ops,
                    workspace_key,
                    baseline=baseline,
                )


                species_flow = getattr(stream_phase,self.basis+"_flow")

                phase_vol_flow = stream_phase.vol_flow

                if phase_flows is not None:
                    phase_vol_flow = phase_flows[mapping.source_phaseref]


                transfers.append(
                    ResolvedPhaseTransfer(
                        connection=connection,
                        mapping=mapping,
                        vessel_phase=vessel_phase,
                        stream_phase=stream_phase,
                        vol_flow=phase_vol_flow,
                        species_flow=species_flow,
                        direction="inlet",
                    )
                )
            resolved.append(ResolvedStreamConnection(connection=connection,
                                                     transfers=transfers,
                                                     stream=inlet_stream))


        return StreamConditions(resolved)
    
    def calculate_material_contributions(
        self,
        time,
        completed_state,
        resolved_inlets,
        resolved_outlets,
    ):
        """Assemble native material rates, reserving requested outlet inventories.

        Parameters
        ----------
        time : float
            Solver time [s].
        completed_state : Mapping
            Material inventories in native units.
        resolved_inlets, resolved_outlets : StreamConditions
            Native resolved transfers [state unit/s], including volume [m3/s].

        Returns
        -------
        MaterialContributionBuffer
            Signed rates by source. Only mechanisms explicitly requesting
            outlet rates change assembly order; other vessels retain it.
        """
        outlets_first = any(getattr(p.mechanism, 'requires_outlet_rates', False)
                            for p in self.intraphase_processes)
        buffer = self._material_contributions
        buffer.reset()
        self.add_inlet_terms(
            buffer,
            time,
            completed_state,
            resolved_inlets,
            
        )

        if outlets_first:
            self.add_outlet_terms(buffer, time, completed_state, resolved_outlets)
        self.add_intraphase_terms(
            buffer,
            time,
            completed_state,
        )
        self.add_crossphase_terms(
            buffer,
            time,
            completed_state,
        )

        if not outlets_first:
            self.add_outlet_terms(
                buffer,
                time,
                completed_state,
                resolved_outlets,
            )

        if self.dilutes_intensive_states:
            self.add_dilution_terms(
                buffer,
                completed_state,
                resolved_inlets,
                resolved_outlets,
            )
        return buffer

    def add_dilution_terms(
            self,
            buffer:MaterialContributionBuffer,
            completed_state,
            resolved_inlets,
            resolved_outlets,
        ):
        """Dilute per-volume mechanism states as the vessel volume changes.

        Parameters
        ----------
        buffer : MaterialContributionBuffer
            Material rates being assembled; the dilution goes into its inlet
            bucket.
        completed_state : dict
            Solver and derived states keyed by ``StateKey``.
        resolved_inlets, resolved_outlets : list
            Resolved connections, each a list of per-phase transfers with a
            ``vol_flow`` [m**3/s].

        Notes
        -----
        A population carried per m3 of slurry is diluted by every inflow,
        including a feed with no crystals, which never reaches the solid
        phase's inlet hook, and by the volume the cross-phase transfers
        create or consume: crystallizing solute leaves the liquid at its
        liquid density and arrives at the crystal density. The rate of volume
        change is the volumetric inflow minus outflow plus that transfer
        volume rate, accumulated by ``add_crossphase_terms``; see
        ``PopulationBalanceMechanism.get_dilution_contributions`` for what
        that leaves out.
        """
        for state_slice, value in buffer.dilution_writes:
            buffer.contributions[buffer.INLET, state_slice] -= value
        buffer.dilution_writes.clear()

        vol_in = sum(transfer.vol_flow or 0.0
                     for connection in resolved_inlets
                     for transfer in connection)  # [m**3/s]
        vol_out = sum(transfer.vol_flow or 0.0
                      for connection in resolved_outlets
                      for transfer in connection)  # [m**3/s]
        net_vol_flow = vol_in - vol_out + buffer.transfer_vol_rate  # [m**3/s]

        if not net_vol_flow:
            return

        for phase in self.Phases.Phases:
            for mechanism in getattr(phase, 'mechanisms', None) or ():

                state_rates = mechanism.get_dilution_contributions(
                    net_vol_flow, completed_state)

                for state_key, value in state_rates.items():

                    state_slice = self.solver_state_collection.material_slices.get(state_key)

                    if state_slice is not None:
                        buffer.contributions[
                            buffer.INLET,
                            state_slice,
                        ] += value
                        buffer.dilution_writes.append((state_slice, value))
    
    def add_inlet_terms(
            self,
            buffer:MaterialContributionBuffer,
            time,
            completed_state,
            resolved_inlets,
        ):
            for resolved_connection in resolved_inlets:
                for transfer in resolved_connection:

                    # Guarded the way add_outlet_terms already does it. A
                    # phase whose inventory is a mechanism state rather
                    # than species masses -- a solid tracked by its size
                    # distribution -- has no material slice, and indexing
                    # directly raised KeyError on the PhaseRef the moment
                    # a slurry was fed in. Its contribution arrives
                    # through the mechanism hook below instead.
                    material_slice = self._material_slice_by_phase.get(
                        transfer.mapping.sink_phaseref
                    )

                    if material_slice is not None:
                        buffer.contributions[
                            buffer.INLET,
                            material_slice,
                        ] += transfer.species_flow

                    # A distribution is carried per m3 of SLURRY (that is
                    # how MultiPhaseVessel.outputs publishes it, matching
                    # old PharmaPy), so the mechanism needs the whole
                    # stream's volumetric flow, not this phase's share of
                    # it. Using the solid's own vol_flow would understate
                    # the crystal feed by the solid volume fraction.
                    slurry_vol_flow = sum(
                        t.vol_flow or 0.0 for t in resolved_connection)

                    for mechanism in transfer.vessel_phase.mechanisms:

                        state_rates = mechanism.get_inlet_contributions(
                            transfer.stream_phase,
                            transfer.vessel_phase,
                            slurry_vol_flow,
                            completed_state,
                        )

                        for state_key, value in state_rates.items():

                            state_slice = self.solver_state_collection.material_slices.get(state_key)

                            if state_slice is not None:
                                buffer.contributions[
                                    buffer.INLET,
                                    state_slice,
                                ] += value

                    buffer.aux[
                        buffer.INLET
                    ].append(transfer)

        

    def add_outlet_terms(
        self,
        buffer:MaterialContributionBuffer,
        time,
        completed_state,
        resolved_outlets,
    ):

        for resolved_connection in resolved_outlets:
            for transfer in resolved_connection:

                material_slice = self._material_slice_by_phase.get(
                    transfer.mapping.sink_phaseref
                )
                if material_slice is not None:
                    buffer.contributions[
                        buffer.OUTLET,
                        material_slice,
                    ] -= transfer.species_flow

                for mechanism in transfer.vessel_phase.mechanisms:

                    state_rates = mechanism.get_outlet_contributions(
                        transfer.stream_phase,
                        transfer.vessel_phase,
                        transfer.vol_flow,
                        completed_state,
                    )

                    for state_key, value in state_rates.items():

                        state_slice = self.solver_state_collection.material_slices.get(state_key)

                        if state_slice is not None:
                            buffer.contributions[
                                buffer.OUTLET,
                                state_slice,
                            ] -= value

                            transfer.material_writes.append(
                                (state_slice, value)
                            )

                buffer.aux[
                    buffer.OUTLET
                ].append(transfer)

    
    def _validate_material_rate_error_budget(self, result: TransferResult) -> dict:
        """Validate an intraphase producer's numerical feasibility budget.

        Parameters
        ----------
        result : TransferResult
            Mechanism rates and optional ``material_rate_error_budget`` mapping
            from written material StateKeys to vectors [native state units/s].

        Returns
        -------
        dict
            Independent finite, nonnegative vectors with the exact native
            material-state dimension; empty when no budget was declared.

        Raises
        ------
        ValueError
            Metadata is not a mapping, names an unknown or unwritten material
            state, has a wrong shape, or contains negative/nonfinite entries.

        Notes
        -----
        The producer must audit its source equations before declaring a budget.
        This validates representation, not that scientific audit. The budget
        qualifies only the empty-pool diagnostic: it never changes rates or
        states, and is not physical uncertainty or a global error guarantee.
        """
        declared = result.aux.get('material_rate_error_budget', {})
        if not isinstance(declared, Mapping):
            raise ValueError('material_rate_error_budget must be a mapping')
        validated = {}
        for key, value in declared.items():
            material_slice = self.solver_state_collection.material_slices.get(key)
            if material_slice is None or key not in result.state_rates:
                raise ValueError('material_rate_error_budget must name a written material state')
            budget = np.asarray(value, dtype=float)  # [native state units/s]
            expected_shape = (material_slice.stop - material_slice.start,)
            if budget.shape != expected_shape:
                raise ValueError('material_rate_error_budget must match the exact material-state shape')
            if not np.isfinite(budget).all() or np.any(budget < 0.):
                raise ValueError('material_rate_error_budget must be finite and nonnegative')
            validated[key] = budget.copy()
        return validated

    def add_intraphase_terms(self,
            buffer:MaterialContributionBuffer,
            time: float,
            completed_state: dict
        ) -> None:
        """Add every intraphase mechanism's rates to the contribution buffer.

        Parameters
        ----------
        buffer : MaterialContributionBuffer
            Material contributions; the intraphase row is filled.
        time : float
            Absolute simulation time [s].
        completed_state : dict
            Native completed state.

        Notes
        -----
        Mechanisms that set ``requires_inlet_rates`` also receive
        ``inlet_rates``: a copy of the inlet contributions to their own phase's
        material states [native state units/s], so inventory feasibility can count
        actual supply. ``requires_outlet_rates`` additionally supplies signed
        ``outlet_rates`` before reaction evaluation. Limiter policy remains an
        explicit vessel setting, independent of either data request. Optional
        numerical source budgets are validated before rates are accumulated.

        Raises
        ------
        ValueError
            A declared material-rate error budget violates its mapping, state,
            shape, finiteness or nonnegativity contract.
        """
        for process in self.intraphase_processes:
            phase = self.phase_states.get_phase(process.phaseref)

            inputs = {}
            if getattr(process.mechanism, 'requires_inlet_rates', False):
                inputs['inlet_rates'] = {
                    key: buffer.contributions[buffer.INLET, state_slice].copy()
                    for key, state_slice in self.solver_state_collection.material_slices.items()
                    if key.phaseref == process.phaseref
                }
            if getattr(process.mechanism, 'requires_outlet_rates', False):
                inputs['outlet_rates'] = {
                    key: buffer.contributions[buffer.OUTLET, state_slice].copy()
                    for key, state_slice in self.solver_state_collection.material_slices.items()
                    if key.phaseref == process.phaseref
                }
            intraphase_result = process.mechanism.get_solver_state_rates(
                process=process,
                phase=phase,
                time=time,
                completed_state=completed_state,
                **inputs
            )

            error_budget = self._validate_material_rate_error_budget(intraphase_result)
            for state_key,rate in intraphase_result.state_rates.items():
                state_slice = self.solver_state_collection.material_slices.get(state_key)
                if state_slice is not None:
                    buffer.contributions[
                        buffer.INTRAPHASE,
                        state_slice,
                    ] += rate

            aux = intraphase_result.aux
            if error_budget:
                aux = dict(aux)
                aux['material_rate_error_budget'] = error_budget
            buffer.aux[buffer.INTRAPHASE].append(aux)

    def add_crossphase_terms(
            self,
            buffer:MaterialContributionBuffer,
            time:float,
            completed_state:dict[StateKey]
        ):
        """Add active cross-phase rates, volume changes and scaling metadata.

        Parameters
        ----------
        buffer : MaterialContributionBuffer
            Material rates in the declared inventory units per second. Each
            mechanism's auxiliary payload records ``material_writes`` and an
            initial ``transfer_scale`` of 1.0 [-]. Volume creation or loss is
            added to ``transfer_vol_rate`` [m**3/s] for dilution accounting.
        time : float
            Absolute simulation time [s].
        completed_state : dict
            Solver and derived states keyed by ``StateKey``, in their
            declared state units.

        Raises
        ------
        RuntimeError
            A mechanism writes to a phase that is not in the vessel.
        """
        for connection in self.phase_connections:

            source_phase = self.phase_states.get_phase(connection.source_phaseref)

            sink_phase = self.phase_states.get_phase(connection.sink_phaseref)
            

            if not connection.active_condition(source_phase,sink_phase):
                continue

            crossphase_result = connection.mechanism.get_solver_state_rates(
                source_phase=source_phase,
                sink_phase=sink_phase,
                connection=connection,
                completed_state=completed_state,
                time=time
            )

            material_writes = []

            for state_key, rate in crossphase_result.state_rates.items():

                if isinstance(state_key.phaseref, BasePhase):
                    actual_phaseref = self.phase_states.get_ref(state_key.phaseref)

                    if actual_phaseref is None:
                        raise RuntimeError(
                            f"Could not find mechanism's phase: "
                            f"{state_key.phaseref} in vessel phases"
                        )

                    lookup_key = StateKey(state_key.name,actual_phaseref)
                else:
                    lookup_key = state_key

                material_slice = self.solver_state_collection.material_slices.get(lookup_key)

                if material_slice is not None:
                    buffer.contributions[
                        buffer.CROSSPHASE,
                        material_slice,
                    ] += rate

                    material_writes.append((material_slice, rate))

            crossphase_result.aux["material_writes"] = material_writes
            crossphase_result.aux["transfer_scale"] = 1.0  # [-]
            crossphase_result.aux["net_vol_rate"] = (
                crossphase_result.net_vol_rate
            )  # [m**3/s]

            buffer.transfer_vol_rate += crossphase_result.net_vol_rate  # [m**3/s]

            buffer.aux[buffer.CROSSPHASE].append(crossphase_result.aux)
    
    def energy_balances(
            self,
            time,
            completed_state,
            material_buffer
        ):
        """
        Rate of change of the vessel temperature from its energy balance.

        Contributions are heat rates [W]. Positive contributions add energy
        to the vessel; negative contributions remove it.

        Parameters
        ----------
        time : float
            Integration time [s].
        completed_state : dict
            Solver and derived states keyed by ``StateKey``, as returned by
            ``complete_state``.
        material_buffer : MaterialContributionBuffer
            Buffer returned by ``material_balances``, whose ``aux`` payload
            carries the resolved inlet, outlet and transfer terms.

        Returns
        -------
        dict
            ``{StateKey("global_temp"): dT/dt}`` [K/s], the summed heat rate
            divided by ``MixedPhase.get_total_heat_capacity`` [J/K].
        """

        aux = material_buffer.aux
        contributions = {
            "inlet": 0,
            "intraphase": 0,
            "crossphase": 0,
            "outlet": 0,
            "utility": 0,
            "mixing":0,
            "shaftwork":0
        }
        self.add_inlet_energy_terms(
            contributions,
            aux[material_buffer.INLET],
            time,
            completed_state
        )

        self.add_intraphase_energy_terms(
            contributions,
            aux[material_buffer.INTRAPHASE],
            time,
            completed_state
        )

        self.add_crossphase_energy_terms(
            contributions,
            aux[material_buffer.CROSSPHASE],
            time,
            completed_state
        )

        self.add_outlet_energy_terms(
            contributions,
            aux[material_buffer.OUTLET],
            time,
            completed_state
        )

        self.add_utility_energy_terms(
            contributions,
            time,
            completed_state
        )

        self.add_mixing_energy_terms(
            contributions,
            time,
            completed_state
        )

        self.add_shaftwork_energy_terms(
            contributions,
            time,
            completed_state
        )

        qdot = sum(contributions.values())
        heat_capacity = self.Phases.get_total_heat_capacity()  # [J/K]
        dtemp_dt = qdot / heat_capacity
        return {StateKey("global_temp"): dtemp_dt}

    def add_inlet_energy_terms(
            self,
            contributions,
            aux:list[ResolvedPhaseTransfer],
            time,
            completed_state
        ):
        """Add sensible enthalpy contributions from resolved inlets to ``contributions``.

        Parameters
        ----------
        contributions : dict
            Heat rates by source [W]; ``"inlet"`` is updated in place.
        aux : list of ResolvedPhaseTransfer
            Resolved inlets, each with ``species_flow`` [kg/s],
            ``stream_phase``, and ``vessel_phase``.
        time : float
            Integration time [s], unused here.
        completed_state : dict
            Solver and derived states, unused here.

        Notes
        -----
        Evaluating per-species enthalpies (``total_h=False``) ensures that each
        entering species ``j`` contributes ``species_flow[j] * (h_j(T_in) -
        h_j(T_vessel))`` [W], which vanishes identically when ``T_in ==
        T_vessel`` in the same phase family regardless of ``self.temp_ref`` or
        composition differences between the feed and holdup (#272).
        """
        for inlet in aux:

            phase = inlet.stream_phase

            h_in = phase.getEnthalpy(
                phase.temp,
                temp_ref=self.temp_ref,
                total_h=False,
                basis='mass',
                weights=inlet.species_flow,
            )  # [J/kg]
            vessel_phase = inlet.vessel_phase

            h_vessel = vessel_phase.getEnthalpy(
                vessel_phase.temp,
                temp_ref=self.temp_ref,
                total_h=False,
                basis="mass",
                weights=inlet.species_flow,
            )  # [J/kg]

            contributions["inlet"] += (
                inlet.species_flow * (h_in - h_vessel)
            ).sum()  # [W]

    def add_crossphase_energy_terms(
            self,
            contributions,
            aux,
            time,
            completed_state
        ):
        
        """Add cross-phase heat generation, scaled like the material transfer.

        Parameters
        ----------
        contributions : dict
            Energy contributions by source [W]; ``'crossphase'`` is updated.
        aux : list of dict
            Cross-phase auxiliary records, including ``transfer_scale`` [-].
        time : float
            Absolute simulation time [s].
        completed_state : dict
            Native completed state.
        """
        for crossphase in aux:
            connection = crossphase['connection']
            contributions['crossphase'] += crossphase.get('transfer_scale', 1.0) * connection.mechanism.get_heat_generation(aux=crossphase,
                                                             completed_state=completed_state,
                                                             time=time)
    def add_intraphase_energy_terms(self,
                                  contributions,
                                  aux,
                                  time,
                                  completed_state
                                ):
        for process_aux in aux:
            process = process_aux['process']
            q = process.mechanism.get_heat_generation(aux=process_aux,
                                                    completed_state=completed_state,
                                                    time=time)
            contributions['intraphase'] += q

    def add_outlet_energy_terms(
            self,
            contributions,
            aux:list[ResolvedPhaseTransfer],
            time,
            completed_state
        ):
        """Add the heat carried out by each outlet to ``contributions``.

        Parameters
        ----------
        contributions : dict
            Heat rates by source [W]; ``"outlet"`` is updated in place.
        aux : list of ResolvedPhaseTransfer
            Resolved outlets, each with its ``species_flow`` [kg/s], the
            ``stream_phase`` it leaves as and the ``vessel_phase`` it is
            drawn from.
        time : float
            Integration time [s], unused here.
        completed_state : dict
            Solver and derived states, unused here.

        Notes
        -----
        The balance is written for dT/dt, so -- like the inlet term -- each
        outlet enters relative to the vessel phase it is drawn from:
        -F_out * (h_out - h_vessel). A stream leaving at the vessel's own
        state carries no net heat; only a change of phase or temperature on
        the way out does. Subtracting the absolute F_out * h_out on top of
        the relative inlet term counted the outflow twice and pulled a
        continuous vessel towards temp_ref.
        """
        for outlet in aux:
            phase = outlet.stream_phase
            h_out = phase.getEnthalpy(
                phase.temp,
                temp_ref=self.temp_ref,
                total_h=False,
                basis='mass',
                weights=outlet.species_flow,
            )  # [J/kg]

            vessel_phase = outlet.vessel_phase
            h_vessel = vessel_phase.getEnthalpy(
                vessel_phase.temp,
                temp_ref=self.temp_ref,
                total_h=False,
                basis='mass',
                weights=outlet.species_flow,
            )  # [J/kg]

            contributions["outlet"] -= (
                outlet.species_flow * (h_out - h_vessel)
            ).sum()  # [W]

    def get_heat_transfer_temperature(self):
        """The temperature to use to determine heat transfer from the vessel. The default assumption is to use the temperature of the first liquid phase"""
        return self.Phases[0].temp
    
    def add_utility_energy_terms(
            self,
            contributions,
            time,
            completed_state
        ):
        """Add utility heat-transfer contribution to ``contributions``.

        Parameters
        ----------
        contributions : dict
            Heat rates by source [W]; ``"utility"`` is updated in place.
        time : float
            Integration time [s].
        completed_state : dict
            Solver and derived states keyed by ``StateKey``.
        """
        if not self.has_utility_balance:
            return

        temp = self.get_heat_transfer_temperature()  # [K]
        temp_ht, mass_flow_ht = self._get_utility_inputs(time)  # [K], [kg/s]

        qdot = self.get_heat_transfer_rate(temp, temp_ht)  # [W]

        if mass_flow_ht > 0 and getattr(self.Utility, "cp", 0.0) > 0:
            self.Utility.temp_out = (
                temp_ht + qdot / (mass_flow_ht * self.Utility.cp)
            )  # [K]

        contributions["utility"] -= qdot  # [W]

    def add_mixing_energy_terms(self,contributions,time,completed_state):
        "Used to add heat of mixing terms"
        #should be += self.Phases.getHeatOfMixing()
        contributions['mixing']+=0

    def add_shaftwork_energy_terms(self,contributions,time,completed_state):
        contributions['shaftwork']+=0

    def get_heat_transfer_rate(
            self,
            temp,
            temp_ht
        ):
        """Calculate the heat-transfer rate from the vessel to the utility.

        Parameters
        ----------
        temp : float
            Vessel temperature [K].
        temp_ht : float
            Utility temperature [K].

        Returns
        -------
        float
            Heat-transfer rate ``u_ht * area * (temp - temp_ht)`` [W].

        Raises
        ------
        NotImplementedError
            If ``self.ht_mode == 'coil'``.
        ValueError
            If ``self.ht_mode`` is neither ``'jacket'`` nor ``'bath'``.
        """
        if self.ht_mode == "coil":
            raise NotImplementedError(
                "heat_transfer with ht_mode='coil' is not supported; see issue #168"
            )
        if self.ht_mode not in ("jacket", "bath"):
            raise ValueError(
                f"Invalid ht_mode {self.ht_mode!r}; valid options are 'jacket', 'bath'"
            )

        area = self.get_heat_transfer_area()  # [m**2]

        return self.u_ht * area * (temp - temp_ht)  # [W]
    
        
    def get_heat_transfer_area(self):

        liquid = self.phase_states.get_phase(
            PhaseRef("liquid",0)
        )
        if self.diam <= 0:
            raise ValueError(
                "Heat transfer requires reactor diameter > 0."
            )

        return 4 * liquid.vol / self.diam + self.area_base
    
    
    
    def build_solver_history(
            self,
            time,
            solver_states
        ):

        history = self.solver_state_collection.unpack_history(
            solver_states
        )

        history["time"] = np.asarray(time)

        return history
    
    def update_final_state(self, solver_history):

        final_state = {
            key: value[-1]
            for key, value in solver_history.items()
            if key != "time"
        }

        self.update_phases_from_state(final_state)
        return final_state
    
    def update_final_conditions(self,completed_state,time,solver_history,output_history):
        """Update outlet streams, utility outlet temperature, and elapsed time at the final state.

        Parameters
        ----------
        completed_state : dict
            Final solver states keyed by ``StateKey``.
        time : array-like
            Integration time grid [s].
        solver_history : dict
            Unpacked solver state trajectories keyed by ``StateKey``.
        output_history : dict
            Replayed output state trajectories keyed by ``StateKey``.
        """
        completed_state = self.complete_state(completed_state,time[-1])
        # The final condition is one point in time, as the line above
        # already assumes. Passing the whole array made the controller and
        # the inlet trajectory return arrays where scalars belong.
        resolved_inlets,operating_conditions = self.get_operating_conditions(time[-1],completed_state)
        resolved_outlets = self._resolve_outlets(completed_state,operating_conditions)

        # The resolved streams live in a workspace that later evaluations
        # overwrite, so the reported final condition takes its own copy.
        self.outlet_conditions = copy.deepcopy(resolved_outlets)

        if self.Utility is not None:
            temp_final = completed_state.get(
                StateKey("global_temp"),
                self.get_heat_transfer_temperature(),
            )  # [K]
            temp_ht, mass_flow_ht = self._get_utility_inputs(time[-1])  # [K], [kg/s]
            qdot = (
                0.0
                if self.adiabatic
                else self.get_heat_transfer_rate(temp_final, temp_ht)
            )  # [W]
            if mass_flow_ht > 0 and getattr(self.Utility, "cp", 0.0) > 0:
                self.Utility.temp_out = (
                    temp_ht + qdot / (mass_flow_ht * self.Utility.cp)
                )  # [K]

        self.elapsed_time = time[-1]

        
    def retrieve_results(self, time, solver_states):

        solver_history = self.build_solver_history(time,solver_states)
        output_history = self.find_output_states_from_replay(time,solver_history)

        completed_state = self.update_final_state(solver_history)
        self.update_final_conditions(completed_state,time,solver_history,output_history)
        self.result = self.build_dynamic_result(time,
                    solver_history,
                    output_history)
        return self.result
    

    def build_dynamic_result(
        self,
        time,
        solver_history,
        output_history,
    ):

        data = {"time": np.asarray(time)}

        data.update(
            self.solver_state_collection.flatten(solver_history)
        )

        data.update(
            self.output_state_collection.flatten(output_history)
        )

        states_di = {}

        for key, state in self.solver_state_collection.states.items():

            states_di[
                self.solver_state_collection.format_key(key)
            ] = state.as_dict()

        fstates_di = {}

        for key, state in self.output_state_collection.states.items():

            fstates_di[
                self.output_state_collection.format_key(key)
            ] = state.as_dict()

        return DynamicResult(
            states_di,
            fstates_di,
            **data
        )
    @property
    def name_species(self):
        #Backward Compatibility
        return self.Phases.name_species

    @property
    def num_species(self):
        #backward compatibility
        return self.Phases.num_species
    def create_pseudo(self):
        """Create an independent vessel for replaying an accepted solver trajectory.

        The pseudo vessel contains the model structure, phases, mechanisms,
        connections, and controller, but does not contain the integrator or
        other runtime solver objects. Copied numerical buffers remain
        independent through the same deepcopy operation as the model.

        Returns
        -------
        MultiPhaseVessel
            Reset replay copy of this vessel.
        """

        pseudo = object.__new__(type(self))

        # Make self-references inside copied objects resolve to the pseudo
        # rather than accidentally retaining a reference to the real vessel.
        memo = {id(self): pseudo}

        # Objects that are either non-copyable or represent runtime state
        # that should not be carried into replay.
        excluded = {
            "integrator",
            "result",
            "derivatives",
            "elapsed_time",
            "outlet_conditions",
        }

        for name, value in self.__dict__.items():

            if name in excluded:
                continue

            pseudo.__dict__[name] = copy.deepcopy(
                value,
                memo,
            )

        # The pseudo is not an integratable vessel.
        pseudo.integrator = None

        pseudo.reset()

        return pseudo
    
    def find_output_states_from_replay(
        self,
        time,
        solver_history
    ):
        """
        Reconstruct all output states by replaying the accepted solver history.

        Parameters
        ----------
        solver_states : ndarray
            Solver state history returned by the integrator.

        time : ndarray
            Accepted/output time points corresponding to solver_states.

        Returns
        -------
        dict
            Dictionary keyed by StateKey containing the reconstructed output
            histories.
        """

        pseudo = self.create_pseudo()


        output_history = {
            key: []
            for key in pseudo.output_state_collection.states
        }

        for i, t in enumerate(time):

            # -----------------------------
            # Recover solver state
            # -----------------------------
            completed_state = {
                key: value[i]
                for key, value in solver_history.items()
                if key != "time"
            }

            # -----------------------------
            # Reconstruct controller states
            # -----------------------------
            completed_state = pseudo.complete_state(
                completed_state,
                t,
            )

            # -----------------------------
            # Update vessel phases
            # -----------------------------
            pseudo.update_phases_from_state(completed_state)

            # -----------------------------
            # Reconstruct operating conditions
            # -----------------------------
            resolved_inlets, operating_conditions = (pseudo.get_operating_conditions(t,completed_state))

            resolved_outlets = pseudo._resolve_outlets(
                completed_state,
                operating_conditions,
            )

            # -----------------------------
            # Evaluate output variables
            # -----------------------------
            for key, state in (
                pseudo.output_state_collection.states.items()
            ):

                output_history[key].append(
                    state.compute_value(
                        state_var=state,
                        time=t,
                        completed_state=completed_state,
                        context=pseudo,
                        resolved_inlets=resolved_inlets,
                        resolved_outlets=resolved_outlets,
                        operating_conditions=operating_conditions,
                    )
                )

        # Convert lists to arrays
        for key in output_history:

            output_history[key] = np.asarray(
                output_history[key]
            )

        return output_history
