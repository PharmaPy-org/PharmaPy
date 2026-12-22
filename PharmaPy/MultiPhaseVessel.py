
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
from PharmaPy.Errors import PharmaPyValueError



import copy
from PharmaPy import xp as np
import os
import warnings
from PharmaPy.DataClasses import *



eps = np.finfo(float).eps


def _flow_or_zero(vol_flow):
    """
    Read a transfer's volumetric flow, an unset flow counting as zero.

    Parameters
    ----------
    vol_flow : float, traced array or None
        Volumetric flow of a resolved transfer [m**3/s], or None when the
        transfer sets none.

    Returns
    -------
    float or traced array
        ``vol_flow or 0.0`` [m**3/s] for a number or None, so None and a
        zero flow both give the float 0.0. A traced flow is returned as it
        is: it has no truth value, and only None needs replacing.
    """
    if np.is_traced(vol_flow):
        return vol_flow

    return vol_flow or 0.0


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

    # The controller's own solver states. define_solver_states records the
    # keys it registers; compile_structure checks them against what the
    # controller declares and caches them, and the right-hand side skips
    # every controller-state hook while the cache is empty.
    _registered_controller_keys = frozenset()
    _controller_state_keys = ()

    # The jacket inlet temperature [K] as a manipulated variable. A
    # controller that sets this operating condition overrides the utility's
    # inlet temperature, its DynamicInlet included, for that evaluation (see
    # _get_utility_inputs). It belongs to no stream, so stream resolution
    # never reads it.
    UTILITY_TEMPERATURE = OperatingKey("temp_in", port="utility")

    def __init__(self,integrator=None,temp_ref=273.15,
     isothermal=False, reset_states=False, controller=None, h_conv=0, 
      state_events={},
      adiabatic=False,Phases=None,
      basis='mass_j',ht_mode="jacket",diam=0,area_base=0,
      emit_events=True, positivity_horizon=1.0):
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
            Window over which depletion is anticipated [s].
        """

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
        self.positivity_horizon = positivity_horizon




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
        """
        Give each stream a default connection and assign them to a port.

        Parameters
        ----------
        connection_attr : str
            Port the connections replace: ``'inlet_connections'`` or
            ``'outlet_connections'``.
        inlet_streams : sequence of MixedStream or BaseStream
            One stream per connection, in port order.

        Notes
        -----
        Each connection is built by ``make_stream_connection``.
        """

        connections = [
            self.make_stream_connection(stream) for stream in inlet_streams
        ]

        setattr(self,connection_attr,connections)

    @staticmethod
    def make_stream_connection(stream)->StreamConnection:
        """
        Return a connection carrying ``stream``, its phases mapped by family.

        Each stream phase is mapped onto the vessel phase of the same family
        and the same position within that family: the stream's first liquid
        onto the vessel's first liquid, its second liquid onto the second.

        Parameters
        ----------
        stream : MixedStream or BaseStream
            Stream the connection carries, used as given rather than copied.
            A single stream is wrapped in a ``MixedStream``.

        Returns
        -------
        StreamConnection
            The connection, with one ``PhaseMapping`` per stream phase.

        Notes
        -----
        Kept apart from ``_create_default_connections`` so that one port can
        be replaced without rebuilding the others: a coupled solve that
        integrates several vessels as one system swaps a single inlet of a
        vessel for one fed by another vessel, while the vessel's remaining
        inlets stay in place.
        """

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

        return StreamConnection(
            stream=stream,
            phase_mappings=mappings
        )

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

    def _outlet_fields(self):
        """
        Return what a downstream unit is handed, as {name: StateKey}.

        Returns
        -------
        dict
            ``{name: StateKey}``, in the order of ``names_states_out``. A
            name is the inter-unit vocabulary that ``NameAnalyzer`` and
            ``resolve_inlets`` speak; its key is where this vessel holds the
            value. ``'mole_conc'`` [kmol/m**3] is read from the first
            liquid; each population state, a number density
            [#/(um m**3 slurry)] or moments [um**k/m**3 slurry], from the
            first solid; ``'temp'`` [K] from ``global_temp``; and
            ``'vol_flow'`` [m**3/s] from ``outlet_vol_flow`` on a continuous
            vessel or ``'vol'`` [m**3] from ``vessel_vol`` on any other.

        Notes
        -----
        ``outputs`` reads these fields from a finished result and
        ``outlet_values`` from the point last evaluated, so a recorded
        trajectory and a live coupling cannot disagree about what an outlet
        carries.

        A population is handed over as the solver holds it, per m**3 of
        slurry, which is the basis the pre-refactor units moved between
        units: ``MSMPR.material_balances`` feeds the received
        ``u_inputs['Inlet']['distrib']`` straight into
        ``tau_inv * (input_distrib - distrib)``. Dividing an absolute count
        by the vessel volume on the way out, as was once done, would now be
        wrong twice over.
        """
        fields = {'mole_conc': StateKey('mole_conc', PhaseRef('liquid', 0))}

        for population_name in self._population_state_names():
            fields[population_name] = StateKey(
                population_name, PhaseRef('solid', 0))

        fields['temp'] = StateKey('global_temp')

        if self.is_continuous:
            fields['vol_flow'] = StateKey('outlet_vol_flow')
        else:
            fields['vol'] = StateKey('vessel_vol')

        return fields

    @property
    def outputs(self):
        """
        Return the outlet trajectory that Connections hands downstream.

        ``Connections`` attaches it to the transferred matter as
        ``y_upstream``.

        Returns
        -------
        dict or None
            ``{name: numpy.ndarray}`` over ``result.time``, with the names,
            order and units of ``_outlet_fields``: ``'mole_conc'`` of shape
            ``(num_times, num_species)``, each population state of shape
            ``(num_times, num_states)``, then ``'temp'`` and ``'vol_flow'``
            or ``'vol'``, of shape ``(num_times,)``. None before a solve,
            which is what the pre-refactor units return and what
            ``SimulationExec`` tests for.

        Notes
        -----
        A field the result does not hold is left out, except the flow or
        volume: without ``outlet_vol_flow`` the configured outlet's
        ``vol_flow`` [m**3/s] (0.0 when it has none) is repeated over the
        time grid, and without ``vessel_vol`` the phases' current volume
        [m**3]. A population is cast to float; every other field keeps the
        dtype the result holds it in.
        """
        if self.result is None:
            return None

        out = {}

        num_t = len(np.asarray(self.result.time))

        populations = self._population_state_names()

        for name, key in self._outlet_fields().items():

            value = getattr(self.result, StateCollection.format_key(key), None)

            if name == 'vol_flow':
                out[name] = (
                    np.full(num_t, getattr(self.Outlet, 'vol_flow', 0.0))
                    if value is None else np.ravel(np.asarray(value)))

            elif name == 'vol':
                out[name] = (np.full(num_t, self.Phases.vol) if value is None
                             else np.ravel(np.asarray(value)))

            elif value is not None:
                out[name] = np.asarray(
                    value, dtype=float if name in populations else None)

        return out

    def outlet_values(self):
        """
        Return the outlet at the point the vessel last evaluated.

        The live counterpart of ``outputs``, in its vocabulary.

        Returns
        -------
        dict
            ``{name: value}`` with the names, order and units of
            ``_outlet_fields``. A scalar field (``'temp'`` [K],
            ``'vol_flow'`` [m**3/s] or ``'vol'`` [m**3]) is a float, or a
            traced scalar when the point is traced; an
            array field (``'mole_conc'`` [kmol/m**3], a population state)
            is a copy, shape ``(num_species,)`` or ``(num_states,)``. A
            field this vessel does not hold is left out.

        Raises
        ------
        RuntimeError
            If the vessel has not evaluated its material balances since it
            was built, last reset, or last finished a solve.

        Notes
        -----
        A coupled solve that integrates several vessels as one system serves
        this to the vessels this one feeds. Every value is the one the
        right-hand side used at that point, including an outlet flow the
        positivity limiter throttled, so a unit fed from this one receives
        what actually left.

        The point is ``_last_evaluation``, which ``material_balances``
        records. Read it straight after an evaluation the caller made, as a
        coupled solve does, not after a solve. Its completed state holds
        views of the solver vector the right-hand side was handed, which an
        integrator may reuse once the evaluation returns (SciPy's LSODA
        hands over its own work memory), and an output state is computed
        from the vessel's phases and the point's streams, which live in
        reusable workspaces. The values are those of the point only until
        the vessel is next moved or resolves its streams: in another
        evaluation, an event function, a replay step or the final
        conditions. A finished solve therefore clears the record
        (``retrieve_results``), and this method raises until the vessel is
        evaluated again.
        """
        point = self._last_evaluation

        if point is None:
            raise RuntimeError(
                f"{type(self).__name__}.outlet_values needs the vessel to "
                "have been evaluated: call unit_model at the point of "
                "interest first."
            )

        out = {}

        for name, key in self._outlet_fields().items():

            value = self._state_value_at(key, point)

            if value is None:
                continue

            value = np.asarray(value, dtype=float)

            out[name] = (np.as_float(value) if value.ndim == 0
                         else value.copy())

        return out

    def _state_value_at(self, key, point):
        """
        Return a solver or output state at an evaluated point.

        Parameters
        ----------
        key : StateKey
            State to read.
        point : dict
            An evaluated point, as ``material_balances`` records it in
            ``_last_evaluation``: ``'time'`` [s], ``'completed_state'``,
            ``'resolved_inlets'``, ``'resolved_outlets'`` and
            ``'operating_conditions'``.

        Returns
        -------
        object or None
            The value, in the units its ``StateVariable`` declares, or None
            if the vessel holds no such state.

        Notes
        -----
        An output state is computed the way the replay computes it, from
        the vessel's phases and the point's streams. Reading it from the
        completed state instead would be wrong: ``complete_state`` fills an
        output state from the phase before the phases are updated, so it
        holds the previous evaluation's value.
        """

        completed_state = point['completed_state']

        if key in self.solver_state_collection.states:
            return completed_state[key]

        variable = self.output_state_collection.states.get(key)

        if variable is not None:
            return variable.compute_value(
                state_var=variable,
                time=point['time'],
                completed_state=completed_state,
                context=self,
                resolved_inlets=point['resolved_inlets'],
                resolved_outlets=point['resolved_outlets'],
                operating_conditions=point['operating_conditions'],
            )

        return completed_state.get(key)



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
        """
        Return the value of a state that the solver vector does not give.

        Parameters
        ----------
        statekey : StateKey
            A solver or output state.

        Returns
        -------
        object or None
            The value, in the state's units: the phase attribute of a
            phase-owned state, the controller's starting value of one of its
            solver states, the vessel attribute, or the owning mechanism's
            attribute; None if none has it.

        Raises
        ------
        PharmaPyValueError
            If the controller declares the state but gives no starting value.

        Notes
        -----
        A solver state reaches here only when a solve starts
        (``create_solver_init_states``), since the solver gives it otherwise.
        """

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

        # A solver state of the controller (the keys compile_structure
        # cached; none for most controllers).
        if (self._controller_state_keys
                and statekey in self._controller_state_keys):
            value = self.controller.initial_solver_state(statekey, self)

            if value is None:
                raise PharmaPyValueError(
                    f"{type(self.controller).__name__} declares the solver "
                    f"state {statekey.name!r} but gives no value to start "
                    "it from. Set the controller attribute "
                    f"{statekey.name!r} or override initial_solver_state.")

            return value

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
        """
        Start the state bookkeeping of a new vessel.

        Parameters
        ----------
        reset : bool, optional
            Stored as ``reset_states``. Default False.

        Notes
        -----
        Creates the empty state collections and clears the runtime records:
        the result, the saved initial solver state, the final outlets, the
        last evaluated point and the event memo.
        """

        self.reset_states = reset

        self.state_variables = StateCollection()

        self.input_states = StateCollection()

        self.output_states = StateCollection()

        self.elapsed_time = 0

        self.result = None
        self._initial_solver_state = None

        # Resolved outlet streams, available once the unit has been solved.
        self.outlet_conditions = None

        # The outlets the last material balance discharged, after the
        # positivity limiter throttled them. None until the first evaluation.
        self._last_resolved_outlets = None

        # The point material_balances last evaluated (time [s], completed
        # state, resolved streams, operating conditions), which
        # outlet_values reads. None until the first evaluation.
        self._last_evaluation = None

        # Memo for evaluate_events, keyed on the exact (time, states).
        self._event_cache_key = None
        self._event_cache_values = None

        self._initialize_state_collections()

        
        
    def reset(self):
        """
        Return the vessel to its initial condition, ready for a fresh solve.

        Notes
        -----
        Resets the controller, sets the elapsed time to 0 [s], drops the
        result and the last evaluated point, so ``outlet_values`` refuses
        until the vessel is evaluated again, puts the phases back to the
        saved initial solver state, if one was saved, and resets the
        mechanisms of the intraphase processes and phase connections.
        Every backend's ``compile_integrator`` calls this before a solve.
        """

        self.controller.reset()

        self.elapsed_time = 0
        self.result = None
        self._last_evaluation = None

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
        """
        Register the solver states in ``solver_state_collection``.

        Parameters
        ----------
        overwrite : bool, optional
            Replace a state already registered under the same key. Default
            False.

        Notes
        -----
        In order: the phases' differential states, the vessel temperature
        when there is an energy balance, the mechanisms' states and the
        controller's own (``Controller.solver_states``). ``nomenclature``
        runs this whenever the phases, phase connections or intraphase
        processes are set, so the states of a controller assigned after the
        last of these are not registered; ``compile_structure`` refuses it.
        """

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

        # The controller's own memory, such as an integral: global states,
        # owned by no phase. compile_structure checks that the controller
        # the vessel has then declares exactly the ones registered.
        self.controller.add_solver_state_variables(
            self.solver_state_collection, overwrite=overwrite)
        self._registered_controller_keys = (
            self._registered_controller_keys
            | frozenset(self.controller.solver_state_keys))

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
    
        
    def _get_utility_inputs(self, time, operating_conditions=None):
        """Return utility inlet temperature and mass flow rate at ``time``.

        Parameters
        ----------
        time : float
            Integration time [s].
        operating_conditions : dict, optional
            Operating conditions of the point, keyed by ``OperatingKey``. A
            jacket inlet temperature [K] set there by the controller, under
            ``UTILITY_TEMPERATURE``, overrides the utility's.

        Returns
        -------
        temp_in : float
            Utility inlet temperature [K]: the controller's, when it sets
            one, otherwise that of the ``DynamicInlet`` or of the utility.
        mass_flow : float
            Utility mass flow rate [kg/s], from the ``DynamicInlet`` or the
            utility.

        Notes
        -----
        The values of a ``DynamicInlet`` depend on the time alone, so they go
        through ``np.of_time`` and a traced time works. The controller's
        temperature wins over a ``DynamicInlet``'s; the mass flow still
        follows the ``DynamicInlet``.
        """
        if getattr(self.Utility, "DynamicInlet", None) is not None:
            utility_inputs = np.of_time(
                lambda now: self.Utility.get_inputs(float(now)), time)
            temp_in = utility_inputs["temp_in"]  # [K]
            mass_flow = utility_inputs["mass_flow"]  # [kg/s]
        else:
            temp_in = self.Utility.temp_in  # [K]
            mass_flow = self.Utility.mass_flow  # [kg/s]

        if operating_conditions:
            override = operating_conditions.get(
                self.UTILITY_TEMPERATURE)  # [K] or None

            if override is not None:
                temp_in = override  # [K]

        return (
            np.as_float(temp_in),  # [K]
            np.as_float(mass_flow),  # [kg/s]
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
            Operating conditions evaluated at ``time``; a jacket inlet
            temperature the controller sets there is the utility's
            (``_get_utility_inputs``).

        Returns
        -------
        float
            Heat-transfer rate from the vessel to the utility [W].
        """
        if context.adiabatic or context.Utility is None:
            return 0.0  # [W]
        temp = completed_state[StateKey("global_temp")]  # [K]
        temp_ht, mass_flow_ht = context._get_utility_inputs(
            time, operating_conditions)  # [K], [kg/s]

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
        """
        Bring the phases, mechanisms and controller to a state.

        Parameters
        ----------
        completed_state : dict
            States keyed by ``StateKey``, each in its own units.

        Notes
        -----
        Each phase takes its states, and the vessel temperature where it has
        no temperature of its own. Mechanisms and the controller copy their
        solver states onto their attributes, which give the next solve its
        starting values; the controller only when it declares solver states.
        """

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

        if self._controller_state_keys:
            self.controller.update_solver_states(
                completed_state, self._controller_state_keys)

    def pack_state_rates(self, material_rates=None, global_rates=None,
                         algebraic_residuals=None):
        """
        Pack one vector the solver can consume.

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
        material_rates : numpy.ndarray, optional
            Rates of the phase-owned states, shape ``(material_dim,)`` in the
            layout of ``solver_state_collection.material_slices``, each in
            its own state's units per second.
        global_rates : dict, optional
            Rates of the states no phase owns, keyed by ``StateKey``, each in
            its state's units per second, such as the vessel temperature's
            [K/s].
        algebraic_residuals : dict, optional
            Residuals g(y) of the algebraic states, keyed by ``StateKey``, in
            the units of the constraint each mechanism defines.

        Returns
        -------
        numpy.ndarray
            One value per solver state, shape
            ``(solver_state_collection.dim,)`` in the solver layout: the
            derivative of each differential state and the residual of each
            algebraic state. Under NumPy this is the vessel's reusable buffer,
            overwritten by the next call; if a rate is traced, a new traced
            array.

        Raises
        ------
        KeyError
            If both ``material_rates`` and ``global_rates`` are given and a
            solver state is in neither.
        """

        buffer = self._solver_rate_buffer
        buffer.fill(0.0)

        material_slices = self.solver_state_collection.material_slices
        solver_slices = self.solver_state_collection.slices

        for key in self.solver_state_collection.keys:

            if algebraic_residuals is not None and key in algebraic_residuals:
                buffer = np.set_at(buffer, solver_slices[key], np.asarray(
                    algebraic_residuals[key]
                ).reshape(-1))
                continue

            if material_rates is not None and key in material_slices:
                buffer = np.set_at(buffer, solver_slices[key],
                                   material_rates[material_slices[key]])
                continue

            if global_rates is not None and key in global_rates:
                buffer = np.set_at(buffer, solver_slices[key], np.asarray(
                    global_rates[key]
                ).reshape(-1))
                continue

            # unit_model's diagnostic paths (mat_bce, enrgy_bce) deliberately
            # supply one half of the balances only, and the slots the other
            # half would have filled keep the zero the buffer was filled with.
            # When both halves were supplied, a key neither produced is a real
            # packing error and still raises.
            if material_rates is not None and global_rates is not None:
                raise KeyError(
                    f"StateKey {key} not found in material_rates or "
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
                    mat_bce=False, enrgy_bce=False,alg_bce=False, limiter_dt=None):
        """
        Return the rates of every solver state at one point.

        Parameters
        ----------
        time : float
            Time [s].
        states : numpy.ndarray
            Solver states, shape ``(num_solver_states,)``, each in its own
            units.
        params, sw : optional
            Unused; part of the integrators' calling convention.
        mat_bce, enrgy_bce : bool, optional
            Return only the material rates, or only the rates of the states
            no phase owns (temperature and the controller's states); the
            other slots stay zero. Default False.
        alg_bce : bool, optional
            Return the algebraic residuals, a dict, when there are any.
            Default False.
        limiter_dt : float, optional
            Horizon of the positivity limiter [s]; ``positivity_horizon`` by
            default.

        Returns
        -------
        numpy.ndarray
            Shape ``(num_solver_states,)``: the derivative of each
            differential state in its units per second, and the residual of
            each algebraic state.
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

        # The controller's own solver states, from the streams and operating
        # conditions this evaluation applied. Skipped for a controller
        # without them.
        if self._controller_state_keys:
            controller_rates = self.controller.get_solver_state_rates(
                time, completed_state, self, **self._evaluated_streams())

            if controller_rates:
                global_rates.update(controller_rates)

        if enrgy_bce:
            return self.pack_state_rates(global_rates=global_rates)

        # Skipped entirely, like the energy balance, when no mechanism or
        # controller declares an algebraic state: an ordinary ODE never
        # builds or carries a residual vector.
        algebraic_residuals = None

        if self.has_algebraic_balance:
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
        """
        Lay out the solver states and the buffers for a solve.

        Call it once the phases, mechanisms and controller are set, before a
        solve; ``solve_unit`` calls it at the top of every solve.

        Raises
        ------
        PharmaPyValueError
            From ``_compile_controller_states``, if the solver states
            registered for the controller are not the ones it declares.
        """

        self._compile_controller_states()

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

    def _compile_controller_states(self):
        """
        Check and cache the controller's own solver states.

        Raises
        ------
        PharmaPyValueError
            If the controller declares solver states the vessel has not
            registered, as for a controller assigned after the phases, or the
            vessel holds states registered for a controller it no longer has.
            The first would never be integrated, the second never given a
            rate. Also a tolerance the controller's ``abs_tol`` cannot give
            (``Controller.solver_state_abs_tols``).

        Notes
        -----
        A one-time check per compile. The keys are cached as
        ``_controller_state_keys``, which the right-hand side reads; while it
        is empty, no controller-state hook runs. The registered states take
        the controller's absolute tolerances here, which
        ``solver_absolute_tolerances`` hands to the solver.
        """

        declared = self.controller.solver_state_keys
        registered = self.solver_state_collection.states

        missing = [key.name for key in declared if key not in registered]
        stale = sorted(key.name for key in self._registered_controller_keys
                       if key not in declared)

        if missing or stale:
            found = []

            if missing:
                found.append(
                    f"it declares solver states {missing} that the vessel "
                    "has not registered, so they would not be integrated")

            if stale:
                found.append(
                    f"the vessel holds solver states {stale} registered for "
                    "a controller it no longer has")

            raise PharmaPyValueError(
                f"The controller of this {type(self).__name__} "
                f"({type(self.controller).__name__}) does not match the "
                f"vessel: {'; '.join(found)}. A vessel registers its "
                "controller's solver states when its Phases are set, so "
                "pass the controller to the vessel's constructor "
                "(controller=...) or assign it before Phases.")

        # Read at every compile, so a tolerance set on the controller after
        # its states were registered still reaches the solver.
        for key, abs_tol in self.controller.solver_state_abs_tols().items():
            registered[key].abs_tol = abs_tol  # [state units] or None

        self._controller_state_keys = declared

    def _evaluated_streams(self):
        """
        Return the streams and operating conditions of this evaluation.

        Returns
        -------
        dict
            ``resolved_inlets``, ``resolved_outlets`` (after the positivity
            limiter) and ``operating_conditions``, as ``material_balances``
            recorded them; None for each before the first evaluation. The
            keyword arguments of the controller's ``get_solver_state_rates``
            and ``get_solver_state_residuals``.
        """

        point = self._last_evaluation or {}

        return {
            "resolved_inlets": point.get("resolved_inlets"),
            "resolved_outlets": point.get("resolved_outlets"),
            "operating_conditions": point.get("operating_conditions"),
        }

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

        Parameters
        ----------
        time : float
            Time [s].

        Returns
        -------
        dict or None
            ``{(connection number, PhaseRef): {field: value}}``, each value in
            its field's units, as ``_inlet_values_at`` gives them; None when
            no feed depends on the time.

        Notes
        -----
        Connections faithfully records an upstream unit's outlet trajectory
        on the stream it hands over, but nothing here ever read it, so a
        downstream continuous unit ran on the upstream's *final* composition
        from t=0 onwards -- dimensionally sane, quietly wrong.

        Two traps. The trajectory lives on the inner phase: Inlet wraps the
        stream in a MixedStream, which declares y_upstream/y_inlet/
        time_upstream as class attributes, so reading them off the wrapper
        always yields None. And this runs twice per right-hand side
        evaluation, so the result is cached per time -- interpolate_inputs
        builds a fresh interpolant per key per call. A traced time has no
        value to cache on, so it goes to ``_inlet_trajectories_traced``.
        """
        if np.is_traced(time):
            return self._inlet_trajectories_traced(time)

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

    def _inlet_trajectories_traced(self, time):
        """
        Return the upstream inlet values at a traced time.

        Parameters
        ----------
        time : traced array
            Time [s].

        Returns
        -------
        dict or None
            As ``_evaluate_inlet_trajectories`` returns it, holding traced
            values.

        Notes
        -----
        The same search, without the cache, which compares times.
        """
        out = None

        for connection_num, connection in enumerate(self.inlet_connections):

            for mapping in connection.phase_mappings:

                inner = connection.stream.get_phase_from_ref(
                    mapping.source_phaseref)

                values = self._inlet_values_traced(inner, time)

                if values is None:
                    values = self._inlet_values_traced(connection.stream,
                                                       time)

                if values is None:
                    continue

                out = {} if out is None else out
                out[(connection_num, mapping.source_phaseref)] = values

        return out

    def _inlet_values_traced(self, source, time):
        """
        Return one feed's inlet values at a traced time.

        Parameters
        ----------
        source : BaseStream or MixedStream
            The feed, or the phase of it that carries its trajectory.
        time : traced array
            Time [s].

        Returns
        -------
        dict or None
            ``{field: value}`` as ``_inlet_values_at`` returns it, or None
            for a static feed.

        Notes
        -----
        A recorded trajectory and a time profile depend on the time alone, so
        ``np.of_time`` evaluates them. An inlet coupled to another vessel
        (``ConcurrentVessel.CoupledInlet``, marked by ``follows_state``)
        depends on that vessel's traced state instead and is traced with it.
        """
        dynamic = getattr(source, "DynamicInlet", None)

        if getattr(dynamic, "follows_state", False):
            return self._inlet_values_at(source, time)

        return np.of_time(lambda now: self._inlet_values_at(source, now),
                          time)

    def invalidate_inlet_cache(self):
        """
        Forget the inlet values cached for the current time.

        Notes
        -----
        ``_evaluate_inlet_trajectories`` caches the inlet values on the time
        alone, which is right for a recorded upstream trajectory or a time
        profile: neither depends on anything but the time. An inlet that is
        coupled live to another vessel also depends on that vessel's state,
        which changes at a fixed time whenever the integrator perturbs it,
        for instance to form a Jacobian. A coupled solve that integrates
        several vessels as one system therefore calls this before every
        evaluation of the vessel, so that its inlets are evaluated afresh.
        """
        self._inlet_traj_cache = None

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

        Parameters
        ----------
        connection : StreamConnection
            The inlet connection, whose ``phase_mappings`` name the phases
            the feed carries.
        trajectory : dict or None
            ``{name: value}`` of the feed at the current time, in the
            vocabulary of ``_outlet_fields``: ``'vol_flow'`` [m**3/s] of the
            whole stream and, for a slurry, its population per m**3 of
            slurry, a number density [#/(um m**3 slurry)] or moments
            [um**k/m**3 slurry].

        Returns
        -------
        dict or None
            ``{PhaseRef: flow}``, the volumetric flow of each phase
            [m**3/s], or None. A phase that is not a liquid takes its
            population's volume fraction, zero without one; the liquids
            share the rest equally.

        Notes
        -----
        A feed coupled live to another vessel (``ConcurrentVessel``) carries
        that vessel's traced state. A traced fraction is clipped with
        ``np.maximum`` and ``np.minimum``.
        """
        if not trajectory or 'vol_flow' not in trajectory:
            return None

        refs = [m.source_phaseref for m in connection.phase_mappings]

        if len(refs) < 2:
            return None

        traced = np.is_traced(trajectory)

        total_flow = np.as_float(trajectory['vol_flow'])  # [m**3/s]
        shares = {}  # [-]
        solid_fraction = 0.0  # [-]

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

            shares[ref] = (np.maximum(fraction, 0.0) if traced
                           else max(fraction, 0.0))  # [-]
            solid_fraction += shares[ref]

        solid_fraction = (np.minimum(solid_fraction, 1.0) if traced
                          else min(solid_fraction, 1.0))  # [-]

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

    def solve_unit(
        self,
        runtime=None,
        time_grid=None,
        **kwargs,
    ):
        """
        Integrate the vessel and store the result on it.

        Parameters
        ----------
        runtime : float, optional
            Duration to integrate [s].
        time_grid : array-like, optional
            Output times [s], used when ``runtime`` is not given.
        **kwargs
            Passed to the integrator's ``solve``, e.g. ``verbose``, or
            ``parameters`` for a backend that compiles the right-hand side
            (``PharmaPy.TracedBackends``).

        Returns
        -------
        time : numpy.ndarray
            Output times [s].
        states : numpy.ndarray
            Solver states at those times, each in its own units.

        Notes
        -----
        The first solve starts from the initial state. A later one continues
        from where the last ended, or from the initial state after
        ``reset()``.
        """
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

    def compile_events(self):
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

    def handle_event(self, time, event_indices):
        """
        Respond to located events.

        Non-terminal events need no action: the integrator has already
        stopped at the root and will restart there, which is the whole point.
        Returns True when the run should stop.
        """

        events = self.compiled_events

        return any(
            events[index].terminal
            for index in event_indices
            if 0 <= index < len(events)
        )

    
    def algebraic_balances(self, time, completed_state):
        """
        Residuals for solver states defined by a constraint, not a rate.

        Each mechanism, and the controller when it declares solver states,
        returns {StateKey: residual}; a consistent solution is one where every
        residual is zero. Only called when has_algebraic_balance is True.

        Parameters
        ----------
        time : float
            Time [s].
        completed_state : dict
            States keyed by ``StateKey``, with the phases updated to them and
            the material balances of the same point evaluated, whose streams
            the controller is given.

        Returns
        -------
        dict
            ``{StateKey: residual}`` for every algebraic state, each in the
            units of its constraint.

        Raises
        ------
        KeyError
            If an algebraic state gets no residual.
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

        if self._controller_state_keys:
            contribution = self.controller.get_solver_state_residuals(
                time, completed_state, self, **self._evaluated_streams())

            if contribution:
                residuals.update(contribution)

        missing = [
            key for key in self.solver_state_collection.algebraic_keys
            if key not in residuals
        ]

        if missing:
            raise KeyError(
                "No mechanism or controller supplied a residual for "
                f"algebraic state(s) {[str(key) for key in missing]}. Every "
                "state registered with state_type='alg' must be returned by "
                "some mechanism's or the controller's "
                "get_solver_state_residuals."
            )

        return residuals

    def material_balances(
        self,
        time:float,
        completed_state:dict[StateKey],
        limiter_dt=1.0
    ):
        """
        Return the material rates at one point, and record the point.

        Parameters
        ----------
        time : float
            Time [s].
        completed_state : dict
            Solver and derived states keyed by ``StateKey``, with the vessel
            phases already updated to them.
        limiter_dt : float, optional
            Horizon over which the positivity limiter anticipates
            depletion [s]. Default 1.0.

        Returns
        -------
        rates : numpy.ndarray
            Rates of the phase-owned differential states, shape
            ``(material_dim,)`` in the layout of
            ``solver_state_collection.material_slices``, each in its own
            state's units per second, such as species masses [kg/s] on the
            default ``'mass_j'`` basis.
        buffer : MaterialContributionBuffer
            The contributions summed into ``rates``, after the positivity
            limiter.

        Notes
        -----
        The point is recorded as ``_last_evaluation``: the time, the
        completed state, the resolved inlets, the outlets as the limiter
        left them, and the operating conditions. ``outlet_values`` reports
        the outlet from it.
        """

        resolved_inlets,operating_conditions = self.get_operating_conditions(time,completed_state)
        # --------------------------------------------
        # Material balances
        # --------------------------------------------
        buffer = self.limit_material_rates(time,completed_state,resolved_inlets,operating_conditions,limiter_dt=limiter_dt)

        # Everything outlet_values needs to report this point. The resolved
        # outlets are the ones the limiter has already throttled, so a unit
        # fed from this one receives what actually left.
        self._last_evaluation = {
            'time': time,
            'completed_state': completed_state,
            'resolved_inlets': resolved_inlets,
            'resolved_outlets': self._last_resolved_outlets,
            'operating_conditions': operating_conditions,
        }

        rates = self.sum_material_contributions(buffer.contributions)

        return rates, buffer

    def gather_inventory(self, completed_state):
        """Pack the current phase inventories into the material layout.

        Parameters
        ----------
        completed_state : dict
            Solver and derived states keyed by ``StateKey``.

        Returns
        -------
        numpy.ndarray
            Shape ``(material_dim,)`` in the layout of
            ``solver_state_collection.material_slices``: the inventory of
            each state the positivity limiter guards, in that state's own
            units (species masses [kg] on the default ``'mass_j'`` basis),
            and zero for the states it does not guard. Under NumPy this is
            the vessel's reusable buffer, overwritten by the next call; if a
            state is traced, a new traced array.
        """

        inventory = self._inventory_buffer

        for state_key, material_slice in self._positivity_groups:
            inventory = np.set_at(inventory, material_slice,
                                  completed_state[state_key])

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
            buffer,
            completed_state,
            limiter_dt=1.0,
        ):
        """
        Compute one throttling factor per phase inventory.

        Inlet and intraphase terms are treated as fixed; cross-phase and
        outlet terms compete for whatever inventory is left over
        ``limiter_dt`` and share a single factor per phase, which keeps an
        outlet composition consistent with the phase it drains.

        Returns ``None`` when nothing needs throttling, so the common case
        costs one vectorized comparison and no allocation of scale vectors.

        Parameters
        ----------
        buffer : MaterialContributionBuffer
            Material contributions of the current evaluation, each row in
            the solver states' units per second.
        completed_state : dict
            Solver and derived states keyed by ``StateKey``.
        limiter_dt : float, optional
            Horizon over which depletion is anticipated [s]. Default 1.0.

        Returns
        -------
        numpy.ndarray or None
            Throttling factors [-], shape ``(material_dim,)`` in the layout
            of ``solver_state_collection.material_slices``. Each guarded
            state's slice holds one factor, the smallest ``soft_saturate``
            of available inventory over demand among its entries, and every
            other entry is 1. None when no factor is below 1. Under NumPy
            the array is the vessel's reusable buffer, overwritten by the
            next call.

        Notes
        -----
        A trace cannot ask whether any phase is throttled. Traced
        contributions or inventories therefore always give the factors, 1
        where a state is not drained, and never None; scaling by 1 changes
        nothing.
        """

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

        if np.is_traced((available, demand)):
            # Every factor is formed, from a demand of 1 where a state is
            # not drained, so that no ratio divides by zero, and kept only
            # where the state is drained.
            ratio = np.maximum(available, 0.0) / np.where(
                active, demand, 1.0)  # [-]
            scales = np.where(active, self.soft_saturate(ratio), 1.0)  # [-]

            for _, material_slice in self._positivity_groups:
                scales = np.set_at(scales, material_slice,
                                   scales[material_slice].min())  # [-]

            return scales

        if not active.any():
            return None

        scales = self._scale_buffer
        scales.fill(1.0)

        scales[active] = self.soft_saturate(
            np.maximum(available[active], 0.0) / demand[active]
        )

        engaged = False

        for _, material_slice in self._positivity_groups:

            phase_scale = scales[material_slice].min()

            if phase_scale < 1.0:
                engaged = True

            scales[material_slice] = phase_scale

        if not engaged:
            return None

        return scales


    def limit_material_rates(
                self,
                time,
                completed_state,
                resolved_inlets,
                operating_conditions,
                limiter_dt=1.0,
            ):
            """
            Resolve the outlets and throttle the material contributions.

            Parameters
            ----------
            time : float
                Time [s].
            completed_state : dict
                Solver and derived states keyed by ``StateKey``.
            resolved_inlets : StreamConditions
                Inlet streams at ``time``.
            operating_conditions : dict
                Operating conditions keyed by ``OperatingKey``.
            limiter_dt : float, optional
                Horizon over which the positivity limiter anticipates
                depletion [s]. Default 1.0.

            Returns
            -------
            MaterialContributionBuffer
                The contributions, with the consuming terms throttled so
                that no phase inventory is driven negative.

            Notes
            -----
            The limiter scales the outlet transfers in place along with their
            contributions, so the resolved outlets end up holding what
            actually left. They are kept as ``_last_resolved_outlets``, which
            ``discharged_outlets`` reports.
            """

            resolved_outlets = self._resolve_outlets(
                completed_state,
                operating_conditions
            )

            buffer = self.calculate_material_contributions(
                time,
                completed_state,
                resolved_inlets,
                resolved_outlets,
            )

            self.apply_rate_scaling(
                buffer,
                completed_state,
                limiter_dt
            )

            # Scaled in place above, so this is the outlet that actually left.
            self._last_resolved_outlets = resolved_outlets

            return buffer

    def apply_rate_scaling(
            self,
            buffer,
            completed_state,
            limiter_dt=1.0,
        ):
        """
        Throttle consuming contributions to keep phase inventories positive.

        ``limiter_dt`` is the horizon over which depletion is anticipated.
        Phases and nonlinear mechanisms are not re-evaluated: each mechanism
        that drains a throttled phase is scaled down at both ends, so the
        transfer stays closed even while it is being limited.

        Returns True when the limiter engaged.
        """

        scales = self.calculate_scale(
            buffer,
            completed_state,
            limiter_dt=limiter_dt,
        )

        if scales is None:
            return False

        self.scale_crossphase_transfers(buffer, scales)
        self.scale_outlet_transfers(buffer, scales)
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

        Parameters
        ----------
        scales : numpy.ndarray
            Throttling factors [-] from ``calculate_scale``, shape
            ``(material_dim,)``.
        material_writes : list of (slice, numpy.ndarray)
            The material slices the mechanism wrote, each with its rate in
            the state's units per second.

        Returns
        -------
        float
            The smallest factor [-] among the written slices, and 1.0 when
            there are none. A traced ``scales`` takes it with
            ``np.minimum``.
        """

        factor = 1.0

        if np.is_traced(scales):
            for material_slice, rate in material_writes:
                factor = np.minimum(factor,
                                    scales[material_slice.start])  # [-]

            return factor

        for material_slice, rate in material_writes:
            factor = min(factor, scales[material_slice.start])

        return factor

    def scale_crossphase_transfers(self, buffer, scales):
        """
        Scale each cross-phase mechanism down by a single factor.

        Both ends of a transfer move together, so throttling the source
        drain also throttles what arrives in the sink. Scaling the flat
        contribution rows independently would credit the sink with material
        the source never gave up.

        Parameters
        ----------
        buffer : MaterialContributionBuffer
            Material contributions of the current evaluation. Its cross-phase
            row, ``transfer_vol_rate`` [m**3/s] and each transfer's
            ``aux['net_vol_rate']`` [m**3/s] are scaled in place.
        scales : numpy.ndarray
            Throttling factors [-] from ``calculate_scale``, shape
            ``(material_dim,)``.

        Notes
        -----
        Numbers skip a transfer whose factor is 1. A traced factor cannot be
        compared, so every transfer is scaled; by 1, that changes nothing.
        """

        for aux in buffer.aux[buffer.CROSSPHASE]:

            material_writes = aux.get("material_writes")

            if not material_writes:
                continue

            factor = self._transfer_scale(scales, material_writes)

            if not np.is_traced(factor) and factor >= 1.0:
                continue

            for material_slice, rate in material_writes:
                # Into the buffer itself: a traced write through a view of
                # its row would only change a copy.
                buffer.contributions = np.add_at(
                    buffer.contributions, (buffer.CROSSPHASE, material_slice),
                    -((1.0 - factor) * rate))

            net_vol_rate = aux.get("net_vol_rate", 0.0)  # [m**3/s]
            if np.is_traced(net_vol_rate) or net_vol_rate:
                buffer.transfer_vol_rate -= (1.0 - factor) * net_vol_rate  # [m**3/s]
                aux["net_vol_rate"] = factor * net_vol_rate  # [m**3/s]

    def scale_outlet_transfers(self, buffer, scales):
        """Scale outlet draws, and the streams that report them, together.

        Parameters
        ----------
        buffer : MaterialContributionBuffer
            Material contributions of the current evaluation. Its outlet row
            and the resolved outlet transfers in ``aux[OUTLET]`` are scaled
            in place: each transfer's ``species_flow`` in the vessel's basis
            per second (species masses [kg/s] on the default ``'mass_j'``
            basis), its stream phase and its ``vol_flow`` [m**3/s].
        scales : numpy.ndarray
            Throttling factors [-] from ``calculate_scale``, shape
            ``(material_dim,)``.

        Notes
        -----
        Numbers skip an outlet whose phase factor is 1. A traced factor
        cannot be compared, so every outlet is scaled; by 1, that changes
        nothing.
        """

        for transfer in buffer.aux[buffer.OUTLET]:

            material_slice = self._material_slice_by_phase.get(
                transfer.mapping.sink_phaseref
            )

            if material_slice is None:
                continue

            factor = scales[material_slice.start]

            if not np.is_traced(factor) and factor >= 1.0:
                continue

            # Into the buffer itself: a traced write through a view of its
            # row would only change a copy.
            buffer.contributions = np.add_at(
                buffer.contributions, (buffer.OUTLET, material_slice),
                (1.0 - factor) * transfer.species_flow)

            for mechanism_slice, rate in transfer.material_writes:
                buffer.contributions = np.add_at(
                    buffer.contributions, (buffer.OUTLET, mechanism_slice),
                    (1.0 - factor) * rate)

            transfer.scale(factor, self.basis)
            transfer.vol_flow *= factor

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

        Parameters
        ----------
        vessel_phase : BasePhase
            Vessel phase the outlet draws from, with its volume ``vol``
            [m**3].
        total_outlet_flow : float or None
            Volumetric flow of the whole outlet connection [m**3/s], or None
            when none is specified.
        connection : StreamConnection
            The outlet connection, whose ``phase_mappings`` name the vessel
            phases that share the flow.

        Returns
        -------
        float
            Outlet flow requested from ``vessel_phase`` [m**3/s]:
            ``total_outlet_flow`` times the phase's share of the volume the
            mapped phases hold. 0.0 when no flow is specified or that total
            volume is zero or less.

        Notes
        -----
        A traced volume cannot be compared with zero, so ``np.where``
        selects the zero request of an empty vessel.
        """

        if total_outlet_flow is None:
            return 0.0

        total_vessel_flow = sum(
            self.phase_states.get_phase(m.sink_phaseref).vol
            for m in connection.phase_mappings)

        if np.is_traced(total_vessel_flow):
            holding = total_vessel_flow > 0
            share = vessel_phase.vol / np.where(
                holding, total_vessel_flow, 1.0)  # [-]
            return np.where(holding, share * total_outlet_flow,
                            0.0)  # [m**3/s]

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

        Parameters
        ----------
        vessel_phase : BasePhase
            Vessel phase the outlet draws from, unused by this default.
        requested_flow : float
            Outlet flow requested from the phase [m**3/s].

        Returns
        -------
        float
            ``max(requested_flow, 0)`` [m**3/s]; a traced request takes it
            with ``np.maximum``.
        """

        if np.is_traced(requested_flow):
            return np.maximum(requested_flow, 0.0)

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
        buffer = self._material_contributions
        buffer.reset()
        self.add_inlet_terms(
            buffer,
            time,
            completed_state,
            resolved_inlets,
            
        )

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

        The positivity limiter calls this again once it has scaled the
        transfers. Each call therefore first removes the terms the previous
        call of the evaluation added (``buffer.dilution_writes``), so the
        dilution is counted once.

        Numbers skip the mechanisms when the volume does not change. A
        traced rate of change cannot be compared with zero, so the
        mechanisms always add their terms then; at zero those are zero.
        """
        for state_slice, value in buffer.dilution_writes:
            buffer.contributions = np.add_at(
                buffer.contributions, (buffer.INLET, state_slice), -value)
        buffer.dilution_writes.clear()

        vol_in = sum(_flow_or_zero(transfer.vol_flow)
                     for connection in resolved_inlets
                     for transfer in connection)  # [m**3/s]
        vol_out = sum(_flow_or_zero(transfer.vol_flow)
                      for connection in resolved_outlets
                      for transfer in connection)  # [m**3/s]
        net_vol_flow = vol_in - vol_out + buffer.transfer_vol_rate  # [m**3/s]

        if not np.is_traced(net_vol_flow) and not net_vol_flow:
            return

        for phase in self.Phases.Phases:
            for mechanism in getattr(phase, 'mechanisms', None) or ():

                state_rates = mechanism.get_dilution_contributions(
                    net_vol_flow, completed_state)

                for state_key, value in state_rates.items():

                    state_slice = self.solver_state_collection.material_slices.get(state_key)

                    if state_slice is not None:
                        buffer.contributions = np.add_at(
                            buffer.contributions, (buffer.INLET, state_slice),
                            value)
                        buffer.dilution_writes.append((state_slice, value))
    
    def add_inlet_terms(
            self,
            buffer:MaterialContributionBuffer,
            time,
            completed_state,
            resolved_inlets,
        ):
            """
            Add every inlet transfer's material to the balance.

            Parameters
            ----------
            buffer : MaterialContributionBuffer
                Material rates being assembled; the feed goes into its
                inlet row, and each transfer into ``aux[INLET]`` for the
                energy balance and the positivity limiter.
            time : float
                Simulation time [s], unused here.
            completed_state : dict
                Solver and derived states keyed by ``StateKey``.
            resolved_inlets : StreamConditions
                Inlet connections at ``time``, each with its per-phase
                transfers: ``species_flow`` in the vessel's basis per second
                (species masses [kg/s] on the default ``'mass_j'`` basis)
                and ``vol_flow`` [m**3/s], or None for no flow.

            Notes
            -----
            A receiving phase whose inventory is a state in the vessel's
            basis gets the transfer's ``species_flow`` in that state's
            slice. The phase's mechanisms add their own inlet terms, such
            as a size distribution's feed, from the whole stream's
            volumetric flow.
            """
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
                        buffer.contributions = np.add_at(
                            buffer.contributions,
                            (buffer.INLET, material_slice),
                            transfer.species_flow)

                    # A distribution is carried per m3 of SLURRY (that is
                    # how MultiPhaseVessel.outputs publishes it, matching
                    # old PharmaPy), so the mechanism needs the whole
                    # stream's volumetric flow, not this phase's share of
                    # it. Using the solid's own vol_flow would understate
                    # the crystal feed by the solid volume fraction.
                    slurry_vol_flow = sum(
                        _flow_or_zero(t.vol_flow)
                        for t in resolved_connection)  # [m**3/s]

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
                                buffer.contributions = np.add_at(
                                    buffer.contributions,
                                    (buffer.INLET, state_slice), value)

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
        """
        Remove every outlet transfer's material from the balance.

        Parameters
        ----------
        buffer : MaterialContributionBuffer
            Material rates being assembled; the draws go into its outlet
            row, negative, and each transfer into ``aux[OUTLET]`` for the
            energy balance and the positivity limiter.
        time : float
            Simulation time [s], unused here.
        completed_state : dict
            Solver and derived states keyed by ``StateKey``.
        resolved_outlets : StreamConditions
            Outlet connections, each with its per-phase transfers:
            ``species_flow`` in the vessel's basis per second (species
            masses [kg/s] on the default ``'mass_j'`` basis) and
            ``vol_flow`` [m**3/s]. Each transfer's ``material_writes``
            receives the ``(state_slice, rate)`` its phase's mechanisms
            draw, so that the limiter can scale them.
        """

        for resolved_connection in resolved_outlets:
            for transfer in resolved_connection:

                material_slice = self._material_slice_by_phase.get(
                    transfer.mapping.sink_phaseref
                )
                if material_slice is not None:
                    buffer.contributions = np.add_at(
                        buffer.contributions, (buffer.OUTLET, material_slice),
                        -transfer.species_flow)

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
                            buffer.contributions = np.add_at(
                                buffer.contributions,
                                (buffer.OUTLET, state_slice), -value)

                            transfer.material_writes.append(
                                (state_slice, value)
                            )

                buffer.aux[
                    buffer.OUTLET
                ].append(transfer)

    
    def add_intraphase_terms(self,
            buffer:MaterialContributionBuffer,
            time,
            completed_state
        ):
        """
        Add every intraphase process's rates to the balance.

        Parameters
        ----------
        buffer : MaterialContributionBuffer
            Material rates being assembled; each process's rates go into
            its intraphase row, in each state's units per second (species
            masses [kg/s] for a reaction on the default ``'mass_j'``
            basis), and its ``aux`` payload into ``aux[INTRAPHASE]`` for
            the energy balance.
        time : float
            Simulation time [s].
        completed_state : dict
            Solver and derived states keyed by ``StateKey``.
        """
        for process in self.intraphase_processes:
            phase = self.phase_states.get_phase(process.phaseref)

            intraphase_result = process.mechanism.get_solver_state_rates(
                process=process,
                phase=phase,
                time=time,
                completed_state=completed_state
            )

            for state_key,rate in intraphase_result.state_rates.items():
                state_slice = self.solver_state_collection.material_slices.get(state_key)
                if state_slice is not None:
                    buffer.contributions = np.add_at(
                        buffer.contributions,
                        (buffer.INTRAPHASE, state_slice), rate)

            buffer.aux[buffer.INTRAPHASE].append(intraphase_result.aux)

    def add_crossphase_terms(
            self,
            buffer:MaterialContributionBuffer,
            time:float,
            completed_state:dict[StateKey]
        ):
        """Add every active phase connection's transfer to the balance.

        Parameters
        ----------
        buffer : MaterialContributionBuffer
            Material rates being assembled; the transfers go into its
            cross-phase bucket, and the volume they create or consume into
            ``transfer_vol_rate`` [m**3/s] for ``add_dilution_terms``.
        time : float
            Simulation time [s].
        completed_state : dict
            Solver and derived states keyed by ``StateKey``.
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
                    buffer.contributions = np.add_at(
                        buffer.contributions,
                        (buffer.CROSSPHASE, material_slice), rate)

                    material_writes.append((material_slice, rate))

            crossphase_result.aux["material_writes"] = material_writes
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
        
        for crossphase in aux:
            connection = crossphase['connection']
            contributions['crossphase'] += connection.mechanism.get_heat_generation(aux=crossphase,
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

        Notes
        -----
        The utility's inlet temperature is the controller's when it sets one
        in the operating conditions of this evaluation, which
        ``material_balances`` records in ``_last_evaluation`` before the
        energy balance runs (``_get_utility_inputs``).

        Also sets the utility's outlet temperature ``temp_out`` [K] when the
        utility flows. Nothing in the balances reads it. A traced flow
        cannot be compared with zero, so a trace leaves ``temp_out`` alone.
        """
        if not self.has_utility_balance:
            return

        point = self._last_evaluation
        operating_conditions = (None if point is None
                                else point["operating_conditions"])

        temp = self.get_heat_transfer_temperature()  # [K]
        temp_ht, mass_flow_ht = self._get_utility_inputs(
            time, operating_conditions)  # [K], [kg/s]

        qdot = self.get_heat_transfer_rate(temp, temp_ht)  # [W]

        if (not np.is_traced(mass_flow_ht) and mass_flow_ht > 0
                and getattr(self.Utility, "cp", 0.0) > 0):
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

        Notes
        -----
        ``outlet_conditions``, behind ``Outlet``, holds the final outlets as
        ``discharged_outlets`` reports them, after the positivity limiter.
        ``Utility.temp_out`` [K] follows the utility's inlet temperature at
        the end, the controller's when it sets one in the operating
        conditions (``_get_utility_inputs``).
        """
        completed_state = self.complete_state(completed_state,time[-1])
        # The final condition is one point in time, as the line above
        # already assumes. Passing the whole array made the controller and
        # the inlet trajectory return arrays where scalars belong.
        resolved_inlets,operating_conditions = self.get_operating_conditions(time[-1],completed_state)
        resolved_outlets = self.discharged_outlets(
            time[-1], completed_state, resolved_inlets, operating_conditions)

        # The resolved streams live in a workspace that later evaluations
        # overwrite, so the reported final condition takes its own copy.
        self.outlet_conditions = copy.deepcopy(resolved_outlets)

        if self.Utility is not None:
            temp_final = completed_state.get(
                StateKey("global_temp"),
                self.get_heat_transfer_temperature(),
            )  # [K]
            temp_ht, mass_flow_ht = self._get_utility_inputs(
                time[-1], operating_conditions)  # [K], [kg/s]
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
        """
        Store a finished solve as the vessel's result, then review it.

        Parameters
        ----------
        time : array-like
            Accepted output times [s], shape ``(num_times,)``.
        solver_states : numpy.ndarray
            Solver states at those times as the integrator returns them,
            shape ``(num_times, num_solver_states)``.

        Returns
        -------
        DynamicResult
            The result, also stored as ``self.result``.

        Notes
        -----
        The output states are replayed (``find_output_states_from_replay``),
        the phases and the final outlets set to the last point
        (``update_final_state``, ``update_final_conditions``), and the
        result built (``build_dynamic_result``). ``review_results`` is then
        handed the stored result.

        The record of the last right-hand-side evaluation is cleared, so
        ``outlet_values`` refuses to answer until the vessel is evaluated
        again: the record holds views of the vector the integrator handed
        that evaluation, memory the integrator may since have reused, and
        the final conditions have moved the phases past that point.
        """

        solver_history = self.build_solver_history(time,solver_states)
        output_history = self.find_output_states_from_replay(time,solver_history)

        completed_state = self.update_final_state(solver_history)
        self.update_final_conditions(completed_state,time,solver_history,output_history)
        self.result = self.build_dynamic_result(time,
                    solver_history,
                    output_history)
        self.review_results(self.result)

        # Stale, and possibly aliased to reused solver memory: see Notes.
        self._last_evaluation = None

        return self.result

    def retrieve_sensitivities(self, time, solver_states, sensitivities,
                               parameters, output_tangents=None):
        """
        Add a solve's sensitivities to its result.

        Parameters
        ----------
        time : array-like
            Output times [s], shape ``(num_times,)``.
        solver_states : array-like
            Solver states at those times, shape ``(num_times,
            num_solver_states)``, each in its own units.
        sensitivities : array-like
            d(solver state)/d(free parameter) from the integrator, shape
            ``(num_times, num_solver_states, num_free)``, each in its
            state's units per unit of its parameter.
        parameters : PharmaPy.Parameters.Parameters
            The declaration the sensitivities were taken for.
        output_tangents : callable, optional
            ``output_tangents(time, solver_states, sensitivities, values)``,
            with ``values`` the declared parameters' full vector, returns
            ``{StateKey: array of shape (num_times, *shape, num_free)}``:
            how each output state h moves, dh/dy S + dh/dp. By default
            central differences on a copy of the unit
            (``output_tangents_by_differences``).

        Returns
        -------
        dict
            ``{field: array}``, also stored as ``result.sensitivities``.

        Notes
        -----
        ``result.sensitivities[field]`` is d(result.field)/d(free parameter)
        along the solve, shaped like the field with one more axis for the
        parameters: ``(num_times, num_free)`` for a scalar field,
        ``(num_times, dim, num_free)`` for a vector one, in the field's
        units per unit of each parameter. Fields are every solver state and
        every output state the tangents give, named as in the result.
        ``result.param_names`` names the parameters, in the order of
        ``parameters.free_names``.
        """
        time = np.asarray(time, dtype=float).reshape(-1)  # [s]
        solver_states = np.asarray(solver_states, dtype=float).reshape(
            time.size, -1)
        sensitivities = np.asarray(sensitivities, dtype=float).reshape(
            time.size, solver_states.shape[1], -1)

        collection = self.solver_state_collection
        fields = {}

        for key, state_slice, state in zip(collection.keys,
                                           collection.slices.values(),
                                           collection.state_values):
            values = sensitivities[:, state_slice, :]

            if state.dim == 1:
                values = values[:, 0, :]

            fields[collection.format_key(key)] = values

        if output_tangents is None:
            output_tangents = self.output_tangents_by_differences(parameters)

        outputs = output_tangents(time, solver_states, sensitivities,
                                  parameters.values())

        for key, values in outputs.items():
            fields[self.output_state_collection.format_key(key)] = values

        self.result.sensitivities = fields
        self.result.param_names = parameters.free_names

        return fields

    def output_tangents_by_differences(self, parameters):
        """
        Return how the output states move along sensitivity directions.

        Parameters
        ----------
        parameters : PharmaPy.Parameters.Parameters
            The declaration the sensitivities were taken for.

        Returns
        -------
        callable
            ``tangents(time, solver_states, sensitivities, values)`` as
            ``retrieve_sensitivities`` takes it, by central differences on a
            copy of the unit.

        Notes
        -----
        Along column k of the sensitivities the solver states move by
        ``S[:, k]`` for a unit change of free parameter k, so one central
        difference with the states and that parameter stepped together
        gives dh/dy S_k + dh/dp_k. The step is 1e-6 of the parameter, or of
        1e-3 in its units where it is smaller: about the cube root of
        machine epsilon, which balances the truncation and the rounding
        error of a central difference. For ``AssimuloBackend``, whose
        sensitivities are themselves difference quotients;
        ``JaxAssimuloBackend`` gives these exactly.
        """
        memo = {}
        pseudo = self.create_pseudo(memo)
        bound = parameters.bind(memo)
        unpack = pseudo.solver_state_collection.unpack
        free = parameters.free_index

        def evaluate(time, states, values):
            """Return the copy's output states at one point."""
            bound.assign(values)
            pseudo.invalidate_inlet_cache()
            return pseudo.output_states_at(time, unpack(states))

        def tangents_at(time, states, sens, values):
            """Return the output states' tangents at one point."""
            columns = {}

            for column, index in enumerate(free):
                step = 1e-6 * max(abs(values[index]), 1e-3)

                up = np.array(values, dtype=float)
                down = np.array(values, dtype=float)
                up[index] += step
                down[index] -= step

                high = evaluate(time, states + step * sens[:, column], up)
                low = evaluate(time, states - step * sens[:, column], down)

                for key in high:
                    columns.setdefault(key, []).append(
                        (np.asarray(high[key], dtype=float)
                         - np.asarray(low[key], dtype=float)) / (2 * step))

            return {key: np.stack(parts, axis=-1)
                    for key, parts in columns.items()}

        def tangents(time, solver_states, sensitivities, values):
            """Return the output states' tangents along a solve."""
            rows = [tangents_at(when, states, sens, values)
                    for when, states, sens in zip(time, solver_states,
                                                  sensitivities)]

            return {key: np.stack([row[key] for row in rows])
                    for key in rows[0]}

        return tangents

    def review_results(self, result):
        """
        Review a finished result; a plain vessel has nothing to check.

        Parameters
        ----------
        result : DynamicResult
            A result as ``build_dynamic_result`` makes it, holding each
            solver and output state under its formatted name and the times
            [s] under ``time``.

        Notes
        -----
        ``retrieve_results`` calls this last, once ``result`` is stored as
        ``self.result``. A subclass that checks a solution after the fact
        overrides it, as the crystallizers do to let their intraphase
        processes review the trajectory, and may warn from it. A coupled
        solve that integrates several vessels as one system builds each
        vessel's result itself, without ``retrieve_results``, and calls this
        on it, so that no review is skipped.
        """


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
    def create_pseudo(self, memo=None):
        """
        Create an independent vessel for replaying an accepted solver
        trajectory.

        The pseudo vessel contains the model structure, phases, mechanisms,
        connections, and controller, but does not contain the integrator or
        other runtime solver objects.

        Parameters
        ----------
        memo : dict, optional
            ``copy.deepcopy`` memo to share with the pseudos of other
            vessels. None, the default, starts a fresh one. An object
            already registered under ``id(self)`` becomes the pseudo and is
            filled in, rather than replaced.

        Returns
        -------
        MultiPhaseVessel
            A reset copy of this vessel, of the same type, with no
            integrator, no outlets from a previous evaluation and no last
            evaluated point.

        Notes
        -----
        A coupled solve that integrates several vessels as one system
        replays them together. It registers an empty pseudo for every vessel
        in one memo, ``object.__new__(type(vessel))`` under ``id(vessel)``,
        before copying any of them. A reference from one vessel to another,
        such as a feed served from another vessel's outlet or a controller
        that watches another vessel, is then copied pointing at that
        vessel's pseudo, which the joint replay keeps at the right state,
        instead of at a frozen copy of the real vessel taken at the end of
        the run. An object the vessels share, such as a stream, is copied
        once for all of them.
        """

        if memo is None:
            memo = {}

        pseudo = memo.get(id(self))

        if pseudo is None:
            pseudo = object.__new__(type(self))

            # Make self-references inside copied objects resolve to the
            # pseudo rather than accidentally retaining a reference to the
            # real vessel.
            memo[id(self)] = pseudo

        # Objects that are either non-copyable or represent runtime state
        # that should not be carried into replay.
        excluded = {
            "integrator",
            "result",
            "derivatives",
            "elapsed_time",
            "outlet_conditions",
            "_last_resolved_outlets",
            "_last_evaluation",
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
        pseudo._last_resolved_outlets = None

        # The phase lookup is keyed on id(phase), and those integer keys
        # survive the copy while the phases themselves are new objects, so
        # it has to be rebuilt against the pseudo's own phases. The replay
        # evaluates the material balances to report the discharged outlets,
        # and a cross-phase mechanism looks its phases up there.
        if pseudo.phase_states._compiled:
            pseudo.phase_states.compile(pseudo.Phases)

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
        time : ndarray
            Accepted output times [s].
        solver_history : dict
            Solver state trajectories keyed by ``StateKey``, one entry per
            time in ``time``.

        Returns
        -------
        dict
            Dictionary keyed by StateKey containing the reconstructed output
            histories.

        Notes
        -----
        Every point, in order, is one call of ``output_states_at`` on a
        single pseudo from ``create_pseudo``. Its outlets are evaluated with
        ``discharged_outlets``, so the outlet outputs, ``outlet_vol_flow``
        among them, are what the right-hand side discharged after the
        positivity limiter.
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
            solver_state = {
                key: value[i]
                for key, value in solver_history.items()
                if key != "time"
            }

            outputs = pseudo.output_states_at(t, solver_state)

            for key, value in outputs.items():
                output_history[key].append(value)

        # Convert lists to arrays
        for key in output_history:

            output_history[key] = np.asarray(
                output_history[key]
            )

        return output_history

    def output_states_at(self, time, solver_state):
        """
        Return every output state at one accepted point.

        Parameters
        ----------
        time : float
            Time of the point [s].
        solver_state : dict
            Solver states at ``time``, keyed by ``StateKey``, each in its
            own state's units.

        Returns
        -------
        dict
            ``{StateKey: value}`` for every state of
            ``output_state_collection``, in its order, each in the units its
            ``StateVariable`` declares.

        Notes
        -----
        One step of ``find_output_states_from_replay``, kept separate so
        that a coupled solve that integrates several vessels as one system
        replays each of them with exactly these steps rather than a copy of
        them. The outlets are evaluated with ``discharged_outlets``, so the
        outlet outputs are what the right-hand side discharged after the
        positivity limiter.

        It moves this vessel to the point: its phases, its controller's
        observations and its stream workspaces. Call it on a pseudo from
        ``create_pseudo``, not on a vessel whose state still matters.
        """

        # -----------------------------
        # Reconstruct controller states
        # -----------------------------
        completed_state = self.complete_state(
            solver_state,
            time,
        )

        # -----------------------------
        # Update vessel phases
        # -----------------------------
        self.update_phases_from_state(completed_state)

        # -----------------------------
        # Reconstruct operating conditions
        # -----------------------------
        resolved_inlets, operating_conditions = (
            self.get_operating_conditions(time, completed_state))

        resolved_outlets = self.discharged_outlets(
            time,
            completed_state,
            resolved_inlets,
            operating_conditions,
        )

        # -----------------------------
        # Evaluate output variables
        # -----------------------------
        return {
            key: state.compute_value(
                state_var=state,
                time=time,
                completed_state=completed_state,
                context=self,
                resolved_inlets=resolved_inlets,
                resolved_outlets=resolved_outlets,
                operating_conditions=operating_conditions,
            )
            for key, state in self.output_state_collection.states.items()
        }

    def discharged_outlets(self, time, completed_state, resolved_inlets,
                           operating_conditions):
        """
        Return the outlets as the right-hand side discharged them.

        Resolving the outlets is not enough: ``unit_model`` then lets the
        positivity limiter throttle them, and what leaves is the throttled
        flow. This runs the same steps, through ``limit_material_rates``, so
        the results replay and the final conditions cannot disagree with the
        material balance that was integrated.

        Parameters
        ----------
        time : float
            Time [s].
        completed_state : dict
            Solver and derived states keyed by ``StateKey``, with the vessel
            phases already updated to them.
        resolved_inlets : StreamConditions
            Inlet streams at ``time``.
        operating_conditions : dict
            Operating conditions keyed by ``OperatingKey``.

        Returns
        -------
        StreamConditions
            The outlet streams after the limiter. They live in the vessel's
            outlet workspace, which the next evaluation overwrites, so a
            caller that keeps them takes a copy.

        Notes
        -----
        The limiter looks ``positivity_horizon`` [s] ahead, as ``unit_model``
        does by default. While it is engaged, as during the nucleation
        start-up of a continuous crystallizer, the discharged flow is below
        what the level controller asks for.
        """

        self.limit_material_rates(
            time,
            completed_state,
            resolved_inlets,
            operating_conditions,
            limiter_dt=self.positivity_horizon,
        )

        return self._last_resolved_outlets
