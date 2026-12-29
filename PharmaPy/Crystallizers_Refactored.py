from __future__ import annotations
from PharmaPy.MultiPhaseVessel import MultiPhaseVessel
from PharmaPy.Mechanisms import *
from PharmaPy.DataClasses import *
from PharmaPy.Errors import PharmaPySpecificationError
from PharmaPy.ProcessControl_Refactored import DefaultContinuousVesselVolume

class _BaseCrystallizer(MultiPhaseVessel):

    # The population is a number density per m3 of slurry, so a feed that
    # grows the volume (a semibatch crystallizer) must dilute it.
    dilutes_intensive_states = True

    # Step cap asked of the integrator, unless the caller sets maxh. Interim:
    # right after nucleation onset the population sits below the solver
    # tolerance and the crystal count can follow the step pattern, so no cap
    # is safe in general. On the case-study units 10 s was right on every
    # case and the 1 s backend default was 4.5 % off on the moment form
    # (team-update rerun, 14 Oct 2026). To revisit once onset is well posed.
    NUCLEATION_STEP_CAP = 10.0  # [s]

    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        
    @property
    def CrystKinetics(self):
        raise AttributeError(
            "CrystKinetics is a convenience initializer only. Modify self.phase_connections directly instead."
            "Use phase_connections[ind].kinetics if the kinetics are desired."
        )

    @CrystKinetics.setter
    def CrystKinetics(self, instance: pk.CrystKinetics|list):
        ''' CrystKinetics is only a convenience initializer ONLY that assumes transfer between liquid1 and solid1 for each Crystkinetic in the list
            and that those connections are always active. It also assumes that target_comp is the only species moving for that index
            THIS CANNOT BE SET BEFORE PHASES
        If any more complex behavior is needed, or if phases need to be set after this, the user should set phase_connections directly using a list of PhaseConnection objects'''
        assert self._Phases is not None, 'Phases must be set before using the crystkinetics convenienve API. Otherwise, you must set phase_connections directly'
        if not isinstance(instance,list) and not isinstance(instance,pk.CrystKinetics):
            raise TypeError("CrystKinetics must be set by either a CrystKinetics object or a list of CrystKinetics objects")
        
        if not isinstance(instance,list):
            instance = [instance]
        self._CrystKinetics = instance
        self._create_default_phase_connections()
        self.nomenclature(overwrite=True)
        self._post_CrystKinetics_setter()
    def _create_default_phase_connections(self):
        """Wire the first liquid and solid phases from ``CrystKinetics``.

        Builds a crystallization connection (liquid to solid) when growth or
        nucleation is supported and a dissolution connection (solid to
        liquid) when dissolution is, and registers the population balance's
        ``kernel_sources``, if it has any, as an intraphase process of the
        solid. Each kinetics' target species makes up 100 % of the crystals.

        Raises
        ------
        RuntimeError
            If ``phase_connections`` are already set.
        IndexError
            If the vessel has no solid phase.
        AttributeError
            If the solid carries no population balance, or no kinetics can
            be attached to it.
        """

        if len(self.phase_connections)>0:
            raise RuntimeError(
                "phase_connections already defined. "
                "Cannot use CrystKinetics convenience API."
            )
        connections = []
        
        for i,ck in enumerate(self._CrystKinetics):
            solidphase_ref = PhaseRef('solid',0)
            try:
                solidphase=self.Phases.get_phase_from_ref(solidphase_ref)
            except IndexError:
                raise IndexError("The solid phase cannot be found, did you initialize the vessel with a solid phase?")
            # Matched on the base class, not OneDFVMMechanism: a
            # crystallizer discretised by moments carries a
            # MomentsPopulationBalance, and hardcoding the FVM class
            # silently returned None, so the moments form could not be
            # constructed at all.
            pbm = solidphase.get_mechanism(PopulationBalanceMechanism)

            if pbm is None:
                raise AttributeError(
                    'The solid phase carries no population balance mechanism. '
                    'Attach a OneDFVMMechanism or a MomentsPopulationBalance '
                    'to it before setting CrystKinetics.')
            pbm.liquid_phase_ref = PhaseRef("liquid",0)
            # The population is a number density per m3 of SLURRY, so the
            # mechanism needs the liquid to convert it into an inventory.
            self._bind_population_balance_liquid()
            pbm.owning_phase_ref = solidphase_ref
            weights = pbm.fraction
            if getattr(ck, "target_idx", None) is None and pbm.target_ind:
                ck.target_idx = pbm.target_ind[0]
            if pbm._mechanism_kinetics is None:
                try:
                    pbm.mechanism_kinetics = ck
                except AttributeError:
                    raise AttributeError("Your solid phase does not have kinetics in its mechanism. The solidphase you assign to the vessel must have a mechanism with kinetics or crystallization cannot occur")
            reversible = ReversibleTransferMechanism(source_mechanism=pbm)
            
            if ck.supports(['growth','nucl_prim','nucl_sec']):
                # liquid to solid because crystallization is valid
                connection = PhaseConnection(source_phaseref=PhaseRef("liquid",0),
                                             sink_phaseref=solidphase_ref,
                                             kinetics=ck,
                                             species_weights=weights,
                                             active_condition=lambda source,sink:True,
                                             mechanism=reversible.forward
                                             )
                connections.append(connection)
            if ck.supports('dissolution'):
                #solid to liquid because dissolution
                connection = PhaseConnection(source_phaseref=PhaseRef("solid",0),
                                             sink_phaseref=PhaseRef('liquid',0),
                                             kinetics=ck,
                                             species_weights=weights,
                                             active_condition=lambda source,sink:True,
                                             mechanism=reversible.reverse

                                             )
                connections.append(connection)
            # Agglomeration acts within the solid whatever the liquid does,
            # so it runs as an intraphase process, not on a connection.
            kernel_sources = getattr(pbm, 'kernel_sources', None)
            if kernel_sources is not None and not any(
                    process.mechanism is kernel_sources
                    for process in self.intraphase_processes):
                self.intraphase_processes = list(self.intraphase_processes) + [
                    IntraPhaseProcess(phaseref=solidphase_ref,
                                      mechanism=kernel_sources)]
        self.phase_connections = connections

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
                if phasestatevar.state.name==self.basis and phasestatevar.phaseref == PhaseRef("liquid",0):
                    phasestatevar.state.update_variable('state_type','diff')
    def _post_CrystKinetics_setter(self):
        "Place holder in case future children need special behavior"
        pass
    def configure_solver(self):
        """Ask the integrator for a dense direct linear solver.

        Notes
        -----
        Before nucleation the state does not change, so CVode lengthens its
        step and can cross nucleation onset in one long step. With a 60 s
        step cap, the unpreconditioned Krylov (SPGMR) solver requested
        before then missed the final crystal count by more than 2 % on 12 of
        33 case-study feeds (0.04 to 0.20 mol/L of C), by up to 106 %, and a
        100 times tighter relative tolerance did not help. The dense solve
        missed 2 of the 33, by at most 5 %. With a 10 s cap both came within
        1 % of SciPy LSODA on every feed, so the step is the root cause and
        dense is the more forgiving choice, not a cure. Each dense Jacobian
        costs one right-hand side evaluation per state. At the 35 size
        classes used here that keeps the dense solve about as cheap as
        Krylov, but at 800 classes the Jacobians make up 96 % of the
        right-hand side evaluations and a batch takes minutes. Asking
        the backend rather than its solver keeps this independent of the
        integrator; one with no such choice ignores the request.

        It also asks for a ``NUCLEATION_STEP_CAP`` step cap, which CVode
        applies unless the caller's options set ``maxh``; the SciPy backend
        keeps its own.
        """
        self.integrator.set_linear_solver("dense")
        self.integrator.request_max_step(self.NUCLEATION_STEP_CAP)

    def review_results(self, result):
        """Let the intraphase processes review the solved trajectory.

        Parameters
        ----------
        result : DynamicResult
            A finished result of this vessel, as ``build_dynamic_result``
            makes it.

        Warns
        -----
        RuntimeWarning
            From a process mechanism's ``review_solution``, such as
            ``FVMKernelSources.review_solution`` when agglomerates crowd the
            last size class.

        Notes
        -----
        ``MultiPhaseVessel.retrieve_results`` calls this on the result it
        stores, and so does a coupled solve that assembles the result
        itself, so both get the same review. Each reviewing mechanism is
        handed the solver history ``_solver_history_of`` reads back from
        ``result``.
        """
        super().review_results(result)

        for process in self.intraphase_processes:
            review = getattr(process.mechanism, 'review_solution', None)
            if review is not None:
                review(process, self._solver_history_of(result))

    def _solver_history_of(self, result):
        """Return the solver states a result holds, keyed by ``StateKey``.

        Parameters
        ----------
        result : DynamicResult
            A finished result of this vessel.

        Returns
        -------
        dict
            ``{StateKey: numpy.ndarray}`` for every solver state, each of
            shape ``(num_times,)`` or ``(num_times, dim)`` in its own
            units, and the times [s] under ``'time'``: the layout of
            ``build_solver_history``.

        Notes
        -----
        ``build_dynamic_result`` stores the arrays of the solver history
        under their formatted names, so these are the very arrays the
        result was built from.
        """
        collection = self.solver_state_collection

        history = {key: getattr(result, collection.format_key(key))
                   for key in collection.keys}
        history['time'] = result.time

        return history

    def _merge_by_family(self, arrivals):
        """Merge a transfer, refusing crystals a mechanism cannot be charged with.

        Parameters
        ----------
        arrivals : list of BasePhase
            Phases handed over by an upstream unit.

        Returns
        -------
        list of BasePhase
            The configured phases with the arrivals substituted by family.

        Raises
        ------
        PharmaPySpecificationError
            If a phase arrives for a configured phase of the same family, one
            of whose mechanisms sets ``refuses_crystal_charge``, as
            ``QMOMPopulationBalance`` does. It would replace that phase while
            the phase connections stay on the mechanism it held, which fails
            at the first evaluation with an obscure message.

        Notes
        -----
        The mechanism is asked, as ``Connection._refuse_legacy_crystals``
        asks for ``refuses_legacy_crystals``, so this class does not need to
        know which population balances exist.
        """
        for phase in self._Phases.Phases:
            if not any(arriving.phase_family == phase.phase_family
                       for arriving in arrivals):
                continue

            for mechanism in getattr(phase, 'mechanisms', ()) or ():

                if getattr(mechanism, 'refuses_crystal_charge', False):
                    raise PharmaPySpecificationError(
                        f'{type(self).__name__} carries its crystals with '
                        f'{type(mechanism).__name__} and cannot take a charge '
                        'of crystals. Hand over the liquid only, or feed the '
                        'crystals through the Inlet of a semibatch or '
                        'continuous unit.')

        return super()._merge_by_family(arrivals)

    def _post_set_phases(self):
        """Re-bind the population balance after the phases are replaced.

        Re-setting Phases after CrystKinetics, which is what SimulationExec
        does when it hands the upstream liquid to a batch or semibatch
        crystallizer, replaces the liquid object. The population balance
        must follow it, or its slurry volume, crystal mass and outlet split
        keep coming from the discarded placeholder.
        """
        super()._post_set_phases()
        self._bind_population_balance_liquid()

    def _bind_population_balance_liquid(self):
        """Point the solid's population balance at the vessel's live liquid.

        Notes
        -----
        Does nothing before the phases are set, when the vessel has no
        solid or no population balance, or until CrystKinetics has given
        the mechanism its ``liquid_phase_ref``. A crystallizer cannot be
        left holding a solid without its liquid: assigning such phases
        already fails before this runs.
        """
        try:
            solid = self.Phases.get_phase_from_ref(PhaseRef('solid', 0))
        except (IndexError, AttributeError):
            return

        pbm = solid.get_mechanism(PopulationBalanceMechanism)
        liquid_ref = getattr(pbm, 'liquid_phase_ref', None)

        if liquid_ref is None:
            return

        try:
            pbm.liquid_phase = self.Phases.get_phase_from_ref(liquid_ref)
        except (IndexError, AttributeError):
            return




class BatchCrystallizer(_BaseCrystallizer):

    oper_mode = "Batch"

    def __init__(self, **kwargs):
        super().__init__(**kwargs)



class SemiBatchCrystallizer(_BaseCrystallizer):

    oper_mode = "Semibatch"

    def __init__(self, **kwargs):
        super().__init__(**kwargs)



class ContinuousCrystallizer(_BaseCrystallizer):

    oper_mode = "Continuous"

    def __init__(
        self,
        controller=None,
        **kwargs
    ):

        # Constructed per instance; a default argument would be shared by
        # every ContinuousCrystallizer in the session.
        if controller is None:
            controller = DefaultContinuousVesselVolume()

        super().__init__(
            controller=controller,
            **kwargs
        )


    def configure_default_connections(self):

        if len(self.outlet_connections)>0:
            return


        stream = self.Phases.to_stream()

        mappings=[]

        counts={}

        for phase in self.Phases:

            phase_type = phase.phase_family.lower()

            idx = counts.get(
                phase_type,
                0
            )

            counts[phase_type]=idx+1


            ref = PhaseRef(
                phase_type,
                idx
            )

            mappings.append(
                PhaseMapping(
                    source_phaseref=ref,
                    sink_phaseref=ref
                )
            )


        self.outlet_connections=[
            StreamConnection(
                stream=stream,
                phase_mappings=mappings
            )
        ]
