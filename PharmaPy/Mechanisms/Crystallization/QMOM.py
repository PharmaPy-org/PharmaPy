"""The quadrature method of moments (QMOM) and its kernel terms.
"""
from __future__ import annotations
import warnings
from PharmaPy import xp as np
from PharmaPy.DataClasses import StateVariable, StateKey, TransferResult
from PharmaPy.Errors import PharmaPyNonImplementedError, PharmaPyValueError
from PharmaPy.MomentInversion import invert_moments
from PharmaPy.Mechanisms.Base import _user_stacklevel
from PharmaPy.Mechanisms.Crystallization.PopulationBalance import (
    growth_size_factor)
from PharmaPy.Mechanisms.Crystallization.Kernels import KernelSources
from PharmaPy.Mechanisms.Crystallization.Moments import (
    MomentsPopulationBalance)


class QMOMPopulationBalance(MomentsPopulationBalance):
    """Quadrature method of moments (QMOM), for size-dependent growth.

    Carries the same state as ``MomentsPopulationBalance``, the moments
    mu_0..mu_{2N-1} per m**3 of slurry [um**k/m3], with the same feed,
    outlet, dilution and legacy handling. Where the moment form needs a
    size-independent growth rate, QMOM evaluates the growth integrals with
    an N-node Gauss quadrature recovered from the moments at every
    right-hand side (McGraw, 1997, Aerosol Sci. Technol. 27:255-265):

        integral of L**k G(L) n(L) dL = G0 sum_i w_i L_i**k (1 + beta L_i)**alpha

    with the size factor of ``OneDFVMMechanism`` (``growth_size_factor``).
    The rule integrates polynomials of degree below 2N exactly, so linear
    growth (alpha = 1) is exact; other alpha are approximated, the more
    closely the more nodes. Growth without a size factor uses the moments
    themselves and reduces exactly to ``MomentsPopulationBalance``.

    The moment form's assumptions remain: dissolution is size independent
    with no disappearance of crystals at L = 0, and nuclei are born at size
    ``rad``. Agglomeration and breakage, when given their kernels, conserve
    crystal volume; their terms come from ``QMOMKernelSources``.

    A solve also reports ``quadrature_nodes`` [um] and ``quadrature_weights``
    [#/m3 slurry], shape ``(N,)`` per time, NaN where the moments hold fewer
    than N nodes, and the mean sizes ``L32`` = mu_3/mu_2 and, with N >= 3,
    ``L43`` = mu_4/mu_3 [um], NaN without crystals.
    """

    # Crystals from a pre-refactor unit would arrive as a plain moment form or
    # a distribution, without this vessel's model; Connection refuses them.
    refuses_legacy_crystals = True

    # A charge of crystals would replace the solid while the phase connections
    # stay on this mechanism (#559); the crystallizer refuses it.
    refuses_crystal_charge = True

    # Its population has not been tested over a ConcurrentVessel link, so
    # ConcurrentVessel refuses a link that would carry it in or out.
    refuses_linked_crystals = True

    def __init__(
        self,
        owning_phase,
        target_components,
        solvent_name,
        moments_init,
        kinetics=None,
        density=None,
        kv=1,
        rad=0.0,
        scale=None,
        moments_state_name='mu_n',
        abs_tol=None,
        agglomeration=None,
        breakage=None,
        fragments=None,
    ):
        """Population balance carried as 2N moments, closed by quadrature.

        Parameters
        ----------
        owning_phase : BasePhase
            Solid phase whose crystals the moments describe.
        target_components : str or list of str
            Species that crystallize.
        solvent_name : str
            Name of the solvent species.
        moments_init : array-like
            Initial moments mu_0..mu_{2N-1} [um**k/m3 slurry], shape
            ``(2N,)`` with N >= 2 quadrature nodes.
        kinetics : CrystKinetics, optional
            Crystallization kinetics, usually set later through the vessel's
            ``CrystKinetics`` property. Growth may be size dependent.
        density : float, optional
            Crystal density [kg/m3]. None uses the owning phase's density.
        kv : float, optional
            Volume shape factor [-]. Defaults to 1.
        rad : float, optional
            Nucleus size [um]. Defaults to 0.
        scale : float, optional
            Deprecated and ignored; see ``_reject_scale``.
        moments_state_name : str, optional
            Name of the moments state. Defaults to ``'mu_n'``.
        abs_tol : float or array-like, optional
            Absolute integration tolerance per moment [um**k/m3 slurry]. None,
            the default, keeps the integrator's own tolerance.
        agglomeration : callable, optional
            Agglomeration kernel ``beta(L_i, L_j, conditions)`` [m**3/s], as
            in ``PharmaPy.CrystallizationKernels``. None, the default, means
            no agglomeration.
        breakage : callable, optional
            Selection function ``a(L, conditions)`` [1/s], the frequency at
            which a crystal of size L breaks. None, the default, means no
            breakage. Given with ``fragments``.
        fragments : object, optional
            Fragment distribution whose ``moments(parent_sizes, orders)``
            gives the moments [um**k] of the fragments of one parent, as in
            ``PharmaPy.CrystallizationKernels``. Given with ``breakage``.

        Raises
        ------
        PharmaPyValueError
            If ``moments_init`` does not hold an even number of moments, at
            least four: N nodes take 2N moments, and the crystal mass needs
            mu_3. If only one of ``breakage`` and ``fragments`` is given. If
            a kernel or selection function is infinite at zero size (its
            ``needs_finite_nuclei`` is true) and ``rad`` is not positive.
        PharmaPyTypeError
            If ``agglomeration`` or ``breakage`` is neither None nor
            callable, or ``fragments`` has no ``moments`` method.

        Warns
        -----
        RuntimeWarning
            As ``MomentsPopulationBalance``, if ``kinetics`` can make the
            crystal count follow the integrator's step pattern (#529). Also
            if ``breakage`` has a ``minimum_size``; see
            ``_warn_if_breakage_follows_steps`` (#564).
        """
        num_mom = np.size(moments_init)

        if num_mom < 4 or num_mom % 2:
            raise PharmaPyValueError(
                'QMOMPopulationBalance needs an even number of moments, at '
                'least four (N >= 2 nodes take mu_0..mu_{2N-1}), got %d.'
                % num_mom)

        QMOMKernelSources.check_arguments(agglomeration, breakage, fragments, rad)

        super().__init__(
            owning_phase=owning_phase,
            target_components=target_components,
            solvent_name=solvent_name,
            moments_init=moments_init,
            kinetics=kinetics,
            density=density,
            kv=kv,
            rad=rad,
            scale=scale,
            moments_state_name=moments_state_name,
            abs_tol=abs_tol,
        )

        self.kernel_sources = (
            QMOMKernelSources(self, agglomeration, breakage, fragments)
            if agglomeration is not None or breakage is not None else None)
        self._warn_if_breakage_follows_steps(breakage)

        num_nodes = self.num_mom // 2
        node_index = list(range(num_nodes))
        self.output_states = list(self.output_states) + [
            StateVariable(name='quadrature_nodes', dim=num_nodes, index=node_index,
                          units='um', state_type='post',
                          compute_value=self.compute_nodes_output),
            StateVariable(name='quadrature_weights', dim=num_nodes, index=node_index,
                          units='#/m**3', state_type='post',
                          compute_value=self.compute_weights_output),
            StateVariable(name='L32', dim=1, units='um', state_type='post',
                          compute_value=self.compute_l32_output),
        ]
        # mu_4 is carried from three nodes on.
        if self.num_mom > 4:
            self.output_states.append(
                StateVariable(name='L43', dim=1, units='um', state_type='post',
                              compute_value=self.compute_l43_output))

    def uncompiled_outputs_reason(self):
        """
        Return why a traced backend cannot compile this mechanism's outputs.

        Returns
        -------
        str
            The moment inversion behind the quadrature outputs is not traced
            yet (issue 603), so the output states get no sensitivities; the
            solver states still do.
        """
        return (f"the moment inversion of {type(self).__name__} cannot be "
                "compiled yet "
                "(https://github.com/PharmaPy-org/PharmaPy/issues/603)")

    def add_solver_state_variables(self, collection, overwrite=False,
                                   phase_ref=None):
        """Register the moments, and forget any earlier kernel registration.

        Parameters
        ----------
        collection : StateCollection
            The vessel's solver states.
        overwrite : bool, optional
            Passed on to the base class.
        phase_ref : PhaseRef, optional
            Phase owning the moments.

        Notes
        -----
        The vessel registers phase and connection mechanisms before its
        intraphase processes, so ``kernel_sources`` is marked attached again
        only if it is still one of them.
        """
        if self.kernel_sources is not None:
            self.kernel_sources.attached = False

        super().add_solver_state_variables(collection, overwrite, phase_ref)

    @staticmethod
    def _warn_if_breakage_follows_steps(breakage):
        """Warn when breakage can make a solve follow the integrator's steps.

        Parameters
        ----------
        breakage : callable or None
            Selection function being attached.

        Warns
        -----
        RuntimeWarning
            If ``breakage`` has a ``minimum_size`` [um] that is not None, as
            the selection functions of ``PharmaPy.CrystallizationKernels``
            do when given one.

        Notes
        -----
        The breakage frequency then jumps to zero at ``minimum_size``, and
        the quadrature nodes move with the state, so the right-hand side is
        discontinuous in the state. When a node rests on the threshold,
        breakage switches on and off between steps and the solve does not
        settle. On case 1 of Table 4 of Marchisio et al. (2003, J. Colloid
        Interface Sci. 258:322-334; constant kernel, constant selection,
        symmetric fragments, three nodes, published m_0 = 0.0376), the count
        still swung between 0.0337 and 0.0386 after 14 breakage time
        constants on the default CVode backend, which ended on 0.0338, and on
        0.0389 with a 1 s step cap; no run raised or warned. Without
        ``minimum_size`` the same case gave the exact balance 0.0400 on CVode
        and on SciPy BDF (24 Nov 2026, #564). Nothing in a solve detects
        this yet, so the warning fires for every ``minimum_size``, including
        runs it does not affect, such as breakage alone into fragments below
        the threshold. A user-written selection function with a jump is not
        detected. The warning is attributed to the first line outside
        PharmaPy (``_user_stacklevel``).
        """
        minimum_size = getattr(breakage, 'minimum_size', None)  # [um]
        if minimum_size is None:
            return

        warnings.warn(
            'The breakage selection function has minimum_size = %g um, where '
            'its frequency jumps to zero. If a quadrature node settles on that '
            'size, breakage switches on and off between steps and the solve can '
            'end on a value set by the integrator\'s step pattern, without an '
            'error (PharmaPy issue #564). Check the result against a solve with '
            'another step cap or tolerance, and look for a node at minimum_size '
            'in result.quadrature_nodes.' % minimum_size,
            RuntimeWarning,
            stacklevel=_user_stacklevel(),
        )

    @staticmethod
    def _reject_size_dependent_growth(kinetics):
        """Accept any growth law: the quadrature carries the size factor.

        Parameters
        ----------
        kinetics : CrystKinetics
            Kinetics being attached.
        """

    def solve_population_balance(self, liquid, solid, completed_state, time,
                                 connection):
        """Moment rates of the transfer, once the kernel terms are wired.

        Parameters
        ----------
        liquid, solid, completed_state, time, connection
            As ``MomentsPopulationBalance.solve_population_balance``.

        Returns
        -------
        TransferResult
            As ``MomentsPopulationBalance.solve_population_balance``.

        Raises
        ------
        PharmaPySpecificationError
            If this population balance has a kernel but its
            ``kernel_sources`` is not an intra-phase process of the vessel,
            which would leave agglomeration or breakage out without a word.
        """
        if self.kernel_sources is not None:
            self.kernel_sources.require_attached()

        return super().solve_population_balance(liquid, solid, completed_state,
                                                time, connection)

    def _growth_integrals(self, moments, orders):
        """Integrals of L**k * G(L)/G0 * n(L) over size, by quadrature.

        Parameters
        ----------
        moments : numpy.ndarray
            Moments mu_0..mu_{2N-1} [um**k/m3 slurry], shape ``(2N,)``.
        orders : numpy.ndarray of int
            Orders k wanted.

        Returns
        -------
        numpy.ndarray
            ``sum_i w_i L_i**k (1 + beta L_i)**alpha`` [um**k/m3 slurry],
            shaped like ``orders``, over the N-node rule of
            ``invert_moments``. Without a size factor, the moments mu_k.

        Raises
        ------
        PharmaPyNonImplementedError
            If the growth law is size dependent and the moments are traced:
            ``invert_moments`` cannot be recorded yet (#603).
        """
        kinetics = self.mechanism_kinetics
        is_size_dependent = getattr(kinetics, 'has_size_dependent_growth',
                                    None)

        if is_size_dependent is None or not is_size_dependent():
            return super()._growth_integrals(moments, orders)

        if np.is_traced(moments):
            raise PharmaPyNonImplementedError(
                'QMOM with size-dependent growth cannot be compiled yet: its '
                'moment inversion (PharmaPy.MomentInversion) cannot be traced. '
                'See https://github.com/PharmaPy-org/PharmaPy/issues/603. Use '
                'a size-independent growth law, OneDFVMMechanism, or a '
                'backend that does not compile the model.')

        rule = invert_moments(moments, self.num_mom // 2)  # [um], [#/m3]
        size_factor = growth_size_factor(rule.nodes,
                                         kinetics.params['growth'])  # [-]

        return np.sum(rule.weights[:, None] * size_factor[:, None]
                      * rule.nodes[:, None] ** orders, axis=0)

    def _moments_from(self, completed_state):
        """Read the moments from a replay state.

        Parameters
        ----------
        completed_state : dict
            Solver and derived states keyed by ``StateKey``.

        Returns
        -------
        numpy.ndarray
            Moments [um**k/m3 slurry], shape ``(2N,)``.
        """
        key = StateKey(self.moments_state_name, self.owning_phase_ref)
        return np.asarray(completed_state[key], dtype=float)

    def _padded_rule(self, completed_state):
        """Quadrature of a replay state, padded to the output arrays' shape.

        Parameters
        ----------
        completed_state : dict
            Solver and derived states keyed by ``StateKey``.

        Returns
        -------
        nodes, weights : numpy.ndarray
            Sizes [um] and weights [#/m3 slurry], shape ``(N,)``, ascending,
            with NaN where the moments hold fewer than N nodes.
        """
        num_nodes = self.num_mom // 2
        rule = invert_moments(self._moments_from(completed_state), num_nodes)
        nodes = np.full(num_nodes, np.nan)
        weights = np.full(num_nodes, np.nan)
        nodes[:len(rule.nodes)] = rule.nodes
        weights[:len(rule.weights)] = rule.weights
        return nodes, weights

    @staticmethod
    def _mean_size(numerator, denominator):
        """Moment-ratio mean size, undefined without crystals.

        Parameters
        ----------
        numerator : float
            Moment of order k+1 [um**(k+1)/m3 slurry].
        denominator : float
            Moment of order k [um**k/m3 slurry].

        Returns
        -------
        numpy.ndarray
            Their ratio [um], shape ``(1,)``; NaN unless ``denominator`` is
            positive.
        """
        return np.array([numerator / denominator if denominator > 0 else np.nan])

    def compute_nodes_output(self, state_var, time, completed_state, context,
                             **kwargs):
        """Quadrature sizes, on the ``StateVariable.compute_value`` interface.

        Parameters
        ----------
        state_var, time, context, **kwargs
            Replay arguments, unused.
        completed_state : dict
            Solver and derived states keyed by ``StateKey``.

        Returns
        -------
        numpy.ndarray
            Sizes [um], shape ``(N,)``; see ``_padded_rule``.
        """
        return self._padded_rule(completed_state)[0]

    def compute_weights_output(self, state_var, time, completed_state, context,
                               **kwargs):
        """Quadrature weights, on the ``StateVariable.compute_value`` interface.

        Parameters
        ----------
        state_var, time, context, **kwargs
            Replay arguments, unused.
        completed_state : dict
            Solver and derived states keyed by ``StateKey``.

        Returns
        -------
        numpy.ndarray
            Weights [#/m3 slurry], shape ``(N,)``; see ``_padded_rule``.
        """
        return self._padded_rule(completed_state)[1]

    def compute_l32_output(self, state_var, time, completed_state, context,
                           **kwargs):
        """Mean size mu_3/mu_2, on the ``StateVariable.compute_value`` interface.

        Parameters
        ----------
        state_var, time, context, **kwargs
            Replay arguments, unused.
        completed_state : dict
            Solver and derived states keyed by ``StateKey``.

        Returns
        -------
        numpy.ndarray
            L3,2 [um], shape ``(1,)``; see ``_mean_size``.
        """
        moments = self._moments_from(completed_state)
        return self._mean_size(moments[3], moments[2])

    def compute_l43_output(self, state_var, time, completed_state, context,
                           **kwargs):
        """Mean size mu_4/mu_3, on the ``StateVariable.compute_value`` interface.

        Parameters
        ----------
        state_var, time, context, **kwargs
            Replay arguments, unused.
        completed_state : dict
            Solver and derived states keyed by ``StateKey``.

        Returns
        -------
        numpy.ndarray
            L4,3 [um], shape ``(1,)``; see ``_mean_size``.
        """
        moments = self._moments_from(completed_state)
        return self._mean_size(moments[4], moments[3])


def _agglomeration_moment_rates(nodes, weights, kernel_values, num_mom):
    """Moment rates of volume-conserving agglomeration over a quadrature.

    Parameters
    ----------
    nodes : numpy.ndarray
        Quadrature sizes L_i [um], shape ``(n,)``.
    weights : numpy.ndarray
        Quadrature weights w_i [#/m3 slurry], shape ``(n,)``.
    kernel_values : numpy.ndarray
        beta(L_i, L_j) [m**3/s], shape ``(n, n)``.
    num_mom : int
        Number of moments.

    Returns
    -------
    numpy.ndarray
        d(mu_k)/dt [um**k/(m3 slurry s)], shape ``(num_mom,)``:
        1/2 sum_ij w_i w_j beta_ij ((L_i**3 + L_j**3)**(k/3) - L_i**k - L_j**k).

    Notes
    -----
    Each pair of crystals that agglomerates leaves one crystal of the summed
    volume, so mu_3 is conserved and mu_0 falls by one per event; the half
    counts each unordered pair once.
    """
    orders = np.arange(num_mom)
    summed_cubes = nodes[:, None] ** 3 + nodes[None, :] ** 3  # [um**3]
    pair_rates = 0.5 * weights[:, None] * weights[None, :] * kernel_values  # [#/(m3 s)]
    born = summed_cubes[..., None] ** (orders / 3)  # [um**k]
    lost = nodes[:, None, None] ** orders + nodes[None, :, None] ** orders  # [um**k]

    return np.einsum('ij,ijk->k', pair_rates, born - lost)


def _breakage_moment_rates(nodes, weights, selection_rates, fragment_moments):
    """Moment rates of breakage over a quadrature.

    Parameters
    ----------
    nodes : numpy.ndarray
        Quadrature sizes L_i [um], shape ``(n,)``.
    weights : numpy.ndarray
        Quadrature weights w_i [#/m3 slurry], shape ``(n,)``.
    selection_rates : numpy.ndarray
        Breakage frequencies a(L_i) [1/s], shape ``(n,)``.
    fragment_moments : numpy.ndarray
        Moments b_k(L_i) [um**k] of the fragments of one parent of each
        node, shape ``(n, num_mom)``.

    Returns
    -------
    numpy.ndarray
        d(mu_k)/dt [um**k/(m3 slurry s)], shape ``(num_mom,)``:
        sum_i w_i a(L_i) (b_k(L_i) - L_i**k), each parent replaced by its
        fragments.
    """
    orders = np.arange(fragment_moments.shape[1])
    parents = nodes[:, None] ** orders  # [um**k]

    return np.sum((weights * selection_rates)[:, None] * (fragment_moments - parents),
                  axis=0)


class QMOMKernelSources(KernelSources):
    """Agglomeration and breakage terms of a QMOM population balance.

    Evaluates the kernels on the quadrature recovered from the moments and
    returns the moment rates of both terms (Marchisio et al., 2003, J.
    Colloid Interface Sci. 258:322-334).

    Parameters
    ----------
    population_balance : QMOMPopulationBalance
        Population balance whose moments the terms act on.
    agglomeration, breakage : callable, optional
        As ``KernelSources``.
    fragments : object, optional
        Fragment distribution with ``moments(parent_sizes, orders)``.
    """

    FRAGMENT_METHOD = 'moments'
    FRAGMENT_CALL = 'moments(parent_sizes, orders)'

    def get_solver_state_rates(self, process, phase, time, completed_state):
        """Moment rates of agglomeration and breakage at the current state.

        Parameters
        ----------
        process : IntraPhaseProcess
            Process this mechanism serves; its ``phaseref`` names the solid.
        phase : BasePhase
            The solid, unused: the moments are read from ``completed_state``.
        time : float
            Time [s], unused.
        completed_state : dict
            Solver and derived states keyed by ``StateKey``.

        Returns
        -------
        TransferResult
            d(mu_k)/dt [um**k/(m3 slurry s)], shape ``(2N,)``, keyed by the
            moments state, with no mass or volume transfer.

        Raises
        ------
        PharmaPyValueError
            If a kernel, selection function or fragment distribution returns
            values that fail the checks of ``_kernel_values``,
            ``_selection_rates`` or ``_fragment_moments``, or if the
            population balance has no liquid or kinetics to evaluate the
            kernel conditions with.
        PharmaPyNonImplementedError
            If the state is traced (``_refuse_trace``).
        """
        balance = self.population_balance
        key = StateKey(balance.moments_state_name, process.phaseref)
        self._refuse_trace(completed_state[key])
        moments = np.asarray(completed_state[key], dtype=float)  # [um**k/m3]
        rule = invert_moments(moments, balance.num_mom // 2)  # [um], [#/m3]

        rates = np.zeros(balance.num_mom)
        if len(rule.nodes):
            conditions = self._conditions(
                moments * balance.MOMENT_UNIT_FACTOR ** np.arange(len(moments)))  # [m**k/m3]
            # No crystal is smaller than a nucleus, so the rate laws see each
            # node at no less than rad. A node below it comes from rounding or
            # integration error near zero size, and would otherwise drive a
            # law that grows as 1/L, such as the Brownian kernel, without
            # bound. The fragments belong to the node itself.
            sizes = np.maximum(rule.nodes, balance.rad)  # [um]

            if self.agglomeration is not None:
                rates += _agglomeration_moment_rates(
                    rule.nodes, rule.weights, self._kernel_values(sizes, conditions),
                    balance.num_mom)

            if self.breakage is not None:
                rates += _breakage_moment_rates(
                    rule.nodes, rule.weights, self._selection_rates(sizes, conditions),
                    self._fragment_moments(rule.nodes, balance.num_mom))

        return TransferResult(state_rates={key: rates}, aux={'process': process},
                              net_mass_rate=0.0)

    def _fragment_moments(self, nodes, num_mom):
        """Evaluate and check the fragment moments of every node.

        Parameters
        ----------
        nodes : numpy.ndarray
            Parent sizes [um], shape ``(n,)``.
        num_mom : int
            Number of moments.

        Returns
        -------
        numpy.ndarray
            b_k(L_i) [um**k], shape ``(n, num_mom)``.

        Raises
        ------
        PharmaPyValueError
            If the moments have another shape or are not finite, or if the
            fragments do not hold their parent's volume, b_3 = L**3, to
            ``FRAGMENT_VOLUME_RTOL``.
        """
        values = np.asarray(self.fragments.moments(nodes, np.arange(num_mom)),
                            dtype=float)

        if values.shape != (len(nodes), num_mom):
            raise PharmaPyValueError(
                'The fragment distribution must return moments of shape %s '
                '(parents, orders), got %s.' % ((len(nodes), num_mom), values.shape))

        if not np.all(np.isfinite(values)):
            raise PharmaPyValueError(
                'The fragment distribution must return finite moments, got %s.'
                % values.tolist())

        parent_volume = nodes ** 3  # [um**3]
        if np.any(np.abs(values[:, 3] - parent_volume)
                  > self.FRAGMENT_VOLUME_RTOL * parent_volume):
            raise PharmaPyValueError(
                'The fragments must hold their parent\'s volume: b_3 = %s for '
                'parents of L**3 = %s.' % (values[:, 3].tolist(), parent_volume.tolist()))

        return values
