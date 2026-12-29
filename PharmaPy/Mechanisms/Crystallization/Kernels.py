"""Agglomeration and breakage source terms, independent of the numerical method.
"""
from __future__ import annotations
from PharmaPy import xp as np
from PharmaPy.Errors import (
    PharmaPyNonImplementedError, PharmaPySpecificationError, PharmaPyTypeError,
    PharmaPyValueError)
from PharmaPy.CrystallizationKernels import KernelConditions
from PharmaPy.Mechanisms.Base import Mechanism


class KernelSources(Mechanism):
    """Agglomeration and breakage terms of a population balance, as an intra-phase process.

    Agglomeration and breakage move crystals within the solid whatever the
    liquid does, so they cannot ride on the liquid-solid transfer, which the
    crystallizer runs once per direction and drops against the sign of the
    mass rate. The crystallizer registers a population balance's
    ``kernel_sources`` as an ``IntraPhaseProcess`` of the solid instead, and
    the vessel adds its rates once per right-hand side. It declares no state
    of its own.

    This base holds what every form shares: the argument checks, the
    attachment record, the kernel conditions and the checked kernel and
    selection values. Each subclass turns them into rates of its own state.

    Parameters
    ----------
    population_balance : PopulationBalanceMechanism
        Population balance whose state the terms act on.
    agglomeration : callable, optional
        Kernel ``beta(L_i, L_j, conditions)`` [m**3/s].
    breakage : callable, optional
        Selection function ``a(L, conditions)`` [1/s], with ``fragments``.
    fragments : object, optional
        Fragment distribution with the method named by ``FRAGMENT_METHOD``.
    """

    # The fragment distribution's method a form needs, and its call as the
    # refusal spells it; set by each subclass.
    FRAGMENT_METHOD = None
    FRAGMENT_CALL = None

    # Fragments must hold their parent's volume (Marchisio et al., 2003, J.
    # Colloid Interface Sci. 258:322-334). A design tolerance: far above the
    # rounding of a size's cube, about 1e-16, yet small enough to catch a
    # distribution that loses or makes crystal volume.
    FRAGMENT_VOLUME_RTOL = 1e-9  # [-]

    def __init__(self, population_balance, agglomeration=None, breakage=None,
                 fragments=None):
        super().__init__()
        self.population_balance = population_balance
        self.agglomeration = agglomeration
        self.breakage = breakage
        self.fragments = fragments
        self.attached = False

    @classmethod
    def check_arguments(cls, agglomeration, breakage, fragments, rad):
        """Refuse kernel arguments the population balance cannot use.

        Parameters
        ----------
        agglomeration : callable or None
            Agglomeration kernel.
        breakage : callable or None
            Selection function.
        fragments : object or None
            Fragment distribution.
        rad : float
            Nucleus size of the population balance [um].

        Raises
        ------
        PharmaPyTypeError
            If ``agglomeration`` or ``breakage`` is neither None nor
            callable, or ``fragments`` lacks ``FRAGMENT_METHOD``.
        PharmaPyValueError
            If only one of ``breakage`` and ``fragments`` is given, or a rate
            law infinite at zero size (``needs_finite_nuclei``) meets a
            nucleus size that is not positive.
        """
        if agglomeration is not None and not callable(agglomeration):
            raise PharmaPyTypeError(
                'agglomeration must be a kernel callable '
                'beta(L_i, L_j, conditions), got %r.' % (agglomeration,))

        if (breakage is None) != (fragments is None):
            raise PharmaPyValueError(
                'Breakage needs both a selection function (breakage) and a '
                'fragment distribution (fragments); got only one of them.')

        if breakage is not None and not callable(breakage):
            raise PharmaPyTypeError(
                'breakage must be a selection function a(L, conditions), '
                'got %r.' % (breakage,))

        if fragments is not None and not callable(
                getattr(fragments, cls.FRAGMENT_METHOD, None)):
            raise PharmaPyTypeError(
                'fragments must have a %s method, got %r.'
                % (cls.FRAGMENT_CALL, fragments))

        for rate_law in (agglomeration, breakage):
            if getattr(rate_law, 'needs_finite_nuclei', False) and not rad > 0:
                raise PharmaPyValueError(
                    '%s is infinite at zero size, where nuclei born at rad = %r '
                    'sit. Give the population balance a nucleus size rad > 0 [um].'
                    % (type(rate_law).__name__, rad))

    def add_solver_state_variables(self, collection, overwrite=False,
                                   phase_ref=None):
        """Record that a vessel registered this process; adds no state.

        Parameters
        ----------
        collection : StateCollection
            The vessel's solver states.
        overwrite : bool, optional
            Passed on to the base class.
        phase_ref : PhaseRef, optional
            Phase the process runs in.
        """
        super().add_solver_state_variables(collection, overwrite, phase_ref)
        self.attached = True

    def require_attached(self):
        """Refuse to solve while the vessel does not run these terms.

        Raises
        ------
        PharmaPySpecificationError
            If no vessel registered this process since the population
            balance last registered its states, which would leave
            agglomeration or breakage out without a word.
        """
        if not self.attached:
            raise PharmaPySpecificationError(
                'This %s has agglomeration or breakage kernels, but its '
                'kernel_sources is not among the vessel\'s intraphase_processes. '
                'Set CrystKinetics through the crystallizer, or add '
                'IntraPhaseProcess(PhaseRef("solid", 0), mechanism.kernel_sources) '
                'yourself.' % type(self.population_balance).__name__)

    @staticmethod
    def _refuse_trace(population):
        """Refuse to be recorded by a tracer, naming the open issue.

        Parameters
        ----------
        population : numpy.ndarray or traced array
            The population the terms act on: a number density
            [#/(um m3 slurry)] or moments [um**k/m3 slurry].

        Raises
        ------
        PharmaPyNonImplementedError
            If ``population`` is traced. The kernel interface hands user
            code numbers (``KernelConditions``), and the checks on what the
            kernels return need values, so neither can be recorded yet
            (#603).
        """
        if np.is_traced(population):
            raise PharmaPyNonImplementedError(
                'Agglomeration and breakage kernels cannot be compiled yet: '
                'they take and return numbers, which a trace does not have. '
                'See https://github.com/PharmaPy-org/PharmaPy/issues/603. '
                'Solve this vessel with a backend that does not compile the '
                'model.')

    def _conditions(self, moments_si):
        """Kernel conditions from the live liquid and the kinetics.

        Parameters
        ----------
        moments_si : numpy.ndarray
            Moments mu_0..mu_k [m**k/m3 slurry], as the population balance
            hands them to ``CrystKinetics.get_kinetics``.

        Returns
        -------
        KernelConditions
            Temperature [K], supersaturation, growth rate G0 [um/s] and
            shape factor [-], as the transfer evaluates them.

        Raises
        ------
        PharmaPyValueError
            If the population balance has no liquid or no kinetics.
        """
        balance = self.population_balance
        liquid = getattr(balance, 'liquid_phase', None)
        kinetics = balance.mechanism_kinetics

        if liquid is None or kinetics is None:
            raise PharmaPyValueError(
                'Agglomeration and breakage kernels need the crystallizer\'s '
                'liquid and CrystKinetics; set CrystKinetics on the vessel first.')

        conc, supersat, _ = balance.compute_supersaturation(liquid)
        _, growth, _ = kinetics.get_kinetics(conc, liquid.temp, balance.kv, moments_si)
        growth = growth * kinetics.alpha_fn(conc)  # [um/s]

        # One crystallizing species: its single value, whether the kinetics
        # hand back a scalar or a one-element array.
        return KernelConditions(
            temp=float(np.ravel(liquid.temp)[0]),  # [K]
            supersaturation=float(np.ravel(supersat)[0]),
            growth_rate=float(np.ravel(growth)[0]),  # [um/s]
            shape_factor=float(balance.kv),  # [-]
        )

    def _kernel_values(self, sizes, conditions):
        """Evaluate and check the agglomeration kernel on every pair of nodes.

        Parameters
        ----------
        sizes : numpy.ndarray
            Node sizes the kernel sees [um], shape ``(n,)``.
        conditions : KernelConditions
            Passed to the kernel.

        Returns
        -------
        numpy.ndarray
            beta(L_i, L_j) [m**3/s], shape ``(n, n)``.

        Raises
        ------
        PharmaPyValueError
            If the rates have another shape, or are negative or not finite.
        """
        num_nodes = len(sizes)
        values = np.asarray(self.agglomeration(sizes[:, None], sizes[None, :],
                                               conditions), dtype=float)

        if values.shape != (num_nodes, num_nodes):
            raise PharmaPyValueError(
                'The agglomeration kernel must broadcast over its two size '
                'arrays to shape %s, got %s.' % ((num_nodes, num_nodes), values.shape))

        if not np.all(np.isfinite(values)) or np.any(values < 0):
            raise PharmaPyValueError(
                'The agglomeration kernel must return finite, non-negative '
                'rates [m**3/s], got %s.' % values.tolist())

        return values

    def _selection_rates(self, sizes, conditions):
        """Evaluate and check the breakage frequency of every node.

        Parameters
        ----------
        sizes : numpy.ndarray
            Node sizes the selection function sees [um], shape ``(n,)``.
        conditions : KernelConditions
            Passed to the selection function.

        Returns
        -------
        numpy.ndarray
            a(L_i) [1/s], shape ``(n,)``.

        Raises
        ------
        PharmaPyValueError
            If the frequencies have another shape, or are negative or not
            finite.
        """
        values = np.asarray(self.breakage(sizes, conditions), dtype=float)

        if values.shape != sizes.shape:
            raise PharmaPyValueError(
                'The breakage selection function must return one frequency per '
                'size, shape %s, got %s.' % (sizes.shape, values.shape))

        if not np.all(np.isfinite(values)) or np.any(values < 0):
            raise PharmaPyValueError(
                'The breakage selection function must return finite, '
                'non-negative frequencies [1/s], got %s.' % values.tolist())

        return values
