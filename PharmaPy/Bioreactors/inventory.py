"""Inventory feasibility for accepted metabolic source maps."""

import numpy as np

from PharmaPy.Metabolic.pathways import _check_real_values


def _inventory_rows(amounts, source_matrix, other_increment, growth_index):
    """Validate the full source map before selecting depleted rows.

    Parameters
    ----------
    amounts, other_increment : array_like
        Inventory and external contribution [row quantity], one per pool.
    source_matrix : array_like
        Source coefficients [row quantity/flux], pools by fluxes.
    growth_index : int or None
        Optional growth column.

    Returns
    -------
    tuple of ndarray
        Inventory, source matrix and external contribution in input units.

    Raises
    ------
    ValueError
        Empty, misaligned, nonreal or nonfinite data, or invalid growth column.
    """
    for values in (amounts, source_matrix, other_increment):
        _check_real_values(values, 'inventory')
    amounts = np.asarray(amounts, dtype=float)  # [row quantity]
    matrix = np.asarray(source_matrix, dtype=float)  # [row quantity/flux]
    other = np.asarray(other_increment, dtype=float)  # [row quantity]
    if (amounts.ndim != 1 or matrix.ndim != 2
            or not amounts.size or not matrix.shape[1]
            or matrix.shape[0] != amounts.size
            or other.shape != amounts.shape
            or not all(np.isfinite(x).all() for x in
                       (amounts, matrix, other))):
        raise ValueError('inventory amounts and source mappings must be finite and aligned')
    if growth_index is not None and not 0 <= growth_index < matrix.shape[1]:
        raise ValueError('growth index is outside the declared flux vector')
    return amounts, matrix, other


# Represent finite-step linear inventory constraints on their declared bases.
class LinearInventoryAvailability:
    """Require nonnegative inventories or boundary rates under an affine source map.

    The constraint is ``amounts + other + matrix @ fluxes >= 0`` row by row. The
    caller chooses a consistent amount basis (``PathwayMetabolism`` uses [mol],
    ``RateReconciledCulture`` uses [mmol]). Over a fixed step, rows are end
    inventories; at a depletion boundary, rows are net rates of exhausted pools.

    Parameters
    ----------
    amounts : array_like, shape (n_species,)
        Current inventories [amount], or zeros for boundary rate rows.
    source_matrix : array_like, shape (n_species, n_fluxes)
        Inventory change per unit flux [amount per flux unit] over the step,
        or [amount/time per flux unit] at a boundary.
    other_increment : array_like, shape (n_species,)
        Flux-independent change: supply, transfer and degradation [amount] over
        the step, or [amount/time] at a boundary.
    growth_index : int, optional
        Position of the growth flux in the flux vector, if growth is a flux.

    Raises
    ------
    ValueError
        Inputs are nonfinite, empty, misaligned, or ``growth_index`` is outside
        the flux vector.
    """

    def __init__(self, amounts, source_matrix, other_increment, *, growth_index=None):
        """Store the affine availability map and its row scales.

        Parameters
        ----------
        amounts : array_like, shape (n_species,)
            Current inventories [amount] or zero boundary inventories.
        source_matrix : array_like, shape (n_species, n_fluxes)
            Inventory change per unit flux [amount per flux unit].
        other_increment : array_like, shape (n_species,)
            Flux-independent inventory change [amount].
        growth_index : int, optional
            Position of the growth flux, if declared.

        Raises
        ------
        ValueError
            Inputs are nonfinite, empty or misaligned, ``growth_index`` is out
            of range, or finite inputs overflow the physical conditioning scale.
        """
        # A row represents amount over a step, or amount/time at depletion.
        amounts, matrix, other = _inventory_rows(amounts, source_matrix, other_increment, growth_index)
        self.amounts = amounts.copy()  # [row quantity]
        self.matrix = matrix.copy()  # [row quantity/flux]
        self.other = other.copy()  # [row quantity]
        self.growth_index = growth_index
        # Initial numerical coordinates use one unit of each declared flux;
        # closures replace this reference with their existing objective scales.
        reference = np.ones(self.matrix.shape[1])  # [flux coordinate]
        self.scale = abs(self.amounts) + abs(self.other) + abs(self.matrix) @ reference  # [amount]
        if not np.isfinite(self.scale).all():
            raise ValueError('inventory conditioning scales must remain finite')
        self.scale[self.scale == 0.] = 1.  # [-], zero-only denominator for an identically zero row

    def condition(self, flux_reference: np.ndarray) -> None:
        """Fix dimensionally consistent row scales for one optimization problem.

        Parameters
        ----------
        flux_reference : ndarray, shape (n_fluxes,)
            Finite positive numerical reference magnitudes [flux coordinate],
            supplied from the closure's objective/coordinate scaling.

        Raises
        ------
        ValueError
            Reference magnitudes are nonpositive, nonfinite or misaligned, or
            their physical row scales overflow.

        Notes
        -----
        The row scale sums absolute initial amounts, external increments and
        mapped reference flux increments. Variable-growth exposure is evaluated
        at zero growth flux solely to choose fixed numerical coordinates; the
        residual still uses the actual growth flux. An identically zero row uses
        a unit denominator only to avoid zero division. No nonzero scale is
        replaced by a physical floor, and scales stay fixed while differentiating.
        """
        reference = np.asarray(flux_reference, dtype=float)  # [flux coordinate]
        if (reference.shape != (self.matrix.shape[1],) or not np.isfinite(reference).all()
                or np.any(reference <= 0.)):
            raise ValueError('inventory flux references must be finite, positive and aligned')
        exposure, _ = self._exposure(np.zeros_like(reference))  # [exposure]
        scale = (abs(self.amounts) + abs(self.other)
                 + exposure * (abs(self.matrix) @ reference))  # [amount]
        if not np.isfinite(scale).all():
            raise ValueError('inventory conditioning scales must remain finite')
        self.scale = scale  # [row quantity: amount over a step or amount/time at depletion]
        self.scale[self.scale == 0.] = 1.  # [-], only an identically zero physical row

    def physical_terms(self, fluxes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return original inventory margins and their absolute contribution sums.

        Parameters
        ----------
        fluxes : ndarray
            Accepted or candidate fluxes [flux coordinate].

        Returns
        -------
        tuple of ndarray
            Original margins and absolute contribution sums [amount] for a
            finite step, or [amount/time] for depletion-boundary rate rows.
            No normalization or physical floor enters these quantities.

        Raises
        ------
        ValueError
            An original margin or contribution scale is nonfinite, including
            overflow from otherwise finite inputs.
        """
        exposure, _ = self._exposure(fluxes)  # [exposure]
        margin = self.amounts + self.other + exposure * (self.matrix @ fluxes)  # [amount]
        scale = (abs(self.amounts) + abs(self.other)
                 + exposure * (abs(self.matrix) @ abs(fluxes)))  # [amount]
        if not np.isfinite(margin).all() or not np.isfinite(scale).all():
            raise ValueError('original inventory margins and scales must remain finite')
        return margin, scale

    def error_budget(self, fluxes: np.ndarray, tolerance: float,
                     flux_reference: np.ndarray) -> np.ndarray:
        """Compute an original-quantity numerical feasibility budget.

        Parameters
        ----------
        fluxes : ndarray
            Candidate fluxes [flux coordinate].
        tolerance : float
            Declared relative closure feasibility tolerance [-].
        flux_reference : ndarray
            Finite reconstruction reference magnitudes [flux coordinate].

        Returns
        -------
        ndarray
            Relative physical-term budget plus arithmetic reconstruction allowance
            [amount], or [amount/time] for depletion-boundary rate rows. This
            is an acceptance budget, not statistical uncertainty or a guaranteed
            forward-error bound for ill-conditioned problems.

        Raises
        ------
        ValueError
            Tolerance or reference magnitudes are negative, nonfinite or
            misaligned, or a physical term, reconstruction scale or budget
            overflows. An infinite budget must never qualify a finite deficit.
        """
        reference = np.asarray(flux_reference, dtype=float)  # [flux coordinate]
        if (not np.isfinite(tolerance) or tolerance < 0.
                or reference.shape != (self.matrix.shape[1],)
                or not np.isfinite(reference).all() or np.any(reference < 0.)):
            raise ValueError('inventory audit references must be finite, nonnegative and aligned')
        _, scale = self.physical_terms(fluxes)  # [amount]
        exposure, _ = self._exposure(fluxes)  # [exposure]
        operations = len(fluxes) + 1  # [-], dot product plus inventory reconstruction
        fraction = operations*np.finfo(float).eps  # [-], dot/reconstruction arithmetic count
        gamma = fraction/(1.-fraction)  # [-], conventional gamma_n accounting
        reconstruction = exposure * (abs(self.matrix) @ reference)  # [amount]
        budget = tolerance*scale + gamma*reconstruction  # [amount]
        if not np.isfinite(reconstruction).all() or not np.isfinite(budget).all():
            raise ValueError('inventory reconstruction and error budgets must remain finite')
        return budget

    @classmethod
    def boundary(cls, amounts, source_matrix, other_rates, *, growth_index=None):
        """At exhausted inventories require net production, including actual supply.

        Parameters
        ----------
        amounts : array_like, shape (n_species,)
            Current inventories [amount]; rows with ``amount <= 0`` are exhausted.
        source_matrix : array_like, shape (n_species, n_fluxes)
            Instantaneous source rate per unit flux [amount/time per flux unit].
        other_rates : array_like, shape (n_species,)
            Flux-independent rates, such as feeds and transfer [amount/time].
        growth_index : int, optional
            Position of the growth flux, if declared.

        Returns
        -------
        LinearInventoryAvailability or None
            Rate constraint for exhausted rows only, or None when no pool is empty.
        """
        amounts, matrix, rates = _inventory_rows(amounts, source_matrix, other_rates, growth_index)
        rows = amounts <= 0.
        if not rows.any():
            return None
        return cls(np.zeros(rows.sum()), matrix[rows],
                   rates[rows], growth_index=growth_index)

    # Evaluate the original scaled inventory margins and derivatives.
    def residual(self, fluxes):
        """Return scaled constraint values, which must all be nonnegative.

        Parameters
        ----------
        fluxes : ndarray, shape (n_fluxes,)
            Candidate fluxes in the source-matrix flux basis.

        Returns
        -------
        ndarray, shape (n_rows,)
            ``(amounts + other + matrix @ fluxes) / scale`` [-].
        """
        return self.physical_terms(fluxes)[0] / self.scale

    def _exposure(self, fluxes):
        """Return the population exposure multiplying the source map.

        Parameters
        ----------
        fluxes : ndarray, shape (n_fluxes,)
            Candidate fluxes; unused because population and time are already in
            the linear map.

        Returns
        -------
        tuple of float
            ``(exposure, d_exposure_part)`` = ``(1, 0)`` [-].
        """
        # Population and time factors are already included in the linear map.
        return 1., 0.

    def jacobian(self, fluxes):
        """Return the constant derivative of the scaled residual.

        Parameters
        ----------
        fluxes : ndarray, shape (n_fluxes,)
            Candidate fluxes; unused because the map is affine.

        Returns
        -------
        ndarray, shape (n_rows, n_fluxes)
            ``matrix / scale`` [1/flux unit].
        """
        return self.matrix / self.scale[:, None]

    def linear_relaxation(self, lower, upper):
        """Return the exact linear inequality ``A @ fluxes <= b`` for this map.

        Parameters
        ----------
        lower, upper : ndarray or None
            Flux bounds; unused because the affine constraint is already linear.

        Returns
        -------
        tuple of ndarray
            ``(A, b)`` with ``A = -matrix / scale`` [1/flux unit] and
            ``b = (amounts + other) / scale`` [-].
        """
        return -self.matrix / self.scale[:, None], (self.amounts + self.other) / self.scale


# Include growth-dependent viable-population exposure in inventory feasibility.
