"""Local information-based ranking of feasible experiments after calibration."""

from dataclasses import dataclass
from types import MappingProxyType
from typing import Callable, Literal, Mapping, Optional, Sequence

import numpy as np
from numpy.typing import ArrayLike

from PharmaPy.StatsModule import IdentifiabilityReport


def _validate_noise_covariance(noise_covariance: ArrayLike) -> np.ndarray:
    """Validate and copy a candidate observation noise covariance matrix.

    Parameters
    ----------
    noise_covariance : array_like
        Real, finite, symmetric positive-definite matrix of shape
        ``(n_observations, n_observations)``, entries
        [observation_i unit * observation_j unit] (divided by residual mean
        square when ``relative_noise=True``).

    Returns
    -------
    numpy.ndarray
        Read-only float64 copy of ``noise_covariance`` in the input units.

    Raises
    ------
    ValueError
        If ``noise_covariance`` contains masked values, is not a nonempty real
        square matrix, has non-finite entries, has non-positive variances,
        exceeds the correlation-scale symmetry tolerance, or fails Cholesky
        factorization.

    Notes
    -----
    Symmetry is checked on the unit-invariant correlation scale,
    ``|R_ij - R_ji| <= sqrt(eps) * sqrt(R_ii) * sqrt(R_jj)``, matching
    :func:`PharmaPy.StatsModule._covariance_factor`. The ``sqrt(eps)``
    tolerance is a design assumption: well above float64 roundoff from
    ``D R D`` scaling or ``J C J^T`` error propagation (even when off-diagonal
    cancellation makes ``|R_ij|`` small), and well below any meaningful
    correlation. Comparing ``|R_ij - R_ji| / max(s_i, s_j)`` against
    ``sqrt(eps) * min(s_i, s_j)`` avoids overflow and underflow across
    representable float64 scales. Positive definiteness is verified with
    lower-triangle Cholesky, matching the calibration weight matrix.
    """
    if np.ma.is_masked(noise_covariance):
        raise ValueError("Noise covariance cannot contain masked values")
    raw = np.asarray(noise_covariance)  # [observation_i * observation_j]
    if (raw.ndim != 2 or raw.shape[0] == 0 or raw.shape[0] != raw.shape[1]
            or raw.dtype.kind not in 'iuf'):
        raise ValueError("Noise covariance must be a nonempty real square matrix")
    noise = np.array(raw, dtype=float, copy=True)  # [observation_i * observation_j]
    if not np.isfinite(noise).all():
        raise ValueError("Noise covariance must be finite")
    variances = np.diag(noise)  # [observation_i**2]
    if np.any(variances <= 0):
        raise ValueError("Noise covariance must be positive definite")

    # Design assumption matching PharmaPy.StatsModule._covariance_factor:
    # unit-invariant correlation-scale tolerance sqrt(eps) (~1.49e-8 [-]).
    symmetry_rtol = float(np.sqrt(np.finfo(float).eps))  # [-]
    std = np.sqrt(variances)  # [observation_i]
    std_max = np.maximum(std[:, None], std[None, :])  # [observation]
    std_min = np.minimum(std[:, None], std[None, :])  # [observation]
    with np.errstate(over='ignore'):
        asymmetry = np.abs(noise - noise.T)  # [observation_i * observation_j]
    if np.any((asymmetry / std_max) > symmetry_rtol * std_min):
        with np.errstate(over='ignore', invalid='ignore'):
            largest = float(np.max((asymmetry / std_max) / std_min))  # [-]
        raise ValueError(
            "Noise covariance must be symmetric on the correlation scale "
            f"(largest scaled asymmetry {largest:.3g} exceeds {symmetry_rtol:.3g})"
        )

    with np.errstate(over='raise', divide='raise', invalid='raise',
                     under='ignore'):
        try:
            np.linalg.cholesky(noise)
        except np.linalg.LinAlgError as error:
            raise ValueError("Noise covariance must be positive definite") from error

    noise.setflags(write=False)
    return noise


@dataclass(frozen=True, eq=False)
class CandidateExperiment:
    """One feasible control and sampling plan with a fixed noise model.

    Attributes
    ----------
    name : str
        Unique, nonblank identifier for the declared controls and observation
        schedule.
    sensitivities : callable
        Takes a read-only mapping of accepted values keyed by parameter name,
        in the fitted units. Returns a mapping with exactly the same names.
        Each value is a one-dimensional vector of raw prediction derivatives
        in [observation unit / parameter unit]. Vector entries and both
        covariance axes follow the same observation order, including
        replicates. The callback evaluates the declared plan and raises an
        exception if it cannot evaluate it. It owns model state and should
        produce the same sensitivities on repeated evaluations.
    noise_covariance : numpy.ndarray
        Real, finite, symmetric positive-definite matrix of shape
        (n_observations, n_observations), stored as a read-only float64 copy
        at construction. Entry (i, j) has units
        [observation_i unit * observation_j unit] for absolute noise. For
        independent observations use a diagonal matrix of variances.
        Mirrored entries may differ by floating-point roundoff up to
        ``sqrt(eps) * sqrt(R_ii * R_jj)`` on the correlation scale (matching
        :func:`PharmaPy.StatsModule._covariance_factor`). Cholesky uses the
        lower triangle, as for the calibration weight matrix.
    relative_noise : bool, optional
        If True, multiply the supplied covariance by the calibration
        residual mean square. This requires a fit with estimated variance
        scaling. The supplied covariance has the absolute covariance units
        divided by the units of that scale. Default False treats the
        supplied covariance as absolute even when the fit estimated a scale.

    Raises
    ------
    ValueError
        At construction, if ``name`` is not a nonblank string,
        ``sensitivities`` is not callable, ``relative_noise`` is not a bool,
        or ``noise_covariance`` is masked, non-real, non-square, empty,
        non-finite, asymmetric beyond ``sqrt(eps)`` on the correlation scale,
        or not positive definite.

    Notes
    -----
    Uses identity-based equality and hashing (``eq=False``), matching
    :class:`CandidateEvaluation` and :class:`ExperimentDesignReport`, so array
    covariances do not raise ambiguous truth-value errors on comparison.
    """

    name: str
    sensitivities: Callable[[Mapping[str, float]], Mapping[str, ArrayLike]]
    noise_covariance: ArrayLike
    relative_noise: bool = False

    def __post_init__(self) -> None:
        """Validate static candidate fields and freeze the covariance copy.

        Raises
        ------
        ValueError
            If ``name``, ``sensitivities``, ``relative_noise``, or
            ``noise_covariance`` fails static validation.
        """
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("Candidate name must be a nonempty string")
        if not callable(self.sensitivities):
            raise ValueError("Candidate sensitivities must be callable")
        if not isinstance(self.relative_noise, (bool, np.bool_)):
            raise ValueError("relative_noise must be a bool")
        validated_noise = _validate_noise_covariance(
            self.noise_covariance
        )  # [observation_i * observation_j]
        object.__setattr__(self, 'relative_noise', bool(self.relative_noise))
        object.__setattr__(self, 'noise_covariance', validated_noise)


@dataclass(frozen=True, eq=False)
class CandidateEvaluation:
    """Information forecast for one additional experiment.

    Attributes
    ----------
    name : str
        Candidate identifier.
    status : {'ranked', 'rank_deficient', 'failed'}
        Full numerical rank of the pooled information permits ranking.
        A singular pooled matrix is rank deficient. Evaluation or input
        errors in this candidate produce a failed result. For a rank-deficient
        baseline the pool uses its numerically resolved subspace.
    added_information : numpy.ndarray or None
        Candidate Fisher information in fitted parameter order, shape
        (n_parameters, n_parameters), entries [1 / (p_i * p_j)]. Read-only.
        None on failure.
    candidate_rank, combined_rank : int or None
        Numerical ranks [-] of the added and pooled information. None on
        failure. A rank-deficient increment may complete the baseline rank.
    score : float or None
        Log determinant of the pooled information, evaluated numerically
        in the fitted parameter units (using the retained baseline subspace
        when untrustworthy baseline directions are discarded). Higher gives
        smaller predicted joint uncertainty volume in those coordinates.
        None unless ranked.
    log_information_gain : float or None
        Log of the pooled-to-baseline determinant ratio [-]. The predicted
        joint uncertainty volume ratio is exp(-gain / 2), since volume is
        proportional to the square root of the covariance determinant.
        None unless both baseline and pooled information have full rank and
        ``fit.identifiable`` is True.
    diagnostic : str or None
        Reason why the candidate could not be ranked, if applicable.
    """

    name: str
    status: Literal['ranked', 'rank_deficient', 'failed']
    added_information: Optional[np.ndarray] = None
    candidate_rank: Optional[int] = None
    combined_rank: Optional[int] = None
    score: Optional[float] = None
    log_information_gain: Optional[float] = None
    diagnostic: Optional[str] = None


@dataclass(frozen=True, eq=False)
class ExperimentDesignReport:
    """Ranking and the calibration evidence used to compute it.

    Attributes
    ----------
    fit : IdentifiabilityReport
        Accepted fit, including parameter names and estimates, baseline
        information, noise assumption and practical identifiability.
    parameter_units : tuple of str
        Units in the order of fit.parameter_names.
    criterion : {'D-optimal'}
        Criterion used for scoring.
    baseline_rank : int
        Resolved baseline rank [-] after setting aside
        ``fit.zero_information`` and ``fit.unresolved_parameters`` and
        requiring retained directions to exceed both Gram roundoff and
        ``fit.resolution_floor`` (capped by ``fit``'s resolved directions).
    candidates : tuple of CandidateEvaluation
        Ranked candidates in descending D-optimal order, using the
        log-information gain when the baseline is full rank and
        identifiable, and the pooled log-determinant score otherwise. Exact
        ties are resolved by name. Rank-deficient and then failed candidates
        follow, ordered by name within each status. The first entry is the
        recommendation if its status is 'ranked'.
    """

    fit: IdentifiabilityReport
    parameter_units: tuple[str, ...]
    criterion: Literal['D-optimal']
    baseline_rank: int
    candidates: tuple[CandidateEvaluation, ...]


def _rank_and_score(rows: np.ndarray,
                    rank_rtol: float) -> tuple[int, Optional[float]]:
    """Find numerical rank and, at full rank, the D-optimal score.

    Parameters
    ----------
    rows : numpy.ndarray
        Whitened sensitivity rows with parameter columns [1 / p_i].
    rank_rtol : float
        Relative cutoff [-] for singular values on unit-norm columns.

    Returns
    -------
    rank : int
        Numerical rank [-], with zero columns excluded from the SVD.
    score : float or None
        Log determinant in the original parameter units, or None if rank
        is deficient.
    """
    maxima = np.max(np.abs(rows), axis=0)  # [1 / p_i]
    observed = maxima > 0
    if not observed.any():
        return 0, None
    scaled = rows[:, observed] / maxima[observed]  # [-], avoid overflow in norms
    norms = np.linalg.norm(scaled, axis=0)  # [-]
    singular = np.linalg.svd(scaled / norms, compute_uv=False)  # [-]
    cutoff = rank_rtol * singular[0]  # [-]
    rank = int(np.count_nonzero(singular > cutoff))  # [-]
    if rank < rows.shape[1]:
        return rank, None
    score = 2 * (np.log(singular).sum() + np.log(norms).sum()
                 + np.log(maxima).sum())  # log det in fitted units
    return rank, float(score)


def _log_gain(relative: np.ndarray, rank: int) -> float:
    """Compute the determinant-ratio gain from resolved sensitivity modes.

    Parameters
    ----------
    relative : numpy.ndarray
        Candidate sensitivity rows in baseline-whitened coordinates [-].
    rank : int
        Numerical rank bound [-] from the prospective sensitivities before
        whitening by the baseline. Whitening cannot create new modes.

    Returns
    -------
    float
        Log determinant gain [-] of the independently resolved modes.
    """
    if rank == 0:
        return 0.0
    singular = np.linalg.svd(relative, compute_uv=False)[:rank]  # [-]
    with np.errstate(divide='ignore'):
        # log1p(s**2), without squaring very large values.
        return float(np.logaddexp(0, 2 * np.log(singular)).sum())


def _certified_null_rank(
        normalized: np.ndarray, basis: np.ndarray, null_basis: np.ndarray,
        informed: np.ndarray, subspace_rtol: float, candidate_rank: int,
        rank_rtol: float) -> int:
    """Certify new null-space rank invariantly to observation coordinates.

    Parameters
    ----------
    normalized : numpy.ndarray
        Prospective whitened sensitivity rows in Jacobi-scaled parameter
        coordinates [-].
    basis : numpy.ndarray
        Orthonormal eigenvectors [-] of retained baseline directions.
    null_basis : numpy.ndarray
        Orthonormal eigenvectors [-] of discarded baseline directions.
    informed : numpy.ndarray
        Boolean mask of baseline parameter columns retained in the scaled
        eigendecomposition (neither zero-information nor unresolved
        parameters).
    subspace_rtol : float
        Modeled bound [-] in ``[0, 1]`` on the sine of the largest principal
        angle between the true and computed baseline subspaces within the
        informed coordinates, combining Gram-matrix roundoff and the fit's
        sensitivity resolution floor.
    candidate_rank : int
        Numerical rank [-] of the prospective sensitivities.
    rank_rtol : float
        Relative singular-value cutoff [-] of the candidate.

    Returns
    -------
    int
        Certified number of new independent parameter directions [-] in the
        true baseline null space, invariant to orthogonal observation
        transformations.

    Notes
    -----
    Exact set-aside coordinates (``~informed``) carry zero angular coupling to
    the retained baseline subspace. Writing the candidate blocks as
    ``A_E = normalized[:, ~informed] @ N_exact`` and
    ``A_inf = normalized[:, informed]``, the block-rank identity
    ``rank([A_inf @ N_corr_true, A_E]) >= exact_rank + rank(P_perp A_inf @ N_corr_true)``
    (where ``P_perp = I - Q_E Q_E^T`` projects orthogonal to ``col(A_E)``)
    decouples exact and correlated null directions conservatively. For each
    resolved top-``q`` right singular subspace ``W_q`` of ``P_perp A_inf``,
    a principal angle between ``W_q`` and ``V_hat`` exceeding
    ``arcsin(subspace_rtol) + arcsin(alpha_q)`` (where ``alpha_q`` is the
    Wedin angular perturbation of ``W_q`` under the modeled ``P_perp A_inf``
    roundoff scale) certifies nonzero exact separation from every admissible
    ``V_true`` by the principal-angle triangle inequality (Knyazev & Argentati,
    2006, *SIAM J. Matrix Anal. Appl.* 29(1)). Sylvester's rank inequality
    additionally certifies at least ``max(0, candidate_rank - baseline_rank)``
    new directions for any subspace rotation, including ``subspace_rtol == 1``.
    This certifies exact pooled rank under admissible baseline rotations;
    ``_rank_repair`` then computes the column-equilibrated pooled sensitivity
    log-determinant directly without rotating disparate candidate scales into
    ``null_basis``.
    """
    total_null = null_basis.shape[1]  # [-]
    baseline_rank = basis.shape[1]  # [-]
    if total_null == 0 or candidate_rank == 0:
        return 0

    correlated_null = np.any(null_basis[informed] != 0, axis=0)
    exact_null = ~correlated_null

    exact_rank = 0  # [-]
    q_perp = None
    min_exact_sv = 1.0  # [-]
    if exact_null.any():
        exact_rows = (normalized[:, ~informed]
                      @ null_basis[~informed, :][:, exact_null])  # [-]
        exact_rank, _ = _rank_and_score(exact_rows, rank_rtol)  # [-]
        if exact_rank > 0:
            maxima = np.max(np.abs(exact_rows), axis=0)  # [-]
            observed = maxima > 0
            scaled = exact_rows[:, observed] / maxima[observed]  # [-]
            norms = np.linalg.norm(scaled, axis=0)  # [-]
            u_exact, s_exact, _ = np.linalg.svd(
                scaled / norms, full_matrices=True)  # [-], [-], [-]
            q_perp = u_exact[:, exact_rank:]  # [-]
            min_exact_sv = float(s_exact[exact_rank - 1])  # [-]

    correlated_rank = 0  # [-]
    if correlated_null.any() and informed.any():
        inf_rows = normalized[:, informed]  # [-]
        inf_norm = float(np.linalg.norm(inf_rows, ord=2))  # [-]
        if inf_norm > 0 and (q_perp is None or q_perp.shape[1] > 0):
            projected_inf = (
                inf_rows if q_perp is None else q_perp.T @ inf_rows
            )  # [-]
            _, singular_inf, vt_inf = np.linalg.svd(
                projected_inf, full_matrices=False)  # [-], [-], [-]
            # Modeled perturbation scale combining candidate SVD roundoff with
            # conditioning amplification (1 / min_exact_sv) from Q_E.
            eps_inf = (rank_rtol / min_exact_sv) * inf_norm  # [-]
            n_resolved = int(np.count_nonzero(singular_inf > eps_inf))  # [-]
            n_corr_basis = null_basis[informed, :][:, correlated_null]  # [-]
            theta_subspace = float(np.arcsin(min(1.0, float(subspace_rtol))))  # [rad]

            for q in range(1, min(n_resolved, candidate_rank) + 1):
                guaranteed = max(0, q - baseline_rank)  # [-]
                correlated_rank = max(correlated_rank, guaranteed)

                s_min = float(singular_inf[q - 1])  # [-]
                s_disc = (float(singular_inf[q])
                          if q < len(singular_inf) else 0.0)  # [-]
                gap = s_min - s_disc - eps_inf  # [-]
                if gap > 0 and eps_inf < gap:
                    alpha_q = float(eps_inf / gap)  # [-], Wedin sin(angle) for W_q
                    theta_total = theta_subspace + float(np.arcsin(alpha_q))  # [rad]
                    if theta_total < np.pi / 2:
                        sine_cutoff = float(np.sin(theta_total))  # [-]
                        w_q = vt_inf[:q].T  # [-]
                        proj_sines = np.linalg.svd(
                            w_q.T @ n_corr_basis, compute_uv=False)  # [-]
                        certified_q = int(
                            np.count_nonzero(proj_sines > sine_cutoff))  # [-]
                        correlated_rank = max(correlated_rank, certified_q)

            # Disparate column scales (e.g., diag(1e20, 1, 0)) can hide a
            # smaller independent column below eps_inf in un-equilibrated SVD.
            # When the non-cancelled columns of projected_inf have certified
            # full column rank after column equilibration, their exact row
            # space is the coordinate subspace span{e_j : j in active},
            # independent of column scales and observation rotations.
            inf_max = np.max(np.abs(inf_rows), axis=0)  # [-]
            proj_max = np.max(np.abs(projected_inf), axis=0)  # [-]
            active = (inf_max > 0) & (proj_max > 0)
            if active.any() and q_perp is not None:
                inf_norms = inf_max[active] * np.linalg.norm(
                    inf_rows[:, active] / inf_max[active], axis=0)  # [-]
                proj_norms = proj_max[active] * np.linalg.norm(
                    projected_inf[:, active] / proj_max[active], axis=0)  # [-]
                keep = proj_norms > (rank_rtol / min_exact_sv) * inf_norms
                active_indices = np.flatnonzero(active)
                active = np.zeros(inf_rows.shape[1], dtype=bool)
                active[active_indices[keep]] = True
            num_active = int(np.count_nonzero(active))  # [-]
            if 0 < num_active <= projected_inf.shape[0]:
                eq_svd = _column_equilibrated_svd(
                    projected_inf[:, active], full_matrices=False)
                if eq_svd is not None:
                    _, s_eq, _, _ = eq_svd
                    if (s_eq.shape[0] == num_active
                            and s_eq[-1] > (rank_rtol / min_exact_sv) * s_eq[0]):
                        correlated_rank = max(
                            correlated_rank, max(0, num_active - baseline_rank))
                        if theta_subspace < np.pi / 2:
                            sine_sub = float(np.sin(theta_subspace))  # [-]
                            coord_sines = np.linalg.svd(
                                n_corr_basis[active, :], compute_uv=False)  # [-]
                            certified_eq = int(
                                np.count_nonzero(coord_sines > sine_sub))  # [-]
                            correlated_rank = max(correlated_rank, certified_eq)

    # Sylvester rank bound: removing any baseline_rank-dimensional subspace
    # from R^p reduces candidate rank by at most baseline_rank.
    sylvester_rank = max(0, candidate_rank - baseline_rank)  # [-]
    new_rank = max(exact_rank + correlated_rank, sylvester_rank)  # [-]
    return min(new_rank, total_null, candidate_rank)


def _column_equilibrated_svd(
        rows: np.ndarray, full_matrices: bool = False
        ) -> Optional[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Compute an overflow-safe column-equilibrated SVD.

    Parameters
    ----------
    rows : numpy.ndarray
        Sensitivity matrix [-] of shape ``(num_rows, num_cols)`` with all
        columns expected to be nonzero.
    full_matrices : bool, optional
        Passed to ``numpy.linalg.svd`` so callers can extract an orthonormal
        complement ``u[:, num_cols:]`` when True. Default is False.

    Returns
    -------
    tuple or None
        ``(u, singular, maxima, norms)`` where ``rows[:, j]`` has Euclidean
        norm ``maxima[j] * norms[j]`` [-], or None if any column is all zeros.
    """
    maxima = np.max(np.abs(rows), axis=0)  # [-]
    if not np.all(maxima > 0):
        return None
    scaled = rows / maxima  # [-], prevents overflow in column norms
    norms = np.linalg.norm(scaled, axis=0)  # [-]
    u_mat, singular, _ = np.linalg.svd(
        scaled / norms, full_matrices=full_matrices)  # [-], [-], [-]
    return u_mat, singular, maxima, norms


def _column_equilibrated_logdet(rows: np.ndarray) -> Optional[float]:
    """Compute ``log det(rows.T @ rows)`` using overflow-safe column scaling.

    Parameters
    ----------
    rows : numpy.ndarray
        Sensitivity matrix [-] of shape ``(num_rows, num_cols)`` with full
        certified column rank.

    Returns
    -------
    float or None
        ``log det(rows.T @ rows)`` [-], or None if any column is zero or any
        singular value underflows to zero.
    """
    num_cols = rows.shape[1]  # [-]
    if num_cols == 0:
        return 0.0
    svd_result = _column_equilibrated_svd(rows, full_matrices=False)
    if svd_result is None:
        return None
    _, singular, maxima, norms = svd_result
    if singular.shape[0] < num_cols or not np.all(singular > 0):
        return None
    return float(2.0 * (np.log(singular).sum() + np.log(norms).sum()
                        + np.log(maxima).sum()))  # log det in scaled units


def _rank_repair(
        normalized: np.ndarray, basis: np.ndarray, roots: np.ndarray,
        null_basis: np.ndarray, informed: np.ndarray, subspace_rtol: float,
        candidate_rank: int, rank_rtol: float) -> tuple[int, Optional[float]]:
    """Resolve directions in a singular baseline and score their information.

    Parameters
    ----------
    normalized : numpy.ndarray
        Prospective whitened sensitivity rows in Jacobi-scaled parameter
        coordinates [-].
    basis : numpy.ndarray
        Orthonormal eigenvectors [-] of retained baseline directions.
    roots : numpy.ndarray
        Square roots [-] of the corresponding eigenvalues.
    null_basis : numpy.ndarray
        Orthonormal eigenvectors [-] of discarded baseline directions.
    informed : numpy.ndarray
        Boolean mask of baseline parameter columns retained in the scaled
        eigendecomposition (neither zero-information nor unresolved
        parameters).
    subspace_rtol : float
        Modeled bound [-] in ``[0, 1]`` on the sine of the largest principal
        angle between the true and computed baseline subspaces within the
        informed coordinates, combining Gram-matrix roundoff and the fit's
        sensitivity resolution floor.
    candidate_rank : int
        Numerical rank [-] of the prospective sensitivities.
    rank_rtol : float
        Relative singular-value cutoff [-] of the candidate.

    Returns
    -------
    int
        Pooled numerical rank [-].
    float or None
        Pooled log determinant [-] in Jacobi-scaled parameter coordinates
        (excluding the ``2 * sum(log(scale))`` coordinate factor). None if
        pooled rank is deficient or uncertified under the subspace bound.

    Notes
    -----
    Once ``_certified_null_rank`` certifies full combined rank, the pooled
    log determinant is evaluated directly on the block-decoupled pooled
    sensitivity matrix ``[[diag(roots) @ V_inf.T, 0], [A_inf, A_E]]`` via
    ``log det(A_E.T @ A_E) + log det(B_inf.T @ B_inf)``, where
    ``B_inf = [diag(roots) @ V_inf.T; Q_perp.T @ A_inf]`` and ``Q_perp`` spans
    ``col(A_E)^perp``. Columns of ``Q_perp.T @ A_inf`` whose norm falls within
    modeled projection roundoff of their pre-projection 2-norm are zeroed to
    prevent cancellation noise from manufacturing spurious information. When
    no sub-rank candidate modes require truncation, ``B_inf`` is scored
    directly by column-equilibrated SVD; on the truncation path, ``proj_inf``
    is column-equilibrated before SVD so disparate column scales cannot
    corrupt small singular values.
    """
    new_rank = _certified_null_rank(
        normalized, basis, null_basis, informed, subspace_rtol,
        candidate_rank, rank_rtol)  # [-]
    combined_rank = len(roots) + new_rank  # [-]
    full_rank = len(roots) + null_basis.shape[1]  # [-]
    if new_rank < null_basis.shape[1]:
        return combined_rank, None

    # Exact set-aside block (~informed): zero top-right block decouples
    # exact-null columns via SVD of column-equilibrated A_E.
    exact_mask = ~informed
    num_exact = int(np.count_nonzero(exact_mask))  # [-]
    logdet_exact = 0.0  # log det in scaled units
    q_perp = None
    min_exact_sv = 1.0  # [-]
    if num_exact > 0:
        exact_rows = normalized[:, exact_mask]  # [-]
        exact_svd = _column_equilibrated_svd(exact_rows, full_matrices=True)
        if exact_svd is None:
            return full_rank - 1, None
        u_exact, s_exact, maxima_e, norms_e = exact_svd
        if s_exact.shape[0] < num_exact or not np.all(s_exact > 0):
            return full_rank - 1, None
        logdet_exact = float(2.0 * (
            np.log(s_exact).sum() + np.log(norms_e).sum()
            + np.log(maxima_e).sum()
        ))  # log det in scaled units
        q_perp = u_exact[:, num_exact:]  # [-]
        min_exact_sv = float(s_exact[num_exact - 1])  # [-]

    num_informed = int(np.count_nonzero(informed))  # [-]
    if num_informed == 0:
        return combined_rank, logdet_exact

    # Informed block: combine retained baseline sensitivity rows with the
    # exact-null-orthogonalized candidate rows in Jacobi-scaled coordinates.
    r_baseline = (roots[:, None] * basis[informed, :].T
                  if len(roots) > 0
                  else np.empty((0, num_informed), dtype=float))  # [-]
    inf_rows = normalized[:, informed]  # [-]
    max_inf_modes = max(0, candidate_rank - num_exact)  # [-]
    if q_perp is None:
        proj_inf = inf_rows  # [-]
    elif q_perp.shape[1] == 0 or max_inf_modes == 0:
        proj_inf = np.empty((0, num_informed), dtype=float)  # [-]
    else:
        proj_inf = q_perp.T @ inf_rows  # [-]
        # Suppress exact-null projection cancellation: columns whose residual
        # in col(A_E)^perp stays within modeled projection roundoff of their
        # pre-projection 2-norm carry no orthogonal signal (invariant to Q @ A).
        inf_max = np.max(np.abs(inf_rows), axis=0)  # [-]
        nonzero_inf = inf_max > 0
        if nonzero_inf.any():
            inf_norms = inf_max[nonzero_inf] * np.linalg.norm(
                inf_rows[:, nonzero_inf] / inf_max[nonzero_inf], axis=0)  # [-]
            proj_nz = proj_inf[:, nonzero_inf]  # [-]
            proj_max = np.max(np.abs(proj_nz), axis=0)  # [-]
            safe_max = np.where(proj_max > 0, proj_max, 1.0)  # [-]
            proj_norms = proj_max * np.linalg.norm(
                proj_nz / safe_max, axis=0)  # [-]
            proj_cutoff = (rank_rtol / min_exact_sv) * inf_norms  # [-]
            cancelled = np.zeros(num_informed, dtype=bool)
            cancelled[nonzero_inf] = proj_norms <= proj_cutoff
            if cancelled.any():
                proj_inf = proj_inf.copy()  # [-]
                proj_inf[:, cancelled] = 0.0

    if max_inf_modes <= 0 or proj_inf.size == 0 or not np.any(proj_inf != 0):
        logdet_inf = _column_equilibrated_logdet(r_baseline)
    elif max_inf_modes >= min(proj_inf.shape):
        # No extra sub-rank modes need truncation: direct column-equilibrated
        # SVD preserves both disparate column scales and observation invariance.
        pooled_std = (np.vstack([r_baseline, proj_inf])
                      if r_baseline.size else proj_inf)  # [-]
        logdet_inf = _column_equilibrated_logdet(pooled_std)
    else:
        # Truncation path: column-equilibrate nonzero columns of proj_inf
        # before SVD so disparate scales cannot corrupt small singular values.
        maxima_p = np.max(np.abs(proj_inf), axis=0)  # [-]
        observed_p = maxima_p > 0
        scaled_p = proj_inf[:, observed_p] / maxima_p[observed_p]  # [-]
        norms_p = np.linalg.norm(scaled_p, axis=0)  # [-]
        _, s_eq, vt_eq = np.linalg.svd(
            scaled_p / norms_p, full_matrices=True)  # [-], [-], [-]
        k_keep = min(len(s_eq), max_inf_modes)  # [-]
        if r_baseline.size:
            r_eq = r_baseline.copy()  # [-]
            # Divide in two steps to avoid overflow in maxima_p * norms_p.
            r_eq[:, observed_p] = (
                (r_eq[:, observed_p] / maxima_p[observed_p]) / norms_p
            ) @ vt_eq.T  # [-]
        else:
            r_eq = np.empty((0, num_informed), dtype=float)  # [-]
        cand_block = np.zeros((k_keep, num_informed), dtype=float)  # [-]
        obs_indices = np.flatnonzero(observed_p)
        cand_block[np.arange(k_keep), obs_indices[:k_keep]] = s_eq[:k_keep]
        pooled_eq = (np.vstack([r_eq, cand_block])
                     if r_eq.size else cand_block)  # [-]
        logdet_eq = _column_equilibrated_logdet(pooled_eq)
        if logdet_eq is None:
            logdet_inf = None
        else:
            log_d = float(2.0 * (np.log(maxima_p[observed_p]).sum()
                                 + np.log(norms_p).sum()))  # log det scale
            logdet_inf = logdet_eq + log_d

    if logdet_inf is None:
        return full_rank - 1, None
    return combined_rank, float(logdet_exact + logdet_inf)


def _whiten_sensitivities(
        candidate: CandidateExperiment, derivatives: Mapping[str, ArrayLike],
        fit: IdentifiabilityReport) -> np.ndarray:
    """Whiten aligned prospective derivatives for Fisher information.

    Parameters
    ----------
    candidate : CandidateExperiment
        Candidate with noise covariance in the declared observation order
        and noise units.
    derivatives : mapping
        Observation vectors keyed by fitted parameter name. Each entry is
        in [observation unit / parameter unit].
    fit : IdentifiabilityReport
        Accepted fit supplying the parameter order and, for relative noise,
        the residual mean square [weighted residual unit**2].

    Returns
    -------
    numpy.ndarray
        Whitened derivatives, shape (n_observations, n_parameters) with
        columns [1 / p_i] in fitted order.

    Raises
    ------
    ValueError
        If keys, observation vectors, covariance or relative noise
        declaration are invalid.
    FloatingPointError
        If whitening overflows.
    """
    if not isinstance(derivatives, Mapping) or set(derivatives) != set(
            fit.parameter_names):
        raise ValueError("Sensitivities must be keyed by exactly the fitted "
                         f"parameters {fit.parameter_names}")
    columns = [np.asarray(derivatives[name])  # [observation_i / p_j]
               for name in fit.parameter_names]
    if any(column.ndim != 1 or column.dtype.kind not in 'iuf' for column in columns):
        raise ValueError("Each sensitivity must be a real observation vector")
    jacobian = np.column_stack(columns).astype(float)  # [observation_i / p_j]
    if not jacobian.size or not np.isfinite(jacobian).all():
        raise ValueError("Sensitivities must be nonempty and finite")

    noise = _validate_noise_covariance(candidate.noise_covariance)  # [observation_i * observation_j]
    shape = (jacobian.shape[0],) * 2
    if noise.shape != shape:
        raise ValueError(f"Noise covariance must have shape {shape}; got {noise.shape}")
    if not isinstance(candidate.relative_noise, (bool, np.bool_)):
        raise ValueError("relative_noise must be a bool")
    if candidate.relative_noise and not fit.variance_scale_estimated:
        raise ValueError("Relative candidate noise requires an estimated "
                         "calibration variance scale")

    with np.errstate(over='raise', divide='raise', invalid='raise',
                     under='ignore'):
        # Apply the common scale to the Cholesky factor via its square root
        # to avoid forming a second, physically scaled covariance matrix.
        try:
            factor = np.linalg.cholesky(noise)  # [observation_i], divided by sqrt(s2) if relative
        except np.linalg.LinAlgError as error:
            raise ValueError("Noise covariance must be positive definite") from error
        if candidate.relative_noise:
            factor *= np.sqrt(fit.residual_mean_square)  # [observation_i]
        return np.linalg.solve(factor, jacobian)


def _fitted_fisher_information(fit: IdentifiabilityReport) -> np.ndarray:
    """Read the absolute Fisher matrix from a converged local fit.

    Parameters
    ----------
    fit : IdentifiabilityReport
        Calibration report containing accepted parameter estimates [p_i]
        and the measurement noise assumption.

    Returns
    -------
    numpy.ndarray
        Fisher information with entries [1 / (p_i * p_j)].

    Raises
    ------
    ValueError
        If the fit has unconfirmed convergence, non-finite parameters or
        unavailable Fisher information.
    """
    if not isinstance(fit, IdentifiabilityReport):
        raise ValueError("fit must be an IdentifiabilityReport from the fitted model")
    success = None if fit.convergence is None else fit.convergence.get('success')
    if not isinstance(success, (bool, np.bool_)) or not success:
        raise ValueError("Experiment design requires a fit with reported convergence")
    fisher = fit.fisher_information  # [1 / (p_i * p_j)]
    if not np.isfinite(fisher).all():
        raise ValueError("Calibration Fisher information is unavailable. Check "
                         "the fit sensitivities and the residual variance scale")
    if not np.isfinite(fit.estimates).all():
        raise ValueError("Accepted calibration parameters must be finite")
    return fisher


def pydex_prior(fit: IdentifiabilityReport) -> tuple[np.ndarray, np.ndarray]:
    """Prepare the fitted information for PyDex's set_prior_fim.

    Parameters
    ----------
    fit : IdentifiabilityReport
        Converged calibration with a physically meaningful noise model.
        The nominal parameter estimates must be finite and nonzero.

    Returns
    -------
    normalized_fisher : numpy.ndarray
        Fisher information in PyDex's parameter-relative coordinates [-],
        shape (n_parameters, n_parameters). Entry (i, j) is the calibrated
        Fisher matrix entry multiplied by the product of estimates i and j.
    model_parameters : numpy.ndarray
        A copy of the accepted nominal values, shape (n_parameters,), in
        fitted name order and fitted units [p_i].

    Raises
    ------
    ValueError
        If Fisher information or convergence is unavailable, estimates
        are invalid or zero, or the normalized Fisher matrix overflows.

    Notes
    -----
    Use the same parameter order, units and nominal values for the PyDex
    simulator and model_parameters. This follows the public normalization
    contract of Salvador García-Muñoz's PyDex fork (see the experiment
    design guide for the verified revision). The application imports PyDex.
    """
    fisher = _fitted_fisher_information(fit)  # [1 / (p_i * p_j)]
    estimates = fit.estimates.copy()  # [p_i]
    if np.any(estimates == 0):
        raise ValueError("PyDex's parameter-relative prior requires nonzero estimates")
    with np.errstate(over='ignore', invalid='ignore'):
        normalized = (fisher * estimates[:, None]) * estimates  # [-]
    if not np.isfinite(normalized).all():
        raise ValueError("PyDex's normalized Fisher information must be finite")
    # Use one triangle for bitwise symmetry after sequential multiplication.
    lower = np.tril(normalized)  # [-]
    return lower + np.tril(normalized, k=-1).T, estimates


def rank_experiments(
        fit: IdentifiabilityReport, candidates: Sequence[CandidateExperiment],
        *, parameter_units: Mapping[str, str],
        criterion: Literal['D-optimal'] = 'D-optimal') -> ExperimentDesignReport:
    """Rank a finite set of feasible next experiments at an accepted fit.

    Parameters
    ----------
    fit : IdentifiabilityReport
        Fitted model's local calibration report from
        ParameterEstimation.get_identifiability. Use a converged fit and
        specify whether its noise weights are absolute or have an estimated
        common variance scale when creating the report.
    candidates : sequence of CandidateExperiment
        Nonempty, finite candidate set with unique, nonempty names. Supply
        only controls and sampling schedules that satisfy case constraints.
    parameter_units : mapping of str to str
        Unit for each fitted name, using the same units and parameterization
        as the fit and the candidate derivatives. Use '[-]' for a
        dimensionless parameter.
    criterion : {'D-optimal'}, optional
        Maximize the log determinant of the pooled Fisher information.

    Returns
    -------
    ExperimentDesignReport
        Reproducible ordering, candidate information and ranks, predicted
        information gains where defined, and failure diagnostics.

    Raises
    ------
    ValueError
        If the criterion, fit convergence, Fisher information, unit keys,
        or candidate names or collection are invalid.

    Notes
    -----
    NumPy evaluates each supplied candidate once. Its whitened sensitivity
    Gram matrix is added to fit.fisher_information, which already converts
    estimated-scale calibration weights to Fisher information. The
    prospective errors are independent of the calibration observations.
    Covariance is treated as fixed at the accepted point. For relative
    noise the estimated calibration scale is held fixed. Numeric scores
    use a common coordinate system, so consistent parameter-unit changes
    shift every full-rank score by the same constant.

    The calibration noise model must give its Fisher information physical
    meaning. Use declared uncertainties or a measurement covariance for
    heterogeneous units. Identity weighting with an estimated scale assumes
    commensurate calibration outputs with one shared residual variance.
    Absolute identity weighting assumes unit variance in the recorded units.

    Baseline rank aligns with ``fit``'s identifiability verdict. Parameters
    in ``fit.zero_information`` or ``fit.unresolved_parameters`` are set
    aside as exact null coordinate axes. On the remaining informed block,
    directions are retained only when their Jacobi-scaled eigenvalues exceed
    both the Gram-matrix roundoff cutoff (``eps * n_obs * lambda_max``) and
    ``fit.resolution_floor**2``, capped at the number of directions resolved
    by ``fit``. Prospective rank uses the SVD cutoff of machine epsilon times
    the larger dimension of the scaled sensitivity matrix. For a singular or
    partially unresolved baseline, the score is the pooled log determinant
    with untrustworthy baseline directions discarded. Rank repair is
    certified invariantly to orthogonal observation transformations by
    combining (i) exact decoupling of set-aside coordinates from correlated
    null directions, (ii) principal-angle separation between resolved
    candidate row subspaces and the retained baseline subspace against a
    modeled bound combining Davis–Kahan Gram roundoff and Wedin
    ``sin(theta)`` uncertainty from ``fit.resolution_floor``, and (iii) the
    Sylvester rank bound, which preserves independently full-rank candidates
    even when ``subspace_rtol`` saturates at one (while single-direction
    repair is withheld at saturation). For a full-rank
    baseline, the determinant lemma scores resolved candidate modes in
    baseline-whitened coordinates, and ``log_information_gain`` is published
    only when ``fit.identifiable`` is True.

    The score is a local forecast of information. Numerical rank alone
    cannot establish practical identifiability. Consult the fit's
    unresolved directions and active bounds, and validate sensitivities
    over the candidate domain before interpreting a precision forecast.
    """
    if criterion != 'D-optimal':
        raise ValueError("criterion must be 'D-optimal'")
    baseline = _fitted_fisher_information(fit)  # [1 / (p_i * p_j)]
    names = fit.parameter_names
    if not isinstance(parameter_units, Mapping) or set(parameter_units) != set(names) or any(
            not isinstance(unit, str) or not unit.strip()
            for unit in parameter_units.values()):
        raise ValueError(f"Provide a unit for each fitted parameter {names}")
    if (not isinstance(candidates, Sequence) or not candidates
            or any(not isinstance(candidate, CandidateExperiment) for candidate in candidates)):
        raise ValueError("Supply a nonempty sequence of candidate experiments")
    candidate_names = [candidate.name for candidate in candidates]
    if any(not isinstance(name, str) or not name.strip()
           for name in candidate_names) or len(set(candidate_names)) != len(candidates):
        raise ValueError("Candidates must have unique, nonempty names")

    if fit.degrees_of_freedom <= 0:
        raise ValueError("Calibration requires more observed entries than fitted parameters")
    resolution_floor = float(fit.resolution_floor)  # [-]
    if not np.isfinite(resolution_floor) or resolution_floor < 0:
        raise ValueError("Calibration resolution_floor must be finite and nonnegative")
    baseline_count = fit.degrees_of_freedom + len(names)  # [-]
    diagonal = np.diag(baseline)  # [1 / p_i**2]
    set_aside = set(fit.zero_information) | set(fit.unresolved_parameters)
    informed = (diagonal > 0) & np.array([name not in set_aside for name in names])
    # For a set-aside parameter (zero information or swamped by sensitivity
    # error), keep its exact unit coordinate with one reciprocal fitted unit.
    scale = np.sqrt(np.where(informed, diagonal, 1.0))  # [1 / p_i]
    eigenvalues = np.zeros(len(names))  # [-]
    vectors = np.eye(len(names))  # [-]
    num_informed = int(np.count_nonzero(informed))  # [-]
    gram_cutoff = 0.0  # [-]
    if num_informed > 0:
        informed_block = np.ix_(informed, informed)
        informed_scale = scale[informed]  # [1 / p_i]
        scaled = baseline[informed_block] / informed_scale[:, None] / informed_scale  # [-]
        block_values, block_vectors = np.linalg.eigh((scaled + scaled.T) / 2)  # [-], [-]
        # Keep set-aside coordinates separate from correlated null directions
        # even when their eigenvalues coincide. Their directions are exact.
        eigenvalues[informed] = block_values
        vectors[informed_block] = block_vectors
        gram_cutoff = (np.finfo(float).eps * baseline_count
                       * max(0.0, float(block_values.max())))  # [-]
    # Retain only informed directions strictly above both the Gram-matrix
    # roundoff cutoff and the fit's sensitivity resolution floor (comparing
    # square roots avoids overflow in resolution_floor**2).
    retained = (informed
                & (eigenvalues > gram_cutoff)
                & (np.sqrt(np.maximum(eigenvalues, 0.0)) > resolution_floor))
    # Cap retained count at the fit's own SVD-resolved count so Gram-matrix
    # roundoff cannot classify an unresolved fit direction as resolved.
    fit_resolved = max(0, len(names) - len(fit.unresolved_directions))  # [-]
    if int(np.count_nonzero(retained)) > fit_resolved:
        retained_indices = np.flatnonzero(retained)
        drop_count = len(retained_indices) - fit_resolved  # [-]
        smallest = retained_indices[
            np.argsort(eigenvalues[retained_indices])[:drop_count]]
        retained[smallest] = False
    roots = np.sqrt(eigenvalues[retained])  # [-]
    basis = vectors[:, retained]  # [-]
    null_basis = vectors[:, ~retained]  # [-]
    baseline_rank = len(roots)  # [-]
    subspace_rtol = 0.0  # [-]
    discarded_informed = informed & ~retained
    if baseline_rank > 0 and discarded_informed.any():
        # Combine a modeled Davis-Kahan Gram-roundoff scale (eta / (g - eta))
        # and Wedin sin(theta) sensitivity perturbation
        # (delta / (a - b - delta), Cai & Zhang 2018 Sec. 2.3; Golub & Van
        # Loan 2013 Thm. 8.6.5) for the informed block's correlated subspaces.
        lambda_min = float(eigenvalues[retained].min())  # [-]
        lambda_null = max(0.0, float(eigenvalues[discarded_informed].max()))  # [-]
        gram_gap = lambda_min - lambda_null - gram_cutoff  # [-]
        gram_angle = (1.0 if gram_gap <= 0
                      else min(1.0, gram_cutoff / gram_gap))  # [-]
        # Prefer the report's direct SVD singular values when the informed
        # block matches the report's kept rows (no diagonal underflow).
        expected_kept = len(names) - len(set_aside)  # [-]
        fit_singular = fit.singular_values[:num_informed]  # [-]
        if (num_informed == expected_kept
                and len(fit_singular) == num_informed
                and np.isfinite(fit_singular).all()
                and baseline_rank < num_informed):
            sigma_min = float(fit_singular[baseline_rank - 1])  # [-]
            sigma_null = float(fit_singular[baseline_rank])  # [-]
        else:
            sigma_min = float(np.sqrt(max(0.0, lambda_min - gram_cutoff)))  # [-]
            sigma_null = float(np.sqrt(lambda_null + gram_cutoff))  # [-]
        sv_gap = sigma_min - sigma_null - resolution_floor  # [-]
        sensitivity_angle = (
            0.0 if resolution_floor == 0
            else 1.0 if sv_gap <= 0
            else min(1.0, resolution_floor / sv_gap)
        )  # [-]
        subspace_rtol = min(1.0, gram_angle + sensitivity_angle)  # [-]
    scale_score = 2 * np.log(scale).sum()  # log det coordinate factor
    baseline_score = 2 * np.log(roots).sum() + scale_score  # log det
    estimates = MappingProxyType(dict(zip(names, map(float, fit.estimates))))  # [p_i]

    results = []
    for candidate in candidates:
        try:
            derivatives = candidate.sensitivities(estimates)  # [observation_i / p_j]
        except Exception as error:
            # Candidate callbacks define domain and simulator failures.
            results.append(CandidateEvaluation(
                candidate.name, 'failed',
                diagnostic=f"Sensitivity evaluation: {type(error).__name__}: {error}"))
            continue

        try:
            whitened = _whiten_sensitivities(candidate, derivatives, fit)  # [1 / p_i]
            with np.errstate(over='raise', invalid='raise'):
                added = whitened.T @ whitened  # [1 / (p_i * p_j)]
                candidate_rtol = np.finfo(float).eps * max(whitened.shape)  # [-]
                candidate_rank, _ = _rank_and_score(whitened, candidate_rtol)  # [-]
                normalized = whitened / scale  # [-]
                gain = None  # [-], undefined unless baseline is full rank and identifiable
                if baseline_rank == len(names):
                    combined_rank = baseline_rank  # [-], adding PSD preserves rank
                    raw_gain = _log_gain((normalized @ basis) / roots, candidate_rank)  # [-]
                    gain = raw_gain if fit.identifiable else None  # [-]
                    score = float(baseline_score + raw_gain)  # log det
                else:
                    combined_rank, pooled_scaled = _rank_repair(
                        normalized, basis, roots, null_basis, informed, subspace_rtol,
                        candidate_rank, candidate_rtol)  # [-], log det
                    score = (None if pooled_scaled is None
                             else float(scale_score + pooled_scaled))
        except (TypeError, ValueError, np.linalg.LinAlgError,
                FloatingPointError, OverflowError) as error:
            results.append(CandidateEvaluation(
                candidate.name, 'failed',
                diagnostic=f"Candidate information: {type(error).__name__}: {error}"))
            continue

        added.setflags(write=False)
        if score is None:
            results.append(CandidateEvaluation(
                candidate.name, 'rank_deficient', added, candidate_rank,
                combined_rank, diagnostic="Pooled information is rank deficient"))
        else:
            results.append(CandidateEvaluation(
                candidate.name, 'ranked', added, candidate_rank,
                combined_rank, score, gain))

    status_order = {'ranked': 0, 'rank_deficient': 1, 'failed': 2}
    results.sort(key=lambda result: (
        status_order[result.status],
        -result.log_information_gain if result.log_information_gain is not None
        else -(result.score or 0), result.name))
    return ExperimentDesignReport(fit, tuple(parameter_units[name] for name in names),
                                  criterion, baseline_rank, tuple(results))
