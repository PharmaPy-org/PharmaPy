"""Crystal size distributions between a sizing instrument and a population balance.

A sizing instrument reports the share of the crystal volume in each size
class. A population balance starts from moments, or from a number density on
a size grid, and returns the same. Both are handled here as crystal volume in
size cells, with every crystal of a cell counted at the size of its node.
That is the rule of ``PharmaPy.Mechanisms.OneDFVMMechanism``, so a seed built
here holds exactly the crystal volume it was given. Sizes are in micrometers,
as the population balances take them.
"""
from __future__ import annotations

import numpy as np
from scipy.special import ndtr

from PharmaPy.Errors import PharmaPyValueError
from PharmaPy.PATReaders import rebin_matrix

CUBIC_MICROMETERS_PER_CUBIC_METER = 1e18  # [um**3/m**3], exact
# Relative spread of the node spacing below which a grid counts as uniform;
# the value OneDFVMMechanism uses, so that both choose the same cells.
UNIFORM_GRID_TOLERANCE = 1e-8  # [-]
# The crystal volume is shape_factor * mu_3, so the default holds orders 0 to 3.
VOLUME_MOMENT_ORDER = 3  # [-]
DEFAULT_MOMENT_COUNT = VOLUME_MOMENT_ORDER + 1  # [-]


def _check_positive(value: float, name: str) -> None:
    """Check that a scalar is finite and positive.

    Parameters
    ----------
    value : float
        The scalar.
    name : str
        Its name, for the message.

    Raises
    ------
    PharmaPyValueError
        If ``value`` is not a finite positive number.
    """
    if not np.isfinite(value) or value <= 0:
        raise PharmaPyValueError(
            f"{name} must be finite and positive; got {value}.")


def _checked_sizes(sizes) -> np.ndarray:
    """Return node sizes as an array after checking them.

    Parameters
    ----------
    sizes : array-like
        Node sizes [um], shape ``(n_cells,)``.

    Returns
    -------
    numpy.ndarray
        The sizes [um], shape ``(n_cells,)``.

    Raises
    ------
    PharmaPyValueError
        If the sizes are not one-dimensional, finite and positive.
    """
    sizes = np.asarray(sizes, dtype=float)
    if (sizes.ndim != 1 or sizes.size == 0 or not np.all(np.isfinite(sizes))
            or np.any(sizes <= 0)):
        raise PharmaPyValueError(
            "Sizes must be a one-dimensional array of finite positive "
            "values.")
    return sizes


def _crystals_in_cells(sizes, volume_fractions, crystal_volume: float,
                       shape_factor: float) -> tuple[np.ndarray, np.ndarray]:
    """Return the number of crystals that holds the volume of each cell.

    Parameters
    ----------
    sizes : array-like
        Node sizes [um], shape ``(n_cells,)``.
    volume_fractions : array-like
        Relative crystal volume in each cell, in any unit, shape
        ``(n_cells,)``.
    crystal_volume : float
        Volume of all crystals [m**3], or [m**3/m**3] per slurry volume.
    shape_factor : float
        Crystal volume over the cube of the characteristic length [-].

    Returns
    -------
    sizes : numpy.ndarray
        The checked sizes [um], shape ``(n_cells,)``.
    crystals : numpy.ndarray
        Crystals in each cell [#], or [#/m**3] per slurry volume, shape
        ``(n_cells,)``: the volume of the cell over the volume
        ``shape_factor * size**3`` of one crystal.

    Raises
    ------
    PharmaPyValueError
        If the sizes are invalid, the fractions do not match them, are
        negative or sum to zero, or a scalar is not positive.
    """
    sizes = _checked_sizes(sizes)
    volume_fractions = np.asarray(volume_fractions, dtype=float)
    _check_positive(crystal_volume, "crystal_volume")
    _check_positive(shape_factor, "shape_factor")
    if (volume_fractions.shape != sizes.shape
            or not np.all(np.isfinite(volume_fractions))
            or np.any(volume_fractions < 0) or volume_fractions.sum() <= 0):
        raise PharmaPyValueError(
            f"Volume fractions of shape {volume_fractions.shape} must be "
            f"finite, not negative, not all zero, and one per size "
            f"({sizes.size}).")
    cell_volume = (volume_fractions / volume_fractions.sum() * crystal_volume
                   * CUBIC_MICROMETERS_PER_CUBIC_METER)  # [um**3]
    return sizes, cell_volume / (shape_factor * sizes ** 3)


def cell_faces(sizes) -> np.ndarray:
    """Return the faces of the size cells around the nodes of a grid.

    Parameters
    ----------
    sizes : array-like
        Nodes [um], shape ``(n_cells,)``, positive and strictly increasing,
        at least two.

    Returns
    -------
    numpy.ndarray
        Faces [um], shape ``(n_cells + 1,)``. On a uniform grid they lie
        midway between nodes. On any other grid they lie at the geometric
        mean of neighboring nodes, and the two outer faces continue with the
        ratio of the first two nodes.

    Raises
    ------
    PharmaPyValueError
        If the nodes are fewer than two, not positive or not increasing.

    Notes
    -----
    These are the cells of ``OneDFVMMechanism``: ``numpy.diff`` of the
    result is its cell width. The first face of a uniform grid may be zero
    or negative.
    """
    sizes = _checked_sizes(sizes)
    if sizes.size < 2 or np.any(np.diff(sizes) <= 0):
        raise PharmaPyValueError(
            "A size grid needs at least two strictly increasing nodes.")
    spacing = np.diff(sizes)  # [um]
    if np.allclose(spacing, spacing[0], rtol=UNIFORM_GRID_TOLERANCE):
        return sizes[0] + spacing[0] * (np.arange(sizes.size + 1) - 0.5)
    ratio = sizes[1] / sizes[0]  # [-]
    interior = np.sqrt(sizes[1:] * sizes[:-1])  # [um]
    return np.concatenate(([interior[0] / ratio], interior,
                           [interior[-1] * ratio]))


def rebin_volume(volume, source_faces, target_faces) -> np.ndarray:
    """Move crystal volume from one set of size cells to another.

    Parameters
    ----------
    volume : array-like
        Crystal volume in each source cell, in any unit, shape
        ``(n_source,)`` or ``(n_rows, n_source)``.
    source_faces, target_faces : array-like
        Cell faces [um], shapes ``(n_source + 1,)`` and ``(n_target + 1,)``,
        strictly increasing.

    Returns
    -------
    numpy.ndarray
        Volume in each target cell, in the unit of ``volume``, shape
        ``(n_target,)`` or ``(n_rows, n_target)``.

    Raises
    ------
    PharmaPyValueError
        If the volume does not have one value per source cell.
    ValueError
        If either set of faces is not strictly increasing.

    Notes
    -----
    ASSUMPTION: the volume of a cell is spread evenly over its sizes, so a
    cell is split in proportion to the overlapping length
    (``PharmaPy.PATReaders.rebin_matrix``). Volume inside the target range is
    conserved. Volume outside it is dropped; the sum of the result shows how
    much was kept.
    """
    volume = np.asarray(volume, dtype=float)
    matrix = rebin_matrix(source_faces, target_faces)  # [-]
    if volume.ndim not in (1, 2) or volume.shape[-1] != matrix.shape[0]:
        raise PharmaPyValueError(
            f"Volume of shape {volume.shape} does not have one value for "
            f"each of {matrix.shape[0]} source cells.")
    return volume @ matrix


def lognormal_volume_fractions(faces, median: float,
                               geometric_deviation: float) -> np.ndarray:
    """Return the share of the crystal volume in each cell for a lognormal.

    Parameters
    ----------
    faces : array-like
        Cell faces [um], shape ``(n_cells + 1,)``, strictly increasing.
    median : float
        Size below which half of the crystal volume lies [um].
    geometric_deviation : float
        Geometric standard deviation of the volume distribution [-], above
        one: the standard deviation of ln(size) is its logarithm.

    Returns
    -------
    numpy.ndarray
        Share of the crystal volume in each cell [-], shape ``(n_cells,)``:
        the difference of the cumulative distribution between its faces. The
        shares sum to less than one when the cells do not cover the
        distribution.

    Raises
    ------
    PharmaPyValueError
        If the faces are not strictly increasing, the median is not positive
        or the geometric deviation is not above one.
    """
    faces = np.asarray(faces, dtype=float)
    _check_positive(median, "median")
    if not np.isfinite(geometric_deviation) or geometric_deviation <= 1:
        raise PharmaPyValueError(
            "geometric_deviation must be finite and above one; got "
            f"{geometric_deviation}.")
    if faces.ndim != 1 or faces.size < 2 or not np.all(np.diff(faces) > 0):
        raise PharmaPyValueError(
            "Faces must be a one-dimensional, strictly increasing array.")
    log_deviation = np.log(geometric_deviation)  # [-]
    cumulative = np.zeros(faces.shape)  # [-]; nothing lies below size zero
    positive = faces > 0
    cumulative[positive] = ndtr(
        (np.log(faces[positive]) - np.log(median)) / log_deviation)
    return np.diff(cumulative)


def lognormal_moments(median: float, geometric_deviation: float,
                      crystal_volume: float, shape_factor: float,
                      moment_count: int = DEFAULT_MOMENT_COUNT) -> np.ndarray:
    """Return the moments of crystals whose volume distribution is lognormal.

    Parameters
    ----------
    median : float
        Size below which half of the crystal volume lies [um].
    geometric_deviation : float
        Geometric standard deviation of the volume distribution [-], above
        one.
    crystal_volume : float
        Volume of all crystals [m**3], or [m**3/m**3] per slurry volume.
    shape_factor : float
        Crystal volume over the cube of the characteristic length [-].
    moment_count : int, optional
        Number of moments, orders 0 to ``moment_count - 1``. Default 4.

    Returns
    -------
    numpy.ndarray
        Moments of the number distribution, order k in [um**k] on the basis
        of ``crystal_volume``, shape ``(moment_count,)``, with
        ``shape_factor * mu_3`` equal to the crystal volume.

    Raises
    ------
    PharmaPyValueError
        If a scalar is not positive, the geometric deviation is not above
        one or no moment is asked for.

    Notes
    -----
    With s the standard deviation of ln(size), a lognormal volume
    distribution has a lognormal number distribution of the same s and of
    median ``median * exp(-3 s**2)``, whose moment k over moment 0 is
    ``exp(k ln(number median) + k**2 s**2 / 2)``.
    """
    _check_positive(median, "median")
    _check_positive(crystal_volume, "crystal_volume")
    _check_positive(shape_factor, "shape_factor")
    if not np.isfinite(geometric_deviation) or geometric_deviation <= 1:
        raise PharmaPyValueError(
            "geometric_deviation must be finite and above one; got "
            f"{geometric_deviation}.")
    if moment_count < 1:
        raise PharmaPyValueError(
            f"At least one moment is needed; got {moment_count}.")
    log_variance = np.log(geometric_deviation) ** 2  # [-]
    # Order 3 is always needed: it fixes the number of crystals.
    orders = np.arange(max(moment_count, VOLUME_MOMENT_ORDER + 1))
    per_crystal = np.exp(orders * (np.log(median) - 3 * log_variance)
                         + orders ** 2 * log_variance / 2)  # [um**k]
    crystals = (crystal_volume * CUBIC_MICROMETERS_PER_CUBIC_METER
                / (shape_factor * per_crystal[VOLUME_MOMENT_ORDER]))  # [#]
    return (crystals * per_crystal)[:moment_count]


def moments_from_volume(sizes, volume_fractions, crystal_volume: float,
                        shape_factor: float,
                        moment_count: int = DEFAULT_MOMENT_COUNT
                        ) -> np.ndarray:
    """Return the moments of crystals from their volume in size classes.

    Parameters
    ----------
    sizes : array-like
        Size of each class [um], shape ``(n_classes,)``, positive. One class
        describes crystals of a single size.
    volume_fractions : array-like
        Relative crystal volume in each class, shape ``(n_classes,)``, as
        fractions, percent or any common unit; only their ratios are used.
    crystal_volume : float
        Volume of all crystals [m**3], or [m**3/m**3] per slurry volume: the
        crystal mass over the crystal density.
    shape_factor : float
        Crystal volume over the cube of the characteristic length [-].
    moment_count : int, optional
        Number of moments, orders 0 to ``moment_count - 1``. Default 4.

    Returns
    -------
    numpy.ndarray
        Moments of the number distribution, order k in [um**k] on the basis
        of ``crystal_volume``, shape ``(moment_count,)``, with
        ``shape_factor * mu_3`` equal to the crystal volume.

    Raises
    ------
    PharmaPyValueError
        If the sizes or fractions are invalid, a scalar is not positive or no
        moment is asked for.

    Notes
    -----
    ASSUMPTION: every crystal of a class has the size of that class.
    """
    if moment_count < 1:
        raise PharmaPyValueError(
            f"At least one moment is needed; got {moment_count}.")
    sizes, crystals = _crystals_in_cells(sizes, volume_fractions,
                                         crystal_volume, shape_factor)
    return crystals @ sizes[:, np.newaxis] ** np.arange(moment_count)


def number_density_from_volume(sizes, volume_fractions, crystal_volume: float,
                               shape_factor: float) -> np.ndarray:
    """Return the number density on a size grid from the volume in its cells.

    Parameters
    ----------
    sizes : array-like
        Grid nodes [um], shape ``(n_cells,)``, positive and strictly
        increasing: the ``x_grid`` of ``OneDFVMMechanism``.
    volume_fractions : array-like
        Relative crystal volume in each cell of `cell_faces`, shape
        ``(n_cells,)``; only their ratios are used.
    crystal_volume : float
        Volume of all crystals per slurry volume [m**3/m**3], or their total
        volume [m**3].
    shape_factor : float
        Crystal volume over the cube of the characteristic length [-].

    Returns
    -------
    numpy.ndarray
        Number density [#/(um m**3 slurry)], or [#/um] for a total volume,
        shape ``(n_cells,)``: the ``distrib_init`` of ``OneDFVMMechanism``.
        Summed over the cells as that mechanism does, ``shape_factor * mu_3``
        is the crystal volume.

    Raises
    ------
    PharmaPyValueError
        If the grid or the fractions are invalid or a scalar is not positive.
    """
    widths = np.diff(cell_faces(sizes))  # [um]
    _, crystals = _crystals_in_cells(sizes, volume_fractions, crystal_volume,
                                     shape_factor)
    return crystals / widths


def volume_fractions_in_classes(sizes, number_density,
                                class_faces) -> np.ndarray:
    """Predict the share of the crystal volume in each class of an instrument.

    Parameters
    ----------
    sizes : array-like
        Grid nodes [um], shape ``(n_cells,)``, positive and strictly
        increasing.
    number_density : array-like
        Number density on the grid, [#/(um m**3 slurry)] or any multiple,
        shape ``(n_cells,)`` or ``(n_times, n_cells)``.
    class_faces : array-like
        Faces of the instrument's size classes [um], shape
        ``(n_classes + 1,)``, strictly increasing. ``cell_faces(sizes)``
        gives the shares in the grid's own cells.

    Returns
    -------
    numpy.ndarray
        Share of the crystal volume in each class [-], shape ``(n_classes,)``
        or ``(n_times, n_classes)``. The shares sum to less than one when
        crystals lie outside the classes, and are NaN where there are no
        crystals.

    Raises
    ------
    PharmaPyValueError
        If the grid is invalid or the density does not have one value per
        cell.
    ValueError
        If the class faces are not strictly increasing.

    Notes
    -----
    The volume of a cell is its crystals at the size of the node, as in
    `number_density_from_volume`, and is moved to the classes by
    `rebin_volume`. The shape factor cancels.
    """
    faces = cell_faces(sizes)  # [um]
    sizes = np.asarray(sizes, dtype=float)
    number_density = np.asarray(number_density, dtype=float)
    if (number_density.ndim not in (1, 2)
            or number_density.shape[-1] != sizes.size):
        raise PharmaPyValueError(
            f"Number density of shape {number_density.shape} does not have "
            f"one value for each of {sizes.size} cells.")
    cell_volume = number_density * sizes ** 3 * np.diff(faces)  # [um**3] x k
    total = cell_volume.sum(axis=-1, keepdims=True)
    in_classes = rebin_volume(cell_volume, faces, class_faces)
    return np.divide(in_classes, total,
                     out=np.full(in_classes.shape, np.nan), where=total > 0)
