"""Read the measured size distributions of Figure 6 of Leeming et al. 2023 from the figure image.

Usage::

    python digitize_figure6.py "<figure image>" "<output folder>" ["<check image>"]

The figure image is the 1500 x 595 pixel picture embedded on page 11074 of the
article PDF (Ind. Eng. Chem. Res. 2023, 62, 11067, CC BY 4.0). It is not in the
repository. Panel (a) holds the sieved seed and the products of runs A and D,
panel (b) the milled seed and the products of runs B, C and E, as volume percent
per size class against the circle-equivalent diameter on a logarithmic axis. The
script writes one text table per curve, with a row of titles and a row of units.
With a third argument it also draws the points it read over the image.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

# Pixel geometry of the two panels, found as the unbroken dark column of each
# vertical axis and the dark tick marks under each horizontal axis: column of
# the 10 um and of the 1000 um tick, row of the top and of the bottom end of
# the vertical axis, and the percent value at the top end (from the tick
# labels; the bottom end is zero).
PANELS = {
    "a": {"columns": (95.5, 710.5), "rows": (13.0, 504.0), "top_percent": 3.0,
          "legend": (110, 360, 8, 160), "curves": {"seed_sieved": "black", "run_a_product": "blue", "run_d_product": "red"}},
    "b": {"columns": (854.5, 1469.5), "rows": (12.0, 503.0), "top_percent": 2.0,
          "legend": (868, 1118, 8, 178), "curves": {"seed_milled": "black", "run_b_product": "blue", "run_c_product": "red",
                                                     "run_e_product": "green"}},
}
LEFT_SIZE, RIGHT_SIZE = 10.0, 1000.0  # [um] sizes at the two tick columns
# Rows above this hold the panel label "(a)" or "(b)"; no curve reaches them
# where the label stands, so dark pixels there are not a curve.
LABEL_ROWS = 60  # [pixel]
LABEL_COLUMNS_FROM_RIGHT = 110  # [pixel] width of the label area at the right end of a panel
# Sizes of the tables written: 120 classes with equal ratio between 10 and 1000 um,
# finer than the 0.33 % in size that one image column spans is not needed.
TABLE_SIZES = np.geomspace(LEFT_SIZE, RIGHT_SIZE, 121)  # [um]


def colour_masks(image: np.ndarray) -> dict[str, np.ndarray]:
    """Return the pixels of each line colour.

    Parameters
    ----------
    image : numpy.ndarray
        Figure image, red, green and blue on a 0 to 1 scale [-], shape
        ``(n_rows, n_columns, 3)``.

    Returns
    -------
    dict
        ``{colour name: boolean mask of shape (n_rows, n_columns)}`` for black,
        blue, red and green. The limits were chosen by inspection of the
        image, whose line colours are (0, 0, 0), (0.35, 0.6, 0.85), (1, 0, 0)
        and (0, 0.7, 0.3).
    """
    red, green, blue = image[:, :, 0], image[:, :, 1], image[:, :, 2]
    return {
        "black": (red < 0.35) & (green < 0.35) & (blue < 0.35),
        "blue": (blue > 0.7) & (red < 0.55) & (green > 0.45) & (green < 0.8),
        "red": (red > 0.8) & (green < 0.35) & (blue < 0.35),
        "green": (green > 0.5) & (red < 0.3) & (blue < 0.5),
    }


def read_curve(mask: np.ndarray, panel: dict) -> tuple[np.ndarray, np.ndarray]:
    """Read one curve of one panel.

    Parameters
    ----------
    mask : numpy.ndarray
        Pixels of the curve's colour, shape ``(n_rows, n_columns)``.
    panel : dict
        Geometry of the panel, an entry of ``PANELS``.

    Returns
    -------
    size : numpy.ndarray
        Circle-equivalent diameter [um] of every image column that holds the
        curve, increasing.
    percent : numpy.ndarray
        Volume percent per size class of the figure [%] at those sizes.
    """
    (left, right), (top, bottom) = panel["columns"], panel["rows"]
    box_left, box_right, box_top, box_bottom = panel["legend"]
    sizes, values = [], []
    for column in range(int(np.ceil(left)) + 2, int(right) + 1):
        rows = np.flatnonzero(mask[int(top):int(bottom) + 1, column]) + int(top)
        if box_left <= column <= box_right:
            rows = rows[(rows < box_top) | (rows > box_bottom)]  # the legend shows a sample of every line
        if column > right - LABEL_COLUMNS_FROM_RIGHT:
            rows = rows[rows > LABEL_ROWS]
        if rows.size:
            sizes.append(LEFT_SIZE * (RIGHT_SIZE / LEFT_SIZE) ** ((column - left) / (right - left)))
            values.append(panel["top_percent"] * (bottom - rows.mean()) / (bottom - top))
    return np.array(sizes), np.array(values)


def on_table_sizes(size: np.ndarray, percent: np.ndarray) -> np.ndarray:
    """Put a curve on the common sizes of the tables.

    Parameters
    ----------
    size : numpy.ndarray
        Sizes read from the image [um], increasing.
    percent : numpy.ndarray
        Volume percent at those sizes [%].

    Returns
    -------
    numpy.ndarray
        Volume percent [%] at ``TABLE_SIZES``, interpolated in the logarithm of
        the size and never negative. Where a curve is hidden behind another
        one the interpolation bridges the gap; outside the sizes read it is
        zero.
    """
    values = np.interp(np.log(TABLE_SIZES), np.log(size), percent, left=0.0, right=0.0)
    return np.clip(values, 0.0, None)


def main(arguments: list[str]) -> None:
    """Digitize the seven curves and write one table each.

    Parameters
    ----------
    arguments : list of str
        The figure image, the output folder and, optionally, a file for a
        picture of the points read, drawn over the image.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.image
    import matplotlib.pyplot as plt

    image = matplotlib.image.imread(arguments[0])[:, :, :3].astype(float)
    if image.max() > 1.5:  # an 8-bit image read without scaling
        image /= 255.0
    masks = colour_masks(image)
    out = Path(arguments[1])
    out.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(15, 6))
    plt.imshow(image)
    for panel in PANELS.values():
        (left, right), (top, bottom) = panel["columns"], panel["rows"]
        for name, colour in panel["curves"].items():
            size, percent = read_curve(masks[colour], panel)
            table = on_table_sizes(size, percent)
            lines = ["size,volume_percent", "um,%"] + ["%.2f,%.4f" % pair for pair in zip(TABLE_SIZES, table)]
            (out / (name + "_distribution.csv")).write_bytes(("\n".join(lines) + "\n").encode("utf-8"))
            mean = float(np.sum(TABLE_SIZES * table) / np.sum(table))  # [um] volume mean of the curve read
            print("%-14s %4d columns read, %6.1f to %6.1f um, largest %.2f %%, volume mean %.1f um"
                  % (name, size.size, size[0], size[-1], percent.max(), mean))
            columns = left + (right - left) * np.log(TABLE_SIZES / LEFT_SIZE) / np.log(RIGHT_SIZE / LEFT_SIZE)
            plt.plot(columns, bottom - table / panel["top_percent"] * (bottom - top), ".", color="#ffd400", ms=2.5)
    if len(arguments) > 2:
        plt.axis("off")
        fig.tight_layout()
        fig.savefig(arguments[2], dpi=110)


if __name__ == "__main__":
    main(sys.argv[1:])
