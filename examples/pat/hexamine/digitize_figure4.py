"""Read the measured curves of Figure 4 of Leeming et al. 2023 from the figure image.

Usage::

    python digitize_figure4.py "<figure image>" "<output folder>"

The figure image is the 2092 x 1513 pixel picture embedded on page 11073 of the
article PDF (Ind. Eng. Chem. Res. 2023, 62, 11067, CC BY 4.0). It is not in the
repository. For each of the five runs the script writes the red line (measured
concentration) and the dashed black line (saturation at the measured
temperature) as text tables with a row of titles and a row of units.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

# Values at the ends of the vertical axis lines of every panel, from the tick
# labels of the figure: the right axis runs from 0.055 (top) to 0.02 (bottom)
# g of hexamine per g of solvent, the time axis from 0 to 250 min.
TOP_RATIO, BOTTOM_RATIO = 0.055, 0.02  # [kg/kg]
LEFT_TIME, RIGHT_TIME = 0.0, 250.0  # [min]
SECONDS_PER_MINUTE = 60.0  # [s/min], exact
# Pixel positions of the left and right axis lines (column) and of their top and
# bottom ends (rows), per run. Seven of the ten lines are found as unbroken dark
# columns; the other three follow from the common panel width of 766 pixels and
# were confirmed as columns that are at least 97 % dark over the axis length.
PANELS = {
    "a": (123, 889, 12, 446), "b": (1189, 1955, 12, 446), "c": (123, 890, 492, 926),
    "d": (1189, 1955, 492, 926), "e": (654, 1423, 975, 1399),
}
# Colour limits on a 0 to 1 scale, chosen by inspection of the image: the line
# colours are saturated and the antialiased edges fall outside both limits.
DARK_BELOW = 0.35  # [-] red, green and blue of a black stroke
RED_ABOVE = 0.75  # [-] red channel of the concentration line
# The zero line of the left axis crosses each panel at mid height and carries
# tick marks and tick labels; rows this far above and below it are left out
# when the dashed line is read.
ZERO_LINE_CLEARANCE = (6, 48)  # [pixel] above, below
# A column holds one stroke of the dashed line when its dark pixels span less
# than this; a wider span is a letter of the panel label.
STROKE_SPAN = 12  # [pixel]
# The panel label sits above this concentration and after this time; dark
# pixels there are not the dashed line.
LABEL_RATIO, LABEL_TIME = 0.05, 215.0  # [kg/kg], [min]


def read_panel(image: np.ndarray, panel: tuple[int, int, int, int]) -> tuple[np.ndarray, ...]:
    """Read the concentration and saturation lines of one panel.

    Parameters
    ----------
    image : numpy.ndarray
        Figure image, red, green and blue on a 0 to 1 scale [-], shape
        ``(n_rows, n_columns, 3)``.
    panel : tuple of int
        Columns of the left and right axis lines and rows of their top and
        bottom ends [pixel].

    Returns
    -------
    tuple of numpy.ndarray
        Times [s] and dissolved solute per solvent [kg/kg] of the measured
        concentration, then times [s] and solute per solvent at saturation
        [kg/kg]; one value per image column that holds the line.
    """
    left, right, top, bottom = panel
    red, green, blue = image[:, :, 0], image[:, :, 1], image[:, :, 2]
    dark = (red < DARK_BELOW) & (green < DARK_BELOW) & (blue < DARK_BELOW)
    is_red = (red > RED_ABOVE) & (green < DARK_BELOW) & (blue < DARK_BELOW)
    zero_row = round((top + bottom) / 2)
    measured, saturation = [], []
    for column in range(left + 4, right - 3):
        time = LEFT_TIME + (column - left) * (RIGHT_TIME - LEFT_TIME) / (right - left)  # [min]
        rows = np.flatnonzero(is_red[top:bottom + 1, column]) + top
        if rows.size:
            measured.append((time, rows.mean()))
        rows = np.flatnonzero(dark[top:bottom + 1, column]) + top
        rows = rows[(rows < zero_row - ZERO_LINE_CLEARANCE[0]) | (rows > zero_row + ZERO_LINE_CLEARANCE[1])]
        if rows.size and np.ptp(rows) < STROKE_SPAN:
            saturation.append((time, rows.mean()))
    out = []
    for points in (measured, saturation):
        time, row = np.array(points).T
        ratio = TOP_RATIO + (row - top) * (BOTTOM_RATIO - TOP_RATIO) / (bottom - top)  # [kg/kg]
        keep = (time < LABEL_TIME) & (ratio < LABEL_RATIO) if points is saturation else np.ones(time.size, dtype=bool)
        out += [time[keep] * SECONDS_PER_MINUTE, ratio[keep]]
    return tuple(out)


def write_table(path: Path, titles: tuple[str, str], time: np.ndarray, ratio: np.ndarray) -> None:
    """Write a two-column table with a row of titles and a row of units.

    Parameters
    ----------
    path : pathlib.Path
        File to write.
    titles : tuple of str
        Titles of the time column and of the value column.
    time : numpy.ndarray
        Times from seeding [s], shape ``(n_rows,)``.
    ratio : numpy.ndarray
        Solute per solvent [kg/kg], shape ``(n_rows,)``.
    """
    lines = [",".join(titles), "s,kg/kg"] + ["%.1f,%.5f" % pair for pair in zip(time, ratio)]
    path.write_bytes(("\n".join(lines) + "\n").encode("utf-8"))


def main(arguments: list[str]) -> None:
    """Digitize the five panels and write ten tables.

    Parameters
    ----------
    arguments : list of str
        The figure image and the output folder.
    """
    import matplotlib.image

    image = matplotlib.image.imread(arguments[0])[:, :, :3].astype(float)
    if image.max() > 1.5:  # an 8-bit image read without scaling
        image /= 255.0
    out = Path(arguments[1])
    out.mkdir(parents=True, exist_ok=True)
    for run, panel in PANELS.items():
        time, ratio, saturation_time, saturation = read_panel(image, panel)
        write_table(out / ("run_%s_concentration.csv" % run), ("time", "dissolved_ratio"), time, ratio)
        write_table(out / ("run_%s_saturation.csv" % run), ("time", "saturated_ratio"), saturation_time, saturation)
        print("run %s: %d concentration rows, %d saturation rows" % (run.upper(), time.size, saturation.size))


if __name__ == "__main__":
    main(sys.argv[1:])
