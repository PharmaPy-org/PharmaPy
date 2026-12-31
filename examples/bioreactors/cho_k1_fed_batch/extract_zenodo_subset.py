"""Deterministically extract the curated CHO-K1 fed-batch subset from Zenodo.

Reads the pinned Uhlendorff et al. (2026) Zenodo archive (``Dataset.zip``,
DOI ``10.5281/zenodo.20829178``, CC BY 4.0) using only the Python standard
library so extraction and verification work identically across all locked
PharmaPy environments without extra spreadsheet dependencies.

The extractor:
- verifies the archive's upstream MD5 and SHA-256 checksums before reading;
- extracts offline cell counts, Countstar BioTech technical SEMs, and offline
  metabolite assays directly from the raw ``.xlsx`` worksheets
  (``offline_CellAnalysis`` and ``offline_MediumAnalysis``), verifying expected
  worksheet headers (including OOXML ``inlineStr`` cells) and cross-checking
  every numeric entry against the time-axis aligned ``.csv`` files while
  preserving genuine ``None``/BLOD cells as empty (``NaN``) instead of
  zero-filled ``0.0`` entries;
- audits ``EXP012_R01``'s 19.35 h aligned-CSV gap against the continuous raw
  ``.xlsx`` feed/NaOH/volume worksheets so zero feed mass is lost;
- aggregates cumulative feed and NaOH weights into piecewise-constant ``flow``
  events and discrete ``sample``/bleed events with both checkpoint-boundary and
  full-resolution inline working-volume closure audits plus simulation-window
  feed/NaOH mass-closure checks against logged inline ``Liquid volume (L)``;
- records contamination, precautionary antibiotic / lower-impeller holdout
  context, and basal-medium compatibility audits plus LF-normalized SHA-256
  digests in ``data/provenance.json`` and refuses to overwrite modified files
  unless ``--write-provenance`` is explicitly requested.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import statistics
from typing import Any
import xml.etree.ElementTree as ET
import zipfile


EXAMPLE_DIR = Path(__file__).resolve().parent
DATA_DIR = EXAMPLE_DIR / "data"
DEFAULT_CACHE_ZIP = Path("/tmp/wp33_zenodo_cache/Dataset.zip")

# Pinned upstream archive identity from https://zenodo.org/api/records/20829178
# (verified against local download on 2026-12-31).
UPSTREAM_DOI = "10.5281/zenodo.20829178"
UPSTREAM_CONCEPT_DOI = "10.5281/zenodo.20829177"
UPSTREAM_PREPRINT_DOI = "10.20944/preprints202611.0377.v1"
UPSTREAM_LICENSE = "CC BY 4.0"
UPSTREAM_LICENSE_URI = "https://creativecommons.org/licenses/by/4.0/"
UPSTREAM_ZIP_NAME = "Dataset.zip"
UPSTREAM_ZIP_SIZE_BYTES = 227627771  # [bytes], exact archive size on Zenodo
UPSTREAM_ZIP_MD5 = "71b2a35b7df2ed11644ec9f177453772"
UPSTREAM_ZIP_SHA256 = (
    "46a6b92b77883d56df3be015895d93c85b2b2547121af0b8bc0a92f3fbefd17b"
)

# Exact physical conversions and source-documented stock properties.
CELLS_PER_MILLION_ML = 1.0e6  # [(cells/mL) / (10^6 cells/mL)], exact definition
GRAMS_PER_KILOGRAM = 1000.0  # [g/kg], exact SI conversion
MILLILITERS_PER_LITER = 1000.0  # [mL/L], exact SI conversion
PERCENT_FACTOR = 100.0  # [%], exact fraction-to-percent conversion
ZERO_CELSIUS_K = 273.15  # [K], exact Celsius-to-kelvin offset
# Equipment maximum working volume [L] documented in Uhlendorff et al. (2026)
# companion descriptor (10.20944/preprints202611.0377.v1); historical fed-batch
# runs operate around ~0.55-0.8 L (EXP012_R02 reaches 0.80263 L at 219 h,
# inline peak 0.80761 L; EXP010_R01 peaks at 0.86676 L prior to bleeds).
EQUIPMENT_MAX_VESSEL_VOLUME_L = 1.0  # [L]
# Conservative MBDoE design working-volume ceiling [L] (design assumption
# leaving 0.20 L headspace below the 1.0 L equipment limit).
CONSERVATIVE_DESIGN_VOLUME_L = 0.80  # [L]
# Sartorius / Xell 4Cell Basic Feed product datasheet specifies 20.0 g/L D-glucose.
FEED_GLUCOSE_G_L = 20.0  # [g/L]
# Gravimetric-to-volume conversion assumed by the bioreactor control software
# when integrating cumulative feed/NaOH weights into logged Liquid volume (L);
# audited by checkpoint (<1%) and full-resolution inline (<3%) volume closure.
STOCK_DENSITY_KG_L = 1.0  # [kg/L]
# Threshold [L] separating discrete offline samples (~5 mL) and bleeds (87-300 mL)
# from sub-milliliter 1-min balance noise in inline Liquid volume (L) (design assumption).
VOLUME_DROP_THRESHOLD_L = 0.002  # [L]
# Threshold [L] distinguishing large well-mixed bleed withdrawals from ~5 mL samples
# (design assumption separating ~5 mL offline draws from 87-300 mL bleeds).
BLEED_DROP_THRESHOLD_L = 0.020  # [L]
# Snap window [h] (2 min, design assumption) aligning detected volume drops to
# their corresponding offline sample timestamp for pre-event sampling alignment.
SAMPLE_SNAP_WINDOW_H = 2.0 / 60.0  # [h]
# Threshold [L/h] below which tiny scale-noise increments are treated as zero flow
# (design assumption, ~0.001 mL/h).
MIN_FLOW_RATE_L_H = 1.0e-6  # [L/h]
# Numeric agreement tolerance for cross-checking raw .xlsx non-empty metabolite
# cells against the time-axis aligned .csv files.
XLSX_CSV_CROSSCHECK_ATOL = 1.0e-9  # [assay unit]
# Numeric agreement tolerance [cells/mL] for raw .xlsx vs aligned .csv cell counts.
CELL_CROSSCHECK_ATOL = 1.0e-3  # [cells/mL]
# Floating-point tolerance [h] for comparing aligned offline/event timestamps.
TIMESTAMP_MATCH_ATOL_H = 1.0e-9  # [h]
# Runtime endpoint slack [h] so discrete drops occurring at runtime_h are captured.
RUNTIME_EVENT_SLACK_H = 1.0e-6  # [h]
# Time gap threshold [h] for auditing discontinuities in aligned inline CSVs.
INLINE_GAP_THRESHOLD_H = 0.5  # [h]
# Working-volume closure acceptance thresholds [%] (design assumptions):
# checkpoint-boundary closure (< 2.0%) and full-resolution 1-min inline closure (< 3.5%).
MAX_CHECKPOINT_VOLUME_CLOSURE_PCT = 2.0  # [%]
MAX_FULLRES_VOLUME_CLOSURE_PCT = 3.5  # [%]
# Simulation-window integrated vs raw cumulative balance mass-closure tolerance [g]
# (design assumption covering sub-MIN_FLOW_RATE_L_H balance noise truncation).
MASS_CLOSURE_ATOL_G = 0.1  # [g]
# Maximum number of raw .xlsx vs aligned .csv discrepancy examples retained per run.
MAX_AUDIT_DISCREPANCY_EXAMPLES = 12  # [-]

# Expected worksheet column headers in the pinned Uhlendorff et al. (2026) .xlsx files.
EXPECTED_CELL_HEADERS: tuple[str, ...] = (
    "Time (h)",
    "VCD Mean (cells/mL)",
    "VCD SEM (cells/mL)",
    "TCD Mean (cells/mL)",
    "TCD SEM (cells/mL)",
    "Viability Mean (%)",
    "Viability SEM (%)",
)
EXPECTED_MEDIUM_HEADERS: tuple[str, ...] = (
    "Time (h)",
    "Glucose (g/L)",
    "Lactate (g/L)",
    "Ammonium (mM)",
    "Osmolality (mOsmol/kg)",
)
EXPECTED_PP_HEADERS: dict[int, str] = {
    0: "Time (h)",
    1: "pH",
    2: "Dissolved O2 (% air sat)",
    3: "Temperature (°C)",
    11: "Liquid volume (L)",
}
EXPECTED_FEED_HEADERS: tuple[str, ...] = (
    "Time (h)",
    "Cumulative feed weight (g)",
)
EXPECTED_NAOH_HEADERS: tuple[str, ...] = (
    "Time (h)",
    "Cumulative NaOH weight (g)",
)

# Clean fed-batch runs extracted into data/.
EXTRACTED_RUNS: tuple[tuple[str, str, str], ...] = (
    ("EXP010", "fed-batch", "R01"),
    ("EXP010", "fed-batch", "R02"),
    ("EXP011", "fed-batch", "R01"),
    ("EXP012", "fed-batch", "R01"),
    ("EXP012", "fed-batch", "R02"),
)

# XML namespaces for Office Open XML (.xlsx) worksheets.
_XLSX_NS = {
    "s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
    "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
}
_MAIN_NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
_REL_NS = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"

# Column headers of the curated offline CSV files.
OFFLINE_CSV_COLUMNS: tuple[str, ...] = (
    "time_h",
    "vcd_million_per_ml",
    "dead_million_per_ml",
    "tcd_million_per_ml",
    "vcd_sem_million_per_ml",
    "tcd_sem_million_per_ml",
    "viability_pct",
    "viability_sem_pct",
    "glucose_g_l",
    "lactate_g_l",
    "ammonium_mmol_l",
    "osmolality_mosmol_kg",
)


def lf_sha256_bytes(content: bytes) -> str:
    """Compute SHA-256 over LF-normalized UTF-8 text bytes.

    Parameters
    ----------
    content : bytes
        Raw file bytes whose CRLF line endings, if any, are normalized to LF
        before hashing so digests remain identical across Linux and Windows.

    Returns
    -------
    str
        64-character lowercase hexadecimal SHA-256 digest.
    """
    normalized = content.replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    return hashlib.sha256(normalized).hexdigest()


def verify_archive_checksums(zip_path: Path) -> dict[str, Any]:
    """Verify upstream Zenodo archive size, MD5, and SHA-256 checksums.

    Parameters
    ----------
    zip_path : pathlib.Path
        Path to the local ``Dataset.zip`` archive.

    Returns
    -------
    dict
        Verified ``size_bytes`` [bytes], ``md5``, and ``sha256`` metadata.

    Raises
    ------
    FileNotFoundError
        If ``zip_path`` does not exist.
    ValueError
        If size, MD5, or SHA-256 differs from the pinned Zenodo archive.
    """
    path = Path(zip_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Zenodo archive not found at {path}. Download {UPSTREAM_DOI} "
            f"Dataset.zip to {DEFAULT_CACHE_ZIP} before running extraction."
        )
    md5_hasher = hashlib.md5()
    sha256_hasher = hashlib.sha256()
    total_bytes = 0  # [bytes]
    chunk_bytes = 1024 * 1024  # [bytes], 1 MiB streaming buffer
    with path.open("rb") as stream:
        while True:
            chunk = stream.read(chunk_bytes)
            if not chunk:
                break
            total_bytes += len(chunk)
            md5_hasher.update(chunk)
            sha256_hasher.update(chunk)

    md5_hex = md5_hasher.hexdigest()
    sha256_hex = sha256_hasher.hexdigest()
    if total_bytes != UPSTREAM_ZIP_SIZE_BYTES:
        raise ValueError(
            f"{path.name}: size mismatch ({total_bytes} != {UPSTREAM_ZIP_SIZE_BYTES})."
        )
    if md5_hex != UPSTREAM_ZIP_MD5:
        raise ValueError(
            f"{path.name}: MD5 mismatch ({md5_hex} != {UPSTREAM_ZIP_MD5})."
        )
    if sha256_hex != UPSTREAM_ZIP_SHA256:
        raise ValueError(
            f"{path.name}: SHA-256 mismatch ({sha256_hex} != {UPSTREAM_ZIP_SHA256})."
        )
    return {
        "filename": UPSTREAM_ZIP_NAME,
        "size_bytes": total_bytes,
        "md5": md5_hex,
        "sha256": sha256_hex,
    }


def _column_index_from_cell_ref(cell_ref: str) -> int:
    """Convert an Excel A1 cell reference such as ``'AB12'`` to a 0-based column index.

    Parameters
    ----------
    cell_ref : str
        Excel cell coordinate containing leading column letters and row digits.

    Returns
    -------
    int
        Zero-based column index.
    """
    column_index = 0
    for character in cell_ref:
        if character.isalpha():
            column_index = column_index * 26 + (ord(character.upper()) - ord("A") + 1)
        else:
            break
    return column_index - 1


def _read_xlsx_sheets(
    xlsx_bytes: bytes, target_sheets: set[str]
) -> dict[str, list[list[Any]]]:
    """Read selected worksheets from an in-memory ``.xlsx`` workbook via stdlib XML.

    Parameters
    ----------
    xlsx_bytes : bytes
        Raw bytes of one ``.xlsx`` file.
    target_sheets : set of str
        Exact worksheet names to parse.

    Returns
    -------
    dict of str to list of list
        Mapping from worksheet name to rows of values (``str``, ``float``, or
        ``None`` for empty cells). Missing/empty cells remain ``None`` and are
        never coerced to zero.

    Raises
    ------
    ValueError
        If any requested worksheet is missing from the workbook.
    """
    sheets_out: dict[str, list[list[Any]]] = {}
    with zipfile.ZipFile(io.BytesIO(xlsx_bytes)) as workbook_zip:
        shared_strings: list[str] = []
        if "xl/sharedStrings.xml" in workbook_zip.namelist():
            sst_root = ET.fromstring(workbook_zip.read("xl/sharedStrings.xml"))
            for item in sst_root.findall("s:si", _XLSX_NS):
                text_parts = [
                    elem.text or "" for elem in item.iter(f"{_MAIN_NS}t")
                ]
                shared_strings.append("".join(text_parts))

        wb_root = ET.fromstring(workbook_zip.read("xl/workbook.xml"))
        rels_root = ET.fromstring(workbook_zip.read("xl/_rels/workbook.xml.rels"))
        rel_targets = {
            rel.attrib["Id"]: rel.attrib["Target"] for rel in rels_root
        }

        sheet_paths: dict[str, str] = {}
        for sheet_elem in wb_root.findall(".//s:sheet", _XLSX_NS):
            name = sheet_elem.attrib["name"]
            if name in target_sheets:
                rel_id = sheet_elem.attrib[f"{_REL_NS}id"]
                target = rel_targets[rel_id].lstrip("/")
                if not target.startswith("xl/"):
                    target = f"xl/{target}"
                sheet_paths[name] = target

        missing = target_sheets - set(sheet_paths)
        if missing:
            raise ValueError(f"Workbook missing required sheets: {sorted(missing)}")

        for name, xml_path in sheet_paths.items():
            parsed_rows: list[list[Any]] = []
            with workbook_zip.open(xml_path) as sheet_stream:
                for _, elem in ET.iterparse(sheet_stream, events=("end",)):
                    if elem.tag != f"{_MAIN_NS}row":
                        continue
                    row_cells: dict[int, Any] = {}
                    max_col = -1
                    for cell in elem:
                        if cell.tag != f"{_MAIN_NS}c":
                            continue
                        col_idx = _column_index_from_cell_ref(cell.attrib.get("r", "A1"))
                        max_col = max(max_col, col_idx)
                        cell_type = cell.attrib.get("t")
                        if cell_type == "inlineStr":
                            is_elem = cell.find(f"{_MAIN_NS}is")
                            if is_elem is None:
                                cell_value: Any = None
                            else:
                                text = "".join(
                                    t_elem.text or ""
                                    for t_elem in is_elem.iter(f"{_MAIN_NS}t")
                                )
                                cell_value = text if text != "" else None
                        else:
                            val_elem = cell.find(f"{_MAIN_NS}v")
                            if val_elem is None or val_elem.text is None:
                                cell_value = None
                            elif cell_type == "s":
                                cell_value = shared_strings[int(val_elem.text)]
                            elif cell_type == "str":
                                cell_value = val_elem.text
                            elif cell_type == "b":
                                cell_value = bool(int(val_elem.text))
                            else:
                                cell_value = float(val_elem.text)
                        row_cells[col_idx] = cell_value
                    if max_col >= 0:
                        parsed_rows.append(
                            [row_cells.get(idx) for idx in range(max_col + 1)]
                        )
                    elem.clear()
            sheets_out[name] = parsed_rows
    return sheets_out


def _interp_scalar(x_target: float, x_grid: list[float], y_grid: list[float]) -> float:
    """Linearly interpolate a scalar from a sorted 1-D series without NumPy.

    Parameters
    ----------
    x_target : float
        Query coordinate [h].
    x_grid : list of float
        Nondecreasing sample coordinates [h].
    y_grid : list of float
        Corresponding sample values [series unit].

    Returns
    -------
    float
        Linearly interpolated value (clamped at endpoints) [series unit].
    """
    if x_target <= x_grid[0]:
        return y_grid[0]
    if x_target >= x_grid[-1]:
        return y_grid[-1]
    low = 0
    high = len(x_grid) - 1
    while high - low > 1:
        mid = (low + high) // 2
        if x_grid[mid] <= x_target:
            low = mid
        else:
            high = mid
    dx = x_grid[high] - x_grid[low]  # [h]
    if dx == 0.0:
        return y_grid[low]
    weight = (x_target - x_grid[low]) / dx  # [-]
    return y_grid[low] + weight * (y_grid[high] - y_grid[low])


def _monotone_nonnegative(values: list[float]) -> list[float]:
    """Enforce nonnegative nondecreasing cumulative balance readings.

    Parameters
    ----------
    values : list of float
        Raw cumulative balance weights [g] or volumes [L], which can exhibit
        sub-gram negative scale drift prior to pump activation.

    Returns
    -------
    list of float
        Cumulative nondecreasing nonnegative series in the same unit.
    """
    running = 0.0  # [input unit]
    output: list[float] = []
    for raw in values:
        clamped = raw if raw > 0.0 else 0.0  # [input unit]
        if clamped > running:
            running = clamped
        output.append(running)
    return output


def _format_optional_float(value: float | None) -> str:
    """Format an optional float for deterministic LF CSV serialization.

    Parameters
    ----------
    value : float or None
        Finite real quantity or ``None`` for missing/BLOD readings.

    Returns
    -------
    str
        Empty string for ``None``/NaN, otherwise full-precision ``repr`` float.
    """
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    return f"{float(value):.12g}"


def _audit_inline_csv_gaps(
    archive: zipfile.ZipFile, exp_id: str, mode: str, reactor: str
) -> list[dict[str, Any]]:
    """Detect time gaps exceeding ``INLINE_GAP_THRESHOLD_H`` in an aligned inline CSV.

    Parameters
    ----------
    archive : zipfile.ZipFile
        Open ``Dataset.zip`` handle.
    exp_id : str
        Experiment identifier such as ``'EXP012'``.
    mode : str
        Process mode string (``'fed-batch'`` or ``'batch'``).
    reactor : str
        Reactor identifier (``'R01'`` or ``'R02'``).

    Returns
    -------
    list of dict
        Detected aligned-CSV gaps with start/end timestamps [h], duration [h],
        and boundary cumulative feed [g], NaOH [g], and liquid volume [L].
    """
    member = (
        f"Time-axis aligned raw data tables/{exp_id}_{mode}_{reactor}_inline.csv"
    )
    gaps: list[dict[str, Any]] = []
    prev_row: dict[str, str] | None = None
    with io.TextIOWrapper(archive.open(member), encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            if prev_row is not None:
                t_prev = float(prev_row["Time (h)"])  # [h]
                t_curr = float(row["Time (h)"])  # [h]
                dt_h = t_curr - t_prev  # [h]
                if dt_h > INLINE_GAP_THRESHOLD_H:
                    gaps.append(
                        {
                            "start_h": round(t_prev, 6),
                            "end_h": round(t_curr, 6),
                            "duration_h": round(dt_h, 6),
                            "feed_before_g": float(
                                prev_row["Cumulative feed weight (g)"]
                            ),
                            "feed_after_g": float(
                                row["Cumulative feed weight (g)"]
                            ),
                            "naoh_before_g": float(
                                prev_row["Cumulative NaOH weight (g)"]
                            ),
                            "naoh_after_g": float(
                                row["Cumulative NaOH weight (g)"]
                            ),
                            "volume_before_l": float(
                                prev_row["Liquid volume (L)"]
                            ),
                            "volume_after_l": float(row["Liquid volume (L)"]),
                        }
                    )
            prev_row = row
    return gaps


def _extract_single_run(
    archive: zipfile.ZipFile,
    workbook_cache: dict[str, dict[str, list[list[Any]]]],
    exp_id: str,
    mode: str,
    reactor: str,
) -> tuple[bytes, dict[str, Any], dict[str, Any]]:
    """Extract curated offline CSV bytes, recipe events, and audit metadata for one run.

    Parameters
    ----------
    archive : zipfile.ZipFile
        Open ``Dataset.zip`` handle.
    workbook_cache : dict
        Cache mapping workbook path to parsed worksheet tables.
    exp_id : str
        Experiment identifier (e.g. ``'EXP012'``).
    mode : str
        Process mode (``'fed-batch'``).
    reactor : str
        Reactor identifier (``'R01'`` or ``'R02'``).

    Returns
    -------
    csv_bytes : bytes
        LF-normalized CSV bytes for ``<run_id>_offline.csv``.
    recipe_entry : dict
        Initial conditions, operating conditions, piecewise-constant ``flow``
        and discrete ``sample``/bleed events, and volume-closure audit metrics.
    run_audit : dict
        Detailed audit of ``.xlsx`` vs ``.csv`` discrepancies, aligned-CSV gaps,
        basal-medium signature, Countstar BioTech technical SEMs, and both
        checkpoint and full-resolution volume closures.

    Raises
    ------
    ValueError
        If worksheet headers disagree with expected columns, raw ``.xlsx``
        non-empty offline values disagree with the aligned ``.csv`` file,
        working-volume closure fails, or integrated mass deviates from
        simulation-window balance totals.
    """
    run_id = f"{exp_id}_{reactor}"
    xlsx_member = f"Individual raw data tables/{exp_id}_{mode}.xlsx"
    needed_sheets = {
        f"{reactor}_offline_CellAnalysis",
        f"{reactor}_offline_MediumAnalysis",
        f"{reactor}_inline_ProcessParameters",
        f"{reactor}_online_NaOH",
        f"{reactor}_online_Feed",
    }
    if xlsx_member not in workbook_cache:
        all_sheets = set()
        for r_label in ("R01", "R02"):
            all_sheets.update(
                {
                    f"{r_label}_offline_CellAnalysis",
                    f"{r_label}_offline_MediumAnalysis",
                    f"{r_label}_inline_ProcessParameters",
                    f"{r_label}_online_NaOH",
                    f"{r_label}_online_Feed",
                }
            )
        workbook_cache[xlsx_member] = _read_xlsx_sheets(
            archive.read(xlsx_member), all_sheets
        )
    sheets = workbook_cache[xlsx_member]
    if not needed_sheets <= set(sheets):
        raise ValueError(f"{run_id}: missing worksheets {sorted(needed_sheets - set(sheets))}")

    def _validate_header_prefix(
        sheet_name: str, expected: tuple[str, ...]
    ) -> None:
        """Verify leading worksheet header labels match the expected schema.

        Parameters
        ----------
        sheet_name : str
            Worksheet name inside the workbook.
        expected : tuple of str
            Required leading column titles in exact positional order.

        Raises
        ------
        ValueError
            If the worksheet is empty or its leading headers differ from ``expected``.
        """
        rows = sheets[sheet_name]
        if not rows or len(rows[0]) < len(expected):
            raise ValueError(f"{run_id}/{sheet_name}: missing expected header row.")
        actual = tuple(rows[0][: len(expected)])
        if actual != expected:
            raise ValueError(
                f"{run_id}/{sheet_name}: unexpected headers {actual!r}; expected {expected!r}."
            )

    _validate_header_prefix(f"{reactor}_offline_CellAnalysis", EXPECTED_CELL_HEADERS)
    _validate_header_prefix(f"{reactor}_offline_MediumAnalysis", EXPECTED_MEDIUM_HEADERS)
    _validate_header_prefix(f"{reactor}_online_Feed", EXPECTED_FEED_HEADERS)
    _validate_header_prefix(f"{reactor}_online_NaOH", EXPECTED_NAOH_HEADERS)
    pp_header = sheets[f"{reactor}_inline_ProcessParameters"][0]
    for col_idx, expected_label in EXPECTED_PP_HEADERS.items():
        if len(pp_header) <= col_idx or pp_header[col_idx] != expected_label:
            raise ValueError(
                f"{run_id}/{reactor}_inline_ProcessParameters: column {col_idx} header "
                f"{pp_header[col_idx] if len(pp_header) > col_idx else None!r} != {expected_label!r}."
            )

    cell_rows = [
        row for row in sheets[f"{reactor}_offline_CellAnalysis"][1:]
        if row and row[0] is not None
    ]
    med_rows = [
        row for row in sheets[f"{reactor}_offline_MediumAnalysis"][1:]
        if row and row[0] is not None
    ]
    if len(cell_rows) != len(med_rows):
        raise ValueError(
            f"{run_id}: CellAnalysis ({len(cell_rows)}) and MediumAnalysis "
            f"({len(med_rows)}) row counts differ."
        )

    csv_member = f"Time-axis aligned raw data tables/{exp_id}_{mode}_{reactor}_offline.csv"
    aligned_rows = list(
        csv.DictReader(io.StringIO(archive.read(csv_member).decode("utf-8-sig")))
    )
    if len(aligned_rows) != len(cell_rows):
        raise ValueError(
            f"{run_id}: raw .xlsx ({len(cell_rows)}) and aligned .csv "
            f"({len(aligned_rows)}) offline row counts differ."
        )

    zero_fill_discrepancies: list[dict[str, Any]] = []
    curated_records: list[dict[str, Any]] = []
    offline_times_h: list[float] = []

    for cell_row, med_row, aligned_row in zip(cell_rows, med_rows, aligned_rows):
        time_h = float(cell_row[0])  # [h]
        med_time_h = float(med_row[0])  # [h]
        aligned_time_h = float(aligned_row["Time (h)"])  # [h]
        if (
            abs(time_h - med_time_h) > TIMESTAMP_MATCH_ATOL_H
            or abs(time_h - aligned_time_h) > TIMESTAMP_MATCH_ATOL_H
        ):
            raise ValueError(
                f"{run_id}: offline timestamps disagree ({time_h}, {med_time_h}, {aligned_time_h})."
            )
        offline_times_h.append(time_h)

        vcd_cells_ml = float(cell_row[1])  # [cells/mL]
        vcd_sem_cells_ml = float(cell_row[2])  # [cells/mL]
        tcd_cells_ml = float(cell_row[3])  # [cells/mL]
        tcd_sem_cells_ml = float(cell_row[4])  # [cells/mL]
        viab_pct = float(cell_row[5])  # [%]
        viab_sem_pct = float(cell_row[6])  # [%]

        # Cross-check cell counts against aligned CSV.
        if abs(vcd_cells_ml - float(aligned_row["VCD Mean (cells/mL)"])) > CELL_CROSSCHECK_ATOL:
            raise ValueError(f"{run_id} t={time_h} h: VCD mismatch between .xlsx and .csv.")
        if abs(tcd_cells_ml - float(aligned_row["TCD Mean (cells/mL)"])) > CELL_CROSSCHECK_ATOL:
            raise ValueError(f"{run_id} t={time_h} h: TCD mismatch between .xlsx and .csv.")

        # Extract metabolite readings from raw .xlsx, preserving empty cells as None.
        metabolite_cols = (
            (1, "glucose_g_l", "Glucose (g/L)"),
            (2, "lactate_g_l", "Lactate (g/L)"),
            (3, "ammonium_mmol_l", "Ammonium (mM)"),
            (4, "osmolality_mosmol_kg", "Osmolality (mOsmol/kg)"),
        )
        metabolite_vals: dict[str, float | None] = {}
        for col_idx, field_key, csv_col in metabolite_cols:
            raw_val = med_row[col_idx] if len(med_row) > col_idx else None
            csv_str = aligned_row.get(csv_col, "")
            if raw_val is None:
                metabolite_vals[field_key] = None
                if csv_str not in ("", "nan", "NaN", "None"):
                    zero_fill_discrepancies.append(
                        {
                            "time_h": time_h,
                            "column": csv_col,
                            "xlsx_value": None,
                            "aligned_csv_value": float(csv_str),
                        }
                    )
            else:
                num_val = float(raw_val)  # [assay unit]
                metabolite_vals[field_key] = num_val
                if csv_str not in ("", "nan", "NaN", "None"):
                    if abs(num_val - float(csv_str)) > XLSX_CSV_CROSSCHECK_ATOL:
                        raise ValueError(
                            f"{run_id} t={time_h} h {csv_col}: .xlsx ({num_val}) != .csv ({csv_str})."
                        )

        vcd_m = vcd_cells_ml / CELLS_PER_MILLION_ML  # [10^6 cells/mL]
        tcd_m = tcd_cells_ml / CELLS_PER_MILLION_ML  # [10^6 cells/mL]
        dead_m = max(0.0, tcd_m - vcd_m)  # [10^6 cells/mL]
        curated_records.append(
            {
                "time_h": time_h,
                "vcd_million_per_ml": vcd_m,
                "dead_million_per_ml": dead_m,
                "tcd_million_per_ml": tcd_m,
                "vcd_sem_million_per_ml": vcd_sem_cells_ml / CELLS_PER_MILLION_ML,
                "tcd_sem_million_per_ml": tcd_sem_cells_ml / CELLS_PER_MILLION_ML,
                "viability_pct": viab_pct,
                "viability_sem_pct": viab_sem_pct,
                **metabolite_vals,
            }
        )

    # Serialize curated offline CSV with LF line endings.
    csv_buf = io.StringIO()
    writer = csv.writer(csv_buf, lineterminator="\n")
    writer.writerow(OFFLINE_CSV_COLUMNS)
    for rec in curated_records:
        writer.writerow([_format_optional_float(rec[col]) for col in OFFLINE_CSV_COLUMNS])
    csv_bytes = csv_buf.getvalue().encode("utf-8")

    # Parse raw inline process parameters, feed weight, and NaOH weight.
    pp_rows = [
        row for row in sheets[f"{reactor}_inline_ProcessParameters"][1:]
        if row and row[0] is not None and len(row) > 11 and row[11] is not None
    ]
    t_pp = [float(row[0]) for row in pp_rows]  # [h]
    ph_pp = [float(row[1]) for row in pp_rows if row[1] is not None]  # [-]
    temp_pp = [float(row[3]) for row in pp_rows if row[3] is not None]  # [degC]
    vol_pp = [float(row[11]) for row in pp_rows]  # [L]

    feed_rows = [
        row for row in sheets[f"{reactor}_online_Feed"][1:]
        if row and row[0] is not None and len(row) > 1 and row[1] is not None
    ]
    t_feed = [float(row[0]) for row in feed_rows]  # [h]
    feed_l = _monotone_nonnegative(
        [float(row[1]) / (GRAMS_PER_KILOGRAM * STOCK_DENSITY_KG_L) for row in feed_rows]
    )  # [L]
    feed_max_dt_h = max(
        (b - a for a, b in zip(t_feed[:-1], t_feed[1:])), default=0.0
    )  # [h]

    naoh_rows = [
        row for row in sheets[f"{reactor}_online_NaOH"][1:]
        if row and row[0] is not None and len(row) > 1 and row[1] is not None
    ]
    t_naoh = [float(row[0]) for row in naoh_rows]  # [h]
    naoh_l = _monotone_nonnegative(
        [float(row[1]) / (GRAMS_PER_KILOGRAM * STOCK_DENSITY_KG_L) for row in naoh_rows]
    )  # [L]
    naoh_max_dt_h = max(
        (b - a for a, b in zip(t_naoh[:-1], t_naoh[1:])), default=0.0
    )  # [h]

    # Identify all discrete volume withdrawals (samples + EXP010 bleeds) from raw inline volume.
    runtime_h = offline_times_h[-1]  # [h]
    raw_drops: list[tuple[float, float]] = []
    for idx in range(len(vol_pp) - 1):
        drop_l = vol_pp[idx] - vol_pp[idx + 1]  # [L]
        drop_time_h = t_pp[idx + 1]  # [h]
        if drop_l > VOLUME_DROP_THRESHOLD_L and drop_time_h <= runtime_h + RUNTIME_EVENT_SLACK_H:
            # Snap drops within SAMPLE_SNAP_WINDOW_H of an offline sample time to that exact
            # timestamp so pre-event sampling aligns cleanly with offline assays.
            nearest_off = min(offline_times_h, key=lambda t_ref: abs(t_ref - drop_time_h))
            snapped_time_h = (
                nearest_off
                if abs(nearest_off - drop_time_h) <= SAMPLE_SNAP_WINDOW_H
                else drop_time_h
            )  # [h]
            raw_drops.append((snapped_time_h, drop_l))

    drop_map: dict[float, float] = {}
    for drop_time_h, drop_l in raw_drops:
        drop_map[drop_time_h] = drop_map.get(drop_time_h, 0.0) + drop_l

    # Build piecewise-constant flow intervals over offline sample boundaries + any extra drop times.
    grid_h = sorted({0.0, *offline_times_h, *drop_map.keys()})  # [h]
    events: list[dict[str, Any]] = []
    active_inlets: dict[str, bool] = {"feed": False, "base": False}
    bleed_events_audit: list[dict[str, float]] = []

    for start_h, end_h in zip(grid_h[:-1], grid_h[1:]):
        dt_h = end_h - start_h  # [h]
        if dt_h <= 0.0:
            continue
        delta_feed_l = max(
            0.0,
            _interp_scalar(end_h, t_feed, feed_l)
            - _interp_scalar(start_h, t_feed, feed_l),
        )  # [L]
        delta_naoh_l = max(
            0.0,
            _interp_scalar(end_h, t_naoh, naoh_l)
            - _interp_scalar(start_h, t_naoh, naoh_l),
        )  # [L]
        feed_rate_l_h = delta_feed_l / dt_h  # [L/h]
        naoh_rate_l_h = delta_naoh_l / dt_h  # [L/h]

        if feed_rate_l_h >= MIN_FLOW_RATE_L_H:
            events.append(
                {
                    "time": round(start_h, 6),
                    "event_type": "flow",
                    "inlet": "feed",
                    "volume_flow": {"unit": "L/h", "value": round(feed_rate_l_h, 8)},
                    "concentrations": {
                        "unit": "g/L",
                        "values": {"glucose": FEED_GLUCOSE_G_L},
                    },
                    "density": {"unit": "kg/L", "value": STOCK_DENSITY_KG_L},
                    "composition": "supplied",
                }
            )
            active_inlets["feed"] = True
        elif active_inlets["feed"]:
            events.append(
                {
                    "time": round(start_h, 6),
                    "event_type": "flow",
                    "inlet": "feed",
                    "volume_flow": {"unit": "L/h", "value": 0.0},
                }
            )
            active_inlets["feed"] = False

        if naoh_rate_l_h >= MIN_FLOW_RATE_L_H:
            events.append(
                {
                    "time": round(start_h, 6),
                    "event_type": "flow",
                    "inlet": "base",
                    "volume_flow": {"unit": "L/h", "value": round(naoh_rate_l_h, 8)},
                    "concentrations": {"unit": "g/L", "values": {}},
                    "density": {"unit": "kg/L", "value": STOCK_DENSITY_KG_L},
                    "composition": "nutrient-free",
                }
            )
            active_inlets["base"] = True
        elif active_inlets["base"]:
            events.append(
                {
                    "time": round(start_h, 6),
                    "event_type": "flow",
                    "inlet": "base",
                    "volume_flow": {"unit": "L/h", "value": 0.0},
                }
            )
            active_inlets["base"] = False

        if end_h in drop_map and end_h > 0.0:
            drop_val_l = drop_map[end_h]  # [L]
            events.append(
                {
                    "time": round(end_h, 6),
                    "event_type": "sample",
                    "volume": {"unit": "L", "value": round(drop_val_l, 6)},
                }
            )
            if drop_val_l >= BLEED_DROP_THRESHOLD_L:
                bleed_events_audit.append(
                    {"time_h": round(end_h, 6), "volume_ml": round(drop_val_l * MILLILITERS_PER_LITER, 2)}
                )

    # Stop any still-active inlets cleanly at runtime_h.
    for inlet_name in ("feed", "base"):
        if active_inlets[inlet_name]:
            events.append(
                {
                    "time": round(runtime_h, 6),
                    "event_type": "flow",
                    "inlet": inlet_name,
                    "volume_flow": {"unit": "L/h", "value": 0.0},
                }
            )
            active_inlets[inlet_name] = False

    # Independent working-volume closure check across both event/offline
    # checkpoints and every logged inline Liquid volume (L) timestamp inside [0, runtime_h],
    # plus integrated inlet mass closure against simulation-window balance totals.
    v_sim_l = vol_pp[0]  # [L]
    active_flows = {"feed": 0.0, "base": 0.0}  # [L/h]
    max_abs_err_l = 0.0  # [L]
    max_rel_err_pct = 0.0  # [%]
    integrated_feed_l = 0.0  # [L]
    integrated_naoh_l = 0.0  # [L]
    prev_t_h = 0.0  # [h]
    volume_checkpoints: list[dict[str, float]] = []
    # Group events by time in declared order.
    events_by_time: dict[float, list[dict[str, Any]]] = {}
    for ev in events:
        events_by_time.setdefault(float(ev["time"]), []).append(ev)

    sorted_event_times = sorted(set(events_by_time) | {0.0, runtime_h})  # [h]
    # Apply any t=0 flow events before building piecewise-linear volume segments.
    post_volumes_by_time: dict[float, float] = {}  # [L]
    volume_segments: list[tuple[float, float, float, float]] = []  # (t_a [h], t_b [h], v_start [L], rate [L/h])

    for ev_time_h in sorted_event_times:
        dt_h = ev_time_h - prev_t_h  # [h]
        if dt_h > 0.0:
            total_rate_l_h = active_flows["feed"] + active_flows["base"]  # [L/h]
            volume_segments.append((prev_t_h, ev_time_h, v_sim_l, total_rate_l_h))
            v_sim_l += total_rate_l_h * dt_h  # [L]
            integrated_feed_l += active_flows["feed"] * dt_h  # [L]
            integrated_naoh_l += active_flows["base"] * dt_h  # [L]
        for ev in events_by_time.get(ev_time_h, []):
            if ev["event_type"] == "sample":
                v_sim_l -= float(ev["volume"]["value"])  # [L]
            elif ev["event_type"] == "flow":
                active_flows[ev["inlet"]] = float(ev["volume_flow"]["value"])  # [L/h]
        post_volumes_by_time[ev_time_h] = v_sim_l
        v_logged_l = _interp_scalar(ev_time_h, t_pp, vol_pp)  # [L]
        abs_err_l = abs(v_sim_l - v_logged_l)  # [L]
        rel_err_pct = PERCENT_FACTOR * abs_err_l / v_logged_l  # [%]
        max_abs_err_l = max(max_abs_err_l, abs_err_l)
        max_rel_err_pct = max(max_rel_err_pct, rel_err_pct)
        volume_checkpoints.append(
            {
                "time_h": round(ev_time_h, 6),
                "simulated_post_l": round(v_sim_l, 6),
                "logged_inline_l": round(v_logged_l, 6),
                "rel_err_pct": round(rel_err_pct, 4),
            }
        )
        prev_t_h = ev_time_h

    # Full-resolution inline volume closure across every logged Liquid volume (L)
    # timestamp within [0, runtime_h]. Track absolute and relative maxima
    # independently because the peak absolute volume error can occur at a
    # different (higher-volume) timestamp than the peak relative error.
    fullres_points = 0  # [-]
    fullres_max_abs_err_l = 0.0  # [L]
    fullres_max_abs_err_time_h = 0.0  # [h]
    fullres_max_rel_err_pct = 0.0  # [%]
    fullres_max_rel_err_time_h = 0.0  # [h]
    peak_logged_inline_l = vol_pp[0]  # [L]
    seg_idx = 0
    for tp_h, vp_l in zip(t_pp, vol_pp):
        if tp_h > runtime_h + TIMESTAMP_MATCH_ATOL_H:
            break
        fullres_points += 1
        peak_logged_inline_l = max(peak_logged_inline_l, vp_l)
        while (
            seg_idx + 1 < len(volume_segments)
            and tp_h > volume_segments[seg_idx][1] + TIMESTAMP_MATCH_ATOL_H
        ):
            seg_idx += 1
        t_start_seg, t_end_seg, v_start_seg, rate_seg = volume_segments[seg_idx]
        if abs(tp_h - t_end_seg) <= TIMESTAMP_MATCH_ATOL_H:
            v_eval_l = post_volumes_by_time[t_end_seg]  # [L]
        elif abs(tp_h - t_start_seg) <= TIMESTAMP_MATCH_ATOL_H:
            v_eval_l = post_volumes_by_time[t_start_seg]  # [L]
        else:
            v_eval_l = v_start_seg + rate_seg * (tp_h - t_start_seg)  # [L]
        abs_err_l = abs(v_eval_l - vp_l)  # [L]
        rel_err_pct = PERCENT_FACTOR * abs_err_l / vp_l  # [%]
        if abs_err_l > fullres_max_abs_err_l:
            fullres_max_abs_err_l = abs_err_l
            fullres_max_abs_err_time_h = tp_h
        if rel_err_pct > fullres_max_rel_err_pct:
            fullres_max_rel_err_pct = rel_err_pct
            fullres_max_rel_err_time_h = tp_h

    if max_rel_err_pct >= MAX_CHECKPOINT_VOLUME_CLOSURE_PCT:
        raise ValueError(
            f"{run_id}: checkpoint volume closure failed "
            f"({max_rel_err_pct:.3f}% >= {MAX_CHECKPOINT_VOLUME_CLOSURE_PCT:.1f}%)."
        )
    if fullres_max_rel_err_pct >= MAX_FULLRES_VOLUME_CLOSURE_PCT:
        raise ValueError(
            f"{run_id}: full-resolution inline volume closure failed "
            f"({fullres_max_rel_err_pct:.3f}% >= {MAX_FULLRES_VOLUME_CLOSURE_PCT:.1f}%)."
        )

    # Separate archive-end balance totals from simulation-window [0, runtime_h] totals
    # and verify integrated piecewise inlet mass matches simulation-window balance mass.
    mass_scale_g_per_l = GRAMS_PER_KILOGRAM * STOCK_DENSITY_KG_L  # [g/L]
    archive_total_feed_g = feed_l[-1] * mass_scale_g_per_l  # [g]
    archive_total_naoh_g = naoh_l[-1] * mass_scale_g_per_l  # [g]
    window_total_feed_g = _interp_scalar(runtime_h, t_feed, feed_l) * mass_scale_g_per_l  # [g]
    window_total_naoh_g = _interp_scalar(runtime_h, t_naoh, naoh_l) * mass_scale_g_per_l  # [g]
    integrated_feed_g = integrated_feed_l * mass_scale_g_per_l  # [g]
    integrated_naoh_g = integrated_naoh_l * mass_scale_g_per_l  # [g]
    feed_mass_err_g = abs(integrated_feed_g - window_total_feed_g)  # [g]
    naoh_mass_err_g = abs(integrated_naoh_g - window_total_naoh_g)  # [g]
    if feed_mass_err_g > MASS_CLOSURE_ATOL_G:
        raise ValueError(
            f"{run_id}: integrated feed ({integrated_feed_g:.3f} g) deviates from "
            f"simulation-window balance ({window_total_feed_g:.3f} g) by {feed_mass_err_g:.3f} g."
        )
    if naoh_mass_err_g > MASS_CLOSURE_ATOL_G:
        raise ValueError(
            f"{run_id}: integrated NaOH ({integrated_naoh_g:.3f} g) deviates from "
            f"simulation-window balance ({window_total_naoh_g:.3f} g) by {naoh_mass_err_g:.3f} g."
        )

    median_temp_c = float(statistics.median(temp_pp))  # [degC]
    median_ph = float(statistics.median(ph_pp))  # [-]
    initial_rec = curated_records[0]

    recipe_entry = {
        "run_id": run_id,
        "experiment": exp_id,
        "reactor": reactor,
        "mode": mode,
        "initial_volume_l": round(vol_pp[0], 6),
        "runtime_h": round(runtime_h, 6),
        "median_temperature_k": round(median_temp_c + ZERO_CELSIUS_K, 4),
        "median_ph": round(median_ph, 4),
        "initial_osmolality_mosmol_kg": initial_rec["osmolality_mosmol_kg"],
        "initial_concentrations": {
            "viable_cells_million_per_ml": round(initial_rec["vcd_million_per_ml"], 8),
            "dead_cells_million_per_ml": round(initial_rec["dead_million_per_ml"], 8),
            "glucose_g_l": round(float(initial_rec["glucose_g_l"]), 8),
            "lactate_g_l": (
                0.0
                if initial_rec["lactate_g_l"] is None
                else round(float(initial_rec["lactate_g_l"]), 8)
            ),
            "ammonium_mmol_l": (
                0.0
                if initial_rec["ammonium_mmol_l"] is None
                else round(float(initial_rec["ammonium_mmol_l"]), 8)
            ),
        },
        "archive_total_feed_g": round(archive_total_feed_g, 4),
        "window_total_feed_g": round(window_total_feed_g, 4),
        "integrated_feed_g": round(integrated_feed_g, 4),
        "feed_mass_closure_err_g": round(feed_mass_err_g, 5),
        "archive_total_naoh_g": round(archive_total_naoh_g, 4),
        "window_total_naoh_g": round(window_total_naoh_g, 4),
        "integrated_naoh_g": round(integrated_naoh_g, 4),
        "naoh_mass_closure_err_g": round(naoh_mass_err_g, 5),
        "bleed_events": bleed_events_audit,
        "volume_closure_audit": {
            "max_abs_err_ml": round(max_abs_err_l * MILLILITERS_PER_LITER, 3),
            "max_rel_err_pct": round(max_rel_err_pct, 4),
            "checkpoint_max_abs_err_ml": round(max_abs_err_l * MILLILITERS_PER_LITER, 3),
            "checkpoint_max_rel_err_pct": round(max_rel_err_pct, 4),
            "full_resolution_inline_points": fullres_points,
            "full_resolution_max_abs_err_ml": round(
                fullres_max_abs_err_l * MILLILITERS_PER_LITER, 3
            ),
            "full_resolution_max_abs_err_time_h": round(fullres_max_abs_err_time_h, 4),
            "full_resolution_max_rel_err_pct": round(fullres_max_rel_err_pct, 4),
            "full_resolution_max_rel_err_time_h": round(fullres_max_rel_err_time_h, 4),
            "full_resolution_max_err_time_h": round(fullres_max_rel_err_time_h, 4),
            "peak_logged_inline_volume_l": round(peak_logged_inline_l, 6),
            "final_simulated_l": round(v_sim_l, 6),
            "final_logged_l": round(
                _interp_scalar(runtime_h, t_pp, vol_pp), 6
            ),
            "checkpoints": volume_checkpoints,
        },
        "events": events,
    }

    inline_csv_gaps = _audit_inline_csv_gaps(archive, exp_id, mode, reactor)
    vcd_sems = [rec["vcd_sem_million_per_ml"] for rec in curated_records]  # [10^6 cells/mL]
    tcd_sems = [rec["tcd_sem_million_per_ml"] for rec in curated_records]  # [10^6 cells/mL]
    run_audit = {
        "n_offline_rows": len(curated_records),
        "runtime_h": runtime_h,
        "initial_osmolality_mosmol_kg": initial_rec["osmolality_mosmol_kg"],
        "xlsx_none_vs_csv_zero_count": len(zero_fill_discrepancies),
        "xlsx_none_vs_csv_zero_examples": zero_fill_discrepancies[:MAX_AUDIT_DISCREPANCY_EXAMPLES],
        "raw_xlsx_online_feed_max_dt_h": round(feed_max_dt_h, 5),
        "raw_xlsx_online_naoh_max_dt_h": round(naoh_max_dt_h, 5),
        "aligned_inline_csv_gaps_gt_0p5h": inline_csv_gaps,
        "countstar_vcd_sem_median_million_per_ml": round(
            float(statistics.median(vcd_sems)), 6
        ),
        "countstar_tcd_sem_median_million_per_ml": round(
            float(statistics.median(tcd_sems)), 6
        ),
        "archive_total_feed_g": round(archive_total_feed_g, 4),
        "window_total_feed_g": round(window_total_feed_g, 4),
        "integrated_feed_g": round(integrated_feed_g, 4),
        "window_total_naoh_g": round(window_total_naoh_g, 4),
        "integrated_naoh_g": round(integrated_naoh_g, 4),
        "peak_logged_inline_volume_l": round(peak_logged_inline_l, 6),
        "volume_closure_checkpoint_max_rel_err_pct": round(max_rel_err_pct, 4),
        "volume_closure_fullres_max_rel_err_pct": round(fullres_max_rel_err_pct, 4),
        "volume_closure_fullres_inline_points": fullres_points,
        "bleed_count": len(bleed_events_audit),
    }
    return csv_bytes, recipe_entry, run_audit


def _audit_excluded_contaminated_run(
    workbook_cache: dict[str, dict[str, list[list[Any]]]]
) -> dict[str, Any]:
    """Summarize quantitative contamination evidence for ``EXP011_R02``.

    Parameters
    ----------
    workbook_cache : dict
        Parsed worksheet cache containing ``EXP011_fed-batch.xlsx``.

    Returns
    -------
    dict
        Quantitative evidence justifying exclusion of ``EXP011_R02``.
    """
    sheets = workbook_cache["Individual raw data tables/EXP011_fed-batch.xlsx"]
    cell_rows = [
        row for row in sheets["R02_offline_CellAnalysis"][1:]
        if row and row[0] is not None
    ]
    med_rows = [
        row for row in sheets["R02_offline_MediumAnalysis"][1:]
        if row and row[0] is not None
    ]
    pp_rows = [
        row for row in sheets["R02_inline_ProcessParameters"][1:]
        if row and row[0] is not None
    ]
    feed_rows = [
        row for row in sheets["R02_online_Feed"][1:]
        if row and row[0] is not None and len(row) > 1 and row[1] is not None
    ]
    peak_vcd = max(float(r[1]) / CELLS_PER_MILLION_ML for r in cell_rows)  # [10^6 cells/mL]
    max_amm = max(
        float(r[3]) for r in med_rows if len(r) > 3 and r[3] is not None
    )  # [mmol/L]
    min_do = min(
        float(r[2]) for r in pp_rows if len(r) > 2 and r[2] is not None
    )  # [% air sat]
    total_feed_g = max(float(r[1]) for r in feed_rows)  # [g]
    return {
        "run_id": "EXP011_R02",
        "status": "excluded_contaminated",
        "reason": (
            "Bacterial contamination after ~51 h documented in Uhlendorff et al. "
            "(2026): dissolved O2 drops to 3.1% air saturation, ammonium spikes "
            "to 48.93 mmol/L, VCD collapses from 1.83 to 0.00 x 10^6 cells/mL, "
            "and feeding was terminated at 11.4 g."
        ),
        "peak_vcd_million_per_ml": round(peak_vcd, 4),
        "max_ammonium_mmol_l": round(max_amm, 4),
        "min_dissolved_o2_pct_air_sat": round(min_do, 2),
        "total_feed_g": round(total_feed_g, 2),
    }


def extract_from_archive(
    zip_path: Path = DEFAULT_CACHE_ZIP,
    data_dir: Path = DATA_DIR,
    *,
    write_provenance: bool = False,
) -> dict[str, Any]:
    """Extract and hash-verify the curated CHO-K1 subset from ``Dataset.zip``.

    Parameters
    ----------
    zip_path : pathlib.Path, optional
        Local path to the downloaded Zenodo ``Dataset.zip`` archive.
    data_dir : pathlib.Path, optional
        Target directory containing curated CSVs, ``recipes_extracted.json``,
        and ``provenance.json``.
    write_provenance : bool, optional
        If ``True``, write fresh ``data/provenance.json`` and extracted files
        (used during initial curation). If ``False`` (default), verify every
        extracted artifact against the pinned SHA-256 digests in
        ``data/provenance.json`` and refuse to overwrite tampered files.

    Returns
    -------
    dict
        Provenance manifest dictionary describing upstream checksums,
        extracted LF-normalized SHA-256 digests, and dataset audits.

    Raises
    ------
    FileNotFoundError
        If ``zip_path`` is absent, or if ``provenance.json`` is missing when
        ``write_provenance`` is ``False``.
    FileExistsError
        If an existing target file differs from the deterministically
        regenerated bytes when ``write_provenance`` is ``False``.
    ValueError
        If upstream checksums, raw/aligned cross-checks, volume closures, or
        pinned output SHA-256 digests fail verification.
    """
    archive_info = verify_archive_checksums(zip_path)
    out_dir = Path(data_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    provenance_path = out_dir / "provenance.json"

    existing_manifest: dict[str, Any] | None = None
    if not write_provenance:
        if not provenance_path.is_file():
            raise FileNotFoundError(
                f"Missing {provenance_path}; pass --write-provenance to initialize."
            )
        existing_manifest = json.loads(provenance_path.read_text(encoding="utf-8"))

    workbook_cache: dict[str, dict[str, list[list[Any]]]] = {}
    outputs: dict[str, bytes] = {}
    recipes_doc: dict[str, Any] = {
        "schema_version": 1,
        "feed_glucose_g_l": FEED_GLUCOSE_G_L,
        "stock_density_kg_l": STOCK_DENSITY_KG_L,
        "assumptions": (
            "Feed glucose concentration is 20.0 g/L per Sartorius/Xell 4Cell "
            "Basic Feed documentation. Feed and NaOH gravimetric balance logs "
            "are converted to volume at 1.000 kg/L, matching the bioreactor's "
            "logged inline Liquid volume (L) within 0.05%-0.91% at offline/event "
            "checkpoints and 1.09%-2.88% across all 1-min inline timestamps inside "
            "[0, runtime_h]. NaOH is modeled as a nutrient-free dilution inlet "
            "(ionic chemistry omitted). Offline withdrawals and EXP010 bleeds are "
            "modeled as well-mixed discrete sample events. Piecewise-interval "
            "averaging over offline sample intervals smears EXP012_R01's 1.51 g "
            "feed step at 48.0000 h (0.00 g through 47.9917 h; 0.55% of total "
            "feed) backward across [40.0, 48.0] h (~0.189 mL/h). Raw .xlsx "
            "leaves t = 0 h lactate and ammonium blank (below detection/"
            "quantification limit); ODE initial conditions assume L(0) = 0 g/L "
            "and A(0) = 0 mmol/L."
        ),
        "runs": {},
    }
    run_audits: dict[str, Any] = {}

    with zipfile.ZipFile(zip_path) as archive:
        for exp_id, mode, reactor in EXTRACTED_RUNS:
            run_id = f"{exp_id}_{reactor}"
            csv_bytes, recipe_entry, run_audit = _extract_single_run(
                archive, workbook_cache, exp_id, mode, reactor
            )
            outputs[f"{run_id}_offline.csv"] = csv_bytes
            recipes_doc["runs"][run_id] = recipe_entry
            run_audits[run_id] = run_audit

        contaminated_audit = _audit_excluded_contaminated_run(workbook_cache)

    recipes_bytes = (
        json.dumps(recipes_doc, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    ).encode("utf-8")
    outputs["recipes_extracted.json"] = recipes_bytes

    extracted_hashes = {
        filename: lf_sha256_bytes(content)
        for filename, content in sorted(outputs.items())
    }
    decl_path = out_dir / "observations_declaration.json"
    if decl_path.is_file():
        extracted_hashes["observations_declaration.json"] = lf_sha256_bytes(
            decl_path.read_bytes()
        )
    attr_path = out_dir / "ATTRIBUTION.md"
    if attr_path.is_file():
        extracted_hashes["ATTRIBUTION.md"] = lf_sha256_bytes(attr_path.read_bytes())

    manifest: dict[str, Any] = {
        "schema_version": 1,
        "upstream": {
            "title": (
                "Dataset Based on Chinese Hamster Ovary (CHO) Cultivations "
                "including Turbidity, Permittivity, O2 and CO2 Measurements"
            ),
            "creators": [
                "Uhlendorff, Selina",
                "Fulek, Ruwen",
                "Eimler, Jonas",
                "Pein-Hackelbusch, Miriam",
                "Frahm, Björn",
            ],
            "doi": UPSTREAM_DOI,
            "concept_doi": UPSTREAM_CONCEPT_DOI,
            "companion_preprint_doi": UPSTREAM_PREPRINT_DOI,
            "license": UPSTREAM_LICENSE,
            "license_uri": UPSTREAM_LICENSE_URI,
            "archive": archive_info,
        },
        "unit_and_physical_assumptions": {
            "cell_bookkeeping_basis": (
                "viable_cells and dead_cells use formal molecular weight "
                "mw = 1.0 g/mol in inputs/thermo.json so 1 formal g/L equals "
                "10^6 cells/mL (10^9 cells/L)."
            ),
            "offline_cell_counter": (
                "Countstar BioTech automated image-based cell analyzer "
                "(per companion descriptor 10.20944/preprints202611.0377.v1)."
            ),
            "vessel_volume_envelope": {
                "equipment_max_working_volume_l": EQUIPMENT_MAX_VESSEL_VOLUME_L,
                "historical_fed_batch_operating_envelope_l": (
                    "~0.55-0.8 L nominal (EXP012_R02 reaches 0.80263 L logged at "
                    "219.0 h, inline peak 0.80761 L; EXP010_R01 peaks at 0.86676 L "
                    "prior to bleed withdrawals)."
                ),
                "conservative_mbdoe_design_limit_l": CONSERVATIVE_DESIGN_VOLUME_L,
                "design_limit_note": (
                    "0.80 L is a conservative MBDoE design assumption leaving "
                    "0.20 L headspace below the 1.0 L equipment limit."
                ),
            },
            "feed_glucose_g_l": FEED_GLUCOSE_G_L,
            "feed_glucose_source": (
                "Sartorius / Xell 4Cell Basic Feed product specification (20 g/L D-glucose)."
            ),
            "stock_density_kg_l": STOCK_DENSITY_KG_L,
            "stock_density_justification": (
                "Assumed 1.000 kg/L gravimetric-to-volume conversion matching "
                "the bioreactor control system's inline Liquid volume (L) "
                "integration within 0.05%-0.91% at offline/event checkpoints "
                "and 1.09%-2.88% across all full-resolution 1-min inline "
                "timestamps inside [0, runtime_h]."
            ),
            "piecewise_feed_onset_approximation": (
                "In EXP012_R01, raw R01_online_Feed reads 0.00 g through 47.9917 h "
                "and jumps to 1.51 g at 48.0000 h. Averaging cumulative balance "
                "increments over the [40.0, 48.0] h offline sampling interval "
                "distributes that 1.51 g step (0.55% of total feed) across "
                "40.0-48.0 h (~0.189 mL/h), smearing feed onset backward by 8 h."
            ),
            "left_censoring_policy": (
                "Raw .xlsx offline_MediumAnalysis leaves metabolite concentrations "
                "below the analyzer's detection/quantification limit blank (None) "
                "without an explicitly published numeric LOD in the companion "
                "descriptor (10.20944/preprints202611.0377.v1), whereas aligned "
                ".csv files zero-fill those cells to 0.0. Curated CSVs preserve "
                "raw .xlsx blanks as NaN to avoid fabricating zero-valued early "
                "Lactate/Ammonium or left-censored post-depletion Glucose "
                "observations. For ODE initialization at t = 0 h, blank initial "
                "Lactate and Ammonium are explicitly assumed to be 0.0 g/L and "
                "0.0 mmol/L."
            ),
            "unmeasured_l_glutamine": (
                "L-glutamine is not measured in the Zenodo offline assays; "
                "ammonium generation is modeled via lumped growth- and "
                "maintenance-associated kinetics."
            ),
        },
        "run_selection": {
            "calibration_runs": ["EXP012_R01", "EXP012_R02"],
            "holdout_runs": ["EXP011_R01"],
            "holdout_context": (
                "EXP011_R01 is an independent, intervened out-of-campaign TCX6D "
                "holdout: following bacterial contamination in parallel reactor "
                "EXP011_R02, antibiotics were administered to both EXP011 reactors "
                "as a precaution, and EXP011 also used a modified lower impeller "
                "configuration (companion descriptor 10.20944/preprints202611.0377.v1)."
            ),
            "extracted_non_calibration_fed_batch_runs": ["EXP010_R01", "EXP010_R02"],
            "excluded_runs": [contaminated_audit],
            "basal_medium_compatibility_audit": {
                "tcx6d_homogeneous_fed_batch_set": (
                    "EXP011_R01, EXP012_R01, and EXP012_R02 share identical "
                    "initial osmolality (320-323 mOsmol/kg), early exponential "
                    "growth rate (mu_0_48 = 0.030-0.034 1/h), glycolytic lactate "
                    "yield (~0.70 g/g), and bleed-free fed-batch operation without "
                    "post-depletion lactate re-consumption. EXP011_R01 additionally "
                    "received precautionary antibiotics after EXP011_R02 contaminated "
                    "and used a modified lower impeller configuration."
                ),
                "tc42_exp010_incompatibility": (
                    "EXP010_R01 and EXP010_R02 exhibit lower initial osmolality "
                    "(298-299 mOsmol/kg, matching TC-42 batch runs EXP001-EXP007), "
                    "an ~18 h initial lag (mu_0_48 = 0.013-0.017 1/h), ~2x higher "
                    "biomass yield on glucose, lower lactate yield (~0.48 g/g), "
                    "817-857 g total feed, and four large bleed withdrawals "
                    "(87-300 mL). Pooling EXP010 with EXP012 inflates reduced "
                    "chi-square s^2 by >20x (59.3 vs 2.7). EXP010_R01/R02 are "
                    "retained in data/ for recipe and bleed volume-closure "
                    "verification but excluded from TCX6D kinetic calibration."
                ),
                "batch_runs_exp001_to_exp009": (
                    "Batch runs EXP001-EXP009 exhibit post-glucose-depletion "
                    "lactate re-consumption at low osmolality (~260-280 mOsmol/kg), "
                    "outside the high-lactate fed-batch kinetic regime modeled here."
                ),
            },
        },
        "run_audits": run_audits,
        "extracted_sha256_lf": extracted_hashes,
    }

    if not write_provenance:
        assert existing_manifest is not None
        pinned_hashes = existing_manifest.get("extracted_sha256_lf", {})
        for filename, content in outputs.items():
            actual = lf_sha256_bytes(content)
            expected = pinned_hashes.get(filename)
            if expected != actual:
                raise ValueError(
                    f"Extracted SHA-256 mismatch for {filename}: "
                    f"actual {actual} != pinned {expected}."
                )
            target = out_dir / filename
            if target.exists() and lf_sha256_bytes(target.read_bytes()) != actual:
                raise FileExistsError(
                    f"Refusing to overwrite modified file {target}."
                )
        for filename, content in outputs.items():
            target = out_dir / filename
            if not target.exists():
                target.write_bytes(content)
        return existing_manifest

    for filename, content in outputs.items():
        (out_dir / filename).write_bytes(content)
    prov_bytes = (
        json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    ).encode("utf-8")
    provenance_path.write_bytes(prov_bytes)
    return manifest


def verify_curated_data(data_dir: Path = DATA_DIR) -> dict[str, str]:
    """Verify every curated data file against ``provenance.json`` LF SHA-256 digests.

    Parameters
    ----------
    data_dir : pathlib.Path, optional
        Directory holding ``provenance.json`` and the curated data files.

    Returns
    -------
    dict of str to str
        Verified mapping of relative filename to LF-normalized SHA-256 digest.

    Raises
    ------
    FileNotFoundError
        If ``provenance.json`` or any pinned curated file is missing.
    ValueError
        If any file's LF-normalized SHA-256 digest differs from ``provenance.json``.
    """
    folder = Path(data_dir)
    prov_path = folder / "provenance.json"
    if not prov_path.is_file():
        raise FileNotFoundError(f"Missing provenance manifest: {prov_path}")
    manifest = json.loads(prov_path.read_text(encoding="utf-8"))
    pinned = manifest.get("extracted_sha256_lf")
    if not isinstance(pinned, dict) or not pinned:
        raise ValueError("provenance.json lacks extracted_sha256_lf digests.")

    verified: dict[str, str] = {}
    for filename, expected_sha in pinned.items():
        file_path = folder / filename
        if not file_path.is_file():
            raise FileNotFoundError(f"Missing pinned curated file: {file_path}")
        actual_sha = lf_sha256_bytes(file_path.read_bytes())
        if actual_sha != expected_sha:
            raise ValueError(
                f"SHA-256 mismatch for {filename}: actual {actual_sha} != pinned {expected_sha}."
            )
        verified[filename] = actual_sha
    return verified


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for deterministic extraction and SHA-256 verification.

    Parameters
    ----------
    argv : list of str, optional
        Command-line arguments. Defaults to ``sys.argv[1:]``.

    Returns
    -------
    int
        Process exit code (0 on success).
    """
    parser = argparse.ArgumentParser(
        description="Extract or verify the curated CHO-K1 fed-batch dataset from Zenodo."
    )
    parser.add_argument(
        "--zip-path",
        type=Path,
        default=DEFAULT_CACHE_ZIP,
        help="Path to local Zenodo Dataset.zip archive.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DATA_DIR,
        help="Target directory for curated data files and provenance.json.",
    )
    parser.add_argument(
        "--write-provenance",
        action="store_true",
        help="Write fresh extracted files and provenance.json digests.",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Verify committed curated files against data/provenance.json without Dataset.zip.",
    )
    args = parser.parse_args(argv)
    if args.verify_only:
        verified = verify_curated_data(args.data_dir)
        print(f"Verified {len(verified)} curated files against {args.data_dir / 'provenance.json'}.")
        return 0
    manifest = extract_from_archive(
        args.zip_path, args.data_dir, write_provenance=args.write_provenance
    )
    print(
        f"Verified archive {manifest['upstream']['archive']['filename']} "
        f"(MD5={manifest['upstream']['archive']['md5']}) and "
        f"{len(manifest['extracted_sha256_lf'])} curated artifacts."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
