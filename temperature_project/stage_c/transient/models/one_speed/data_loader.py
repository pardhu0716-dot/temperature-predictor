#!/usr/bin/env python3
"""
Reusable Data Loader & Validator for Stage C One-Speed Transient Temperature Predictor.

Reads and validates:
  1. Stage A calibrated 8x8 thermal resistance matrix R (Style_1/fp_001).
  2. Transient power trace (.ptrace) and HotSpot transient temperature trace (.ttrace)
     for Pilot C-01A (constant power) and Pilot C-01B (4-phase dynamic power).

All operations are strictly read-only on Stage A and simulation files.
"""

import csv
import hashlib
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

PROJECT_ROOT = Path("/home/pardhu/temperature_project")
DEFAULT_R_MATRIX_PATH = (
    PROJECT_ROOT
    / "dataset/Sample_dataset/2D_floorplans/Style_1/fp_001/generated_samples/thermal_matrix_fp001.csv"
)
DEFAULT_C01A_DIR = PROJECT_ROOT / "stage_c/transient/simulations/c01a"
DEFAULT_C01B_DIR = PROJECT_ROOT / "stage_c/transient/simulations/c01b"

EXPECTED_CORE_NAMES: Tuple[str, ...] = (
    "Core_0_L0",
    "Core_1_L0",
    "Core_2_L0",
    "Core_3_L0",
    "Core_4_L0",
    "Core_5_L0",
    "Core_6_L0",
    "Core_7_L0",
)
EXPECTED_FILL_NAMES: Tuple[str, ...] = (
    "FILL_0_L0",
    "FILL_1_L0",
    "FILL_2_L0",
)
KELVIN_OFFSET: float = 273.15
AMBIENT_TEMP_K: float = 318.15
AMBIENT_TEMP_C: float = AMBIENT_TEMP_K - KELVIN_OFFSET  # 45.0 °C
DEFAULT_DT_SECONDS: float = 0.01
EXPECTED_NUM_STEPS: int = 200


@dataclass(frozen=True)
class ResistanceMatrixData:
    """Container for the fixed Stage A 8x8 thermal resistance matrix R."""

    path: Path
    sha256: str
    core_names: Tuple[str, ...]
    matrix_k_per_w: np.ndarray  # shape (8, 8), float64


@dataclass(frozen=True)
class TransientSequenceData:
    """Validated 200-step transient power and ground-truth temperature sequence."""

    experiment_id: str
    ptrace_path: Path
    ttrace_path: Path
    ptrace_sha256: str
    ttrace_sha256: str
    core_names: Tuple[str, ...]
    dt_seconds: float
    init_temp_c: float
    num_steps: int
    power_w: np.ndarray        # shape (200, 8), float64, Watts
    hotspot_temp_k: np.ndarray # shape (200, 8), float64, Kelvin
    hotspot_temp_c: np.ndarray # shape (200, 8), float64, Celsius


def compute_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def load_resistance_matrix(
    csv_path: Path = DEFAULT_R_MATRIX_PATH,
    expected_cores: Tuple[str, ...] = EXPECTED_CORE_NAMES,
) -> ResistanceMatrixData:
    """
    Load and validate the fixed Stage A 8x8 thermal resistance matrix R for Style_1/fp_001.
    """
    csv_path = Path(csv_path)
    if not csv_path.is_file():
        raise FileNotFoundError(f"Stage A thermal resistance matrix not found: {csv_path}")

    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        rows = [row for row in reader if any(cell.strip() for cell in row)]

    if len(rows) != len(expected_cores) + 1:
        raise ValueError(
            f"Expected {len(expected_cores) + 1} rows in {csv_path}, got {len(rows)}"
        )

    header_cores = tuple(c.strip() for c in rows[0][1:])
    if header_cores != expected_cores:
        raise ValueError(
            f"Resistance matrix column headers {header_cores} do not match expected {expected_cores}"
        )

    matrix = np.zeros((len(expected_cores), len(expected_cores)), dtype=np.float64)
    row_cores: List[str] = []

    for idx, row in enumerate(rows[1:]):
        if len(row) != len(expected_cores) + 1:
            raise ValueError(f"Malformed row {idx + 1} in {csv_path}: {row}")
        r_core = row[0].strip()
        row_cores.append(r_core)
        vals = [float(x) for x in row[1:]]
        if not all(math.isfinite(v) and v > 0.0 for v in vals):
            raise ValueError(f"Non-finite or non-positive resistance entry in row {r_core}")
        matrix[idx, :] = vals

    if tuple(row_cores) != expected_cores:
        raise ValueError(
            f"Resistance matrix row headers {tuple(row_cores)} do not match expected {expected_cores}"
        )

    return ResistanceMatrixData(
        path=csv_path,
        sha256=compute_sha256(csv_path),
        core_names=expected_cores,
        matrix_k_per_w=matrix,
    )


def _read_trace_table(path: Path) -> Tuple[List[str], List[List[float]]]:
    """Read a whitespace-delimited HotSpot .ptrace or .ttrace file into (headers, rows)."""
    if not path.is_file():
        raise FileNotFoundError(f"Required trace file not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip() and not line.strip().startswith("#")]

    if len(lines) < 2:
        raise ValueError(f"Trace file {path} must contain a header and at least one data row")

    headers = lines[0].split()
    if len(set(headers)) != len(headers):
        raise ValueError(f"Duplicate column names in {path}: {headers}")

    data_rows: List[List[float]] = []
    for line_idx, line in enumerate(lines[1:], start=1):
        parts = line.split()
        if len(parts) != len(headers):
            raise ValueError(
                f"Column count mismatch at row {line_idx} in {path}: "
                f"expected {len(headers)}, got {len(parts)}"
            )
        vals = [float(x) for x in parts]
        if not all(math.isfinite(v) for v in vals):
            raise ValueError(f"Non-finite value at row {line_idx} in {path}")
        data_rows.append(vals)

    return headers, data_rows


def load_transient_sequence(
    experiment_id: str,
    ptrace_path: Path,
    ttrace_path: Path,
    expected_cores: Tuple[str, ...] = EXPECTED_CORE_NAMES,
    expected_fills: Tuple[str, ...] = EXPECTED_FILL_NAMES,
    expected_steps: int = EXPECTED_NUM_STEPS,
    dt_seconds: float = DEFAULT_DT_SECONDS,
    init_temp_c: float = AMBIENT_TEMP_C,
    verify_c01a_constant: bool = False,
    verify_c01b_phases: bool = False,
) -> TransientSequenceData:
    """
    Load and validate a paired (.ptrace, .ttrace) transient sequence, matching columns
    strictly by block name and excluding passive FILL blocks from active core arrays.
    """
    ptrace_path = Path(ptrace_path)
    ttrace_path = Path(ttrace_path)

    p_headers, p_rows = _read_trace_table(ptrace_path)
    t_headers, t_rows = _read_trace_table(ttrace_path)

    if len(p_rows) != expected_steps:
        raise ValueError(
            f"{experiment_id}: expected {expected_steps} power rows in {ptrace_path}, got {len(p_rows)}"
        )
    if len(t_rows) != expected_steps:
        raise ValueError(
            f"{experiment_id}: expected {expected_steps} temperature rows in {ttrace_path}, got {len(t_rows)}"
        )

    p_idx_map: Dict[str, int] = {name: i for i, name in enumerate(p_headers)}
    t_idx_map: Dict[str, int] = {name: i for i, name in enumerate(t_headers)}

    missing_p = [c for c in expected_cores if c not in p_idx_map]
    missing_t = [c for c in expected_cores if c not in t_idx_map]
    if missing_p:
        raise ValueError(f"{experiment_id}: missing active cores in ptrace: {missing_p}")
    if missing_t:
        raise ValueError(f"{experiment_id}: missing active cores in ttrace: {missing_t}")

    # Verify passive FILL columns exist and have strictly 0 W power in ptrace
    for fill_name in expected_fills:
        if fill_name not in p_idx_map:
            raise ValueError(f"{experiment_id}: missing passive block {fill_name} in {ptrace_path}")
        f_col = p_idx_map[fill_name]
        for r_i, row in enumerate(p_rows, start=1):
            if row[f_col] != 0.0:
                raise ValueError(
                    f"{experiment_id}: non-zero power {row[f_col]} W on {fill_name} at row {r_i}"
                )

    power_w = np.zeros((expected_steps, len(expected_cores)), dtype=np.float64)
    hotspot_temp_k = np.zeros((expected_steps, len(expected_cores)), dtype=np.float64)

    for c_i, core_name in enumerate(expected_cores):
        p_col = p_idx_map[core_name]
        t_col = t_idx_map[core_name]
        for r_i in range(expected_steps):
            p_val = p_rows[r_i][p_col]
            t_val = t_rows[r_i][t_col]
            if p_val < 0.0:
                raise ValueError(
                    f"{experiment_id}: negative power {p_val} W for {core_name} at row {r_i + 1}"
                )
            if t_val <= KELVIN_OFFSET:
                raise ValueError(
                    f"{experiment_id}: temperature {t_val} K <= 273.15 K for {core_name} at row {r_i + 1}"
                )
            power_w[r_i, c_i] = p_val
            hotspot_temp_k[r_i, c_i] = t_val

    hotspot_temp_c = hotspot_temp_k - KELVIN_OFFSET

    if verify_c01a_constant:
        expected_c01a = np.array([20.0, 20.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0], dtype=np.float64)
        if not np.allclose(power_w, expected_c01a, atol=0.0, rtol=0.0):
            raise ValueError(f"{experiment_id}: power trace does not match constant 20W/8W profile")

    if verify_c01b_phases:
        phases = [
            (0, 50, np.array([10.0, 10.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0])),
            (50, 100, np.array([20.0, 20.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0])),
            (100, 150, np.array([10.0, 10.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0])),
            (150, 200, np.array([15.0, 15.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0])),
        ]
        for start, end, expected_vec in phases:
            if not np.allclose(power_w[start:end, :], expected_vec, atol=0.0, rtol=0.0):
                raise ValueError(
                    f"{experiment_id}: phase rows {start + 1}..{end} mismatch expected {expected_vec}"
                )

    return TransientSequenceData(
        experiment_id=experiment_id,
        ptrace_path=ptrace_path,
        ttrace_path=ttrace_path,
        ptrace_sha256=compute_sha256(ptrace_path),
        ttrace_sha256=compute_sha256(ttrace_path),
        core_names=expected_cores,
        dt_seconds=float(dt_seconds),
        init_temp_c=float(init_temp_c),
        num_steps=expected_steps,
        power_w=power_w,
        hotspot_temp_k=hotspot_temp_k,
        hotspot_temp_c=hotspot_temp_c,
    )


def load_c01a_and_c01b(
    c01a_dir: Path = DEFAULT_C01A_DIR,
    c01b_dir: Path = DEFAULT_C01B_DIR,
) -> Tuple[TransientSequenceData, TransientSequenceData]:
    """Load and validate both C-01A and C-01B as independent 200-step sequences."""
    c01a = load_transient_sequence(
        experiment_id="C-01A",
        ptrace_path=Path(c01a_dir) / "fp_001_transient.ptrace",
        ttrace_path=Path(c01a_dir) / "c01a_constant.ttrace",
        verify_c01a_constant=True,
    )
    c01b = load_transient_sequence(
        experiment_id="C-01B",
        ptrace_path=Path(c01b_dir) / "c01b_dynamic.ptrace",
        ttrace_path=Path(c01b_dir) / "c01b_dynamic.ttrace",
        verify_c01b_phases=True,
    )
    return c01a, c01b
