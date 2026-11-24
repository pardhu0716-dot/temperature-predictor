#!/usr/bin/env python3
"""
Deterministic Generator & Validator for Unseen Power Trace Pilot C-01C.

Creates a 200-step (2.00 s at dt = 0.01 s) asynchronous, per-core varying power trace
for Style_1/fp_001 under:
    stage_c/transient/simulations/c01c/c01c_unseen.ptrace

Design Characteristics:
  - Big cores (Core_0_L0, Core_1_L0): strictly within [10.0, 20.0] W.
  - Little cores (Core_2_L0 .. Core_7_L0): strictly within [5.0, 10.0] W.
  - Passive blocks (FILL_0_L0 .. FILL_2_L0): strictly 0.0 W in every step.
  - Asynchronous per-core transitions: unlike C-01A (constant) and C-01B (4 synchronous
    chip-wide phases), each of the 8 active cores switches on its own independent schedule,
    combining short 10-20 step (0.10-0.20 s) bursts and longer 40-60 step (0.40-0.60 s) holds.
  - Deterministic & explicitly scheduled (seed=None / closed-form interval table), saved
    alongside c01c_power_schedule.json.
"""

import hashlib
import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from data_loader import (
    DEFAULT_C01A_DIR,
    DEFAULT_C01B_DIR,
    DEFAULT_DT_SECONDS,
    EXPECTED_CORE_NAMES,
    EXPECTED_FILL_NAMES,
    EXPECTED_NUM_STEPS,
    PROJECT_ROOT,
    _read_trace_table,
    compute_sha256,
)

C01C_DIR = PROJECT_ROOT / "stage_c/transient/simulations/c01c"
C01C_PTRACE_PATH = C01C_DIR / "c01c_unseen.ptrace"
C01C_SCHEDULE_JSON_PATH = C01C_DIR / "c01c_power_schedule.json"

ALL_11_BLOCKS: Tuple[str, ...] = EXPECTED_CORE_NAMES + EXPECTED_FILL_NAMES

# Deterministic per-core segment schedule: list of (start_row_1based, end_row_1based_inclusive, power_w)
# Every core's segments partition rows 1..200 and include both short 10-20 step bursts and 40-60 step holds.
CORE_SCHEDULES: Dict[str, List[Tuple[int, int, float]]] = {
    "Core_0_L0": [  # Big core [10, 20] W: 40-step hold, 15-step burst, 45-step hold, 20-step burst, 50-step hold, 30-step tail
        (1, 40, 12.0),
        (41, 55, 19.5),
        (56, 100, 11.0),
        (101, 120, 18.0),
        (121, 170, 13.5),
        (171, 200, 16.5),
    ],
    "Core_1_L0": [  # Big core [10, 20] W: 20-step burst, 50-step hold, 15-step dip, 55-step hold, 15-step burst, 45-step hold
        (1, 20, 18.5),
        (21, 70, 11.5),
        (71, 85, 10.0),
        (86, 140, 19.0),
        (141, 155, 12.5),
        (156, 200, 14.5),
    ],
    "Core_2_L0": [  # Little core [5, 10] W: 50-step hold, 10-step burst, 45-step hold, 15-step burst, 40-step hold, 40-step hold
        (1, 50, 5.5),
        (51, 60, 9.8),
        (61, 105, 6.2),
        (106, 120, 9.2),
        (121, 160, 5.8),
        (161, 200, 8.4),
    ],
    "Core_3_L0": [  # Little core [5, 10] W: 15-step burst, 45-step hold, 20-step burst, 60-step hold, 20-step burst, 40-step hold
        (1, 15, 9.5),
        (16, 60, 5.2),
        (61, 80, 8.8),
        (81, 140, 6.0),
        (141, 160, 9.6),
        (161, 200, 7.0),
    ],
    "Core_4_L0": [  # Little core [5, 10] W: 60-step hold, 15-step burst, 40-step hold, 10-step burst, 50-step hold, 25-step tail
        (1, 60, 6.5),
        (61, 75, 9.9),
        (76, 115, 5.4),
        (116, 125, 9.4),
        (126, 175, 7.2),
        (176, 200, 5.6),
    ],
    "Core_5_L0": [  # Little core [5, 10] W: 30-step hold, 20-step burst, 50-step hold, 15-step dip, 45-step hold, 40-step hold
        (1, 30, 7.5),
        (31, 50, 9.7),
        (51, 100, 5.5),
        (101, 115, 5.0),
        (116, 160, 8.9),
        (161, 200, 6.4),
    ],
    "Core_6_L0": [  # Little core [5, 10] W: 10-step burst, 50-step hold, 15-step burst, 45-step hold, 20-step burst, 60-step hold
        (1, 10, 9.9),
        (11, 60, 5.8),
        (61, 75, 9.5),
        (76, 120, 6.6),
        (121, 140, 10.0),
        (141, 200, 5.3),
    ],
    "Core_7_L0": [  # Little core [5, 10] W: 45-step hold, 20-step burst, 55-step hold, 15-step burst, 45-step hold, 20-step burst
        (1, 45, 6.0),
        (46, 65, 9.3),
        (66, 120, 5.6),
        (121, 135, 9.7),
        (136, 180, 6.8),
        (181, 200, 8.6),
    ],
}


def build_c01c_power_matrix() -> np.ndarray:
    """Build the (200, 11) power matrix for C-01C from CORE_SCHEDULES."""
    mat = np.zeros((EXPECTED_NUM_STEPS, len(ALL_11_BLOCKS)), dtype=np.float64)

    for c_idx, core_name in enumerate(EXPECTED_CORE_NAMES):
        segments = CORE_SCHEDULES[core_name]
        covered = np.zeros(EXPECTED_NUM_STEPS, dtype=bool)
        is_big = core_name in ("Core_0_L0", "Core_1_L0")
        p_min, p_max = (10.0, 20.0) if is_big else (5.0, 10.0)

        for r_start, r_end, p_val in segments:
            if not (1 <= r_start <= r_end <= EXPECTED_NUM_STEPS):
                raise ValueError(f"Invalid row range ({r_start}, {r_end}) for {core_name}")
            if not (p_min <= p_val <= p_max):
                raise ValueError(f"Power {p_val} W out of bounds [{p_min}, {p_max}] for {core_name}")
            for r in range(r_start - 1, r_end):
                if covered[r]:
                    raise ValueError(f"Overlapping schedule at row {r + 1} for {core_name}")
                covered[r] = True
                mat[r, c_idx] = p_val

        if not np.all(covered):
            raise ValueError(f"Incomplete row coverage for {core_name}")

    # Columns 8, 9, 10 are FILL_0_L0, FILL_1_L0, FILL_2_L0 -> already 0.0 W
    return mat


def validate_and_write_c01c_ptrace(
    ptrace_path: Path = C01C_PTRACE_PATH,
    schedule_json_path: Path = C01C_SCHEDULE_JSON_PATH,
) -> Dict[str, object]:
    """Generate, write, and validate c01c_unseen.ptrace and its schedule metadata JSON."""
    mat = build_c01c_power_matrix()

    # Check independence against C-01A and C-01B power traces
    _, c01a_rows = _read_trace_table(DEFAULT_C01A_DIR / "fp_001_transient.ptrace")
    _, c01b_rows = _read_trace_table(DEFAULT_C01B_DIR / "c01b_dynamic.ptrace")
    c01a_mat = np.array(c01a_rows, dtype=np.float64)
    c01b_mat = np.array(c01b_rows, dtype=np.float64)

    if np.allclose(mat, c01a_mat) or np.allclose(mat, c01b_mat):
        raise ValueError("C-01C power matrix duplicates C-01A or C-01B!")

    # Verify that Big cores do not move identically and Little cores do not move identically
    if np.allclose(mat[:, 0], mat[:, 1]):
        raise ValueError("Big cores Core_0_L0 and Core_1_L0 have identical schedules!")
    for i in range(2, 8):
        for j in range(i + 1, 8):
            if np.allclose(mat[:, i], mat[:, j]):
                raise ValueError(f"Little cores {EXPECTED_CORE_NAMES[i]} and {EXPECTED_CORE_NAMES[j]} are identical!")

    ptrace_path.parent.mkdir(parents=True, exist_ok=True)
    with ptrace_path.open("w", encoding="utf-8", newline="\n") as f:
        f.write("\t".join(ALL_11_BLOCKS) + "\n")
        for r in range(EXPECTED_NUM_STEPS):
            row_strs = [f"{mat[r, c]:.1f}" for c in range(len(ALL_11_BLOCKS))]
            f.write("\t".join(row_strs) + "\n")

    # Round-trip validation of written file
    raw_bytes = ptrace_path.read_bytes()
    if not raw_bytes.endswith(b"\n") or raw_bytes.endswith(b"\r\n"):
        raise ValueError("c01c_unseen.ptrace must end with LF newline")

    headers, rows = _read_trace_table(ptrace_path)
    if tuple(headers) != ALL_11_BLOCKS:
        raise ValueError(f"Header mismatch: {headers}")
    if len(rows) != EXPECTED_NUM_STEPS:
        raise ValueError(f"Row count mismatch: {len(rows)}")

    read_mat = np.array(rows, dtype=np.float64)
    if not np.all(np.isfinite(read_mat)):
        raise ValueError("Non-finite values in c01c_unseen.ptrace")
    if not np.allclose(read_mat, mat, atol=0.0, rtol=0.0):
        raise ValueError("Round-trip mismatch in c01c_unseen.ptrace")

    # Compute summary statistics
    active_power = read_mat[:, :8]
    total_chip_power_per_step = np.sum(active_power, axis=1)
    distinct_vectors = len({tuple(row) for row in active_power.tolist()})

    # Count distinct switching boundary steps across the chip
    transition_steps = []
    for r in range(1, EXPECTED_NUM_STEPS):
        if not np.allclose(active_power[r], active_power[r - 1]):
            transition_steps.append(r + 1)  # 1-based row index where new power takes effect

    metadata = {
        "experiment_id": "C-01C",
        "description": "Unseen asynchronous per-core varying transient power workload (short 10-20 step bursts + 40-60 step holds)",
        "generation_method": "Deterministic explicit per-core piecewise-constant schedule (no random seed needed)",
        "ptrace_path": str(ptrace_path),
        "ptrace_sha256": compute_sha256(ptrace_path),
        "num_steps": EXPECTED_NUM_STEPS,
        "dt_seconds": DEFAULT_DT_SECONDS,
        "total_duration_seconds": EXPECTED_NUM_STEPS * DEFAULT_DT_SECONDS,
        "block_order": list(ALL_11_BLOCKS),
        "distinct_8core_power_vectors": distinct_vectors,
        "chip_transition_rows_1based": transition_steps,
        "num_chip_transitions": len(transition_steps),
        "total_chip_power_w": {
            "min": float(np.min(total_chip_power_per_step)),
            "max": float(np.max(total_chip_power_per_step)),
            "mean": float(np.mean(total_chip_power_per_step)),
            "initial_step1": float(total_chip_power_per_step[0]),
            "final_step200": float(total_chip_power_per_step[-1]),
        },
        "per_core_schedules": {
            core: [
                {
                    "start_row": s,
                    "end_row": e,
                    "duration_steps": e - s + 1,
                    "time_interval_s": [round((s - 1) * DEFAULT_DT_SECONDS, 2), round(e * DEFAULT_DT_SECONDS, 2)],
                    "power_w": p,
                }
                for (s, e, p) in segs
            ]
            for core, segs in CORE_SCHEDULES.items()
        },
        "per_core_power_summary_w": {
            EXPECTED_CORE_NAMES[i]: {
                "min": float(np.min(active_power[:, i])),
                "max": float(np.max(active_power[:, i])),
                "mean": float(np.mean(active_power[:, i])),
            }
            for i in range(8)
        },
    }

    schedule_json_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return metadata


if __name__ == "__main__":
    meta = validate_and_write_c01c_ptrace()
    print(f"Generated and validated {meta['ptrace_path']}")
    print(f"SHA-256: {meta['ptrace_sha256']}")
    print(f"Distinct 8-core power vectors: {meta['distinct_8core_power_vectors']}")
    print(f"Total chip transitions: {meta['num_chip_transitions']} at rows {meta['chip_transition_rows_1based']}")
    print(f"Total chip power range: {meta['total_chip_power_w']['min']:.1f} W .. {meta['total_chip_power_w']['max']:.1f} W (mean {meta['total_chip_power_w']['mean']:.2f} W)")
