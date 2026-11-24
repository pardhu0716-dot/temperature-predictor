#!/usr/bin/env python3
"""
Deterministic Seeded Power Trace Generator & Validator for Independent Validation C-01D.

Creates a new 200-step (2.00 s at dt = 0.01 s) transient power workload for Style_1/fp_001
using fixed random seed `RANDOM_SEED = 20261119` (without inspecting or using any model
predictions or errors to select or tune the workload).

Saved outputs:
  - stage_c/transient/simulations/c01d/c01d_independent.ptrace
  - stage_c/transient/simulations/c01d/c01d_power_schedule.json
  - stage_c/transient/validation/c01d/c01d_power_schedule.json

Workload characteristics:
  - Big cores (Core_0_L0, Core_1_L0): strictly within [10.0, 20.0] W.
  - Little cores (Core_2_L0 .. Core_7_L0): strictly within [5.0, 10.0] W.
  - Passive blocks (FILL_0_L0 .. FILL_2_L0): strictly 0.0 W in every step.
  - Combines per-core asynchronous switching, short high-power bursts (6-14 steps),
    sudden power drops, opposing transitions across cores (some cores rising while
    others fall), stable hold plateaus (30-45 steps), and repeated heating/cooling cycles.
"""

import hashlib
import json
import math
import random
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

PROJECT_ROOT = Path("/home/pardhu/temperature_project")
C01A_DIR = PROJECT_ROOT / "stage_c/transient/simulations/c01a"
C01B_DIR = PROJECT_ROOT / "stage_c/transient/simulations/c01b"
C01C_DIR = PROJECT_ROOT / "stage_c/transient/simulations/c01c"
C01D_SIM_DIR = PROJECT_ROOT / "stage_c/transient/simulations/c01d"
C01D_VAL_DIR = PROJECT_ROOT / "stage_c/transient/validation/c01d"

C01D_PTRACE_PATH = C01D_SIM_DIR / "c01d_independent.ptrace"
C01D_SIM_SCHEDULE_JSON = C01D_SIM_DIR / "c01d_power_schedule.json"
C01D_VAL_SCHEDULE_JSON = C01D_VAL_DIR / "c01d_power_schedule.json"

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
ALL_11_BLOCKS: Tuple[str, ...] = EXPECTED_CORE_NAMES + EXPECTED_FILL_NAMES

NUM_STEPS: int = 200
DT_SECONDS: float = 0.01
RANDOM_SEED: int = 20261119


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def _read_ptrace_matrix(path: Path) -> Tuple[List[str], np.ndarray]:
    lines = [
        line.strip()
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    headers = lines[0].split()
    rows = [[float(x) for x in line.split()] for line in lines[1:]]
    return headers, np.array(rows, dtype=np.float64)


def generate_core_schedule_with_seed(seed: int = RANDOM_SEED) -> Dict[str, List[Tuple[int, int, float]]]:
    """
    Deterministically generate a 200-step segment schedule for each of the 8 active cores
    using Python's standard random.Random(seed).

    To ensure rich physical diversity across all 8 cores:
      - Each core alternates across a sequence of regimes:
        ('HIGH_BURST', 'LOW_DROP', 'MID_HOLD', 'HIGH_BURST', 'LOW_DROP', 'HIGH_BURST', 'MID_HOLD', 'LOW_DROP', ...)
        with core-dependent starting regime parity (even cores start LOW/MID -> HIGH_BURST -> LOW_DROP...;
        odd cores start HIGH_BURST -> LOW_DROP -> MID_HOLD -> HIGH_BURST...) so that some cores increase
        power while other cores decrease power.
      - Segment durations are drawn deterministically from:
          * HIGH_BURST: 8..16 steps (0.08..0.16 s short high-power bursts)
          * LOW_DROP:   12..24 steps (0.12..0.24 s sudden cooling reductions)
          * MID_HOLD:   28..44 steps (0.28..0.44 s relatively stable plateaus)
    """
    rng = random.Random(seed)

    even_cycle = ["LOW_DROP", "HIGH_BURST", "LOW_DROP", "MID_HOLD", "HIGH_BURST", "LOW_DROP", "HIGH_BURST", "MID_HOLD", "LOW_DROP", "HIGH_BURST", "LOW_DROP"]
    odd_cycle = ["HIGH_BURST", "LOW_DROP", "HIGH_BURST", "MID_HOLD", "LOW_DROP", "HIGH_BURST", "LOW_DROP", "MID_HOLD", "HIGH_BURST", "LOW_DROP", "HIGH_BURST"]

    schedules: Dict[str, List[Tuple[int, int, float]]] = {}

    for c_idx, core_name in enumerate(EXPECTED_CORE_NAMES):
        is_big = core_name in ("Core_0_L0", "Core_1_L0")
        if is_big:
            bounds_by_regime = {
                "HIGH_BURST": (17.5, 20.0),
                "MID_HOLD": (13.0, 16.0),
                "LOW_DROP": (10.0, 11.8),
            }
        else:
            bounds_by_regime = {
                "HIGH_BURST": (8.8, 10.0),
                "MID_HOLD": (6.6, 8.0),
                "LOW_DROP": (5.0, 5.9),
            }

        cycle = even_cycle if (c_idx % 2 == 0) else odd_cycle
        # Rotate cycle slightly by core index so switching times are staggered across all 8 cores
        rotated_cycle = cycle[(c_idx // 2) % 3 :] + cycle[: (c_idx // 2) % 3]

        curr_row = 1
        seg_idx = 0
        core_segs: List[Tuple[int, int, float]] = []

        while curr_row <= NUM_STEPS:
            regime = rotated_cycle[seg_idx % len(rotated_cycle)]
            if regime == "HIGH_BURST":
                dur = rng.randint(8, 16)
            elif regime == "LOW_DROP":
                dur = rng.randint(12, 24)
            else:
                dur = rng.randint(28, 42)

            rem = NUM_STEPS - curr_row + 1
            if rem <= dur + 7:
                dur = rem

            end_row = curr_row + dur - 1
            lo, hi = bounds_by_regime[regime]
            power_val = round(rng.uniform(lo, hi), 2)
            core_segs.append((curr_row, end_row, power_val))
            curr_row = end_row + 1
            seg_idx += 1

        schedules[core_name] = core_segs

    return schedules


def build_c01d_power_matrix(
    schedules: Dict[str, List[Tuple[int, int, float]]]
) -> np.ndarray:
    """Build and validate the (200, 11) power matrix from per-core segment schedules."""
    mat = np.zeros((NUM_STEPS, len(ALL_11_BLOCKS)), dtype=np.float64)

    for c_idx, core_name in enumerate(EXPECTED_CORE_NAMES):
        segs = schedules[core_name]
        covered = np.zeros(NUM_STEPS, dtype=bool)
        is_big = core_name in ("Core_0_L0", "Core_1_L0")
        p_min, p_max = (10.0, 20.0) if is_big else (5.0, 10.0)

        for r_start, r_end, p_val in segs:
            if not (1 <= r_start <= r_end <= NUM_STEPS):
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

    return mat


def generate_and_validate_c01d() -> Dict[str, object]:
    """Generate, validate, and save c01d_independent.ptrace and its schedule metadata."""
    schedules = generate_core_schedule_with_seed(RANDOM_SEED)
    mat = build_c01d_power_matrix(schedules)

    # Check substantial difference from C-01A, C-01B, and C-01C
    _, mat_a = _read_ptrace_matrix(C01A_DIR / "fp_001_transient.ptrace")
    _, mat_b = _read_ptrace_matrix(C01B_DIR / "c01b_dynamic.ptrace")
    _, mat_c = _read_ptrace_matrix(C01C_DIR / "c01c_unseen.ptrace")

    for name, ref_mat in [("C-01A", mat_a), ("C-01B", mat_b), ("C-01C", mat_c)]:
        if np.allclose(mat, ref_mat):
            raise ValueError(f"C-01D duplicates {name}!")

    rms_diff_a = float(np.sqrt(np.mean((mat[:, :8] - mat_a[:, :8]) ** 2)))
    rms_diff_b = float(np.sqrt(np.mean((mat[:, :8] - mat_b[:, :8]) ** 2)))
    rms_diff_c = float(np.sqrt(np.mean((mat[:, :8] - mat_c[:, :8]) ** 2)))

    # Write c01d_independent.ptrace
    C01D_SIM_DIR.mkdir(parents=True, exist_ok=True)
    C01D_VAL_DIR.mkdir(parents=True, exist_ok=True)

    with C01D_PTRACE_PATH.open("w", encoding="utf-8", newline="\n") as f:
        f.write("\t".join(ALL_11_BLOCKS) + "\n")
        for r in range(NUM_STEPS):
            row_strs = (
                [f"{mat[r, c]:.2f}" for c in range(8)]
                + ["0.0", "0.0", "0.0"]
            )
            f.write("\t".join(row_strs) + "\n")

    # Round-trip validation
    raw_bytes = C01D_PTRACE_PATH.read_bytes()
    if not raw_bytes.endswith(b"\n") or raw_bytes.endswith(b"\r\n"):
        raise ValueError("c01d_independent.ptrace must end with LF newline")

    headers, read_mat = _read_ptrace_matrix(C01D_PTRACE_PATH)
    if tuple(headers) != ALL_11_BLOCKS:
        raise ValueError(f"Header mismatch: {headers}")
    if read_mat.shape != (NUM_STEPS, len(ALL_11_BLOCKS)):
        raise ValueError(f"Shape mismatch: {read_mat.shape}")
    if not np.all(np.isfinite(read_mat)):
        raise ValueError("Non-finite values in c01d_independent.ptrace")
    if not np.allclose(read_mat, mat, atol=0.0, rtol=0.0):
        raise ValueError("Round-trip mismatch in c01d_independent.ptrace")
    if not np.all(read_mat[:, 8:] == 0.0):
        raise ValueError("Non-zero FILL power detected")

    active_power = read_mat[:, :8]
    total_chip_power = np.sum(active_power, axis=1)
    distinct_vectors = len({tuple(row) for row in active_power.tolist()})

    transition_rows = []
    opposing_transition_rows = []
    for r in range(1, NUM_STEPS):
        delta = active_power[r] - active_power[r - 1]
        if not np.allclose(delta, 0.0):
            transition_rows.append(r + 1)
        # Check if across any window or step some cores are above their previous segment while others are below
        if np.any(delta > 0.0) and np.any(delta < 0.0):
            opposing_transition_rows.append(r + 1)

    # Also count steps where Big core 0 and Big core 1 move in opposite directions or have opposite sign changes over 10-step windows
    window_opposing_count = 0
    for r in range(10, NUM_STEPS):
        d10 = active_power[r] - active_power[r - 10]
        if np.any(d10 > 0.5) and np.any(d10 < -0.5):
            window_opposing_count += 1

    metadata = {
        "experiment_id": "C-01D",
        "description": "Independent seeded asynchronous transient power workload (short bursts, sudden drops, stable holds, repeated heating/cooling cycles)",
        "random_seed": RANDOM_SEED,
        "rng_implementation": "Python standard library random.Random(20261119)",
        "ptrace_path": str(C01D_PTRACE_PATH),
        "ptrace_sha256": compute_sha256(C01D_PTRACE_PATH),
        "num_steps": NUM_STEPS,
        "dt_seconds": DT_SECONDS,
        "total_duration_seconds": NUM_STEPS * DT_SECONDS,
        "block_order": list(ALL_11_BLOCKS),
        "distinct_8core_power_vectors": distinct_vectors,
        "num_chip_transitions": len(transition_rows),
        "chip_transition_rows_1based": transition_rows,
        "simultaneous_opposing_step_transitions": opposing_transition_rows,
        "ten_step_windows_with_opposing_core_changes": window_opposing_count,
        "rms_power_difference_vs_prior_workloads_w": {
            "vs_c01a": rms_diff_a,
            "vs_c01b": rms_diff_b,
            "vs_c01c": rms_diff_c,
        },
        "total_chip_power_w": {
            "min": float(np.min(total_chip_power)),
            "max": float(np.max(total_chip_power)),
            "mean": float(np.mean(total_chip_power)),
            "std": float(np.std(total_chip_power)),
            "initial_step1": float(total_chip_power[0]),
            "final_step200": float(total_chip_power[-1]),
        },
        "per_core_schedules": {
            core: [
                {
                    "start_row": s,
                    "end_row": e,
                    "duration_steps": e - s + 1,
                    "time_interval_s": [round((s - 1) * DT_SECONDS, 2), round(e * DT_SECONDS, 2)],
                    "power_w": p,
                }
                for (s, e, p) in segs
            ]
            for core, segs in schedules.items()
        },
        "per_core_power_summary_w": {
            EXPECTED_CORE_NAMES[i]: {
                "min": float(np.min(active_power[:, i])),
                "max": float(np.max(active_power[:, i])),
                "mean": float(np.mean(active_power[:, i])),
                "num_segments": len(schedules[EXPECTED_CORE_NAMES[i]]),
            }
            for i in range(8)
        },
    }

    C01D_SIM_SCHEDULE_JSON.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    C01D_VAL_SCHEDULE_JSON.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return metadata


if __name__ == "__main__":
    meta = generate_and_validate_c01d()
    print(f"Generated and validated {meta['ptrace_path']}")
    print(f"Random seed : {meta['random_seed']}")
    print(f"SHA-256     : {meta['ptrace_sha256']}")
    print(f"Distinct 8-core power vectors: {meta['distinct_8core_power_vectors']}")
    print(f"Chip transition rows ({meta['num_chip_transitions']}): {meta['chip_transition_rows_1based']}")
    print(f"10-step windows with opposing core power changes: {meta['ten_step_windows_with_opposing_core_changes']}/190")
    print(f"RMS power difference vs C-01A/B/C: {meta['rms_power_difference_vs_prior_workloads_w']}")
    print(f"Total chip power range: {meta['total_chip_power_w']['min']:.2f} W .. {meta['total_chip_power_w']['max']:.2f} W (mean {meta['total_chip_power_w']['mean']:.2f} W)")
