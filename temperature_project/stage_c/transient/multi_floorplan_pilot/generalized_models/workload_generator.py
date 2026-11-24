#!/usr/bin/env python3
"""
Deterministic Multi-Floorplan Power Workload Generator (Stage C Step 7 — Checkpoint 2).

Generates three 200-step (2.00 s at dt = 0.01 s) HotSpot .ptrace workloads per floorplan
in exact .flp block ordering (including all passive FILL blocks at 0.0 W):
  - Workload A (Constant-power calibration): 20.0 W (Big), 8.0 W (Little), 0.0 W (FILL)
  - Workload B (Synchronous dynamic calibration): 4 phases of 50 steps each:
      Phase 1 (1..50):   10.0 W (Big) /  5.0 W (Little)
      Phase 2 (51..100): 20.0 W (Big) / 10.0 W (Little)
      Phase 3 (101..150):10.0 W (Big) /  5.0 W (Little)
      Phase 4 (151..200):15.0 W (Big) /  8.0 W (Little)
  - Workload C (Independent asynchronous held-out validation): deterministic seeded
    per-core asynchronous switching (HIGH_BURST, LOW_DROP, MID_HOLD) with opposing
    transitions, generated strictly from documented independent seeds without inspecting
    any model predictions or temperatures.

Does NOT run HotSpot or calibrate models.
"""

import hashlib
import json
import random
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from floorplan_metadata import FloorplanSpec, load_floorplan_spec

PROJECT_ROOT = Path("/home/pardhu/temperature_project")
DATASET_2D_DIR = PROJECT_ROOT / "dataset/Sample_dataset/2D_floorplans"
PILOT_ROOT = PROJECT_ROOT / "stage_c/transient/multi_floorplan_pilot"
SIMULATIONS_ROOT = PILOT_ROOT / "simulations"

NUM_STEPS: int = 200
DT_SECONDS: float = 0.01

WORKLOAD_C_SEEDS: Dict[str, int] = {
    "Style_2/fp_003": 20261121,
    "Style_3/fp_001": 20261122,
    "Style_4/fp_007": 20261123,
}

FLOORPLAN_TAGS: Dict[str, str] = {
    "Style_2/fp_003": "style2_fp003",
    "Style_3/fp_001": "style3_fp001",
    "Style_4/fp_007": "style4_fp007",
}


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def build_workload_a_matrix(spec: FloorplanSpec, num_steps: int = NUM_STEPS) -> np.ndarray:
    """Constant-power calibration trace: 20.0 W Big, 8.0 W Little, 0.0 W FILL."""
    mat = np.zeros((num_steps, spec.num_total_blocks), dtype=np.float64)
    for col_idx, blk in enumerate(spec.blocks):
        if blk.is_fill:
            mat[:, col_idx] = 0.0
        elif blk.core_type == "Big":
            mat[:, col_idx] = 20.0
        elif blk.core_type == "Little":
            mat[:, col_idx] = 8.0
        else:
            raise ValueError(f"Unexpected core type {blk.core_type}")
    return mat


def build_workload_b_matrix(spec: FloorplanSpec, num_steps: int = NUM_STEPS) -> np.ndarray:
    """Synchronous 4-phase dynamic calibration trace matching C-01B convention."""
    if num_steps != 200:
        raise ValueError("Workload B 4-phase schedule requires 200 steps.")
    mat = np.zeros((num_steps, spec.num_total_blocks), dtype=np.float64)
    phases = [
        (0, 50, 10.0, 5.0),
        (50, 100, 20.0, 10.0),
        (100, 150, 10.0, 5.0),
        (150, 200, 15.0, 8.0),
    ]
    for col_idx, blk in enumerate(spec.blocks):
        if blk.is_fill:
            mat[:, col_idx] = 0.0
        else:
            for r0, r1, p_big, p_lit in phases:
                mat[r0:r1, col_idx] = p_big if blk.core_type == "Big" else p_lit
    return mat


def build_workload_c_matrix(
    spec: FloorplanSpec,
    seed: int,
    num_steps: int = NUM_STEPS,
) -> Tuple[np.ndarray, Dict[str, List[Tuple[int, int, float]]]]:
    """
    Deterministic seeded asynchronous held-out validation trace in exact .flp block order.
    """
    rng = random.Random(seed)
    even_cycle = ["LOW_DROP", "HIGH_BURST", "LOW_DROP", "MID_HOLD", "HIGH_BURST", "LOW_DROP", "HIGH_BURST", "MID_HOLD"]
    odd_cycle = ["HIGH_BURST", "LOW_DROP", "HIGH_BURST", "MID_HOLD", "LOW_DROP", "HIGH_BURST", "LOW_DROP", "MID_HOLD"]

    mat = np.zeros((num_steps, spec.num_total_blocks), dtype=np.float64)
    schedules: Dict[str, List[Tuple[int, int, float]]] = {}

    active_idx = 0
    for col_idx, blk in enumerate(spec.blocks):
        if blk.is_fill:
            mat[:, col_idx] = 0.0
            continue

        if blk.core_type == "Big":
            bounds = {"HIGH_BURST": (17.5, 20.0), "MID_HOLD": (13.0, 16.0), "LOW_DROP": (10.0, 11.8)}
        elif blk.core_type == "Little":
            bounds = {"HIGH_BURST": (8.8, 10.0), "MID_HOLD": (6.6, 8.0), "LOW_DROP": (5.0, 5.9)}
        else:
            raise ValueError(f"Unexpected core type {blk.core_type}")

        cycle = even_cycle if (active_idx % 2 == 0) else odd_cycle
        rot = cycle[(active_idx // 2) % 3 :] + cycle[: (active_idx // 2) % 3]
        curr_row = 1
        seg_idx = 0
        core_segs: List[Tuple[int, int, float]] = []

        while curr_row <= num_steps:
            regime = rot[seg_idx % len(rot)]
            if regime == "HIGH_BURST":
                dur = rng.randint(8, 16)
            elif regime == "LOW_DROP":
                dur = rng.randint(12, 24)
            else:
                dur = rng.randint(28, 42)
            rem = num_steps - curr_row + 1
            if rem <= dur + 7:
                dur = rem
            end_row = curr_row + dur - 1
            lo, hi = bounds[regime]
            p_val = round(rng.uniform(lo, hi), 2)
            core_segs.append((curr_row, end_row, p_val))
            mat[curr_row - 1 : end_row, col_idx] = p_val
            curr_row = end_row + 1
            seg_idx += 1

        schedules[blk.name] = core_segs
        active_idx += 1

    return mat, schedules


def write_ptrace_file(path: Path, block_names: Tuple[str, ...], mat: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        f.write("\t".join(block_names) + "\n")
        for r in range(mat.shape[0]):
            f.write("\t".join(f"{mat[r, c]:.2f}" for c in range(mat.shape[1])) + "\n")


def generate_all_pilot_workloads() -> Dict[str, Dict[str, object]]:
    """Generate and validate all 9 deterministic .ptrace files (A, B, C for 3 floorplans)."""
    summary: Dict[str, Dict[str, object]] = {}

    for full_name, tag in FLOORPLAN_TAGS.items():
        fp_dir = DATASET_2D_DIR / full_name
        spec = load_floorplan_spec(fp_dir, full_name)
        sim_base = SIMULATIONS_ROOT / tag

        mat_a = build_workload_a_matrix(spec)
        mat_b = build_workload_b_matrix(spec)
        seed_c = WORKLOAD_C_SEEDS[full_name]
        mat_c, sched_c = build_workload_c_matrix(spec, seed=seed_c)

        path_a = sim_base / "workload_a_constant" / f"{tag}_a_constant.ptrace"
        path_b = sim_base / "workload_b_dynamic" / f"{tag}_b_dynamic.ptrace"
        path_c = sim_base / "workload_c_validation" / f"{tag}_c_validation.ptrace"

        write_ptrace_file(path_a, spec.all_block_names, mat_a)
        write_ptrace_file(path_b, spec.all_block_names, mat_b)
        write_ptrace_file(path_c, spec.all_block_names, mat_c)

        # Compute workload C diversity stats
        active_cols = [i for i, b in enumerate(spec.blocks) if not b.is_fill]
        c_active = mat_c[:, active_cols]
        distinct_vecs = len({tuple(round(float(x), 4) for x in c_active[r]) for r in range(NUM_STEPS)})
        num_transitions = sum(
            1 for r in range(1, NUM_STEPS) if not np.allclose(c_active[r], c_active[r - 1])
        )

        meta = {
            "full_name": full_name,
            "tag": tag,
            "num_active_cores": spec.num_active_cores,
            "num_passive_blocks": spec.num_passive_blocks,
            "all_block_names": list(spec.all_block_names),
            "active_core_names": list(spec.active_core_names),
            "core_types": {b.name: b.core_type for b in spec.active_cores},
            "workload_a": {
                "path": str(path_a),
                "sha256": compute_sha256(path_a),
                "rows": int(mat_a.shape[0]),
                "cols": int(mat_a.shape[1]),
            },
            "workload_b": {
                "path": str(path_b),
                "sha256": compute_sha256(path_b),
                "rows": int(mat_b.shape[0]),
                "cols": int(mat_b.shape[1]),
            },
            "workload_c": {
                "path": str(path_c),
                "sha256": compute_sha256(path_c),
                "seed": seed_c,
                "rows": int(mat_c.shape[0]),
                "cols": int(mat_c.shape[1]),
                "distinct_active_power_vectors": distinct_vecs,
                "num_chip_transitions": num_transitions,
                "total_chip_power_min_w": float(np.min(np.sum(c_active, axis=1))),
                "total_chip_power_max_w": float(np.max(np.sum(c_active, axis=1))),
                "total_chip_power_mean_w": float(np.mean(np.sum(c_active, axis=1))),
                "per_core_schedules": {
                    k: [
                        {"start_row": s, "end_row": e, "power_w": p}
                        for (s, e, p) in v
                    ]
                    for k, v in sched_c.items()
                },
            },
        }
        (sim_base / f"{tag}_workloads_manifest.json").write_text(
            json.dumps(meta, indent=2) + "\n", encoding="utf-8"
        )
        summary[full_name] = meta

    return summary


if __name__ == "__main__":
    rep = generate_all_pilot_workloads()
    for name, info in rep.items():
        wc = info["workload_c"]
        print(
            f"{name:<15} | N={info['num_active_cores']}, FILL={info['num_passive_blocks']} | "
            f"C seed={wc['seed']} | distinct={wc['distinct_active_power_vectors']} | "
            f"transitions={wc['num_chip_transitions']} | "
            f"chip_P=[{wc['total_chip_power_min_w']:.2f}, {wc['total_chip_power_max_w']:.2f}] W"
        )
