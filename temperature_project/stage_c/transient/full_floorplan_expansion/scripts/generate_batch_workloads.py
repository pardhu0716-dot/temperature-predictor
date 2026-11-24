#!/usr/bin/env python3
"""
Step 8 Phase 2 — Deterministic Batch Workload Generator (Workloads A, B, C).

Reuses Step 7 workload_generator functions read-only without modifying them.
Generates 200-step (dt = 0.01 s) .ptrace files in exact .flp block order with
0 W FILL blocks and geometry-verified Big (10-20 W) / Little (5-10 W) ranges.
"""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path("/home/pardhu/temperature_project")
DATASET_2D_DIR = PROJECT_ROOT / "dataset/Sample_dataset/2D_floorplans"
PILOT_GEN_DIR = PROJECT_ROOT / "stage_c/transient/multi_floorplan_pilot/generalized_models"
EXPANSION_ROOT = PROJECT_ROOT / "stage_c/transient/full_floorplan_expansion"
SIMULATIONS_ROOT = EXPANSION_ROOT / "simulations"

sys.path.insert(0, str(PILOT_GEN_DIR))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from batch_registry import EXPANSION_BATCHES
from floorplan_metadata import load_floorplan_spec, parse_ptrace_for_spec
from workload_generator import (
    NUM_STEPS,
    build_workload_a_matrix,
    build_workload_b_matrix,
    build_workload_c_matrix,
    write_ptrace_file,
)


def compute_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", required=True, choices=list(EXPANSION_BATCHES.keys()))
    args = parser.parse_args()

    batch_items = EXPANSION_BATCHES[args.batch]
    for full_name, tag, seed_c in batch_items:
        spec = load_floorplan_spec(DATASET_2D_DIR / full_name, full_name)
        sim_base = SIMULATIONS_ROOT / tag
        manifest_path = sim_base / f"{tag}_workloads_manifest.json"

        path_a = sim_base / "workload_a_constant" / f"{tag}_a_constant.ptrace"
        path_b = sim_base / "workload_b_dynamic" / f"{tag}_b_dynamic.ptrace"
        path_c = sim_base / "workload_c_validation" / f"{tag}_c_validation.ptrace"

        if manifest_path.is_file() and path_a.is_file() and path_b.is_file() and path_c.is_file():
            existing = json.loads(manifest_path.read_text(encoding="utf-8"))
            if (
                compute_sha256(path_a) == existing["workload_a"]["sha256"]
                and compute_sha256(path_b) == existing["workload_b"]["sha256"]
                and compute_sha256(path_c) == existing["workload_c"]["sha256"]
            ):
                print(f"[SKIP] {full_name} workloads already generated and SHA-256 verified.")
                continue

        mat_a = build_workload_a_matrix(spec)
        mat_b = build_workload_b_matrix(spec)
        mat_c, sched_c = build_workload_c_matrix(spec, seed=seed_c)

        write_ptrace_file(path_a, spec.all_block_names, mat_a)
        write_ptrace_file(path_b, spec.all_block_names, mat_b)
        write_ptrace_file(path_c, spec.all_block_names, mat_c)

        # Strict round-trip verification of all 3 generated traces
        for label, p_path in [("A", path_a), ("B", path_b), ("C", path_c)]:
            parsed = parse_ptrace_for_spec(p_path, spec, expected_steps=NUM_STEPS)
            for c_idx, blk in enumerate(spec.active_cores):
                lo, hi = blk.power_range_w
                if not np.all((parsed[:, c_idx] >= lo) & (parsed[:, c_idx] <= hi)):
                    raise ValueError(f"Power out of range for {full_name} {label} {blk.name}")

        active_cols = [i for i, b in enumerate(spec.blocks) if not b.is_fill]
        c_active = mat_c[:, active_cols]
        distinct_vecs = len({tuple(round(float(x), 4) for x in c_active[r]) for r in range(NUM_STEPS)})
        num_transitions = sum(
            1 for r in range(1, NUM_STEPS) if not np.allclose(c_active[r], c_active[r - 1])
        )

        meta = {
            "batch": args.batch,
            "full_name": full_name,
            "tag": tag,
            "num_active_cores": spec.num_active_cores,
            "num_passive_blocks": spec.num_passive_blocks,
            "all_block_names": list(spec.all_block_names),
            "active_core_names": list(spec.active_core_names),
            "core_types": {b.name: b.core_type for b in spec.active_cores},
            "workload_a": {"path": str(path_a), "sha256": compute_sha256(path_a), "rows": NUM_STEPS, "cols": spec.num_total_blocks},
            "workload_b": {"path": str(path_b), "sha256": compute_sha256(path_b), "rows": NUM_STEPS, "cols": spec.num_total_blocks},
            "workload_c": {
                "path": str(path_c),
                "sha256": compute_sha256(path_c),
                "seed": seed_c,
                "rows": NUM_STEPS,
                "cols": spec.num_total_blocks,
                "distinct_active_power_vectors": distinct_vecs,
                "num_chip_transitions": num_transitions,
                "total_chip_power_min_w": float(np.min(np.sum(c_active, axis=1))),
                "total_chip_power_max_w": float(np.max(np.sum(c_active, axis=1))),
                "total_chip_power_mean_w": float(np.mean(np.sum(c_active, axis=1))),
                "per_core_schedules": {
                    k: [{"start_row": s, "end_row": e, "power_w": p} for (s, e, p) in v]
                    for k, v in sched_c.items()
                },
            },
        }
        write_json_atomic(manifest_path, meta)
        print(
            f"[OK]   {full_name:<15} | N={spec.num_active_cores}, FILL={spec.num_passive_blocks:>2} | "
            f"C seed={seed_c} | distinct={distinct_vecs} | transitions={num_transitions} | "
            f"P=[{meta['workload_c']['total_chip_power_min_w']:.2f}, {meta['workload_c']['total_chip_power_max_w']:.2f}] W"
        )


if __name__ == "__main__":
    main()
