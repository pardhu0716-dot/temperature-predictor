#!/usr/bin/env python3
"""
Step 8 Phase 4 — Batch Per-Floorplan Joint A+B Calibration.

STRICT LEAKAGE PREVENTION:
  - Loads ONLY Workloads A (constant) and B (synchronous dynamic) for calibration.
  - NEVER reads, loads, or references Workload C.
  - Verifies optimizer convergence (status==0, success==True) for every core;
    raises RuntimeError immediately if any core fails to converge.
  - Writes frozen parameter JSONs atomically with SHA-256 hashes.
"""

import argparse
import csv
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np

PROJECT_ROOT = Path("/home/pardhu/temperature_project")
DATASET_2D_DIR = PROJECT_ROOT / "dataset/Sample_dataset/2D_floorplans"
PILOT_GEN_DIR = PROJECT_ROOT / "stage_c/transient/multi_floorplan_pilot/generalized_models"
EXPANSION_ROOT = PROJECT_ROOT / "stage_c/transient/full_floorplan_expansion"
SIMULATIONS_ROOT = EXPANSION_ROOT / "simulations"
CALIBRATIONS_ROOT = EXPANSION_ROOT / "calibrations"

sys.path.insert(0, str(PILOT_GEN_DIR))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from batch_registry import EXPANSION_BATCHES
from calibration import calibrate_one_speed_joint, calibrate_two_speed_joint
from floorplan_metadata import load_floorplan_spec, parse_ptrace_for_spec, parse_ttrace_celsius_for_spec
from transient_models import compute_error_metrics, validate_two_speed_constraints
from workload_generator import NUM_STEPS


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

    CALIBRATIONS_ROOT.mkdir(parents=True, exist_ok=True)
    summary_rows: List[dict] = []
    per_core_rows: List[dict] = []
    batch_report: Dict[str, object] = {"batch": args.batch, "floorplans": {}}

    for full_name, tag, _ in EXPANSION_BATCHES[args.batch]:
        spec = load_floorplan_spec(DATASET_2D_DIR / full_name, full_name)
        sim_base = SIMULATIONS_ROOT / tag
        core_types = {b.name: b.core_type for b in spec.active_cores}

        p_a_path = sim_base / "workload_a_constant" / f"{tag}_a_constant.ptrace"
        t_a_path = sim_base / "workload_a_constant" / f"{tag}_a_constant.ttrace"
        p_b_path = sim_base / "workload_b_dynamic" / f"{tag}_b_dynamic.ptrace"
        t_b_path = sim_base / "workload_b_dynamic" / f"{tag}_b_dynamic.ttrace"

        p_a = parse_ptrace_for_spec(p_a_path, spec, expected_steps=NUM_STEPS)
        _, hs_a = parse_ttrace_celsius_for_spec(t_a_path, spec, expected_steps=NUM_STEPS)
        p_b = parse_ptrace_for_spec(p_b_path, spec, expected_steps=NUM_STEPS)
        _, hs_b = parse_ttrace_celsius_for_spec(t_b_path, spec, expected_steps=NUM_STEPS)

        # Calibrate One-Speed Joint A+B
        m1, opt1 = calibrate_one_speed_joint(spec.r_matrix, spec.active_core_names, [p_a, p_b], [hs_a, hs_b])
        if not opt1["success"]:
            raise RuntimeError(f"One-speed calibration failed to converge for {full_name}: {opt1}")
        os_a, os_b = m1.predict_sequence_c(p_a), m1.predict_sequence_c(p_b)
        os_met_a = compute_error_metrics(os_a, hs_a, spec.active_core_names)
        os_met_b = compute_error_metrics(os_b, hs_b, spec.active_core_names)
        os_met_ab = compute_error_metrics(np.vstack([os_a, os_b]), np.vstack([hs_a, hs_b]), spec.active_core_names)

        # Calibrate Two-Speed Joint A+B
        m2, opt2 = calibrate_two_speed_joint(spec.r_matrix, spec.active_core_names, [p_a, p_b], [hs_a, hs_b])
        if not opt2["all_cores_success"]:
            raise RuntimeError(f"Two-speed calibration failed to converge for {full_name}: {opt2}")
        validate_two_speed_constraints(m2.beta, m2.tau_fast_seconds, m2.tau_slow_seconds, spec.num_active_cores)
        ts_a, ts_b = m2.predict_sequence_c(p_a), m2.predict_sequence_c(p_b)
        ts_met_a = compute_error_metrics(ts_a, hs_a, spec.active_core_names)
        ts_met_b = compute_error_metrics(ts_b, hs_b, spec.active_core_names)
        ts_met_ab = compute_error_metrics(np.vstack([ts_a, ts_b]), np.vstack([hs_a, hs_b]), spec.active_core_names)

        inputs_meta = {
            "r_matrix_path": str(spec.r_matrix_path),
            "r_matrix_sha256": compute_sha256(spec.r_matrix_path),
            "workload_a_ptrace_sha256": compute_sha256(p_a_path),
            "workload_a_ttrace_sha256": compute_sha256(t_a_path),
            "workload_b_ptrace_sha256": compute_sha256(p_b_path),
            "workload_b_ttrace_sha256": compute_sha256(t_b_path),
        }

        os_param_path = CALIBRATIONS_ROOT / f"{tag}_one_speed_joint_AB.json"
        write_json_atomic(
            os_param_path,
            {
                "batch": args.batch,
                "architecture": "generalized_one_speed",
                "full_name": full_name,
                "tag": tag,
                "calibration_strategy": "joint_A_plus_B",
                "num_active_cores_N": spec.num_active_cores,
                "num_passive_blocks": spec.num_passive_blocks,
                "core_names_ordered": list(spec.active_core_names),
                "core_types_ordered": [core_types[c] for c in spec.active_core_names],
                "dt_seconds": m1.dt_seconds,
                "ambient_temp_c": m1.ambient_temp_c,
                "tau_seconds": m1.tau_seconds.tolist(),
                "alpha": m1.alpha.tolist(),
                "transient_param_count": m1.transient_param_count,
                "total_param_count_with_R": m1.total_param_count,
                "raw_float64_bytes_with_R": m1.raw_float64_bytes,
                "optimizer": opt1,
                "training_metrics_only": {"workload_a": os_met_a, "workload_b": os_met_b, "combined_ab": os_met_ab},
                "calibration_inputs": inputs_meta,
            },
        )
        os_sha = compute_sha256(os_param_path)

        ts_param_path = CALIBRATIONS_ROOT / f"{tag}_two_speed_joint_AB.json"
        write_json_atomic(
            ts_param_path,
            {
                "batch": args.batch,
                "architecture": "generalized_two_speed",
                "full_name": full_name,
                "tag": tag,
                "calibration_strategy": "joint_A_plus_B",
                "num_active_cores_N": spec.num_active_cores,
                "num_passive_blocks": spec.num_passive_blocks,
                "core_names_ordered": list(spec.active_core_names),
                "core_types_ordered": [core_types[c] for c in spec.active_core_names],
                "dt_seconds": m2.dt_seconds,
                "ambient_temp_c": m2.ambient_temp_c,
                "beta": m2.beta.tolist(),
                "tau_fast_seconds": m2.tau_fast_seconds.tolist(),
                "tau_slow_seconds": m2.tau_slow_seconds.tolist(),
                "alpha_fast": m2.alpha_fast.tolist(),
                "alpha_slow": m2.alpha_slow.tolist(),
                "transient_param_count": m2.transient_param_count,
                "total_param_count_with_R": m2.total_param_count,
                "raw_float64_bytes_with_R": m2.raw_float64_bytes,
                "optimizer": opt2,
                "training_metrics_only": {"workload_a": ts_met_a, "workload_b": ts_met_b, "combined_ab": ts_met_ab},
                "calibration_inputs": inputs_meta,
            },
        )
        ts_sha = compute_sha256(ts_param_path)

        summary_rows.append(
            {
                "batch": args.batch,
                "full_name": full_name,
                "tag": tag,
                "num_cores_N": spec.num_active_cores,
                "num_passive_fill": spec.num_passive_blocks,
                "one_speed_train_a_rmse_c": round(os_met_a["rmse_c"], 6),
                "one_speed_train_b_rmse_c": round(os_met_b["rmse_c"], 6),
                "one_speed_train_combined_rmse_c": round(os_met_ab["rmse_c"], 6),
                "one_speed_train_combined_mae_c": round(os_met_ab["mae_c"], 6),
                "one_speed_train_combined_max_c": round(os_met_ab["max_error_c"], 6),
                "one_speed_param_sha256": os_sha,
                "two_speed_train_a_rmse_c": round(ts_met_a["rmse_c"], 6),
                "two_speed_train_b_rmse_c": round(ts_met_b["rmse_c"], 6),
                "two_speed_train_combined_rmse_c": round(ts_met_ab["rmse_c"], 6),
                "two_speed_train_combined_mae_c": round(ts_met_ab["mae_c"], 6),
                "two_speed_train_combined_max_c": round(ts_met_ab["max_error_c"], 6),
                "two_speed_param_sha256": ts_sha,
                "rmse_improvement_factor": round(os_met_ab["rmse_c"] / ts_met_ab["rmse_c"], 4),
            }
        )

        for c_i, c_name in enumerate(spec.active_core_names):
            per_core_rows.append(
                {
                    "batch": args.batch,
                    "full_name": full_name,
                    "core_name": c_name,
                    "core_type": core_types[c_name],
                    "one_speed_tau_s": round(float(m1.tau_seconds[c_i]), 6),
                    "one_speed_train_ab_rmse_c": round(os_met_ab["per_core_rmse_c"][c_i], 6),
                    "two_speed_beta": round(float(m2.beta[c_i]), 6),
                    "two_speed_tau_fast_s": round(float(m2.tau_fast_seconds[c_i]), 6),
                    "two_speed_tau_slow_s": round(float(m2.tau_slow_seconds[c_i]), 6),
                    "two_speed_train_ab_rmse_c": round(ts_met_ab["per_core_rmse_c"][c_i], 6),
                }
            )

        batch_report["floorplans"][full_name] = {
            "one_speed_param_file": str(os_param_path),
            "one_speed_param_sha256": os_sha,
            "two_speed_param_file": str(ts_param_path),
            "two_speed_param_sha256": ts_sha,
            "one_speed_train_combined_rmse_c": os_met_ab["rmse_c"],
            "two_speed_train_combined_rmse_c": ts_met_ab["rmse_c"],
        }

    with (CALIBRATIONS_ROOT / f"{args.batch}_training_comparison.csv").open("w", encoding="utf-8", newline="\n") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(summary_rows)

    with (CALIBRATIONS_ROOT / f"{args.batch}_per_core_training.csv").open("w", encoding="utf-8", newline="\n") as f:
        w = csv.DictWriter(f, fieldnames=list(per_core_rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(per_core_rows)

    write_json_atomic(CALIBRATIONS_ROOT / f"{args.batch}_calibration_summary.json", batch_report)

    print(f"Batch {args.batch} Joint A+B Calibration completed cleanly (all cores converged):")
    for r in summary_rows:
        print(
            f"{r['full_name']:<15} | 1-Spd Train RMSE={r['one_speed_train_combined_rmse_c']:.4f}°C | "
            f"2-Spd Train RMSE={r['two_speed_train_combined_rmse_c']:.4f}°C ({r['rmse_improvement_factor']:.2f}x)"
        )


if __name__ == "__main__":
    main()
