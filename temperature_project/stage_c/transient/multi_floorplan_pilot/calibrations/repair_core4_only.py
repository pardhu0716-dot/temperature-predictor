#!/usr/bin/env python3
"""
Targeted Single-Core Convergence Repair for Style_2/fp_003, Core_4_L0 (Workloads A & B ONLY).

1. Archives original style2_fp003_two_speed_joint_AB.json before any modification.
2. Retries ONLY Core_4_L0 on Workloads A & B using the exact same deterministic
   multi-start L-BFGS-B settings, selecting the best cleanly converged (success=True) run.
3. Keeps the other 7 cores of Style_2/fp_003 (and all 16 cores of Style_3/fp_001 & Style_4/fp_007)
   bit-for-bit untouched.
4. Atomically writes the updated frozen JSON and refreshes training metrics & hashes.
"""

import csv
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

PROJECT_ROOT = Path("/home/pardhu/temperature_project")
DATASET_2D_DIR = PROJECT_ROOT / "dataset/Sample_dataset/2D_floorplans"
PILOT_ROOT = PROJECT_ROOT / "stage_c/transient/multi_floorplan_pilot"
SIMULATIONS_ROOT = PILOT_ROOT / "simulations"
CALIBRATIONS_ROOT = PILOT_ROOT / "calibrations"

sys.path.insert(0, str(PILOT_ROOT / "generalized_models"))

from calibration import (
    DETERMINISTIC_MULTISTART_CANDIDATES,
    OPTIMIZER_METHOD,
    OPTIMIZER_OPTIONS,
    PER_CORE_UVW_BOUNDS,
    single_core_two_speed_loss_and_grad_uvw,
)
from floorplan_metadata import (
    AMBIENT_TEMP_C,
    load_floorplan_spec,
    parse_ptrace_for_spec,
    parse_ttrace_celsius_for_spec,
)
from transient_models import (
    GeneralizedTwoSpeedModel,
    compute_error_metrics,
    physical_to_unconstrained,
    tau_to_alpha,
    unconstrained_to_physical,
    validate_two_speed_constraints,
)
from workload_generator import NUM_STEPS


def compute_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json_atomic(path: Path, payload: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def main() -> None:
    full_name = "Style_2/fp_003"
    tag = "style2_fp003"
    target_json = CALIBRATIONS_ROOT / f"{tag}_two_speed_joint_AB.json"
    archive_dir = CALIBRATIONS_ROOT / "archived_pre_repair"
    archive_dir.mkdir(parents=True, exist_ok=True)
    archive_json = archive_dir / f"{tag}_two_speed_joint_AB_pre_repair.json"

    orig_sha = compute_sha256(target_json)
    if not archive_json.exists():
        shutil.copy2(target_json, archive_json)
    assert compute_sha256(archive_json) == orig_sha, "Archive SHA-256 mismatch!"
    print(f"Archived original frozen file to {archive_json} (SHA-256: {orig_sha})")

    payload = json.loads(archive_json.read_text(encoding="utf-8"))
    spec = load_floorplan_spec(DATASET_2D_DIR / full_name, full_name)
    sim_base = SIMULATIONS_ROOT / tag
    core_idx = spec.active_core_names.index("Core_4_L0")

    # Load ONLY Workloads A & B
    p_a = parse_ptrace_for_spec(sim_base / "workload_a_constant" / f"{tag}_a_constant.ptrace", spec, NUM_STEPS)
    _, hs_a = parse_ttrace_celsius_for_spec(sim_base / "workload_a_constant" / f"{tag}_a_constant.ttrace", spec, NUM_STEPS)
    p_b = parse_ptrace_for_spec(sim_base / "workload_b_dynamic" / f"{tag}_b_dynamic.ptrace", spec, NUM_STEPS)
    _, hs_b = parse_ttrace_celsius_for_spec(sim_base / "workload_b_dynamic" / f"{tag}_b_dynamic.ttrace", spec, NUM_STEPS)

    d_a = p_a @ spec.r_matrix.T
    d_b = p_b @ spec.r_matrix.T
    r_a = hs_a - AMBIENT_TEMP_C
    r_b = hs_b - AMBIENT_TEMP_C

    def core_obj(uvw: np.ndarray):
        la, ga = single_core_two_speed_loss_and_grad_uvw(uvw, d_a[:, core_idx], r_a[:, core_idx])
        lb, gb = single_core_two_speed_loss_and_grad_uvw(uvw, d_b[:, core_idx], r_b[:, core_idx])
        return 0.5 * (la + lb), 0.5 * (ga + gb)

    best_res = None
    best_start = None
    for idx, (cb, ctf, cts) in enumerate(DETERMINISTIC_MULTISTART_CANDIDATES):
        cu, cv, cw = physical_to_unconstrained(np.array([cb]), np.array([ctf]), np.array([cts]))
        res = minimize(
            core_obj,
            x0=np.array([cu[0], cv[0], cw[0]], dtype=np.float64),
            jac=True,
            method=OPTIMIZER_METHOD,
            bounds=PER_CORE_UVW_BOUNDS,
            options=OPTIMIZER_OPTIONS,
        )
        if (
            best_res is None
            or (bool(res.success) and not bool(best_res.success))
            or (bool(res.success) == bool(best_res.success) and float(res.fun) < float(best_res.fun))
        ):
            best_res = res
            best_start = (idx, cb, ctf, cts)

    assert best_res is not None and bool(best_res.success), "No converged candidate found!"
    new_b, new_tf, new_ts = unconstrained_to_physical(best_res.x[0:1], best_res.x[1:2], best_res.x[2:3])
    new_af = tau_to_alpha(new_tf, dt_seconds=payload["dt_seconds"])
    new_as = tau_to_alpha(new_ts, dt_seconds=payload["dt_seconds"])

    # Update ONLY Core_4_L0 (index 4); keep all other 7 cores untouched
    payload["beta"][core_idx] = float(new_b[0])
    payload["tau_fast_seconds"][core_idx] = float(new_tf[0])
    payload["tau_slow_seconds"][core_idx] = float(new_ts[0])
    payload["alpha_fast"][core_idx] = float(new_af[0])
    payload["alpha_slow"][core_idx] = float(new_as[0])

    payload["optimizer"]["per_core"][core_idx] = {
        "core_name": "Core_4_L0",
        "success": bool(best_res.success),
        "status": int(best_res.status),
        "message": str(best_res.message),
        "selected_multistart_index": best_start[0],
        "selected_multistart_init_physical": list(best_start[1:]),
        "nit": int(best_res.nit),
        "nfev": int(best_res.nfev),
        "mse_c2": float(best_res.fun),
        "max_grad_abs": float(np.max(np.abs(best_res.jac))),
    }
    payload["optimizer"]["all_cores_success"] = all(c["success"] for c in payload["optimizer"]["per_core"])
    payload["optimizer"]["mean_mse_c2"] = float(np.mean([c["mse_c2"] for c in payload["optimizer"]["per_core"]]))

    # Recompute Style_2/fp_003 training metrics on A and B
    beta_arr = np.array(payload["beta"], dtype=np.float64)
    tf_arr = np.array(payload["tau_fast_seconds"], dtype=np.float64)
    ts_arr = np.array(payload["tau_slow_seconds"], dtype=np.float64)
    validate_two_speed_constraints(beta_arr, tf_arr, ts_arr, spec.num_active_cores)

    m2 = GeneralizedTwoSpeedModel.from_physical_params(
        r_matrix=spec.r_matrix,
        beta=beta_arr,
        tau_fast_seconds=tf_arr,
        tau_slow_seconds=ts_arr,
        core_names=spec.active_core_names,
    )
    ts_a = m2.predict_sequence_c(p_a)
    ts_b = m2.predict_sequence_c(p_b)
    met_a = compute_error_metrics(ts_a, hs_a, spec.active_core_names)
    met_b = compute_error_metrics(ts_b, hs_b, spec.active_core_names)
    met_ab = compute_error_metrics(np.vstack([ts_a, ts_b]), np.vstack([hs_a, hs_b]), spec.active_core_names)
    payload["training_metrics_only"] = {"workload_a": met_a, "workload_b": met_b, "combined_ab": met_ab}
    payload["convergence_repair_provenance"] = {
        "repaired_core": "Core_4_L0",
        "other_cores_modified": False,
        "pre_repair_archive_path": str(archive_json),
        "pre_repair_sha256": orig_sha,
        "reason": "Multi-start selector previously picked non-converged Start 4 (status=2, max|g|=6.11e-7) over cleanly converged Start 2 (status=0, max|g|=3.14e-9) due to 4e-15 floating-point objective noise.",
    }

    write_json_atomic(target_json, payload)
    new_sha = compute_sha256(target_json)
    print(f"Updated {target_json} atomically (NEW SHA-256: {new_sha})")

    # Update checkpoint3_calibration_summary.json
    cal_sum_path = CALIBRATIONS_ROOT / "checkpoint3_calibration_summary.json"
    cal_sum = json.loads(cal_sum_path.read_text(encoding="utf-8"))
    cal_sum["floorplans"][full_name]["two_speed_param_sha256"] = new_sha
    cal_sum["floorplans"][full_name]["two_speed_train_combined_rmse_c"] = met_ab["rmse_c"]
    write_json_atomic(cal_sum_path, cal_sum)

    # Update checkpoint3_training_comparison.csv
    cmp_csv = CALIBRATIONS_ROOT / "checkpoint3_training_comparison.csv"
    with cmp_csv.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
        fields = f.seek(0) or list(csv.DictReader(f).fieldnames)
    for r in rows:
        if r["full_name"] == full_name:
            r["two_speed_train_a_rmse_c"] = str(round(met_a["rmse_c"], 6))
            r["two_speed_train_b_rmse_c"] = str(round(met_b["rmse_c"], 6))
            r["two_speed_train_combined_rmse_c"] = str(round(met_ab["rmse_c"], 6))
            r["two_speed_train_combined_mae_c"] = str(round(met_ab["mae_c"], 6))
            r["two_speed_train_combined_max_c"] = str(round(met_ab["max_error_c"], 6))
            r["two_speed_param_sha256"] = new_sha
            r["rmse_improvement_factor"] = str(round(float(r["one_speed_train_combined_rmse_c"]) / met_ab["rmse_c"], 4))
    with cmp_csv.open("w", encoding="utf-8", newline="\n") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)

    # Update checkpoint3_per_core_training_errors.csv for Core_4_L0 only
    pc_csv = CALIBRATIONS_ROOT / "checkpoint3_per_core_training_errors.csv"
    with pc_csv.open("r", encoding="utf-8", newline="") as f:
        pc_rows = list(csv.DictReader(f))
        pc_fields = f.seek(0) or list(csv.DictReader(f).fieldnames)
    for r in pc_rows:
        if r["full_name"] == full_name and r["core_name"] == "Core_4_L0":
            r["two_speed_beta"] = str(round(float(new_b[0]), 6))
            r["two_speed_tau_fast_s"] = str(round(float(new_tf[0]), 6))
            r["two_speed_tau_slow_s"] = str(round(float(new_ts[0]), 6))
            r["two_speed_train_ab_rmse_c"] = str(round(met_ab["per_core_rmse_c"][core_idx], 6))
            r["two_speed_train_ab_mae_c"] = str(round(met_ab["per_core_mae_c"][core_idx], 6))
    with pc_csv.open("w", encoding="utf-8", newline="\n") as f:
        w = csv.DictWriter(f, fieldnames=pc_fields, lineterminator="\n")
        w.writeheader()
        w.writerows(pc_rows)

    print("Successfully updated summary JSON and training CSVs.")


if __name__ == "__main__":
    main()
