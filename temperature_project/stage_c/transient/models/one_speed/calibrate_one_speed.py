#!/usr/bin/env python3
"""
Calibrate the One-Speed Transient Temperature Predictor using Three Training Strategies:

  - Case 1 (A_then_B): Fit on C-01A only -> save intermediate -> refine on C-01B only -> save final.
  - Case 2 (B_then_A): Fit on C-01B only -> save intermediate -> refine on C-01A only -> save final.
  - Case 3 (joint_AB): Fit on L_joint = 0.5 * L_A + 0.5 * L_B from the same initial vector -> save final.

All three strategies share the exact same model architecture, fixed Stage A resistance matrix R,
log-space parameterization theta_i = ln(tau_i), parameter bounds, L-BFGS-B optimizer, convergence
tolerances, and deterministic initialization.
"""

import csv
import json
import math
import time
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import numpy as np
from scipy.optimize import minimize

from data_loader import (
    AMBIENT_TEMP_C,
    DEFAULT_DT_SECONDS,
    EXPECTED_CORE_NAMES,
    ResistanceMatrixData,
    TransientSequenceData,
    load_c01a_and_c01b,
    load_resistance_matrix,
)
from one_speed_model import (
    OneSpeedModel,
    compute_error_metrics,
    save_parameter_files,
    save_predicted_traces,
    simulate_from_precomputed_tss,
    tau_to_alpha,
)

HERE = Path(__file__).resolve().parent
PARAMS_DIR = HERE / "parameters"
PREDS_DIR = HERE / "predictions"
REPORTS_DIR = HERE / "reports"

# Deterministic initialization & bounds for tau (in seconds)
DEFAULT_INIT_TAU_SECONDS: float = 1.0  # tau_0 = 1.0 s for all 8 cores (theta_0 = 0.0)
TAU_BOUNDS_SECONDS: Tuple[float, float] = (1e-4, 1e4)  # [0.1 ms, 10,000 s]
LOG_TAU_BOUNDS: List[Tuple[float, float]] = [
    (math.log(TAU_BOUNDS_SECONDS[0]), math.log(TAU_BOUNDS_SECONDS[1]))
    for _ in range(len(EXPECTED_CORE_NAMES))
]

OPTIMIZER_METHOD = "L-BFGS-B"
OPTIMIZER_OPTIONS = {
    "ftol": 1e-12,
    "gtol": 1e-10,
    "maxiter": 2000,
    "maxfun": 10000,
}


def loss_and_grad_from_log_tau(
    log_tau: np.ndarray,
    t_ss_seq: np.ndarray,
    target_c: np.ndarray,
    dt_seconds: float = DEFAULT_DT_SECONDS,
    init_temp_c: float = AMBIENT_TEMP_C,
) -> Tuple[float, np.ndarray]:
    """
    Compute exact MSE loss mean((prediction - HotSpot)^2) and its exact analytical
    gradient dL / d(log_tau) across all N=200 steps and M=8 cores.
    """
    tau = np.exp(log_tau)
    alpha = tau_to_alpha(tau, dt_seconds=dt_seconds)
    one_minus_alpha = 1.0 - alpha

    num_steps, num_cores = t_ss_seq.shape
    preds = np.empty((num_steps, num_cores), dtype=np.float64)
    dpred_dalpha = np.empty((num_steps, num_cores), dtype=np.float64)

    t_curr = np.full(num_cores, float(init_temp_c), dtype=np.float64)
    s_curr = np.zeros(num_cores, dtype=np.float64)

    for k in range(num_steps):
        s_curr = one_minus_alpha * s_curr + (t_ss_seq[k] - t_curr)
        t_curr = one_minus_alpha * t_curr + alpha * t_ss_seq[k]
        preds[k] = t_curr
        dpred_dalpha[k] = s_curr

    diff = preds - target_c
    loss = float(np.mean(diff * diff))

    total_elements = float(num_steps * num_cores)
    dl_dalpha = (2.0 / total_elements) * np.sum(diff * dpred_dalpha, axis=0)
    # Since alpha_i = 1 - exp(-dt / tau_i) and log_tau_i = ln(tau_i):
    # d(alpha_i) / d(log_tau_i) = -(dt / tau_i) * exp(-dt / tau_i) = -(dt / tau_i) * (1 - alpha_i)
    dalpha_dlog_tau = -(dt_seconds / tau) * one_minus_alpha
    grad = dl_dalpha * dalpha_dlog_tau

    return loss, grad


def run_optimization(
    objective_fn: Callable[[np.ndarray], Tuple[float, np.ndarray]],
    init_tau_seconds: np.ndarray,
) -> Tuple[np.ndarray, Dict[str, object], float]:
    """Run deterministic L-BFGS-B optimization in log(tau) space with exact analytical gradients."""
    x0 = np.log(np.asarray(init_tau_seconds, dtype=np.float64))
    t0 = time.perf_counter_ns()
    res = minimize(
        objective_fn,
        x0=x0,
        jac=True,
        method=OPTIMIZER_METHOD,
        bounds=LOG_TAU_BOUNDS,
        options=OPTIMIZER_OPTIONS,
    )
    elapsed_ms = (time.perf_counter_ns() - t0) / 1e6
    fitted_tau = np.exp(res.x)
    opt_info = {
        "optimizer": OPTIMIZER_METHOD,
        "gradient_mode": "exact_analytical",
        "success": bool(res.success),
        "status": int(res.status),
        "message": str(res.message),
        "nit": int(res.nit),
        "nfev": int(res.nfev),
        "final_objective": float(res.fun),
        "max_grad_abs": float(np.max(np.abs(res.jac))) if hasattr(res, "jac") and res.jac is not None else None,
        "init_tau_seconds": [float(x) for x in init_tau_seconds],
        "tau_bounds_seconds": list(TAU_BOUNDS_SECONDS),
        "calibration_time_ms": float(elapsed_ms),
    }
    return fitted_tau, opt_info, float(elapsed_ms)


def benchmark_inference_200_steps(
    model: OneSpeedModel,
    power_seq_w: np.ndarray,
    init_temp_c: float = AMBIENT_TEMP_C,
    warmup_runs: int = 200,
    measured_runs: int = 2000,
) -> Dict[str, float]:
    """
    Measure pure 200-step inference latency (both end-to-end including R @ P[k]
    and state-update-only with precomputed T_ss).
    """
    for _ in range(warmup_runs):
        model.predict_sequence_c(power_seq_w, init_temp_c=init_temp_c)

    times_full_us: List[float] = []
    for _ in range(measured_runs):
        t0 = time.perf_counter_ns()
        model.predict_sequence_c(power_seq_w, init_temp_c=init_temp_c)
        times_full_us.append((time.perf_counter_ns() - t0) / 1e3)

    t_ss_seq = model.steady_state_temperatures_c(power_seq_w)
    alpha = model.alpha
    for _ in range(warmup_runs):
        simulate_from_precomputed_tss(t_ss_seq, alpha, init_temp_c=init_temp_c)

    times_recur_us: List[float] = []
    for _ in range(measured_runs):
        t0 = time.perf_counter_ns()
        simulate_from_precomputed_tss(t_ss_seq, alpha, init_temp_c=init_temp_c)
        times_recur_us.append((time.perf_counter_ns() - t0) / 1e3)

    arr_full = np.array(times_full_us, dtype=np.float64)
    arr_rec = np.array(times_recur_us, dtype=np.float64)
    return {
        "full_200_steps_median_us": float(np.median(arr_full)),
        "full_200_steps_mean_us": float(np.mean(arr_full)),
        "full_per_step_median_us": float(np.median(arr_full) / len(power_seq_w)),
        "recurrence_only_200_steps_median_us": float(np.median(arr_rec)),
        "recurrence_only_200_steps_mean_us": float(np.mean(arr_rec)),
        "benchmark_runs": int(measured_runs),
    }


def evaluate_model_on_both(
    model: OneSpeedModel,
    c01a: TransientSequenceData,
    c01b: TransientSequenceData,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, object]]:
    """Evaluate a calibrated model on both C-01A and C-01B independently (each starting at 45°C)."""
    pred_a = model.predict_sequence_c(c01a.power_w, init_temp_c=c01a.init_temp_c)
    pred_b = model.predict_sequence_c(c01b.power_w, init_temp_c=c01b.init_temp_c)

    metrics_a = compute_error_metrics(pred_a, c01a.hotspot_temp_c)
    metrics_b = compute_error_metrics(pred_b, c01b.hotspot_temp_c)
    combined_loss = 0.5 * float(metrics_a["mse_loss_c2"]) + 0.5 * float(metrics_b["mse_loss_c2"])

    return pred_a, pred_b, {
        "c01a_metrics": metrics_a,
        "c01b_metrics": metrics_b,
        "combined_loss_c2": combined_loss,
        "combined_rmse_c": math.sqrt(combined_loss),
    }


def run_all_calibrations() -> Dict[str, object]:
    """Execute all three calibration strategies and save all artifacts."""
    r_data: ResistanceMatrixData = load_resistance_matrix()
    c01a, c01b = load_c01a_and_c01b()

    # Precompute steady-state target sequences T_ss(P[k]) = 45.0 + P[k] @ R^T
    t_ss_a = AMBIENT_TEMP_C + (c01a.power_w @ r_data.matrix_k_per_w.T)
    t_ss_b = AMBIENT_TEMP_C + (c01b.power_w @ r_data.matrix_k_per_w.T)

    init_tau_vec = np.full(len(r_data.core_names), DEFAULT_INIT_TAU_SECONDS, dtype=np.float64)

    def obj_a(log_tau: np.ndarray) -> Tuple[float, np.ndarray]:
        return loss_and_grad_from_log_tau(log_tau, t_ss_a, c01a.hotspot_temp_c, c01a.dt_seconds, c01a.init_temp_c)

    def obj_b(log_tau: np.ndarray) -> Tuple[float, np.ndarray]:
        return loss_and_grad_from_log_tau(log_tau, t_ss_b, c01b.hotspot_temp_c, c01b.dt_seconds, c01b.init_temp_c)

    def obj_joint(log_tau: np.ndarray) -> Tuple[float, np.ndarray]:
        la, ga = obj_a(log_tau)
        lb, gb = obj_b(log_tau)
        return 0.5 * la + 0.5 * lb, 0.5 * ga + 0.5 * gb

    provenance = {
        "r_matrix_path": str(r_data.path),
        "r_matrix_sha256": r_data.sha256,
        "c01a_ptrace_sha256": c01a.ptrace_sha256,
        "c01a_ttrace_sha256": c01a.ttrace_sha256,
        "c01b_ptrace_sha256": c01b.ptrace_sha256,
        "c01b_ttrace_sha256": c01b.ttrace_sha256,
    }

    # =========================================================================
    # CASE 1: A then B
    # =========================================================================
    tau_c1_step1, opt_c1_step1, t_c1_s1 = run_optimization(obj_a, init_tau_vec)
    model_c1_step1 = OneSpeedModel.from_tau(r_data.matrix_k_per_w, tau_c1_step1, r_data.core_names)
    _, _, eval_c1_step1 = evaluate_model_on_both(model_c1_step1, c01a, c01b)
    save_parameter_files(
        model_c1_step1,
        PARAMS_DIR / "case1_step1_intermediate_fit_A.json",
        PARAMS_DIR / "case1_step1_intermediate_fit_A.csv",
        metadata={
            "strategy": "Case 1 Intermediate (Step 1: Fit on C-01A only)",
            "optimization": opt_c1_step1,
            "evaluation": eval_c1_step1,
            "provenance": provenance,
        },
    )

    tau_c1_final, opt_c1_step2, t_c1_s2 = run_optimization(obj_b, tau_c1_step1)
    model_c1_final = OneSpeedModel.from_tau(r_data.matrix_k_per_w, tau_c1_final, r_data.core_names)
    pred_c1_a, pred_c1_b, eval_c1_final = evaluate_model_on_both(model_c1_final, c01a, c01b)
    bench_c1 = benchmark_inference_200_steps(model_c1_final, c01a.power_w)
    c1_total_cal_ms = t_c1_s1 + t_c1_s2
    save_parameter_files(
        model_c1_final,
        PARAMS_DIR / "case1_final_A_then_B.json",
        PARAMS_DIR / "case1_final_A_then_B.csv",
        metadata={
            "strategy": "Case 1 Final (A then B: Fit on C-01A, then refine on C-01B only)",
            "step1_optimization": opt_c1_step1,
            "step2_optimization": opt_c1_step2,
            "total_calibration_time_ms": c1_total_cal_ms,
            "evaluation": eval_c1_final,
            "inference_benchmark": bench_c1,
            "provenance": provenance,
        },
    )
    save_predicted_traces(
        pred_c1_a,
        c01a.hotspot_temp_c,
        r_data.core_names,
        c01a.dt_seconds,
        PREDS_DIR / "case1_A_then_B_on_c01a.csv",
        PREDS_DIR / "case1_A_then_B_on_c01a.ttrace",
    )
    save_predicted_traces(
        pred_c1_b,
        c01b.hotspot_temp_c,
        r_data.core_names,
        c01b.dt_seconds,
        PREDS_DIR / "case1_A_then_B_on_c01b.csv",
        PREDS_DIR / "case1_A_then_B_on_c01b.ttrace",
    )

    # =========================================================================
    # CASE 2: B then A
    # =========================================================================
    tau_c2_step1, opt_c2_step1, t_c2_s1 = run_optimization(obj_b, init_tau_vec)
    model_c2_step1 = OneSpeedModel.from_tau(r_data.matrix_k_per_w, tau_c2_step1, r_data.core_names)
    _, _, eval_c2_step1 = evaluate_model_on_both(model_c2_step1, c01a, c01b)
    save_parameter_files(
        model_c2_step1,
        PARAMS_DIR / "case2_step1_intermediate_fit_B.json",
        PARAMS_DIR / "case2_step1_intermediate_fit_B.csv",
        metadata={
            "strategy": "Case 2 Intermediate (Step 1: Fit on C-01B only)",
            "optimization": opt_c2_step1,
            "evaluation": eval_c2_step1,
            "provenance": provenance,
        },
    )

    tau_c2_final, opt_c2_step2, t_c2_s2 = run_optimization(obj_a, tau_c2_step1)
    model_c2_final = OneSpeedModel.from_tau(r_data.matrix_k_per_w, tau_c2_final, r_data.core_names)
    pred_c2_a, pred_c2_b, eval_c2_final = evaluate_model_on_both(model_c2_final, c01a, c01b)
    bench_c2 = benchmark_inference_200_steps(model_c2_final, c01a.power_w)
    c2_total_cal_ms = t_c2_s1 + t_c2_s2
    save_parameter_files(
        model_c2_final,
        PARAMS_DIR / "case2_final_B_then_A.json",
        PARAMS_DIR / "case2_final_B_then_A.csv",
        metadata={
            "strategy": "Case 2 Final (B then A: Fit on C-01B, then refine on C-01A only)",
            "step1_optimization": opt_c2_step1,
            "step2_optimization": opt_c2_step2,
            "total_calibration_time_ms": c2_total_cal_ms,
            "evaluation": eval_c2_final,
            "inference_benchmark": bench_c2,
            "provenance": provenance,
        },
    )
    save_predicted_traces(
        pred_c2_a,
        c01a.hotspot_temp_c,
        r_data.core_names,
        c01a.dt_seconds,
        PREDS_DIR / "case2_B_then_A_on_c01a.csv",
        PREDS_DIR / "case2_B_then_A_on_c01a.ttrace",
    )
    save_predicted_traces(
        pred_c2_b,
        c01b.hotspot_temp_c,
        r_data.core_names,
        c01b.dt_seconds,
        PREDS_DIR / "case2_B_then_A_on_c01b.csv",
        PREDS_DIR / "case2_B_then_A_on_c01b.ttrace",
    )

    # =========================================================================
    # CASE 3: Joint A and B (L_joint = 0.5 * L_A + 0.5 * L_B)
    # =========================================================================
    tau_c3_final, opt_c3, t_c3 = run_optimization(obj_joint, init_tau_vec)
    model_c3_final = OneSpeedModel.from_tau(r_data.matrix_k_per_w, tau_c3_final, r_data.core_names)
    pred_c3_a, pred_c3_b, eval_c3_final = evaluate_model_on_both(model_c3_final, c01a, c01b)
    bench_c3 = benchmark_inference_200_steps(model_c3_final, c01a.power_w)
    save_parameter_files(
        model_c3_final,
        PARAMS_DIR / "case3_final_joint_AB.json",
        PARAMS_DIR / "case3_final_joint_AB.csv",
        metadata={
            "strategy": "Case 3 Final (Joint A and B: L_joint = 0.5 * L_A + 0.5 * L_B)",
            "optimization": opt_c3,
            "total_calibration_time_ms": t_c3,
            "evaluation": eval_c3_final,
            "inference_benchmark": bench_c3,
            "provenance": provenance,
        },
    )
    save_predicted_traces(
        pred_c3_a,
        c01a.hotspot_temp_c,
        r_data.core_names,
        c01a.dt_seconds,
        PREDS_DIR / "case3_joint_AB_on_c01a.csv",
        PREDS_DIR / "case3_joint_AB_on_c01a.ttrace",
    )
    save_predicted_traces(
        pred_c3_b,
        c01b.hotspot_temp_c,
        r_data.core_names,
        c01b.dt_seconds,
        PREDS_DIR / "case3_joint_AB_on_c01b.csv",
        PREDS_DIR / "case3_joint_AB_on_c01b.ttrace",
    )

    # =========================================================================
    # MODEL STORAGE FOOTPRINT METRICS
    # =========================================================================
    storage_metrics = {
        "transient_only_parameters_count": 8,
        "transient_only_raw_float64_bytes": 8 * 8,  # 64 bytes
        "transient_csv_bytes_case1": (PARAMS_DIR / "case1_final_A_then_B.csv").stat().st_size,
        "transient_csv_bytes_case2": (PARAMS_DIR / "case2_final_B_then_A.csv").stat().st_size,
        "transient_csv_bytes_case3": (PARAMS_DIR / "case3_final_joint_AB.csv").stat().st_size,
        "transient_json_bytes_case1": (PARAMS_DIR / "case1_final_A_then_B.json").stat().st_size,
        "transient_json_bytes_case2": (PARAMS_DIR / "case2_final_B_then_A.json").stat().st_size,
        "transient_json_bytes_case3": (PARAMS_DIR / "case3_final_joint_AB.json").stat().st_size,
        "stage_a_resistance_parameters_count": 64,
        "stage_a_resistance_raw_float64_bytes": 64 * 8,  # 512 bytes
        "stage_a_resistance_csv_bytes": r_data.path.stat().st_size,  # 771 bytes
        "combined_runtime_parameters_count": 8 + 64,  # 72 parameters
        "combined_runtime_raw_float64_bytes": (8 + 64) * 8,  # 576 bytes
        "combined_csv_bytes": (PARAMS_DIR / "case3_final_joint_AB.csv").stat().st_size + r_data.path.stat().st_size,
    }

    # Check equivalence between sequential Stage 1 and opposing Stage 2
    diff_c1_final_vs_c2_step1_tau = float(np.max(np.abs(model_c1_final.tau_seconds - model_c2_step1.tau_seconds)))
    diff_c2_final_vs_c1_step1_tau = float(np.max(np.abs(model_c2_final.tau_seconds - model_c1_step1.tau_seconds)))

    summary = {
        "core_names": list(r_data.core_names),
        "storage_metrics": storage_metrics,
        "convergence_equivalence": {
            "max_abs_diff_case1_final_vs_case2_step1_tau_s": diff_c1_final_vs_c2_step1_tau,
            "max_abs_diff_case2_final_vs_case1_step1_tau_s": diff_c2_final_vs_c1_step1_tau,
        },
        "case1_step1_intermediate_A": {
            "tau_seconds": model_c1_step1.tau_seconds.tolist(),
            "alpha": model_c1_step1.alpha.tolist(),
            "optimization": opt_c1_step1,
            "evaluation": eval_c1_step1,
        },
        "case1_final_A_then_B": {
            "tau_seconds": model_c1_final.tau_seconds.tolist(),
            "alpha": model_c1_final.alpha.tolist(),
            "step1_optimization": opt_c1_step1,
            "step2_optimization": opt_c1_step2,
            "total_calibration_time_ms": c1_total_cal_ms,
            "evaluation": eval_c1_final,
            "inference_benchmark": bench_c1,
        },
        "case2_step1_intermediate_B": {
            "tau_seconds": model_c2_step1.tau_seconds.tolist(),
            "alpha": model_c2_step1.alpha.tolist(),
            "optimization": opt_c2_step1,
            "evaluation": eval_c2_step1,
        },
        "case2_final_B_then_A": {
            "tau_seconds": model_c2_final.tau_seconds.tolist(),
            "alpha": model_c2_final.alpha.tolist(),
            "step1_optimization": opt_c2_step1,
            "step2_optimization": opt_c2_step2,
            "total_calibration_time_ms": c2_total_cal_ms,
            "evaluation": eval_c2_final,
            "inference_benchmark": bench_c2,
        },
        "case3_final_joint_AB": {
            "tau_seconds": model_c3_final.tau_seconds.tolist(),
            "alpha": model_c3_final.alpha.tolist(),
            "optimization": opt_c3,
            "total_calibration_time_ms": t_c3,
            "evaluation": eval_c3_final,
            "inference_benchmark": bench_c3,
        },
    }

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "calibration_comparison_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    _write_summary_csv(summary, REPORTS_DIR / "calibration_comparison_summary.csv")
    return summary


def _write_summary_csv(summary: Dict[str, object], csv_path: Path) -> None:
    """Write a tabular CSV comparing all 3 final models and 2 intermediate steps."""
    core_names: List[str] = summary["core_names"]
    cases = [
        ("Case1_Step1_Fit_A_Intermediate", summary["case1_step1_intermediate_A"], summary["case1_step1_intermediate_A"]["optimization"]["calibration_time_ms"]),
        ("Case1_Final_A_then_B", summary["case1_final_A_then_B"], summary["case1_final_A_then_B"]["total_calibration_time_ms"]),
        ("Case2_Step1_Fit_B_Intermediate", summary["case2_step1_intermediate_B"], summary["case2_step1_intermediate_B"]["optimization"]["calibration_time_ms"]),
        ("Case2_Final_B_then_A", summary["case2_final_B_then_A"], summary["case2_final_B_then_A"]["total_calibration_time_ms"]),
        ("Case3_Final_Joint_AB", summary["case3_final_joint_AB"], summary["case3_final_joint_AB"]["total_calibration_time_ms"]),
    ]

    headers = (
        ["case_id", "calibration_time_ms", "inference_200steps_median_us"]
        + ["c01a_mse_c2", "c01a_rmse_c", "c01a_mae_c", "c01a_max_err_c"]
        + ["c01b_mse_c2", "c01b_rmse_c", "c01b_mae_c", "c01b_max_err_c"]
        + ["combined_loss_c2", "combined_rmse_c"]
        + [f"{c}_tau_s" for c in core_names]
        + [f"{c}_alpha" for c in core_names]
    )

    with csv_path.open("w", encoding="utf-8", newline="\n") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(headers)
        for name, data, cal_ms in cases:
            ev = data["evaluation"]
            ma = ev["c01a_metrics"]
            mb = ev["c01b_metrics"]
            inf_us = data.get("inference_benchmark", {}).get("full_200_steps_median_us", "")
            row = (
                [
                    name,
                    f"{cal_ms:.4f}",
                    f"{inf_us:.4f}" if isinstance(inf_us, float) else "",
                    f"{ma['mse_loss_c2']:.6f}",
                    f"{ma['rmse_c']:.6f}",
                    f"{ma['mae_c']:.6f}",
                    f"{ma['max_error_c']:.6f}",
                    f"{mb['mse_loss_c2']:.6f}",
                    f"{mb['rmse_c']:.6f}",
                    f"{mb['mae_c']:.6f}",
                    f"{mb['max_error_c']:.6f}",
                    f"{ev['combined_loss_c2']:.6f}",
                    f"{ev['combined_rmse_c']:.6f}",
                ]
                + [f"{t:.8f}" for t in data["tau_seconds"]]
                + [f"{a:.8f}" for a in data["alpha"]]
            )
            writer.writerow(row)


if __name__ == "__main__":
    results = run_all_calibrations()
    print("Calibration completed successfully. Summary saved to reports/calibration_comparison_summary.json")
