#!/usr/bin/env python3
"""
Calibrate the Two-Speed (Dual-RC) Transient Temperature Predictor using Three Training Strategies:

  - Case 1 (A_then_B): Fit on C-01A only (with deterministic multi-start grid) -> save intermediate
                       -> refine on C-01B only initialized from Step 1 -> save final.
  - Case 2 (B_then_A): Fit on C-01B only (with deterministic multi-start grid) -> save intermediate
                       -> refine on C-01A only initialized from Step 1 -> save final.
  - Case 3 (joint_AB): Fit on L_joint = 0.5 * L_A + 0.5 * L_B (with deterministic multi-start grid)
                       -> save final.

Physical Constraints (guaranteed everywhere via smooth bijective parameter transformation):
  - 0 < beta_i < 1
  - 0 < tau_fast_i < tau_slow_i
  - F_i[0] = 0.0, S_i[0] = 0.0 (T_i[0] = 45.0 °C)

Note on Optimization Safeguards:
  Because D[k] = R @ P[k] is fixed, the 24-parameter objective decouples into 8 independent
  3-parameter subproblems (beta_i, tau_fast_i, tau_slow_i for each core i = 0..7), where
  the global MSE loss is the exact average of the 8 per-core MSE losses:
      L(theta) = (1 / 8) * sum_{i=0}^7 L_i(beta_i, tau_fast_i, tau_slow_i)
  Each 3-parameter per-core objective is optimized via SciPy L-BFGS-B with exact analytical
  gradients and wide physical box bounds in unconstrained (u_i, v_i, w_i) coordinates.
  To guard against non-convexity / local minima in Stage 1 and Case 3, we evaluate a
  deterministic initial guess grid and also compare single-start vs. multi-start convergence.
  C-01C is NEVER loaded or used during calibration.
"""

import csv
import json
import math
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import minimize

from data_loader import (
    AMBIENT_TEMP_C,
    DEFAULT_DT_SECONDS,
    EXPECTED_CORE_NAMES,
    PROJECT_ROOT,
    ResistanceMatrixData,
    TransientSequenceData,
    load_c01a_and_c01b,
    load_resistance_matrix,
)
from two_speed_model import (
    TwoSpeedModel,
    compute_error_metrics,
    physical_to_unconstrained,
    save_parameter_files,
    save_predicted_traces,
    simulate_two_speed_from_d,
    tau_to_alpha,
    unconstrained_to_physical,
)

HERE = Path(__file__).resolve().parent
PARAMS_DIR = HERE / "parameters"
PREDS_DIR = HERE / "predictions"
REPORTS_DIR = HERE / "reports"
ONE_SPEED_SUMMARY_PATH = (
    PROJECT_ROOT
    / "stage_c/transient/models/one_speed/reports/calibration_comparison_summary.json"
)

# Wide physical box bounds in unconstrained (u, v, w) space to prevent numerical overflow
# while strictly maintaining 0 < beta < 1 and 0 < tau_fast < tau_slow:
#   beta in [1e-4, 1 - 1e-4]        -> u in [-9.21024, +9.21024]
#   tau_fast in [1e-4 s, 100.0 s]   -> v in [ln(1e-4), ln(100.0)]
#   delta_tau in [1e-4 s, 5000.0 s] -> w in [ln(1e-4), ln(5000.0)] (so tau_slow = tau_fast + delta_tau)
U_BOUNDS = (-9.21024036697585, 9.21024036697585)
V_BOUNDS = (math.log(1e-4), math.log(100.0))
W_BOUNDS = (math.log(1e-4), math.log(5000.0))
PER_CORE_UVW_BOUNDS = [U_BOUNDS, V_BOUNDS, W_BOUNDS]

# Canonical primary initial guess: beta=0.15, tau_fast=0.02 s (20 ms), tau_slow=100.0 s
PRIMARY_INIT_PHYSICAL = (0.15, 0.02, 100.0)

# Deterministic multi-start grid of physical candidates (beta, tau_fast_s, tau_slow_s)
DETERMINISTIC_MULTISTART_CANDIDATES: List[Tuple[float, float, float]] = [
    PRIMARY_INIT_PHYSICAL,
    (0.10, 0.005, 50.0),
    (0.15, 0.008, 120.0),
    (0.20, 0.015, 150.0),
    (0.25, 0.050, 200.0),
    (0.12, 0.100, 80.0),
]

OPTIMIZER_METHOD = "L-BFGS-B"
OPTIMIZER_OPTIONS = {
    "ftol": 1e-11,
    "gtol": 1e-9,
    "maxiter": 2000,
    "maxfun": 10000,
}


def single_core_loss_and_grad_uvw(
    uvw: np.ndarray,
    d_core: np.ndarray,
    target_rise_core: np.ndarray,
    dt_seconds: float = DEFAULT_DT_SECONDS,
) -> Tuple[float, np.ndarray]:
    """
    Compute exact MSE loss mean((F[k] + S[k] - target_rise[k])^2) and exact analytical
    gradient with respect to uvw = [u, v, w] for a single core over N=200 steps.
    """
    u, v, w = float(uvw[0]), float(uvw[1]), float(uvw[2])
    beta = 1.0 / (1.0 + math.exp(-u))
    tau_fast = math.exp(v)
    delta_tau = math.exp(w)
    tau_slow = tau_fast + delta_tau

    af = -math.expm1(-dt_seconds / tau_fast)
    aslow = -math.expm1(-dt_seconds / tau_slow)
    om_af = 1.0 - af
    om_as = 1.0 - aslow

    # Normalized unit-beta basis states:
    #   F[k] = beta * F_bar[k],       where F_bar[k+1] = (1 - af) * F_bar[k] + af * D[k]
    #   S[k] = (1 - beta) * S_bar[k], where S_bar[k+1] = (1 - as) * S_bar[k] + as * D[k]
    # Derivatives with respect to af and aslow:
    #   dF_bar[k+1]/daf = (1 - af) * (dF_bar[k]/daf) + (D[k] - F_bar[k])
    #   dS_bar[k+1]/das = (1 - as) * (dS_bar[k]/das) + (D[k] - S_bar[k])
    num_steps = len(d_core)
    f_bar = np.empty(num_steps, dtype=np.float64)
    s_bar = np.empty(num_steps, dtype=np.float64)
    df_bar_daf = np.empty(num_steps, dtype=np.float64)
    ds_bar_das = np.empty(num_steps, dtype=np.float64)

    fb_curr = 0.0
    sb_curr = 0.0
    dfb_curr = 0.0
    dsb_curr = 0.0

    for k in range(num_steps):
        dk = float(d_core[k])
        dfb_curr = om_af * dfb_curr + (dk - fb_curr)
        fb_curr = om_af * fb_curr + af * dk
        dsb_curr = om_as * dsb_curr + (dk - sb_curr)
        sb_curr = om_as * sb_curr + aslow * dk

        f_bar[k] = fb_curr
        s_bar[k] = sb_curr
        df_bar_daf[k] = dfb_curr
        ds_bar_das[k] = dsb_curr

    one_minus_beta = 1.0 - beta
    pred_rise = beta * f_bar + one_minus_beta * s_bar
    err = pred_rise - target_rise_core
    loss = float(np.mean(err * err))

    scale = 2.0 / float(num_steps)
    dl_dbeta = scale * float(np.sum(err * (f_bar - s_bar)))
    dl_daf = scale * float(np.sum(err * (beta * df_bar_daf)))
    dl_das = scale * float(np.sum(err * (one_minus_beta * ds_bar_das)))

    # Chain rule to (u, v, w):
    #   dbeta / du     = beta * (1 - beta)
    #   daf / dtau_f   = -(dt / tau_f^2) * (1 - af)
    #   das / dtau_s   = -(dt / tau_s^2) * (1 - as)
    #   dtau_f / dv    = tau_f
    #   dtau_s / dv    = tau_f   (since tau_s = exp(v) + exp(w))
    #   dtau_s / dw    = delta_tau
    dbeta_du = beta * one_minus_beta
    daf_dtauf = -(dt_seconds / (tau_fast * tau_fast)) * om_af
    das_dtaus = -(dt_seconds / (tau_slow * tau_slow)) * om_as

    dl_du = dl_dbeta * dbeta_du
    dl_dv = (dl_daf * daf_dtauf + dl_das * das_dtaus) * tau_fast
    dl_dw = (dl_das * das_dtaus) * delta_tau

    return loss, np.array([dl_du, dl_dv, dl_dw], dtype=np.float64)


def full_24param_loss_and_grad(
    theta_24: np.ndarray,
    d_seq: np.ndarray,
    target_c: np.ndarray,
    dt_seconds: float = DEFAULT_DT_SECONDS,
    ambient_temp_c: float = AMBIENT_TEMP_C,
) -> Tuple[float, np.ndarray]:
    """
    Compute full 8-core MSE loss and 24-element analytical gradient for theta_24 = [u_0..7, v_0..7, w_0..7].
    """
    target_rise = target_c - ambient_temp_c
    total_loss = 0.0
    grad_24 = np.zeros(24, dtype=np.float64)

    for i in range(8):
        uvw_i = np.array([theta_24[i], theta_24[8 + i], theta_24[16 + i]], dtype=np.float64)
        l_i, g_i = single_core_loss_and_grad_uvw(uvw_i, d_seq[:, i], target_rise[:, i], dt_seconds)
        total_loss += l_i / 8.0
        grad_24[i] = g_i[0] / 8.0
        grad_24[8 + i] = g_i[1] / 8.0
        grad_24[16 + i] = g_i[2] / 8.0

    return total_loss, grad_24


def optimize_two_speed_per_core(
    core_obj_builder: Callable[[int], Callable[[np.ndarray], Tuple[float, np.ndarray]]],
    init_physical_per_core: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
    use_multistart_grid: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, object], float]:
    """
    Optimize the 24 transient parameters (3 per core across 8 cores) using SciPy L-BFGS-B.
    If init_physical_per_core is provided (e.g. Step 2 of sequential training A->B or B->A),
    each core starts strictly from that initial vector (plus optional comparison with multi-start).
    If use_multistart_grid is True (Stage 1 and Case 3), each core runs deterministic L-BFGS-B
    from DETERMINISTIC_MULTISTART_CANDIDATES and selects the best converged solution.
    """
    t0 = time.perf_counter_ns()

    beta_out = np.zeros(8, dtype=np.float64)
    tf_out = np.zeros(8, dtype=np.float64)
    ts_out = np.zeros(8, dtype=np.float64)

    total_nit = 0
    total_nfev = 0
    all_success = True
    max_grad_norm = 0.0
    per_core_opt_logs: List[Dict[str, object]] = []

    for i in range(8):
        obj_i = core_obj_builder(i)
        candidates_uvw: List[np.ndarray] = []

        if init_physical_per_core is not None:
            b0, tf0, ts0 = init_physical_per_core
            u0, v0, w0 = physical_to_unconstrained(
                np.array([b0[i]]), np.array([tf0[i]]), np.array([ts0[i]])
            )
            candidates_uvw.append(np.array([u0[0], v0[0], w0[0]], dtype=np.float64))

        if use_multistart_grid or not candidates_uvw:
            for (b_cand, tf_cand, ts_cand) in DETERMINISTIC_MULTISTART_CANDIDATES:
                uc, vc, wc = physical_to_unconstrained(
                    np.array([b_cand]), np.array([tf_cand]), np.array([ts_cand])
                )
                candidates_uvw.append(np.array([uc[0], vc[0], wc[0]], dtype=np.float64))

        best_res = None
        best_cand_idx = -1
        cand_losses: List[float] = []

        for c_idx, x0_i in enumerate(candidates_uvw):
            res = minimize(
                obj_i,
                x0=x0_i,
                jac=True,
                method=OPTIMIZER_METHOD,
                bounds=PER_CORE_UVW_BOUNDS,
                options=OPTIMIZER_OPTIONS,
            )
            total_nit += int(res.nit)
            total_nfev += int(res.nfev)
            cand_losses.append(float(res.fun))
            if best_res is None or float(res.fun) < float(best_res.fun):
                best_res = res
                best_cand_idx = c_idx

        b_arr, tf_arr, ts_arr = unconstrained_to_physical(
            np.array([best_res.x[0]]),
            np.array([best_res.x[1]]),
            np.array([best_res.x[2]]),
        )
        beta_out[i] = b_arr[0]
        tf_out[i] = tf_arr[0]
        ts_out[i] = ts_arr[0]

        g_norm = float(np.max(np.abs(best_res.jac))) if hasattr(best_res, "jac") and best_res.jac is not None else 0.0
        max_grad_norm = max(max_grad_norm, g_norm)
        all_success = all_success and bool(best_res.success)

        per_core_opt_logs.append({
            "core_index": i,
            "core_name": EXPECTED_CORE_NAMES[i],
            "success": bool(best_res.success),
            "status": int(best_res.status),
            "message": str(best_res.message),
            "best_candidate_index": best_cand_idx,
            "num_candidates_tested": len(candidates_uvw),
            "candidate_final_losses_c2": [round(x, 8) for x in cand_losses],
            "loss_spread_across_starts_c2": float(max(cand_losses) - min(cand_losses)),
            "final_core_mse_c2": float(best_res.fun),
            "max_grad_abs": g_norm,
        })

    elapsed_ms = (time.perf_counter_ns() - t0) / 1e6
    opt_summary = {
        "optimizer": OPTIMIZER_METHOD,
        "gradient_mode": "exact_analytical_per_core_uvw",
        "use_multistart_grid": use_multistart_grid,
        "all_cores_converged_status_0": all_success,
        "total_nit_across_cores": total_nit,
        "total_nfev_across_cores": total_nfev,
        "max_grad_abs": max_grad_norm,
        "calibration_time_ms": float(elapsed_ms),
        "per_core_optimization": per_core_opt_logs,
    }
    return beta_out, tf_out, ts_out, opt_summary, float(elapsed_ms)


def benchmark_inference_200_steps(
    model: TwoSpeedModel,
    power_seq_w: np.ndarray,
    warmup_runs: int = 200,
    measured_runs: int = 2000,
) -> Dict[str, float]:
    """
    Measure pure 200-step inference latency (both end-to-end including D[k] = R @ P[k]
    and dual-state update loop with precomputed D[k]).
    """
    for _ in range(warmup_runs):
        model.predict_sequence_c(power_seq_w)

    times_full_us: List[float] = []
    for _ in range(measured_runs):
        t0 = time.perf_counter_ns()
        model.predict_sequence_c(power_seq_w)
        times_full_us.append((time.perf_counter_ns() - t0) / 1e3)

    d_seq = model.steady_state_rise_c(power_seq_w)
    beta = model.beta
    af = model.alpha_fast
    aslow = model.alpha_slow
    for _ in range(warmup_runs):
        simulate_two_speed_from_d(d_seq, beta, af, aslow)

    times_recur_us: List[float] = []
    for _ in range(measured_runs):
        t0 = time.perf_counter_ns()
        simulate_two_speed_from_d(d_seq, beta, af, aslow)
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
    model: TwoSpeedModel,
    c01a: TransientSequenceData,
    c01b: TransientSequenceData,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, object]]:
    """Evaluate a calibrated two-speed model on both C-01A and C-01B independently (F[0]=S[0]=0)."""
    pred_a = model.predict_sequence_c(c01a.power_w)
    pred_b = model.predict_sequence_c(c01b.power_w)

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
    """Execute all three calibration strategies on C-01A and C-01B only, and save all artifacts."""
    r_data: ResistanceMatrixData = load_resistance_matrix()
    c01a, c01b = load_c01a_and_c01b()

    # Precompute steady-state temperature rises D[k] = R @ P[k] and target temperature rises
    d_seq_a = c01a.power_w @ r_data.matrix_k_per_w.T
    d_seq_b = c01b.power_w @ r_data.matrix_k_per_w.T
    target_rise_a = c01a.hotspot_temp_c - AMBIENT_TEMP_C
    target_rise_b = c01b.hotspot_temp_c - AMBIENT_TEMP_C

    def build_core_obj_a(core_idx: int) -> Callable[[np.ndarray], Tuple[float, np.ndarray]]:
        da = d_seq_a[:, core_idx]
        ta = target_rise_a[:, core_idx]
        return lambda uvw: single_core_loss_and_grad_uvw(uvw, da, ta, c01a.dt_seconds)

    def build_core_obj_b(core_idx: int) -> Callable[[np.ndarray], Tuple[float, np.ndarray]]:
        db = d_seq_b[:, core_idx]
        tb = target_rise_b[:, core_idx]
        return lambda uvw: single_core_loss_and_grad_uvw(uvw, db, tb, c01b.dt_seconds)

    def build_core_obj_joint(core_idx: int) -> Callable[[np.ndarray], Tuple[float, np.ndarray]]:
        da = d_seq_a[:, core_idx]
        ta = target_rise_a[:, core_idx]
        db = d_seq_b[:, core_idx]
        tb = target_rise_b[:, core_idx]
        def _joint(uvw: np.ndarray) -> Tuple[float, np.ndarray]:
            la, ga = single_core_loss_and_grad_uvw(uvw, da, ta, c01a.dt_seconds)
            lb, gb = single_core_loss_and_grad_uvw(uvw, db, tb, c01b.dt_seconds)
            return 0.5 * la + 0.5 * lb, 0.5 * ga + 0.5 * gb
        return _joint

    provenance = {
        "r_matrix_path": str(r_data.path),
        "r_matrix_sha256": r_data.sha256,
        "c01a_ptrace_sha256": c01a.ptrace_sha256,
        "c01a_ttrace_sha256": c01a.ttrace_sha256,
        "c01b_ptrace_sha256": c01b.ptrace_sha256,
        "c01b_ttrace_sha256": c01b.ttrace_sha256,
        "c01c_used": False,
    }

    # =========================================================================
    # CASE 1: A then B
    #   Step 1: Fit on C-01A only
    #   Step 2: Initialize strictly from Step 1 parameters, refine on C-01B only
    # =========================================================================
    b_c1_s1, tf_c1_s1, ts_c1_s1, opt_c1_s1, t_c1_s1 = optimize_two_speed_per_core(
        build_core_obj_a, init_physical_per_core=None, use_multistart_grid=True
    )
    model_c1_s1 = TwoSpeedModel.from_physical_params(
        r_data.matrix_k_per_w, b_c1_s1, tf_c1_s1, ts_c1_s1, r_data.core_names
    )
    _, _, eval_c1_s1 = evaluate_model_on_both(model_c1_s1, c01a, c01b)
    save_parameter_files(
        model_c1_s1,
        PARAMS_DIR / "case1_step1_intermediate_fit_A.json",
        PARAMS_DIR / "case1_step1_intermediate_fit_A.csv",
        metadata={
            "strategy": "Case 1 Intermediate (Step 1: Fit on C-01A only)",
            "optimization": opt_c1_s1,
            "evaluation": eval_c1_s1,
            "provenance": provenance,
        },
    )

    # Step 2 of Case 1: initialize strictly from (b_c1_s1, tf_c1_s1, ts_c1_s1) without resetting to grid
    b_c1_fin, tf_c1_fin, ts_c1_fin, opt_c1_s2, t_c1_s2 = optimize_two_speed_per_core(
        build_core_obj_b,
        init_physical_per_core=(b_c1_s1, tf_c1_s1, ts_c1_s1),
        use_multistart_grid=False,
    )
    model_c1_fin = TwoSpeedModel.from_physical_params(
        r_data.matrix_k_per_w, b_c1_fin, tf_c1_fin, ts_c1_fin, r_data.core_names
    )
    pred_c1_a, pred_c1_b, eval_c1_fin = evaluate_model_on_both(model_c1_fin, c01a, c01b)
    bench_c1 = benchmark_inference_200_steps(model_c1_fin, c01a.power_w)
    c1_total_cal_ms = t_c1_s1 + t_c1_s2
    save_parameter_files(
        model_c1_fin,
        PARAMS_DIR / "case1_final_A_then_B.json",
        PARAMS_DIR / "case1_final_A_then_B.csv",
        metadata={
            "strategy": "Case 1 Final (A then B: Fit on C-01A, then refine on C-01B only from Step 1 init)",
            "step1_optimization": opt_c1_s1,
            "step2_optimization": opt_c1_s2,
            "total_calibration_time_ms": c1_total_cal_ms,
            "evaluation": eval_c1_fin,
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
    #   Step 1: Fit on C-01B only
    #   Step 2: Initialize strictly from Step 1 parameters, refine on C-01A only
    # =========================================================================
    b_c2_s1, tf_c2_s1, ts_c2_s1, opt_c2_s1, t_c2_s1 = optimize_two_speed_per_core(
        build_core_obj_b, init_physical_per_core=None, use_multistart_grid=True
    )
    model_c2_s1 = TwoSpeedModel.from_physical_params(
        r_data.matrix_k_per_w, b_c2_s1, tf_c2_s1, ts_c2_s1, r_data.core_names
    )
    _, _, eval_c2_s1 = evaluate_model_on_both(model_c2_s1, c01a, c01b)
    save_parameter_files(
        model_c2_s1,
        PARAMS_DIR / "case2_step1_intermediate_fit_B.json",
        PARAMS_DIR / "case2_step1_intermediate_fit_B.csv",
        metadata={
            "strategy": "Case 2 Intermediate (Step 1: Fit on C-01B only)",
            "optimization": opt_c2_s1,
            "evaluation": eval_c2_s1,
            "provenance": provenance,
        },
    )

    # Step 2 of Case 2: initialize strictly from (b_c2_s1, tf_c2_s1, ts_c2_s1)
    b_c2_fin, tf_c2_fin, ts_c2_fin, opt_c2_s2, t_c2_s2 = optimize_two_speed_per_core(
        build_core_obj_a,
        init_physical_per_core=(b_c2_s1, tf_c2_s1, ts_c2_s1),
        use_multistart_grid=False,
    )
    model_c2_fin = TwoSpeedModel.from_physical_params(
        r_data.matrix_k_per_w, b_c2_fin, tf_c2_fin, ts_c2_fin, r_data.core_names
    )
    pred_c2_a, pred_c2_b, eval_c2_fin = evaluate_model_on_both(model_c2_fin, c01a, c01b)
    bench_c2 = benchmark_inference_200_steps(model_c2_fin, c01a.power_w)
    c2_total_cal_ms = t_c2_s1 + t_c2_s2
    save_parameter_files(
        model_c2_fin,
        PARAMS_DIR / "case2_final_B_then_A.json",
        PARAMS_DIR / "case2_final_B_then_A.csv",
        metadata={
            "strategy": "Case 2 Final (B then A: Fit on C-01B, then refine on C-01A only from Step 1 init)",
            "step1_optimization": opt_c2_s1,
            "step2_optimization": opt_c2_s2,
            "total_calibration_time_ms": c2_total_cal_ms,
            "evaluation": eval_c2_fin,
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
    b_c3_fin, tf_c3_fin, ts_c3_fin, opt_c3, t_c3 = optimize_two_speed_per_core(
        build_core_obj_joint, init_physical_per_core=None, use_multistart_grid=True
    )
    model_c3_fin = TwoSpeedModel.from_physical_params(
        r_data.matrix_k_per_w, b_c3_fin, tf_c3_fin, ts_c3_fin, r_data.core_names
    )
    pred_c3_a, pred_c3_b, eval_c3_fin = evaluate_model_on_both(model_c3_fin, c01a, c01b)
    bench_c3 = benchmark_inference_200_steps(model_c3_fin, c01a.power_w)
    save_parameter_files(
        model_c3_fin,
        PARAMS_DIR / "case3_final_joint_AB.json",
        PARAMS_DIR / "case3_final_joint_AB.csv",
        metadata={
            "strategy": "Case 3 Final (Joint A and B: L_joint = 0.5 * L_A + 0.5 * L_B)",
            "optimization": opt_c3,
            "total_calibration_time_ms": t_c3,
            "evaluation": eval_c3_fin,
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
    # MODEL STORAGE FOOTPRINT & COMPARISON WITH ONE-SPEED BASELINE
    # =========================================================================
    storage_metrics = {
        "transient_only_parameters_count": 24,  # 8 beta + 8 tau_fast + 8 tau_slow
        "transient_only_raw_float64_bytes": 24 * 8,  # 192 bytes
        "transient_csv_bytes_case1": (PARAMS_DIR / "case1_final_A_then_B.csv").stat().st_size,
        "transient_csv_bytes_case2": (PARAMS_DIR / "case2_final_B_then_A.csv").stat().st_size,
        "transient_csv_bytes_case3": (PARAMS_DIR / "case3_final_joint_AB.csv").stat().st_size,
        "transient_json_bytes_case1": (PARAMS_DIR / "case1_final_A_then_B.json").stat().st_size,
        "transient_json_bytes_case2": (PARAMS_DIR / "case2_final_B_then_A.json").stat().st_size,
        "transient_json_bytes_case3": (PARAMS_DIR / "case3_final_joint_AB.json").stat().st_size,
        "stage_a_resistance_parameters_count": 64,
        "stage_a_resistance_raw_float64_bytes": 64 * 8,  # 512 bytes
        "stage_a_resistance_csv_bytes": r_data.path.stat().st_size,  # 771 bytes
        "combined_runtime_parameters_count": 24 + 64,  # 88 parameters
        "combined_runtime_raw_float64_bytes": (24 + 64) * 8,  # 704 bytes
        "combined_csv_bytes": (PARAMS_DIR / "case3_final_joint_AB.csv").stat().st_size + r_data.path.stat().st_size,
    }

    one_speed_comparison = {}
    if ONE_SPEED_SUMMARY_PATH.is_file():
        os_sum = json.loads(ONE_SPEED_SUMMARY_PATH.read_text(encoding="utf-8"))
        for key in ("case1_final_A_then_B", "case2_final_B_then_A", "case3_final_joint_AB"):
            os_ev = os_sum[key]["evaluation"]
            ts_ev = {
                "case1_final_A_then_B": eval_c1_fin,
                "case2_final_B_then_A": eval_c2_fin,
                "case3_final_joint_AB": eval_c3_fin,
            }[key]
            one_speed_comparison[key] = {
                "one_speed_c01a_rmse_c": os_ev["c01a_metrics"]["rmse_c"],
                "two_speed_c01a_rmse_c": ts_ev["c01a_metrics"]["rmse_c"],
                "c01a_rmse_reduction_factor": os_ev["c01a_metrics"]["rmse_c"] / ts_ev["c01a_metrics"]["rmse_c"],
                "one_speed_c01b_rmse_c": os_ev["c01b_metrics"]["rmse_c"],
                "two_speed_c01b_rmse_c": ts_ev["c01b_metrics"]["rmse_c"],
                "c01b_rmse_reduction_factor": os_ev["c01b_metrics"]["rmse_c"] / ts_ev["c01b_metrics"]["rmse_c"],
                "one_speed_combined_rmse_c": os_ev["combined_rmse_c"],
                "two_speed_combined_rmse_c": ts_ev["combined_rmse_c"],
                "combined_rmse_reduction_factor": os_ev["combined_rmse_c"] / ts_ev["combined_rmse_c"],
                "one_speed_c01a_max_err_c": os_ev["c01a_metrics"]["max_error_c"],
                "two_speed_c01a_max_err_c": ts_ev["c01a_metrics"]["max_error_c"],
                "one_speed_c01b_max_err_c": os_ev["c01b_metrics"]["max_error_c"],
                "two_speed_c01b_max_err_c": ts_ev["c01b_metrics"]["max_error_c"],
            }

    summary = {
        "core_names": list(r_data.core_names),
        "storage_metrics": storage_metrics,
        "one_speed_vs_two_speed_training_comparison": one_speed_comparison,
        "case1_step1_intermediate_A": {
            "beta": model_c1_s1.beta.tolist(),
            "tau_fast_seconds": model_c1_s1.tau_fast_seconds.tolist(),
            "tau_slow_seconds": model_c1_s1.tau_slow_seconds.tolist(),
            "alpha_fast": model_c1_s1.alpha_fast.tolist(),
            "alpha_slow": model_c1_s1.alpha_slow.tolist(),
            "optimization": opt_c1_s1,
            "evaluation": eval_c1_s1,
        },
        "case1_final_A_then_B": {
            "beta": model_c1_fin.beta.tolist(),
            "tau_fast_seconds": model_c1_fin.tau_fast_seconds.tolist(),
            "tau_slow_seconds": model_c1_fin.tau_slow_seconds.tolist(),
            "alpha_fast": model_c1_fin.alpha_fast.tolist(),
            "alpha_slow": model_c1_fin.alpha_slow.tolist(),
            "step1_optimization": opt_c1_s1,
            "step2_optimization": opt_c1_s2,
            "total_calibration_time_ms": c1_total_cal_ms,
            "evaluation": eval_c1_fin,
            "inference_benchmark": bench_c1,
        },
        "case2_step1_intermediate_B": {
            "beta": model_c2_s1.beta.tolist(),
            "tau_fast_seconds": model_c2_s1.tau_fast_seconds.tolist(),
            "tau_slow_seconds": model_c2_s1.tau_slow_seconds.tolist(),
            "alpha_fast": model_c2_s1.alpha_fast.tolist(),
            "alpha_slow": model_c2_s1.alpha_slow.tolist(),
            "optimization": opt_c2_s1,
            "evaluation": eval_c2_s1,
        },
        "case2_final_B_then_A": {
            "beta": model_c2_fin.beta.tolist(),
            "tau_fast_seconds": model_c2_fin.tau_fast_seconds.tolist(),
            "tau_slow_seconds": model_c2_fin.tau_slow_seconds.tolist(),
            "alpha_fast": model_c2_fin.alpha_fast.tolist(),
            "alpha_slow": model_c2_fin.alpha_slow.tolist(),
            "step1_optimization": opt_c2_s1,
            "step2_optimization": opt_c2_s2,
            "total_calibration_time_ms": c2_total_cal_ms,
            "evaluation": eval_c2_fin,
            "inference_benchmark": bench_c2,
        },
        "case3_final_joint_AB": {
            "beta": model_c3_fin.beta.tolist(),
            "tau_fast_seconds": model_c3_fin.tau_fast_seconds.tolist(),
            "tau_slow_seconds": model_c3_fin.tau_slow_seconds.tolist(),
            "alpha_fast": model_c3_fin.alpha_fast.tolist(),
            "alpha_slow": model_c3_fin.alpha_slow.tolist(),
            "optimization": opt_c3,
            "total_calibration_time_ms": t_c3,
            "evaluation": eval_c3_fin,
            "inference_benchmark": bench_c3,
        },
    }

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "two_speed_calibration_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    _write_summary_csv(summary, REPORTS_DIR / "two_speed_calibration_summary.csv")
    return summary


def _write_summary_csv(summary: Dict[str, object], csv_path: Path) -> None:
    """Write a tabular CSV comparing all 3 final models and 2 intermediate steps."""
    core_names: List[str] = summary["core_names"]
    cases = [
        (
            "Case1_Step1_Fit_A_Intermediate",
            summary["case1_step1_intermediate_A"],
            summary["case1_step1_intermediate_A"]["optimization"]["calibration_time_ms"],
        ),
        (
            "Case1_Final_A_then_B",
            summary["case1_final_A_then_B"],
            summary["case1_final_A_then_B"]["total_calibration_time_ms"],
        ),
        (
            "Case2_Step1_Fit_B_Intermediate",
            summary["case2_step1_intermediate_B"],
            summary["case2_step1_intermediate_B"]["optimization"]["calibration_time_ms"],
        ),
        (
            "Case2_Final_B_then_A",
            summary["case2_final_B_then_A"],
            summary["case2_final_B_then_A"]["total_calibration_time_ms"],
        ),
        (
            "Case3_Final_Joint_AB",
            summary["case3_final_joint_AB"],
            summary["case3_final_joint_AB"]["total_calibration_time_ms"],
        ),
    ]

    headers = (
        ["case_id", "calibration_time_ms", "inference_200steps_median_us"]
        + ["c01a_mse_c2", "c01a_rmse_c", "c01a_mae_c", "c01a_max_err_c"]
        + ["c01b_mse_c2", "c01b_rmse_c", "c01b_mae_c", "c01b_max_err_c"]
        + ["combined_loss_c2", "combined_rmse_c"]
        + [f"{c}_beta" for c in core_names]
        + [f"{c}_tau_fast_s" for c in core_names]
        + [f"{c}_tau_slow_s" for c in core_names]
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
                + [f"{b:.8f}" for b in data["beta"]]
                + [f"{tf:.8f}" for tf in data["tau_fast_seconds"]]
                + [f"{ts:.8f}" for ts in data["tau_slow_seconds"]]
            )
            writer.writerow(row)


if __name__ == "__main__":
    summary = run_all_calibrations()
    print("Two-Speed calibration completed successfully.")
    for k in (
        "case1_step1_intermediate_A",
        "case1_final_A_then_B",
        "case2_step1_intermediate_B",
        "case2_final_B_then_A",
        "case3_final_joint_AB",
    ):
        ev = summary[k]["evaluation"]
        ma = ev["c01a_metrics"]
        mb = ev["c01b_metrics"]
        print(
            f"{k:<28} | C-01A RMSE={ma['rmse_c']:.4f}°C (MAE={ma['mae_c']:.4f}°C, Max={ma['max_error_c']:.4f}°C) | "
            f"C-01B RMSE={mb['rmse_c']:.4f}°C (MAE={mb['mae_c']:.4f}°C, Max={mb['max_error_c']:.4f}°C) | "
            f"Comb RMSE={ev['combined_rmse_c']:.4f}°C"
        )
