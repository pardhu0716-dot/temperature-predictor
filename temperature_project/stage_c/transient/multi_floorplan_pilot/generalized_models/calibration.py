#!/usr/bin/env python3
"""
Generalized Variable-N Calibration Module for Stage C Step 7.

Implements exact analytical-gradient L-BFGS-B calibration for arbitrary core count N:
  - One-Speed (N parameters): log(tau_i) space, positive tau_i in [1e-4, 1e4] s.
  - Two-Speed (3N parameters): unconstrained (u_i, v_i, w_i) space per core with
    deterministic multi-start grid, guaranteeing 0 < beta_i < 1 and 0 < tau_fast_i < tau_slow_i.
  - Primary strategy: Joint A + B calibration (minimizing mean MSE across workloads A and B,
    each starting independently from 45.0 °C).
"""

import math
import time
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize

from floorplan_metadata import AMBIENT_TEMP_C, DEFAULT_DT_SECONDS
from transient_models import (
    GeneralizedOneSpeedModel,
    GeneralizedTwoSpeedModel,
    physical_to_unconstrained,
    tau_to_alpha,
    unconstrained_to_physical,
    validate_two_speed_constraints,
)

TAU_BOUNDS_ONE_SPEED: Tuple[float, float] = (1e-4, 1e4)
LOG_TAU_BOUNDS_ONE_SPEED: Tuple[float, float] = (
    math.log(TAU_BOUNDS_ONE_SPEED[0]),
    math.log(TAU_BOUNDS_ONE_SPEED[1]),
)
ONE_SPEED_INIT_TAU_S: float = 5.0

U_BOUNDS = (-9.21024036697585, 9.21024036697585)  # beta in [1e-4, 1 - 1e-4]
V_BOUNDS = (math.log(1e-4), math.log(100.0))       # tau_fast in [1e-4, 100] s
W_BOUNDS = (math.log(1e-4), math.log(5000.0))      # delta_tau in [1e-4, 5000] s
PER_CORE_UVW_BOUNDS = [U_BOUNDS, V_BOUNDS, W_BOUNDS]

DETERMINISTIC_MULTISTART_CANDIDATES: List[Tuple[float, float, float]] = [
    (0.15, 0.02, 100.0),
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


def one_speed_loss_and_grad_log_tau(
    log_tau: np.ndarray,
    t_ss_seq: np.ndarray,
    target_c: np.ndarray,
    dt_seconds: float = DEFAULT_DT_SECONDS,
    init_temp_c: float = AMBIENT_TEMP_C,
) -> Tuple[float, np.ndarray]:
    """Exact MSE and analytical gradient dL / d(log_tau) for arbitrary N cores."""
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
    dalpha_dlog_tau = -(dt_seconds / tau) * one_minus_alpha
    grad = dl_dalpha * dalpha_dlog_tau
    return loss, grad


def calibrate_one_speed_joint(
    r_matrix: np.ndarray,
    core_names: Tuple[str, ...],
    power_sequences: Sequence[np.ndarray],
    target_sequences_c: Sequence[np.ndarray],
    dt_seconds: float = DEFAULT_DT_SECONDS,
    ambient_temp_c: float = AMBIENT_TEMP_C,
    init_tau_seconds: Optional[np.ndarray] = None,
) -> Tuple[GeneralizedOneSpeedModel, Dict[str, object]]:
    """
    Calibrate variable-N one-speed model jointly over one or more independent sequences
    (e.g., [Workload A, Workload B]) using L-BFGS-B with exact analytical gradients.
    """
    n_cores = len(core_names)
    if len(power_sequences) != len(target_sequences_c) or len(power_sequences) == 0:
        raise ValueError("power_sequences and target_sequences_c must be non-empty and equal length.")

    tss_list = [ambient_temp_c + (np.asarray(p, dtype=np.float64) @ r_matrix.T) for p in power_sequences]
    tgt_list = [np.asarray(t, dtype=np.float64) for t in target_sequences_c]

    if init_tau_seconds is None:
        x0 = np.full(n_cores, math.log(ONE_SPEED_INIT_TAU_S), dtype=np.float64)
    else:
        x0 = np.log(np.asarray(init_tau_seconds, dtype=np.float64))

    bounds = [LOG_TAU_BOUNDS_ONE_SPEED] * n_cores
    m = float(len(tss_list))

    def obj(log_tau: np.ndarray) -> Tuple[float, np.ndarray]:
        tot_loss = 0.0
        tot_grad = np.zeros(n_cores, dtype=np.float64)
        for tss, tgt in zip(tss_list, tgt_list):
            l_val, g_val = one_speed_loss_and_grad_log_tau(
                log_tau, tss, tgt, dt_seconds=dt_seconds, init_temp_c=ambient_temp_c
            )
            tot_loss += l_val / m
            tot_grad += g_val / m
        return tot_loss, tot_grad

    t0 = time.perf_counter_ns()
    res = minimize(
        obj,
        x0=x0,
        jac=True,
        method=OPTIMIZER_METHOD,
        bounds=bounds,
        options=OPTIMIZER_OPTIONS,
    )
    elapsed_ms = (time.perf_counter_ns() - t0) / 1e6

    fitted_tau = np.exp(res.x)
    model = GeneralizedOneSpeedModel.from_tau(
        r_matrix=r_matrix,
        tau_seconds=fitted_tau,
        core_names=core_names,
        dt_seconds=dt_seconds,
        ambient_temp_c=ambient_temp_c,
    )
    info = {
        "optimizer": OPTIMIZER_METHOD,
        "success": bool(res.success),
        "status": int(res.status),
        "nit": int(res.nit),
        "nfev": int(res.nfev),
        "final_objective_mse": float(res.fun),
        "max_grad_abs": float(np.max(np.abs(res.jac))),
        "calibration_time_ms": float(elapsed_ms),
    }
    return model, info


def single_core_two_speed_loss_and_grad_uvw(
    uvw: np.ndarray,
    d_core: np.ndarray,
    target_rise_core: np.ndarray,
    dt_seconds: float = DEFAULT_DT_SECONDS,
) -> Tuple[float, np.ndarray]:
    """Exact per-core MSE and analytical gradient dL / d[u, v, w]."""
    u, v, w = float(uvw[0]), float(uvw[1]), float(uvw[2])
    beta = 1.0 / (1.0 + math.exp(-u))
    tau_fast = math.exp(v)
    delta_tau = math.exp(w)
    tau_slow = tau_fast + delta_tau

    af = -math.expm1(-dt_seconds / tau_fast)
    aslow = -math.expm1(-dt_seconds / tau_slow)
    om_af = 1.0 - af
    om_as = 1.0 - aslow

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

    dbeta_du = beta * one_minus_beta
    daf_dtauf = -(dt_seconds / (tau_fast * tau_fast)) * om_af
    das_dtaus = -(dt_seconds / (tau_slow * tau_slow)) * om_as

    dl_du = dl_dbeta * dbeta_du
    dl_dv = (dl_daf * daf_dtauf + dl_das * das_dtaus) * tau_fast
    dl_dw = (dl_das * das_dtaus) * delta_tau

    return loss, np.array([dl_du, dl_dv, dl_dw], dtype=np.float64)


def calibrate_two_speed_joint(
    r_matrix: np.ndarray,
    core_names: Tuple[str, ...],
    power_sequences: Sequence[np.ndarray],
    target_sequences_c: Sequence[np.ndarray],
    dt_seconds: float = DEFAULT_DT_SECONDS,
    ambient_temp_c: float = AMBIENT_TEMP_C,
) -> Tuple[GeneralizedTwoSpeedModel, Dict[str, object]]:
    """
    Calibrate variable-N two-speed model (3N parameters) jointly over one or more
    independent sequences using per-core multi-start L-BFGS-B in (u, v, w) space.
    """
    n_cores = len(core_names)
    if len(power_sequences) != len(target_sequences_c) or len(power_sequences) == 0:
        raise ValueError("power_sequences and target_sequences_c must be non-empty and equal length.")

    d_list = [np.asarray(p, dtype=np.float64) @ r_matrix.T for p in power_sequences]
    rise_list = [np.asarray(t, dtype=np.float64) - ambient_temp_c for t in target_sequences_c]
    m = float(len(d_list))

    beta_out = np.zeros(n_cores, dtype=np.float64)
    tf_out = np.zeros(n_cores, dtype=np.float64)
    ts_out = np.zeros(n_cores, dtype=np.float64)
    per_core_info: List[Dict[str, object]] = []

    t0 = time.perf_counter_ns()
    for i in range(n_cores):
        def core_obj(uvw: np.ndarray, idx: int = i) -> Tuple[float, np.ndarray]:
            tot_l = 0.0
            tot_g = np.zeros(3, dtype=np.float64)
            for d_seq, r_seq in zip(d_list, rise_list):
                li, gi = single_core_two_speed_loss_and_grad_uvw(
                    uvw, d_seq[:, idx], r_seq[:, idx], dt_seconds=dt_seconds
                )
                tot_l += li / m
                tot_g += gi / m
            return tot_l, tot_g

        best_res = None
        for cand_b, cand_tf, cand_ts in DETERMINISTIC_MULTISTART_CANDIDATES:
            u0, v0, w0 = physical_to_unconstrained(
                np.array([cand_b]), np.array([cand_tf]), np.array([cand_ts])
            )
            res = minimize(
                core_obj,
                x0=np.array([u0[0], v0[0], w0[0]], dtype=np.float64),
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

        b_i, tf_i, ts_i = unconstrained_to_physical(
            best_res.x[0:1], best_res.x[1:2], best_res.x[2:3]
        )
        beta_out[i] = float(b_i[0])
        tf_out[i] = float(tf_i[0])
        ts_out[i] = float(ts_i[0])
        per_core_info.append(
            {
                "core_name": core_names[i],
                "success": bool(best_res.success),
                "status": int(best_res.status),
                "nit": int(best_res.nit),
                "nfev": int(best_res.nfev),
                "mse_c2": float(best_res.fun),
                "max_grad_abs": float(np.max(np.abs(best_res.jac))),
            }
        )

    elapsed_ms = (time.perf_counter_ns() - t0) / 1e6
    validate_two_speed_constraints(beta_out, tf_out, ts_out, n_cores)

    model = GeneralizedTwoSpeedModel.from_physical_params(
        r_matrix=r_matrix,
        beta=beta_out,
        tau_fast_seconds=tf_out,
        tau_slow_seconds=ts_out,
        core_names=core_names,
        dt_seconds=dt_seconds,
        ambient_temp_c=ambient_temp_c,
    )
    info = {
        "optimizer": OPTIMIZER_METHOD,
        "all_cores_success": all(c["success"] for c in per_core_info),
        "mean_mse_c2": float(np.mean([c["mse_c2"] for c in per_core_info])),
        "calibration_time_ms": float(elapsed_ms),
        "per_core": per_core_info,
    }
    return model, info
