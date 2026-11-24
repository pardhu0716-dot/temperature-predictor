#!/usr/bin/env python3
"""
Two-Speed Discrete-Time Transient Temperature Predictor (Stage C Step 5A).

Mathematical Formulation (8 active cores, step dt = 0.01 s):
    D[k]           = R @ P[k]
    Fast_target[k] = beta * D[k]
    Slow_target[k] = (1 - beta) * D[k]

    F[k+1] = F[k] + alpha_fast * (Fast_target[k] - F[k])
    S[k+1] = S[k] + alpha_slow * (Slow_target[k] - S[k])
    T[k+1] = 45.0 + F[k+1] + S[k+1]

where for each core i in {0..7}:
    - F_i[0] = 0.0 °C, S_i[0] = 0.0 °C  (so T_i[0] = 45.0 °C)
    - 0 < beta_i < 1
    - 0 < tau_fast_i < tau_slow_i
    - alpha_fast_i = 1 - exp(-dt / tau_fast_i)
    - alpha_slow_i = 1 - exp(-dt / tau_slow_i)

Smooth Bijective Unconstrained Parameter Transformation (per core i):
    u_i in R  ->  beta_i       = 1 / (1 + exp(-u_i))               in (0, 1)
    v_i in R  ->  tau_fast_i   = exp(v_i)                          > 0
    w_i in R  ->  delta_tau_i  = exp(w_i)                          > 0
                  tau_slow_i   = tau_fast_i + delta_tau_i          > tau_fast_i
"""

import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from data_loader import (
    AMBIENT_TEMP_C,
    DEFAULT_DT_SECONDS,
    EXPECTED_CORE_NAMES,
    KELVIN_OFFSET,
)


def tau_to_alpha(tau_seconds: np.ndarray, dt_seconds: float = DEFAULT_DT_SECONDS) -> np.ndarray:
    """Convert positive time constants tau (s) to discrete response factors alpha = 1 - exp(-dt/tau)."""
    tau = np.asarray(tau_seconds, dtype=np.float64)
    if np.any(tau <= 0.0) or not np.all(np.isfinite(tau)):
        raise ValueError(f"All tau values must be finite and strictly positive, got {tau}")
    return -np.expm1(-dt_seconds / tau)


def alpha_to_tau(alpha: np.ndarray, dt_seconds: float = DEFAULT_DT_SECONDS) -> np.ndarray:
    """Convert discrete response factors alpha in (0, 1) to time constants tau = -dt / ln(1 - alpha)."""
    a = np.asarray(alpha, dtype=np.float64)
    if np.any(a <= 0.0) or np.any(a >= 1.0) or not np.all(np.isfinite(a)):
        raise ValueError(f"All alpha values must lie strictly in (0, 1), got {a}")
    return -dt_seconds / np.log1p(-a)


def physical_to_unconstrained(
    beta: np.ndarray,
    tau_fast_s: np.ndarray,
    tau_slow_s: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Map constrained physical parameters (beta, tau_fast, tau_slow) to unconstrained (u, v, w):
        u = ln(beta / (1 - beta))
        v = ln(tau_fast)
        w = ln(tau_slow - tau_fast)
    """
    b = np.asarray(beta, dtype=np.float64)
    tf = np.asarray(tau_fast_s, dtype=np.float64)
    ts = np.asarray(tau_slow_s, dtype=np.float64)
    validate_physical_parameters(b, tf, ts)
    u = np.log(b / (1.0 - b))
    v = np.log(tf)
    w = np.log(ts - tf)
    return u, v, w


def unconstrained_to_physical(
    u: np.ndarray,
    v: np.ndarray,
    w: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Map unconstrained parameters (u, v, w) to guaranteed valid physical parameters:
        beta     = 1 / (1 + exp(-u))     in (0, 1)
        tau_fast = exp(v)                > 0
        tau_slow = exp(v) + exp(w)       > tau_fast
    """
    u_arr = np.asarray(u, dtype=np.float64)
    v_arr = np.asarray(v, dtype=np.float64)
    w_arr = np.asarray(w, dtype=np.float64)
    beta = 1.0 / (1.0 + np.exp(-u_arr))
    tau_fast = np.exp(v_arr)
    delta_tau = np.exp(w_arr)
    tau_slow = tau_fast + delta_tau
    return beta, tau_fast, tau_slow


def validate_physical_parameters(
    beta: np.ndarray,
    tau_fast_seconds: np.ndarray,
    tau_slow_seconds: np.ndarray,
) -> None:
    """Enforce strict physical constraints: 0 < beta < 1 and 0 < tau_fast < tau_slow."""
    b = np.asarray(beta, dtype=np.float64)
    tf = np.asarray(tau_fast_seconds, dtype=np.float64)
    ts = np.asarray(tau_slow_seconds, dtype=np.float64)

    if not (np.all(np.isfinite(b)) and np.all(np.isfinite(tf)) and np.all(np.isfinite(ts))):
        raise ValueError("All parameters (beta, tau_fast, tau_slow) must be finite.")
    if np.any(b <= 0.0) or np.any(b >= 1.0):
        raise ValueError(f"Constraint violation: 0 < beta_i < 1 required, got {b}")
    if np.any(tf <= 0.0):
        raise ValueError(f"Constraint violation: tau_fast_i > 0 required, got {tf}")
    if np.any(ts <= tf):
        raise ValueError(
            f"Constraint violation: tau_fast_i < tau_slow_i required, got tau_fast={tf}, tau_slow={ts}"
        )


@dataclass(frozen=True)
class TwoSpeedModel:
    """
    Lightweight 8-core two-speed (dual-RC) transient temperature predictor.
    Total transient parameters: 24 (8 beta + 8 tau_fast + 8 tau_slow).
    """

    core_names: Tuple[str, ...]
    r_matrix: np.ndarray           # shape (8, 8), fixed Stage A resistance matrix (°C/W)
    beta: np.ndarray               # shape (8,), fast fraction in (0, 1)
    tau_fast_seconds: np.ndarray   # shape (8,), fast time constant > 0 (s)
    tau_slow_seconds: np.ndarray   # shape (8,), slow time constant > tau_fast (s)
    alpha_fast: np.ndarray         # shape (8,), 1 - exp(-dt / tau_fast)
    alpha_slow: np.ndarray         # shape (8,), 1 - exp(-dt / tau_slow)
    dt_seconds: float = DEFAULT_DT_SECONDS
    ambient_temp_c: float = AMBIENT_TEMP_C

    @classmethod
    def from_physical_params(
        cls,
        r_matrix: np.ndarray,
        beta: np.ndarray,
        tau_fast_seconds: np.ndarray,
        tau_slow_seconds: np.ndarray,
        core_names: Tuple[str, ...] = EXPECTED_CORE_NAMES,
        dt_seconds: float = DEFAULT_DT_SECONDS,
        ambient_temp_c: float = AMBIENT_TEMP_C,
    ) -> "TwoSpeedModel":
        r_arr = np.asarray(r_matrix, dtype=np.float64)
        b_arr = np.asarray(beta, dtype=np.float64)
        tf_arr = np.asarray(tau_fast_seconds, dtype=np.float64)
        ts_arr = np.asarray(tau_slow_seconds, dtype=np.float64)
        n_cores = len(core_names)

        if r_arr.shape != (n_cores, n_cores):
            raise ValueError(f"Invalid R matrix shape {r_arr.shape}, expected {(n_cores, n_cores)}")
        if b_arr.shape != (n_cores,) or tf_arr.shape != (n_cores,) or ts_arr.shape != (n_cores,):
            raise ValueError("beta, tau_fast_seconds, and tau_slow_seconds must have shape (8,)")

        validate_physical_parameters(b_arr, tf_arr, ts_arr)
        af_arr = tau_to_alpha(tf_arr, dt_seconds=dt_seconds)
        as_arr = tau_to_alpha(ts_arr, dt_seconds=dt_seconds)

        return cls(
            core_names=tuple(core_names),
            r_matrix=r_arr,
            beta=b_arr,
            tau_fast_seconds=tf_arr,
            tau_slow_seconds=ts_arr,
            alpha_fast=af_arr,
            alpha_slow=as_arr,
            dt_seconds=float(dt_seconds),
            ambient_temp_c=float(ambient_temp_c),
        )

    def steady_state_rise_c(self, power_seq_w: np.ndarray) -> np.ndarray:
        """Compute steady-state temperature rise D[k] = R @ P[k] (shape (N, 8) or (8,))."""
        return power_seq_w @ self.r_matrix.T

    def predict_sequence_with_states_c(
        self,
        power_seq_w: np.ndarray,
        init_fast_c: float = 0.0,
        init_slow_c: float = 0.0,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Recursively predict core temperatures T[1..N] (shape (N, 8), in Celsius)
        and return (T_pred_c, F_state_c, S_state_c) over all N time steps starting
        from F[0] = init_fast_c (default 0.0) and S[0] = init_slow_c (default 0.0).
        """
        d_seq = power_seq_w @ self.r_matrix.T
        return simulate_two_speed_from_d_with_states(
            d_seq=d_seq,
            beta=self.beta,
            alpha_fast=self.alpha_fast,
            alpha_slow=self.alpha_slow,
            ambient_temp_c=self.ambient_temp_c,
            init_fast_c=init_fast_c,
            init_slow_c=init_slow_c,
        )

    def predict_sequence_c(
        self,
        power_seq_w: np.ndarray,
        init_fast_c: float = 0.0,
        init_slow_c: float = 0.0,
    ) -> np.ndarray:
        """
        Recursively predict core temperatures T[1..N] (shape (N, 8), in Celsius)
        over all N time steps starting from F[0] = 0, S[0] = 0 (T[0] = 45.0 °C).
        """
        d_seq = power_seq_w @ self.r_matrix.T
        return simulate_two_speed_from_d(
            d_seq=d_seq,
            beta=self.beta,
            alpha_fast=self.alpha_fast,
            alpha_slow=self.alpha_slow,
            ambient_temp_c=self.ambient_temp_c,
            init_fast_c=init_fast_c,
            init_slow_c=init_slow_c,
        )


def simulate_two_speed_from_d(
    d_seq: np.ndarray,
    beta: np.ndarray,
    alpha_fast: np.ndarray,
    alpha_slow: np.ndarray,
    ambient_temp_c: float = AMBIENT_TEMP_C,
    init_fast_c: float = 0.0,
    init_slow_c: float = 0.0,
) -> np.ndarray:
    """
    Fast inner simulation loop when steady-state rise D[k] = R @ P[k] is precomputed.
    """
    num_steps = d_seq.shape[0]
    shape_tail = d_seq.shape[1:]
    preds = np.empty_like(d_seq, dtype=np.float64)

    f_curr = np.full(shape_tail, float(init_fast_c), dtype=np.float64)
    s_curr = np.full(shape_tail, float(init_slow_c), dtype=np.float64)

    af_beta = alpha_fast * beta
    as_one_minus_beta = alpha_slow * (1.0 - beta)
    one_minus_af = 1.0 - alpha_fast
    one_minus_as = 1.0 - alpha_slow

    for k in range(num_steps):
        dk = d_seq[k]
        f_curr = one_minus_af * f_curr + af_beta * dk
        s_curr = one_minus_as * s_curr + as_one_minus_beta * dk
        preds[k] = ambient_temp_c + f_curr + s_curr

    return preds


def simulate_two_speed_from_d_with_states(
    d_seq: np.ndarray,
    beta: np.ndarray,
    alpha_fast: np.ndarray,
    alpha_slow: np.ndarray,
    ambient_temp_c: float = AMBIENT_TEMP_C,
    init_fast_c: float = 0.0,
    init_slow_c: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Simulate and return (T_pred_c, F_state_c, S_state_c) across all N steps.
    """
    num_steps, num_cores = d_seq.shape
    preds = np.empty((num_steps, num_cores), dtype=np.float64)
    f_states = np.empty((num_steps, num_cores), dtype=np.float64)
    s_states = np.empty((num_steps, num_cores), dtype=np.float64)

    f_curr = np.full(num_cores, float(init_fast_c), dtype=np.float64)
    s_curr = np.full(num_cores, float(init_slow_c), dtype=np.float64)

    for k in range(num_steps):
        fast_target = beta * d_seq[k]
        slow_target = (1.0 - beta) * d_seq[k]
        f_curr = f_curr + alpha_fast * (fast_target - f_curr)
        s_curr = s_curr + alpha_slow * (slow_target - s_curr)
        f_states[k] = f_curr
        s_states[k] = s_curr
        preds[k] = ambient_temp_c + f_curr + s_curr

    return preds, f_states, s_states


def compute_error_metrics(pred_c: np.ndarray, target_c: np.ndarray) -> Dict[str, object]:
    """
    Compute MSE (calibration loss), RMSE, MAE, Max Absolute Error overall and per core.
    """
    if pred_c.shape != target_c.shape:
        raise ValueError(f"Shape mismatch: pred {pred_c.shape} vs target {target_c.shape}")

    diff = pred_c - target_c
    abs_diff = np.abs(diff)
    sq_diff = diff * diff

    mse = float(np.mean(sq_diff))
    rmse = float(math.sqrt(mse))
    mae = float(np.mean(abs_diff))
    max_err = float(np.max(abs_diff))

    per_core_rmse = np.sqrt(np.mean(sq_diff, axis=0)).tolist()
    per_core_mae = np.mean(abs_diff, axis=0).tolist()
    per_core_max_err = np.max(abs_diff, axis=0).tolist()

    return {
        "mse_loss_c2": mse,
        "rmse_c": rmse,
        "mae_c": mae,
        "max_error_c": max_err,
        "per_core_rmse_c": per_core_rmse,
        "per_core_mae_c": per_core_mae,
        "per_core_max_error_c": per_core_max_err,
    }


def save_parameter_files(
    model: TwoSpeedModel,
    json_path: Path,
    csv_path: Path,
    metadata: Dict[str, object],
) -> None:
    """Save 24 fitted parameters to both JSON (with full provenance/metrics) and compact CSV."""
    json_path = Path(json_path)
    csv_path = Path(csv_path)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "model_type": "two_speed_discrete_transient_8core",
        "equation": (
            "D[k] = R @ P[k]; "
            "F[k+1] = F[k] + alpha_fast * (beta * D[k] - F[k]); "
            "S[k+1] = S[k] + alpha_slow * ((1 - beta) * D[k] - S[k]); "
            "T[k+1] = 45.0 + F[k+1] + S[k+1]"
        ),
        "constraints": "0 < beta_i < 1, 0 < tau_fast_i < tau_slow_i, F_i[0] = S_i[0] = 0.0",
        "transient_parameter_count": 24,
        "dt_seconds": model.dt_seconds,
        "ambient_temp_c": model.ambient_temp_c,
        "core_names": list(model.core_names),
        "beta": [float(x) for x in model.beta],
        "tau_fast_seconds": [float(x) for x in model.tau_fast_seconds],
        "tau_slow_seconds": [float(x) for x in model.tau_slow_seconds],
        "alpha_fast": [float(x) for x in model.alpha_fast],
        "alpha_slow": [float(x) for x in model.alpha_slow],
        "per_core_parameters": {
            name: {
                "beta": float(model.beta[i]),
                "one_minus_beta": float(1.0 - model.beta[i]),
                "tau_fast_seconds": float(model.tau_fast_seconds[i]),
                "tau_slow_seconds": float(model.tau_slow_seconds[i]),
                "alpha_fast": float(model.alpha_fast[i]),
                "alpha_slow": float(model.alpha_slow[i]),
            }
            for i, name in enumerate(model.core_names)
        },
        **metadata,
    }
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    with csv_path.open("w", encoding="utf-8", newline="\n") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow([
            "core_name",
            "beta",
            "tau_fast_seconds",
            "tau_slow_seconds",
            "alpha_fast",
            "alpha_slow",
        ])
        for i, name in enumerate(model.core_names):
            writer.writerow([
                name,
                f"{model.beta[i]:.10f}",
                f"{model.tau_fast_seconds[i]:.10f}",
                f"{model.tau_slow_seconds[i]:.10f}",
                f"{model.alpha_fast[i]:.10f}",
                f"{model.alpha_slow[i]:.10f}",
            ])


def load_model_from_json(json_path: Path, r_matrix: np.ndarray) -> TwoSpeedModel:
    """Load a saved TwoSpeedModel from a parameter JSON file and fixed Stage A R matrix."""
    data = json.loads(Path(json_path).read_text(encoding="utf-8"))
    core_names = tuple(data["core_names"])
    beta = np.array(data["beta"], dtype=np.float64)
    tau_fast_s = np.array(data["tau_fast_seconds"], dtype=np.float64)
    tau_slow_s = np.array(data["tau_slow_seconds"], dtype=np.float64)
    dt_seconds = float(data.get("dt_seconds", DEFAULT_DT_SECONDS))
    ambient_temp_c = float(data.get("ambient_temp_c", AMBIENT_TEMP_C))
    return TwoSpeedModel.from_physical_params(
        r_matrix=r_matrix,
        beta=beta,
        tau_fast_seconds=tau_fast_s,
        tau_slow_seconds=tau_slow_s,
        core_names=core_names,
        dt_seconds=dt_seconds,
        ambient_temp_c=ambient_temp_c,
    )


def save_predicted_traces(
    pred_c: np.ndarray,
    target_c: np.ndarray,
    core_names: Tuple[str, ...],
    dt_seconds: float,
    csv_path: Path,
    ttrace_kelvin_path: Path,
) -> None:
    """
    Save predicted temperature sequence as:
      1. Detailed CSV (step, time_s, predicted_C, hotspot_C, error_C for all 8 cores).
      2. HotSpot-compatible .ttrace file (in Kelvin, 8 core columns).
    """
    csv_path = Path(csv_path)
    ttrace_kelvin_path = Path(ttrace_kelvin_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    ttrace_kelvin_path.parent.mkdir(parents=True, exist_ok=True)

    num_steps, num_cores = pred_c.shape

    with csv_path.open("w", encoding="utf-8", newline="\n") as f:
        writer = csv.writer(f, lineterminator="\n")
        headers = (
            ["step", "time_s"]
            + [f"{c}_pred_C" for c in core_names]
            + [f"{c}_hotspot_C" for c in core_names]
            + [f"{c}_error_C" for c in core_names]
        )
        writer.writerow(headers)
        for k in range(num_steps):
            t_s = (k + 1) * dt_seconds
            row = (
                [k + 1, f"{t_s:.2f}"]
                + [f"{pred_c[k, i]:.4f}" for i in range(num_cores)]
                + [f"{target_c[k, i]:.2f}" for i in range(num_cores)]
                + [f"{(pred_c[k, i] - target_c[k, i]):.4f}" for i in range(num_cores)]
            )
            writer.writerow(row)

    pred_k = pred_c + KELVIN_OFFSET
    with ttrace_kelvin_path.open("w", encoding="utf-8", newline="\n") as f:
        f.write("\t".join(core_names) + "\n")
        for k in range(num_steps):
            f.write("\t".join(f"{pred_k[k, i]:.2f}" for i in range(num_cores)) + "\n")
