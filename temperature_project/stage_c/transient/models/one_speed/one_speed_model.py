#!/usr/bin/env python3
"""
One-Speed Discrete-Time Transient Temperature Predictor (Stage C Step 3).

Model Equation (8 active cores, step dt = 0.01 s):
    T_ss(P[k]) = T_ambient_C + R @ P[k]
    T[k+1]     = T[k] + alpha * (T_ss(P[k]) - T[k])

where:
    - T[0] = 45.0 °C for all 8 cores (independent initial state per sequence)
    - T[k+1] is the predicted temperature vector (°C) at the end of step k
      (t = (k + 1) * dt, for k = 0..199, matching HotSpot .ttrace row k+1)
    - R is the fixed 8x8 Stage A thermal resistance matrix (K/W or °C/W)
    - tau[i] > 0 is the fitted thermal time constant (seconds) for core i
    - alpha[i] = 1 - exp(-dt / tau[i]) is the discrete-time response factor in (0, 1)
"""

import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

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


@dataclass(frozen=True)
class OneSpeedModel:
    """
    Lightweight 8-core one-speed transient temperature predictor.
    """

    core_names: Tuple[str, ...]
    r_matrix: np.ndarray       # shape (8, 8), fixed Stage A resistance matrix (°C/W)
    tau_seconds: np.ndarray    # shape (8,), fitted positive time constants (s)
    alpha: np.ndarray          # shape (8,), discrete response factors 1 - exp(-dt/tau)
    dt_seconds: float = DEFAULT_DT_SECONDS
    ambient_temp_c: float = AMBIENT_TEMP_C

    @classmethod
    def from_tau(
        cls,
        r_matrix: np.ndarray,
        tau_seconds: np.ndarray,
        core_names: Tuple[str, ...] = EXPECTED_CORE_NAMES,
        dt_seconds: float = DEFAULT_DT_SECONDS,
        ambient_temp_c: float = AMBIENT_TEMP_C,
    ) -> "OneSpeedModel":
        r_arr = np.asarray(r_matrix, dtype=np.float64)
        tau_arr = np.asarray(tau_seconds, dtype=np.float64)
        if r_arr.shape != (len(core_names), len(core_names)):
            raise ValueError(f"Invalid R matrix shape {r_arr.shape}")
        if tau_arr.shape != (len(core_names),):
            raise ValueError(f"Invalid tau shape {tau_arr.shape}")
        alpha_arr = tau_to_alpha(tau_arr, dt_seconds=dt_seconds)
        return cls(
            core_names=tuple(core_names),
            r_matrix=r_arr,
            tau_seconds=tau_arr,
            alpha=alpha_arr,
            dt_seconds=float(dt_seconds),
            ambient_temp_c=float(ambient_temp_c),
        )

    def steady_state_temperatures_c(self, power_seq_w: np.ndarray) -> np.ndarray:
        """
        Compute steady-state target temperatures T_ss(P[k]) = ambient_temp_c + P[k] @ R^T
        for a sequence of power vectors of shape (N, 8) or a single vector of shape (8,).
        """
        return self.ambient_temp_c + (power_seq_w @ self.r_matrix.T)

    def predict_sequence_c(
        self,
        power_seq_w: np.ndarray,
        init_temp_c: float = AMBIENT_TEMP_C,
    ) -> np.ndarray:
        """
        Recursively predict core temperatures T[1..N] (shape (N, 8), in Celsius)
        over all N time steps starting from T[0] = init_temp_c.

        Row k of the returned array corresponds to T[k+1] at the end of step k
        (t = (k + 1) * dt), matching HotSpot .ttrace row k+1.
        """
        t_ss_seq = self.ambient_temp_c + (power_seq_w @ self.r_matrix.T)
        num_steps, num_cores = t_ss_seq.shape
        preds = np.empty((num_steps, num_cores), dtype=np.float64)

        if np.ndim(init_temp_c) == 0:
            t_curr = np.full(num_cores, float(init_temp_c), dtype=np.float64)
        else:
            t_curr = np.array(init_temp_c, dtype=np.float64, copy=True)

        alpha = self.alpha
        one_minus_alpha = 1.0 - alpha

        for k in range(num_steps):
            t_curr = one_minus_alpha * t_curr + alpha * t_ss_seq[k]
            preds[k] = t_curr

        return preds


def simulate_from_precomputed_tss(
    t_ss_seq: np.ndarray,
    alpha: np.ndarray,
    init_temp_c: float = AMBIENT_TEMP_C,
) -> np.ndarray:
    """
    Fast inner simulation loop when T_ss(P[k]) = 45 + R @ P[k] is already precomputed.
    Used during optimization and benchmarking.
    """
    num_steps, num_cores = t_ss_seq.shape
    preds = np.empty((num_steps, num_cores), dtype=np.float64)
    t_curr = np.full(num_cores, float(init_temp_c), dtype=np.float64)
    one_minus_alpha = 1.0 - alpha

    for k in range(num_steps):
        t_curr = one_minus_alpha * t_curr + alpha * t_ss_seq[k]
        preds[k] = t_curr

    return preds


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
    model: OneSpeedModel,
    json_path: Path,
    csv_path: Path,
    metadata: Dict[str, object],
) -> None:
    """Save fitted parameters to both JSON (with full provenance/metrics) and compact CSV."""
    json_path = Path(json_path)
    csv_path = Path(csv_path)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "model_type": "one_speed_discrete_transient_8core",
        "equation": "T[k+1] = T[k] + alpha * (T_ss(P[k]) - T[k]), where T_ss(P[k]) = 45.0 + R @ P[k]",
        "dt_seconds": model.dt_seconds,
        "ambient_temp_c": model.ambient_temp_c,
        "core_names": list(model.core_names),
        "tau_seconds": [float(x) for x in model.tau_seconds],
        "alpha": [float(x) for x in model.alpha],
        "per_core_parameters": {
            name: {
                "tau_seconds": float(model.tau_seconds[i]),
                "alpha": float(model.alpha[i]),
            }
            for i, name in enumerate(model.core_names)
        },
        **metadata,
    }
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    with csv_path.open("w", encoding="utf-8", newline="\n") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["core_name", "tau_seconds", "alpha"])
        for i, name in enumerate(model.core_names):
            writer.writerow([name, f"{model.tau_seconds[i]:.10f}", f"{model.alpha[i]:.10f}"])


def load_model_from_json(json_path: Path, r_matrix: np.ndarray) -> OneSpeedModel:
    """Load a saved OneSpeedModel from a parameter JSON file and fixed Stage A R matrix."""
    data = json.loads(Path(json_path).read_text(encoding="utf-8"))
    core_names = tuple(data["core_names"])
    tau_seconds = np.array(data["tau_seconds"], dtype=np.float64)
    dt_seconds = float(data.get("dt_seconds", DEFAULT_DT_SECONDS))
    ambient_temp_c = float(data.get("ambient_temp_c", AMBIENT_TEMP_C))
    return OneSpeedModel.from_tau(
        r_matrix=r_matrix,
        tau_seconds=tau_seconds,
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
