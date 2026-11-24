#!/usr/bin/env python3
"""
Unseen Transient Evaluation & Plotting Suite for Pilot C-01C (Stage C Step 4).

Evaluates the three frozen one-speed parameter sets (without any recalibration):
  - Case 1: parameters/case1_final_A_then_B.json
  - Case 2: parameters/case2_final_B_then_A.json
  - Case 3: parameters/case3_final_joint_AB.json

Strict Target Isolation:
  1. Predictions are computed FIRST using ONLY the C-01C input power trace
     (c01c_unseen.ptrace), initial temperature 45.0 °C, the fixed Stage A resistance
     matrix R, and the frozen parameter files.
  2. Ground-truth HotSpot temperatures (c01c_unseen.ttrace) are loaded ONLY AFTER
     all three prediction arrays have been computed and frozen, strictly for metric
     calculation and visualization.
"""

import csv
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from calibrate_one_speed import PARAMS_DIR, PREDS_DIR, REPORTS_DIR, benchmark_inference_200_steps
from data_loader import (
    AMBIENT_TEMP_C,
    DEFAULT_DT_SECONDS,
    EXPECTED_CORE_NAMES,
    EXPECTED_NUM_STEPS,
    KELVIN_OFFSET,
    PROJECT_ROOT,
    compute_sha256,
    load_resistance_matrix,
    load_transient_sequence,
)
from generate_c01c_trace import C01C_DIR, C01C_PTRACE_PATH, C01C_SCHEDULE_JSON_PATH, CORE_SCHEDULES
from one_speed_model import (
    OneSpeedModel,
    compute_error_metrics,
    load_model_from_json,
    save_predicted_traces,
)
from predict_one_speed import load_ptrace_active_cores

C01C_TTRACE_PATH = C01C_DIR / "c01c_unseen.ttrace"
C01C_STEADY_PATH = C01C_DIR / "c01c_time_averaged.steady"
C01C_REPORTS_DIR = REPORTS_DIR / "c01c_unseen"

# Expected SHA-256 hashes of the frozen Step 3 parameter files to guarantee zero modification
FROZEN_PARAM_FILES: Dict[str, Path] = {
    "Case1_A_then_B": PARAMS_DIR / "case1_final_A_then_B.json",
    "Case2_B_then_A": PARAMS_DIR / "case2_final_B_then_A.json",
    "Case3_Joint_AB": PARAMS_DIR / "case3_final_joint_AB.json",
}

# Time-window slices (0-based row indices into the 200-step output array, where
# row k corresponds to step s = k + 1 and timestamp t = (k + 1) * 0.01 s):
#   - Window 1 (0.01–0.10 s, steps 1..10 inclusive):   indices [0:10]   (10 steps, t in (0.00, 0.10] s)
#   - Window 2 (0.11–0.50 s, steps 11..50 inclusive):  indices [10:50]  (40 steps, t in (0.10, 0.50] s)
#   - Window 3 (0.51–1.00 s, steps 51..100 inclusive): indices [50:100] (50 steps, t in (0.50, 1.00] s)
#   - Window 4 (1.01–2.00 s, steps 101..200 inclusive):indices [100:200](100 steps, t in (1.00, 2.00] s)
TIME_WINDOWS: List[Tuple[str, str, int, int]] = [
    ("0.00_to_0.10s", "Steps 1..10 inclusive (t = 0.01..0.10 s, i.e. t in (0.0, 0.1] s)", 0, 10),
    ("0.10_to_0.50s", "Steps 11..50 inclusive (t = 0.11..0.50 s, i.e. t in (0.1, 0.5] s)", 10, 50),
    ("0.50_to_1.00s", "Steps 51..100 inclusive (t = 0.51..1.00 s, i.e. t in (0.5, 1.0] s)", 50, 100),
    ("1.00_to_2.00s", "Steps 101..200 inclusive (t = 1.01..2.00 s, i.e. t in (1.0, 2.0] s)", 100, 200),
]


def compute_detailed_unseen_metrics(
    pred_c: np.ndarray,
    target_c: np.ndarray,
    core_names: Tuple[str, ...] = EXPECTED_CORE_NAMES,
    dt_seconds: float = DEFAULT_DT_SECONDS,
) -> Dict[str, object]:
    """
    Compute overall, per-core, worst-case (step, time, core), and time-windowed error metrics.
    """
    base = compute_error_metrics(pred_c, target_c)
    diff = pred_c - target_c
    abs_diff = np.abs(diff)

    # Locate exact (step_idx, core_idx) of maximum absolute error
    flat_max_idx = int(np.argmax(abs_diff))
    max_step_0based, max_core_idx = divmod(flat_max_idx, len(core_names))
    max_step_1based = max_step_0based + 1
    max_time_s = round(max_step_1based * dt_seconds, 2)
    max_core_name = core_names[max_core_idx]

    # Per-core table
    per_core: Dict[str, Dict[str, float]] = {}
    for c_i, c_name in enumerate(core_names):
        c_abs = abs_diff[:, c_i]
        c_sq = diff[:, c_i] ** 2
        c_max_step_0 = int(np.argmax(c_abs))
        per_core[c_name] = {
            "mse_c2": float(np.mean(c_sq)),
            "rmse_c": float(math.sqrt(float(np.mean(c_sq)))),
            "mae_c": float(np.mean(c_abs)),
            "max_error_c": float(c_abs[c_max_step_0]),
            "max_error_step_1based": c_max_step_0 + 1,
            "max_error_time_s": round((c_max_step_0 + 1) * dt_seconds, 2),
            "pred_at_max_err_c": float(pred_c[c_max_step_0, c_i]),
            "hotspot_at_max_err_c": float(target_c[c_max_step_0, c_i]),
            "final_pred_2s_c": float(pred_c[-1, c_i]),
            "final_hotspot_2s_c": float(target_c[-1, c_i]),
            "final_error_2s_c": float(diff[-1, c_i]),
        }

    # Windowed metrics
    window_metrics: Dict[str, Dict[str, object]] = {}
    for w_key, w_desc, idx_start, idx_end in TIME_WINDOWS:
        w_m = compute_error_metrics(pred_c[idx_start:idx_end, :], target_c[idx_start:idx_end, :])
        w_abs = abs_diff[idx_start:idx_end, :]
        w_flat = int(np.argmax(w_abs))
        w_s0, w_c0 = divmod(w_flat, len(core_names))
        w_step_1based = idx_start + w_s0 + 1
        window_metrics[w_key] = {
            "description": w_desc,
            "step_range_1based_inclusive": [idx_start + 1, idx_end],
            "num_steps": idx_end - idx_start,
            "mse_loss_c2": w_m["mse_loss_c2"],
            "rmse_c": w_m["rmse_c"],
            "mae_c": w_m["mae_c"],
            "max_error_c": w_m["max_error_c"],
            "max_error_core": core_names[w_c0],
            "max_error_step_1based": w_step_1based,
            "max_error_time_s": round(w_step_1based * dt_seconds, 2),
        }

    return {
        **base,
        "max_error_location": {
            "core_name": max_core_name,
            "core_index": max_core_idx,
            "step_1based": max_step_1based,
            "time_s": max_time_s,
            "predicted_temp_c": float(pred_c[max_step_0based, max_core_idx]),
            "hotspot_temp_c": float(target_c[max_step_0based, max_core_idx]),
            "signed_error_c": float(diff[max_step_0based, max_core_idx]),
            "abs_error_c": float(abs_diff[max_step_0based, max_core_idx]),
        },
        "per_core_detailed": per_core,
        "time_window_metrics": window_metrics,
    }


def generate_svg_comparison_plot(
    c01c_seq,
    predictions_by_case: Dict[str, np.ndarray],
    svg_path: Path,
) -> None:
    """
    Generate a high-resolution, dependency-free 8-panel SVG plot showing Temperature (°C)
    vs. Time (0.00 to 2.00 s) for all 8 cores, comparing HotSpot C-01C ground truth against
    Case 1 (A->B), Case 2 (B->A), and Case 3 (Joint A+B).
    """
    svg_path.parent.mkdir(parents=True, exist_ok=True)
    num_steps = c01c_seq.num_steps
    dt = c01c_seq.dt_seconds
    times = np.concatenate(([0.0], np.arange(1, num_steps + 1) * dt))

    width, height = 1280, 1480
    cols, rows = 2, 4
    margin_top, margin_bottom, margin_left, margin_right = 115, 55, 75, 40
    h_gap, v_gap = 65, 65
    panel_w = (width - margin_left - margin_right - h_gap * (cols - 1)) / cols
    panel_h = (height - margin_top - margin_bottom - v_gap * (rows - 1)) / rows

    y_min, y_max = 44.0, 74.0
    x_min, x_max = 0.0, 2.0

    def to_xy(px0: float, py0: float, t_val: float, temp_val: float) -> Tuple[float, float]:
        x = px0 + ((t_val - x_min) / (x_max - x_min)) * panel_w
        y = py0 + panel_h - ((temp_val - y_min) / (y_max - y_min)) * panel_h
        return x, y

    def polyline_points(px0: float, py0: float, series_200: np.ndarray) -> str:
        full_y = np.concatenate(([45.0], series_200))
        pts = [f"{to_xy(px0, py0, times[k], full_y[k])[0]:.2f},{to_xy(px0, py0, times[k], full_y[k])[1]:.2f}" for k in range(len(times))]
        return " ".join(pts)

    lines: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" style="background:#0f172a;font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;">',
        f'<text x="{width/2:.1f}" y="38" text-anchor="middle" fill="#f8fafc" font-size="22" font-weight="700">Stage C Step 4 — Pilot C-01C Unseen Transient Temperature Comparison (8 Active Cores)</text>',
        f'<text x="{width/2:.1f}" y="64" text-anchor="middle" fill="#94a3b8" font-size="13">HotSpot 64x64 Grid Ground Truth vs. Frozen One-Speed Models (Case 1: A→B, Case 2: B→A, Case 3: Joint A+B) | T(0) = 45.0 °C, dt = 0.01 s</text>',
    ]

    # Legend
    legend_items = [
        ("HotSpot Ground Truth (C-01C)", "#38bdf8", "3.0", "none"),
        ("Case 1 Final (A → B)", "#f97316", "2.0", "6,3"),
        ("Case 2 Final (B → A)", "#22c55e", "2.0", "3,3"),
        ("Case 3 Final (Joint A + B)", "#eab308", "2.2", "none"),
    ]
    lx = 190
    for label, color, sw, dash in legend_items:
        dash_attr = f' stroke-dasharray="{dash}"' if dash != "none" else ""
        lines.append(f'<line x1="{lx}" y1="88" x2="{lx+34}" y2="88" stroke="{color}" stroke-width="{sw}"{dash_attr}/>')
        lines.append(f'<text x="{lx+42}" y="93" fill="#e2e8f0" font-size="13" font-weight="600">{label}</text>')
        lx += 245

    for c_idx, core_name in enumerate(c01c_seq.core_names):
        r_idx = c_idx // cols
        col_idx = c_idx % cols
        px0 = margin_left + col_idx * (panel_w + h_gap)
        py0 = margin_top + r_idx * (panel_h + v_gap)

        is_big = core_name in ("Core_0_L0", "Core_1_L0")
        c_type = "Big Core (4x4 mm)" if is_big else "Little Core (2x2 mm)"

        # Panel background
        lines.append(f'<rect x="{px0:.1f}" y="{py0:.1f}" width="{panel_w:.1f}" height="{panel_h:.1f}" fill="#1e293b" stroke="#334155" stroke-width="1.2" rx="4"/>')

        # Horizontal grid lines (temperatures)
        for y_tick in range(45, 75, 5):
            _, gy = to_xy(px0, py0, 0.0, float(y_tick))
            lines.append(f'<line x1="{px0:.1f}" y1="{gy:.1f}" x2="{px0+panel_w:.1f}" y2="{gy:.1f}" stroke="#334155" stroke-width="0.8" stroke-dasharray="3,3"/>')
            lines.append(f'<text x="{px0-8:.1f}" y="{gy+4:.1f}" text-anchor="end" fill="#94a3b8" font-size="11">{y_tick}°C</text>')

        # Vertical grid lines (time)
        for x_tick in [0.0, 0.1, 0.5, 1.0, 1.5, 2.0]:
            gx, _ = to_xy(px0, py0, x_tick, y_min)
            lines.append(f'<line x1="{gx:.1f}" y1="{py0:.1f}" x2="{gx:.1f}" y2="{py0+panel_h:.1f}" stroke="#334155" stroke-width="0.8" stroke-dasharray="3,3"/>')
            lines.append(f'<text x="{gx:.1f}" y="{py0+panel_h+16:.1f}" text-anchor="middle" fill="#94a3b8" font-size="11">{x_tick:.1f}s</text>')

        # Plot curves: Case 1, Case 2, Case 3, and HotSpot
        pts_c1 = polyline_points(px0, py0, predictions_by_case["Case1_A_then_B"][:, c_idx])
        pts_c2 = polyline_points(px0, py0, predictions_by_case["Case2_B_then_A"][:, c_idx])
        pts_c3 = polyline_points(px0, py0, predictions_by_case["Case3_Joint_AB"][:, c_idx])
        pts_hs = polyline_points(px0, py0, c01c_seq.hotspot_temp_c[:, c_idx])

        lines.append(f'<polyline fill="none" stroke="#f97316" stroke-width="2.0" stroke-dasharray="6,3" points="{pts_c1}"/>')
        lines.append(f'<polyline fill="none" stroke="#22c55e" stroke-width="2.0" stroke-dasharray="3,3" points="{pts_c2}"/>')
        lines.append(f'<polyline fill="none" stroke="#eab308" stroke-width="2.2" points="{pts_c3}"/>')
        lines.append(f'<polyline fill="none" stroke="#38bdf8" stroke-width="2.8" points="{pts_hs}"/>')

        # Panel title with core summary
        hs_max = float(np.max(c01c_seq.hotspot_temp_c[:, c_idx]))
        hs_end = float(c01c_seq.hotspot_temp_c[-1, c_idx])
        c3_rmse = float(np.sqrt(np.mean((predictions_by_case["Case3_Joint_AB"][:, c_idx] - c01c_seq.hotspot_temp_c[:, c_idx]) ** 2)))
        lines.append(
            f'<text x="{px0+10:.1f}" y="{py0-8:.1f}" fill="#f1f5f9" font-size="13" font-weight="700">'
            f'{core_name} ({c_type}) — HotSpot Max: {hs_max:.2f}°C, End: {hs_end:.2f}°C | Case 3 RMSE: {c3_rmse:.2f}°C</text>'
        )

    lines.append("</svg>\n")
    svg_path.write_text("\n".join(lines), encoding="utf-8")


def run_c01c_unseen_evaluation() -> Dict[str, object]:
    """
    Execute the complete unseen evaluation of C-01C across all three frozen one-speed models.
    """
    if not C01C_PTRACE_PATH.is_file():
        raise FileNotFoundError(f"Missing C-01C power trace: {C01C_PTRACE_PATH}")
    if not C01C_TTRACE_PATH.is_file():
        raise FileNotFoundError(f"Missing C-01C HotSpot output trace: {C01C_TTRACE_PATH}")

    r_data = load_resistance_matrix()

    # =========================================================================
    # STEP 1: STRICT TARGET ISOLATION — PREDICT USING ONLY C-01C PTRACE & 45°C
    # =========================================================================
    power_c01c_only = load_ptrace_active_cores(C01C_PTRACE_PATH, r_data.core_names)
    if power_c01c_only.shape != (EXPECTED_NUM_STEPS, len(r_data.core_names)):
        raise ValueError(f"Unexpected C-01C power shape: {power_c01c_only.shape}")

    models_by_case: Dict[str, OneSpeedModel] = {}
    predictions_by_case: Dict[str, np.ndarray] = {}
    inference_benchmarks_by_case: Dict[str, Dict[str, float]] = {}
    param_hashes: Dict[str, str] = {}

    for case_key, json_path in FROZEN_PARAM_FILES.items():
        if not json_path.is_file():
            raise FileNotFoundError(f"Missing frozen parameter file: {json_path}")
        param_hashes[case_key] = compute_sha256(json_path)
        model = load_model_from_json(json_path, r_data.matrix_k_per_w)
        models_by_case[case_key] = model

        # Predict 200 steps starting independently at 45.0 °C (no ttrace loaded yet!)
        pred_c = model.predict_sequence_c(power_c01c_only, init_temp_c=AMBIENT_TEMP_C)
        if pred_c.shape != (EXPECTED_NUM_STEPS, len(r_data.core_names)) or not np.all(np.isfinite(pred_c)):
            raise ValueError(f"Invalid prediction output for {case_key}")
        predictions_by_case[case_key] = pred_c
        inference_benchmarks_by_case[case_key] = benchmark_inference_200_steps(
            model, power_c01c_only, init_temp_c=AMBIENT_TEMP_C
        )

    # =========================================================================
    # STEP 2: LOAD HOTSPOT C-01C GROUND TRUTH AFTER PREDICTIONS ARE FROZEN
    # =========================================================================
    c01c_seq = load_transient_sequence(
        experiment_id="C-01C",
        ptrace_path=C01C_PTRACE_PATH,
        ttrace_path=C01C_TTRACE_PATH,
    )
    if not np.allclose(c01c_seq.power_w, power_c01c_only, atol=0.0, rtol=0.0):
        raise ValueError("Power trace mismatch between prediction loader and sequence validator")

    # Also load time-averaged steady-state file if present (for documentation only)
    steady_temps_c: Dict[str, float] = {}
    if C01C_STEADY_PATH.is_file():
        for line in C01C_STEADY_PATH.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) == 2 and parts[0].startswith("layer_0_Core_"):
                c_name = parts[0][len("layer_0_"):]
                steady_temps_c[c_name] = float(parts[1]) - KELVIN_OFFSET

    # Load Step 3 training summary for training-vs-test comparison
    step3_summary_path = REPORTS_DIR / "calibration_comparison_summary.json"
    step3_summary = json.loads(step3_summary_path.read_text(encoding="utf-8"))
    step3_map = {
        "Case1_A_then_B": step3_summary["case1_final_A_then_B"]["evaluation"],
        "Case2_B_then_A": step3_summary["case2_final_B_then_A"]["evaluation"],
        "Case3_Joint_AB": step3_summary["case3_final_joint_AB"]["evaluation"],
    }

    # =========================================================================
    # STEP 3: SAVE PREDICTED TRACES & COMPUTE METRICS
    # =========================================================================
    c01c_preds_dir = PREDS_DIR / "c01c_unseen"
    c01c_preds_dir.mkdir(parents=True, exist_ok=True)
    C01C_REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    case_evaluations: Dict[str, Dict[str, object]] = {}
    for case_key, pred_c in predictions_by_case.items():
        save_predicted_traces(
            pred_c=pred_c,
            target_c=c01c_seq.hotspot_temp_c,
            core_names=c01c_seq.core_names,
            dt_seconds=c01c_seq.dt_seconds,
            csv_path=c01c_preds_dir / f"{case_key}_on_c01c.csv",
            ttrace_kelvin_path=c01c_preds_dir / f"{case_key}_on_c01c.ttrace",
        )
        metrics = compute_detailed_unseen_metrics(
            pred_c=pred_c,
            target_c=c01c_seq.hotspot_temp_c,
            core_names=c01c_seq.core_names,
            dt_seconds=c01c_seq.dt_seconds,
        )
        train_ev = step3_map[case_key]
        case_evaluations[case_key] = {
            "parameter_file": str(FROZEN_PARAM_FILES[case_key]),
            "parameter_sha256": param_hashes[case_key],
            "tau_seconds": models_by_case[case_key].tau_seconds.tolist(),
            "alpha": models_by_case[case_key].alpha.tolist(),
            "unseen_c01c_metrics": metrics,
            "inference_benchmark_c01c": inference_benchmarks_by_case[case_key],
            "training_comparison": {
                "train_c01a_mse_c2": train_ev["c01a_metrics"]["mse_loss_c2"],
                "train_c01a_rmse_c": train_ev["c01a_metrics"]["rmse_c"],
                "train_c01a_mae_c": train_ev["c01a_metrics"]["mae_c"],
                "train_c01a_max_error_c": train_ev["c01a_metrics"]["max_error_c"],
                "train_c01b_mse_c2": train_ev["c01b_metrics"]["mse_loss_c2"],
                "train_c01b_rmse_c": train_ev["c01b_metrics"]["rmse_c"],
                "train_c01b_mae_c": train_ev["c01b_metrics"]["mae_c"],
                "train_c01b_max_error_c": train_ev["c01b_metrics"]["max_error_c"],
                "train_combined_mse_c2": train_ev["combined_loss_c2"],
                "train_combined_rmse_c": train_ev["combined_rmse_c"],
                "unseen_c01c_mse_c2": metrics["mse_loss_c2"],
                "unseen_c01c_rmse_c": metrics["rmse_c"],
                "unseen_c01c_mae_c": metrics["mae_c"],
                "unseen_c01c_max_error_c": metrics["max_error_c"],
            },
        }

    # Summarize HotSpot C-01C temperature profile
    hs_c = c01c_seq.hotspot_temp_c
    hs_flat_max = int(np.argmax(hs_c))
    hs_max_s0, hs_max_c0 = divmod(hs_flat_max, len(c01c_seq.core_names))
    hs_flat_min = int(np.argmin(hs_c))
    hs_min_s0, hs_min_c0 = divmod(hs_flat_min, len(c01c_seq.core_names))

    hotspot_summary = {
        "ptrace_path": str(c01c_seq.ptrace_path),
        "ptrace_sha256": c01c_seq.ptrace_sha256,
        "ttrace_path": str(c01c_seq.ttrace_path),
        "ttrace_sha256": c01c_seq.ttrace_sha256,
        "init_temp_c": c01c_seq.init_temp_c,
        "overall_min_temp_c": float(np.min(hs_c)),
        "overall_min_core": c01c_seq.core_names[hs_min_c0],
        "overall_min_step_1based": hs_min_s0 + 1,
        "overall_min_time_s": round((hs_min_s0 + 1) * c01c_seq.dt_seconds, 2),
        "overall_max_temp_c": float(np.max(hs_c)),
        "overall_max_core": c01c_seq.core_names[hs_max_c0],
        "overall_max_step_1based": hs_max_s0 + 1,
        "overall_max_time_s": round((hs_max_s0 + 1) * c01c_seq.dt_seconds, 2),
        "per_core_temperature_range_c": {
            c01c_seq.core_names[i]: {
                "step1_0.01s_c": float(hs_c[0, i]),
                "min_c": float(np.min(hs_c[:, i])),
                "min_step_1based": int(np.argmin(hs_c[:, i])) + 1,
                "max_c": float(np.max(hs_c[:, i])),
                "max_step_1based": int(np.argmax(hs_c[:, i])) + 1,
                "final_2.00s_c": float(hs_c[-1, i]),
                "time_averaged_steady_c": steady_temps_c.get(c01c_seq.core_names[i]),
            }
            for i in range(len(c01c_seq.core_names))
        },
    }

    # Rank models by unseen C-01C RMSE
    ranked_by_rmse = sorted(
        case_evaluations.keys(),
        key=lambda k: case_evaluations[k]["unseen_c01c_metrics"]["rmse_c"],
    )
    ranked_by_mae = sorted(
        case_evaluations.keys(),
        key=lambda k: case_evaluations[k]["unseen_c01c_metrics"]["mae_c"],
    )

    full_report = {
        "experiment_id": "C-01C",
        "core_names": list(c01c_seq.core_names),
        "hotspot_ground_truth_summary": hotspot_summary,
        "storage_metrics": step3_summary["storage_metrics"],
        "ranking_on_unseen_c01c": {
            "by_rmse_and_mse": ranked_by_rmse,
            "by_mae": ranked_by_mae,
        },
        "models": case_evaluations,
    }

    # Write JSON and CSV tables and SVG plot
    (C01C_REPORTS_DIR / "c01c_unseen_evaluation_summary.json").write_text(
        json.dumps(full_report, indent=2) + "\n", encoding="utf-8"
    )
    _write_overall_csv(full_report, C01C_REPORTS_DIR / "c01c_overall_model_comparison.csv")
    _write_per_core_csv(full_report, C01C_REPORTS_DIR / "c01c_per_core_error_table.csv")
    _write_time_window_csv(full_report, C01C_REPORTS_DIR / "c01c_time_window_error_table.csv")
    generate_svg_comparison_plot(
        c01c_seq,
        predictions_by_case,
        C01C_REPORTS_DIR / "c01c_8core_temperature_comparison.svg",
    )

    return full_report


def _write_overall_csv(report: Dict[str, object], csv_path: Path) -> None:
    headers = [
        "model_case",
        "unseen_c01c_mse_c2",
        "unseen_c01c_rmse_c",
        "unseen_c01c_mae_c",
        "unseen_c01c_max_error_c",
        "max_error_core",
        "max_error_step_1based",
        "max_error_time_s",
        "train_c01a_rmse_c",
        "train_c01a_mae_c",
        "train_c01b_rmse_c",
        "train_c01b_mae_c",
        "train_combined_rmse_c",
        "inference_200steps_median_us",
        "transient_params_count",
        "transient_raw_float64_bytes",
        "total_runtime_params_count",
        "total_runtime_raw_float64_bytes",
    ]
    sm = report["storage_metrics"]
    with csv_path.open("w", encoding="utf-8", newline="\n") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(headers)
        for case_key, data in report["models"].items():
            m = data["unseen_c01c_metrics"]
            loc = m["max_error_location"]
            tc = data["training_comparison"]
            inf = data["inference_benchmark_c01c"]
            writer.writerow([
                case_key,
                f"{m['mse_loss_c2']:.6f}",
                f"{m['rmse_c']:.6f}",
                f"{m['mae_c']:.6f}",
                f"{m['max_error_c']:.6f}",
                loc["core_name"],
                loc["step_1based"],
                f"{loc['time_s']:.2f}",
                f"{tc['train_c01a_rmse_c']:.6f}",
                f"{tc['train_c01a_mae_c']:.6f}",
                f"{tc['train_c01b_rmse_c']:.6f}",
                f"{tc['train_c01b_mae_c']:.6f}",
                f"{tc['train_combined_rmse_c']:.6f}",
                f"{inf['full_200_steps_median_us']:.4f}",
                sm["transient_only_parameters_count"],
                sm["transient_only_raw_float64_bytes"],
                sm["combined_runtime_parameters_count"],
                sm["combined_runtime_raw_float64_bytes"],
            ])


def _write_per_core_csv(report: Dict[str, object], csv_path: Path) -> None:
    headers = [
        "model_case",
        "core_name",
        "tau_seconds",
        "alpha",
        "rmse_c",
        "mae_c",
        "mse_c2",
        "max_error_c",
        "max_error_step_1based",
        "max_error_time_s",
        "pred_at_max_err_c",
        "hotspot_at_max_err_c",
        "final_pred_2s_c",
        "final_hotspot_2s_c",
        "final_error_2s_c",
    ]
    with csv_path.open("w", encoding="utf-8", newline="\n") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(headers)
        for case_key, data in report["models"].items():
            taus = data["tau_seconds"]
            alphas = data["alpha"]
            pc = data["unseen_c01c_metrics"]["per_core_detailed"]
            for i, c_name in enumerate(report["core_names"]):
                cm = pc[c_name]
                writer.writerow([
                    case_key,
                    c_name,
                    f"{taus[i]:.6f}",
                    f"{alphas[i]:.8f}",
                    f"{cm['rmse_c']:.6f}",
                    f"{cm['mae_c']:.6f}",
                    f"{cm['mse_c2']:.6f}",
                    f"{cm['max_error_c']:.6f}",
                    cm["max_error_step_1based"],
                    f"{cm['max_error_time_s']:.2f}",
                    f"{cm['pred_at_max_err_c']:.4f}",
                    f"{cm['hotspot_at_max_err_c']:.2f}",
                    f"{cm['final_pred_2s_c']:.4f}",
                    f"{cm['final_hotspot_2s_c']:.2f}",
                    f"{cm['final_error_2s_c']:.4f}",
                ])


def _write_time_window_csv(report: Dict[str, object], csv_path: Path) -> None:
    headers = [
        "model_case",
        "time_window",
        "step_range_1based_inclusive",
        "num_steps",
        "mse_c2",
        "rmse_c",
        "mae_c",
        "max_error_c",
        "max_error_core",
        "max_error_step_1based",
        "max_error_time_s",
    ]
    with csv_path.open("w", encoding="utf-8", newline="\n") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(headers)
        for case_key, data in report["models"].items():
            wm = data["unseen_c01c_metrics"]["time_window_metrics"]
            for w_key, w_data in wm.items():
                s_start, s_end = w_data["step_range_1based_inclusive"]
                writer.writerow([
                    case_key,
                    w_key,
                    f"{s_start}..{s_end}",
                    w_data["num_steps"],
                    f"{w_data['mse_loss_c2']:.6f}",
                    f"{w_data['rmse_c']:.6f}",
                    f"{w_data['mae_c']:.6f}",
                    f"{w_data['max_error_c']:.6f}",
                    w_data["max_error_core"],
                    w_data["max_error_step_1based"],
                    f"{w_data['max_error_time_s']:.2f}",
                ])


if __name__ == "__main__":
    rep = run_c01c_unseen_evaluation()
    print("C-01C unseen evaluation completed successfully.")
    for case_key, d in rep["models"].items():
        m = d["unseen_c01c_metrics"]
        loc = m["max_error_location"]
        print(
            f"{case_key:<16} | MSE={m['mse_loss_c2']:.4f} | RMSE={m['rmse_c']:.4f}°C | "
            f"MAE={m['mae_c']:.4f}°C | MaxErr={m['max_error_c']:.4f}°C "
            f"(at {loc['core_name']}, step {loc['step_1based']}, t={loc['time_s']:.2f}s)"
        )
