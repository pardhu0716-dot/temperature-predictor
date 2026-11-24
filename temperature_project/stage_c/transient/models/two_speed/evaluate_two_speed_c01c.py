#!/usr/bin/env python3
"""
Frozen Two-Speed Unseen Evaluation & Comparison Suite on Pilot C-01C (Stage C Step 5B).

Evaluates the three frozen two-speed parameter sets (without any recalibration or tuning):
  - Case 1 (A -> B): parameters/case1_final_A_then_B.json
  - Case 2 (B -> A): parameters/case2_final_B_then_A.json
  - Case 3 (Joint A+B): parameters/case3_final_joint_AB.json

Strict Target Isolation:
  1. Predictions are computed FIRST using ONLY the C-01C input power trace
     (c01c_unseen.ptrace), initial states F[0]=0.0, S[0]=0.0 (T[0]=45.0 °C),
     the fixed Stage A resistance matrix R, and the frozen parameter files.
  2. Ground-truth HotSpot temperatures (c01c_unseen.ttrace) and existing read-only
     one-speed C-01C evaluation results are loaded ONLY AFTER all two-speed predictions
     have been computed and frozen.

Outputs are saved strictly under:
  - stage_c/transient/models/two_speed/predictions/c01c_unseen/
  - stage_c/transient/models/two_speed/reports/c01c_unseen/
"""

import csv
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from calibrate_two_speed import PARAMS_DIR, PREDS_DIR, REPORTS_DIR, benchmark_inference_200_steps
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
from predict_two_speed import load_ptrace_active_cores
from two_speed_model import (
    TwoSpeedModel,
    compute_error_metrics,
    load_model_from_json,
    save_predicted_traces,
)

C01C_DIR = PROJECT_ROOT / "stage_c/transient/simulations/c01c"
C01C_PTRACE_PATH = C01C_DIR / "c01c_unseen.ptrace"
C01C_TTRACE_PATH = C01C_DIR / "c01c_unseen.ttrace"
C01C_STEADY_PATH = C01C_DIR / "c01c_time_averaged.steady"

C01C_PREDS_DIR = PREDS_DIR / "c01c_unseen"
C01C_REPORTS_DIR = REPORTS_DIR / "c01c_unseen"

ONE_SPEED_DIR = PROJECT_ROOT / "stage_c/transient/models/one_speed"
ONE_SPEED_C01C_SUMMARY_PATH = (
    ONE_SPEED_DIR / "reports/c01c_unseen/c01c_unseen_evaluation_summary.json"
)
ONE_SPEED_C01C_PREDS_DIR = ONE_SPEED_DIR / "predictions/c01c_unseen"

FROZEN_PARAM_FILES: Dict[str, Path] = {
    "Case1_A_then_B": PARAMS_DIR / "case1_final_A_then_B.json",
    "Case2_B_then_A": PARAMS_DIR / "case2_final_B_then_A.json",
    "Case3_Joint_AB": PARAMS_DIR / "case3_final_joint_AB.json",
}

# Exact same 4 inclusive time windows used in Step 4 one-speed evaluation:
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

    flat_max_idx = int(np.argmax(abs_diff))
    max_step_0based, max_core_idx = divmod(flat_max_idx, len(core_names))
    max_step_1based = max_step_0based + 1
    max_time_s = round(max_step_1based * dt_seconds, 2)
    max_core_name = core_names[max_core_idx]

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


def _load_one_speed_c01c_predictions(core_names: Tuple[str, ...]) -> Dict[str, np.ndarray]:
    """Read-only load of existing one-speed C-01C predicted Celsius traces for plotting."""
    out: Dict[str, np.ndarray] = {}
    for case_key in ("Case1_A_then_B", "Case2_B_then_A", "Case3_Joint_AB"):
        csv_p = ONE_SPEED_C01C_PREDS_DIR / f"{case_key}_on_c01c.csv"
        with csv_p.open("r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            rows = list(reader)
        mat = np.zeros((len(rows), len(core_names)), dtype=np.float64)
        for k, r in enumerate(rows):
            for i, c in enumerate(core_names):
                mat[k, i] = float(r[f"{c}_pred_C"])
        out[case_key] = mat
    return out


# =============================================================================
# SVG PLOT GENERATORS (5 PLOTS)
# =============================================================================

def plot_8core_hotspot_vs_onespeed_vs_twospeed(
    c01c_seq,
    one_speed_preds: Dict[str, np.ndarray],
    two_speed_preds: Dict[str, np.ndarray],
    svg_path: Path,
) -> None:
    """
    Plot 1: Eight-core temperature vs. time curves comparing HotSpot ground truth,
    One-Speed (Case 3 Joint), and Two-Speed (Case 3 Joint, plus Cases 1 & 2).
    """
    svg_path.parent.mkdir(parents=True, exist_ok=True)
    num_steps = c01c_seq.num_steps
    dt = c01c_seq.dt_seconds
    times = np.concatenate(([0.0], np.arange(1, num_steps + 1) * dt))

    width, height = 1280, 1500
    cols, rows = 2, 4
    margin_top, margin_bottom, margin_left, margin_right = 125, 55, 75, 40
    h_gap, v_gap = 65, 65
    panel_w = (width - margin_left - margin_right - h_gap * (cols - 1)) / cols
    panel_h = (height - margin_top - margin_bottom - v_gap * (rows - 1)) / rows

    y_min, y_max = 44.0, 75.0
    x_min, x_max = 0.0, 2.0

    def to_xy(px0: float, py0: float, t_val: float, temp_val: float) -> Tuple[float, float]:
        x = px0 + ((t_val - x_min) / (x_max - x_min)) * panel_w
        y = py0 + panel_h - ((temp_val - y_min) / (y_max - y_min)) * panel_h
        return x, y

    def polyline_points(px0: float, py0: float, series_200: np.ndarray) -> str:
        full_y = np.concatenate(([45.0], series_200))
        pts = [
            f"{to_xy(px0, py0, times[k], full_y[k])[0]:.2f},{to_xy(px0, py0, times[k], full_y[k])[1]:.2f}"
            for k in range(len(times))
        ]
        return " ".join(pts)

    lines: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" style="background:#0f172a;font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;">',
        f'<text x="{width/2:.1f}" y="36" text-anchor="middle" fill="#f8fafc" font-size="22" font-weight="700">Stage C Step 5B — Unseen C-01C: HotSpot vs. One-Speed vs. Two-Speed (All 8 Active Cores)</text>',
        f'<text x="{width/2:.1f}" y="62" text-anchor="middle" fill="#94a3b8" font-size="13">Primary Comparison: Frozen Case 3 Joint (A+B) Two-Speed vs. One-Speed &amp; HotSpot 64x64 Grid Ground Truth (Also showing Two-Speed Cases 1 &amp; 2)</text>',
    ]

    legend_items = [
        ("HotSpot Ground Truth", "#38bdf8", "3.0", "none"),
        ("Two-Speed Case 3 (Joint A+B)", "#22c55e", "2.4", "none"),
        ("Two-Speed Case 1 (A→B)", "#a855f7", "1.6", "5,3"),
        ("Two-Speed Case 2 (B→A)", "#eab308", "1.6", "3,3"),
        ("One-Speed Case 3 (Joint A+B)", "#ef4444", "2.2", "7,4"),
    ]
    lx = 65
    for label, color, sw, dash in legend_items:
        dash_attr = f' stroke-dasharray="{dash}"' if dash != "none" else ""
        lines.append(f'<line x1="{lx}" y1="90" x2="{lx+32}" y2="90" stroke="{color}" stroke-width="{sw}"{dash_attr}/>')
        lines.append(f'<text x="{lx+40}" y="95" fill="#e2e8f0" font-size="12.5" font-weight="600">{label}</text>')
        lx += 238

    for c_idx, core_name in enumerate(c01c_seq.core_names):
        r_idx = c_idx // cols
        col_idx = c_idx % cols
        px0 = margin_left + col_idx * (panel_w + h_gap)
        py0 = margin_top + r_idx * (panel_h + v_gap)

        is_big = core_name in ("Core_0_L0", "Core_1_L0")
        c_type = "Big Core" if is_big else "Little Core"

        lines.append(f'<rect x="{px0:.1f}" y="{py0:.1f}" width="{panel_w:.1f}" height="{panel_h:.1f}" fill="#1e293b" stroke="#334155" stroke-width="1.2" rx="4"/>')

        for y_tick in range(45, 76, 5):
            _, gy = to_xy(px0, py0, 0.0, float(y_tick))
            lines.append(f'<line x1="{px0:.1f}" y1="{gy:.1f}" x2="{px0+panel_w:.1f}" y2="{gy:.1f}" stroke="#334155" stroke-width="0.8" stroke-dasharray="3,3"/>')
            lines.append(f'<text x="{px0-8:.1f}" y="{gy+4:.1f}" text-anchor="end" fill="#94a3b8" font-size="11">{y_tick}°C</text>')

        for x_tick in [0.0, 0.1, 0.5, 1.0, 1.5, 2.0]:
            gx, _ = to_xy(px0, py0, x_tick, y_min)
            lines.append(f'<line x1="{gx:.1f}" y1="{py0:.1f}" x2="{gx:.1f}" y2="{py0+panel_h:.1f}" stroke="#334155" stroke-width="0.8" stroke-dasharray="3,3"/>')
            lines.append(f'<text x="{gx:.1f}" y="{py0+panel_h+16:.1f}" text-anchor="middle" fill="#94a3b8" font-size="11">{x_tick:.1f}s</text>')

        # Plot One-Speed Case 3, Two-Speed Cases 1, 2, 3, and HotSpot
        pts_os3 = polyline_points(px0, py0, one_speed_preds["Case3_Joint_AB"][:, c_idx])
        pts_ts1 = polyline_points(px0, py0, two_speed_preds["Case1_A_then_B"][:, c_idx])
        pts_ts2 = polyline_points(px0, py0, two_speed_preds["Case2_B_then_A"][:, c_idx])
        pts_ts3 = polyline_points(px0, py0, two_speed_preds["Case3_Joint_AB"][:, c_idx])
        pts_hs = polyline_points(px0, py0, c01c_seq.hotspot_temp_c[:, c_idx])

        lines.append(f'<polyline fill="none" stroke="#ef4444" stroke-width="2.2" stroke-dasharray="7,4" points="{pts_os3}"/>')
        lines.append(f'<polyline fill="none" stroke="#a855f7" stroke-width="1.6" stroke-dasharray="5,3" points="{pts_ts1}"/>')
        lines.append(f'<polyline fill="none" stroke="#eab308" stroke-width="1.6" stroke-dasharray="3,3" points="{pts_ts2}"/>')
        lines.append(f'<polyline fill="none" stroke="#38bdf8" stroke-width="2.8" points="{pts_hs}"/>')
        lines.append(f'<polyline fill="none" stroke="#22c55e" stroke-width="2.3" points="{pts_ts3}"/>')

        os_rmse = float(np.sqrt(np.mean((one_speed_preds["Case3_Joint_AB"][:, c_idx] - c01c_seq.hotspot_temp_c[:, c_idx]) ** 2)))
        ts_rmse = float(np.sqrt(np.mean((two_speed_preds["Case3_Joint_AB"][:, c_idx] - c01c_seq.hotspot_temp_c[:, c_idx]) ** 2)))
        lines.append(
            f'<text x="{px0+10:.1f}" y="{py0-8:.1f}" fill="#f1f5f9" font-size="13" font-weight="700">'
            f'{core_name} ({c_type}) — 1-Speed RMSE: {os_rmse:.2f}°C → 2-Speed RMSE: {ts_rmse:.2f}°C ({os_rmse/ts_rmse:.1f}x better)</text>'
        )

    lines.append("</svg>\n")
    svg_path.write_text("\n".join(lines), encoding="utf-8")


def plot_overall_rmse_and_mae_bars(
    one_speed_summary: Dict[str, object],
    two_speed_report: Dict[str, object],
    svg_path: Path,
) -> None:
    """
    Plot 2: Overall RMSE and MAE comparison bar charts across One-Speed Cases 1/2/3
    and Two-Speed Cases 1/2/3 on Unseen C-01C.
    """
    svg_path.parent.mkdir(parents=True, exist_ok=True)
    width, height = 1100, 560
    lines: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" style="background:#0f172a;font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;">',
        f'<text x="{width/2:.1f}" y="38" text-anchor="middle" fill="#f8fafc" font-size="21" font-weight="700">Unseen C-01C Overall Accuracy — One-Speed vs. Two-Speed (RMSE &amp; MAE)</text>',
        f'<text x="{width/2:.1f}" y="64" text-anchor="middle" fill="#94a3b8" font-size="13">Evaluated across all 200 steps and 8 active cores (1,600 predictions per model, zero recalibration)</text>',
    ]

    entries = [
        ("1-Speed Case 1 (A→B)", one_speed_summary["models"]["Case1_A_then_B"]["unseen_c01c_metrics"], "#ef4444"),
        ("1-Speed Case 2 (B→A)", one_speed_summary["models"]["Case2_B_then_A"]["unseen_c01c_metrics"], "#f97316"),
        ("1-Speed Case 3 (Joint)", one_speed_summary["models"]["Case3_Joint_AB"]["unseen_c01c_metrics"], "#fb7185"),
        ("2-Speed Case 1 (A→B)", two_speed_report["models"]["Case1_A_then_B"]["unseen_c01c_metrics"], "#38bdf8"),
        ("2-Speed Case 2 (B→A)", two_speed_report["models"]["Case2_B_then_A"]["unseen_c01c_metrics"], "#a855f7"),
        ("2-Speed Case 3 (Joint)", two_speed_report["models"]["Case3_Joint_AB"]["unseen_c01c_metrics"], "#22c55e"),
    ]

    # Left panel: RMSE; Right panel: MAE
    panels = [
        ("Overall Unseen RMSE (°C) — Lower is Better", "rmse_c", 75.0, 110.0, 440.0, 380.0, 8.0),
        ("Overall Unseen MAE (°C) — Lower is Better", "mae_c", 595.0, 110.0, 440.0, 380.0, 8.0),
    ]

    for title, metric_key, px0, py0, pw, ph, y_max in panels:
        lines.append(f'<rect x="{px0:.1f}" y="{py0:.1f}" width="{pw:.1f}" height="{ph:.1f}" fill="#1e293b" stroke="#334155" stroke-width="1.2" rx="6"/>')
        lines.append(f'<text x="{px0 + pw/2:.1f}" y="{py0 - 12:.1f}" text-anchor="middle" fill="#f1f5f9" font-size="15" font-weight="700">{title}</text>')

        for y_tick in range(0, int(y_max) + 1, 1):
            gy = py0 + ph - (y_tick / y_max) * ph
            lines.append(f'<line x1="{px0:.1f}" y1="{gy:.1f}" x2="{px0+pw:.1f}" y2="{gy:.1f}" stroke="#334155" stroke-width="0.8" stroke-dasharray="3,3"/>')
            lines.append(f'<text x="{px0-8:.1f}" y="{gy+4:.1f}" text-anchor="end" fill="#94a3b8" font-size="11">{y_tick}°C</text>')

        bar_w = 46.0
        gap = (pw - len(entries) * bar_w) / (len(entries) + 1)
        for idx, (label, m_dict, color) in enumerate(entries):
            val = float(m_dict[metric_key])
            bh = (val / y_max) * ph
            bx = px0 + gap + idx * (bar_w + gap)
            by = py0 + ph - bh
            lines.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" fill="{color}" rx="3"/>')
            lines.append(f'<text x="{bx + bar_w/2:.1f}" y="{by - 7:.1f}" text-anchor="middle" fill="#f8fafc" font-size="11.5" font-weight="700">{val:.2f}°C</text>')
            # Rotated or two-line label
            parts = label.split(" ", 1)
            lines.append(f'<text x="{bx + bar_w/2:.1f}" y="{py0 + ph + 18:.1f}" text-anchor="middle" fill="#cbd5e1" font-size="10.5" font-weight="600">{parts[0]}</text>')
            lines.append(f'<text x="{bx + bar_w/2:.1f}" y="{py0 + ph + 32:.1f}" text-anchor="middle" fill="#94a3b8" font-size="10">{parts[1]}</text>')

    lines.append("</svg>\n")
    svg_path.write_text("\n".join(lines), encoding="utf-8")


def plot_per_core_rmse_comparison(
    one_speed_summary: Dict[str, object],
    two_speed_report: Dict[str, object],
    svg_path: Path,
) -> None:
    """
    Plot 3: Per-core RMSE comparison chart on Unseen C-01C across all 8 cores
    (comparing One-Speed Case 3 Joint vs. Two-Speed Cases 1, 2, and 3).
    """
    svg_path.parent.mkdir(parents=True, exist_ok=True)
    width, height = 1150, 560
    px0, py0, pw, ph = 80.0, 115.0, 1020.0, 385.0
    y_max = 10.0

    lines: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" style="background:#0f172a;font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;">',
        f'<text x="{width/2:.1f}" y="38" text-anchor="middle" fill="#f8fafc" font-size="21" font-weight="700">Unseen C-01C Per-Core RMSE Comparison — One-Speed vs. Two-Speed (All 8 Cores)</text>',
        f'<text x="{width/2:.1f}" y="64" text-anchor="middle" fill="#94a3b8" font-size="13">Per-core RMSE (°C) across 200 steps on Pilot C-01C</text>',
        f'<rect x="{px0:.1f}" y="{py0:.1f}" width="{pw:.1f}" height="{ph:.1f}" fill="#1e293b" stroke="#334155" stroke-width="1.2" rx="6"/>',
    ]

    series_defs = [
        ("One-Speed Case 3 (Joint A+B)", one_speed_summary["models"]["Case3_Joint_AB"]["unseen_c01c_metrics"]["per_core_rmse_c"], "#ef4444"),
        ("Two-Speed Case 1 (A→B)", two_speed_report["models"]["Case1_A_then_B"]["unseen_c01c_metrics"]["per_core_rmse_c"], "#38bdf8"),
        ("Two-Speed Case 2 (B→A)", two_speed_report["models"]["Case2_B_then_A"]["unseen_c01c_metrics"]["per_core_rmse_c"], "#a855f7"),
        ("Two-Speed Case 3 (Joint A+B)", two_speed_report["models"]["Case3_Joint_AB"]["unseen_c01c_metrics"]["per_core_rmse_c"], "#22c55e"),
    ]

    lx = 160
    for label, _, color in series_defs:
        lines.append(f'<rect x="{lx}" y="80" width="16" height="16" fill="{color}" rx="3"/>')
        lines.append(f'<text x="{lx+24}" y="93" fill="#e2e8f0" font-size="12.5" font-weight="600">{label}</text>')
        lx += 225

    for y_tick in range(0, 11, 1):
        gy = py0 + ph - (y_tick / y_max) * ph
        lines.append(f'<line x1="{px0:.1f}" y1="{gy:.1f}" x2="{px0+pw:.1f}" y2="{gy:.1f}" stroke="#334155" stroke-width="0.8" stroke-dasharray="3,3"/>')
        lines.append(f'<text x="{px0-8:.1f}" y="{gy+4:.1f}" text-anchor="end" fill="#94a3b8" font-size="11">{y_tick}°C</text>')

    core_names = two_speed_report["core_names"]
    group_w = pw / len(core_names)
    bar_w = 22.0
    group_pad = (group_w - len(series_defs) * bar_w) / 2.0

    for c_i, c_name in enumerate(core_names):
        gx0 = px0 + c_i * group_w
        for s_i, (_, vals, color) in enumerate(series_defs):
            v = float(vals[c_i])
            bh = (v / y_max) * ph
            bx = gx0 + group_pad + s_i * bar_w
            by = py0 + ph - bh
            lines.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w - 2:.1f}" height="{bh:.1f}" fill="{color}" rx="2"/>')
            lines.append(f'<text x="{bx + (bar_w-2)/2:.1f}" y="{by - 5:.1f}" text-anchor="middle" fill="#f8fafc" font-size="9.5" font-weight="600">{v:.2f}</text>')
        lines.append(f'<text x="{gx0 + group_w/2:.1f}" y="{py0 + ph + 22:.1f}" text-anchor="middle" fill="#e2e8f0" font-size="12" font-weight="700">{c_name}</text>')

    lines.append("</svg>\n")
    svg_path.write_text("\n".join(lines), encoding="utf-8")


def plot_error_versus_time_curves(
    c01c_seq,
    one_speed_preds: Dict[str, np.ndarray],
    two_speed_preds: Dict[str, np.ndarray],
    svg_path: Path,
) -> None:
    """
    Plot 4: Mean Absolute Error (across the 8 cores) and Max Instantaneous Core Error
    versus time t in [0.01, 2.00] s on Unseen C-01C for One-Speed vs. Two-Speed.
    """
    svg_path.parent.mkdir(parents=True, exist_ok=True)
    num_steps = c01c_seq.num_steps
    dt = c01c_seq.dt_seconds
    times = np.arange(1, num_steps + 1) * dt
    target_c = c01c_seq.hotspot_temp_c

    width, height = 1150, 560
    px0, py0, pw, ph = 80.0, 115.0, 1020.0, 385.0
    y_max = 18.0
    x_min, x_max = 0.0, 2.0

    def to_xy(t_val: float, e_val: float) -> Tuple[float, float]:
        x = px0 + ((t_val - x_min) / (x_max - x_min)) * pw
        y = py0 + ph - ((e_val - 0.0) / y_max) * ph
        return x, y

    def poly(series_200: np.ndarray) -> str:
        return " ".join(f"{to_xy(times[k], float(series_200[k]))[0]:.2f},{to_xy(times[k], float(series_200[k]))[1]:.2f}" for k in range(num_steps))

    os3_mae_t = np.mean(np.abs(one_speed_preds["Case3_Joint_AB"] - target_c), axis=1)
    ts1_mae_t = np.mean(np.abs(two_speed_preds["Case1_A_then_B"] - target_c), axis=1)
    ts2_mae_t = np.mean(np.abs(two_speed_preds["Case2_B_then_A"] - target_c), axis=1)
    ts3_mae_t = np.mean(np.abs(two_speed_preds["Case3_Joint_AB"] - target_c), axis=1)
    ts3_max_t = np.max(np.abs(two_speed_preds["Case3_Joint_AB"] - target_c), axis=1)

    lines: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" style="background:#0f172a;font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;">',
        f'<text x="{width/2:.1f}" y="38" text-anchor="middle" fill="#f8fafc" font-size="21" font-weight="700">Unseen C-01C Instantaneous Error vs. Time — One-Speed vs. Two-Speed</text>',
        f'<text x="{width/2:.1f}" y="64" text-anchor="middle" fill="#94a3b8" font-size="13">8-Core Instantaneous Mean Absolute Error |T_pred(t) - T_HotSpot(t)| across t = 0.01..2.00 s</text>',
        f'<rect x="{px0:.1f}" y="{py0:.1f}" width="{pw:.1f}" height="{ph:.1f}" fill="#1e293b" stroke="#334155" stroke-width="1.2" rx="6"/>',
    ]

    legend = [
        ("1-Speed Case 3 (Joint) 8-Core MAE(t)", "#ef4444", "2.6", "none"),
        ("2-Speed Case 3 (Joint) 8-Core MAE(t)", "#22c55e", "2.6", "none"),
        ("2-Speed Case 1 (A→B) 8-Core MAE(t)", "#38bdf8", "1.8", "5,3"),
        ("2-Speed Case 2 (B→A) 8-Core MAE(t)", "#a855f7", "1.8", "3,3"),
        ("2-Speed Case 3 Max Core Error(t)", "#eab308", "1.6", "4,4"),
    ]
    lx = 60
    for label, color, sw, dash in legend:
        dash_attr = f' stroke-dasharray="{dash}"' if dash != "none" else ""
        lines.append(f'<line x1="{lx}" y1="88" x2="{lx+28}" y2="88" stroke="{color}" stroke-width="{sw}"{dash_attr}/>')
        lines.append(f'<text x="{lx+34}" y="93" fill="#e2e8f0" font-size="11.5" font-weight="600">{label}</text>')
        lx += 215

    for y_tick in range(0, 19, 2):
        _, gy = to_xy(0.0, float(y_tick))
        lines.append(f'<line x1="{px0:.1f}" y1="{gy:.1f}" x2="{px0+pw:.1f}" y2="{gy:.1f}" stroke="#334155" stroke-width="0.8" stroke-dasharray="3,3"/>')
        lines.append(f'<text x="{px0-8:.1f}" y="{gy+4:.1f}" text-anchor="end" fill="#94a3b8" font-size="11">{y_tick}°C</text>')

    for x_tick in [0.0, 0.1, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0]:
        gx, _ = to_xy(x_tick, 0.0)
        lines.append(f'<line x1="{gx:.1f}" y1="{py0:.1f}" x2="{gx:.1f}" y2="{py0+ph:.1f}" stroke="#334155" stroke-width="0.8" stroke-dasharray="3,3"/>')
        lines.append(f'<text x="{gx:.1f}" y="{py0+ph+20:.1f}" text-anchor="middle" fill="#94a3b8" font-size="11">{x_tick:.2f}s</text>')

    lines.append(f'<polyline fill="none" stroke="#ef4444" stroke-width="2.6" points="{poly(os3_mae_t)}"/>')
    lines.append(f'<polyline fill="none" stroke="#eab308" stroke-width="1.6" stroke-dasharray="4,4" points="{poly(ts3_max_t)}"/>')
    lines.append(f'<polyline fill="none" stroke="#38bdf8" stroke-width="1.8" stroke-dasharray="5,3" points="{poly(ts1_mae_t)}"/>')
    lines.append(f'<polyline fill="none" stroke="#a855f7" stroke-width="1.8" stroke-dasharray="3,3" points="{poly(ts2_mae_t)}"/>')
    lines.append(f'<polyline fill="none" stroke="#22c55e" stroke-width="2.6" points="{poly(ts3_mae_t)}"/>')

    lines.append("</svg>\n")
    svg_path.write_text("\n".join(lines), encoding="utf-8")


def plot_size_and_latency_comparison(
    one_speed_summary: Dict[str, object],
    two_speed_report: Dict[str, object],
    svg_path: Path,
) -> None:
    """
    Plot 5: Model Storage Size (Bytes) and 200-Step Prediction Latency (us) comparison
    between One-Speed, Two-Speed, and HotSpot 64x64 Grid Solver.
    """
    svg_path.parent.mkdir(parents=True, exist_ok=True)
    width, height = 1100, 520

    os_lat = float(one_speed_summary["models"]["Case3_Joint_AB"]["inference_benchmark_c01c"]["full_200_steps_median_us"])
    ts_lat = float(two_speed_report["models"]["Case3_Joint_AB"]["inference_benchmark_c01c"]["full_200_steps_median_us"])

    os_trans_b = int(one_speed_summary["storage_metrics"]["transient_only_raw_float64_bytes"])
    ts_trans_b = int(two_speed_report["storage_metrics"]["transient_only_raw_float64_bytes"])
    os_tot_b = int(one_speed_summary["storage_metrics"]["combined_runtime_raw_float64_bytes"])
    ts_tot_b = int(two_speed_report["storage_metrics"]["combined_runtime_raw_float64_bytes"])

    lines: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" style="background:#0f172a;font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;">',
        f'<text x="{width/2:.1f}" y="38" text-anchor="middle" fill="#f8fafc" font-size="21" font-weight="700">Model Storage Footprint &amp; 200-Step Prediction Latency (One-Speed vs. Two-Speed)</text>',
        f'<text x="{width/2:.1f}" y="64" text-anchor="middle" fill="#94a3b8" font-size="13">HotSpot C-01C Runtime: 460.40 s (460,402,290 µs) — Both predictors achieve &gt;1,100,000x speedup in &lt;1 KiB</text>',
    ]

    # Left panel: Latency (us); Right panel: Raw float64 storage (bytes)
    px1, py1, pw1, ph1 = 80.0, 115.0, 430.0, 340.0
    lines.append(f'<rect x="{px1}" y="{py1}" width="{pw1}" height="{ph1}" fill="#1e293b" stroke="#334155" stroke-width="1.2" rx="6"/>')
    lines.append(f'<text x="{px1+pw1/2}" y="{py1-12}" text-anchor="middle" fill="#f1f5f9" font-size="15" font-weight="700">200-Step Inference Latency (Median µs)</text>')

    lat_max = 500.0
    for y_t in range(0, 501, 100):
        gy = py1 + ph1 - (y_t / lat_max) * ph1
        lines.append(f'<line x1="{px1}" y1="{gy:.1f}" x2="{px1+pw1}" y2="{gy:.1f}" stroke="#334155" stroke-width="0.8" stroke-dasharray="3,3"/>')
        lines.append(f'<text x="{px1-8}" y="{gy+4:.1f}" text-anchor="end" fill="#94a3b8" font-size="11">{y_t} µs</text>')

    lat_bars = [
        ("One-Speed (Case 3)", os_lat, f"{os_lat:.1f} µs ({os_lat/200:.2f} µs/step)", "#38bdf8"),
        ("Two-Speed (Case 3)", ts_lat, f"{ts_lat:.1f} µs ({ts_lat/200:.2f} µs/step)", "#22c55e"),
    ]
    for i, (lbl, val, txt, col) in enumerate(lat_bars):
        bx = px1 + 75 + i * 165
        bh = (val / lat_max) * ph1
        by = py1 + ph1 - bh
        lines.append(f'<rect x="{bx}" y="{by:.1f}" width="110" height="{bh:.1f}" fill="{col}" rx="4"/>')
        lines.append(f'<text x="{bx+55}" y="{by-10:.1f}" text-anchor="middle" fill="#f8fafc" font-size="12" font-weight="700">{txt}</text>')
        lines.append(f'<text x="{bx+55}" y="{py1+ph1+24}" text-anchor="middle" fill="#e2e8f0" font-size="12.5" font-weight="600">{lbl}</text>')

    # Right panel: Storage (Bytes)
    px2, py2, pw2, ph2 = 590.0, 115.0, 440.0, 340.0
    lines.append(f'<rect x="{px2}" y="{py2}" width="{pw2}" height="{ph2}" fill="#1e293b" stroke="#334155" stroke-width="1.2" rx="6"/>')
    lines.append(f'<text x="{px2+pw2/2}" y="{py2-12}" text-anchor="middle" fill="#f1f5f9" font-size="15" font-weight="700">Raw float64 Model Size (Bytes)</text>')

    sz_max = 800.0
    for y_t in range(0, 801, 200):
        gy = py2 + ph2 - (y_t / sz_max) * ph2
        lines.append(f'<line x1="{px2}" y1="{gy:.1f}" x2="{px2+pw2}" y2="{gy:.1f}" stroke="#334155" stroke-width="0.8" stroke-dasharray="3,3"/>')
        lines.append(f'<text x="{px2-8}" y="{gy+4:.1f}" text-anchor="end" fill="#94a3b8" font-size="11">{y_t} B</text>')

    sz_bars = [
        ("1-Speed Transient", os_trans_b, "64 B (8 params)", "#38bdf8"),
        ("2-Speed Transient", ts_trans_b, "192 B (24 params)", "#22c55e"),
        ("1-Speed + R Matrix", os_tot_b, "576 B (72 params)", "#818cf8"),
        ("2-Speed + R Matrix", ts_tot_b, "704 B (88 params)", "#34d399"),
    ]
    for i, (lbl, val, txt, col) in enumerate(sz_bars):
        bx = px2 + 28 + i * 100
        bh = (val / sz_max) * ph2
        by = py2 + ph2 - bh
        lines.append(f'<rect x="{bx}" y="{by:.1f}" width="76" height="{bh:.1f}" fill="{col}" rx="4"/>')
        lines.append(f'<text x="{bx+38}" y="{by-8:.1f}" text-anchor="middle" fill="#f8fafc" font-size="11" font-weight="700">{txt}</text>')
        lines.append(f'<text x="{bx+38}" y="{py2+ph2+22}" text-anchor="middle" fill="#e2e8f0" font-size="11" font-weight="600">{lbl}</text>')

    lines.append("</svg>\n")
    svg_path.write_text("\n".join(lines), encoding="utf-8")


def run_two_speed_c01c_unseen_evaluation() -> Dict[str, object]:
    """
    Execute the complete frozen two-speed unseen evaluation on C-01C and compare against one-speed.
    """
    if not C01C_PTRACE_PATH.is_file():
        raise FileNotFoundError(f"Missing C-01C power trace: {C01C_PTRACE_PATH}")
    if not C01C_TTRACE_PATH.is_file():
        raise FileNotFoundError(f"Missing C-01C HotSpot temperature trace: {C01C_TTRACE_PATH}")

    r_data = load_resistance_matrix()

    # =========================================================================
    # STEP 1: STRICT TARGET ISOLATION — PREDICT USING ONLY C-01C PTRACE & F[0]=S[0]=0
    # =========================================================================
    power_c01c_only = load_ptrace_active_cores(C01C_PTRACE_PATH, r_data.core_names)
    if power_c01c_only.shape != (EXPECTED_NUM_STEPS, len(r_data.core_names)):
        raise ValueError(f"Unexpected C-01C power shape: {power_c01c_only.shape}")

    models_by_case: Dict[str, TwoSpeedModel] = {}
    predictions_by_case: Dict[str, np.ndarray] = {}
    inference_benchmarks_by_case: Dict[str, Dict[str, float]] = {}
    param_hashes: Dict[str, str] = {}

    for case_key, json_path in FROZEN_PARAM_FILES.items():
        if not json_path.is_file():
            raise FileNotFoundError(f"Missing frozen parameter file: {json_path}")
        param_hashes[case_key] = compute_sha256(json_path)
        model = load_model_from_json(json_path, r_data.matrix_k_per_w)
        models_by_case[case_key] = model

        pred_c = model.predict_sequence_c(power_c01c_only, init_fast_c=0.0, init_slow_c=0.0)
        if pred_c.shape != (EXPECTED_NUM_STEPS, len(r_data.core_names)) or not np.all(np.isfinite(pred_c)):
            raise ValueError(f"Invalid prediction output for {case_key}")
        predictions_by_case[case_key] = pred_c
        inference_benchmarks_by_case[case_key] = benchmark_inference_200_steps(
            model, power_c01c_only
        )

    # =========================================================================
    # STEP 2: LOAD HOTSPOT C-01C GROUND TRUTH & READ-ONLY ONE-SPEED RESULTS
    # =========================================================================
    c01c_seq = load_transient_sequence(
        experiment_id="C-01C",
        ptrace_path=C01C_PTRACE_PATH,
        ttrace_path=C01C_TTRACE_PATH,
    )
    if not np.allclose(c01c_seq.power_w, power_c01c_only, atol=0.0, rtol=0.0):
        raise ValueError("Power trace mismatch between prediction loader and sequence validator")

    step5a_summary = json.loads((REPORTS_DIR / "two_speed_calibration_summary.json").read_text(encoding="utf-8"))
    step5a_map = {
        "Case1_A_then_B": step5a_summary["case1_final_A_then_B"]["evaluation"],
        "Case2_B_then_A": step5a_summary["case2_final_B_then_A"]["evaluation"],
        "Case3_Joint_AB": step5a_summary["case3_final_joint_AB"]["evaluation"],
    }

    one_speed_c01c_summary = json.loads(ONE_SPEED_C01C_SUMMARY_PATH.read_text(encoding="utf-8"))
    one_speed_preds = _load_one_speed_c01c_predictions(c01c_seq.core_names)

    # =========================================================================
    # STEP 3: SAVE PREDICTIONS & COMPUTE METRICS
    # =========================================================================
    C01C_PREDS_DIR.mkdir(parents=True, exist_ok=True)
    C01C_REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    case_evaluations: Dict[str, Dict[str, object]] = {}
    for case_key, pred_c in predictions_by_case.items():
        save_predicted_traces(
            pred_c=pred_c,
            target_c=c01c_seq.hotspot_temp_c,
            core_names=c01c_seq.core_names,
            dt_seconds=c01c_seq.dt_seconds,
            csv_path=C01C_PREDS_DIR / f"{case_key}_on_c01c.csv",
            ttrace_kelvin_path=C01C_PREDS_DIR / f"{case_key}_on_c01c.ttrace",
        )
        metrics = compute_detailed_unseen_metrics(
            pred_c=pred_c,
            target_c=c01c_seq.hotspot_temp_c,
            core_names=c01c_seq.core_names,
            dt_seconds=c01c_seq.dt_seconds,
        )
        train_ev = step5a_map[case_key]
        os_m = one_speed_c01c_summary["models"][case_key]["unseen_c01c_metrics"]
        os_inf = one_speed_c01c_summary["models"][case_key]["inference_benchmark_c01c"]

        case_evaluations[case_key] = {
            "parameter_file": str(FROZEN_PARAM_FILES[case_key]),
            "parameter_sha256": param_hashes[case_key],
            "beta": models_by_case[case_key].beta.tolist(),
            "tau_fast_seconds": models_by_case[case_key].tau_fast_seconds.tolist(),
            "tau_slow_seconds": models_by_case[case_key].tau_slow_seconds.tolist(),
            "alpha_fast": models_by_case[case_key].alpha_fast.tolist(),
            "alpha_slow": models_by_case[case_key].alpha_slow.tolist(),
            "unseen_c01c_metrics": metrics,
            "inference_benchmark_c01c": inference_benchmarks_by_case[case_key],
            "training_vs_unseen_comparison": {
                "train_c01a_rmse_c": train_ev["c01a_metrics"]["rmse_c"],
                "train_c01a_mae_c": train_ev["c01a_metrics"]["mae_c"],
                "train_c01a_max_error_c": train_ev["c01a_metrics"]["max_error_c"],
                "train_c01b_rmse_c": train_ev["c01b_metrics"]["rmse_c"],
                "train_c01b_mae_c": train_ev["c01b_metrics"]["mae_c"],
                "train_c01b_max_error_c": train_ev["c01b_metrics"]["max_error_c"],
                "train_combined_rmse_c": train_ev["combined_rmse_c"],
                "unseen_c01c_mse_c2": metrics["mse_loss_c2"],
                "unseen_c01c_rmse_c": metrics["rmse_c"],
                "unseen_c01c_mae_c": metrics["mae_c"],
                "unseen_c01c_max_error_c": metrics["max_error_c"],
            },
            "vs_one_speed_on_c01c": {
                "one_speed_mse_c2": os_m["mse_loss_c2"],
                "two_speed_mse_c2": metrics["mse_loss_c2"],
                "mse_reduction_factor": os_m["mse_loss_c2"] / metrics["mse_loss_c2"],
                "one_speed_rmse_c": os_m["rmse_c"],
                "two_speed_rmse_c": metrics["rmse_c"],
                "rmse_reduction_factor": os_m["rmse_c"] / metrics["rmse_c"],
                "rmse_absolute_improvement_c": os_m["rmse_c"] - metrics["rmse_c"],
                "one_speed_mae_c": os_m["mae_c"],
                "two_speed_mae_c": metrics["mae_c"],
                "mae_reduction_factor": os_m["mae_c"] / metrics["mae_c"],
                "mae_absolute_improvement_c": os_m["mae_c"] - metrics["mae_c"],
                "one_speed_max_error_c": os_m["max_error_c"],
                "two_speed_max_error_c": metrics["max_error_c"],
                "max_error_reduction_factor": os_m["max_error_c"] / metrics["max_error_c"],
                "max_error_absolute_improvement_c": os_m["max_error_c"] - metrics["max_error_c"],
                "one_speed_median_latency_us": os_inf["full_200_steps_median_us"],
                "two_speed_median_latency_us": inference_benchmarks_by_case[case_key]["full_200_steps_median_us"],
            },
        }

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
        "model_architecture": "two_speed_discrete_transient_8core",
        "core_names": list(c01c_seq.core_names),
        "storage_metrics": step5a_summary["storage_metrics"],
        "one_speed_storage_metrics": one_speed_c01c_summary["storage_metrics"],
        "ranking_on_unseen_c01c": {
            "by_rmse_and_mse": ranked_by_rmse,
            "by_mae": ranked_by_mae,
        },
        "models": case_evaluations,
    }

    # Save JSON, CSVs, and 5 SVG plots
    (C01C_REPORTS_DIR / "two_speed_c01c_unseen_summary.json").write_text(
        json.dumps(full_report, indent=2) + "\n", encoding="utf-8"
    )
    _write_overall_csv(full_report, C01C_REPORTS_DIR / "c01c_two_speed_overall_comparison.csv")
    _write_per_core_csv(full_report, C01C_REPORTS_DIR / "c01c_two_speed_per_core_errors.csv")
    _write_time_window_csv(full_report, C01C_REPORTS_DIR / "c01c_two_speed_time_window_errors.csv")

    plot_8core_hotspot_vs_onespeed_vs_twospeed(
        c01c_seq,
        one_speed_preds,
        predictions_by_case,
        C01C_REPORTS_DIR / "plot1_8core_hotspot_vs_onespeed_vs_twospeed.svg",
    )
    plot_overall_rmse_and_mae_bars(
        one_speed_c01c_summary,
        full_report,
        C01C_REPORTS_DIR / "plot2_overall_rmse_and_mae_bars.svg",
    )
    plot_per_core_rmse_comparison(
        one_speed_c01c_summary,
        full_report,
        C01C_REPORTS_DIR / "plot3_per_core_rmse_comparison.svg",
    )
    plot_error_versus_time_curves(
        c01c_seq,
        one_speed_preds,
        predictions_by_case,
        C01C_REPORTS_DIR / "plot4_error_versus_time_curves.svg",
    )
    plot_size_and_latency_comparison(
        one_speed_c01c_summary,
        full_report,
        C01C_REPORTS_DIR / "plot5_model_size_and_latency_comparison.svg",
    )

    return full_report


def _write_overall_csv(report: Dict[str, object], csv_path: Path) -> None:
    headers = [
        "model_case",
        "two_speed_c01c_mse_c2",
        "two_speed_c01c_rmse_c",
        "two_speed_c01c_mae_c",
        "two_speed_c01c_max_error_c",
        "max_error_core",
        "max_error_step_1based",
        "max_error_time_s",
        "one_speed_c01c_rmse_c",
        "one_speed_c01c_mae_c",
        "one_speed_c01c_max_error_c",
        "rmse_reduction_factor_vs_1speed",
        "mae_reduction_factor_vs_1speed",
        "max_err_reduction_factor_vs_1speed",
        "train_c01a_rmse_c",
        "train_c01b_rmse_c",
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
            tc = data["training_vs_unseen_comparison"]
            cmp1 = data["vs_one_speed_on_c01c"]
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
                f"{cmp1['one_speed_rmse_c']:.6f}",
                f"{cmp1['one_speed_mae_c']:.6f}",
                f"{cmp1['one_speed_max_error_c']:.6f}",
                f"{cmp1['rmse_reduction_factor']:.4f}",
                f"{cmp1['mae_reduction_factor']:.4f}",
                f"{cmp1['max_error_reduction_factor']:.4f}",
                f"{tc['train_c01a_rmse_c']:.6f}",
                f"{tc['train_c01b_rmse_c']:.6f}",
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
        "beta",
        "tau_fast_seconds",
        "tau_slow_seconds",
        "two_speed_rmse_c",
        "two_speed_mae_c",
        "two_speed_max_error_c",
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
            betas = data["beta"]
            tfs = data["tau_fast_seconds"]
            tss = data["tau_slow_seconds"]
            pc = data["unseen_c01c_metrics"]["per_core_detailed"]
            for i, c_name in enumerate(report["core_names"]):
                cm = pc[c_name]
                writer.writerow([
                    case_key,
                    c_name,
                    f"{betas[i]:.8f}",
                    f"{tfs[i]:.8f}",
                    f"{tss[i]:.6f}",
                    f"{cm['rmse_c']:.6f}",
                    f"{cm['mae_c']:.6f}",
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
    rep = run_two_speed_c01c_unseen_evaluation()
    print("Frozen Two-Speed C-01C unseen evaluation completed successfully.")
    for case_key, d in rep["models"].items():
        m = d["unseen_c01c_metrics"]
        loc = m["max_error_location"]
        cmp1 = d["vs_one_speed_on_c01c"]
        print(
            f"{case_key:<16} | MSE={m['mse_loss_c2']:.4f} | RMSE={m['rmse_c']:.4f}°C "
            f"({cmp1['rmse_reduction_factor']:.2f}x vs 1-speed) | MAE={m['mae_c']:.4f}°C "
            f"({cmp1['mae_reduction_factor']:.2f}x vs 1-speed) | MaxErr={m['max_error_c']:.4f}°C "
            f"({cmp1['max_error_reduction_factor']:.2f}x vs 1-speed; at {loc['core_name']}, step {loc['step_1based']}, t={loc['time_s']:.2f}s)"
        )
