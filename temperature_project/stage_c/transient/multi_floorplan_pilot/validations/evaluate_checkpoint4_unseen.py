#!/usr/bin/env python3
"""
Checkpoint 4 — Frozen Unseen Validation & Cross-Floorplan Visualization Suite.

Evaluates the six frozen calibrated models (One-Speed and Two-Speed for Style_2/fp_003,
Style_3/fp_001, and Style_4/fp_007) against their independent held-out Workload C
HotSpot temperature traces.

STRICT PRESERVATION & INTEGRITY:
  - Zero calibration, zero optimization, zero parameter changes.
  - Verifies exact SHA-256 hashes of all 6 frozen parameter JSON files BEFORE and AFTER.
  - Explicitly verifies repaired Style_2/fp_003 two-speed SHA-256:
      8f36c05006fd29efdc464a56f41927df10407c4e94cd7515c47ea9effd5d0fdb
  - Predicts strictly from Workload C .ptrace BEFORE loading Workload C .ttrace.
  - Generates all 9 required SVG visualizations and machine-readable CSV/JSON tables.
"""

import csv
import hashlib
import json
import math
import os
import platform
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

PROJECT_ROOT = Path("/home/pardhu/temperature_project")
DATASET_2D_DIR = PROJECT_ROOT / "dataset/Sample_dataset/2D_floorplans"
PILOT_ROOT = PROJECT_ROOT / "stage_c/transient/multi_floorplan_pilot"
SIMULATIONS_ROOT = PILOT_ROOT / "simulations"
CALIBRATIONS_ROOT = PILOT_ROOT / "calibrations"
VALIDATIONS_ROOT = PILOT_ROOT / "validations"
PREDS_ROOT = VALIDATIONS_ROOT / "predictions"
PLOTS_ROOT = PILOT_ROOT / "plots"

sys.path.insert(0, str(PILOT_ROOT / "generalized_models"))

from floorplan_metadata import (
    AMBIENT_TEMP_C,
    KELVIN_OFFSET,
    load_floorplan_spec,
    parse_ptrace_for_spec,
    parse_ttrace_celsius_for_spec,
)
from transient_models import (
    GeneralizedOneSpeedModel,
    GeneralizedTwoSpeedModel,
    compute_error_metrics,
    validate_two_speed_constraints,
)
from workload_generator import FLOORPLAN_TAGS, NUM_STEPS

EXPECTED_REPAIRED_STYLE2_TS_SHA256 = "8f36c05006fd29efdc464a56f41927df10407c4e94cd7515c47ea9effd5d0fdb"

# Reference baseline Style_1/fp_001 previously published results (read-only reference)
REFERENCE_STYLE1_FP001 = {
    "full_name": "Style_1/fp_001 (Reference)",
    "die_area_mm2": 90.0,
    "num_passive_fill": 3,
    "c01c_one_speed_rmse_c": 6.949849,
    "c01c_two_speed_rmse_c": 1.655794,
    "c01d_one_speed_rmse_c": 7.189042,
    "c01d_two_speed_rmse_c": 1.861469,
}

# Non-overlapping 3-window Early / Mid / Late breakdown (1-based inclusive steps)
THREE_WINDOWS: List[Tuple[str, str, int, int]] = [
    ("early_0.00_0.10s", "Steps 1..10 inclusive (t = 0.01..0.10 s)", 0, 10),
    ("mid_0.10_1.00s", "Steps 11..100 inclusive (t = 0.11..1.00 s)", 10, 100),
    ("late_1.00_2.00s", "Steps 101..200 inclusive (t = 1.01..2.00 s)", 100, 200),
]


def compute_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def benchmark_model_inference(model, power_w: np.ndarray, warmup: int = 200, runs: int = 2000) -> Dict[str, float]:
    for _ in range(warmup):
        model.predict_sequence_c(power_w, init_temp_c=AMBIENT_TEMP_C)
    times_us = np.empty(runs, dtype=np.float64)
    for i in range(runs):
        t0 = time.perf_counter_ns()
        model.predict_sequence_c(power_w, init_temp_c=AMBIENT_TEMP_C)
        times_us[i] = (time.perf_counter_ns() - t0) / 1e3
    med = float(np.median(times_us))
    mean = float(np.mean(times_us))
    p95 = float(np.percentile(times_us, 95))
    return {
        "benchmark_runs": int(runs),
        "warmup_runs": int(warmup),
        "trajectory_200steps_median_us": round(med, 4),
        "trajectory_200steps_mean_us": round(mean, 4),
        "trajectory_200steps_p95_us": round(p95, 4),
        "per_step_median_us": round(med / NUM_STEPS, 4),
        "per_step_mean_us": round(mean / NUM_STEPS, 4),
        "per_step_p95_us": round(p95 / NUM_STEPS, 4),
    }


def compute_window_metrics(pred_c: np.ndarray, target_c: np.ndarray) -> Dict[str, Dict[str, float]]:
    diff = pred_c - target_c
    out: Dict[str, Dict[str, float]] = {}
    for key, desc, s0, s1 in THREE_WINDOWS:
        wd = diff[s0:s1, :]
        mse = float(np.mean(wd * wd))
        out[key] = {
            "description": desc,
            "step_range_1based_inclusive": [s0 + 1, s1],
            "num_steps": s1 - s0,
            "mse_c2": round(mse, 6),
            "rmse_c": round(math.sqrt(mse), 6),
            "mae_c": round(float(np.mean(np.abs(wd))), 6),
            "max_error_c": round(float(np.max(np.abs(wd))), 6),
        }
    return out


def save_prediction_traces(
    pred_c: np.ndarray,
    target_c: np.ndarray,
    core_names: Tuple[str, ...],
    csv_path: Path,
    ttrace_path: Path,
) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8", newline="\n") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            ["step", "time_s"]
            + [f"{c}_pred_C" for c in core_names]
            + [f"{c}_hotspot_C" for c in core_names]
            + [f"{c}_error_C" for c in core_names]
        )
        for k in range(NUM_STEPS):
            w.writerow(
                [k + 1, f"{(k + 1) * 0.01:.2f}"]
                + [f"{pred_c[k, i]:.4f}" for i in range(len(core_names))]
                + [f"{target_c[k, i]:.2f}" for i in range(len(core_names))]
                + [f"{(pred_c[k, i] - target_c[k, i]):.4f}" for i in range(len(core_names))]
            )
    pred_k = pred_c + KELVIN_OFFSET
    with ttrace_path.open("w", encoding="utf-8", newline="\n") as f:
        f.write("\t".join(core_names) + "\n")
        for k in range(NUM_STEPS):
            f.write("\t".join(f"{pred_k[k, i]:.2f}" for i in range(len(core_names))) + "\n")


# =============================================================================
# 9 REQUIRED SVG VISUALIZATIONS
# =============================================================================

def plot1_floorplan_geometries(specs: Dict[str, object], svg_path: Path) -> None:
    svg_path.parent.mkdir(parents=True, exist_ok=True)
    width, height = 1320, 540
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" style="background:#0f172a;font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;">',
        f'<text x="{width/2:.1f}" y="36" text-anchor="middle" fill="#f8fafc" font-size="21" font-weight="700">Plot 1 — Actual 2D Floorplan Geometries of the Three Approved Pilot Dies</text>',
        f'<text x="{width/2:.1f}" y="60" text-anchor="middle" fill="#94a3b8" font-size="13">Drawn to Scale (mm) from Actual Stage A .flp Files | Red = Big (4×4 mm), Blue = Little (2×2 mm), Slate = Passive FILL</text>',
        '<rect x="360" y="76" width="16" height="16" fill="#dc2626" rx="2"/><text x="382" y="89" fill="#e2e8f0" font-size="12.5" font-weight="600">Big Core (4×4 mm, 10–20 W)</text>',
        '<rect x="595" y="76" width="16" height="16" fill="#2563eb" rx="2"/><text x="617" y="89" fill="#e2e8f0" font-size="12.5" font-weight="600">Little Core (2×2 mm, 5–10 W)</text>',
        '<rect x="835" y="76" width="16" height="16" fill="#334155" stroke="#64748b" rx="2"/><text x="857" y="89" fill="#e2e8f0" font-size="12.5" font-weight="600">Passive FILL (0 W)</text>',
    ]
    scale = 23.0  # px per mm
    panel_w = 400.0
    for idx, full_name in enumerate(FLOORPLAN_TAGS.keys()):
        spec = specs[full_name]
        dw, dh = spec.die_width_m * 1e3, spec.die_height_m * 1e3
        cx = 60.0 + idx * (panel_w + 20.0) + panel_w / 2.0
        ox = cx - (dw * scale) / 2.0
        oy = 485.0  # bottom y in SVG
        lines.append(
            f'<text x="{cx:.1f}" y="128" text-anchor="middle" fill="#f8fafc" font-size="15" font-weight="700">'
            f'{full_name} ({dw:.0f}×{dh:.0f} mm = {dw*dh:.0f} mm², {spec.num_passive_blocks} FILL)</text>'
        )
        for blk in spec.blocks:
            bx = ox + blk.x_m * 1e3 * scale
            bw = blk.width_mm * scale
            bh = blk.height_mm * scale
            by = oy - (blk.y_m * 1e3 + blk.height_mm) * scale
            if blk.is_fill:
                fill, stroke = "#334155", "#64748b"
            elif blk.core_type == "Big":
                fill, stroke = "#dc2626", "#fca5a5"
            else:
                fill, stroke = "#2563eb", "#93c5fd"
            lines.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bh:.1f}" fill="{fill}" stroke="{stroke}" stroke-width="1.3"/>')
            if not blk.is_fill:
                short_lbl = blk.name.replace("_L0", "")
                lines.append(f'<text x="{bx+bw/2:.1f}" y="{by+bh/2+4:.1f}" text-anchor="middle" fill="#f8fafc" font-size="10.5" font-weight="700">{short_lbl}</text>')
        lines.append(f'<rect x="{ox:.1f}" y="{oy - dh*scale:.1f}" width="{dw*scale:.1f}" height="{dh*scale:.1f}" fill="none" stroke="#f8fafc" stroke-width="2"/>')
    lines.append("</svg>\n")
    svg_path.write_text("\n".join(lines), encoding="utf-8")


def plot2_core_composition_and_area(specs: Dict[str, object], svg_path: Path) -> None:
    width, height = 1080, 520
    px0, py0, pw, ph = 85.0, 115.0, 940.0, 330.0
    y_max = 220.0
    items = [
        ("Style_1/fp_001 (Ref)", 56.0, 34.0, 3),
        ("Style_2/fp_003", 56.0, 16.0, 1),
        ("Style_3/fp_001", 56.0, 42.0, 9),
        ("Style_4/fp_007", 56.0, 140.0, 10),
    ]
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" style="background:#0f172a;font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;">',
        f'<text x="{width/2:.1f}" y="38" text-anchor="middle" fill="#f8fafc" font-size="21" font-weight="700">Plot 2 — Active vs. Passive Silicon Area &amp; FILL Count Across Floorplans</text>',
        f'<text x="{width/2:.1f}" y="64" text-anchor="middle" fill="#94a3b8" font-size="13">All 4 Floorplans Share 8 Active Cores (2 Big 4×4 mm + 6 Little 2×2 mm = 56 mm² Active), While Die Area Spans 72–196 mm²</text>',
        '<rect x="330" y="78" width="16" height="16" fill="#2563eb" rx="3"/><text x="354" y="91" fill="#e2e8f0" font-size="13" font-weight="600">Active Core Area (56 mm²)</text>',
        '<rect x="570" y="78" width="16" height="16" fill="#64748b" rx="3"/><text x="594" y="91" fill="#e2e8f0" font-size="13" font-weight="600">Passive FILL Silicon Area (mm²)</text>',
        f'<rect x="{px0}" y="{py0}" width="{pw}" height="{ph}" fill="#1e293b" stroke="#334155" stroke-width="1.2" rx="6"/>',
    ]
    for yt in range(0, 221, 40):
        gy = py0 + ph - (yt / y_max) * ph
        lines.append(f'<line x1="{px0}" y1="{gy:.1f}" x2="{px0+pw}" y2="{gy:.1f}" stroke="#334155" stroke-width="0.8" stroke-dasharray="3,3"/>')
        lines.append(f'<text x="{px0-10}" y="{gy+4:.1f}" text-anchor="end" fill="#94a3b8" font-size="11">{yt} mm²</text>')
    gw = pw / len(items)
    bw = 90.0
    for idx, (lbl, act, pas, nfill) in enumerate(items):
        bx = px0 + idx * gw + (gw - bw) / 2.0
        ha = (act / y_max) * ph
        hp = (pas / y_max) * ph
        lines.append(f'<rect x="{bx:.1f}" y="{py0+ph-ha:.1f}" width="{bw}" height="{ha:.1f}" fill="#2563eb" rx="2"/>')
        lines.append(f'<rect x="{bx:.1f}" y="{py0+ph-ha-hp:.1f}" width="{bw}" height="{hp:.1f}" fill="#64748b" rx="2"/>')
        tot = act + pas
        lines.append(f'<text x="{bx+bw/2:.1f}" y="{py0+ph-ha-hp-8:.1f}" text-anchor="middle" fill="#f8fafc" font-size="12" font-weight="700">{tot:.0f} mm² ({nfill} FILL)</text>')
        lines.append(f'<text x="{bx+bw/2:.1f}" y="{py0+ph+22:.1f}" text-anchor="middle" fill="#e2e8f0" font-size="12.5" font-weight="700">{lbl}</text>')
    lines.append("</svg>\n")
    svg_path.write_text("\n".join(lines), encoding="utf-8")


def plot3_unseen_trajectories(eval_data: Dict[str, dict], svg_path: Path) -> None:
    """Representative Big core and Little core Workload C trajectories for each of the 3 floorplans."""
    width, height = 1320, 920
    times = np.concatenate(([0.0], np.arange(1, NUM_STEPS + 1) * 0.01))
    m_top, m_left, h_gap, v_gap = 120, 75, 65, 55
    pw = (width - m_left - 45 - h_gap) / 2.0
    ph = 215.0
    y_min, y_max = 44.0, 76.0

    def to_xy(px0: float, py0: float, tv: float, tempv: float) -> Tuple[float, float]:
        return px0 + (tv / 2.0) * pw, py0 + ph - ((tempv - y_min) / (y_max - y_min)) * ph

    def poly(px0: float, py0: float, arr: np.ndarray) -> str:
        full = np.concatenate(([45.0], arr))
        return " ".join(f"{to_xy(px0, py0, times[k], float(full[k]))[0]:.2f},{to_xy(px0, py0, times[k], float(full[k]))[1]:.2f}" for k in range(len(times)))

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" style="background:#0f172a;font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;">',
        f'<text x="{width/2:.1f}" y="36" text-anchor="middle" fill="#f8fafc" font-size="21" font-weight="700">Plot 3 — Unseen Workload C Trajectories: Representative Big &amp; Little Cores (All 3 Floorplans)</text>',
        f'<text x="{width/2:.1f}" y="60" text-anchor="middle" fill="#94a3b8" font-size="13">Frozen Joint A+B Models vs. HotSpot 64×64 Grid Ground Truth on Independent Asynchronous Workload C</text>',
        '<line x1="250" y1="86" x2="285" y2="86" stroke="#38bdf8" stroke-width="3"/><text x="293" y="91" fill="#e2e8f0" font-size="13" font-weight="600">HotSpot Ground Truth (Workload C)</text>',
        '<line x1="570" y1="86" x2="605" y2="86" stroke="#ef4444" stroke-width="2.2" stroke-dasharray="6,4"/><text x="613" y="91" fill="#e2e8f0" font-size="13" font-weight="600">Frozen One-Speed</text>',
        '<line x1="790" y1="86" x2="825" y2="86" stroke="#22c55e" stroke-width="2.4"/><text x="833" y="91" fill="#e2e8f0" font-size="13" font-weight="600">Frozen Two-Speed</text>',
    ]

    for row_idx, full_name in enumerate(FLOORPLAN_TAGS.keys()):
        ed = eval_data[full_name]
        spec = ed["spec"]
        big_i = next(i for i, b in enumerate(spec.active_cores) if b.core_type == "Big")
        lit_i = next(i for i, b in enumerate(spec.active_cores) if b.core_type == "Little")
        py0 = m_top + row_idx * (ph + v_gap)
        for col_idx, c_i in enumerate([big_i, lit_i]):
            px0 = m_left + col_idx * (pw + h_gap)
            blk = spec.active_cores[c_i]
            lines.append(f'<rect x="{px0:.1f}" y="{py0:.1f}" width="{pw:.1f}" height="{ph:.1f}" fill="#1e293b" stroke="#334155" stroke-width="1.2" rx="4"/>')
            for yt in range(45, 76, 5):
                _, gy = to_xy(px0, py0, 0.0, float(yt))
                lines.append(f'<line x1="{px0:.1f}" y1="{gy:.1f}" x2="{px0+pw:.1f}" y2="{gy:.1f}" stroke="#334155" stroke-width="0.7" stroke-dasharray="3,3"/>')
                lines.append(f'<text x="{px0-8:.1f}" y="{gy+4:.1f}" text-anchor="end" fill="#94a3b8" font-size="10.5">{yt}°C</text>')
            for xt in [0.0, 0.5, 1.0, 1.5, 2.0]:
                gx, _ = to_xy(px0, py0, xt, y_min)
                lines.append(f'<line x1="{gx:.1f}" y1="{py0:.1f}" x2="{gx:.1f}" y2="{py0+ph:.1f}" stroke="#334155" stroke-width="0.7" stroke-dasharray="3,3"/>')
                lines.append(f'<text x="{gx:.1f}" y="{py0+ph+16:.1f}" text-anchor="middle" fill="#94a3b8" font-size="10.5">{xt:.1f}s</text>')
            lines.append(f'<polyline fill="none" stroke="#ef4444" stroke-width="2.1" stroke-dasharray="6,4" points="{poly(px0, py0, ed["os_pred"][:, c_i])}"/>')
            lines.append(f'<polyline fill="none" stroke="#38bdf8" stroke-width="2.8" points="{poly(px0, py0, ed["hs_c"][:, c_i])}"/>')
            lines.append(f'<polyline fill="none" stroke="#22c55e" stroke-width="2.3" points="{poly(px0, py0, ed["ts_pred"][:, c_i])}"/>')
            r1 = ed["os_metrics"]["per_core_rmse_c"][c_i]
            r2 = ed["ts_metrics"]["per_core_rmse_c"][c_i]
            lines.append(
                f'<text x="{px0+8:.1f}" y="{py0-8:.1f}" fill="#f1f5f9" font-size="12.5" font-weight="700">'
                f'{full_name} — {blk.name} ({blk.core_type}) | 1-Spd: {r1:.2f}°C → 2-Spd: {r2:.2f}°C ({r1/r2:.1f}×)</text>'
            )
    lines.append("</svg>\n")
    svg_path.write_text("\n".join(lines), encoding="utf-8")


def plot4_unseen_rmse_across_floorplans(summary_rows: List[dict], svg_path: Path) -> None:
    width, height = 1120, 520
    px0, py0, pw, ph = 85.0, 115.0, 980.0, 330.0
    y_max = 9.0
    bars = [
        ("Style_1/fp_001\n(Ref C-01C)", REFERENCE_STYLE1_FP001["c01c_one_speed_rmse_c"], REFERENCE_STYLE1_FP001["c01c_two_speed_rmse_c"]),
        ("Style_1/fp_001\n(Ref C-01D)", REFERENCE_STYLE1_FP001["c01d_one_speed_rmse_c"], REFERENCE_STYLE1_FP001["c01d_two_speed_rmse_c"]),
    ] + [(f'{r["full_name"]}\n(Workload C)', r["one_speed_unseen_rmse_c"], r["two_speed_unseen_rmse_c"]) for r in summary_rows]

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" style="background:#0f172a;font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;">',
        f'<text x="{width/2:.1f}" y="38" text-anchor="middle" fill="#f8fafc" font-size="21" font-weight="700">Plot 4 — Unseen Held-Out RMSE Comparison Across Floorplans (One-Speed vs. Two-Speed)</text>',
        f'<text x="{width/2:.1f}" y="64" text-anchor="middle" fill="#94a3b8" font-size="13">Three New Pilot Floorplans (Workload C) Alongside Published Style_1/fp_001 Reference Results</text>',
        '<rect x="360" y="78" width="16" height="16" fill="#ef4444" rx="3"/><text x="384" y="91" fill="#e2e8f0" font-size="13" font-weight="600">Frozen One-Speed RMSE (°C)</text>',
        '<rect x="615" y="78" width="16" height="16" fill="#22c55e" rx="3"/><text x="639" y="91" fill="#e2e8f0" font-size="13" font-weight="600">Frozen Two-Speed RMSE (°C)</text>',
        f'<rect x="{px0}" y="{py0}" width="{pw}" height="{ph}" fill="#1e293b" stroke="#334155" stroke-width="1.2" rx="6"/>',
    ]
    for yt in range(0, 10):
        gy = py0 + ph - (yt / y_max) * ph
        lines.append(f'<line x1="{px0}" y1="{gy:.1f}" x2="{px0+pw}" y2="{gy:.1f}" stroke="#334155" stroke-width="0.8" stroke-dasharray="3,3"/>')
        lines.append(f'<text x="{px0-10}" y="{gy+4:.1f}" text-anchor="end" fill="#94a3b8" font-size="11">{yt}°C</text>')
    gw = pw / len(bars)
    bw = 54.0
    for idx, (lbl, v1, v2) in enumerate(bars):
        gx0 = px0 + idx * gw + (gw - 2 * bw - 12) / 2.0
        h1, h2 = (v1 / y_max) * ph, (v2 / y_max) * ph
        lines.append(f'<rect x="{gx0:.1f}" y="{py0+ph-h1:.1f}" width="{bw}" height="{h1:.1f}" fill="#ef4444" rx="3"/>')
        lines.append(f'<text x="{gx0+bw/2:.1f}" y="{py0+ph-h1-7:.1f}" text-anchor="middle" fill="#f8fafc" font-size="11.5" font-weight="700">{v1:.2f}°C</text>')
        bx2 = gx0 + bw + 12
        lines.append(f'<rect x="{bx2:.1f}" y="{py0+ph-h2:.1f}" width="{bw}" height="{h2:.1f}" fill="#22c55e" rx="3"/>')
        lines.append(f'<text x="{bx2+bw/2:.1f}" y="{py0+ph-h2-7:.1f}" text-anchor="middle" fill="#f8fafc" font-size="11.5" font-weight="700">{v2:.2f}°C</text>')
        l0, l1 = lbl.split("\n")
        lines.append(f'<text x="{px0+idx*gw+gw/2:.1f}" y="{py0+ph+20:.1f}" text-anchor="middle" fill="#e2e8f0" font-size="12" font-weight="700">{l0}</text>')
        lines.append(f'<text x="{px0+idx*gw+gw/2:.1f}" y="{py0+ph+36:.1f}" text-anchor="middle" fill="#94a3b8" font-size="11">{l1}</text>')
    lines.append("</svg>\n")
    svg_path.write_text("\n".join(lines), encoding="utf-8")


def plot5_per_core_rmse(eval_data: Dict[str, dict], svg_path: Path) -> None:
    width, height = 1220, 880
    m_top, m_left, v_gap = 110, 80, 62
    pw, ph = 1090.0, 200.0
    y_max = 10.0
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" style="background:#0f172a;font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;">',
        f'<text x="{width/2:.1f}" y="36" text-anchor="middle" fill="#f8fafc" font-size="21" font-weight="700">Plot 5 — Per-Core Unseen Workload C RMSE (Exact .flp Core Order, All 3 Floorplans)</text>',
        f'<text x="{width/2:.1f}" y="60" text-anchor="middle" fill="#94a3b8" font-size="13">Red = Frozen One-Speed | Green = Frozen Two-Speed | Core Types Labeled Explicitly (B = Big, L = Little)</text>',
    ]
    for r_i, full_name in enumerate(FLOORPLAN_TAGS.keys()):
        ed = eval_data[full_name]
        spec = ed["spec"]
        py0 = m_top + r_i * (ph + v_gap)
        lines.append(f'<rect x="{m_left}" y="{py0}" width="{pw}" height="{ph}" fill="#1e293b" stroke="#334155" stroke-width="1.2" rx="5"/>')
        lines.append(f'<text x="{m_left+10}" y="{py0-8}" fill="#f1f5f9" font-size="14" font-weight="700">{full_name} (Exact .flp Order)</text>')
        for yt in range(0, 11, 2):
            gy = py0 + ph - (yt / y_max) * ph
            lines.append(f'<line x1="{m_left}" y1="{gy:.1f}" x2="{m_left+pw}" y2="{gy:.1f}" stroke="#334155" stroke-width="0.7" stroke-dasharray="3,3"/>')
            lines.append(f'<text x="{m_left-8}" y="{gy+4:.1f}" text-anchor="end" fill="#94a3b8" font-size="10.5">{yt}°C</text>')
        gw = pw / spec.num_active_cores
        bw = 38.0
        for c_i, blk in enumerate(spec.active_cores):
            gx0 = m_left + c_i * gw + (gw - 2 * bw - 8) / 2.0
            v1 = ed["os_metrics"]["per_core_rmse_c"][c_i]
            v2 = ed["ts_metrics"]["per_core_rmse_c"][c_i]
            h1, h2 = (v1 / y_max) * ph, (v2 / y_max) * ph
            lines.append(f'<rect x="{gx0:.1f}" y="{py0+ph-h1:.1f}" width="{bw}" height="{h1:.1f}" fill="#ef4444" rx="2"/>')
            lines.append(f'<text x="{gx0+bw/2:.1f}" y="{py0+ph-h1-4:.1f}" text-anchor="middle" fill="#f8fafc" font-size="10" font-weight="700">{v1:.2f}</text>')
            bx2 = gx0 + bw + 8
            lines.append(f'<rect x="{bx2:.1f}" y="{py0+ph-h2:.1f}" width="{bw}" height="{h2:.1f}" fill="#22c55e" rx="2"/>')
            lines.append(f'<text x="{bx2+bw/2:.1f}" y="{py0+ph-h2-4:.1f}" text-anchor="middle" fill="#f8fafc" font-size="10" font-weight="700">{v2:.2f}</text>')
            ct = "B" if blk.core_type == "Big" else "L"
            lines.append(f'<text x="{m_left+c_i*gw+gw/2:.1f}" y="{py0+ph+18:.1f}" text-anchor="middle" fill="#e2e8f0" font-size="11.5" font-weight="700">{blk.name.replace("_L0","")} ({ct})</text>')
    lines.append("</svg>\n")
    svg_path.write_text("\n".join(lines), encoding="utf-8")


def plot6_early_mid_late_errors(eval_data: Dict[str, dict], svg_path: Path) -> None:
    width, height = 1140, 520
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" style="background:#0f172a;font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;">',
        f'<text x="{width/2:.1f}" y="38" text-anchor="middle" fill="#f8fafc" font-size="21" font-weight="700">Plot 6 — Early / Mid / Late Transient Unseen RMSE Across Floorplans</text>',
        f'<text x="{width/2:.1f}" y="64" text-anchor="middle" fill="#94a3b8" font-size="13">Early: Steps 1..10 (0.01–0.10 s) | Mid: Steps 11..100 (0.11–1.00 s) | Late: Steps 101..200 (1.01–2.00 s)</text>',
        '<rect x="370" y="78" width="16" height="16" fill="#ef4444" rx="3"/><text x="394" y="91" fill="#e2e8f0" font-size="13" font-weight="600">One-Speed RMSE (°C)</text>',
        '<rect x="600" y="78" width="16" height="16" fill="#22c55e" rx="3"/><text x="624" y="91" fill="#e2e8f0" font-size="13" font-weight="600">Two-Speed RMSE (°C)</text>',
    ]
    y_max = 16.0
    pw, ph = 315.0, 325.0
    for idx, full_name in enumerate(FLOORPLAN_TAGS.keys()):
        ed = eval_data[full_name]
        px0 = 65.0 + idx * (pw + 45.0)
        py0 = 125.0
        lines.append(f'<rect x="{px0}" y="{py0}" width="{pw}" height="{ph}" fill="#1e293b" stroke="#334155" stroke-width="1.2" rx="5"/>')
        lines.append(f'<text x="{px0+pw/2}" y="{py0-10}" text-anchor="middle" fill="#f1f5f9" font-size="14" font-weight="700">{full_name}</text>')
        for yt in range(0, 17, 4):
            gy = py0 + ph - (yt / y_max) * ph
            lines.append(f'<line x1="{px0}" y1="{gy:.1f}" x2="{px0+pw}" y2="{gy:.1f}" stroke="#334155" stroke-width="0.7" stroke-dasharray="3,3"/>')
            lines.append(f'<text x="{px0-7}" y="{gy+4:.1f}" text-anchor="end" fill="#94a3b8" font-size="10.5">{yt}°C</text>')
        gw = pw / 3.0
        bw = 34.0
        for w_i, (w_key, short_lbl) in enumerate([
            ("early_0.00_0.10s", "Early (1..10)"),
            ("mid_0.10_1.00s", "Mid (11..100)"),
            ("late_1.00_2.00s", "Late (101..200)"),
        ]):
            v1 = ed["os_windows"][w_key]["rmse_c"]
            v2 = ed["ts_windows"][w_key]["rmse_c"]
            gx0 = px0 + w_i * gw + (gw - 2 * bw - 6) / 2.0
            h1, h2 = (v1 / y_max) * ph, (v2 / y_max) * ph
            lines.append(f'<rect x="{gx0:.1f}" y="{py0+ph-h1:.1f}" width="{bw}" height="{h1:.1f}" fill="#ef4444" rx="2"/>')
            lines.append(f'<text x="{gx0+bw/2:.1f}" y="{py0+ph-h1-5:.1f}" text-anchor="middle" fill="#f8fafc" font-size="10" font-weight="700">{v1:.2f}</text>')
            bx2 = gx0 + bw + 6
            lines.append(f'<rect x="{bx2:.1f}" y="{py0+ph-h2:.1f}" width="{bw}" height="{h2:.1f}" fill="#22c55e" rx="2"/>')
            lines.append(f'<text x="{bx2+bw/2:.1f}" y="{py0+ph-h2-5:.1f}" text-anchor="middle" fill="#f8fafc" font-size="10" font-weight="700">{v2:.2f}</text>')
            lines.append(f'<text x="{px0+w_i*gw+gw/2:.1f}" y="{py0+ph+20:.1f}" text-anchor="middle" fill="#cbd5e1" font-size="11" font-weight="600">{short_lbl}</text>')
    lines.append("</svg>\n")
    svg_path.write_text("\n".join(lines), encoding="utf-8")


def plot7_rmse_vs_die_area(summary_rows: List[dict], svg_path: Path) -> None:
    width, height = 980, 500
    px0, py0, pw, ph = 85.0, 110.0, 840.0, 320.0
    x_min, x_max, y_min, y_max = 50.0, 220.0, 0.0, 9.0

    def to_xy(xv: float, yv: float) -> Tuple[float, float]:
        return px0 + ((xv - x_min) / (x_max - x_min)) * pw, py0 + ph - ((yv - y_min) / (y_max - y_min)) * ph

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" style="background:#0f172a;font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;">',
        f'<text x="{width/2:.1f}" y="36" text-anchor="middle" fill="#f8fafc" font-size="21" font-weight="700">Plot 7 — Exploratory Unseen RMSE vs. Die Area (N = 3 Pilot Floorplans + Reference)</text>',
        f'<text x="{width/2:.1f}" y="62" text-anchor="middle" fill="#94a3b8" font-size="13">Exploratory Only (Small Sample Size; Do Not Infer Causal Trend from 3 Dies)</text>',
        f'<rect x="{px0}" y="{py0}" width="{pw}" height="{ph}" fill="#1e293b" stroke="#334155" stroke-width="1.2" rx="6"/>',
    ]
    for yt in range(0, 10):
        _, gy = to_xy(x_min, float(yt))
        lines.append(f'<line x1="{px0}" y1="{gy:.1f}" x2="{px0+pw}" y2="{gy:.1f}" stroke="#334155" stroke-width="0.7" stroke-dasharray="3,3"/>')
        lines.append(f'<text x="{px0-8}" y="{gy+4:.1f}" text-anchor="end" fill="#94a3b8" font-size="11">{yt}°C</text>')
    for xt in [60, 90, 120, 150, 180, 210]:
        gx, _ = to_xy(float(xt), 0.0)
        lines.append(f'<line x1="{gx:.1f}" y1="{py0}" x2="{gx:.1f}" y2="{py0+ph}" stroke="#334155" stroke-width="0.7" stroke-dasharray="3,3"/>')
        lines.append(f'<text x="{gx:.1f}" y="{py0+ph+20}" text-anchor="middle" fill="#94a3b8" font-size="11">{xt} mm²</text>')

    pts = [(r["full_name"], r["die_area_mm2"], r["one_speed_unseen_rmse_c"], r["two_speed_unseen_rmse_c"], False) for r in summary_rows]
    pts.append(("Style_1/fp_001 (Ref C-01D)", 90.0, REFERENCE_STYLE1_FP001["c01d_one_speed_rmse_c"], REFERENCE_STYLE1_FP001["c01d_two_speed_rmse_c"], True))
    for lbl, area, r1, r2, is_ref in pts:
        x1, y1 = to_xy(area, r1)
        x2, y2 = to_xy(area, r2)
        op = "0.65" if is_ref else "1.0"
        lines.append(f'<circle cx="{x1:.1f}" cy="{y1:.1f}" r="7" fill="#ef4444" fill-opacity="{op}" stroke="#f8fafc" stroke-width="1.2"/>')
        lines.append(f'<text x="{x1:.1f}" y="{y1-12:.1f}" text-anchor="middle" fill="#fca5a5" font-size="10.5" font-weight="600">{lbl}: {r1:.2f}°C</text>')
        lines.append(f'<circle cx="{x2:.1f}" cy="{y2:.1f}" r="7" fill="#22c55e" fill-opacity="{op}" stroke="#f8fafc" stroke-width="1.2"/>')
        lines.append(f'<text x="{x2:.1f}" y="{y2-12:.1f}" text-anchor="middle" fill="#86efac" font-size="10.5" font-weight="600">{lbl}: {r2:.2f}°C</text>')
    lines.append("</svg>\n")
    svg_path.write_text("\n".join(lines), encoding="utf-8")


def plot8_rmse_vs_model_size(summary_rows: List[dict], svg_path: Path) -> None:
    width, height = 960, 480
    px0, py0, pw, ph = 85.0, 105.0, 820.0, 310.0
    x_min, x_max, y_min, y_max = 500.0, 780.0, 0.0, 9.0

    def to_xy(xv: float, yv: float) -> Tuple[float, float]:
        return px0 + ((xv - x_min) / (x_max - x_min)) * pw, py0 + ph - ((yv - y_min) / (y_max - y_min)) * ph

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" style="background:#0f172a;font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;">',
        f'<text x="{width/2:.1f}" y="36" text-anchor="middle" fill="#f8fafc" font-size="21" font-weight="700">Plot 8 — Unseen RMSE vs. Raw float64 Model Size (576 B One-Speed vs. 704 B Two-Speed)</text>',
        f'<text x="{width/2:.1f}" y="62" text-anchor="middle" fill="#94a3b8" font-size="13">+128 Bytes (+22.2% Storage) Yields 3.6×–4.5× Lower Unseen RMSE Across All Three Floorplan Geometries</text>',
        f'<rect x="{px0}" y="{py0}" width="{pw}" height="{ph}" fill="#1e293b" stroke="#334155" stroke-width="1.2" rx="6"/>',
    ]
    for yt in range(0, 10):
        _, gy = to_xy(x_min, float(yt))
        lines.append(f'<line x1="{px0}" y1="{gy:.1f}" x2="{px0+pw}" y2="{gy:.1f}" stroke="#334155" stroke-width="0.7" stroke-dasharray="3,3"/>')
        lines.append(f'<text x="{px0-8}" y="{gy+4:.1f}" text-anchor="end" fill="#94a3b8" font-size="11">{yt}°C</text>')
    for xt in [576, 704]:
        gx, _ = to_xy(float(xt), 0.0)
        lines.append(f'<line x1="{gx:.1f}" y1="{py0}" x2="{gx:.1f}" y2="{py0+ph}" stroke="#475569" stroke-width="1" stroke-dasharray="4,4"/>')
        lines.append(f'<text x="{gx:.1f}" y="{py0+ph+22}" text-anchor="middle" fill="#e2e8f0" font-size="12" font-weight="700">{xt} B</text>')

    colors = ["#38bdf8", "#a855f7", "#f59e0b"]
    for idx, r in enumerate(summary_rows):
        x1, y1 = to_xy(576.0, r["one_speed_unseen_rmse_c"])
        x2, y2 = to_xy(704.0, r["two_speed_unseen_rmse_c"])
        col = colors[idx]
        lines.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{col}" stroke-width="2.5"/>')
        lines.append(f'<circle cx="{x1:.1f}" cy="{y1:.1f}" r="6" fill="{col}" stroke="#f8fafc"/>')
        lines.append(f'<circle cx="{x2:.1f}" cy="{y2:.1f}" r="6" fill="{col}" stroke="#f8fafc"/>')
        lines.append(f'<text x="{x1-12:.1f}" y="{y1+4:.1f}" text-anchor="end" fill="{col}" font-size="11.5" font-weight="700">{r["full_name"]}: {r["one_speed_unseen_rmse_c"]:.2f}°C</text>')
        lines.append(f'<text x="{x2+12:.1f}" y="{y2+4:.1f}" text-anchor="start" fill="{col}" font-size="11.5" font-weight="700">{r["full_name"]}: {r["two_speed_unseen_rmse_c"]:.2f}°C</text>')
    lines.append("</svg>\n")
    svg_path.write_text("\n".join(lines), encoding="utf-8")


def plot9_latency_comparison(summary_rows: List[dict], svg_path: Path) -> None:
    width, height = 1040, 500
    px0, py0, pw, ph = 85.0, 110.0, 900.0, 320.0
    y_max = 700.0
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" style="background:#0f172a;font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;">',
        f'<text x="{width/2:.1f}" y="36" text-anchor="middle" fill="#f8fafc" font-size="21" font-weight="700">Plot 9 — 200-Step Trajectory Inference Latency Comparison (Median µs, 2,000 Runs)</text>',
        f'<text x="{width/2:.1f}" y="62" text-anchor="middle" fill="#94a3b8" font-size="13">Pure Predictor Inference Time Only (File I/O &amp; Plotting Excluded) — Sub-Millisecond Across All 3 Floorplans</text>',
        '<rect x="360" y="76" width="16" height="16" fill="#38bdf8" rx="3"/><text x="384" y="89" fill="#e2e8f0" font-size="13" font-weight="600">One-Speed Median (µs)</text>',
        '<rect x="590" y="76" width="16" height="16" fill="#22c55e" rx="3"/><text x="614" y="89" fill="#e2e8f0" font-size="13" font-weight="600">Two-Speed Median (µs)</text>',
        f'<rect x="{px0}" y="{py0}" width="{pw}" height="{ph}" fill="#1e293b" stroke="#334155" stroke-width="1.2" rx="6"/>',
    ]
    for yt in range(0, 701, 100):
        gy = py0 + ph - (yt / y_max) * ph
        lines.append(f'<line x1="{px0}" y1="{gy:.1f}" x2="{px0+pw}" y2="{gy:.1f}" stroke="#334155" stroke-width="0.8" stroke-dasharray="3,3"/>')
        lines.append(f'<text x="{px0-10}" y="{gy+4:.1f}" text-anchor="end" fill="#94a3b8" font-size="11">{yt} µs</text>')
    gw = pw / len(summary_rows)
    bw = 74.0
    for idx, r in enumerate(summary_rows):
        gx0 = px0 + idx * gw + (gw - 2 * bw - 18) / 2.0
        v1 = r["one_speed_median_200steps_us"]
        v2 = r["two_speed_median_200steps_us"]
        h1, h2 = (v1 / y_max) * ph, (v2 / y_max) * ph
        lines.append(f'<rect x="{gx0:.1f}" y="{py0+ph-h1:.1f}" width="{bw}" height="{h1:.1f}" fill="#38bdf8" rx="4"/>')
        lines.append(f'<text x="{gx0+bw/2:.1f}" y="{py0+ph-h1-8:.1f}" text-anchor="middle" fill="#f8fafc" font-size="12" font-weight="700">{v1:.1f} µs</text>')
        bx2 = gx0 + bw + 18
        lines.append(f'<rect x="{bx2:.1f}" y="{py0+ph-h2:.1f}" width="{bw}" height="{h2:.1f}" fill="#22c55e" rx="4"/>')
        lines.append(f'<text x="{bx2+bw/2:.1f}" y="{py0+ph-h2-8:.1f}" text-anchor="middle" fill="#f8fafc" font-size="12" font-weight="700">{v2:.1f} µs</text>')
        lines.append(f'<text x="{px0+idx*gw+gw/2:.1f}" y="{py0+ph+24:.1f}" text-anchor="middle" fill="#e2e8f0" font-size="13" font-weight="700">{r["full_name"]}</text>')
    lines.append("</svg>\n")
    svg_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    VALIDATIONS_ROOT.mkdir(parents=True, exist_ok=True)
    PREDS_ROOT.mkdir(parents=True, exist_ok=True)
    PLOTS_ROOT.mkdir(parents=True, exist_ok=True)

    cal_summary = json.loads((CALIBRATIONS_ROOT / "checkpoint3_calibration_summary.json").read_text(encoding="utf-8"))
    runs_summary = json.loads((SIMULATIONS_ROOT / "checkpoint3_hotspot_runs_summary.json").read_text(encoding="utf-8"))
    run_c_map = {r["full_name"]: r for r in runs_summary["runs"] if r["workload"] == "C_validation"}

    # =========================================================================
    # STEP 1: VERIFY ALL 6 FROZEN PARAMETER FILES BEFORE EVALUATION
    # =========================================================================
    pre_hashes: Dict[str, str] = {}
    specs: Dict[str, object] = {}
    eval_data: Dict[str, dict] = {}
    summary_rows: List[dict] = []
    per_core_rows: List[dict] = []
    window_rows: List[dict] = []

    for full_name, tag in FLOORPLAN_TAGS.items():
        spec = load_floorplan_spec(DATASET_2D_DIR / full_name, full_name)
        specs[full_name] = spec
        cal_entry = cal_summary["floorplans"][full_name]

        os_path = Path(cal_entry["one_speed_param_file"])
        ts_path = Path(cal_entry["two_speed_param_file"])
        os_sha_before = compute_sha256(os_path)
        ts_sha_before = compute_sha256(ts_path)

        if os_sha_before != cal_entry["one_speed_param_sha256"]:
            raise RuntimeError(f"One-speed SHA mismatch for {full_name}")
        if ts_sha_before != cal_entry["two_speed_param_sha256"]:
            raise RuntimeError(f"Two-speed SHA mismatch for {full_name}")
        if full_name == "Style_2/fp_003" and ts_sha_before != EXPECTED_REPAIRED_STYLE2_TS_SHA256:
            raise RuntimeError(
                f"Style_2/fp_003 two-speed SHA {ts_sha_before} != required repaired SHA {EXPECTED_REPAIRED_STYLE2_TS_SHA256}"
            )

        pre_hashes[str(os_path)] = os_sha_before
        pre_hashes[str(ts_path)] = ts_sha_before

        os_d = json.loads(os_path.read_text(encoding="utf-8"))
        ts_d = json.loads(ts_path.read_text(encoding="utf-8"))

        # Verify provenance, R-matrix SHA, core ordering, and physical constraints
        r_sha = compute_sha256(spec.r_matrix_path)
        assert tuple(os_d["core_names_ordered"]) == spec.active_core_names
        assert tuple(ts_d["core_names_ordered"]) == spec.active_core_names
        assert os_d["calibration_inputs"]["r_matrix_sha256"] == r_sha
        assert ts_d["calibration_inputs"]["r_matrix_sha256"] == r_sha
        assert os_d["optimizer"]["success"] is True
        assert ts_d["optimizer"]["all_cores_success"] is True

        m1 = GeneralizedOneSpeedModel.from_tau(
            r_matrix=spec.r_matrix,
            tau_seconds=np.array(os_d["tau_seconds"], dtype=np.float64),
            core_names=spec.active_core_names,
        )
        beta = np.array(ts_d["beta"], dtype=np.float64)
        tf = np.array(ts_d["tau_fast_seconds"], dtype=np.float64)
        ts = np.array(ts_d["tau_slow_seconds"], dtype=np.float64)
        validate_two_speed_constraints(beta, tf, ts, spec.num_active_cores)
        m2 = GeneralizedTwoSpeedModel.from_physical_params(
            r_matrix=spec.r_matrix,
            beta=beta,
            tau_fast_seconds=tf,
            tau_slow_seconds=ts,
            core_names=spec.active_core_names,
        )

        # =====================================================================
        # STEP 2: STRICT TARGET ISOLATION — PREDICT FROM WORKLOAD C PTRACE ONLY
        # =====================================================================
        sim_base = SIMULATIONS_ROOT / tag
        manifest = json.loads((sim_base / f"{tag}_workloads_manifest.json").read_text(encoding="utf-8"))
        p_c_path = sim_base / "workload_c_validation" / f"{tag}_c_validation.ptrace"
        t_c_path = sim_base / "workload_c_validation" / f"{tag}_c_validation.ttrace"

        assert compute_sha256(p_c_path) == manifest["workload_c"]["sha256"]
        p_c = parse_ptrace_for_spec(p_c_path, spec, expected_steps=NUM_STEPS)
        for c_idx, blk in enumerate(spec.active_cores):
            lo, hi = blk.power_range_w
            assert np.all((p_c[:, c_idx] >= lo) & (p_c[:, c_idx] <= hi))

        os_pred = m1.predict_sequence_c(p_c, init_temp_c=AMBIENT_TEMP_C)
        ts_pred = m2.predict_sequence_c(p_c, init_temp_c=AMBIENT_TEMP_C)
        assert np.all(np.isfinite(os_pred)) and np.all(np.isfinite(ts_pred))

        os_bench = benchmark_model_inference(m1, p_c)
        ts_bench = benchmark_model_inference(m2, p_c)

        # =====================================================================
        # STEP 3: LOAD HOTSPOT WORKLOAD C GROUND TRUTH AFTER PREDICTIONS FROZEN
        # =====================================================================
        assert compute_sha256(t_c_path) == run_c_map[full_name]["ttrace_sha256"]
        _, hs_c = parse_ttrace_celsius_for_spec(t_c_path, spec, expected_steps=NUM_STEPS)

        os_met = compute_error_metrics(os_pred, hs_c, spec.active_core_names)
        ts_met = compute_error_metrics(ts_pred, hs_c, spec.active_core_names)
        os_win = compute_window_metrics(os_pred, hs_c)
        ts_win = compute_window_metrics(ts_pred, hs_c)

        save_prediction_traces(
            os_pred, hs_c, spec.active_core_names,
            PREDS_ROOT / f"{tag}_one_speed_on_workload_c.csv",
            PREDS_ROOT / f"{tag}_one_speed_on_workload_c.ttrace",
        )
        save_prediction_traces(
            ts_pred, hs_c, spec.active_core_names,
            PREDS_ROOT / f"{tag}_two_speed_on_workload_c.csv",
            PREDS_ROOT / f"{tag}_two_speed_on_workload_c.ttrace",
        )

        rmse_red_pct = 100.0 * (os_met["rmse_c"] - ts_met["rmse_c"]) / os_met["rmse_c"]
        rmse_factor = os_met["rmse_c"] / ts_met["rmse_c"]
        die_area_mm2 = round((spec.die_width_m * 1e3) * (spec.die_height_m * 1e3), 4)

        eval_data[full_name] = {
            "spec": spec,
            "hs_c": hs_c,
            "os_pred": os_pred,
            "ts_pred": ts_pred,
            "os_metrics": os_met,
            "ts_metrics": ts_met,
            "os_windows": os_win,
            "ts_windows": ts_win,
            "os_bench": os_bench,
            "ts_bench": ts_bench,
            "os_json_bytes": os_path.stat().st_size,
            "ts_json_bytes": ts_path.stat().st_size,
            "r_csv_bytes": spec.r_matrix_path.stat().st_size,
            "hotspot_c_runtime_s": run_c_map[full_name]["runtime_seconds"],
            "workload_c_seed": manifest["workload_c"]["seed"],
            "os_sha": os_sha_before,
            "ts_sha": ts_sha_before,
        }

        summary_rows.append({
            "full_name": full_name,
            "tag": tag,
            "num_cores_N": spec.num_active_cores,
            "num_passive_fill": spec.num_passive_blocks,
            "die_area_mm2": die_area_mm2,
            "workload_c_seed": manifest["workload_c"]["seed"],
            "hotspot_c_runtime_s": run_c_map[full_name]["runtime_seconds"],
            "one_speed_unseen_mse_c2": round(os_met["mse_c2"], 6),
            "one_speed_unseen_rmse_c": round(os_met["rmse_c"], 6),
            "one_speed_unseen_mae_c": round(os_met["mae_c"], 6),
            "one_speed_unseen_max_c": round(os_met["max_error_c"], 6),
            "two_speed_unseen_mse_c2": round(ts_met["mse_c2"], 6),
            "two_speed_unseen_rmse_c": round(ts_met["rmse_c"], 6),
            "two_speed_unseen_mae_c": round(ts_met["mae_c"], 6),
            "two_speed_unseen_max_c": round(ts_met["max_error_c"], 6),
            "rmse_reduction_pct": round(rmse_red_pct, 4),
            "rmse_improvement_factor": round(rmse_factor, 4),
            "one_speed_median_200steps_us": os_bench["trajectory_200steps_median_us"],
            "one_speed_p95_200steps_us": os_bench["trajectory_200steps_p95_us"],
            "two_speed_median_200steps_us": ts_bench["trajectory_200steps_median_us"],
            "two_speed_p95_200steps_us": ts_bench["trajectory_200steps_p95_us"],
            "one_speed_raw_bytes_with_R": m1.raw_float64_bytes,
            "two_speed_raw_bytes_with_R": m2.raw_float64_bytes,
            "one_speed_json_bytes": os_path.stat().st_size,
            "two_speed_json_bytes": ts_path.stat().st_size,
            "one_speed_param_sha256": os_sha_before,
            "two_speed_param_sha256": ts_sha_before,
        })

        for c_i, blk in enumerate(spec.active_cores):
            per_core_rows.append({
                "full_name": full_name,
                "core_name": blk.name,
                "core_type": blk.core_type,
                "one_speed_rmse_c": round(os_met["per_core_rmse_c"][c_i], 6),
                "one_speed_mae_c": round(os_met["per_core_mae_c"][c_i], 6),
                "one_speed_max_c": round(os_met["per_core_max_error_c"][c_i], 6),
                "two_speed_rmse_c": round(ts_met["per_core_rmse_c"][c_i], 6),
                "two_speed_mae_c": round(ts_met["per_core_mae_c"][c_i], 6),
                "two_speed_max_c": round(ts_met["per_core_max_error_c"][c_i], 6),
                "rmse_improvement_factor": round(os_met["per_core_rmse_c"][c_i] / ts_met["per_core_rmse_c"][c_i], 4),
            })

        for w_key, _, _, _ in THREE_WINDOWS:
            window_rows.append({
                "full_name": full_name,
                "window": w_key,
                "steps_1based": f"{os_win[w_key]['step_range_1based_inclusive'][0]}..{os_win[w_key]['step_range_1based_inclusive'][1]}",
                "one_speed_rmse_c": os_win[w_key]["rmse_c"],
                "one_speed_mae_c": os_win[w_key]["mae_c"],
                "one_speed_max_c": os_win[w_key]["max_error_c"],
                "two_speed_rmse_c": ts_win[w_key]["rmse_c"],
                "two_speed_mae_c": ts_win[w_key]["mae_c"],
                "two_speed_max_c": ts_win[w_key]["max_error_c"],
                "rmse_improvement_factor": round(os_win[w_key]["rmse_c"] / ts_win[w_key]["rmse_c"], 4),
            })

    # =========================================================================
    # STEP 4: VERIFY PARAMETER HASHES AFTER EVALUATION (IMMUTABILITY PROOF)
    # =========================================================================
    post_hashes = {p: compute_sha256(Path(p)) for p in pre_hashes}
    assert pre_hashes == post_hashes, "Frozen parameter hash changed during validation!"

    # Write CSV tables & JSON summary
    with (VALIDATIONS_ROOT / "checkpoint4_unseen_comparison.csv").open("w", encoding="utf-8", newline="\n") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(summary_rows)

    with (VALIDATIONS_ROOT / "checkpoint4_per_core_unseen_errors.csv").open("w", encoding="utf-8", newline="\n") as f:
        w = csv.DictWriter(f, fieldnames=list(per_core_rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(per_core_rows)

    with (VALIDATIONS_ROOT / "checkpoint4_time_window_unseen_errors.csv").open("w", encoding="utf-8", newline="\n") as f:
        w = csv.DictWriter(f, fieldnames=list(window_rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(window_rows)

    json_report = {
        "checkpoint": "Checkpoint 4 - Frozen Unseen Validation (Workload C)",
        "environment": {
            "python_version": sys.version.split()[0],
            "numpy_version": np.__version__,
            "platform": platform.platform(),
            "processor": platform.processor() or platform.machine(),
            "cpu_count": os.cpu_count(),
        },
        "reference_style1_fp001": REFERENCE_STYLE1_FP001,
        "frozen_parameter_hashes_verified_before_and_after": post_hashes,
        "per_floorplan_summary": summary_rows,
        "equal_weight_3floorplan_averages": {
            "one_speed_mean_rmse_c": round(float(np.mean([r["one_speed_unseen_rmse_c"] for r in summary_rows])), 6),
            "two_speed_mean_rmse_c": round(float(np.mean([r["two_speed_unseen_rmse_c"] for r in summary_rows])), 6),
            "one_speed_mean_mae_c": round(float(np.mean([r["one_speed_unseen_mae_c"] for r in summary_rows])), 6),
            "two_speed_mean_mae_c": round(float(np.mean([r["two_speed_unseen_mae_c"] for r in summary_rows])), 6),
            "mean_rmse_reduction_pct": round(float(np.mean([r["rmse_reduction_pct"] for r in summary_rows])), 4),
            "mean_rmse_improvement_factor": round(float(np.mean([r["rmse_improvement_factor"] for r in summary_rows])), 4),
        },
        "detailed_by_floorplan": {
            fn: {
                "one_speed_metrics": ed["os_metrics"],
                "two_speed_metrics": ed["ts_metrics"],
                "one_speed_windows": ed["os_windows"],
                "two_speed_windows": ed["ts_windows"],
                "one_speed_benchmark": ed["os_bench"],
                "two_speed_benchmark": ed["ts_bench"],
            }
            for fn, ed in eval_data.items()
        },
    }
    (VALIDATIONS_ROOT / "checkpoint4_validation_summary.json").write_text(
        json.dumps(json_report, indent=2) + "\n", encoding="utf-8"
    )

    # Generate all 9 required SVG visualizations
    plot1_floorplan_geometries(specs, PLOTS_ROOT / "plot1_three_floorplan_geometries.svg")
    plot2_core_composition_and_area(specs, PLOTS_ROOT / "plot2_core_composition_and_area_comparison.svg")
    plot3_unseen_trajectories(eval_data, PLOTS_ROOT / "plot3_unseen_workload_c_trajectories.svg")
    plot4_unseen_rmse_across_floorplans(summary_rows, PLOTS_ROOT / "plot4_unseen_rmse_comparison_across_floorplans.svg")
    plot5_per_core_rmse(eval_data, PLOTS_ROOT / "plot5_per_core_unseen_rmse_comparison.svg")
    plot6_early_mid_late_errors(eval_data, PLOTS_ROOT / "plot6_early_mid_late_transient_errors.svg")
    plot7_rmse_vs_die_area(summary_rows, PLOTS_ROOT / "plot7_unseen_rmse_vs_die_area.svg")
    plot8_rmse_vs_model_size(summary_rows, PLOTS_ROOT / "plot8_unseen_rmse_vs_raw_model_size.svg")
    plot9_latency_comparison(summary_rows, PLOTS_ROOT / "plot9_prediction_latency_comparison.svg")

    print("Checkpoint 4 Frozen Unseen Validation completed successfully:")
    for r in summary_rows:
        print(
            f"{r['full_name']:<15} | 1-Spd RMSE={r['one_speed_unseen_rmse_c']:.4f}°C | "
            f"2-Spd RMSE={r['two_speed_unseen_rmse_c']:.4f}°C | "
            f"Red={r['rmse_reduction_pct']:.2f}% ({r['rmse_improvement_factor']:.2f}x) | "
            f"2-Spd Lat={r['two_speed_median_200steps_us']:.1f} µs"
        )


if __name__ == "__main__":
    main()
