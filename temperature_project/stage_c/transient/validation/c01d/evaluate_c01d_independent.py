#!/usr/bin/env python3
"""
Independent Validation & Visualization Suite for Pilot C-01D (Stage C Step 6).

Evaluates all six already-frozen transient models on the fresh C-01D power workload
without any training, optimization, or parameter changes:
  - One-Speed Cases 1, 2, 3 (from stage_c/transient/models/one_speed/parameters/)
  - Two-Speed Cases 1, 2, 3 (from stage_c/transient/models/two_speed/parameters/)

All new files are written strictly under:
  - stage_c/transient/validation/c01d/
"""

import csv
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

PROJECT_ROOT = Path("/home/pardhu/temperature_project")
ONE_SPEED_ROOT = PROJECT_ROOT / "stage_c/transient/models/one_speed"
TWO_SPEED_ROOT = PROJECT_ROOT / "stage_c/transient/models/two_speed"
C01D_SIM_DIR = PROJECT_ROOT / "stage_c/transient/simulations/c01d"
C01D_VAL_DIR = PROJECT_ROOT / "stage_c/transient/validation/c01d"
C01D_PREDS_DIR = C01D_VAL_DIR / "predictions"
C01D_PLOTS_DIR = C01D_VAL_DIR / "plots"

C01D_PTRACE_PATH = C01D_SIM_DIR / "c01d_independent.ptrace"
C01D_TTRACE_PATH = C01D_SIM_DIR / "c01d_independent.ttrace"
C01D_STEADY_PATH = C01D_SIM_DIR / "c01d_time_averaged.steady"
C01D_SCHEDULE_JSON = C01D_SIM_DIR / "c01d_power_schedule.json"

R_MATRIX_PATH = (
    PROJECT_ROOT
    / "dataset/Sample_dataset/2D_floorplans/Style_1/fp_001/generated_samples/thermal_matrix_fp001.csv"
)

ONE_SPEED_C01C_SUMMARY_PATH = (
    ONE_SPEED_ROOT / "reports/c01c_unseen/c01c_unseen_evaluation_summary.json"
)
TWO_SPEED_C01C_SUMMARY_PATH = (
    TWO_SPEED_ROOT / "reports/c01c_unseen/two_speed_c01c_unseen_summary.json"
)

EXPECTED_CORE_NAMES: Tuple[str, ...] = (
    "Core_0_L0",
    "Core_1_L0",
    "Core_2_L0",
    "Core_3_L0",
    "Core_4_L0",
    "Core_5_L0",
    "Core_6_L0",
    "Core_7_L0",
)
EXPECTED_FILL_NAMES: Tuple[str, ...] = (
    "FILL_0_L0",
    "FILL_1_L0",
    "FILL_2_L0",
)
KELVIN_OFFSET: float = 273.15
AMBIENT_TEMP_C: float = 45.0
DT_SECONDS: float = 0.01
NUM_STEPS: int = 200

FROZEN_ONE_SPEED_PARAMS: Dict[str, Path] = {
    "Case1_A_then_B": ONE_SPEED_ROOT / "parameters/case1_final_A_then_B.json",
    "Case2_B_then_A": ONE_SPEED_ROOT / "parameters/case2_final_B_then_A.json",
    "Case3_Joint_AB": ONE_SPEED_ROOT / "parameters/case3_final_joint_AB.json",
}
FROZEN_TWO_SPEED_PARAMS: Dict[str, Path] = {
    "Case1_A_then_B": TWO_SPEED_ROOT / "parameters/case1_final_A_then_B.json",
    "Case2_B_then_A": TWO_SPEED_ROOT / "parameters/case2_final_B_then_A.json",
    "Case3_Joint_AB": TWO_SPEED_ROOT / "parameters/case3_final_joint_AB.json",
}

# Exact same 4 non-overlapping inclusive step windows as C-01C evaluation:
TIME_WINDOWS: List[Tuple[str, str, int, int]] = [
    ("0.00_to_0.10s", "Steps 1..10 inclusive (t = 0.01..0.10 s, i.e. t in (0.0, 0.1] s)", 0, 10),
    ("0.10_to_0.50s", "Steps 11..50 inclusive (t = 0.11..0.50 s, i.e. t in (0.1, 0.5] s)", 10, 50),
    ("0.50_to_1.00s", "Steps 51..100 inclusive (t = 0.51..1.00 s, i.e. t in (0.5, 1.0] s)", 50, 100),
    ("1.00_to_2.00s", "Steps 101..200 inclusive (t = 1.01..2.00 s, i.e. t in (1.0, 2.0] s)", 100, 200),
]


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def load_resistance_matrix(csv_path: Path = R_MATRIX_PATH) -> np.ndarray:
    with Path(csv_path).open("r", encoding="utf-8", newline="") as f:
        rows = [r for r in csv.reader(f) if any(c.strip() for c in r)]
    header_cores = tuple(c.strip() for c in rows[0][1:])
    if header_cores != EXPECTED_CORE_NAMES:
        raise ValueError(f"R matrix header mismatch: {header_cores}")
    mat = np.zeros((8, 8), dtype=np.float64)
    row_cores = []
    for i, r in enumerate(rows[1:]):
        row_cores.append(r[0].strip())
        mat[i, :] = [float(x) for x in r[1:]]
    if tuple(row_cores) != EXPECTED_CORE_NAMES:
        raise ValueError(f"R matrix row mismatch: {row_cores}")
    return mat


def load_ptrace_only(ptrace_path: Path = C01D_PTRACE_PATH) -> np.ndarray:
    """Load and validate 8 active core powers from c01d_independent.ptrace (zero target access)."""
    lines = [
        line.strip()
        for line in Path(ptrace_path).read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    headers = lines[0].split()
    idx_map = {name: i for i, name in enumerate(headers)}
    for f_name in EXPECTED_FILL_NAMES:
        if f_name not in idx_map:
            raise ValueError(f"Missing FILL column {f_name}")
    data_rows = [[float(x) for x in line.split()] for line in lines[1:]]
    if len(data_rows) != NUM_STEPS:
        raise ValueError(f"Expected {NUM_STEPS} rows, got {len(data_rows)}")
    for r_i, r in enumerate(data_rows, start=1):
        for f_name in EXPECTED_FILL_NAMES:
            if r[idx_map[f_name]] != 0.0:
                raise ValueError(f"Non-zero FILL power at row {r_i}")
    power_w = np.zeros((NUM_STEPS, 8), dtype=np.float64)
    for c_i, c_name in enumerate(EXPECTED_CORE_NAMES):
        col = idx_map[c_name]
        for r_i, r in enumerate(data_rows):
            power_w[r_i, c_i] = r[col]
    return power_w


def load_ttrace_celsius(ttrace_path: Path = C01D_TTRACE_PATH) -> Tuple[np.ndarray, np.ndarray]:
    """Load HotSpot .ttrace in Kelvin and convert to Celsius (T_C = T_K - 273.15)."""
    lines = [
        line.strip()
        for line in Path(ttrace_path).read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    headers = lines[0].split()
    idx_map = {name: i for i, name in enumerate(headers)}
    data_rows = [[float(x) for x in line.split()] for line in lines[1:]]
    if len(data_rows) != NUM_STEPS:
        raise ValueError(f"Expected {NUM_STEPS} temperature rows, got {len(data_rows)}")
    temp_k = np.zeros((NUM_STEPS, 8), dtype=np.float64)
    for c_i, c_name in enumerate(EXPECTED_CORE_NAMES):
        col = idx_map[c_name]
        for r_i, r in enumerate(data_rows):
            val = r[col]
            if not math.isfinite(val) or val <= KELVIN_OFFSET:
                raise ValueError(f"Invalid Kelvin temperature {val} at row {r_i + 1}")
            temp_k[r_i, c_i] = val
    return temp_k, temp_k - KELVIN_OFFSET


def predict_one_speed(
    power_w: np.ndarray,
    r_matrix: np.ndarray,
    alpha: np.ndarray,
    init_temp_c: float = AMBIENT_TEMP_C,
) -> np.ndarray:
    """
    Frozen one-speed recurrence:
        T_ss(P[k]) = 45.0 + R @ P[k]
        T[k+1]     = T[k] + alpha * (T_ss(P[k]) - T[k])
    """
    t_ss_seq = AMBIENT_TEMP_C + (power_w @ r_matrix.T)
    num_steps, num_cores = t_ss_seq.shape
    preds = np.empty((num_steps, num_cores), dtype=np.float64)
    t_curr = np.full(num_cores, float(init_temp_c), dtype=np.float64)
    one_minus_alpha = 1.0 - alpha
    for k in range(num_steps):
        t_curr = one_minus_alpha * t_curr + alpha * t_ss_seq[k]
        preds[k] = t_curr
    return preds


def predict_two_speed(
    power_w: np.ndarray,
    r_matrix: np.ndarray,
    beta: np.ndarray,
    alpha_fast: np.ndarray,
    alpha_slow: np.ndarray,
    ambient_temp_c: float = AMBIENT_TEMP_C,
) -> np.ndarray:
    """
    Frozen two-speed recurrence:
        D[k]   = R @ P[k]
        F[k+1] = F[k] + alpha_fast * (beta * D[k] - F[k])
        S[k+1] = S[k] + alpha_slow * ((1 - beta) * D[k] - S[k])
        T[k+1] = 45.0 + F[k+1] + S[k+1]
    with F[0] = 0.0, S[0] = 0.0.
    """
    d_seq = power_w @ r_matrix.T
    num_steps, num_cores = d_seq.shape
    preds = np.empty((num_steps, num_cores), dtype=np.float64)
    f_curr = np.zeros(num_cores, dtype=np.float64)
    s_curr = np.zeros(num_cores, dtype=np.float64)
    af_beta = alpha_fast * beta
    as_om_beta = alpha_slow * (1.0 - beta)
    om_af = 1.0 - alpha_fast
    om_as = 1.0 - alpha_slow
    for k in range(num_steps):
        dk = d_seq[k]
        f_curr = om_af * f_curr + af_beta * dk
        s_curr = om_as * s_curr + as_om_beta * dk
        preds[k] = ambient_temp_c + f_curr + s_curr
    return preds


def benchmark_callable_200_steps(
    fn,
    warmup_runs: int = 200,
    measured_runs: int = 2000,
) -> Dict[str, float]:
    for _ in range(warmup_runs):
        fn()
    times_us: List[float] = []
    for _ in range(measured_runs):
        t0 = time.perf_counter_ns()
        fn()
        times_us.append((time.perf_counter_ns() - t0) / 1e3)
    arr = np.array(times_us, dtype=np.float64)
    return {
        "full_200_steps_median_us": float(np.median(arr)),
        "full_200_steps_mean_us": float(np.mean(arr)),
        "per_step_median_us": float(np.median(arr) / NUM_STEPS),
        "per_step_mean_us": float(np.mean(arr) / NUM_STEPS),
        "benchmark_runs": int(measured_runs),
    }


def compute_detailed_metrics(
    pred_c: np.ndarray,
    target_c: np.ndarray,
    core_names: Tuple[str, ...] = EXPECTED_CORE_NAMES,
    dt_seconds: float = DT_SECONDS,
) -> Dict[str, object]:
    diff = pred_c - target_c
    abs_diff = np.abs(diff)
    sq_diff = diff * diff

    mse = float(np.mean(sq_diff))
    rmse = float(math.sqrt(mse))
    mae = float(np.mean(abs_diff))
    max_err = float(np.max(abs_diff))

    flat_max = int(np.argmax(abs_diff))
    s0, c0 = divmod(flat_max, len(core_names))
    step_1based = s0 + 1

    per_core: Dict[str, Dict[str, float]] = {}
    for c_i, c_name in enumerate(core_names):
        c_abs = abs_diff[:, c_i]
        c_sq = sq_diff[:, c_i]
        cm_s0 = int(np.argmax(c_abs))
        per_core[c_name] = {
            "mse_c2": float(np.mean(c_sq)),
            "rmse_c": float(math.sqrt(float(np.mean(c_sq)))),
            "mae_c": float(np.mean(c_abs)),
            "max_error_c": float(c_abs[cm_s0]),
            "max_error_step_1based": cm_s0 + 1,
            "max_error_time_s": round((cm_s0 + 1) * dt_seconds, 2),
            "pred_at_max_err_c": float(pred_c[cm_s0, c_i]),
            "hotspot_at_max_err_c": float(target_c[cm_s0, c_i]),
            "final_pred_2s_c": float(pred_c[-1, c_i]),
            "final_hotspot_2s_c": float(target_c[-1, c_i]),
            "final_error_2s_c": float(diff[-1, c_i]),
        }

    window_metrics: Dict[str, Dict[str, object]] = {}
    for w_key, w_desc, idx_start, idx_end in TIME_WINDOWS:
        w_sq = sq_diff[idx_start:idx_end, :]
        w_abs = abs_diff[idx_start:idx_end, :]
        w_mse = float(np.mean(w_sq))
        w_flat = int(np.argmax(w_abs))
        ws0, wc0 = divmod(w_flat, len(core_names))
        w_step = idx_start + ws0 + 1
        window_metrics[w_key] = {
            "description": w_desc,
            "step_range_1based_inclusive": [idx_start + 1, idx_end],
            "num_steps": idx_end - idx_start,
            "mse_loss_c2": w_mse,
            "rmse_c": float(math.sqrt(w_mse)),
            "mae_c": float(np.mean(w_abs)),
            "max_error_c": float(np.max(w_abs)),
            "max_error_core": core_names[wc0],
            "max_error_step_1based": w_step,
            "max_error_time_s": round(w_step * dt_seconds, 2),
        }

    return {
        "mse_loss_c2": mse,
        "rmse_c": rmse,
        "mae_c": mae,
        "max_error_c": max_err,
        "per_core_rmse_c": [per_core[c]["rmse_c"] for c in core_names],
        "per_core_mae_c": [per_core[c]["mae_c"] for c in core_names],
        "per_core_max_error_c": [per_core[c]["max_error_c"] for c in core_names],
        "max_error_location": {
            "core_name": core_names[c0],
            "core_index": c0,
            "step_1based": step_1based,
            "time_s": round(step_1based * dt_seconds, 2),
            "predicted_temp_c": float(pred_c[s0, c0]),
            "hotspot_temp_c": float(target_c[s0, c0]),
            "signed_error_c": float(diff[s0, c0]),
            "abs_error_c": float(abs_diff[s0, c0]),
        },
        "per_core_detailed": per_core,
        "time_window_metrics": window_metrics,
    }


def save_predicted_traces(
    pred_c: np.ndarray,
    target_c: np.ndarray,
    csv_path: Path,
    ttrace_path: Path,
) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    ttrace_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8", newline="\n") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            ["step", "time_s"]
            + [f"{c}_pred_C" for c in EXPECTED_CORE_NAMES]
            + [f"{c}_hotspot_C" for c in EXPECTED_CORE_NAMES]
            + [f"{c}_error_C" for c in EXPECTED_CORE_NAMES]
        )
        for k in range(NUM_STEPS):
            writer.writerow(
                [k + 1, f"{(k + 1) * DT_SECONDS:.2f}"]
                + [f"{pred_c[k, i]:.4f}" for i in range(8)]
                + [f"{target_c[k, i]:.2f}" for i in range(8)]
                + [f"{(pred_c[k, i] - target_c[k, i]):.4f}" for i in range(8)]
            )
    pred_k = pred_c + KELVIN_OFFSET
    with ttrace_path.open("w", encoding="utf-8", newline="\n") as f:
        f.write("\t".join(EXPECTED_CORE_NAMES) + "\n")
        for k in range(NUM_STEPS):
            f.write("\t".join(f"{pred_k[k, i]:.2f}" for i in range(8)) + "\n")


# =============================================================================
# 6 SVG VISUALIZATION GENERATORS
# =============================================================================

def plot1_8core_temperature_curves(
    hotspot_c: np.ndarray,
    one_speed_preds: Dict[str, np.ndarray],
    two_speed_preds: Dict[str, np.ndarray],
    svg_path: Path,
) -> None:
    svg_path.parent.mkdir(parents=True, exist_ok=True)
    times = np.concatenate(([0.0], np.arange(1, NUM_STEPS + 1) * DT_SECONDS))
    width, height = 1280, 1500
    cols, rows = 2, 4
    margin_top, margin_bottom, margin_left, margin_right = 125, 55, 75, 40
    h_gap, v_gap = 65, 65
    panel_w = (width - margin_left - margin_right - h_gap * (cols - 1)) / cols
    panel_h = (height - margin_top - margin_bottom - v_gap * (rows - 1)) / rows
    y_min, y_max = 44.0, 76.0
    x_min, x_max = 0.0, 2.0

    def to_xy(px0: float, py0: float, t_val: float, temp_val: float) -> Tuple[float, float]:
        x = px0 + ((t_val - x_min) / (x_max - x_min)) * panel_w
        y = py0 + panel_h - ((temp_val - y_min) / (y_max - y_min)) * panel_h
        return x, y

    def poly(px0: float, py0: float, s200: np.ndarray) -> str:
        full_y = np.concatenate(([45.0], s200))
        return " ".join(
            f"{to_xy(px0, py0, times[k], full_y[k])[0]:.2f},{to_xy(px0, py0, times[k], full_y[k])[1]:.2f}"
            for k in range(len(times))
        )

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" style="background:#0f172a;font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;">',
        f'<text x="{width/2:.1f}" y="36" text-anchor="middle" fill="#f8fafc" font-size="22" font-weight="700">Stage C Step 6 — Independent Validation C-01D: HotSpot vs. One-Speed vs. Two-Speed (8 Cores)</text>',
        f'<text x="{width/2:.1f}" y="62" text-anchor="middle" fill="#94a3b8" font-size="13">Seed=20261119 Independent Workload | Frozen Case 3 Joint (A+B) Models vs. HotSpot 64x64 Grid Ground Truth</text>',
    ]

    legend = [
        ("HotSpot Ground Truth (C-01D)", "#38bdf8", "3.0", "none"),
        ("Two-Speed Case 3 (Joint A+B)", "#22c55e", "2.4", "none"),
        ("Two-Speed Case 1 (A→B)", "#a855f7", "1.5", "5,3"),
        ("Two-Speed Case 2 (B→A)", "#eab308", "1.5", "3,3"),
        ("One-Speed Case 3 (Joint A+B)", "#ef4444", "2.2", "7,4"),
    ]
    lx = 60
    for label, color, sw, dash in legend:
        da = f' stroke-dasharray="{dash}"' if dash != "none" else ""
        lines.append(f'<line x1="{lx}" y1="90" x2="{lx+32}" y2="90" stroke="{color}" stroke-width="{sw}"{da}/>')
        lines.append(f'<text x="{lx+40}" y="95" fill="#e2e8f0" font-size="12.5" font-weight="600">{label}</text>')
        lx += 240

    for c_idx, c_name in enumerate(EXPECTED_CORE_NAMES):
        r_idx, col_idx = c_idx // cols, c_idx % cols
        px0 = margin_left + col_idx * (panel_w + h_gap)
        py0 = margin_top + r_idx * (panel_h + v_gap)
        c_type = "Big Core" if c_idx < 2 else "Little Core"

        lines.append(f'<rect x="{px0:.1f}" y="{py0:.1f}" width="{panel_w:.1f}" height="{panel_h:.1f}" fill="#1e293b" stroke="#334155" stroke-width="1.2" rx="4"/>')
        for yt in range(45, 76, 5):
            _, gy = to_xy(px0, py0, 0.0, float(yt))
            lines.append(f'<line x1="{px0:.1f}" y1="{gy:.1f}" x2="{px0+panel_w:.1f}" y2="{gy:.1f}" stroke="#334155" stroke-width="0.8" stroke-dasharray="3,3"/>')
            lines.append(f'<text x="{px0-8:.1f}" y="{gy+4:.1f}" text-anchor="end" fill="#94a3b8" font-size="11">{yt}°C</text>')
        for xt in [0.0, 0.1, 0.5, 1.0, 1.5, 2.0]:
            gx, _ = to_xy(px0, py0, xt, y_min)
            lines.append(f'<line x1="{gx:.1f}" y1="{py0:.1f}" x2="{gx:.1f}" y2="{py0+panel_h:.1f}" stroke="#334155" stroke-width="0.8" stroke-dasharray="3,3"/>')
            lines.append(f'<text x="{gx:.1f}" y="{py0+panel_h+16:.1f}" text-anchor="middle" fill="#94a3b8" font-size="11">{xt:.1f}s</text>')

        lines.append(f'<polyline fill="none" stroke="#ef4444" stroke-width="2.2" stroke-dasharray="7,4" points="{poly(px0, py0, one_speed_preds["Case3_Joint_AB"][:, c_idx])}"/>')
        lines.append(f'<polyline fill="none" stroke="#a855f7" stroke-width="1.5" stroke-dasharray="5,3" points="{poly(px0, py0, two_speed_preds["Case1_A_then_B"][:, c_idx])}"/>')
        lines.append(f'<polyline fill="none" stroke="#eab308" stroke-width="1.5" stroke-dasharray="3,3" points="{poly(px0, py0, two_speed_preds["Case2_B_then_A"][:, c_idx])}"/>')
        lines.append(f'<polyline fill="none" stroke="#38bdf8" stroke-width="2.8" points="{poly(px0, py0, hotspot_c[:, c_idx])}"/>')
        lines.append(f'<polyline fill="none" stroke="#22c55e" stroke-width="2.3" points="{poly(px0, py0, two_speed_preds["Case3_Joint_AB"][:, c_idx])}"/>')

        os_rmse = float(np.sqrt(np.mean((one_speed_preds["Case3_Joint_AB"][:, c_idx] - hotspot_c[:, c_idx]) ** 2)))
        ts_rmse = float(np.sqrt(np.mean((two_speed_preds["Case3_Joint_AB"][:, c_idx] - hotspot_c[:, c_idx]) ** 2)))
        lines.append(
            f'<text x="{px0+10:.1f}" y="{py0-8:.1f}" fill="#f1f5f9" font-size="13" font-weight="700">'
            f'{c_name} ({c_type}) — 1-Speed RMSE: {os_rmse:.2f}°C → 2-Speed RMSE: {ts_rmse:.2f}°C ({os_rmse/ts_rmse:.1f}x better)</text>'
        )

    lines.append("</svg>\n")
    svg_path.write_text("\n".join(lines), encoding="utf-8")


def plot2_overall_rmse_and_mae(report: Dict[str, object], svg_path: Path) -> None:
    svg_path.parent.mkdir(parents=True, exist_ok=True)
    width, height = 1100, 560
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" style="background:#0f172a;font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;">',
        f'<text x="{width/2:.1f}" y="38" text-anchor="middle" fill="#f8fafc" font-size="21" font-weight="700">Independent C-01D Overall Accuracy — All 6 Frozen Models (RMSE &amp; MAE)</text>',
        f'<text x="{width/2:.1f}" y="64" text-anchor="middle" fill="#94a3b8" font-size="13">One-Speed Cases 1/2/3 vs. Two-Speed Cases 1/2/3 on Fresh Seeded Workload C-01D (Zero Recalibration)</text>',
    ]

    os_m = report["one_speed_models"]
    ts_m = report["two_speed_models"]
    entries = [
        ("1-Speed Case 1 (A→B)", os_m["Case1_A_then_B"]["c01d_metrics"], "#ef4444"),
        ("1-Speed Case 2 (B→A)", os_m["Case2_B_then_A"]["c01d_metrics"], "#f97316"),
        ("1-Speed Case 3 (Joint)", os_m["Case3_Joint_AB"]["c01d_metrics"], "#fb7185"),
        ("2-Speed Case 1 (A→B)", ts_m["Case1_A_then_B"]["c01d_metrics"], "#38bdf8"),
        ("2-Speed Case 2 (B→A)", ts_m["Case2_B_then_A"]["c01d_metrics"], "#a855f7"),
        ("2-Speed Case 3 (Joint)", ts_m["Case3_Joint_AB"]["c01d_metrics"], "#22c55e"),
    ]

    panels = [
        ("Independent C-01D RMSE (°C) — Lower is Better", "rmse_c", 75.0, 110.0, 440.0, 380.0, 8.0),
        ("Independent C-01D MAE (°C) — Lower is Better", "mae_c", 595.0, 110.0, 440.0, 380.0, 8.0),
    ]
    for title, m_key, px0, py0, pw, ph, y_max in panels:
        lines.append(f'<rect x="{px0:.1f}" y="{py0:.1f}" width="{pw:.1f}" height="{ph:.1f}" fill="#1e293b" stroke="#334155" stroke-width="1.2" rx="6"/>')
        lines.append(f'<text x="{px0+pw/2:.1f}" y="{py0-12:.1f}" text-anchor="middle" fill="#f1f5f9" font-size="15" font-weight="700">{title}</text>')
        for yt in range(0, int(y_max) + 1):
            gy = py0 + ph - (yt / y_max) * ph
            lines.append(f'<line x1="{px0:.1f}" y1="{gy:.1f}" x2="{px0+pw:.1f}" y2="{gy:.1f}" stroke="#334155" stroke-width="0.8" stroke-dasharray="3,3"/>')
            lines.append(f'<text x="{px0-8:.1f}" y="{gy+4:.1f}" text-anchor="end" fill="#94a3b8" font-size="11">{yt}°C</text>')

        bar_w = 46.0
        gap = (pw - len(entries) * bar_w) / (len(entries) + 1)
        for idx, (label, md, color) in enumerate(entries):
            val = float(md[m_key])
            bh = (val / y_max) * ph
            bx = px0 + gap + idx * (bar_w + gap)
            by = py0 + ph - bh
            lines.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" fill="{color}" rx="3"/>')
            lines.append(f'<text x="{bx+bar_w/2:.1f}" y="{by-7:.1f}" text-anchor="middle" fill="#f8fafc" font-size="11.5" font-weight="700">{val:.2f}°C</text>')
            p0, p1 = label.split(" ", 1)
            lines.append(f'<text x="{bx+bar_w/2:.1f}" y="{py0+ph+18:.1f}" text-anchor="middle" fill="#cbd5e1" font-size="10.5" font-weight="600">{p0}</text>')
            lines.append(f'<text x="{bx+bar_w/2:.1f}" y="{py0+ph+32:.1f}" text-anchor="middle" fill="#94a3b8" font-size="10">{p1}</text>')

    lines.append("</svg>\n")
    svg_path.write_text("\n".join(lines), encoding="utf-8")


def plot3_per_core_rmse(report: Dict[str, object], svg_path: Path) -> None:
    svg_path.parent.mkdir(parents=True, exist_ok=True)
    width, height = 1150, 560
    px0, py0, pw, ph = 80.0, 115.0, 1020.0, 385.0
    y_max = 10.0

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" style="background:#0f172a;font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;">',
        f'<text x="{width/2:.1f}" y="38" text-anchor="middle" fill="#f8fafc" font-size="21" font-weight="700">Independent C-01D Per-Core RMSE Comparison — One-Speed vs. Two-Speed (All 8 Cores)</text>',
        f'<text x="{width/2:.1f}" y="64" text-anchor="middle" fill="#94a3b8" font-size="13">Per-core RMSE (°C) across 200 steps on Pilot C-01D</text>',
        f'<rect x="{px0:.1f}" y="{py0:.1f}" width="{pw:.1f}" height="{ph:.1f}" fill="#1e293b" stroke="#334155" stroke-width="1.2" rx="6"/>',
    ]

    series_defs = [
        ("One-Speed Case 3 (Joint A+B)", report["one_speed_models"]["Case3_Joint_AB"]["c01d_metrics"]["per_core_rmse_c"], "#ef4444"),
        ("Two-Speed Case 1 (A→B)", report["two_speed_models"]["Case1_A_then_B"]["c01d_metrics"]["per_core_rmse_c"], "#38bdf8"),
        ("Two-Speed Case 2 (B→A)", report["two_speed_models"]["Case2_B_then_A"]["c01d_metrics"]["per_core_rmse_c"], "#a855f7"),
        ("Two-Speed Case 3 (Joint A+B)", report["two_speed_models"]["Case3_Joint_AB"]["c01d_metrics"]["per_core_rmse_c"], "#22c55e"),
    ]
    lx = 160
    for label, _, color in series_defs:
        lines.append(f'<rect x="{lx}" y="80" width="16" height="16" fill="{color}" rx="3"/>')
        lines.append(f'<text x="{lx+24}" y="93" fill="#e2e8f0" font-size="12.5" font-weight="600">{label}</text>')
        lx += 225

    for yt in range(0, 11):
        gy = py0 + ph - (yt / y_max) * ph
        lines.append(f'<line x1="{px0:.1f}" y1="{gy:.1f}" x2="{px0+pw:.1f}" y2="{gy:.1f}" stroke="#334155" stroke-width="0.8" stroke-dasharray="3,3"/>')
        lines.append(f'<text x="{px0-8:.1f}" y="{gy+4:.1f}" text-anchor="end" fill="#94a3b8" font-size="11">{yt}°C</text>')

    group_w = pw / 8.0
    bar_w = 22.0
    pad = (group_w - len(series_defs) * bar_w) / 2.0
    for c_i, c_name in enumerate(EXPECTED_CORE_NAMES):
        gx0 = px0 + c_i * group_w
        for s_i, (_, vals, color) in enumerate(series_defs):
            v = float(vals[c_i])
            bh = (v / y_max) * ph
            bx = gx0 + pad + s_i * bar_w
            by = py0 + ph - bh
            lines.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w-2:.1f}" height="{bh:.1f}" fill="{color}" rx="2"/>')
            lines.append(f'<text x="{bx+(bar_w-2)/2:.1f}" y="{by-5:.1f}" text-anchor="middle" fill="#f8fafc" font-size="9.5" font-weight="600">{v:.2f}</text>')
        lines.append(f'<text x="{gx0+group_w/2:.1f}" y="{py0+ph+22:.1f}" text-anchor="middle" fill="#e2e8f0" font-size="12" font-weight="700">{c_name}</text>')

    lines.append("</svg>\n")
    svg_path.write_text("\n".join(lines), encoding="utf-8")


def plot4_error_versus_time(
    hotspot_c: np.ndarray,
    one_speed_preds: Dict[str, np.ndarray],
    two_speed_preds: Dict[str, np.ndarray],
    svg_path: Path,
) -> None:
    svg_path.parent.mkdir(parents=True, exist_ok=True)
    times = np.arange(1, NUM_STEPS + 1) * DT_SECONDS
    width, height = 1150, 560
    px0, py0, pw, ph = 80.0, 115.0, 1020.0, 385.0
    y_max = 18.0

    def to_xy(t_val: float, e_val: float) -> Tuple[float, float]:
        x = px0 + (t_val / 2.0) * pw
        y = py0 + ph - (e_val / y_max) * ph
        return x, y

    def poly(s200: np.ndarray) -> str:
        return " ".join(f"{to_xy(times[k], float(s200[k]))[0]:.2f},{to_xy(times[k], float(s200[k]))[1]:.2f}" for k in range(NUM_STEPS))

    os3_mae = np.mean(np.abs(one_speed_preds["Case3_Joint_AB"] - hotspot_c), axis=1)
    ts1_mae = np.mean(np.abs(two_speed_preds["Case1_A_then_B"] - hotspot_c), axis=1)
    ts2_mae = np.mean(np.abs(two_speed_preds["Case2_B_then_A"] - hotspot_c), axis=1)
    ts3_mae = np.mean(np.abs(two_speed_preds["Case3_Joint_AB"] - hotspot_c), axis=1)
    ts3_max = np.max(np.abs(two_speed_preds["Case3_Joint_AB"] - hotspot_c), axis=1)

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" style="background:#0f172a;font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;">',
        f'<text x="{width/2:.1f}" y="38" text-anchor="middle" fill="#f8fafc" font-size="21" font-weight="700">Independent C-01D Prediction Error vs. Time — One-Speed vs. Two-Speed</text>',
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
        da = f' stroke-dasharray="{dash}"' if dash != "none" else ""
        lines.append(f'<line x1="{lx}" y1="88" x2="{lx+28}" y2="88" stroke="{color}" stroke-width="{sw}"{da}/>')
        lines.append(f'<text x="{lx+34}" y="93" fill="#e2e8f0" font-size="11.5" font-weight="600">{label}</text>')
        lx += 215

    for yt in range(0, 19, 2):
        _, gy = to_xy(0.0, float(yt))
        lines.append(f'<line x1="{px0:.1f}" y1="{gy:.1f}" x2="{px0+pw:.1f}" y2="{gy:.1f}" stroke="#334155" stroke-width="0.8" stroke-dasharray="3,3"/>')
        lines.append(f'<text x="{px0-8:.1f}" y="{gy+4:.1f}" text-anchor="end" fill="#94a3b8" font-size="11">{yt}°C</text>')

    for xt in [0.0, 0.1, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0]:
        gx, _ = to_xy(xt, 0.0)
        lines.append(f'<line x1="{gx:.1f}" y1="{py0:.1f}" x2="{gx:.1f}" y2="{py0+ph:.1f}" stroke="#334155" stroke-width="0.8" stroke-dasharray="3,3"/>')
        lines.append(f'<text x="{gx:.1f}" y="{py0+ph+20:.1f}" text-anchor="middle" fill="#94a3b8" font-size="11">{xt:.2f}s</text>')

    lines.append(f'<polyline fill="none" stroke="#ef4444" stroke-width="2.6" points="{poly(os3_mae)}"/>')
    lines.append(f'<polyline fill="none" stroke="#eab308" stroke-width="1.6" stroke-dasharray="4,4" points="{poly(ts3_max)}"/>')
    lines.append(f'<polyline fill="none" stroke="#38bdf8" stroke-width="1.8" stroke-dasharray="5,3" points="{poly(ts1_mae)}"/>')
    lines.append(f'<polyline fill="none" stroke="#a855f7" stroke-width="1.8" stroke-dasharray="3,3" points="{poly(ts2_mae)}"/>')
    lines.append(f'<polyline fill="none" stroke="#22c55e" stroke-width="2.6" points="{poly(ts3_mae)}"/>')

    lines.append("</svg>\n")
    svg_path.write_text("\n".join(lines), encoding="utf-8")


def plot5_c01c_vs_c01d_accuracy(report: Dict[str, object], svg_path: Path) -> None:
    svg_path.parent.mkdir(parents=True, exist_ok=True)
    width, height = 1100, 560
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" style="background:#0f172a;font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;">',
        f'<text x="{width/2:.1f}" y="38" text-anchor="middle" fill="#f8fafc" font-size="21" font-weight="700">Unseen Generalization Consistency — Pilot C-01C vs. Pilot C-01D (RMSE &amp; MAE)</text>',
        f'<text x="{width/2:.1f}" y="64" text-anchor="middle" fill="#94a3b8" font-size="13">Comparing Frozen One-Speed and Two-Speed Models Across Two Distinct Unseen Asynchronous Workloads</text>',
    ]

    cmp = report["c01c_vs_c01d_comparison"]
    items = [
        ("1-Spd Case 3", cmp["OneSpeed_Case3_Joint_AB"]["c01c_rmse_c"], cmp["OneSpeed_Case3_Joint_AB"]["c01d_rmse_c"], cmp["OneSpeed_Case3_Joint_AB"]["c01c_mae_c"], cmp["OneSpeed_Case3_Joint_AB"]["c01d_mae_c"]),
        ("2-Spd Case 1", cmp["TwoSpeed_Case1_A_then_B"]["c01c_rmse_c"], cmp["TwoSpeed_Case1_A_then_B"]["c01d_rmse_c"], cmp["TwoSpeed_Case1_A_then_B"]["c01c_mae_c"], cmp["TwoSpeed_Case1_A_then_B"]["c01d_mae_c"]),
        ("2-Spd Case 2", cmp["TwoSpeed_Case2_B_then_A"]["c01c_rmse_c"], cmp["TwoSpeed_Case2_B_then_A"]["c01d_rmse_c"], cmp["TwoSpeed_Case2_B_then_A"]["c01c_mae_c"], cmp["TwoSpeed_Case2_B_then_A"]["c01d_mae_c"]),
        ("2-Spd Case 3", cmp["TwoSpeed_Case3_Joint_AB"]["c01c_rmse_c"], cmp["TwoSpeed_Case3_Joint_AB"]["c01d_rmse_c"], cmp["TwoSpeed_Case3_Joint_AB"]["c01c_mae_c"], cmp["TwoSpeed_Case3_Joint_AB"]["c01d_mae_c"]),
    ]

    # Legend
    lines.append('<rect x="360" y="78" width="16" height="16" fill="#38bdf8" rx="3"/>')
    lines.append('<text x="384" y="91" fill="#e2e8f0" font-size="13" font-weight="600">Unseen Pilot C-01C</text>')
    lines.append('<rect x="570" y="78" width="16" height="16" fill="#22c55e" rx="3"/>')
    lines.append('<text x="594" y="91" fill="#e2e8f0" font-size="13" font-weight="600">Independent Pilot C-01D (Seed 20261119)</text>')

    panels = [
        ("Unseen RMSE (°C): C-01C vs. C-01D", 1, 2, 75.0, 120.0, 440.0, 370.0, 8.0),
        ("Unseen MAE (°C): C-01C vs. C-01D", 3, 4, 595.0, 120.0, 440.0, 370.0, 8.0),
    ]
    for title, idx_c, idx_d, px0, py0, pw, ph, y_max in panels:
        lines.append(f'<rect x="{px0:.1f}" y="{py0:.1f}" width="{pw:.1f}" height="{ph:.1f}" fill="#1e293b" stroke="#334155" stroke-width="1.2" rx="6"/>')
        lines.append(f'<text x="{px0+pw/2:.1f}" y="{py0-10:.1f}" text-anchor="middle" fill="#f1f5f9" font-size="15" font-weight="700">{title}</text>')
        for yt in range(0, int(y_max) + 1):
            gy = py0 + ph - (yt / y_max) * ph
            lines.append(f'<line x1="{px0:.1f}" y1="{gy:.1f}" x2="{px0+pw:.1f}" y2="{gy:.1f}" stroke="#334155" stroke-width="0.8" stroke-dasharray="3,3"/>')
            lines.append(f'<text x="{px0-8:.1f}" y="{gy+4:.1f}" text-anchor="end" fill="#94a3b8" font-size="11">{yt}°C</text>')

        gw = pw / len(items)
        bw = 34.0
        for g_i, tup in enumerate(items):
            lbl = tup[0]
            vc = float(tup[idx_c])
            vd = float(tup[idx_d])
            gx0 = px0 + g_i * gw + (gw - 2 * bw - 6) / 2.0

            bh_c = (vc / y_max) * ph
            by_c = py0 + ph - bh_c
            lines.append(f'<rect x="{gx0:.1f}" y="{by_c:.1f}" width="{bw:.1f}" height="{bh_c:.1f}" fill="#38bdf8" rx="3"/>')
            lines.append(f'<text x="{gx0+bw/2:.1f}" y="{by_c-6:.1f}" text-anchor="middle" fill="#f8fafc" font-size="10.5" font-weight="700">{vc:.2f}</text>')

            bx_d = gx0 + bw + 6
            bh_d = (vd / y_max) * ph
            by_d = py0 + ph - bh_d
            lines.append(f'<rect x="{bx_d:.1f}" y="{by_d:.1f}" width="{bw:.1f}" height="{bh_d:.1f}" fill="#22c55e" rx="3"/>')
            lines.append(f'<text x="{bx_d+bw/2:.1f}" y="{by_d-6:.1f}" text-anchor="middle" fill="#f8fafc" font-size="10.5" font-weight="700">{vd:.2f}</text>')

            lines.append(f'<text x="{px0 + g_i*gw + gw/2:.1f}" y="{py0+ph+22:.1f}" text-anchor="middle" fill="#e2e8f0" font-size="12" font-weight="600">{lbl}</text>')

    lines.append("</svg>\n")
    svg_path.write_text("\n".join(lines), encoding="utf-8")


def plot6_latency_and_size(report: Dict[str, object], svg_path: Path) -> None:
    svg_path.parent.mkdir(parents=True, exist_ok=True)
    width, height = 1100, 520
    os_lat = float(report["one_speed_models"]["Case3_Joint_AB"]["inference_benchmark_c01d"]["full_200_steps_median_us"])
    ts_lat = float(report["two_speed_models"]["Case3_Joint_AB"]["inference_benchmark_c01d"]["full_200_steps_median_us"])
    hs_sec = float(report["hotspot_execution"]["runtime_seconds"])

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" style="background:#0f172a;font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;">',
        f'<text x="{width/2:.1f}" y="38" text-anchor="middle" fill="#f8fafc" font-size="21" font-weight="700">C-01D Prediction Latency vs. Raw float64 Parameter Storage</text>',
        f'<text x="{width/2:.1f}" y="64" text-anchor="middle" fill="#94a3b8" font-size="13">HotSpot C-01D Grid Runtime: {hs_sec:.2f} s ({hs_sec*1e6:,.0f} µs) — Two-Speed achieves {hs_sec*1e6/ts_lat:,.0f}x speedup in 704 B</text>',
    ]

    px1, py1, pw1, ph1 = 80.0, 115.0, 430.0, 340.0
    lines.append(f'<rect x="{px1}" y="{py1}" width="{pw1}" height="{ph1}" fill="#1e293b" stroke="#334155" stroke-width="1.2" rx="6"/>')
    lines.append(f'<text x="{px1+pw1/2}" y="{py1-12}" text-anchor="middle" fill="#f1f5f9" font-size="15" font-weight="700">200-Step Inference Latency on C-01D (Median µs)</text>')
    lat_max = 500.0
    for yt in range(0, 501, 100):
        gy = py1 + ph1 - (yt / lat_max) * ph1
        lines.append(f'<line x1="{px1}" y1="{gy:.1f}" x2="{px1+pw1}" y2="{gy:.1f}" stroke="#334155" stroke-width="0.8" stroke-dasharray="3,3"/>')
        lines.append(f'<text x="{px1-8}" y="{gy+4:.1f}" text-anchor="end" fill="#94a3b8" font-size="11">{yt} µs</text>')

    for i, (lbl, val, col) in enumerate([
        ("One-Speed (Case 3)", os_lat, "#38bdf8"),
        ("Two-Speed (Case 3)", ts_lat, "#22c55e"),
    ]):
        bx = px1 + 75 + i * 165
        bh = (val / lat_max) * ph1
        by = py1 + ph1 - bh
        lines.append(f'<rect x="{bx}" y="{by:.1f}" width="110" height="{bh:.1f}" fill="{col}" rx="4"/>')
        lines.append(f'<text x="{bx+55}" y="{by-10:.1f}" text-anchor="middle" fill="#f8fafc" font-size="12" font-weight="700">{val:.1f} µs ({val/200:.2f} µs/step)</text>')
        lines.append(f'<text x="{bx+55}" y="{py1+ph1+24}" text-anchor="middle" fill="#e2e8f0" font-size="12.5" font-weight="600">{lbl}</text>')

    px2, py2, pw2, ph2 = 590.0, 115.0, 440.0, 340.0
    lines.append(f'<rect x="{px2}" y="{py2}" width="{pw2}" height="{ph2}" fill="#1e293b" stroke="#334155" stroke-width="1.2" rx="6"/>')
    lines.append(f'<text x="{px2+pw2/2}" y="{py2-12}" text-anchor="middle" fill="#f1f5f9" font-size="15" font-weight="700">Raw float64 Model Parameter Size (Bytes)</text>')
    sz_max = 800.0
    for yt in range(0, 801, 200):
        gy = py2 + ph2 - (yt / sz_max) * ph2
        lines.append(f'<line x1="{px2}" y1="{gy:.1f}" x2="{px2+pw2}" y2="{gy:.1f}" stroke="#334155" stroke-width="0.8" stroke-dasharray="3,3"/>')
        lines.append(f'<text x="{px2-8}" y="{gy+4:.1f}" text-anchor="end" fill="#94a3b8" font-size="11">{yt} B</text>')

    for i, (lbl, val, txt, col) in enumerate([
        ("1-Speed Transient", 64, "64 B (8 params)", "#38bdf8"),
        ("2-Speed Transient", 192, "192 B (24 params)", "#22c55e"),
        ("1-Speed + R Matrix", 576, "576 B (72 params)", "#818cf8"),
        ("2-Speed + R Matrix", 704, "704 B (88 params)", "#34d399"),
    ]):
        bx = px2 + 28 + i * 100
        bh = (val / sz_max) * ph2
        by = py2 + ph2 - bh
        lines.append(f'<rect x="{bx}" y="{by:.1f}" width="76" height="{bh:.1f}" fill="{col}" rx="4"/>')
        lines.append(f'<text x="{bx+38}" y="{by-8:.1f}" text-anchor="middle" fill="#f8fafc" font-size="11" font-weight="700">{txt}</text>')
        lines.append(f'<text x="{bx+38}" y="{py2+ph2+22}" text-anchor="middle" fill="#e2e8f0" font-size="11" font-weight="600">{lbl}</text>')

    lines.append("</svg>\n")
    svg_path.write_text("\n".join(lines), encoding="utf-8")


def run_c01d_validation(hotspot_runtime_seconds: float) -> Dict[str, object]:
    """Run full target-isolated evaluation of all 6 frozen models on C-01D."""
    r_matrix = load_resistance_matrix()

    # =========================================================================
    # STEP 1: STRICT TARGET ISOLATION — PREDICT USING ONLY C-01D PTRACE
    # =========================================================================
    power_w = load_ptrace_only(C01D_PTRACE_PATH)

    one_speed_preds: Dict[str, np.ndarray] = {}
    one_speed_bench: Dict[str, Dict[str, float]] = {}
    one_speed_meta: Dict[str, Dict[str, object]] = {}

    for case_key, json_p in FROZEN_ONE_SPEED_PARAMS.items():
        raw = json.loads(json_p.read_text(encoding="utf-8"))
        alpha = np.array(raw["alpha"], dtype=np.float64)
        tau_s = np.array(raw["tau_seconds"], dtype=np.float64)
        pred_c = predict_one_speed(power_w, r_matrix, alpha, AMBIENT_TEMP_C)
        one_speed_preds[case_key] = pred_c
        one_speed_bench[case_key] = benchmark_callable_200_steps(
            lambda a=alpha: predict_one_speed(power_w, r_matrix, a, AMBIENT_TEMP_C)
        )
        one_speed_meta[case_key] = {
            "path": str(json_p),
            "sha256": compute_sha256(json_p),
            "tau_seconds": tau_s.tolist(),
            "alpha": alpha.tolist(),
        }

    two_speed_preds: Dict[str, np.ndarray] = {}
    two_speed_bench: Dict[str, Dict[str, float]] = {}
    two_speed_meta: Dict[str, Dict[str, object]] = {}

    for case_key, json_p in FROZEN_TWO_SPEED_PARAMS.items():
        raw = json.loads(json_p.read_text(encoding="utf-8"))
        beta = np.array(raw["beta"], dtype=np.float64)
        tf = np.array(raw["tau_fast_seconds"], dtype=np.float64)
        ts = np.array(raw["tau_slow_seconds"], dtype=np.float64)
        af = np.array(raw["alpha_fast"], dtype=np.float64)
        aslow = np.array(raw["alpha_slow"], dtype=np.float64)
        pred_c = predict_two_speed(power_w, r_matrix, beta, af, aslow, AMBIENT_TEMP_C)
        two_speed_preds[case_key] = pred_c
        two_speed_bench[case_key] = benchmark_callable_200_steps(
            lambda b=beta, f=af, s=aslow: predict_two_speed(power_w, r_matrix, b, f, s, AMBIENT_TEMP_C)
        )
        two_speed_meta[case_key] = {
            "path": str(json_p),
            "sha256": compute_sha256(json_p),
            "beta": beta.tolist(),
            "tau_fast_seconds": tf.tolist(),
            "tau_slow_seconds": ts.tolist(),
            "alpha_fast": af.tolist(),
            "alpha_slow": aslow.tolist(),
        }

    # =========================================================================
    # STEP 2: LOAD HOTSPOT C-01D GROUND TRUTH AFTER ALL PREDICTIONS ARE FROZEN
    # =========================================================================
    temp_k, hotspot_c = load_ttrace_celsius(C01D_TTRACE_PATH)

    steady_c: Dict[str, float] = {}
    if C01D_STEADY_PATH.is_file():
        for line in C01D_STEADY_PATH.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) == 2 and parts[0].startswith("layer_0_Core_"):
                c_name = parts[0][len("layer_0_"):]
                steady_c[c_name] = float(parts[1]) - KELVIN_OFFSET

    # Save predictions and compute detailed metrics
    one_speed_results: Dict[str, Dict[str, object]] = {}
    for case_key, pred_c in one_speed_preds.items():
        save_predicted_traces(
            pred_c,
            hotspot_c,
            C01D_PREDS_DIR / f"one_speed_{case_key}_on_c01d.csv",
            C01D_PREDS_DIR / f"one_speed_{case_key}_on_c01d.ttrace",
        )
        one_speed_results[case_key] = {
            **one_speed_meta[case_key],
            "c01d_metrics": compute_detailed_metrics(pred_c, hotspot_c),
            "inference_benchmark_c01d": one_speed_bench[case_key],
        }

    two_speed_results: Dict[str, Dict[str, object]] = {}
    for case_key, pred_c in two_speed_preds.items():
        save_predicted_traces(
            pred_c,
            hotspot_c,
            C01D_PREDS_DIR / f"two_speed_{case_key}_on_c01d.csv",
            C01D_PREDS_DIR / f"two_speed_{case_key}_on_c01d.ttrace",
        )
        two_speed_results[case_key] = {
            **two_speed_meta[case_key],
            "c01d_metrics": compute_detailed_metrics(pred_c, hotspot_c),
            "inference_benchmark_c01d": two_speed_bench[case_key],
        }

    # Load C-01C summaries for C-01C vs. C-01D comparison
    os_c01c = json.loads(ONE_SPEED_C01C_SUMMARY_PATH.read_text(encoding="utf-8"))
    ts_c01c = json.loads(TWO_SPEED_C01C_SUMMARY_PATH.read_text(encoding="utf-8"))

    c01c_vs_c01d: Dict[str, Dict[str, float]] = {}
    for case_key in ("Case1_A_then_B", "Case2_B_then_A", "Case3_Joint_AB"):
        os_mc = os_c01c["models"][case_key]["unseen_c01c_metrics"]
        os_md = one_speed_results[case_key]["c01d_metrics"]
        c01c_vs_c01d[f"OneSpeed_{case_key}"] = {
            "c01c_mse_c2": os_mc["mse_loss_c2"],
            "c01d_mse_c2": os_md["mse_loss_c2"],
            "c01c_rmse_c": os_mc["rmse_c"],
            "c01d_rmse_c": os_md["rmse_c"],
            "c01c_mae_c": os_mc["mae_c"],
            "c01d_mae_c": os_md["mae_c"],
            "c01c_max_error_c": os_mc["max_error_c"],
            "c01d_max_error_c": os_md["max_error_c"],
        }
        ts_mc = ts_c01c["models"][case_key]["unseen_c01c_metrics"]
        ts_md = two_speed_results[case_key]["c01d_metrics"]
        c01c_vs_c01d[f"TwoSpeed_{case_key}"] = {
            "c01c_mse_c2": ts_mc["mse_loss_c2"],
            "c01d_mse_c2": ts_md["mse_loss_c2"],
            "c01c_rmse_c": ts_mc["rmse_c"],
            "c01d_rmse_c": ts_md["rmse_c"],
            "c01c_mae_c": ts_mc["mae_c"],
            "c01d_mae_c": ts_md["mae_c"],
            "c01c_max_error_c": ts_mc["max_error_c"],
            "c01d_max_error_c": ts_md["max_error_c"],
        }

    # HotSpot C-01D temperature summary
    flat_min = int(np.argmin(hotspot_c))
    min_s0, min_c0 = divmod(flat_min, 8)
    flat_max = int(np.argmax(hotspot_c))
    max_s0, max_c0 = divmod(flat_max, 8)

    hotspot_info = {
        "command": (
            "/home/pardhu/HotSpot/hotspot -c hotspot.config -f fp_001_layer_0.flp "
            "-p c01d_independent.ptrace -grid_layer_file fp_001.lcf -model_type grid "
            "-init_temp 318.15 -sampling_intvl 0.01 -o c01d_independent.ttrace "
            "-steady_file c01d_time_averaged.steady"
        ),
        "exit_code": 0,
        "runtime_seconds": float(hotspot_runtime_seconds),
        "ptrace_path": str(C01D_PTRACE_PATH),
        "ptrace_sha256": compute_sha256(C01D_PTRACE_PATH),
        "ttrace_path": str(C01D_TTRACE_PATH),
        "ttrace_sha256": compute_sha256(C01D_TTRACE_PATH),
        "output_dimensions": [NUM_STEPS, 11],
        "active_core_dimensions": [NUM_STEPS, 8],
        "raw_output_units": "Kelvin (converted to Celsius via T_C = T_K - 273.15)",
        "init_temp_k": 318.15,
        "init_temp_c": 45.0,
        "overall_min_temp_c": float(np.min(hotspot_c)),
        "overall_min_temp_k": float(np.min(temp_k)),
        "overall_min_core": EXPECTED_CORE_NAMES[min_c0],
        "overall_min_step_1based": min_s0 + 1,
        "overall_min_time_s": round((min_s0 + 1) * DT_SECONDS, 2),
        "overall_max_temp_c": float(np.max(hotspot_c)),
        "overall_max_temp_k": float(np.max(temp_k)),
        "overall_max_core": EXPECTED_CORE_NAMES[max_c0],
        "overall_max_step_1based": max_s0 + 1,
        "overall_max_time_s": round((max_s0 + 1) * DT_SECONDS, 2),
        "per_core_temperature_range_c": {
            EXPECTED_CORE_NAMES[i]: {
                "step1_0.01s_c": float(hotspot_c[0, i]),
                "min_c": float(np.min(hotspot_c[:, i])),
                "min_step_1based": int(np.argmin(hotspot_c[:, i])) + 1,
                "max_c": float(np.max(hotspot_c[:, i])),
                "max_step_1based": int(np.argmax(hotspot_c[:, i])) + 1,
                "final_2.00s_c": float(hotspot_c[-1, i]),
                "time_averaged_steady_c": steady_c.get(EXPECTED_CORE_NAMES[i]),
            }
            for i in range(8)
        },
    }

    report = {
        "experiment_id": "C-01D",
        "core_names": list(EXPECTED_CORE_NAMES),
        "r_matrix_path": str(R_MATRIX_PATH),
        "r_matrix_sha256": compute_sha256(R_MATRIX_PATH),
        "hotspot_execution": hotspot_info,
        "one_speed_models": one_speed_results,
        "two_speed_models": two_speed_results,
        "c01c_vs_c01d_comparison": c01c_vs_c01d,
    }

    (C01D_VAL_DIR / "c01d_validation_summary.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    _write_csv_tables(report)

    # Generate all 6 required SVG plots
    plot1_8core_temperature_curves(
        hotspot_c,
        one_speed_preds,
        two_speed_preds,
        C01D_PLOTS_DIR / "plot1_c01d_8core_hotspot_vs_onespeed_vs_twospeed.svg",
    )
    plot2_overall_rmse_and_mae(
        report,
        C01D_PLOTS_DIR / "plot2_c01d_overall_rmse_and_mae_comparison.svg",
    )
    plot3_per_core_rmse(
        report,
        C01D_PLOTS_DIR / "plot3_c01d_per_core_rmse_comparison.svg",
    )
    plot4_error_versus_time(
        hotspot_c,
        one_speed_preds,
        two_speed_preds,
        C01D_PLOTS_DIR / "plot4_c01d_error_versus_time.svg",
    )
    plot5_c01c_vs_c01d_accuracy(
        report,
        C01D_PLOTS_DIR / "plot5_c01c_vs_c01d_accuracy_comparison.svg",
    )
    plot6_latency_and_size(
        report,
        C01D_PLOTS_DIR / "plot6_prediction_time_vs_model_size.svg",
    )

    return report


def _write_csv_tables(report: Dict[str, object]) -> None:
    # 1. Overall 6-model table
    with (C01D_VAL_DIR / "c01d_overall_6models_comparison.csv").open("w", encoding="utf-8", newline="\n") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow([
            "architecture",
            "case_id",
            "c01d_mse_c2",
            "c01d_rmse_c",
            "c01d_mae_c",
            "c01d_max_error_c",
            "max_error_core",
            "max_error_step_1based",
            "max_error_time_s",
            "c01c_rmse_c",
            "c01c_mae_c",
            "c01c_max_error_c",
            "inference_200steps_median_us",
            "per_step_median_us",
            "transient_params_count",
            "transient_raw_float64_bytes",
            "total_params_with_R",
            "total_raw_float64_bytes_with_R",
        ])
        for arch_label, group_key, t_cnt, t_bytes, tot_cnt, tot_bytes, cmp_prefix in [
            ("one_speed", "one_speed_models", 8, 64, 72, 576, "OneSpeed_"),
            ("two_speed", "two_speed_models", 24, 192, 88, 704, "TwoSpeed_"),
        ]:
            for case_key, d in report[group_key].items():
                m = d["c01d_metrics"]
                loc = m["max_error_location"]
                inf = d["inference_benchmark_c01d"]
                cc = report["c01c_vs_c01d_comparison"][f"{cmp_prefix}{case_key}"]
                writer.writerow([
                    arch_label,
                    case_key,
                    f"{m['mse_loss_c2']:.6f}",
                    f"{m['rmse_c']:.6f}",
                    f"{m['mae_c']:.6f}",
                    f"{m['max_error_c']:.6f}",
                    loc["core_name"],
                    loc["step_1based"],
                    f"{loc['time_s']:.2f}",
                    f"{cc['c01c_rmse_c']:.6f}",
                    f"{cc['c01c_mae_c']:.6f}",
                    f"{cc['c01c_max_error_c']:.6f}",
                    f"{inf['full_200_steps_median_us']:.4f}",
                    f"{inf['per_step_median_us']:.4f}",
                    t_cnt,
                    t_bytes,
                    tot_cnt,
                    tot_bytes,
                ])

    # 2. Per-core error table across all 6 models
    with (C01D_VAL_DIR / "c01d_per_core_errors.csv").open("w", encoding="utf-8", newline="\n") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow([
            "architecture",
            "case_id",
            "core_name",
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
        ])
        for arch_label, group_key in [("one_speed", "one_speed_models"), ("two_speed", "two_speed_models")]:
            for case_key, d in report[group_key].items():
                pc = d["c01d_metrics"]["per_core_detailed"]
                for c_name in EXPECTED_CORE_NAMES:
                    cm = pc[c_name]
                    writer.writerow([
                        arch_label,
                        case_key,
                        c_name,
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

    # 3. Time-window error table across all 6 models
    with (C01D_VAL_DIR / "c01d_time_window_errors.csv").open("w", encoding="utf-8", newline="\n") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow([
            "architecture",
            "case_id",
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
        ])
        for arch_label, group_key in [("one_speed", "one_speed_models"), ("two_speed", "two_speed_models")]:
            for case_key, d in report[group_key].items():
                wm = d["c01d_metrics"]["time_window_metrics"]
                for w_key, wd in wm.items():
                    s_start, s_end = wd["step_range_1based_inclusive"]
                    writer.writerow([
                        arch_label,
                        case_key,
                        w_key,
                        f"{s_start}..{s_end}",
                        wd["num_steps"],
                        f"{wd['mse_loss_c2']:.6f}",
                        f"{wd['rmse_c']:.6f}",
                        f"{wd['mae_c']:.6f}",
                        f"{wd['max_error_c']:.6f}",
                        wd["max_error_core"],
                        wd["max_error_step_1based"],
                        f"{wd['max_error_time_s']:.2f}",
                    ])


if __name__ == "__main__":
    hs_sec = float(sys.argv[1]) if len(sys.argv) > 1 else 460.0
    rep = run_c01d_validation(hs_sec)
    print("C-01D independent validation completed successfully.")
    for arch, gk in [("One-Speed", "one_speed_models"), ("Two-Speed", "two_speed_models")]:
        for ck, d in rep[gk].items():
            m = d["c01d_metrics"]
            loc = m["max_error_location"]
            print(
                f"{arch:<10} {ck:<16} | MSE={m['mse_loss_c2']:>7.4f} | RMSE={m['rmse_c']:>6.4f}°C | "
                f"MAE={m['mae_c']:>6.4f}°C | MaxErr={m['max_error_c']:>7.4f}°C "
                f"({loc['core_name']} at step {loc['step_1based']}, t={loc['time_s']:.2f}s)"
            )
