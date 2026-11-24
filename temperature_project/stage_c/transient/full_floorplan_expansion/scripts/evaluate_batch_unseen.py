#!/usr/bin/env python3
"""
Step 8 Phase 5 — Frozen Unseen Workload C Validation & Batch Comparison Plots.

Verifies frozen parameter SHA-256 hashes BEFORE and AFTER evaluation, evaluates
Workload C strictly target-isolated (zero calibration/optimization), computes
RMSE/MAE/MaxErr/per-core/Early-Mid-Late windows/latency/storage, and generates
comparison SVG plots.
"""

import argparse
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
PILOT_GEN_DIR = PROJECT_ROOT / "stage_c/transient/multi_floorplan_pilot/generalized_models"
EXPANSION_ROOT = PROJECT_ROOT / "stage_c/transient/full_floorplan_expansion"
SIMULATIONS_ROOT = EXPANSION_ROOT / "simulations"
CALIBRATIONS_ROOT = EXPANSION_ROOT / "calibrations"
VALIDATIONS_ROOT = EXPANSION_ROOT / "validations"
PREDS_ROOT = VALIDATIONS_ROOT / "predictions"
PLOTS_ROOT = EXPANSION_ROOT / "plots"

sys.path.insert(0, str(PILOT_GEN_DIR))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from batch_registry import EXPANSION_BATCHES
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
from workload_generator import NUM_STEPS

THREE_WINDOWS: List[Tuple[str, int, int]] = [
    ("early_0.00_0.10s", 0, 10),
    ("mid_0.10_1.00s", 10, 100),
    ("late_1.00_2.00s", 100, 200),
]

PRIOR_4_REFERENCE = [
    ("Style_1/fp_001\n(Ref C-01D)", 7.189042, 1.861469),
    ("Style_2/fp_003\n(Step 7)", 7.836968, 1.706552),
    ("Style_3/fp_001\n(Step 7)", 5.889340, 1.508514),
    ("Style_4/fp_007\n(Step 7)", 5.576078, 1.605945),
]


def compute_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def benchmark_inference(model, power_w: np.ndarray, warmup: int = 200, runs: int = 2000) -> Dict[str, float]:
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
        "trajectory_200steps_median_us": round(med, 4),
        "trajectory_200steps_mean_us": round(mean, 4),
        "trajectory_200steps_p95_us": round(p95, 4),
        "per_step_median_us": round(med / NUM_STEPS, 4),
    }


def save_pred_traces(pred_c: np.ndarray, target_c: np.ndarray, core_names: Tuple[str, ...], csv_path: Path, tt_path: Path) -> None:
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
    with tt_path.open("w", encoding="utf-8", newline="\n") as f:
        f.write("\t".join(core_names) + "\n")
        for k in range(NUM_STEPS):
            f.write("\t".join(f"{pred_k[k, i]:.2f}" for i in range(len(core_names))) + "\n")


def plot_batch_vs_prior_rmse(batch_id: str, summary_rows: List[dict], svg_path: Path) -> None:
    svg_path.parent.mkdir(parents=True, exist_ok=True)
    width, height = 1240, 520
    px0, py0, pw, ph = 80.0, 115.0, 1110.0, 330.0
    y_max = 9.5
    bars = list(PRIOR_4_REFERENCE) + [
        (f'{r["full_name"]}\n({batch_id})', r["one_speed_unseen_rmse_c"], r["two_speed_unseen_rmse_c"])
        for r in summary_rows
    ]
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" style="background:#0f172a;font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;">',
        f'<text x="{width/2:.1f}" y="38" text-anchor="middle" fill="#f8fafc" font-size="21" font-weight="700">Step 8 {batch_id.upper()} — Unseen Workload C RMSE vs. 4 Previously Validated Floorplans</text>',
        f'<text x="{width/2:.1f}" y="64" text-anchor="middle" fill="#94a3b8" font-size="13">Red = Frozen One-Speed (576 B) | Green = Frozen Two-Speed (704 B)</text>',
        f'<rect x="{px0}" y="{py0}" width="{pw}" height="{ph}" fill="#1e293b" stroke="#334155" stroke-width="1.2" rx="6"/>',
    ]
    for yt in range(0, 10):
        gy = py0 + ph - (yt / y_max) * ph
        lines.append(f'<line x1="{px0}" y1="{gy:.1f}" x2="{px0+pw}" y2="{gy:.1f}" stroke="#334155" stroke-width="0.7" stroke-dasharray="3,3"/>')
        lines.append(f'<text x="{px0-10}" y="{gy+4:.1f}" text-anchor="end" fill="#94a3b8" font-size="11">{yt}°C</text>')
    gw = pw / len(bars)
    bw = 44.0
    for idx, (lbl, v1, v2) in enumerate(bars):
        gx0 = px0 + idx * gw + (gw - 2 * bw - 10) / 2.0
        h1, h2 = (v1 / y_max) * ph, (v2 / y_max) * ph
        lines.append(f'<rect x="{gx0:.1f}" y="{py0+ph-h1:.1f}" width="{bw}" height="{h1:.1f}" fill="#ef4444" rx="3"/>')
        lines.append(f'<text x="{gx0+bw/2:.1f}" y="{py0+ph-h1-6:.1f}" text-anchor="middle" fill="#f8fafc" font-size="11" font-weight="700">{v1:.2f}</text>')
        bx2 = gx0 + bw + 10
        lines.append(f'<rect x="{bx2:.1f}" y="{py0+ph-h2:.1f}" width="{bw}" height="{h2:.1f}" fill="#22c55e" rx="3"/>')
        lines.append(f'<text x="{bx2+bw/2:.1f}" y="{py0+ph-h2-6:.1f}" text-anchor="middle" fill="#f8fafc" font-size="11" font-weight="700">{v2:.2f}</text>')
        l0, l1 = lbl.split("\n")
        lines.append(f'<text x="{px0+idx*gw+gw/2:.1f}" y="{py0+ph+20:.1f}" text-anchor="middle" fill="#e2e8f0" font-size="11.5" font-weight="700">{l0}</text>')
        lines.append(f'<text x="{px0+idx*gw+gw/2:.1f}" y="{py0+ph+35:.1f}" text-anchor="middle" fill="#94a3b8" font-size="10.5">{l1}</text>')
    lines.append("</svg>\n")
    svg_path.write_text("\n".join(lines), encoding="utf-8")


def plot_batch_trajectories(batch_id: str, eval_data: Dict[str, dict], svg_path: Path) -> None:
    svg_path.parent.mkdir(parents=True, exist_ok=True)
    times = np.concatenate(([0.0], np.arange(1, NUM_STEPS + 1) * 0.01))
    n_rows = len(eval_data)
    width, height = 1320, 140 + 260 * n_rows
    m_top, m_left, h_gap, v_gap = 115, 75, 65, 50
    pw = (width - m_left - 45 - h_gap) / 2.0
    ph = 210.0
    y_min, y_max = 44.0, 78.0

    def to_xy(px0: float, py0: float, tv: float, tempv: float) -> Tuple[float, float]:
        return px0 + (tv / 2.0) * pw, py0 + ph - ((tempv - y_min) / (y_max - y_min)) * ph

    def poly(px0: float, py0: float, arr: np.ndarray) -> str:
        full = np.concatenate(([45.0], arr))
        return " ".join(f"{to_xy(px0, py0, times[k], float(full[k]))[0]:.2f},{to_xy(px0, py0, times[k], float(full[k]))[1]:.2f}" for k in range(len(times)))

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" style="background:#0f172a;font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;">',
        f'<text x="{width/2:.1f}" y="36" text-anchor="middle" fill="#f8fafc" font-size="21" font-weight="700">Step 8 {batch_id.upper()} — Unseen Workload C Trajectories (Representative Big &amp; Little Cores)</text>',
        f'<text x="{width/2:.1f}" y="60" text-anchor="middle" fill="#94a3b8" font-size="13">Blue = HotSpot Ground Truth | Red Dashed = Frozen One-Speed | Green = Frozen Two-Speed</text>',
    ]
    for r_i, (full_name, ed) in enumerate(eval_data.items()):
        spec = ed["spec"]
        big_i = next(i for i, b in enumerate(spec.active_cores) if b.core_type == "Big")
        lit_i = next(i for i, b in enumerate(spec.active_cores) if b.core_type == "Little")
        py0 = m_top + r_i * (ph + v_gap)
        for c_col, c_i in enumerate([big_i, lit_i]):
            px0 = m_left + c_col * (pw + h_gap)
            blk = spec.active_cores[c_i]
            lines.append(f'<rect x="{px0:.1f}" y="{py0:.1f}" width="{pw:.1f}" height="{ph:.1f}" fill="#1e293b" stroke="#334155" stroke-width="1.2" rx="4"/>')
            for yt in range(45, 76, 5):
                _, gy = to_xy(px0, py0, 0.0, float(yt))
                lines.append(f'<line x1="{px0:.1f}" y1="{gy:.1f}" x2="{px0+pw:.1f}" y2="{gy:.1f}" stroke="#334155" stroke-width="0.7" stroke-dasharray="3,3"/>')
                lines.append(f'<text x="{px0-8:.1f}" y="{gy+4:.1f}" text-anchor="end" fill="#94a3b8" font-size="10.5">{yt}°C</text>')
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", required=True, choices=list(EXPANSION_BATCHES.keys()))
    args = parser.parse_args()

    VALIDATIONS_ROOT.mkdir(parents=True, exist_ok=True)
    PREDS_ROOT.mkdir(parents=True, exist_ok=True)
    PLOTS_ROOT.mkdir(parents=True, exist_ok=True)

    cal_sum = json.loads((CALIBRATIONS_ROOT / f"{args.batch}_calibration_summary.json").read_text(encoding="utf-8"))
    runs_sum = json.loads((SIMULATIONS_ROOT / f"{args.batch}_hotspot_runs_summary.json").read_text(encoding="utf-8"))
    run_c_map = {r["full_name"]: r for r in runs_sum["runs"] if r["workload"] == "C_validation"}

    pre_hashes: Dict[str, str] = {}
    eval_data: Dict[str, dict] = {}
    summary_rows: List[dict] = []
    per_core_rows: List[dict] = []
    window_rows: List[dict] = []

    for full_name, tag, seed_c in EXPANSION_BATCHES[args.batch]:
        spec = load_floorplan_spec(DATASET_2D_DIR / full_name, full_name)
        cal_entry = cal_sum["floorplans"][full_name]
        os_path = Path(cal_entry["one_speed_param_file"])
        ts_path = Path(cal_entry["two_speed_param_file"])
        os_sha = compute_sha256(os_path)
        ts_sha = compute_sha256(ts_path)
        assert os_sha == cal_entry["one_speed_param_sha256"]
        assert ts_sha == cal_entry["two_speed_param_sha256"]
        pre_hashes[str(os_path)] = os_sha
        pre_hashes[str(ts_path)] = ts_sha

        os_d = json.loads(os_path.read_text(encoding="utf-8"))
        ts_d = json.loads(ts_path.read_text(encoding="utf-8"))
        assert os_d["optimizer"]["success"] is True and ts_d["optimizer"]["all_cores_success"] is True

        m1 = GeneralizedOneSpeedModel.from_tau(spec.r_matrix, np.array(os_d["tau_seconds"]), spec.active_core_names)
        beta, tf, ts = np.array(ts_d["beta"]), np.array(ts_d["tau_fast_seconds"]), np.array(ts_d["tau_slow_seconds"])
        validate_two_speed_constraints(beta, tf, ts, spec.num_active_cores)
        m2 = GeneralizedTwoSpeedModel.from_physical_params(spec.r_matrix, beta, tf, ts, spec.active_core_names)

        sim_base = SIMULATIONS_ROOT / tag
        p_c_path = sim_base / "workload_c_validation" / f"{tag}_c_validation.ptrace"
        t_c_path = sim_base / "workload_c_validation" / f"{tag}_c_validation.ttrace"
        p_c = parse_ptrace_for_spec(p_c_path, spec, expected_steps=NUM_STEPS)

        # Predict strictly BEFORE loading ground truth
        os_pred = m1.predict_sequence_c(p_c, init_temp_c=AMBIENT_TEMP_C)
        ts_pred = m2.predict_sequence_c(p_c, init_temp_c=AMBIENT_TEMP_C)
        assert np.all(np.isfinite(os_pred)) and np.all(np.isfinite(ts_pred))

        os_bench = benchmark_inference(m1, p_c)
        ts_bench = benchmark_inference(m2, p_c)

        assert compute_sha256(t_c_path) == run_c_map[full_name]["ttrace_sha256"]
        _, hs_c = parse_ttrace_celsius_for_spec(t_c_path, spec, expected_steps=NUM_STEPS)

        os_met = compute_error_metrics(os_pred, hs_c, spec.active_core_names)
        ts_met = compute_error_metrics(ts_pred, hs_c, spec.active_core_names)
        save_pred_traces(os_pred, hs_c, spec.active_core_names, PREDS_ROOT / f"{tag}_one_speed_on_workload_c.csv", PREDS_ROOT / f"{tag}_one_speed_on_workload_c.ttrace")
        save_pred_traces(ts_pred, hs_c, spec.active_core_names, PREDS_ROOT / f"{tag}_two_speed_on_workload_c.csv", PREDS_ROOT / f"{tag}_two_speed_on_workload_c.ttrace")

        eval_data[full_name] = {"spec": spec, "hs_c": hs_c, "os_pred": os_pred, "ts_pred": ts_pred, "os_metrics": os_met, "ts_metrics": ts_met}

        red_pct = 100.0 * (os_met["rmse_c"] - ts_met["rmse_c"]) / os_met["rmse_c"]
        factor = os_met["rmse_c"] / ts_met["rmse_c"]
        die_area_mm2 = round((spec.die_width_m * 1e3) * (spec.die_height_m * 1e3), 2)

        summary_rows.append(
            {
                "batch": args.batch,
                "full_name": full_name,
                "tag": tag,
                "num_cores_N": spec.num_active_cores,
                "num_passive_fill": spec.num_passive_blocks,
                "die_area_mm2": die_area_mm2,
                "workload_c_seed": seed_c,
                "hotspot_c_runtime_s": run_c_map[full_name]["runtime_seconds"],
                "one_speed_unseen_rmse_c": round(os_met["rmse_c"], 6),
                "one_speed_unseen_mae_c": round(os_met["mae_c"], 6),
                "one_speed_unseen_max_c": round(os_met["max_error_c"], 6),
                "two_speed_unseen_rmse_c": round(ts_met["rmse_c"], 6),
                "two_speed_unseen_mae_c": round(ts_met["mae_c"], 6),
                "two_speed_unseen_max_c": round(ts_met["max_error_c"], 6),
                "rmse_reduction_pct": round(red_pct, 4),
                "rmse_improvement_factor": round(factor, 4),
                "one_speed_median_200steps_us": os_bench["trajectory_200steps_median_us"],
                "two_speed_median_200steps_us": ts_bench["trajectory_200steps_median_us"],
                "two_speed_p95_200steps_us": ts_bench["trajectory_200steps_p95_us"],
                "one_speed_raw_bytes_with_R": m1.raw_float64_bytes,
                "two_speed_raw_bytes_with_R": m2.raw_float64_bytes,
                "one_speed_param_sha256": os_sha,
                "two_speed_param_sha256": ts_sha,
            }
        )

        for c_i, blk in enumerate(spec.active_cores):
            per_core_rows.append(
                {
                    "batch": args.batch,
                    "full_name": full_name,
                    "core_name": blk.name,
                    "core_type": blk.core_type,
                    "one_speed_rmse_c": round(os_met["per_core_rmse_c"][c_i], 6),
                    "two_speed_rmse_c": round(ts_met["per_core_rmse_c"][c_i], 6),
                    "two_speed_mae_c": round(ts_met["per_core_mae_c"][c_i], 6),
                    "two_speed_max_c": round(ts_met["per_core_max_error_c"][c_i], 6),
                    "rmse_improvement_factor": round(os_met["per_core_rmse_c"][c_i] / ts_met["per_core_rmse_c"][c_i], 4),
                }
            )

        d1, d2 = os_pred - hs_c, ts_pred - hs_c
        for w_key, s0, s1 in THREE_WINDOWS:
            w1 = float(np.sqrt(np.mean(d1[s0:s1] ** 2)))
            w2 = float(np.sqrt(np.mean(d2[s0:s1] ** 2)))
            window_rows.append(
                {
                    "batch": args.batch,
                    "full_name": full_name,
                    "window": w_key,
                    "steps_1based": f"{s0+1}..{s1}",
                    "one_speed_rmse_c": round(w1, 6),
                    "two_speed_rmse_c": round(w2, 6),
                    "rmse_improvement_factor": round(w1 / w2, 4),
                }
            )

    post_hashes = {p: compute_sha256(Path(p)) for p in pre_hashes}
    assert pre_hashes == post_hashes, "Frozen parameter hash changed during validation!"

    with (VALIDATIONS_ROOT / f"{args.batch}_unseen_comparison.csv").open("w", encoding="utf-8", newline="\n") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(summary_rows)

    with (VALIDATIONS_ROOT / f"{args.batch}_per_core_unseen_errors.csv").open("w", encoding="utf-8", newline="\n") as f:
        w = csv.DictWriter(f, fieldnames=list(per_core_rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(per_core_rows)

    with (VALIDATIONS_ROOT / f"{args.batch}_time_window_unseen_errors.csv").open("w", encoding="utf-8", newline="\n") as f:
        w = csv.DictWriter(f, fieldnames=list(window_rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(window_rows)

    write_json_atomic(
        VALIDATIONS_ROOT / f"{args.batch}_validation_summary.json",
        {
            "batch": args.batch,
            "environment": {
                "python_version": sys.version.split()[0],
                "numpy_version": np.__version__,
                "platform": platform.platform(),
                "cpu_count": os.cpu_count(),
            },
            "frozen_parameter_hashes_verified_before_and_after": post_hashes,
            "per_floorplan_summary": summary_rows,
            "equal_weight_batch_averages": {
                "one_speed_mean_rmse_c": round(float(np.mean([r["one_speed_unseen_rmse_c"] for r in summary_rows])), 6),
                "two_speed_mean_rmse_c": round(float(np.mean([r["two_speed_unseen_rmse_c"] for r in summary_rows])), 6),
                "mean_rmse_reduction_pct": round(float(np.mean([r["rmse_reduction_pct"] for r in summary_rows])), 4),
                "mean_rmse_improvement_factor": round(float(np.mean([r["rmse_improvement_factor"] for r in summary_rows])), 4),
            },
        },
    )

    plot_batch_vs_prior_rmse(args.batch, summary_rows, PLOTS_ROOT / f"{args.batch}_unseen_rmse_vs_prior4.svg")
    plot_batch_trajectories(args.batch, eval_data, PLOTS_ROOT / f"{args.batch}_unseen_trajectories.svg")

    print(f"Batch {args.batch} Frozen Unseen Validation completed successfully:")
    for r in summary_rows:
        print(
            f"{r['full_name']:<15} | 1-Spd RMSE={r['one_speed_unseen_rmse_c']:.4f}°C | "
            f"2-Spd RMSE={r['two_speed_unseen_rmse_c']:.4f}°C | "
            f"Red={r['rmse_reduction_pct']:.2f}% ({r['rmse_improvement_factor']:.2f}x) | "
            f"Lat={r['two_speed_median_200steps_us']:.1f} µs"
        )


if __name__ == "__main__":
    main()
