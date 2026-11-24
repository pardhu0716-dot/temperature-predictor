#!/usr/bin/env python3
"""
Checkpoint 3 — Per-Floorplan Joint A+B Calibration & Training-Only Visualization.

Calibrates GeneralizedOneSpeedModel and GeneralizedTwoSpeedModel independently for:
  - Style_2/fp_003
  - Style_3/fp_001
  - Style_4/fp_007

STRICT LEAKAGE PREVENTION:
  - Loads ONLY Workloads A (constant) and B (synchronous dynamic) for calibration.
  - NEVER reads, loads, or inspects Workload C (.ptrace or .ttrace).
  - Freezes and saves all 6 parameter JSON files with SHA-256 hashes.
  - Generates training-only comparison CSVs and SVG plots on Workloads A and B.
"""

import csv
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

PROJECT_ROOT = Path("/home/pardhu/temperature_project")
DATASET_2D_DIR = PROJECT_ROOT / "dataset/Sample_dataset/2D_floorplans"
PILOT_ROOT = PROJECT_ROOT / "stage_c/transient/multi_floorplan_pilot"
SIMULATIONS_ROOT = PILOT_ROOT / "simulations"
CALIBRATIONS_ROOT = PILOT_ROOT / "calibrations"
PLOTS_ROOT = PILOT_ROOT / "plots"

sys.path.insert(0, str(PILOT_ROOT / "generalized_models"))

from calibration import calibrate_one_speed_joint, calibrate_two_speed_joint
from floorplan_metadata import (
    AMBIENT_TEMP_C,
    load_floorplan_spec,
    parse_ptrace_for_spec,
    parse_ttrace_celsius_for_spec,
)
from transient_models import compute_error_metrics
from workload_generator import FLOORPLAN_TAGS, NUM_STEPS


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def plot_training_curves_ab(
    full_name: str,
    tag: str,
    core_names: Tuple[str, ...],
    core_types: Dict[str, str],
    hs_a: np.ndarray,
    os_a: np.ndarray,
    ts_a: np.ndarray,
    hs_b: np.ndarray,
    os_b: np.ndarray,
    ts_b: np.ndarray,
    svg_path: Path,
) -> None:
    """Plot 8-core training trajectories on Workload A (left) and Workload B (right)."""
    svg_path.parent.mkdir(parents=True, exist_ok=True)
    times = np.concatenate(([0.0], np.arange(1, NUM_STEPS + 1) * 0.01))
    n_cores = len(core_names)
    width, height = 1320, 180 + 185 * n_cores
    m_top, m_left, h_gap, v_gap = 120, 75, 70, 38
    pw = (width - m_left - 45 - h_gap) / 2.0
    ph = 147.0

    y_min = 44.0
    y_max = max(80.0, float(np.max([hs_a.max(), hs_b.max(), os_a.max(), os_b.max()])) + 4.0)

    def to_xy(px0: float, py0: float, t_v: float, temp_v: float) -> Tuple[float, float]:
        return (
            px0 + (t_v / 2.0) * pw,
            py0 + ph - ((temp_v - y_min) / (y_max - y_min)) * ph,
        )

    def poly(px0: float, py0: float, arr200: np.ndarray) -> str:
        full = np.concatenate(([45.0], arr200))
        return " ".join(
            f"{to_xy(px0, py0, times[k], float(full[k]))[0]:.2f},{to_xy(px0, py0, times[k], float(full[k]))[1]:.2f}"
            for k in range(len(times))
        )

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" style="background:#0f172a;font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;">',
        f'<text x="{width/2:.1f}" y="36" text-anchor="middle" fill="#f8fafc" font-size="21" font-weight="700">Checkpoint 3 Training Fit ({full_name}) — Workloads A (Constant) &amp; B (Dynamic)</text>',
        f'<text x="{width/2:.1f}" y="60" text-anchor="middle" fill="#94a3b8" font-size="13">Joint A+B Calibration Fit Only (Workload C Held Out) | HotSpot 64x64 Grid vs. Generalized One-Speed vs. Two-Speed</text>',
        '<line x1="250" y1="86" x2="285" y2="86" stroke="#38bdf8" stroke-width="3"/>',
        '<text x="293" y="91" fill="#e2e8f0" font-size="13" font-weight="600">HotSpot Reference</text>',
        '<line x1="500" y1="86" x2="535" y2="86" stroke="#ef4444" stroke-width="2.2" stroke-dasharray="6,4"/>',
        '<text x="543" y="91" fill="#e2e8f0" font-size="13" font-weight="600">One-Speed Joint A+B (Training)</text>',
        '<line x1="820" y1="86" x2="855" y2="86" stroke="#22c55e" stroke-width="2.4"/>',
        '<text x="863" y="91" fill="#e2e8f0" font-size="13" font-weight="600">Two-Speed Joint A+B (Training)</text>',
    ]

    for i, c_name in enumerate(core_names):
        py0 = m_top + i * (ph + v_gap)
        c_type = core_types[c_name]
        for col_idx, (w_lbl, hs, os_p, ts_p) in enumerate([
            ("Workload A (Constant)", hs_a, os_a, ts_a),
            ("Workload B (Dynamic)", hs_b, os_b, ts_b),
        ]):
            px0 = m_left + col_idx * (pw + h_gap)
            lines.append(f'<rect x="{px0:.1f}" y="{py0:.1f}" width="{pw:.1f}" height="{ph:.1f}" fill="#1e293b" stroke="#334155" stroke-width="1.2" rx="4"/>')
            for yt in range(45, int(y_max) + 1, 10):
                _, gy = to_xy(px0, py0, 0.0, float(yt))
                lines.append(f'<line x1="{px0:.1f}" y1="{gy:.1f}" x2="{px0+pw:.1f}" y2="{gy:.1f}" stroke="#334155" stroke-width="0.7" stroke-dasharray="3,3"/>')
                lines.append(f'<text x="{px0-8:.1f}" y="{gy+4:.1f}" text-anchor="end" fill="#94a3b8" font-size="10.5">{yt}°C</text>')
            for xt in [0.0, 0.5, 1.0, 1.5, 2.0]:
                gx, _ = to_xy(px0, py0, xt, y_min)
                lines.append(f'<line x1="{gx:.1f}" y1="{py0:.1f}" x2="{gx:.1f}" y2="{py0+ph:.1f}" stroke="#334155" stroke-width="0.7" stroke-dasharray="3,3"/>')
                if i == n_cores - 1:
                    lines.append(f'<text x="{gx:.1f}" y="{py0+ph+16:.1f}" text-anchor="middle" fill="#94a3b8" font-size="10.5">{xt:.1f}s</text>')

            lines.append(f'<polyline fill="none" stroke="#ef4444" stroke-width="2.1" stroke-dasharray="6,4" points="{poly(px0, py0, os_p[:, i])}"/>')
            lines.append(f'<polyline fill="none" stroke="#38bdf8" stroke-width="2.8" points="{poly(px0, py0, hs[:, i])}"/>')
            lines.append(f'<polyline fill="none" stroke="#22c55e" stroke-width="2.2" points="{poly(px0, py0, ts_p[:, i])}"/>')

            r1 = float(np.sqrt(np.mean((os_p[:, i] - hs[:, i]) ** 2)))
            r2 = float(np.sqrt(np.mean((ts_p[:, i] - hs[:, i]) ** 2)))
            lines.append(
                f'<text x="{px0+8:.1f}" y="{py0-7:.1f}" fill="#f1f5f9" font-size="12" font-weight="700">'
                f'{c_name} ({c_type}) — {w_lbl} | 1-Spd RMSE: {r1:.2f}°C | 2-Spd RMSE: {r2:.2f}°C</text>'
            )

    lines.append("</svg>\n")
    svg_path.write_text("\n".join(lines), encoding="utf-8")


def plot_training_rmse_summary(summary_rows: List[Dict[str, object]], svg_path: Path) -> None:
    svg_path.parent.mkdir(parents=True, exist_ok=True)
    width, height = 1040, 520
    px0, py0, pw, ph = 85.0, 115.0, 900.0, 340.0
    y_max = 10.0

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" style="background:#0f172a;font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;">',
        f'<text x="{width/2:.1f}" y="38" text-anchor="middle" fill="#f8fafc" font-size="21" font-weight="700">Checkpoint 3 Training Combined (A+B) RMSE — Generalized One-Speed vs. Two-Speed</text>',
        f'<text x="{width/2:.1f}" y="64" text-anchor="middle" fill="#94a3b8" font-size="13">Training Accuracy Only on Workloads A and B (Workload C Reserved for Checkpoint 4)</text>',
        '<rect x="330" y="78" width="16" height="16" fill="#ef4444" rx="3"/>',
        '<text x="354" y="91" fill="#e2e8f0" font-size="13" font-weight="600">One-Speed (Joint A+B Training)</text>',
        '<rect x="600" y="78" width="16" height="16" fill="#22c55e" rx="3"/>',
        '<text x="624" y="91" fill="#e2e8f0" font-size="13" font-weight="600">Two-Speed (Joint A+B Training)</text>',
        f'<rect x="{px0}" y="{py0}" width="{pw}" height="{ph}" fill="#1e293b" stroke="#334155" stroke-width="1.2" rx="6"/>',
    ]

    for yt in range(0, 11, 2):
        gy = py0 + ph - (yt / y_max) * ph
        lines.append(f'<line x1="{px0}" y1="{gy:.1f}" x2="{px0+pw}" y2="{gy:.1f}" stroke="#334155" stroke-width="0.8" stroke-dasharray="3,3"/>')
        lines.append(f'<text x="{px0-10}" y="{gy+4:.1f}" text-anchor="end" fill="#94a3b8" font-size="11.5">{yt}°C</text>')

    gw = pw / len(summary_rows)
    bw = 72.0
    for idx, r in enumerate(summary_rows):
        gx0 = px0 + idx * gw + (gw - 2 * bw - 18) / 2.0
        v1 = float(r["one_speed_train_combined_rmse_c"])
        v2 = float(r["two_speed_train_combined_rmse_c"])
        h1, h2 = (v1 / y_max) * ph, (v2 / y_max) * ph
        lines.append(f'<rect x="{gx0:.1f}" y="{py0+ph-h1:.1f}" width="{bw}" height="{h1:.1f}" fill="#ef4444" rx="4"/>')
        lines.append(f'<text x="{gx0+bw/2:.1f}" y="{py0+ph-h1-8:.1f}" text-anchor="middle" fill="#f8fafc" font-size="12.5" font-weight="700">{v1:.4f}°C</text>')
        bx2 = gx0 + bw + 18
        lines.append(f'<rect x="{bx2:.1f}" y="{py0+ph-h2:.1f}" width="{bw}" height="{h2:.1f}" fill="#22c55e" rx="4"/>')
        lines.append(f'<text x="{bx2+bw/2:.1f}" y="{py0+ph-h2-8:.1f}" text-anchor="middle" fill="#f8fafc" font-size="12.5" font-weight="700">{v2:.4f}°C</text>')
        lines.append(f'<text x="{px0+idx*gw+gw/2:.1f}" y="{py0+ph+24:.1f}" text-anchor="middle" fill="#e2e8f0" font-size="13" font-weight="700">{r["full_name"]}</text>')

    lines.append("</svg>\n")
    svg_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    CALIBRATIONS_ROOT.mkdir(parents=True, exist_ok=True)
    summary_rows: List[Dict[str, object]] = []
    per_core_rows: List[Dict[str, object]] = []
    full_report: Dict[str, object] = {"checkpoint": "Checkpoint 3 - Calibration (Training A+B Only)", "floorplans": {}}

    for full_name, tag in FLOORPLAN_TAGS.items():
        fp_dir = DATASET_2D_DIR / full_name
        spec = load_floorplan_spec(fp_dir, full_name)
        sim_base = SIMULATIONS_ROOT / tag
        core_types = {b.name: b.core_type for b in spec.active_cores}

        p_a_path = sim_base / "workload_a_constant" / f"{tag}_a_constant.ptrace"
        t_a_path = sim_base / "workload_a_constant" / f"{tag}_a_constant.ttrace"
        p_b_path = sim_base / "workload_b_dynamic" / f"{tag}_b_dynamic.ptrace"
        t_b_path = sim_base / "workload_b_dynamic" / f"{tag}_b_dynamic.ttrace"

        p_a = parse_ptrace_for_spec(p_a_path, spec, expected_steps=NUM_STEPS)
        _, hs_a = parse_ttrace_celsius_for_spec(t_a_path, spec, expected_steps=NUM_STEPS)
        p_b = parse_ptrace_for_spec(p_b_path, spec, expected_steps=NUM_STEPS)
        _, hs_b = parse_ttrace_celsius_for_spec(t_b_path, spec, expected_steps=NUM_STEPS)

        # Calibrate One-Speed Joint A+B
        m1, opt1 = calibrate_one_speed_joint(spec.r_matrix, spec.active_core_names, [p_a, p_b], [hs_a, hs_b])
        os_a = m1.predict_sequence_c(p_a)
        os_b = m1.predict_sequence_c(p_b)
        os_met_a = compute_error_metrics(os_a, hs_a, spec.active_core_names)
        os_met_b = compute_error_metrics(os_b, hs_b, spec.active_core_names)
        os_met_ab = compute_error_metrics(np.vstack([os_a, os_b]), np.vstack([hs_a, hs_b]), spec.active_core_names)

        # Calibrate Two-Speed Joint A+B
        m2, opt2 = calibrate_two_speed_joint(spec.r_matrix, spec.active_core_names, [p_a, p_b], [hs_a, hs_b])
        ts_a = m2.predict_sequence_c(p_a)
        ts_b = m2.predict_sequence_c(p_b)
        ts_met_a = compute_error_metrics(ts_a, hs_a, spec.active_core_names)
        ts_met_b = compute_error_metrics(ts_b, hs_b, spec.active_core_names)
        ts_met_ab = compute_error_metrics(np.vstack([ts_a, ts_b]), np.vstack([hs_a, hs_b]), spec.active_core_names)

        # Freeze and save parameters
        r_sha = compute_sha256(spec.r_matrix_path)
        inputs_meta = {
            "r_matrix_path": str(spec.r_matrix_path),
            "r_matrix_sha256": r_sha,
            "workload_a_ptrace_sha256": compute_sha256(p_a_path),
            "workload_a_ttrace_sha256": compute_sha256(t_a_path),
            "workload_b_ptrace_sha256": compute_sha256(p_b_path),
            "workload_b_ttrace_sha256": compute_sha256(t_b_path),
        }

        os_param_path = CALIBRATIONS_ROOT / f"{tag}_one_speed_joint_AB.json"
        os_payload = {
            "architecture": "generalized_one_speed",
            "full_name": full_name,
            "tag": tag,
            "calibration_strategy": "joint_A_plus_B",
            "num_active_cores_N": spec.num_active_cores,
            "num_passive_blocks": spec.num_passive_blocks,
            "core_names_ordered": list(spec.active_core_names),
            "core_types_ordered": [core_types[c] for c in spec.active_core_names],
            "dt_seconds": m1.dt_seconds,
            "ambient_temp_c": m1.ambient_temp_c,
            "tau_seconds": m1.tau_seconds.tolist(),
            "alpha": m1.alpha.tolist(),
            "transient_param_count": m1.transient_param_count,
            "total_param_count_with_R": m1.total_param_count,
            "raw_float64_bytes_with_R": m1.raw_float64_bytes,
            "optimizer": opt1,
            "training_metrics_only": {"workload_a": os_met_a, "workload_b": os_met_b, "combined_ab": os_met_ab},
            "calibration_inputs": inputs_meta,
        }
        os_param_path.write_text(json.dumps(os_payload, indent=2) + "\n", encoding="utf-8")
        os_sha = compute_sha256(os_param_path)

        ts_param_path = CALIBRATIONS_ROOT / f"{tag}_two_speed_joint_AB.json"
        ts_payload = {
            "architecture": "generalized_two_speed",
            "full_name": full_name,
            "tag": tag,
            "calibration_strategy": "joint_A_plus_B",
            "num_active_cores_N": spec.num_active_cores,
            "num_passive_blocks": spec.num_passive_blocks,
            "core_names_ordered": list(spec.active_core_names),
            "core_types_ordered": [core_types[c] for c in spec.active_core_names],
            "dt_seconds": m2.dt_seconds,
            "ambient_temp_c": m2.ambient_temp_c,
            "beta": m2.beta.tolist(),
            "tau_fast_seconds": m2.tau_fast_seconds.tolist(),
            "tau_slow_seconds": m2.tau_slow_seconds.tolist(),
            "alpha_fast": m2.alpha_fast.tolist(),
            "alpha_slow": m2.alpha_slow.tolist(),
            "transient_param_count": m2.transient_param_count,
            "total_param_count_with_R": m2.total_param_count,
            "raw_float64_bytes_with_R": m2.raw_float64_bytes,
            "optimizer": opt2,
            "training_metrics_only": {"workload_a": ts_met_a, "workload_b": ts_met_b, "combined_ab": ts_met_ab},
            "calibration_inputs": inputs_meta,
        }
        ts_param_path.write_text(json.dumps(ts_payload, indent=2) + "\n", encoding="utf-8")
        ts_sha = compute_sha256(ts_param_path)

        # Training-only SVG plot
        plot_training_curves_ab(
            full_name,
            tag,
            spec.active_core_names,
            core_types,
            hs_a,
            os_a,
            ts_a,
            hs_b,
            os_b,
            ts_b,
            PLOTS_ROOT / f"ckpt3_training_fit_{tag}_AB.svg",
        )

        summary_rows.append({
            "full_name": full_name,
            "tag": tag,
            "num_cores_N": spec.num_active_cores,
            "num_passive_fill": spec.num_passive_blocks,
            "one_speed_train_a_rmse_c": round(os_met_a["rmse_c"], 6),
            "one_speed_train_b_rmse_c": round(os_met_b["rmse_c"], 6),
            "one_speed_train_combined_rmse_c": round(os_met_ab["rmse_c"], 6),
            "one_speed_train_combined_mae_c": round(os_met_ab["mae_c"], 6),
            "one_speed_train_combined_max_c": round(os_met_ab["max_error_c"], 6),
            "one_speed_bytes_with_R": m1.raw_float64_bytes,
            "one_speed_param_sha256": os_sha,
            "two_speed_train_a_rmse_c": round(ts_met_a["rmse_c"], 6),
            "two_speed_train_b_rmse_c": round(ts_met_b["rmse_c"], 6),
            "two_speed_train_combined_rmse_c": round(ts_met_ab["rmse_c"], 6),
            "two_speed_train_combined_mae_c": round(ts_met_ab["mae_c"], 6),
            "two_speed_train_combined_max_c": round(ts_met_ab["max_error_c"], 6),
            "two_speed_bytes_with_R": m2.raw_float64_bytes,
            "two_speed_param_sha256": ts_sha,
            "rmse_improvement_factor": round(os_met_ab["rmse_c"] / ts_met_ab["rmse_c"], 4),
        })

        for c_i, c_name in enumerate(spec.active_core_names):
            per_core_rows.append({
                "full_name": full_name,
                "core_name": c_name,
                "core_type": core_types[c_name],
                "one_speed_tau_s": round(float(m1.tau_seconds[c_i]), 6),
                "one_speed_train_ab_rmse_c": round(os_met_ab["per_core_rmse_c"][c_i], 6),
                "one_speed_train_ab_mae_c": round(os_met_ab["per_core_mae_c"][c_i], 6),
                "two_speed_beta": round(float(m2.beta[c_i]), 6),
                "two_speed_tau_fast_s": round(float(m2.tau_fast_seconds[c_i]), 6),
                "two_speed_tau_slow_s": round(float(m2.tau_slow_seconds[c_i]), 6),
                "two_speed_train_ab_rmse_c": round(ts_met_ab["per_core_rmse_c"][c_i], 6),
                "two_speed_train_ab_mae_c": round(ts_met_ab["per_core_mae_c"][c_i], 6),
            })

        full_report["floorplans"][full_name] = {
            "one_speed_param_file": str(os_param_path),
            "one_speed_param_sha256": os_sha,
            "two_speed_param_file": str(ts_param_path),
            "two_speed_param_sha256": ts_sha,
            "one_speed_train_combined_rmse_c": os_met_ab["rmse_c"],
            "two_speed_train_combined_rmse_c": ts_met_ab["rmse_c"],
        }

    plot_training_rmse_summary(summary_rows, PLOTS_ROOT / "ckpt3_training_rmse_comparison.svg")

    with (CALIBRATIONS_ROOT / "checkpoint3_training_comparison.csv").open("w", encoding="utf-8", newline="\n") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(summary_rows)

    with (CALIBRATIONS_ROOT / "checkpoint3_per_core_training_errors.csv").open("w", encoding="utf-8", newline="\n") as f:
        w = csv.DictWriter(f, fieldnames=list(per_core_rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(per_core_rows)

    (CALIBRATIONS_ROOT / "checkpoint3_calibration_summary.json").write_text(
        json.dumps(full_report, indent=2) + "\n", encoding="utf-8"
    )

    print("Checkpoint 3 Joint A+B Calibration completed for all 3 floorplans:")
    for r in summary_rows:
        print(
            f"{r['full_name']:<15} | 1-Spd Train RMSE={r['one_speed_train_combined_rmse_c']:.4f}°C | "
            f"2-Spd Train RMSE={r['two_speed_train_combined_rmse_c']:.4f}°C ({r['rmse_improvement_factor']:.2f}x)"
        )


if __name__ == "__main__":
    main()
