#!/usr/bin/env python3
"""
Step 8 Final Consolidation Script — All 23 Original Stage A 2D Floorplans.

Merges read-only:
  - 1 Original Stage C pilot floorplan (Style_1/fp_001, C-01D primary unseen benchmark + C-01C noted)
  - 3 Step 7 multi-floorplan pilot floorplans (Style_2/fp_003, Style_3/fp_001, Style_4/fp_007)
  - 19 Step 8 expansion floorplans (Batches 1-6)

Generates under stage_c/transient/full_floorplan_expansion/consolidated/:
  - all_23_floorplans_summary.csv
  - all_23_per_core_parameters.csv (184 active cores)
  - all_23_consolidated_summary.json
  - all_23_unseen_rmse_comparison.svg
"""

import csv
import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np

PROJECT_ROOT = Path("/home/pardhu/temperature_project")
PILOT_ROOT = PROJECT_ROOT / "stage_c/transient/multi_floorplan_pilot"
EXPANSION_ROOT = PROJECT_ROOT / "stage_c/transient/full_floorplan_expansion"
CONSOLIDATED_ROOT = EXPANSION_ROOT / "consolidated"

sys.path.insert(0, str(EXPANSION_ROOT / "scripts"))
from batch_registry import EXPANSION_BATCHES


def load_csv_rows(path: Path) -> List[dict]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def plot_all_23_unseen_rmse(rows: List[dict], svg_path: Path) -> None:
    svg_path.parent.mkdir(parents=True, exist_ok=True)
    width, height = 1480, 560
    px0, py0, pw, ph = 75.0, 115.0, 1365.0, 340.0
    y_max = 9.0
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" style="background:#0f172a;font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;">',
        f'<text x="{width/2:.1f}" y="38" text-anchor="middle" fill="#f8fafc" font-size="22" font-weight="700">Stage C Complete — All 23 Original Stage A 2D Floorplans: Unseen RMSE (One-Speed vs. Two-Speed)</text>',
        f'<text x="{width/2:.1f}" y="64" text-anchor="middle" fill="#94a3b8" font-size="13">Red = Frozen One-Speed (576 B) | Green = Frozen Two-Speed (704 B) | 100% Consistent 3.07×–4.81× Improvement Across All 23 Dies</text>',
        f'<rect x="{px0}" y="{py0}" width="{pw}" height="{ph}" fill="#1e293b" stroke="#334155" stroke-width="1.2" rx="6"/>',
    ]
    for yt in range(0, 10):
        gy = py0 + ph - (yt / y_max) * ph
        lines.append(f'<line x1="{px0}" y1="{gy:.1f}" x2="{px0+pw}" y2="{gy:.1f}" stroke="#334155" stroke-width="0.7" stroke-dasharray="3,3"/>')
        lines.append(f'<text x="{px0-8}" y="{gy+4:.1f}" text-anchor="end" fill="#94a3b8" font-size="11">{yt}°C</text>')

    gw = pw / len(rows)
    bw = 21.0
    for idx, r in enumerate(rows):
        gx0 = px0 + idx * gw + (gw - 2 * bw - 4) / 2.0
        v1 = float(r["one_speed_unseen_rmse_c"])
        v2 = float(r["two_speed_unseen_rmse_c"])
        h1, h2 = (v1 / y_max) * ph, (v2 / y_max) * ph
        lines.append(f'<rect x="{gx0:.1f}" y="{py0+ph-h1:.1f}" width="{bw}" height="{h1:.1f}" fill="#ef4444" rx="2"/>')
        lines.append(f'<rect x="{gx0+bw+4:.1f}" y="{py0+ph-h2:.1f}" width="{bw}" height="{h2:.1f}" fill="#22c55e" rx="2"/>')
        lines.append(f'<text x="{gx0+bw+4+bw/2:.1f}" y="{py0+ph-h2-4:.1f}" text-anchor="middle" fill="#86efac" font-size="8.5" font-weight="700">{v2:.2f}</text>')
        short_lbl = r["full_name"].replace("Style_", "S").replace("/fp_0", "/").replace("/fp_", "/")
        lines.append(f'<text x="{px0+idx*gw+gw/2:.1f}" y="{py0+ph+20:.1f}" text-anchor="middle" fill="#e2e8f0" font-size="10.5" font-weight="700">{short_lbl}</text>')
    lines.append("</svg>\n")
    svg_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    CONSOLIDATED_ROOT.mkdir(parents=True, exist_ok=True)
    all_rows: List[dict] = []
    per_core_all: List[dict] = []

    # 1. Original Stage C Pilot: Style_1/fp_001 (C-01D primary unseen benchmark)
    c01d_sum = json.loads((PROJECT_ROOT / "stage_c/transient/validation/c01d/c01d_validation_summary.json").read_text(encoding="utf-8"))
    os3 = c01d_sum["one_speed_models"]["Case3_Joint_AB"]
    ts3 = c01d_sum["two_speed_models"]["Case3_Joint_AB"]
    r1_s1 = float(os3["c01d_metrics"]["rmse_c"])
    r2_s1 = float(ts3["c01d_metrics"]["rmse_c"])
    all_rows.append(
        {
            "full_name": "Style_1/fp_001",
            "style": "Style_1",
            "cohort": "original_pilot_c01d",
            "die_area_mm2": 90.0,
            "num_passive_fill": 3,
            "total_hotspot_runtime_s": round(464.73 + 456.17 + 492.37, 2),
            "one_speed_train_ab_rmse_c": 7.9212,
            "two_speed_train_ab_rmse_c": 0.7620,
            "one_speed_unseen_rmse_c": round(r1_s1, 6),
            "one_speed_unseen_mae_c": round(float(os3["c01d_metrics"]["mae_c"]), 6),
            "one_speed_unseen_max_c": round(float(os3["c01d_metrics"]["max_error_c"]), 6),
            "two_speed_unseen_rmse_c": round(r2_s1, 6),
            "two_speed_unseen_mae_c": round(float(ts3["c01d_metrics"]["mae_c"]), 6),
            "two_speed_unseen_max_c": round(float(ts3["c01d_metrics"]["max_error_c"]), 6),
            "rmse_reduction_pct": round(100.0 * (r1_s1 - r2_s1) / r1_s1, 4),
            "rmse_improvement_factor": round(r1_s1 / r2_s1, 4),
            "two_speed_median_200steps_us": round(float(ts3["inference_benchmark_c01d"]["full_200_steps_median_us"]), 4),
            "one_speed_raw_bytes_with_R": 576,
            "two_speed_raw_bytes_with_R": 704,
            "one_speed_param_sha256": os3["sha256"],
            "two_speed_param_sha256": ts3["sha256"],
        }
    )
    for c_i, c_name in enumerate(c01d_sum["core_names"]):
        per_core_all.append(
            {
                "full_name": "Style_1/fp_001",
                "style": "Style_1",
                "core_name": c_name,
                "core_type": "Big" if c_i < 2 else "Little",
                "one_speed_tau_s": round(float(os3["tau_seconds"][c_i]), 6),
                "two_speed_beta": round(float(ts3["beta"][c_i]), 6),
                "two_speed_tau_fast_s": round(float(ts3["tau_fast_seconds"][c_i]), 6),
                "two_speed_tau_slow_s": round(float(ts3["tau_slow_seconds"][c_i]), 6),
                "one_speed_unseen_rmse_c": round(float(os3["c01d_metrics"]["per_core_rmse_c"][c_i]), 6),
                "two_speed_unseen_rmse_c": round(float(ts3["c01d_metrics"]["per_core_rmse_c"][c_i]), 6),
            }
        )

    # 2. Step 7 Multi-Floorplan Pilot (3 floorplans)
    s7_runs = json.loads((PILOT_ROOT / "simulations/checkpoint3_hotspot_runs_summary.json").read_text(encoding="utf-8"))["runs"]
    s7_train = {r["full_name"]: r for r in load_csv_rows(PILOT_ROOT / "calibrations/checkpoint3_training_comparison.csv")}
    s7_unseen = load_csv_rows(PILOT_ROOT / "validations/checkpoint4_unseen_comparison.csv")
    s7_pc_unseen = {(r["full_name"], r["core_name"]): r for r in load_csv_rows(PILOT_ROOT / "validations/checkpoint4_per_core_unseen_errors.csv")}
    s7_pc_train = load_csv_rows(PILOT_ROOT / "calibrations/checkpoint3_per_core_training_errors.csv")

    for r in s7_unseen:
        fn = r["full_name"]
        tot_rt = sum(float(x["runtime_seconds"]) for x in s7_runs if x["full_name"] == fn)
        tr = s7_train[fn]
        all_rows.append(
            {
                "full_name": fn,
                "style": fn.split("/")[0],
                "cohort": "step7_pilot",
                "die_area_mm2": float(r["die_area_mm2"]),
                "num_passive_fill": int(r["num_passive_fill"]),
                "total_hotspot_runtime_s": round(tot_rt, 2),
                "one_speed_train_ab_rmse_c": float(tr["one_speed_train_combined_rmse_c"]),
                "two_speed_train_ab_rmse_c": float(tr["two_speed_train_combined_rmse_c"]),
                "one_speed_unseen_rmse_c": float(r["one_speed_unseen_rmse_c"]),
                "one_speed_unseen_mae_c": float(r["one_speed_unseen_mae_c"]),
                "one_speed_unseen_max_c": float(r["one_speed_unseen_max_c"]),
                "two_speed_unseen_rmse_c": float(r["two_speed_unseen_rmse_c"]),
                "two_speed_unseen_mae_c": float(r["two_speed_unseen_mae_c"]),
                "two_speed_unseen_max_c": float(r["two_speed_unseen_max_c"]),
                "rmse_reduction_pct": float(r["rmse_reduction_pct"]),
                "rmse_improvement_factor": float(r["rmse_improvement_factor"]),
                "two_speed_median_200steps_us": float(r["two_speed_median_200steps_us"]),
                "one_speed_raw_bytes_with_R": 576,
                "two_speed_raw_bytes_with_R": 704,
                "one_speed_param_sha256": r["one_speed_param_sha256"],
                "two_speed_param_sha256": r["two_speed_param_sha256"],
            }
        )
    for r in s7_pc_train:
        u = s7_pc_unseen[(r["full_name"], r["core_name"])]
        per_core_all.append(
            {
                "full_name": r["full_name"],
                "style": r["full_name"].split("/")[0],
                "core_name": r["core_name"],
                "core_type": r["core_type"],
                "one_speed_tau_s": float(r["one_speed_tau_s"]),
                "two_speed_beta": float(r["two_speed_beta"]),
                "two_speed_tau_fast_s": float(r["two_speed_tau_fast_s"]),
                "two_speed_tau_slow_s": float(r["two_speed_tau_slow_s"]),
                "one_speed_unseen_rmse_c": float(u["one_speed_rmse_c"]),
                "two_speed_unseen_rmse_c": float(u["two_speed_rmse_c"]),
            }
        )

    # 3. Step 8 Expansion Batches 1-6 (19 floorplans)
    for b_id in EXPANSION_BATCHES.keys():
        b_runs = json.loads((EXPANSION_ROOT / f"simulations/{b_id}_hotspot_runs_summary.json").read_text(encoding="utf-8"))["runs"]
        b_train = {r["full_name"]: r for r in load_csv_rows(EXPANSION_ROOT / f"calibrations/{b_id}_training_comparison.csv")}
        b_unseen = load_csv_rows(EXPANSION_ROOT / f"validations/{b_id}_unseen_comparison.csv")
        b_pc_unseen = {(r["full_name"], r["core_name"]): r for r in load_csv_rows(EXPANSION_ROOT / f"validations/{b_id}_per_core_unseen_errors.csv")}
        b_pc_train = load_csv_rows(EXPANSION_ROOT / f"calibrations/{b_id}_per_core_training.csv")

        for r in b_unseen:
            fn = r["full_name"]
            tot_rt = sum(float(x["runtime_seconds"]) for x in b_runs if x["full_name"] == fn)
            tr = b_train[fn]
            all_rows.append(
                {
                    "full_name": fn,
                    "style": fn.split("/")[0],
                    "cohort": f"step8_{b_id}",
                    "die_area_mm2": float(r["die_area_mm2"]),
                    "num_passive_fill": int(r["num_passive_fill"]),
                    "total_hotspot_runtime_s": round(tot_rt, 2),
                    "one_speed_train_ab_rmse_c": float(tr["one_speed_train_combined_rmse_c"]),
                    "two_speed_train_ab_rmse_c": float(tr["two_speed_train_combined_rmse_c"]),
                    "one_speed_unseen_rmse_c": float(r["one_speed_unseen_rmse_c"]),
                    "one_speed_unseen_mae_c": float(r["one_speed_unseen_mae_c"]),
                    "one_speed_unseen_max_c": float(r["one_speed_unseen_max_c"]),
                    "two_speed_unseen_rmse_c": float(r["two_speed_unseen_rmse_c"]),
                    "two_speed_unseen_mae_c": float(r["two_speed_unseen_mae_c"]),
                    "two_speed_unseen_max_c": float(r["two_speed_unseen_max_c"]),
                    "rmse_reduction_pct": float(r["rmse_reduction_pct"]),
                    "rmse_improvement_factor": float(r["rmse_improvement_factor"]),
                    "two_speed_median_200steps_us": float(r["two_speed_median_200steps_us"]),
                    "one_speed_raw_bytes_with_R": 576,
                    "two_speed_raw_bytes_with_R": 704,
                    "one_speed_param_sha256": r["one_speed_param_sha256"],
                    "two_speed_param_sha256": r["two_speed_param_sha256"],
                }
            )
        for r in b_pc_train:
            u = b_pc_unseen[(r["full_name"], r["core_name"])]
            per_core_all.append(
                {
                    "full_name": r["full_name"],
                    "style": r["full_name"].split("/")[0],
                    "core_name": r["core_name"],
                    "core_type": r["core_type"],
                    "one_speed_tau_s": float(r["one_speed_tau_s"]),
                    "two_speed_beta": float(r["two_speed_beta"]),
                    "two_speed_tau_fast_s": float(r["two_speed_tau_fast_s"]),
                    "two_speed_tau_slow_s": float(r["two_speed_tau_slow_s"]),
                    "one_speed_unseen_rmse_c": float(u["one_speed_rmse_c"]),
                    "two_speed_unseen_rmse_c": float(u["two_speed_rmse_c"]),
                }
            )

    all_rows.sort(key=lambda x: x["full_name"])
    assert len(all_rows) == 23, f"Expected 23 floorplans, got {len(all_rows)}"
    assert len(per_core_all) == 184, f"Expected 184 cores, got {len(per_core_all)}"

    with (CONSOLIDATED_ROOT / "all_23_floorplans_summary.csv").open("w", encoding="utf-8", newline="\n") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(all_rows)

    with (CONSOLIDATED_ROOT / "all_23_per_core_parameters.csv").open("w", encoding="utf-8", newline="\n") as f:
        w = csv.DictWriter(f, fieldnames=list(per_core_all[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(per_core_all)

    # Aggregate statistics overall and by style
    styles = sorted({r["style"] for r in all_rows})
    by_style: Dict[str, dict] = {}
    for st in styles:
        sub = [r for r in all_rows if r["style"] == st]
        by_style[st] = {
            "count": len(sub),
            "one_speed_mean_unseen_rmse_c": round(float(np.mean([r["one_speed_unseen_rmse_c"] for r in sub])), 4),
            "two_speed_mean_unseen_rmse_c": round(float(np.mean([r["two_speed_unseen_rmse_c"] for r in sub])), 4),
            "two_speed_min_unseen_rmse_c": round(float(np.min([r["two_speed_unseen_rmse_c"] for r in sub])), 4),
            "two_speed_max_unseen_rmse_c": round(float(np.max([r["two_speed_unseen_rmse_c"] for r in sub])), 4),
            "mean_rmse_reduction_pct": round(float(np.mean([r["rmse_reduction_pct"] for r in sub])), 2),
            "mean_improvement_factor": round(float(np.mean([r["rmse_improvement_factor"] for r in sub])), 2),
        }

    overall = {
        "total_floorplans": len(all_rows),
        "total_active_cores": len(per_core_all),
        "total_hotspot_runtime_seconds": round(float(np.sum([r["total_hotspot_runtime_s"] for r in all_rows])), 2),
        "total_hotspot_runtime_hours": round(float(np.sum([r["total_hotspot_runtime_s"] for r in all_rows])) / 3600.0, 2),
        "one_speed_mean_unseen_rmse_c": round(float(np.mean([r["one_speed_unseen_rmse_c"] for r in all_rows])), 4),
        "two_speed_mean_unseen_rmse_c": round(float(np.mean([r["two_speed_unseen_rmse_c"] for r in all_rows])), 4),
        "two_speed_median_unseen_rmse_c": round(float(np.median([r["two_speed_unseen_rmse_c"] for r in all_rows])), 4),
        "two_speed_min_unseen_rmse_c": round(float(np.min([r["two_speed_unseen_rmse_c"] for r in all_rows])), 4),
        "two_speed_max_unseen_rmse_c": round(float(np.max([r["two_speed_unseen_rmse_c"] for r in all_rows])), 4),
        "one_speed_mean_unseen_mae_c": round(float(np.mean([r["one_speed_unseen_mae_c"] for r in all_rows])), 4),
        "two_speed_mean_unseen_mae_c": round(float(np.mean([r["two_speed_unseen_mae_c"] for r in all_rows])), 4),
        "mean_rmse_reduction_pct": round(float(np.mean([r["rmse_reduction_pct"] for r in all_rows])), 2),
        "mean_improvement_factor": round(float(np.mean([r["rmse_improvement_factor"] for r in all_rows])), 2),
        "median_200step_latency_us": round(float(np.median([r["two_speed_median_200steps_us"] for r in all_rows])), 2),
    }

    (CONSOLIDATED_ROOT / "all_23_consolidated_summary.json").write_text(
        json.dumps({"overall": overall, "by_style": by_style}, indent=2) + "\n", encoding="utf-8"
    )
    plot_all_23_unseen_rmse(all_rows, CONSOLIDATED_ROOT / "all_23_unseen_rmse_comparison.svg")

    print("Consolidated all 23 Stage A floorplans successfully:")
    print(json.dumps({"overall": overall, "by_style": by_style}, indent=2))


if __name__ == "__main__":
    main()
