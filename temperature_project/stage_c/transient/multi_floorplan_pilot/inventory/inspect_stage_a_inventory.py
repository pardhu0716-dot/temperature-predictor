#!/usr/bin/env python3
"""
Checkpoint 1 — Mandatory Repository Inspection & Stage A Floorplan Inventory.

Inspects all original Stage A 2D floorplans under:
  dataset/Sample_dataset/2D_floorplans/Style_*/fp_*

Extracts complete block geometry, core counts, core types (verified from .flp
dimensions and metadata, not assumed from names), passive FILL counts,
die dimensions, calibrated Stage A R-matrix dimensions/ordering, and HotSpot
configuration validity.

Generates:
  - inventory/stage_a_floorplan_inventory.csv
  - inventory/stage_a_core_details.csv
  - inventory/stage_a_inventory.json
"""

import csv
import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

PROJECT_ROOT = Path("/home/pardhu/temperature_project")
DATASET_2D_DIR = PROJECT_ROOT / "dataset/Sample_dataset/2D_floorplans"
HOTSPOT_CONFIG = PROJECT_ROOT / "hotspot.config"
STAGE_A_SUMMARY_CSV = PROJECT_ROOT / "stage_a_all_floorplans_summary.csv"

PILOT_ROOT = PROJECT_ROOT / "stage_c/transient/multi_floorplan_pilot"
INVENTORY_DIR = PILOT_ROOT / "inventory"

SUBDIRS = [
    "inventory",
    "selected_floorplans",
    "generalized_models",
    "simulations",
    "calibrations",
    "validations",
    "plots",
    "reports",
    "tests",
]


def parse_flp(flp_path: Path) -> List[Dict[str, object]]:
    blocks: List[Dict[str, object]] = []
    for line_num, raw in enumerate(flp_path.read_text(encoding="utf-8").splitlines(), start=1):
        s = raw.strip()
        if not s or s.startswith("#"):
            continue
        parts = s.split()
        if len(parts) != 5:
            raise ValueError(f"Invalid .flp line {line_num} in {flp_path}: {s}")
        name = parts[0]
        w = float(parts[1])
        h = float(parts[2])
        x = float(parts[3])
        y = float(parts[4])
        is_fill = name.upper().startswith("FILL")
        blocks.append(
            {
                "name": name,
                "width_m": w,
                "height_m": h,
                "width_mm": round(w * 1e3, 6),
                "height_mm": round(h * 1e3, 6),
                "area_mm2": round((w * 1e3) * (h * 1e3), 6),
                "x_m": x,
                "y_m": y,
                "x_mm": round(x * 1e3, 6),
                "y_mm": round(y * 1e3, 6),
                "is_fill": is_fill,
            }
        )
    return blocks


def parse_lcf(lcf_path: Path) -> List[Dict[str, str]]:
    lines = [
        l.strip()
        for l in lcf_path.read_text(encoding="utf-8").splitlines()
        if l.strip() and not l.strip().startswith("#")
    ]
    if len(lines) == 0 or len(lines) % 7 != 0:
        raise ValueError(f"Invalid .lcf format in {lcf_path}: {len(lines)} lines")
    layers = []
    for i in range(0, len(lines), 7):
        layers.append(
            {
                "layer_num": lines[i],
                "lateral_heat_flow": lines[i + 1],
                "power_dissipation": lines[i + 2],
                "specific_heat": lines[i + 3],
                "resistivity": lines[i + 4],
                "thickness": lines[i + 5],
                "flp_file": lines[i + 6],
            }
        )
    return layers


def check_geometry_validity(
    blocks: List[Dict[str, object]], tim_blocks: List[Dict[str, object]]
) -> Dict[str, object]:
    tol = 1e-9
    all_pos = all(b["width_m"] > 0 and b["height_m"] > 0 for b in blocks)
    max_x = max(b["x_m"] + b["width_m"] for b in blocks)
    max_y = max(b["y_m"] + b["height_m"] for b in blocks)
    min_x = min(b["x_m"] for b in blocks)
    min_y = min(b["y_m"] for b in blocks)

    # Check pairwise overlap
    overlaps: List[Tuple[str, str]] = []
    for i in range(len(blocks)):
        a = blocks[i]
        ax1, ay1 = a["x_m"], a["y_m"]
        ax2, ay2 = ax1 + a["width_m"], ay1 + a["height_m"]
        for j in range(i + 1, len(blocks)):
            b = blocks[j]
            bx1, by1 = b["x_m"], b["y_m"]
            bx2, by2 = bx1 + b["width_m"], by1 + b["height_m"]
            if (min(ax2, bx2) - max(ax1, bx1) > tol) and (
                min(ay2, by2) - max(ay1, by1) > tol
            ):
                overlaps.append((str(a["name"]), str(b["name"])))

    tim_w = tim_blocks[0]["width_m"] if tim_blocks else None
    tim_h = tim_blocks[0]["height_m"] if tim_blocks else None
    tim_matches_die = (
        tim_w is not None
        and tim_h is not None
        and math.isclose(tim_w, max_x, abs_tol=1e-6)
        and math.isclose(tim_h, max_y, abs_tol=1e-6)
    )
    return {
        "all_positive_dims": all_pos,
        "min_x_mm": round(min_x * 1e3, 6),
        "min_y_mm": round(min_y * 1e3, 6),
        "die_width_mm": round(max_x * 1e3, 6),
        "die_height_mm": round(max_y * 1e3, 6),
        "die_area_mm2": round((max_x * 1e3) * (max_y * 1e3), 6),
        "overlap_count": len(overlaps),
        "tim_matches_die": tim_matches_die,
    }


def classify_core_type(w_mm: float, h_mm: float) -> str:
    if math.isclose(w_mm, 4.0, abs_tol=1e-3) and math.isclose(h_mm, 4.0, abs_tol=1e-3):
        return "Big"
    if math.isclose(w_mm, 2.0, abs_tol=1e-3) and math.isclose(h_mm, 2.0, abs_tol=1e-3):
        return "Little"
    return f"Custom({w_mm:.3f}x{h_mm:.3f}mm)"


def compute_spatial_metrics(active_cores: List[Dict[str, object]], r_mat: np.ndarray) -> Dict[str, float]:
    centers = np.array(
        [
            [c["x_mm"] + 0.5 * c["width_mm"], c["y_mm"] + 0.5 * c["height_mm"]]
            for c in active_cores
        ],
        dtype=np.float64,
    )
    big_idx = [i for i, c in enumerate(active_cores) if c["core_type"] == "Big"]
    little_idx = [i for i, c in enumerate(active_cores) if c["core_type"] == "Little"]

    big_big_dist_mm = float("nan")
    if len(big_idx) == 2:
        big_big_dist_mm = float(np.linalg.norm(centers[big_idx[0]] - centers[big_idx[1]]))

    # Pairwise center-to-center distances among all active cores
    n = len(active_cores)
    dists = []
    for i in range(n):
        for j in range(i + 1, n):
            dists.append(float(np.linalg.norm(centers[i] - centers[j])))

    # Off-diagonal thermal coupling metrics from Stage A R matrix
    diag = np.diag(r_mat)
    off_mask = ~np.eye(n, dtype=bool)
    off_vals = r_mat[off_mask]
    off_to_diag_ratio = float(np.sum(off_vals) / np.sum(diag))

    # Big-to-Big coupling R_ij
    big_big_coupling_mean = float("nan")
    if len(big_idx) == 2:
        i0, i1 = big_idx[0], big_idx[1]
        big_big_coupling_mean = float(0.5 * (r_mat[i0, i1] + r_mat[i1, i0]))

    return {
        "big_big_center_dist_mm": round(big_big_dist_mm, 4),
        "mean_core_pair_dist_mm": round(float(np.mean(dists)), 4),
        "min_core_pair_dist_mm": round(float(np.min(dists)), 4),
        "max_core_pair_dist_mm": round(float(np.max(dists)), 4),
        "r_diag_min_kw": round(float(np.min(diag)), 6),
        "r_diag_max_kw": round(float(np.max(diag)), 6),
        "r_offdiag_max_kw": round(float(np.max(off_vals)), 6),
        "r_offdiag_to_diag_sum_ratio": round(off_to_diag_ratio, 6),
        "r_big_big_coupling_kw": round(big_big_coupling_mean, 6),
    }


def main() -> None:
    for sd in SUBDIRS:
        (PILOT_ROOT / sd).mkdir(parents=True, exist_ok=True)

    # Load existing Stage A summary CSV for cross-check
    stage_a_summary_map: Dict[str, Dict[str, str]] = {}
    if STAGE_A_SUMMARY_CSV.is_file():
        with STAGE_A_SUMMARY_CSV.open("r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                stage_a_summary_map[row["full_name"]] = row

    fp_dirs = sorted(
        [
            p
            for style_dir in DATASET_2D_DIR.iterdir()
            if style_dir.is_dir() and style_dir.name.startswith("Style_")
            for p in style_dir.iterdir()
            if p.is_dir() and p.name.startswith("fp_")
        ],
        key=lambda p: (p.parent.name, p.name),
    )

    inventory_rows: List[Dict[str, object]] = []
    core_detail_rows: List[Dict[str, object]] = []
    inventory_json: List[Dict[str, object]] = []

    for fp_dir in fp_dirs:
        style = fp_dir.parent.name
        fp_id = fp_dir.name
        full_name = f"{style}/{fp_id}"
        fp_num_compact = fp_id.replace("_", "")

        flp_path = fp_dir / f"{fp_id}_layer_0.flp"
        tim_path = fp_dir / f"{fp_id}_tim.flp"
        lcf_path = fp_dir / f"{fp_id}.lcf"
        steady_ptrace_path = fp_dir / f"{fp_id}_steady.ptrace"
        r_matrix_path = fp_dir / "generated_samples" / f"thermal_matrix_{fp_num_compact}.csv"

        blocks = parse_flp(flp_path)
        tim_blocks = parse_flp(tim_path) if tim_path.is_file() else []
        lcf_layers = parse_lcf(lcf_path) if lcf_path.is_file() else []
        geom_check = check_geometry_validity(blocks, tim_blocks)

        active_cores = [b for b in blocks if not b["is_fill"]]
        passive_blocks = [b for b in blocks if b["is_fill"]]

        # Parse steady ptrace to check ordering and initial powers
        steady_headers: List[str] = []
        steady_vals: Dict[str, float] = {}
        if steady_ptrace_path.is_file():
            s_lines = [
                l.strip()
                for l in steady_ptrace_path.read_text(encoding="utf-8").splitlines()
                if l.strip() and not l.strip().startswith("#")
            ]
            steady_headers = s_lines[0].split()
            steady_vals = dict(zip(steady_headers, [float(x) for x in s_lines[1].split()]))

        # Assign core type from actual .flp dimensions
        for idx, c in enumerate(active_cores):
            c_type = classify_core_type(float(c["width_mm"]), float(c["height_mm"]))
            c["core_type"] = c_type
            c["flp_active_index"] = idx
            c["steady_ptrace_init_w"] = steady_vals.get(str(c["name"]))

        big_count = sum(1 for c in active_cores if c["core_type"] == "Big")
        little_count = sum(1 for c in active_cores if c["core_type"] == "Little")
        active_area_mm2 = round(sum(float(c["area_mm2"]) for c in active_cores), 6)
        passive_area_mm2 = round(sum(float(b["area_mm2"]) for b in passive_blocks), 6)

        # Load and verify Stage A R matrix
        r_exists = r_matrix_path.is_file()
        r_shape = "missing"
        r_order_matches = False
        r_mat = np.zeros((len(active_cores), len(active_cores)), dtype=np.float64)
        if r_exists:
            with r_matrix_path.open("r", encoding="utf-8", newline="") as f:
                rows = [r for r in csv.reader(f) if any(x.strip() for x in r)]
            col_names = [c.strip() for c in rows[0][1:]]
            row_names = [r[0].strip() for r in rows[1:]]
            r_shape = f"{len(row_names)}x{len(col_names)}"
            flp_core_names = [str(c["name"]) for c in active_cores]
            r_order_matches = (col_names == flp_core_names) and (row_names == flp_core_names)
            r_mat = np.array([[float(x) for x in r[1:]] for r in rows[1:]], dtype=np.float64)

        spatial = compute_spatial_metrics(active_cores, r_mat) if r_exists else {}

        lcf_valid = (
            len(lcf_layers) == 2
            and lcf_layers[0]["flp_file"] == flp_path.name
            and lcf_layers[1]["flp_file"] == tim_path.name
            and HOTSPOT_CONFIG.is_file()
        )
        ptrace_matches_flp = steady_headers == [str(b["name"]) for b in blocks]

        sa_row = stage_a_summary_map.get(full_name, {})

        inv_row = {
            "full_name": full_name,
            "style": style,
            "floorplan_id": fp_id,
            "total_blocks": len(blocks),
            "num_active_cores_N": len(active_cores),
            "num_passive_fill_blocks": len(passive_blocks),
            "num_big_cores": big_count,
            "num_little_cores": little_count,
            "core_names_ordered": ";".join(str(c["name"]) for c in active_cores),
            "core_types_ordered": ";".join(str(c["core_type"]) for c in active_cores),
            "core_dims_mm_ordered": ";".join(
                f"{c['width_mm']:.1f}x{c['height_mm']:.1f}" for c in active_cores
            ),
            "big_core_names": ";".join(
                str(c["name"]) for c in active_cores if c["core_type"] == "Big"
            ),
            "die_width_mm": geom_check["die_width_mm"],
            "die_height_mm": geom_check["die_height_mm"],
            "die_area_mm2": geom_check["die_area_mm2"],
            "die_aspect_ratio": round(
                float(geom_check["die_width_mm"]) / float(geom_check["die_height_mm"]), 4
            ),
            "active_silicon_area_mm2": active_area_mm2,
            "passive_silicon_area_mm2": passive_area_mm2,
            "active_area_fraction": round(active_area_mm2 / float(geom_check["die_area_mm2"]), 4),
            "r_matrix_exists": r_exists,
            "r_matrix_shape": r_shape,
            "r_matrix_order_matches_flp": r_order_matches,
            "hotspot_config_valid": lcf_valid and geom_check["tim_matches_die"],
            "ptrace_matches_flp_order": ptrace_matches_flp,
            "overlap_count": geom_check["overlap_count"],
            "all_positive_dims": geom_check["all_positive_dims"],
            "stage_a_val_rmse_K": sa_row.get("val_rmse_K", ""),
            "stage_a_power_override_used": sa_row.get("power_override_used", ""),
            **spatial,
        }
        inventory_rows.append(inv_row)

        for c in active_cores:
            core_detail_rows.append(
                {
                    "full_name": full_name,
                    "style": style,
                    "floorplan_id": fp_id,
                    "flp_active_index": c["flp_active_index"],
                    "core_name": c["name"],
                    "core_type": c["core_type"],
                    "width_mm": c["width_mm"],
                    "height_mm": c["height_mm"],
                    "area_mm2": c["area_mm2"],
                    "x_mm": c["x_mm"],
                    "y_mm": c["y_mm"],
                    "steady_ptrace_init_w": c["steady_ptrace_init_w"],
                }
            )

        inventory_json.append(
            {
                **inv_row,
                "active_cores": active_cores,
                "passive_blocks": passive_blocks,
                "lcf_layers": lcf_layers,
            }
        )

    # Write CSVs and JSON
    inv_csv_path = INVENTORY_DIR / "stage_a_floorplan_inventory.csv"
    with inv_csv_path.open("w", encoding="utf-8", newline="\n") as f:
        writer = csv.DictWriter(f, fieldnames=list(inventory_rows[0].keys()), lineterminator="\n")
        writer.writeheader()
        writer.writerows(inventory_rows)

    core_csv_path = INVENTORY_DIR / "stage_a_core_details.csv"
    with core_csv_path.open("w", encoding="utf-8", newline="\n") as f:
        writer = csv.DictWriter(f, fieldnames=list(core_detail_rows[0].keys()), lineterminator="\n")
        writer.writeheader()
        writer.writerows(core_detail_rows)

    (INVENTORY_DIR / "stage_a_inventory.json").write_text(
        json.dumps(inventory_json, indent=2) + "\n", encoding="utf-8"
    )

    print(f"Inspected {len(inventory_rows)} Stage A 2D floorplans successfully.")
    for r in inventory_rows:
        print(
            f"{r['full_name']:<15} | N={r['num_active_cores_N']} (Big={r['num_big_cores']}, Lit={r['num_little_cores']}, FILL={r['num_passive_fill_blocks']:>2}) | "
            f"Die={r['die_width_mm']:.1f}x{r['die_height_mm']:.1f}mm ({r['die_area_mm2']:.0f}mm2) | "
            f"Big={r['big_core_names']:<19} | BigDist={r['big_big_center_dist_mm']:>6.2f}mm | "
            f"R={r['r_matrix_shape']} match={r['r_matrix_order_matches_flp']} | Off/Diag={r['r_offdiag_to_diag_sum_ratio']:.3f}"
        )


if __name__ == "__main__":
    main()
