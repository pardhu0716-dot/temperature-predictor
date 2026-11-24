#!/usr/bin/env python3
"""
Step 8 Checkpoint 1 — Read-Only Readiness Verification for the 19 Remaining Stage A Floorplans.

Verifies every one of the 19 not-yet-validated 2D floorplans using the existing
Step 7 `load_floorplan_spec` validator without modifying any files or running HotSpot.
"""

import csv
import hashlib
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path("/home/pardhu/temperature_project")
DATASET_2D_DIR = PROJECT_ROOT / "dataset/Sample_dataset/2D_floorplans"
PILOT_GEN_DIR = PROJECT_ROOT / "stage_c/transient/multi_floorplan_pilot/generalized_models"
EXPANSION_ROOT = PROJECT_ROOT / "stage_c/transient/full_floorplan_expansion"

sys.path.insert(0, str(PILOT_GEN_DIR))
from floorplan_metadata import load_floorplan_spec

ALREADY_VALIDATED = {
    "Style_1/fp_001",  # Original Stage C pilot (C-01A/B/C/D)
    "Style_2/fp_003",  # Step 7 pilot
    "Style_3/fp_001",  # Step 7 pilot
    "Style_4/fp_007",  # Step 7 pilot
}


def compute_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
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

    rows = []
    blockers = []

    for fp_dir in fp_dirs:
        full_name = f"{fp_dir.parent.name}/{fp_dir.name}"
        if full_name in ALREADY_VALIDATED:
            continue
        try:
            spec = load_floorplan_spec(fp_dir, full_name)
            dw = round(spec.die_width_m * 1e3, 3)
            dh = round(spec.die_height_m * 1e3, 3)
            big_names = [b.name for b in spec.active_cores if b.core_type == "Big"]
            numeric_order = tuple(f"Core_{i}_L0" for i in range(spec.num_active_cores))
            is_numeric_order = spec.active_core_names == numeric_order
            rows.append(
                {
                    "full_name": full_name,
                    "style": fp_dir.parent.name,
                    "floorplan_id": fp_dir.name,
                    "num_active_cores_N": spec.num_active_cores,
                    "num_passive_fill": spec.num_passive_blocks,
                    "total_blocks": spec.num_total_blocks,
                    "die_w_mm": dw,
                    "die_h_mm": dh,
                    "die_area_mm2": round(dw * dh, 2),
                    "big_core_names": ";".join(big_names),
                    "is_numeric_flp_order": is_numeric_order,
                    "r_matrix_shape": f"{spec.r_matrix.shape[0]}x{spec.r_matrix.shape[1]}",
                    "r_matrix_sha256": compute_sha256(spec.r_matrix_path),
                    "readiness_status": "READY",
                }
            )
        except Exception as exc:
            blockers.append({"full_name": full_name, "error": str(exc)})
            rows.append({"full_name": full_name, "readiness_status": f"BLOCKED: {exc}"})

    EXPANSION_ROOT.mkdir(parents=True, exist_ok=True)
    out_csv = EXPANSION_ROOT / "remaining_19_readiness.csv"
    with out_csv.open("w", encoding="utf-8", newline="\n") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)

    print(f"Verified {len(rows)} remaining floorplans | READY={sum(1 for r in rows if r['readiness_status']=='READY')} | BLOCKERS={len(blockers)}")
    for r in rows:
        print(
            f"{r['full_name']:<15} | N={r['num_active_cores_N']} FILL={r['num_passive_fill']:>2} | "
            f"Die={r['die_w_mm']:.0f}x{r['die_h_mm']:.0f}mm ({r['die_area_mm2']:.0f}mm2) | "
            f"Big={r['big_core_names']:<19} | num_order={str(r['is_numeric_flp_order']):<5} | {r['readiness_status']}"
        )


if __name__ == "__main__":
    main()
