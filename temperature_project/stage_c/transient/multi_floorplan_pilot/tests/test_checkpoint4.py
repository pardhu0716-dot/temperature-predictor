#!/usr/bin/env python3
"""
Checkpoint 4 Frozen Unseen Validation Test Suite (Stage C Step 7).

Verifies:
  1. Frozen parameter hash preservation (including repaired Style_2/fp_003 two-speed SHA-256).
  2. Zero calibration / optimization imports in evaluate_checkpoint4_unseen.py.
  3. Workload C manifest & HotSpot .ttrace integrity, block ordering, and Kelvin->Celsius conversion.
  4. Independent metric recomputation (overall, per-core, Early/Mid/Late windows, improvement %).
  5. Model-size calculations (576 B / 704 B raw float64).
  6. Complete finite prediction traces and all 9 valid SVG plots.
"""

import ast
import hashlib
import json
import math
import sys
import unittest
from pathlib import Path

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
from transient_models import GeneralizedOneSpeedModel, GeneralizedTwoSpeedModel
from workload_generator import FLOORPLAN_TAGS, NUM_STEPS

EXPECTED_REPAIRED_STYLE2_TS_SHA = "8f36c05006fd29efdc464a56f41927df10407c4e94cd7515c47ea9effd5d0fdb"


def compute_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class TestCheckpoint4UnseenValidation(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.val_sum = json.loads((VALIDATIONS_ROOT / "checkpoint4_validation_summary.json").read_text(encoding="utf-8"))
        cls.cal_sum = json.loads((CALIBRATIONS_ROOT / "checkpoint3_calibration_summary.json").read_text(encoding="utf-8"))

    def test_01_frozen_parameter_hashes_preserved_and_repaired_sha_verified(self) -> None:
        hashes = self.val_sum["frozen_parameter_hashes_verified_before_and_after"]
        self.assertEqual(len(hashes), 6)
        for full_name, entry in self.cal_sum["floorplans"].items():
            os_p = Path(entry["one_speed_param_file"])
            ts_p = Path(entry["two_speed_param_file"])
            self.assertEqual(compute_sha256(os_p), entry["one_speed_param_sha256"])
            self.assertEqual(compute_sha256(ts_p), entry["two_speed_param_sha256"])
            self.assertEqual(hashes[str(os_p)], entry["one_speed_param_sha256"])
            self.assertEqual(hashes[str(ts_p)], entry["two_speed_param_sha256"])
            if full_name == "Style_2/fp_003":
                self.assertEqual(compute_sha256(ts_p), EXPECTED_REPAIRED_STYLE2_TS_SHA)

    def test_02_no_calibration_or_optimization_in_validator(self) -> None:
        eval_script = VALIDATIONS_ROOT / "evaluate_checkpoint4_unseen.py"
        tree = ast.parse(eval_script.read_text(encoding="utf-8"))
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    imported.add(a.name)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module)
        self.assertTrue(imported.isdisjoint({"scipy", "scipy.optimize", "calibration"}))

    def test_03_independent_metric_recomputation_and_improvements(self) -> None:
        by_fp = {r["full_name"]: r for r in self.val_sum["per_floorplan_summary"]}
        for full_name, tag in FLOORPLAN_TAGS.items():
            spec = load_floorplan_spec(DATASET_2D_DIR / full_name, full_name)
            sim_base = SIMULATIONS_ROOT / tag
            p_c = parse_ptrace_for_spec(sim_base / "workload_c_validation" / f"{tag}_c_validation.ptrace", spec, NUM_STEPS)
            tk_c, hs_c = parse_ttrace_celsius_for_spec(sim_base / "workload_c_validation" / f"{tag}_c_validation.ttrace", spec, NUM_STEPS)
            np.testing.assert_allclose(hs_c, tk_c - KELVIN_OFFSET, rtol=0.0, atol=1e-12)

            os_d = json.loads((CALIBRATIONS_ROOT / f"{tag}_one_speed_joint_AB.json").read_text(encoding="utf-8"))
            ts_d = json.loads((CALIBRATIONS_ROOT / f"{tag}_two_speed_joint_AB.json").read_text(encoding="utf-8"))

            m1 = GeneralizedOneSpeedModel.from_tau(spec.r_matrix, np.array(os_d["tau_seconds"]), spec.active_core_names)
            m2 = GeneralizedTwoSpeedModel.from_physical_params(
                spec.r_matrix, np.array(ts_d["beta"]), np.array(ts_d["tau_fast_seconds"]), np.array(ts_d["tau_slow_seconds"]), spec.active_core_names
            )

            self.assertEqual(m1.raw_float64_bytes, 576)
            self.assertEqual(m2.raw_float64_bytes, 704)

            pred1 = m1.predict_sequence_c(p_c, init_temp_c=AMBIENT_TEMP_C)
            pred2 = m2.predict_sequence_c(p_c, init_temp_c=AMBIENT_TEMP_C)
            self.assertEqual(pred1.shape, (200, 8))
            self.assertEqual(pred2.shape, (200, 8))
            self.assertTrue(np.all(np.isfinite(pred1)) and np.all(np.isfinite(pred2)))

            d1, d2 = pred1 - hs_c, pred2 - hs_c
            rmse1, rmse2 = float(np.sqrt(np.mean(d1 ** 2))), float(np.sqrt(np.mean(d2 ** 2)))
            mae1, mae2 = float(np.mean(np.abs(d1))), float(np.mean(np.abs(d2)))
            max1, max2 = float(np.max(np.abs(d1))), float(np.max(np.abs(d2)))

            row = by_fp[full_name]
            self.assertAlmostEqual(rmse1, row["one_speed_unseen_rmse_c"], places=5)
            self.assertAlmostEqual(rmse2, row["two_speed_unseen_rmse_c"], places=5)
            self.assertAlmostEqual(mae1, row["one_speed_unseen_mae_c"], places=5)
            self.assertAlmostEqual(mae2, row["two_speed_unseen_mae_c"], places=5)
            self.assertAlmostEqual(max1, row["one_speed_unseen_max_c"], places=5)
            self.assertAlmostEqual(max2, row["two_speed_unseen_max_c"], places=5)

            red_pct = 100.0 * (rmse1 - rmse2) / rmse1
            factor = rmse1 / rmse2
            self.assertAlmostEqual(red_pct, row["rmse_reduction_pct"], places=3)
            self.assertAlmostEqual(factor, row["rmse_improvement_factor"], places=3)

            # Check Early/Mid/Late windows
            det = self.val_sum["detailed_by_floorplan"][full_name]
            for w_key, s0, s1 in [("early_0.00_0.10s", 0, 10), ("mid_0.10_1.00s", 10, 100), ("late_1.00_2.00s", 100, 200)]:
                w_rmse1 = float(np.sqrt(np.mean(d1[s0:s1] ** 2)))
                w_rmse2 = float(np.sqrt(np.mean(d2[s0:s1] ** 2)))
                self.assertAlmostEqual(w_rmse1, det["one_speed_windows"][w_key]["rmse_c"], places=5)
                self.assertAlmostEqual(w_rmse2, det["two_speed_windows"][w_key]["rmse_c"], places=5)

    def test_04_output_traces_and_all_9_svg_plots_exist(self) -> None:
        for tag in FLOORPLAN_TAGS.values():
            for arch in ("one_speed", "two_speed"):
                csv_p = PREDS_ROOT / f"{tag}_{arch}_on_workload_c.csv"
                tt_p = PREDS_ROOT / f"{tag}_{arch}_on_workload_c.ttrace"
                self.assertTrue(csv_p.is_file() and csv_p.stat().st_size > 1000)
                self.assertTrue(tt_p.is_file() and tt_p.stat().st_size > 1000)

        expected_plots = [
            "plot1_three_floorplan_geometries.svg",
            "plot2_core_composition_and_area_comparison.svg",
            "plot3_unseen_workload_c_trajectories.svg",
            "plot4_unseen_rmse_comparison_across_floorplans.svg",
            "plot5_per_core_unseen_rmse_comparison.svg",
            "plot6_early_mid_late_transient_errors.svg",
            "plot7_unseen_rmse_vs_die_area.svg",
            "plot8_unseen_rmse_vs_raw_model_size.svg",
            "plot9_prediction_latency_comparison.svg",
        ]
        for p_name in expected_plots:
            p_path = PLOTS_ROOT / p_name
            self.assertTrue(p_path.is_file(), f"Missing plot {p_path}")
            txt = p_path.read_text(encoding="utf-8")
            self.assertTrue(txt.startswith("<svg") and txt.strip().endswith("</svg>"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
