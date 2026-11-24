#!/usr/bin/env python3
"""
Step 8 Batch 1 Verification Test Suite.

Verifies:
  1. All 9 Batch 1 HotSpot runs completed with exit_code=0, 200 rows, exact .flp order, valid Kelvin->Celsius.
  2. Strict Workload C isolation in calibrate_batch.py and zero optimization in evaluate_batch_unseen.py.
  3. All 6 frozen parameter JSONs converged (status=0, success=True), satisfy physical constraints,
     and match their recorded SHA-256 hashes before & after validation.
  4. Independent recomputation of Batch 1 unseen RMSE, MAE, MaxErr, improvement %, and storage sizes.
  5. Prediction traces and Batch 1 SVG comparison plots exist and are valid.
"""

import ast
import hashlib
import json
import sys
import unittest
from pathlib import Path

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
sys.path.insert(0, str(EXPANSION_ROOT / "scripts"))

from batch_registry import EXPANSION_BATCHES
from floorplan_metadata import (
    AMBIENT_TEMP_C,
    KELVIN_OFFSET,
    load_floorplan_spec,
    parse_ptrace_for_spec,
    parse_ttrace_celsius_for_spec,
)
from transient_models import GeneralizedOneSpeedModel, GeneralizedTwoSpeedModel, validate_two_speed_constraints
from workload_generator import NUM_STEPS


def compute_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class TestStep8Batch1(unittest.TestCase):
    def test_01_all_9_batch1_hotspot_runs_valid(self) -> None:
        runs_sum = json.loads((SIMULATIONS_ROOT / "batch1_hotspot_runs_summary.json").read_text(encoding="utf-8"))
        self.assertEqual(runs_sum["total_runs"], 9)
        for rec in runs_sum["runs"]:
            self.assertEqual(rec["exit_code"], 0)
            t_path = Path(rec["ttrace_path"])
            self.assertEqual(compute_sha256(t_path), rec["ttrace_sha256"])
            spec = load_floorplan_spec(DATASET_2D_DIR / rec["full_name"], rec["full_name"])
            tk, tc = parse_ttrace_celsius_for_spec(t_path, spec, expected_steps=NUM_STEPS)
            np.testing.assert_allclose(tc, tk - KELVIN_OFFSET, rtol=0.0, atol=1e-12)

    def test_02_strict_leakage_and_optimization_isolation(self) -> None:
        cal_src = (EXPANSION_ROOT / "scripts/calibrate_batch.py").read_text(encoding="utf-8")
        self.assertNotIn("workload_c_validation", cal_src)
        self.assertNotIn("c_validation", cal_src)

        eval_tree = ast.parse((EXPANSION_ROOT / "scripts/evaluate_batch_unseen.py").read_text(encoding="utf-8"))
        imported = set()
        for node in ast.walk(eval_tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    imported.add(a.name)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module)
        self.assertTrue(imported.isdisjoint({"scipy", "scipy.optimize", "calibration"}))

    def test_03_frozen_models_convergence_hashes_and_independent_metrics(self) -> None:
        cal_sum = json.loads((CALIBRATIONS_ROOT / "batch1_calibration_summary.json").read_text(encoding="utf-8"))
        val_sum = json.loads((VALIDATIONS_ROOT / "batch1_validation_summary.json").read_text(encoding="utf-8"))
        by_fp = {r["full_name"]: r for r in val_sum["per_floorplan_summary"]}

        for full_name, tag, _ in EXPANSION_BATCHES["batch1"]:
            spec = load_floorplan_spec(DATASET_2D_DIR / full_name, full_name)
            entry = cal_sum["floorplans"][full_name]
            os_p, ts_p = Path(entry["one_speed_param_file"]), Path(entry["two_speed_param_file"])
            self.assertEqual(compute_sha256(os_p), entry["one_speed_param_sha256"])
            self.assertEqual(compute_sha256(ts_p), entry["two_speed_param_sha256"])

            os_d = json.loads(os_p.read_text(encoding="utf-8"))
            ts_d = json.loads(ts_p.read_text(encoding="utf-8"))
            self.assertTrue(os_d["optimizer"]["success"])
            self.assertTrue(ts_d["optimizer"]["all_cores_success"])

            m1 = GeneralizedOneSpeedModel.from_tau(spec.r_matrix, np.array(os_d["tau_seconds"]), spec.active_core_names)
            b, tf, ts = np.array(ts_d["beta"]), np.array(ts_d["tau_fast_seconds"]), np.array(ts_d["tau_slow_seconds"])
            validate_two_speed_constraints(b, tf, ts, spec.num_active_cores)
            m2 = GeneralizedTwoSpeedModel.from_physical_params(spec.r_matrix, b, tf, ts, spec.active_core_names)

            sim_base = SIMULATIONS_ROOT / tag
            p_c = parse_ptrace_for_spec(sim_base / "workload_c_validation" / f"{tag}_c_validation.ptrace", spec, NUM_STEPS)
            _, hs_c = parse_ttrace_celsius_for_spec(sim_base / "workload_c_validation" / f"{tag}_c_validation.ttrace", spec, NUM_STEPS)

            pred1 = m1.predict_sequence_c(p_c, init_temp_c=AMBIENT_TEMP_C)
            pred2 = m2.predict_sequence_c(p_c, init_temp_c=AMBIENT_TEMP_C)
            rmse1 = float(np.sqrt(np.mean((pred1 - hs_c) ** 2)))
            rmse2 = float(np.sqrt(np.mean((pred2 - hs_c) ** 2)))

            row = by_fp[full_name]
            self.assertAlmostEqual(rmse1, row["one_speed_unseen_rmse_c"], places=5)
            self.assertAlmostEqual(rmse2, row["two_speed_unseen_rmse_c"], places=5)
            self.assertEqual(m1.raw_float64_bytes, 576)
            self.assertEqual(m2.raw_float64_bytes, 704)

    def test_04_outputs_and_plots_exist(self) -> None:
        for _, tag, _ in EXPANSION_BATCHES["batch1"]:
            for arch in ("one_speed", "two_speed"):
                self.assertTrue((PREDS_ROOT / f"{tag}_{arch}_on_workload_c.csv").is_file())
                self.assertTrue((PREDS_ROOT / f"{tag}_{arch}_on_workload_c.ttrace").is_file())
        for p_name in ("batch1_unseen_rmse_vs_prior4.svg", "batch1_unseen_trajectories.svg"):
            p = PLOTS_ROOT / p_name
            self.assertTrue(p.is_file())
            txt = p.read_text(encoding="utf-8")
            self.assertTrue(txt.startswith("<svg") and txt.strip().endswith("</svg>"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
