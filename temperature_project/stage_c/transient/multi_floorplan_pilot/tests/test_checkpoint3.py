#!/usr/bin/env python3
"""
Checkpoint 3 Non-Destructive Verification Tests (Stage C Step 7).

Verifies:
  1. All 9 HotSpot .ttrace outputs exist, have 200 rows, exact .flp column ordering,
     and finite Kelvin->Celsius temperatures.
  2. Strict calibration input isolation: calibrate_checkpoint3.py never reads Workload C.
  3. All 6 calibrated parameter JSON files exist, match their recorded SHA-256 hashes,
     converged cleanly, and satisfy all physical constraints (tau > 0, 0 < beta < 1, tau_fast < tau_slow).
  4. R-matrix SHA-256 and core-ordering match each floorplan's Stage A resistance matrix.
  5. Training-only SVG plots exist and are valid.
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
PILOT_ROOT = PROJECT_ROOT / "stage_c/transient/multi_floorplan_pilot"
SIMULATIONS_ROOT = PILOT_ROOT / "simulations"
CALIBRATIONS_ROOT = PILOT_ROOT / "calibrations"
PLOTS_ROOT = PILOT_ROOT / "plots"

sys.path.insert(0, str(PILOT_ROOT / "generalized_models"))

from floorplan_metadata import (
    KELVIN_OFFSET,
    load_floorplan_spec,
    parse_ttrace_celsius_for_spec,
)
from transient_models import validate_two_speed_constraints
from workload_generator import FLOORPLAN_TAGS, NUM_STEPS


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


class TestCheckpoint3SimulationAndCalibration(unittest.TestCase):
    def test_01_all_9_hotspot_ttraces_valid(self) -> None:
        runs_summary_path = SIMULATIONS_ROOT / "checkpoint3_hotspot_runs_summary.json"
        self.assertTrue(runs_summary_path.is_file(), "Missing checkpoint3_hotspot_runs_summary.json")
        runs_summary = json.loads(runs_summary_path.read_text(encoding="utf-8"))
        self.assertEqual(runs_summary["total_runs"], 9)

        for rec in runs_summary["runs"]:
            self.assertEqual(rec["exit_code"], 0)
            t_path = Path(rec["ttrace_path"])
            self.assertTrue(t_path.is_file(), f"Missing {t_path}")
            self.assertEqual(compute_sha256(t_path), rec["ttrace_sha256"])

            spec = load_floorplan_spec(DATASET_2D_DIR / rec["full_name"], rec["full_name"])
            tk, tc = parse_ttrace_celsius_for_spec(t_path, spec, expected_steps=NUM_STEPS)
            self.assertEqual(tk.shape, (NUM_STEPS, spec.num_active_cores))
            np.testing.assert_allclose(tc, tk - KELVIN_OFFSET, rtol=0.0, atol=1e-12)

    def test_02_no_workload_c_leakage_in_calibration_script(self) -> None:
        cal_src = (CALIBRATIONS_ROOT / "calibrate_checkpoint3.py").read_text(encoding="utf-8")
        # Ensure Workload C files are never opened/parsed in calibrate_checkpoint3.py
        self.assertNotIn("workload_c_validation", cal_src)
        self.assertNotIn("c_validation.ttrace", cal_src)
        self.assertNotIn("c_validation.ptrace", cal_src)

    def test_03_frozen_calibrated_models_and_constraints(self) -> None:
        cal_sum_path = CALIBRATIONS_ROOT / "checkpoint3_calibration_summary.json"
        self.assertTrue(cal_sum_path.is_file())
        cal_sum = json.loads(cal_sum_path.read_text(encoding="utf-8"))

        for full_name, tag in FLOORPLAN_TAGS.items():
            spec = load_floorplan_spec(DATASET_2D_DIR / full_name, full_name)
            r_sha = compute_sha256(spec.r_matrix_path)
            fp_entry = cal_sum["floorplans"][full_name]

            os_p = Path(fp_entry["one_speed_param_file"])
            ts_p = Path(fp_entry["two_speed_param_file"])
            self.assertEqual(compute_sha256(os_p), fp_entry["one_speed_param_sha256"])
            self.assertEqual(compute_sha256(ts_p), fp_entry["two_speed_param_sha256"])

            os_d = json.loads(os_p.read_text(encoding="utf-8"))
            ts_d = json.loads(ts_p.read_text(encoding="utf-8"))

            self.assertEqual(tuple(os_d["core_names_ordered"]), spec.active_core_names)
            self.assertEqual(tuple(ts_d["core_names_ordered"]), spec.active_core_names)
            self.assertEqual(os_d["calibration_inputs"]["r_matrix_sha256"], r_sha)
            self.assertEqual(ts_d["calibration_inputs"]["r_matrix_sha256"], r_sha)

            self.assertTrue(os_d["optimizer"]["success"])
            self.assertTrue(ts_d["optimizer"]["all_cores_success"])

            tau = np.array(os_d["tau_seconds"], dtype=np.float64)
            self.assertEqual(tau.shape, (spec.num_active_cores,))
            self.assertTrue(np.all(tau > 0.0) and np.all(np.isfinite(tau)))

            beta = np.array(ts_d["beta"], dtype=np.float64)
            tf = np.array(ts_d["tau_fast_seconds"], dtype=np.float64)
            ts = np.array(ts_d["tau_slow_seconds"], dtype=np.float64)
            validate_two_speed_constraints(beta, tf, ts, spec.num_active_cores)

    def test_04_training_plots_exist(self) -> None:
        expected = [
            PLOTS_ROOT / "ckpt3_training_rmse_comparison.svg",
            *(PLOTS_ROOT / f"ckpt3_training_fit_{tag}_AB.svg" for tag in FLOORPLAN_TAGS.values()),
        ]
        for p in expected:
            self.assertTrue(p.is_file(), f"Missing plot {p}")
            txt = p.read_text(encoding="utf-8")
            self.assertTrue(txt.startswith("<svg") and txt.strip().endswith("</svg>"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
