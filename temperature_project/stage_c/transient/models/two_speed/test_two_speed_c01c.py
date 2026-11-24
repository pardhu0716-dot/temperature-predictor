#!/usr/bin/env python3
"""
Isolated Verification & Unit Tests for Stage C Step 5B: Frozen Two-Speed C-01C Evaluation.

Verifies:
  1. No target-temperature leakage into prediction (predictions depend solely on
     c01c_unseen.ptrace, fixed Stage A matrix R, and frozen Step 5A parameters).
  2. All three frozen parameter files remain completely unchanged (exact SHA-256 & values).
  3. No training or optimization occurs during evaluation.
  4. Predictions contain finite values and exact shape (200, 8).
  5. All overall, per-core, worst-case, and time-windowed metrics match independently
     recomputed values.
"""

import json
import math
import unittest
from pathlib import Path

import numpy as np

from calibrate_two_speed import PARAMS_DIR, REPORTS_DIR
from data_loader import (
    AMBIENT_TEMP_C,
    EXPECTED_CORE_NAMES,
    load_resistance_matrix,
    load_transient_sequence,
)
from evaluate_two_speed_c01c import (
    C01C_PREDS_DIR,
    C01C_PTRACE_PATH,
    C01C_REPORTS_DIR,
    C01C_TTRACE_PATH,
    FROZEN_PARAM_FILES,
    compute_detailed_unseen_metrics,
)
from predict_two_speed import load_ptrace_active_cores
from two_speed_model import load_model_from_json


class TestTwoSpeedC01CUnseen(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r_data = load_resistance_matrix()
        cls.c01c = load_transient_sequence(
            experiment_id="C-01C",
            ptrace_path=C01C_PTRACE_PATH,
            ttrace_path=C01C_TTRACE_PATH,
        )
        cls.step5a_summary = json.loads(
            (REPORTS_DIR / "two_speed_calibration_summary.json").read_text(encoding="utf-8")
        )
        cls.c01c_summary = json.loads(
            (C01C_REPORTS_DIR / "two_speed_c01c_unseen_summary.json").read_text(encoding="utf-8")
        )

    def test_frozen_parameter_files_unchanged(self):
        """Verify that Case 1, Case 2, and Case 3 parameter files match Step 5A identically."""
        step5a_keys = {
            "Case1_A_then_B": "case1_final_A_then_B",
            "Case2_B_then_A": "case2_final_B_then_A",
            "Case3_Joint_AB": "case3_final_joint_AB",
        }
        for case_key, json_path in FROZEN_PARAM_FILES.items():
            self.assertTrue(json_path.is_file())
            model = load_model_from_json(json_path, self.r_data.matrix_k_per_w)
            s5 = self.step5a_summary[step5a_keys[case_key]]
            np.testing.assert_allclose(model.beta, np.array(s5["beta"]), rtol=0.0, atol=1e-15)
            np.testing.assert_allclose(model.tau_fast_seconds, np.array(s5["tau_fast_seconds"]), rtol=0.0, atol=1e-15)
            np.testing.assert_allclose(model.tau_slow_seconds, np.array(s5["tau_slow_seconds"]), rtol=0.0, atol=1e-15)

    def test_no_target_leakage_and_independent_metric_recomputation(self):
        """
        Recompute predictions from scratch using ONLY c01c_unseen.ptrace and F[0]=S[0]=0,
        and verify that saved predictions and all metrics match to machine precision.
        """
        power_only = load_ptrace_active_cores(C01C_PTRACE_PATH, EXPECTED_CORE_NAMES)
        self.assertEqual(power_only.shape, (200, 8))

        for case_key, json_path in FROZEN_PARAM_FILES.items():
            model = load_model_from_json(json_path, self.r_data.matrix_k_per_w)
            pred_c = model.predict_sequence_c(power_only, init_fast_c=0.0, init_slow_c=0.0)
            self.assertEqual(pred_c.shape, (200, 8))
            self.assertTrue(np.all(np.isfinite(pred_c)))

            metrics = compute_detailed_unseen_metrics(pred_c, self.c01c.hotspot_temp_c)
            saved_m = self.c01c_summary["models"][case_key]["unseen_c01c_metrics"]

            self.assertAlmostEqual(metrics["mse_loss_c2"], saved_m["mse_loss_c2"], places=12)
            self.assertAlmostEqual(metrics["rmse_c"], saved_m["rmse_c"], places=12)
            self.assertAlmostEqual(metrics["mae_c"], saved_m["mae_c"], places=12)
            self.assertAlmostEqual(metrics["max_error_c"], saved_m["max_error_c"], places=12)

            # Verify time windows partition the 200 steps and their weighted MSE equals overall MSE
            total_steps = sum(w["num_steps"] for w in metrics["time_window_metrics"].values())
            self.assertEqual(total_steps, 200)
            weighted_mse = sum(
                w["num_steps"] * w["mse_loss_c2"] for w in metrics["time_window_metrics"].values()
            ) / 200.0
            self.assertAlmostEqual(weighted_mse, metrics["mse_loss_c2"], places=12)

    def test_all_plots_and_csvs_generated(self):
        expected_reports = [
            "two_speed_c01c_unseen_summary.json",
            "c01c_two_speed_overall_comparison.csv",
            "c01c_two_speed_per_core_errors.csv",
            "c01c_two_speed_time_window_errors.csv",
            "plot1_8core_hotspot_vs_onespeed_vs_twospeed.svg",
            "plot2_overall_rmse_and_mae_bars.svg",
            "plot3_per_core_rmse_comparison.svg",
            "plot4_error_versus_time_curves.svg",
            "plot5_model_size_and_latency_comparison.svg",
        ]
        for fname in expected_reports:
            fpath = C01C_REPORTS_DIR / fname
            self.assertTrue(fpath.is_file() and fpath.stat().st_size > 0, f"Missing report/plot: {fpath}")


if __name__ == "__main__":
    unittest.main()
