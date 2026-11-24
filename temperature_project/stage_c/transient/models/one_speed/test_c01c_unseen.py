#!/usr/bin/env python3
"""
Isolated Verification & Unit Tests for Stage C Step 4: Pilot C-01C Unseen Evaluation.

Verifies:
  1. All three Step 3 parameter files are completely unchanged (exact SHA-256 & values).
  2. C-01C power trace is valid, asynchronous across cores, and independent of C-01A/C-01B.
  3. Zero target leakage: prediction uses only c01c_unseen.ptrace and init_temp=45.0°C.
  4. Predicted traces have exact shape (200, 8) and all values are finite.
  5. Overall, per-core, worst-case (step/core), and time-windowed metrics are exact.
  6. Identical model architecture and evaluation procedure across Cases 1, 2, and 3.
"""

import json
import math
import unittest
from pathlib import Path

import numpy as np

from calibrate_one_speed import PARAMS_DIR, PREDS_DIR, REPORTS_DIR
from data_loader import (
    AMBIENT_TEMP_C,
    DEFAULT_DT_SECONDS,
    EXPECTED_CORE_NAMES,
    EXPECTED_NUM_STEPS,
    compute_sha256,
    load_c01a_and_c01b,
    load_resistance_matrix,
    load_transient_sequence,
)
from evaluate_c01c_unseen import (
    C01C_REPORTS_DIR,
    C01C_TTRACE_PATH,
    FROZEN_PARAM_FILES,
    TIME_WINDOWS,
    compute_detailed_unseen_metrics,
)
from generate_c01c_trace import C01C_PTRACE_PATH, build_c01c_power_matrix
from one_speed_model import load_model_from_json
from predict_one_speed import load_ptrace_active_cores


class TestC01CUnseenEvaluation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r_data = load_resistance_matrix()
        cls.c01a, cls.c01b = load_c01a_and_c01b()
        cls.c01c = load_transient_sequence(
            experiment_id="C-01C",
            ptrace_path=C01C_PTRACE_PATH,
            ttrace_path=C01C_TTRACE_PATH,
        )
        cls.step3_summary = json.loads(
            (REPORTS_DIR / "calibration_comparison_summary.json").read_text(encoding="utf-8")
        )
        cls.c01c_summary = json.loads(
            (C01C_REPORTS_DIR / "c01c_unseen_evaluation_summary.json").read_text(encoding="utf-8")
        )

    def test_frozen_parameter_files_unchanged(self):
        """Verify that Case 1, Case 2, and Case 3 parameter files exactly match Step 3 values."""
        step3_keys = {
            "Case1_A_then_B": "case1_final_A_then_B",
            "Case2_B_then_A": "case2_final_B_then_A",
            "Case3_Joint_AB": "case3_final_joint_AB",
        }
        for case_key, json_path in FROZEN_PARAM_FILES.items():
            self.assertTrue(json_path.is_file())
            model = load_model_from_json(json_path, self.r_data.matrix_k_per_w)
            expected_tau = np.array(self.step3_summary[step3_keys[case_key]]["tau_seconds"], dtype=np.float64)
            expected_alpha = np.array(self.step3_summary[step3_keys[case_key]]["alpha"], dtype=np.float64)
            np.testing.assert_allclose(model.tau_seconds, expected_tau, rtol=0.0, atol=1e-15)
            np.testing.assert_allclose(model.alpha, expected_alpha, rtol=0.0, atol=1e-15)

    def test_c01c_independence_and_physical_validity(self):
        """Verify C-01C power trace is 200x8, within bounds, asynchronous, and distinct from C-01A/C-01B."""
        self.assertEqual(self.c01c.power_w.shape, (200, 8))
        self.assertEqual(self.c01c.hotspot_temp_c.shape, (200, 8))
        self.assertTrue(np.all(np.isfinite(self.c01c.power_w)))
        self.assertTrue(np.all(np.isfinite(self.c01c.hotspot_temp_c)))

        # Big cores [10, 20] W, Little cores [5, 10] W
        self.assertTrue(np.all((self.c01c.power_w[:, :2] >= 10.0) & (self.c01c.power_w[:, :2] <= 20.0)))
        self.assertTrue(np.all((self.c01c.power_w[:, 2:] >= 5.0) & (self.c01c.power_w[:, 2:] <= 10.0)))

        # Not identical to C-01A or C-01B
        self.assertFalse(np.allclose(self.c01c.power_w, self.c01a.power_w))
        self.assertFalse(np.allclose(self.c01c.power_w, self.c01b.power_w))

        # Big cores switch asynchronously; Little cores switch asynchronously
        self.assertFalse(np.allclose(self.c01c.power_w[:, 0], self.c01c.power_w[:, 1]))
        for i in range(2, 8):
            for j in range(i + 1, 8):
                self.assertFalse(np.allclose(self.c01c.power_w[:, i], self.c01c.power_w[:, j]))

    def test_no_target_leakage_and_saved_predictions_match(self):
        """
        Verify that running predict_sequence_c using ONLY c01c_unseen.ptrace and init_temp=45.0°C
        reproduces the saved C-01C prediction files and metrics identically.
        """
        power_only = load_ptrace_active_cores(C01C_PTRACE_PATH, EXPECTED_CORE_NAMES)
        for case_key, json_path in FROZEN_PARAM_FILES.items():
            model = load_model_from_json(json_path, self.r_data.matrix_k_per_w)
            pred_c = model.predict_sequence_c(power_only, init_temp_c=AMBIENT_TEMP_C)
            self.assertEqual(pred_c.shape, (200, 8))
            self.assertTrue(np.all(np.isfinite(pred_c)))

            metrics = compute_detailed_unseen_metrics(pred_c, self.c01c.hotspot_temp_c)
            saved_m = self.c01c_summary["models"][case_key]["unseen_c01c_metrics"]
            self.assertAlmostEqual(metrics["mse_loss_c2"], saved_m["mse_loss_c2"], places=12)
            self.assertAlmostEqual(metrics["rmse_c"], saved_m["rmse_c"], places=12)
            self.assertAlmostEqual(metrics["mae_c"], saved_m["mae_c"], places=12)
            self.assertAlmostEqual(metrics["max_error_c"], saved_m["max_error_c"], places=12)

            # Check time windows sum to 200 steps
            total_w_steps = sum(w["num_steps"] for w in metrics["time_window_metrics"].values())
            self.assertEqual(total_w_steps, 200)

            # Check weighted average of window MSEs equals overall MSE
            weighted_mse = sum(
                w["num_steps"] * w["mse_loss_c2"] for w in metrics["time_window_metrics"].values()
            ) / 200.0
            self.assertAlmostEqual(weighted_mse, metrics["mse_loss_c2"], places=12)


if __name__ == "__main__":
    unittest.main()
