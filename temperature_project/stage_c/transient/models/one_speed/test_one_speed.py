#!/usr/bin/env python3
"""
Unit Tests and Input-Validation Tests for Stage C One-Speed Transient Predictor.
"""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from calibrate_one_speed import PARAMS_DIR, REPORTS_DIR, loss_and_grad_from_log_tau
from data_loader import (
    AMBIENT_TEMP_C,
    DEFAULT_DT_SECONDS,
    EXPECTED_CORE_NAMES,
    load_c01a_and_c01b,
    load_resistance_matrix,
    load_transient_sequence,
)
from one_speed_model import (
    OneSpeedModel,
    alpha_to_tau,
    compute_error_metrics,
    load_model_from_json,
    tau_to_alpha,
)


class TestOneSpeedPredictor(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r_data = load_resistance_matrix()
        cls.c01a, cls.c01b = load_c01a_and_c01b()

    def test_resistance_matrix_validation(self):
        self.assertEqual(self.r_data.core_names, EXPECTED_CORE_NAMES)
        self.assertEqual(self.r_data.matrix_k_per_w.shape, (8, 8))
        self.assertTrue(np.all(np.isfinite(self.r_data.matrix_k_per_w)))
        self.assertTrue(np.all(self.r_data.matrix_k_per_w > 0.0))
        # Diagonal self-heating resistance should exceed off-diagonal cross-coupling
        for i in range(8):
            for j in range(8):
                if i != j:
                    self.assertGreater(
                        self.r_data.matrix_k_per_w[i, i],
                        self.r_data.matrix_k_per_w[i, j],
                    )

    def test_c01a_and_c01b_loading_and_independence(self):
        self.assertEqual(self.c01a.num_steps, 200)
        self.assertEqual(self.c01b.num_steps, 200)
        self.assertEqual(self.c01a.power_w.shape, (200, 8))
        self.assertEqual(self.c01b.power_w.shape, (200, 8))
        self.assertEqual(self.c01a.init_temp_c, 45.0)
        self.assertEqual(self.c01b.init_temp_c, 45.0)
        # Verify Kelvin -> Celsius conversion on C-01A step 1 Core_0_L0 (327.85 K -> 54.70 C)
        self.assertAlmostEqual(self.c01a.hotspot_temp_c[0, 0], 54.70, places=5)
        # Verify C-01B phase transitions at rows 50/51, 100/101, 150/151
        np.testing.assert_allclose(self.c01b.power_w[49, :2], [10.0, 10.0])
        np.testing.assert_allclose(self.c01b.power_w[50, :2], [20.0, 20.0])
        np.testing.assert_allclose(self.c01b.power_w[99, :2], [20.0, 20.0])
        np.testing.assert_allclose(self.c01b.power_w[100, :2], [10.0, 10.0])
        np.testing.assert_allclose(self.c01b.power_w[149, :2], [10.0, 10.0])
        np.testing.assert_allclose(self.c01b.power_w[150, :2], [15.0, 15.0])

    def test_tau_alpha_bijection_and_bounds(self):
        taus = np.array([0.01, 0.1, 1.0, 10.0, 15.0, 100.0])
        alphas = tau_to_alpha(taus, dt_seconds=DEFAULT_DT_SECONDS)
        self.assertTrue(np.all((alphas > 0.0) & (alphas < 1.0)))
        recovered = alpha_to_tau(alphas, dt_seconds=DEFAULT_DT_SECONDS)
        np.testing.assert_allclose(taus, recovered, rtol=1e-12)

        with self.assertRaises(ValueError):
            tau_to_alpha(np.array([0.0, 1.0]))
        with self.assertRaises(ValueError):
            tau_to_alpha(np.array([-1.0, 1.0]))
        with self.assertRaises(ValueError):
            alpha_to_tau(np.array([1.0, 0.5]))

    def test_permuted_column_matching_and_fill_validation(self):
        """Ensure loader matches columns by block name even if permuted, and rejects non-zero FILL power."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            # Permute columns relative to standard order
            permuted_cols = [
                "FILL_2_L0", "Core_7_L0", "Core_0_L0", "Core_2_L0", "FILL_0_L0",
                "Core_1_L0", "Core_3_L0", "Core_4_L0", "Core_5_L0", "Core_6_L0", "FILL_1_L0"
            ]
            p_map = {
                "Core_0_L0": 20.0, "Core_1_L0": 20.0,
                "Core_2_L0": 8.0, "Core_3_L0": 8.0, "Core_4_L0": 8.0,
                "Core_5_L0": 8.0, "Core_6_L0": 8.0, "Core_7_L0": 8.0,
                "FILL_0_L0": 0.0, "FILL_1_L0": 0.0, "FILL_2_L0": 0.0,
            }
            t_map = {k: 330.15 + i for i, k in enumerate(permuted_cols)}

            ptrace_file = tmp_dir / "perm.ptrace"
            ttrace_file = tmp_dir / "perm.ttrace"
            with ptrace_file.open("w", encoding="utf-8", newline="\n") as pf, \
                 ttrace_file.open("w", encoding="utf-8", newline="\n") as tf:
                pf.write("\t".join(permuted_cols) + "\n")
                tf.write("\t".join(permuted_cols) + "\n")
                for _ in range(5):
                    pf.write("\t".join(str(p_map[c]) for c in permuted_cols) + "\n")
                    tf.write("\t".join(str(t_map[c]) for c in permuted_cols) + "\n")

            seq = load_transient_sequence(
                "TEST_PERM",
                ptrace_file,
                ttrace_file,
                expected_steps=5,
                verify_c01a_constant=True,
            )
            np.testing.assert_allclose(
                seq.power_w[0],
                [20.0, 20.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0],
            )

            # Now corrupt FILL_0_L0 to have non-zero power -> must raise ValueError
            p_map["FILL_0_L0"] = 1.0
            with ptrace_file.open("w", encoding="utf-8", newline="\n") as pf:
                pf.write("\t".join(permuted_cols) + "\n")
                for _ in range(5):
                    pf.write("\t".join(str(p_map[c]) for c in permuted_cols) + "\n")
            with self.assertRaises(ValueError):
                load_transient_sequence("TEST_BAD_FILL", ptrace_file, ttrace_file, expected_steps=5)

    def test_analytical_gradient_matches_finite_differences(self):
        t_ss_b = AMBIENT_TEMP_C + (self.c01b.power_w @ self.r_data.matrix_k_per_w.T)
        log_tau = np.log(np.array([2.5, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0], dtype=np.float64))
        loss, grad = loss_and_grad_from_log_tau(log_tau, t_ss_b, self.c01b.hotspot_temp_c)
        self.assertTrue(np.isfinite(loss))
        eps = 1e-7
        fd_grad = np.zeros_like(log_tau)
        for i in range(8):
            step = np.zeros_like(log_tau)
            step[i] = eps
            l_plus, _ = loss_and_grad_from_log_tau(log_tau + step, t_ss_b, self.c01b.hotspot_temp_c)
            l_minus, _ = loss_and_grad_from_log_tau(log_tau - step, t_ss_b, self.c01b.hotspot_temp_c)
            fd_grad[i] = (l_plus - l_minus) / (2.0 * eps)
        np.testing.assert_allclose(grad, fd_grad, rtol=1e-6, atol=1e-6)

    def test_saved_calibration_artifacts_exist_and_reload(self):
        expected_jsons = [
            "case1_step1_intermediate_fit_A.json",
            "case1_final_A_then_B.json",
            "case2_step1_intermediate_fit_B.json",
            "case2_final_B_then_A.json",
            "case3_final_joint_AB.json",
        ]
        for fname in expected_jsons:
            fpath = PARAMS_DIR / fname
            self.assertTrue(fpath.is_file(), f"Missing parameter file: {fpath}")
            model = load_model_from_json(fpath, self.r_data.matrix_k_per_w)
            pred_a = model.predict_sequence_c(self.c01a.power_w, init_temp_c=AMBIENT_TEMP_C)
            self.assertEqual(pred_a.shape, (200, 8))
            metrics = compute_error_metrics(pred_a, self.c01a.hotspot_temp_c)
            self.assertTrue(np.isfinite(metrics["rmse_c"]))


if __name__ == "__main__":
    unittest.main()
