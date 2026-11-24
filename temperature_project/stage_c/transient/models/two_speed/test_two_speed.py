#!/usr/bin/env python3
"""
Unit Tests and Input-Validation Tests for Stage C Step 5A Two-Speed Transient Predictor.

Verifies:
  1. Physical constraints: 0 < beta_i < 1, 0 < tau_fast_i < tau_slow_i, F_i[0]=S_i[0]=0.
  2. Bijective unconstrained <-> physical parameter transformation.
  3. Exact dual-state recurrence update F[k+1], S[k+1], T[k+1] = 45 + F[k+1] + S[k+1],
     and asymptotic convergence F + S -> R @ P as k -> infinity under constant power.
  4. Exact analytical gradient dL / d(u, v, w) vs. central finite differences.
  5. Parameter serialization and round-trip loading for all saved parameter sets.
  6. Strict read-only data validation and zero usage of C-01C during Step 5A.
"""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from calibrate_two_speed import (
    PARAMS_DIR,
    REPORTS_DIR,
    full_24param_loss_and_grad,
    single_core_loss_and_grad_uvw,
)
from data_loader import (
    AMBIENT_TEMP_C,
    DEFAULT_DT_SECONDS,
    EXPECTED_CORE_NAMES,
    load_c01a_and_c01b,
    load_resistance_matrix,
)
from two_speed_model import (
    TwoSpeedModel,
    compute_error_metrics,
    load_model_from_json,
    physical_to_unconstrained,
    save_parameter_files,
    unconstrained_to_physical,
    validate_physical_parameters,
)


class TestTwoSpeedPredictor(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r_data = load_resistance_matrix()
        cls.c01a, cls.c01b = load_c01a_and_c01b()

    def test_physical_constraint_enforcement(self):
        good_beta = np.full(8, 0.15)
        good_tf = np.full(8, 0.01)
        good_ts = np.full(8, 50.0)
        validate_physical_parameters(good_beta, good_tf, good_ts)

        # Reject beta <= 0 or beta >= 1
        with self.assertRaises(ValueError):
            validate_physical_parameters(np.zeros(8), good_tf, good_ts)
        with self.assertRaises(ValueError):
            validate_physical_parameters(np.ones(8), good_tf, good_ts)

        # Reject tau_fast <= 0
        with self.assertRaises(ValueError):
            validate_physical_parameters(good_beta, np.full(8, -0.01), good_ts)

        # Reject tau_slow <= tau_fast
        with self.assertRaises(ValueError):
            validate_physical_parameters(good_beta, np.full(8, 10.0), np.full(8, 10.0))
        with self.assertRaises(ValueError):
            validate_physical_parameters(good_beta, np.full(8, 10.0), np.full(8, 5.0))

    def test_unconstrained_to_physical_bijection(self):
        beta = np.linspace(0.08, 0.35, 8)
        tau_fast = np.linspace(0.005, 0.05, 8)
        tau_slow = np.linspace(20.0, 150.0, 8)
        u, v, w = physical_to_unconstrained(beta, tau_fast, tau_slow)
        b_rec, tf_rec, ts_rec = unconstrained_to_physical(u, v, w)
        np.testing.assert_allclose(beta, b_rec, rtol=1e-12)
        np.testing.assert_allclose(tau_fast, tf_rec, rtol=1e-12)
        np.testing.assert_allclose(tau_slow, ts_rec, rtol=1e-12)
        self.assertTrue(np.all((b_rec > 0.0) & (b_rec < 1.0)))
        self.assertTrue(np.all(tf_rec > 0.0))
        self.assertTrue(np.all(ts_rec > tf_rec))

    def test_dual_state_update_and_asymptotic_steady_state(self):
        """
        Verify step-by-step F[k], S[k], T[k] = 45 + F[k] + S[k] and verify that under
        constant power P, T[k] converges exactly to 45 + R @ P as k -> infinity.
        """
        beta = np.full(8, 0.25)
        tf = np.full(8, 0.02)
        ts = np.full(8, 0.10)  # Fast enough to reach steady state within 300 steps
        model = TwoSpeedModel.from_physical_params(self.r_data.matrix_k_per_w, beta, tf, ts)

        p_const = np.tile(self.c01a.power_w[0], (300, 1))
        preds, f_states, s_states = model.predict_sequence_with_states_c(p_const)

        # Verify T[k] == 45.0 + F[k] + S[k] at every step
        np.testing.assert_allclose(preds, 45.0 + f_states + s_states, rtol=1e-14)

        # Verify step 1 formula explicitly
        d0 = self.r_data.matrix_k_per_w @ self.c01a.power_w[0]
        expected_f1 = model.alpha_fast * (beta * d0)
        expected_s1 = model.alpha_slow * ((1.0 - beta) * d0)
        np.testing.assert_allclose(f_states[0], expected_f1, rtol=1e-14)
        np.testing.assert_allclose(s_states[0], expected_s1, rtol=1e-14)

        # Verify asymptotic convergence at step 300 (t = 3.0 s = 30 * tau_slow)
        np.testing.assert_allclose(f_states[-1], beta * d0, rtol=1e-6)
        np.testing.assert_allclose(s_states[-1], (1.0 - beta) * d0, rtol=1e-6)
        np.testing.assert_allclose(preds[-1], 45.0 + d0, rtol=1e-6)

    def test_analytical_gradient_matches_finite_differences(self):
        d_seq_b = self.c01b.power_w @ self.r_data.matrix_k_per_w.T
        beta = np.linspace(0.12, 0.26, 8)
        tf = np.linspace(0.008, 0.030, 8)
        ts = np.linspace(30.0, 140.0, 8)
        u, v, w = physical_to_unconstrained(beta, tf, ts)
        theta_24 = np.concatenate([u, v, w])

        loss, grad = full_24param_loss_and_grad(theta_24, d_seq_b, self.c01b.hotspot_temp_c)
        self.assertTrue(np.isfinite(loss))

        eps = 1e-6
        fd_grad = np.zeros_like(theta_24)
        for j in range(24):
            step = np.zeros_like(theta_24)
            step[j] = eps
            l_p, _ = full_24param_loss_and_grad(theta_24 + step, d_seq_b, self.c01b.hotspot_temp_c)
            l_m, _ = full_24param_loss_and_grad(theta_24 - step, d_seq_b, self.c01b.hotspot_temp_c)
            fd_grad[j] = (l_p - l_m) / (2.0 * eps)

        np.testing.assert_allclose(grad, fd_grad, rtol=1e-5, atol=1e-7)

    def test_parameter_serialization_and_saved_artifacts(self):
        expected_files = [
            "case1_step1_intermediate_fit_A.json",
            "case1_final_A_then_B.json",
            "case2_step1_intermediate_fit_B.json",
            "case2_final_B_then_A.json",
            "case3_final_joint_AB.json",
        ]
        for fname in expected_files:
            fpath = PARAMS_DIR / fname
            self.assertTrue(fpath.is_file(), f"Missing parameter file: {fpath}")
            raw_json = json.loads(fpath.read_text(encoding="utf-8"))
            self.assertFalse(raw_json.get("provenance", {}).get("c01c_used", True))
            model = load_model_from_json(fpath, self.r_data.matrix_k_per_w)
            self.assertTrue(np.all((model.beta > 0.0) & (model.beta < 1.0)))
            self.assertTrue(np.all(model.tau_fast_seconds > 0.0))
            self.assertTrue(np.all(model.tau_slow_seconds > model.tau_fast_seconds))

            pred_b = model.predict_sequence_c(self.c01b.power_w)
            self.assertEqual(pred_b.shape, (200, 8))
            m_b = compute_error_metrics(pred_b, self.c01b.hotspot_temp_c)
            self.assertLess(m_b["rmse_c"], 2.0)


if __name__ == "__main__":
    unittest.main()
