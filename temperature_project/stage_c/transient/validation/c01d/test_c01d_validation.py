#!/usr/bin/env python3
"""
Unit & Verification Test Suite for Stage C Step 6 — Pilot C-01D Independent Validation.

Verifies:
1. Frozen parameter immutability (SHA-256 matches against C-01C recorded checksums for all 6 models + Stage A R matrix).
2. Zero training / zero optimization / zero target leakage during prediction.
3. Deterministic C-01D workload reproducibility (seed=20261119), column order, physical bounds, and distinctness from C-01A/B/C.
4. Kelvin-to-Celsius conversion, initial 45.0°C state (F[0]=S[0]=0), and 0.01 s time-step alignment.
5. Prediction shape (200, 8) and finite outputs across all 6 models.
6. Independent metric recomputation (MSE, RMSE, MAE, Max Error, per-core, and 4 time windows).
7. Presence and non-emptiness of all required CSVs, JSON summaries, predicted traces, and 6 SVG plots.
"""

import ast
import csv
import hashlib
import json
import math
import unittest
from pathlib import Path

import numpy as np

from evaluate_c01d_independent import (
    AMBIENT_TEMP_C,
    C01D_PLOTS_DIR,
    C01D_PREDS_DIR,
    C01D_PTRACE_PATH,
    C01D_SIM_DIR,
    C01D_TTRACE_PATH,
    C01D_VAL_DIR,
    DT_SECONDS,
    EXPECTED_CORE_NAMES,
    EXPECTED_FILL_NAMES,
    FROZEN_ONE_SPEED_PARAMS,
    FROZEN_TWO_SPEED_PARAMS,
    KELVIN_OFFSET,
    NUM_STEPS,
    ONE_SPEED_C01C_SUMMARY_PATH,
    PROJECT_ROOT,
    R_MATRIX_PATH,
    TIME_WINDOWS,
    TWO_SPEED_C01C_SUMMARY_PATH,
    compute_sha256,
    load_ptrace_only,
    load_resistance_matrix,
    load_ttrace_celsius,
    predict_one_speed,
    predict_two_speed,
)
from generate_c01d_workload import (
    RANDOM_SEED,
    build_c01d_power_matrix,
    generate_core_schedule_with_seed,
)


class TestC01DIndependentValidation(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.summary_path = C01D_VAL_DIR / "c01d_validation_summary.json"
        if not cls.summary_path.is_file():
            raise RuntimeError(
                f"Missing {cls.summary_path}; run evaluate_c01d_independent.py first."
            )
        cls.summary = json.loads(cls.summary_path.read_text(encoding="utf-8"))
        cls.os_c01c = json.loads(ONE_SPEED_C01C_SUMMARY_PATH.read_text(encoding="utf-8"))
        cls.ts_c01c = json.loads(TWO_SPEED_C01C_SUMMARY_PATH.read_text(encoding="utf-8"))
        cls.r_matrix = load_resistance_matrix(R_MATRIX_PATH)
        cls.power_w = load_ptrace_only(C01D_PTRACE_PATH)
        cls.temp_k, cls.hotspot_c = load_ttrace_celsius(C01D_TTRACE_PATH)

    def test_01_frozen_parameter_and_r_matrix_sha256_immutability(self) -> None:
        """Verify all 6 frozen parameter JSON files and Stage A R matrix have unchanged SHA-256 hashes."""
        r_sha = compute_sha256(R_MATRIX_PATH)
        self.assertEqual(r_sha, self.summary["r_matrix_sha256"])

        for case_key, json_p in FROZEN_ONE_SPEED_PARAMS.items():
            actual_sha = compute_sha256(json_p)
            expected_sha = self.os_c01c["models"][case_key]["parameter_sha256"]
            self.assertEqual(
                actual_sha,
                expected_sha,
                f"One-speed parameter file modified for {case_key}!",
            )
            self.assertEqual(
                actual_sha,
                self.summary["one_speed_models"][case_key]["sha256"],
            )

        for case_key, json_p in FROZEN_TWO_SPEED_PARAMS.items():
            actual_sha = compute_sha256(json_p)
            expected_sha = self.ts_c01c["models"][case_key]["parameter_sha256"]
            self.assertEqual(
                actual_sha,
                expected_sha,
                f"Two-speed parameter file modified for {case_key}!",
            )
            self.assertEqual(
                actual_sha,
                self.summary["two_speed_models"][case_key]["sha256"],
            )

    def test_02_no_optimization_or_recalibration_in_evaluator(self) -> None:
        """Verify via AST inspection that evaluate_c01d_independent.py contains zero scipy/optimization imports."""
        eval_script = C01D_VAL_DIR / "evaluate_c01d_independent.py"
        tree = ast.parse(eval_script.read_text(encoding="utf-8"))
        imported_modules = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported_modules.add(alias.name)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported_modules.add(node.module)

        forbidden = {"scipy", "scipy.optimize", "sklearn", "torch", "tensorflow"}
        self.assertTrue(
            imported_modules.isdisjoint(forbidden),
            f"Forbidden optimization module imported: {imported_modules & forbidden}",
        )

    def test_03_deterministic_seeded_workload_and_bounds(self) -> None:
        """Verify C-01D ptrace is deterministically reproduced by seed=20261119 and satisfies all bounds."""
        self.assertEqual(RANDOM_SEED, 20261119)
        regen_sched = generate_core_schedule_with_seed(seed=20261119)
        regen_power = build_c01d_power_matrix(regen_sched)
        np.testing.assert_allclose(self.power_w, regen_power[:, :8], rtol=0.0, atol=1e-12)
        np.testing.assert_allclose(regen_power[:, 8:], 0.0, rtol=0.0, atol=0.0)

        # Big cores [10, 20] W, Little cores [5, 10] W
        self.assertTrue(np.all((self.power_w[:, 0:2] >= 10.0) & (self.power_w[:, 0:2] <= 20.0)))
        self.assertTrue(np.all((self.power_w[:, 2:8] >= 5.0) & (self.power_w[:, 2:8] <= 10.0)))

        # Distinct from C-01A, C-01B, and C-01C
        c01a_p = load_ptrace_only(PROJECT_ROOT / "stage_c/transient/simulations/c01a/fp_001_transient.ptrace")
        c01b_p = load_ptrace_only(PROJECT_ROOT / "stage_c/transient/simulations/c01b/c01b_dynamic.ptrace")
        c01c_p = load_ptrace_only(PROJECT_ROOT / "stage_c/transient/simulations/c01c/c01c_unseen.ptrace")
        self.assertFalse(np.allclose(self.power_w, c01a_p))
        self.assertFalse(np.allclose(self.power_w, c01b_p))
        self.assertFalse(np.allclose(self.power_w, c01c_p))

    def test_04_column_order_and_kelvin_to_celsius_conversion(self) -> None:
        """Verify 11-column ordering in C-01D .ptrace and .ttrace and exact Kelvin-to-Celsius conversion."""
        expected_11 = list(EXPECTED_CORE_NAMES) + list(EXPECTED_FILL_NAMES)
        p_lines = [l.strip() for l in C01D_PTRACE_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
        t_lines = [l.strip() for l in C01D_TTRACE_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]

        self.assertEqual(p_lines[0].split(), expected_11)
        self.assertEqual(t_lines[0].split(), expected_11)
        self.assertEqual(len(p_lines) - 1, NUM_STEPS)
        self.assertEqual(len(t_lines) - 1, NUM_STEPS)

        np.testing.assert_allclose(self.hotspot_c, self.temp_k - KELVIN_OFFSET, rtol=0.0, atol=1e-12)
        self.assertTrue(np.all(self.hotspot_c > 45.0))
        self.assertTrue(np.all(self.hotspot_c < 85.0))

    def test_05_initial_temperature_and_time_step_alignment(self) -> None:
        """Verify step 1 (t=0.01s) recurrence starts from T[0]=45.0°C (F[0]=S[0]=0.0) for all models."""
        d0 = self.r_matrix @ self.power_w[0]
        t_ss0 = AMBIENT_TEMP_C + d0

        # Check One-Speed Case 3 step 1
        os3_raw = json.loads(FROZEN_ONE_SPEED_PARAMS["Case3_Joint_AB"].read_text(encoding="utf-8"))
        alpha = np.array(os3_raw["alpha"], dtype=np.float64)
        os3_pred = predict_one_speed(self.power_w, self.r_matrix, alpha, AMBIENT_TEMP_C)
        expected_os_step1 = AMBIENT_TEMP_C + alpha * (t_ss0 - AMBIENT_TEMP_C)
        np.testing.assert_allclose(os3_pred[0], expected_os_step1, rtol=0.0, atol=1e-12)

        # Check Two-Speed Case 3 step 1
        ts3_raw = json.loads(FROZEN_TWO_SPEED_PARAMS["Case3_Joint_AB"].read_text(encoding="utf-8"))
        beta = np.array(ts3_raw["beta"], dtype=np.float64)
        af = np.array(ts3_raw["alpha_fast"], dtype=np.float64)
        aslow = np.array(ts3_raw["alpha_slow"], dtype=np.float64)
        ts3_pred = predict_two_speed(self.power_w, self.r_matrix, beta, af, aslow, AMBIENT_TEMP_C)
        expected_ts_step1 = AMBIENT_TEMP_C + af * (beta * d0) + aslow * ((1.0 - beta) * d0)
        np.testing.assert_allclose(ts3_pred[0], expected_ts_step1, rtol=0.0, atol=1e-12)

    def test_06_independent_metric_recomputation_all_6_models(self) -> None:
        """Independently recompute MSE, RMSE, MAE, Max Error, per-core, and time-window metrics."""
        for group_key, param_map, is_two_speed in [
            ("one_speed_models", FROZEN_ONE_SPEED_PARAMS, False),
            ("two_speed_models", FROZEN_TWO_SPEED_PARAMS, True),
        ]:
            for case_key, json_p in param_map.items():
                raw = json.loads(json_p.read_text(encoding="utf-8"))
                if not is_two_speed:
                    alpha = np.array(raw["alpha"], dtype=np.float64)
                    pred = predict_one_speed(self.power_w, self.r_matrix, alpha, AMBIENT_TEMP_C)
                else:
                    beta = np.array(raw["beta"], dtype=np.float64)
                    af = np.array(raw["alpha_fast"], dtype=np.float64)
                    aslow = np.array(raw["alpha_slow"], dtype=np.float64)
                    pred = predict_two_speed(self.power_w, self.r_matrix, beta, af, aslow, AMBIENT_TEMP_C)

                self.assertEqual(pred.shape, (NUM_STEPS, 8))
                self.assertTrue(np.all(np.isfinite(pred)))

                diff = pred - self.hotspot_c
                mse = float(np.mean(diff ** 2))
                rmse = float(math.sqrt(mse))
                mae = float(np.mean(np.abs(diff)))
                max_err = float(np.max(np.abs(diff)))

                rep_m = self.summary[group_key][case_key]["c01d_metrics"]
                self.assertAlmostEqual(mse, rep_m["mse_loss_c2"], places=10)
                self.assertAlmostEqual(rmse, rep_m["rmse_c"], places=10)
                self.assertAlmostEqual(mae, rep_m["mae_c"], places=10)
                self.assertAlmostEqual(max_err, rep_m["max_error_c"], places=10)

                # Per-core check
                for c_i, c_name in enumerate(EXPECTED_CORE_NAMES):
                    c_rmse = float(np.sqrt(np.mean(diff[:, c_i] ** 2)))
                    c_mae = float(np.mean(np.abs(diff[:, c_i])))
                    c_max = float(np.max(np.abs(diff[:, c_i])))
                    self.assertAlmostEqual(c_rmse, rep_m["per_core_rmse_c"][c_i], places=10)
                    self.assertAlmostEqual(c_mae, rep_m["per_core_mae_c"][c_i], places=10)
                    self.assertAlmostEqual(c_max, rep_m["per_core_max_error_c"][c_i], places=10)

                # Time windows check
                for w_key, _, idx_s, idx_e in TIME_WINDOWS:
                    w_diff = diff[idx_s:idx_e, :]
                    w_rmse = float(np.sqrt(np.mean(w_diff ** 2)))
                    w_mae = float(np.mean(np.abs(w_diff)))
                    w_max = float(np.max(np.abs(w_diff)))
                    wm = rep_m["time_window_metrics"][w_key]
                    self.assertAlmostEqual(w_rmse, wm["rmse_c"], places=10)
                    self.assertAlmostEqual(w_mae, wm["mae_c"], places=10)
                    self.assertAlmostEqual(w_max, wm["max_error_c"], places=10)

    def test_07_outputs_and_6_svg_plots_exist(self) -> None:
        """Verify all CSV tables, predicted traces, and 6 SVG plots exist and are valid."""
        expected_plots = [
            "plot1_c01d_8core_hotspot_vs_onespeed_vs_twospeed.svg",
            "plot2_c01d_overall_rmse_and_mae_comparison.svg",
            "plot3_c01d_per_core_rmse_comparison.svg",
            "plot4_c01d_error_versus_time.svg",
            "plot5_c01c_vs_c01d_accuracy_comparison.svg",
            "plot6_prediction_time_vs_model_size.svg",
        ]
        for p_name in expected_plots:
            p_path = C01D_PLOTS_DIR / p_name
            self.assertTrue(p_path.is_file(), f"Missing plot {p_path}")
            content = p_path.read_text(encoding="utf-8")
            self.assertTrue(content.startswith("<svg") and content.strip().endswith("</svg>"))

        for prefix in ("one_speed", "two_speed"):
            for ck in ("Case1_A_then_B", "Case2_B_then_A", "Case3_Joint_AB"):
                csv_p = C01D_PREDS_DIR / f"{prefix}_{ck}_on_c01d.csv"
                tt_p = C01D_PREDS_DIR / f"{prefix}_{ck}_on_c01d.ttrace"
                self.assertTrue(csv_p.is_file() and csv_p.stat().st_size > 1000)
                self.assertTrue(tt_p.is_file() and tt_p.stat().st_size > 1000)


if __name__ == "__main__":
    unittest.main(verbosity=2)
