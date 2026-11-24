#!/usr/bin/env python3
"""
Checkpoint 2 Unit & Compatibility Test Suite (Stage C Step 7).

Tests:
  - Variable-N arrays using synthetic fixtures (N = 4, 6, 8, 10)
  - Parameter counts & raw float64 storage bytes
  - Initial temperature (45.0 °C) & temperature update equations
  - Stage A R-matrix loading & strict order/shape error detection
  - Non-numeric core ordering (Style_3/fp_001) & permuted Big-core IDs (Style_2/fp_003)
  - Variable passive-block counts (1, 9, 10)
  - Exact .ptrace column ordering, 200 rows, Big/Little power ranges, 0 W FILL blocks
  - Kelvin/Celsius conversion
  - Deterministic workload generation (seeds 20261121, 20261122, 20261123)
  - Physical parameter constraints & analytical gradient verification
  - Exact numerical compatibility (atol <= 1e-12) against original Stage C 8-core predictors
"""

import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

PILOT_ROOT = Path("/home/pardhu/temperature_project/stage_c/transient/multi_floorplan_pilot")
PROJECT_ROOT = Path("/home/pardhu/temperature_project")
DATASET_2D_DIR = PROJECT_ROOT / "dataset/Sample_dataset/2D_floorplans"

sys.path.insert(0, str(PILOT_ROOT / "generalized_models"))

from calibration import (
    calibrate_one_speed_joint,
    calibrate_two_speed_joint,
    one_speed_loss_and_grad_log_tau,
    single_core_two_speed_loss_and_grad_uvw,
)
from floorplan_metadata import (
    AMBIENT_TEMP_C,
    KELVIN_OFFSET,
    load_floorplan_spec,
    load_resistance_matrix_for_cores,
    parse_ptrace_for_spec,
    parse_ttrace_celsius_for_spec,
)
from transient_models import (
    GeneralizedOneSpeedModel,
    GeneralizedTwoSpeedModel,
)
from workload_generator import (
    FLOORPLAN_TAGS,
    NUM_STEPS,
    SIMULATIONS_ROOT,
    WORKLOAD_C_SEEDS,
    build_workload_c_matrix,
)


def make_synthetic_r_matrix(n: int) -> np.ndarray:
    """Create a synthetic symmetric positive-definite thermal resistance matrix for unit tests only."""
    idx = np.arange(n, dtype=np.float64)
    dist = np.abs(idx[:, None] - idx[None, :])
    return 1.5 * np.eye(n) + 0.4 * np.exp(-0.35 * dist)


class TestGeneralizedMultiFloorplanPilot(unittest.TestCase):
    def test_01_variable_n_parameter_counts_and_sizes(self) -> None:
        """Verify parameter counts and raw float64 byte sizes for synthetic N = 4, 6, 8, 10."""
        expected = {
            4: (4, 20, 160, 12, 28, 224),
            6: (6, 42, 336, 18, 54, 432),
            8: (8, 72, 576, 24, 88, 704),
            10: (10, 110, 880, 30, 130, 1040),
        }
        for n, (os_t, os_tot, os_b, ts_t, ts_tot, ts_b) in expected.items():
            names = tuple(f"SynthCore_{i}" for i in range(n))
            r_mat = make_synthetic_r_matrix(n)
            m1 = GeneralizedOneSpeedModel.from_tau(
                r_matrix=r_mat,
                tau_seconds=np.full(n, 5.0),
                core_names=names,
            )
            m2 = GeneralizedTwoSpeedModel.from_physical_params(
                r_matrix=r_mat,
                beta=np.full(n, 0.15),
                tau_fast_seconds=np.full(n, 0.01),
                tau_slow_seconds=np.full(n, 40.0),
                core_names=names,
            )
            self.assertEqual(m1.num_cores, n)
            self.assertEqual(m1.transient_param_count, os_t)
            self.assertEqual(m1.total_param_count, os_tot)
            self.assertEqual(m1.raw_float64_bytes, os_b)

            self.assertEqual(m2.num_cores, n)
            self.assertEqual(m2.transient_param_count, ts_t)
            self.assertEqual(m2.total_param_count, ts_tot)
            self.assertEqual(m2.raw_float64_bytes, ts_b)

            p_seq = np.full((50, n), 10.0, dtype=np.float64)
            y1 = m1.predict_sequence_c(p_seq)
            y2 = m2.predict_sequence_c(p_seq)
            self.assertEqual(y1.shape, (50, n))
            self.assertEqual(y2.shape, (50, n))
            self.assertTrue(np.all(np.isfinite(y1)) and np.all(np.isfinite(y2)))

    def test_02_initial_temperature_and_step_equations(self) -> None:
        """Verify T[0]=45°C and exact analytical update equations for synthetic N=6."""
        n = 6
        names = tuple(f"C_{i}" for i in range(n))
        r_mat = make_synthetic_r_matrix(n)
        tau = np.linspace(2.0, 7.0, n)
        beta = np.linspace(0.10, 0.25, n)
        tf = np.linspace(0.005, 0.02, n)
        ts = np.linspace(25.0, 50.0, n)

        m1 = GeneralizedOneSpeedModel.from_tau(r_mat, tau, names)
        m2 = GeneralizedTwoSpeedModel.from_physical_params(r_mat, beta, tf, ts, names)
        p = np.linspace(5.0, 18.0, n).reshape(1, n)

        d0 = r_mat @ p[0]
        expected_1 = AMBIENT_TEMP_C + (1.0 - np.exp(-0.01 / tau)) * d0
        np.testing.assert_allclose(m1.predict_sequence_c(p)[0], expected_1, rtol=0.0, atol=1e-13)

        expected_2 = (
            AMBIENT_TEMP_C
            + (1.0 - np.exp(-0.01 / tf)) * (beta * d0)
            + (1.0 - np.exp(-0.01 / ts)) * ((1.0 - beta) * d0)
        )
        np.testing.assert_allclose(m2.predict_sequence_c(p)[0], expected_2, rtol=0.0, atol=1e-13)

    def test_03_physical_constraints_enforced(self) -> None:
        """Verify invalid physical parameters raise ValueError loudly."""
        n = 4
        names = ("A", "B", "C", "D")
        r_mat = make_synthetic_r_matrix(n)
        with self.assertRaises(ValueError):
            GeneralizedOneSpeedModel.from_tau(r_mat, np.array([1.0, -0.5, 2.0, 3.0]), names)
        with self.assertRaises(ValueError):
            GeneralizedTwoSpeedModel.from_physical_params(
                r_mat, np.array([0.0, 0.2, 0.2, 0.2]), np.full(n, 0.01), np.full(n, 10.0), names
            )
        with self.assertRaises(ValueError):
            GeneralizedTwoSpeedModel.from_physical_params(
                r_mat, np.full(n, 0.2), np.array([10.0, 0.01, 0.01, 0.01]), np.full(n, 10.0), names
            )

    def test_04_approved_floorplans_geometry_and_ordering(self) -> None:
        """Verify geometry, Big/Little mapping, non-numeric order, passive counts, and R-matrix alignment."""
        specs = {
            name: load_floorplan_spec(DATASET_2D_DIR / name, name)
            for name in FLOORPLAN_TAGS
        }

        # Style_2/fp_003: Big cores are Core_6_L0 and Core_7_L0; 1 FILL block
        s2 = specs["Style_2/fp_003"]
        self.assertEqual(s2.num_active_cores, 8)
        self.assertEqual(s2.num_passive_blocks, 1)
        self.assertEqual(
            [b.name for b in s2.active_cores if b.core_type == "Big"],
            ["Core_6_L0", "Core_7_L0"],
        )
        self.assertEqual(
            [b.name for b in s2.active_cores if b.core_type == "Little"],
            ["Core_0_L0", "Core_1_L0", "Core_2_L0", "Core_3_L0", "Core_4_L0", "Core_5_L0"],
        )

        # Style_3/fp_001: non-numeric .flp ordering; 9 FILL blocks
        s3 = specs["Style_3/fp_001"]
        self.assertEqual(s3.num_active_cores, 8)
        self.assertEqual(s3.num_passive_blocks, 9)
        self.assertEqual(
            s3.active_core_names,
            ("Core_0_L0", "Core_2_L0", "Core_1_L0", "Core_3_L0", "Core_4_L0", "Core_5_L0", "Core_6_L0", "Core_7_L0"),
        )

        # Style_4/fp_007: 10 FILL blocks, 14x14 mm die
        s4 = specs["Style_4/fp_007"]
        self.assertEqual(s4.num_active_cores, 8)
        self.assertEqual(s4.num_passive_blocks, 10)
        self.assertAlmostEqual(s4.die_width_m * 1e3, 14.0, places=5)
        self.assertAlmostEqual(s4.die_height_m * 1e3, 14.0, places=5)

        # Fail-loudly check on wrong core ordering for R matrix
        wrong_order = tuple(sorted(s3.active_core_names))
        self.assertNotEqual(wrong_order, s3.active_core_names)
        with self.assertRaises(ValueError):
            load_resistance_matrix_for_cores(s3.r_matrix_path, wrong_order)

    def test_05_generated_workloads_and_determinism(self) -> None:
        """Verify all 9 generated .ptrace files have 200 rows, exact column order, valid power bounds, and 0 W FILL."""
        for full_name, tag in FLOORPLAN_TAGS.items():
            spec = load_floorplan_spec(DATASET_2D_DIR / full_name, full_name)
            sim_base = SIMULATIONS_ROOT / tag
            paths = {
                "A": sim_base / "workload_a_constant" / f"{tag}_a_constant.ptrace",
                "B": sim_base / "workload_b_dynamic" / f"{tag}_b_dynamic.ptrace",
                "C": sim_base / "workload_c_validation" / f"{tag}_c_validation.ptrace",
            }
            for w_key, p_path in paths.items():
                self.assertTrue(p_path.is_file(), f"Missing {p_path}")
                p_mat = parse_ptrace_for_spec(p_path, spec, expected_steps=NUM_STEPS)
                self.assertEqual(p_mat.shape, (NUM_STEPS, spec.num_active_cores))
                for c_idx, blk in enumerate(spec.active_cores):
                    lo, hi = blk.power_range_w
                    self.assertTrue(
                        np.all((p_mat[:, c_idx] >= lo) & (p_mat[:, c_idx] <= hi)),
                        f"Power out of range [{lo}, {hi}] for {full_name} {w_key} {blk.name}",
                    )

            # Verify determinism of Workload C
            regen_c, _ = build_workload_c_matrix(spec, seed=WORKLOAD_C_SEEDS[full_name])
            active_cols = [i for i, b in enumerate(spec.blocks) if not b.is_fill]
            parsed_c = parse_ptrace_for_spec(paths["C"], spec, expected_steps=NUM_STEPS)
            np.testing.assert_allclose(parsed_c, regen_c[:, active_cols], rtol=0.0, atol=1e-12)

    def test_06_kelvin_to_celsius_parsing_on_reference_c01d(self) -> None:
        """Verify parse_ttrace_celsius_for_spec on Style_1/fp_001 C-01D trace."""
        spec_ref = load_floorplan_spec(DATASET_2D_DIR / "Style_1/fp_001", "Style_1/fp_001")
        ttrace_c01d = PROJECT_ROOT / "stage_c/transient/simulations/c01d/c01d_independent.ttrace"
        tk, tc = parse_ttrace_celsius_for_spec(ttrace_c01d, spec_ref, expected_steps=200)
        self.assertEqual(tk.shape, (200, 8))
        np.testing.assert_allclose(tc, tk - KELVIN_OFFSET, rtol=0.0, atol=1e-12)

    def test_07_analytical_gradients_and_synthetic_calibration_n4(self) -> None:
        """Verify analytical gradients against finite differences and test variable-N calibration on synthetic N=4."""
        n = 4
        names = tuple(f"SC_{i}" for i in range(n))
        r_mat = make_synthetic_r_matrix(n)
        rng = np.random.default_rng(42)
        p_a = np.full((60, n), 12.0)
        p_b = rng.uniform(5.0, 15.0, size=(60, n))

        true_m2 = GeneralizedTwoSpeedModel.from_physical_params(
            r_matrix=r_mat,
            beta=np.array([0.12, 0.18, 0.14, 0.22]),
            tau_fast_seconds=np.array([0.008, 0.012, 0.010, 0.015]),
            tau_slow_seconds=np.array([30.0, 45.0, 35.0, 50.0]),
            core_names=names,
        )
        y_a = true_m2.predict_sequence_c(p_a)
        y_b = true_m2.predict_sequence_c(p_b)

        # Finite-difference check for one-speed gradient
        log_tau_test = np.log(np.array([2.0, 4.0, 6.0, 8.0]))
        tss_a = AMBIENT_TEMP_C + p_a @ r_mat.T
        _, g_ana = one_speed_loss_and_grad_log_tau(log_tau_test, tss_a, y_a)
        eps = 1e-6
        g_fd = np.zeros(n)
        for i in range(n):
            d = np.zeros(n)
            d[i] = eps
            lp, _ = one_speed_loss_and_grad_log_tau(log_tau_test + d, tss_a, y_a)
            lm, _ = one_speed_loss_and_grad_log_tau(log_tau_test - d, tss_a, y_a)
            g_fd[i] = (lp - lm) / (2.0 * eps)
        np.testing.assert_allclose(g_ana, g_fd, rtol=1e-5, atol=1e-6)

        # Finite-difference check for two-speed per-core gradient
        d_b = p_b @ r_mat.T
        uvw_test = np.array([-1.5, math.log(0.015), math.log(40.0)])
        _, g2_ana = single_core_two_speed_loss_and_grad_uvw(uvw_test, d_b[:, 0], y_b[:, 0] - AMBIENT_TEMP_C)
        g2_fd = np.zeros(3)
        for i in range(3):
            d = np.zeros(3)
            d[i] = eps
            lp, _ = single_core_two_speed_loss_and_grad_uvw(uvw_test + d, d_b[:, 0], y_b[:, 0] - AMBIENT_TEMP_C)
            lm, _ = single_core_two_speed_loss_and_grad_uvw(uvw_test - d, d_b[:, 0], y_b[:, 0] - AMBIENT_TEMP_C)
            g2_fd[i] = (lp - lm) / (2.0 * eps)
        np.testing.assert_allclose(g2_ana, g2_fd, rtol=1e-5, atol=1e-6)

        # Calibration round-trip on synthetic N=4 fixture
        fit_m1, info1 = calibrate_one_speed_joint(r_mat, names, [p_a, p_b], [y_a, y_b])
        fit_m2, info2 = calibrate_two_speed_joint(r_mat, names, [p_a, p_b], [y_a, y_b])
        self.assertTrue(info1["success"])
        self.assertTrue(info2["all_cores_success"])
        self.assertLess(info2["mean_mse_c2"], 1e-8)

    def test_08_exact_compatibility_with_original_stage_c_8core_models(self) -> None:
        """
        Compare generalized N=8 implementation against original Stage C one-speed and two-speed
        predictors using identical frozen Case 3 Joint parameters on Style_1/fp_001 C-01D.
        """
        sys.path.insert(0, str(PROJECT_ROOT / "stage_c/transient/models/one_speed"))
        from one_speed_model import OneSpeedModel
        sys.path.pop(0)
        sys.path.insert(0, str(PROJECT_ROOT / "stage_c/transient/models/two_speed"))
        from two_speed_model import TwoSpeedModel
        sys.path.pop(0)

        spec_ref = load_floorplan_spec(DATASET_2D_DIR / "Style_1/fp_001", "Style_1/fp_001")
        p_c01d = parse_ptrace_for_spec(
            PROJECT_ROOT / "stage_c/transient/simulations/c01d/c01d_independent.ptrace",
            spec_ref,
            expected_steps=200,
        )

        # Frozen Case 3 Joint parameters
        os_json = json.loads(
            (PROJECT_ROOT / "stage_c/transient/models/one_speed/parameters/case3_final_joint_AB.json").read_text()
        )
        ts_json = json.loads(
            (PROJECT_ROOT / "stage_c/transient/models/two_speed/parameters/case3_final_joint_AB.json").read_text()
        )

        orig_m1 = OneSpeedModel.from_tau(
            r_matrix=spec_ref.r_matrix,
            tau_seconds=np.array(os_json["tau_seconds"], dtype=np.float64),
            core_names=spec_ref.active_core_names,
        )
        gen_m1 = GeneralizedOneSpeedModel.from_tau(
            r_matrix=spec_ref.r_matrix,
            tau_seconds=np.array(os_json["tau_seconds"], dtype=np.float64),
            core_names=spec_ref.active_core_names,
        )
        pred_orig_1 = orig_m1.predict_sequence_c(p_c01d)
        pred_gen_1 = gen_m1.predict_sequence_c(p_c01d)
        max_diff_1 = float(np.max(np.abs(pred_orig_1 - pred_gen_1)))
        self.assertLessEqual(max_diff_1, 1e-12)

        orig_m2 = TwoSpeedModel.from_physical_params(
            r_matrix=spec_ref.r_matrix,
            beta=np.array(ts_json["beta"], dtype=np.float64),
            tau_fast_seconds=np.array(ts_json["tau_fast_seconds"], dtype=np.float64),
            tau_slow_seconds=np.array(ts_json["tau_slow_seconds"], dtype=np.float64),
            core_names=spec_ref.active_core_names,
        )
        gen_m2 = GeneralizedTwoSpeedModel.from_physical_params(
            r_matrix=spec_ref.r_matrix,
            beta=np.array(ts_json["beta"], dtype=np.float64),
            tau_fast_seconds=np.array(ts_json["tau_fast_seconds"], dtype=np.float64),
            tau_slow_seconds=np.array(ts_json["tau_slow_seconds"], dtype=np.float64),
            core_names=spec_ref.active_core_names,
        )
        pred_orig_2 = orig_m2.predict_sequence_c(p_c01d)
        pred_gen_2 = gen_m2.predict_sequence_c(p_c01d)
        max_diff_2 = float(np.max(np.abs(pred_orig_2 - pred_gen_2)))
        self.assertLessEqual(max_diff_2, 1e-12)
        print(f"\n[Compatibility] 1-Speed max|diff|={max_diff_1:.3e} °C | 2-Speed max|diff|={max_diff_2:.3e} °C")


if __name__ == "__main__":
    unittest.main(verbosity=2)
