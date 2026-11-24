# Stage C Step 7 — Checkpoint 2: Generalized Implementation & Verification Report

## 1. Scope & Safety Compliance

Checkpoint 2 implemented and unit-tested the generalized variable-$N$ one-speed and two-speed transient temperature models, core-ordering verification, calibration routines, and deterministic workload generators for the three approved Stage A floorplans:
1. `Style_2/fp_003`
2. `Style_3/fp_001`
3. `Style_4/fp_007`

*(Reference baseline: `Style_1/fp_001`)*

- **Zero HotSpot simulations** were executed.
- **Zero real-floorplan calibrations** were performed.
- **Zero files** were modified outside `stage_c/transient/multi_floorplan_pilot/`.

---

## 2. Files Created

### Generalized Core Modules (`stage_c/transient/multi_floorplan_pilot/generalized_models/`)
- `floorplan_metadata.py` — dynamic `.flp` / `_tim.flp` / `.lcf` / `thermal_matrix_*.csv` parser, geometry/overlap/boundary validator, geometry-based Big/Little classifier, strict `.ptrace` and `.ttrace` column-order mapper, and Kelvin-to-Celsius converter.
- `transient_models.py` — `GeneralizedOneSpeedModel` ($N$ transient params, $N^2 + N$ total) and `GeneralizedTwoSpeedModel` ($3N$ transient params, $N^2 + 3N$ total) with strict physical constraint enforcement (`tau > 0`, `0 < beta < 1`, `0 < tau_fast < tau_slow`).
- `calibration.py` — reusable variable-$N$ `L-BFGS-B` joint calibration with exact analytical gradients (`one_speed_loss_and_grad_log_tau` and `single_core_two_speed_loss_and_grad_uvw`).
- `workload_generator.py` — deterministic 200-step (`dt = 0.01 s`) workload generator for Workloads A (constant), B (synchronous dynamic), and C (independent seeded asynchronous held-out validation).

### Generated Power Workloads (`stage_c/transient/multi_floorplan_pilot/simulations/`)
- `style2_fp003/`:
  - `workload_a_constant/style2_fp003_a_constant.ptrace`
  - `workload_b_dynamic/style2_fp003_b_dynamic.ptrace`
  - `workload_c_validation/style2_fp003_c_validation.ptrace` (`seed = 20261121`)
  - `style2_fp003_workloads_manifest.json`
- `style3_fp001/`:
  - `workload_a_constant/style3_fp001_a_constant.ptrace`
  - `workload_b_dynamic/style3_fp001_b_dynamic.ptrace`
  - `workload_c_validation/style3_fp001_c_validation.ptrace` (`seed = 20261122`)
  - `style3_fp001_workloads_manifest.json`
- `style4_fp007/`:
  - `workload_a_constant/style4_fp007_a_constant.ptrace`
  - `workload_b_dynamic/style4_fp007_b_dynamic.ptrace`
  - `workload_c_validation/style4_fp007_c_validation.ptrace` (`seed = 20261123`)
  - `style4_fp007_workloads_manifest.json`

### Unit & Compatibility Tests (`stage_c/transient/multi_floorplan_pilot/tests/`)
- `test_generalized_pilot.py` — 8-test verification suite (`Ran 8 tests in 0.298s — OK`).

---

## 3. Generalized Model Architecture & Core-Ordering Strategy

- **Dynamic Variable-$N$ Equations** ($\Delta t = 0.01\text{ s}$, $T[0] = 45.0\text{ }^\circ\text{C}$, $D[k] = R P[k]$ with $R \in \mathbb{R}^{N\times N}$):
  - **One-Speed** ($N$ transient params; $8(N^2 + N)$ bytes):
    $$T_i[k+1] = T_i[k] + \left(1 - e^{-\Delta t / \tau_i}\right)\left(45.0 + D_i[k] - T_i[k]\right)$$
  - **Two-Speed** ($3N$ transient params; $8(N^2 + 3N)$ bytes):
    $$F_i[k+1] = F_i[k] + \left(1 - e^{-\Delta t / \tau_{\text{fast},i}}\right)\left(\beta_i D_i[k] - F_i[k]\right)$$
    $$S_i[k+1] = S_i[k] + \left(1 - e^{-\Delta t / \tau_{\text{slow},i}}\right)\left((1 - \beta_i) D_i[k] - S_i[k]\right)$$
    $$T_i[k+1] = 45.0 + F_i[k+1] + S_i[k+1]$$
- **Strict Core-Ordering & Big/Little Mapping**:
  - Core order is parsed directly from `*_layer_0.flp` without sorting (`all_block_names`, `active_core_names`, `passive_block_names`).
  - Both row and column headers of `thermal_matrix_*.csv` are asserted equal to `active_core_names` (failing loudly on mismatch).
  - Big (`4.0 × 4.0 mm` $\to$ `10–20 W`) and Little (`2.0 × 2.0 mm` $\to$ `5–10 W`) types are derived strictly from `.flp` physical dimensions:
    - `Style_2/fp_003`: `Core_6_L0` and `Core_7_L0` receive Big-core power; `Core_0_L0..Core_5_L0` receive Little-core power; `FILL_0_L0` (`1` block) is `0.0 W`.
    - `Style_3/fp_001`: Columns preserve exact non-numeric `.flp` order (`Core_0_L0, Core_2_L0, Core_1_L0, Core_3_L0, ...`); `9` `FILL` blocks are `0.0 W`.
    - `Style_4/fp_007`: All `18` columns (`8` active + `10` `FILL`) preserve `.flp` order.

---

## 4. Generated Workload Details (All Verified: 200 Rows, Documented Bounds, 0 W FILL)

| Floorplan | Block Columns | Workload A (`Constant`) | Workload B (`4-Phase Sync`) | Workload C (`Async Seeded`) | Workload C Seed | Distinct States / Transitions | Chip Power Range (W) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Style_2/fp_003` | `9` (`8+1`) | `20/8 W`, `200` rows | `10/5 → 20/10 → 10/5 → 15/8 W` | Asynchronous per-core bursts/drops/holds | `20261121` | `67` / `66` | `[59.35, 85.34]` |
| `Style_3/fp_001` | `17` (`8+9`) | `20/8 W`, `200` rows | `10/5 → 20/10 → 10/5 → 15/8 W` | Asynchronous per-core bursts/drops/holds | `20261122` | `62` / `61` | `[56.63, 83.81]` |
| `Style_4/fp_007` | `18` (`8+10`) | `20/8 W`, `200` rows | `10/5 → 20/10 → 10/5 → 15/8 W` | Asynchronous per-core bursts/drops/holds | `20261123` | `69` / `68` | `[55.73, 84.88]` |

---

## 5. Unit Test & Compatibility Results

Running `python -m unittest test_generalized_pilot.py -v` passed **8/8 tests in `0.298 s`**:
1. `test_01_variable_n_parameter_counts_and_sizes`: Verified parameter counts and raw `float64` sizes on synthetic fixtures for $N = 4$ (`160 B / 224 B`), $N = 6$ (`336 B / 432 B`), $N = 8$ (`576 B / 704 B`), and $N = 10$ (`880 B / 1040 B`).
2. `test_02_initial_temperature_and_step_equations`: Verified $T[0] = 45.0\text{ }^\circ\text{C}$ and exact step-1 analytical update equations on synthetic $N=6$.
3. `test_03_physical_constraints_enforced`: Verified `ValueError` on $\tau \le 0$, $\beta \notin (0, 1)$, and $\tau_{\text{slow}} \le \tau_{\text{fast}}$.
4. `test_04_approved_floorplans_geometry_and_ordering`: Verified `Style_2/fp_003` (`Core_6/7` Big, `1` FILL), `Style_3/fp_001` (non-numeric order, `9` FILL), `Style_4/fp_007` (`10` FILL, `14×14 mm`), and fail-loudly on mismatched $R$-matrix order.
5. `test_05_generated_workloads_and_determinism`: Verified all 9 `.ptrace` files have 200 rows, exact `.flp` column headers, valid Big/Little bounds, `0.0 W` on all `FILL` blocks, and deterministic seed reproduction.
6. `test_06_kelvin_to_celsius_parsing_on_reference_c01d`: Verified `parse_ttrace_celsius_for_spec` on `Style_1/fp_001` `C-01D` reference trace.
7. `test_07_analytical_gradients_and_synthetic_calibration_n4`: Verified analytical gradients vs. central finite differences (`rtol=1e-5`) and calibration convergence on a synthetic $N=4$ fixture (`mean_mse < 1e-8`).
8. `test_08_exact_compatibility_with_original_stage_c_8core_models`: Compared `GeneralizedOneSpeedModel` and `GeneralizedTwoSpeedModel` against the original Stage C `OneSpeedModel` and `TwoSpeedModel` using identical frozen `Case 3 Joint` parameters on `Style_1/fp_001` `C-01D`:
   - **One-Speed max $|\Delta T|$**: **`0.000e+00 °C`**
   - **Two-Speed max $|\Delta T|$**: **`0.000e+00 °C`**
