# Stage C Step 7 — Checkpoint 3 Recovery & Completion Report

## 1. Original Execution State Discovered After Laptop Shutdown

Following the unexpected battery-depletion shutdown during `task-351`, a read-only audit (`inspect_recovery_state.py`) of `stage_c/transient/multi_floorplan_pilot/` confirmed:
- **Active HotSpot processes**: None running (`0` processes).
- **Calibrations / Plots**: None had started yet (`calibrations/` contained only `run_checkpoint3_simulations.py` and `calibrate_checkpoint3.py`; `plots/` was empty).
- **Simulation State Across the 9 Runs**:
  - **`4` simulations were `COMPLETE AND VERIFIED`** (exit code `0`, `"Simulation complete."` in log, non-empty `.steady`, 200 valid Kelvin rows matching `.flp` column ordering, SHA-256 verified):
    1. `Style_2/fp_003` — `A_constant` (`1574.66 s`)
    2. `Style_2/fp_003` — `B_dynamic` (`1886.72 s`)
    3. `Style_2/fp_003` — `C_validation` (`1843.21 s`)
    4. `Style_3/fp_001` — `A_constant` (`1398.96 s`)
  - **`1` simulation was `INCOMPLETE OR CORRUPTED`**:
    5. `Style_3/fp_001` — `B_dynamic`: truncated `.ttrace` (`138` lines = `1` header + `137` data rows), no `.steady`, no `_hotspot.log`. Its partial `.ttrace` was preserved as `style3_fp001_b_dynamic_interrupted_partial.ttrace` before rerunning.
  - **`4` simulations were `NOT STARTED`**:
    6. `Style_3/fp_001` — `C_validation`
    7. `Style_4/fp_007` — `A_constant`
    8. `Style_4/fp_007` — `B_dynamic`
    9. `Style_4/fp_007` — `C_validation`

## 2. Recovery Summary

- **Simulations recovered without rerunning**: **`4`** (`Style_2/fp_003` A, B, C; `Style_3/fp_001` A)
- **Simulations rerun / newly executed sequentially**: **`5`** (`Style_3/fp_001` B, C; `Style_4/fp_007` A, B, C)
- **Final status of all 9 simulations**: **`9/9 COMPLETE AND VERIFIED`** (`exit_code = 0`, `200` rows, exact `.flp` column ordering, finite Kelvin $\to$ Celsius conversion, atomic `*.completed.json` markers written).

## 3. Final Status & Runtime of All 9 HotSpot Simulations

| Floorplan | Workload | Recovery Action | Exit Code | Runtime (s) | Active Temp Range ($^\circ\text{C}$) | Verified `.ttrace` SHA-256 |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| `Style_2/fp_003` | `A_constant` | Recovered (Skipped) | `0` | `1574.66` | `[55.00, 69.55]` | `93722f69eb00176b...` |
| `Style_2/fp_003` | `B_dynamic` | Recovered (Skipped) | `0` | `1886.72` | `[50.08, 72.43]` | `bb3448eb64a34d8b...` |
| `Style_2/fp_003` | `C_validation` | Recovered (Skipped) | `0` | `1843.21` | `[51.43, 71.08]` | `f19500060eaae111...` |
| `Style_3/fp_001` | `A_constant` | Recovered (Skipped) | `0` | `1398.96` | `[53.51, 64.24]` | `73038280c91f3023...` |
| `Style_3/fp_001` | `B_dynamic` | Rerun (Partial Preserved) | `0` | `579.38` | `[49.30, 66.22]` | `7075e820ef4e09f8...` |
| `Style_3/fp_001` | `C_validation` | Executed (New) | `0` | `536.25` | `[50.43, 65.79]` | `d7bdcaaca111217e...` |
| `Style_4/fp_007` | `A_constant` | Executed (New) | `0` | `210.96` | `[54.84, 64.55]` | `a42654fbc5805f8a...` |
| `Style_4/fp_007` | `B_dynamic` | Executed (New) | `0` | `213.69` | `[50.04, 66.11]` | `b2cedc6ac9b18203...` |
| `Style_4/fp_007` | `C_validation` | Executed (New) | `0` | `209.69` | `[50.90, 65.19]` | `ccd42955bdb327bc...` |

## 4. Calibration Results (Training on Workloads A + B Only)

All six models (1-Speed and 2-Speed for each of the 3 floorplans) were calibrated independently using **only** Workloads A and B (`C` was never loaded into calibration).

| Floorplan | One-Speed Combined A+B RMSE ($^\circ\text{C}$) | Two-Speed Combined A+B RMSE ($^\circ\text{C}$) | Improvement Factor | One-Speed Size (with $R$) | Two-Speed Size (with $R$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Style_2/fp_003` | `8.4938` | **`0.7432`** | **$11.43\times$** | `576 B` (`72` params) | `704 B` (`88` params) |
| `Style_3/fp_001` | `6.4072` | **`0.6290`** | **$10.19\times$** | `576 B` (`72` params) | `704 B` (`88` params) |
| `Style_4/fp_007` | `6.2074` | **`0.6259`** | **$9.92\times$** | `576 B` (`72` params) | `704 B` (`88` params) |

## 5. Frozen Parameter Files & SHA-256 Hashes

- `calibrations/style2_fp003_one_speed_joint_AB.json` — `f1722c6109d167401d248ea33cb121facb0a1053392baa64aa1427254b524630`
- `calibrations/style2_fp003_two_speed_joint_AB.json` — `d5376f8d17453e8868249c9af809d69452205ea2d214c6d1136b119ce1086625`
- `calibrations/style3_fp001_one_speed_joint_AB.json` — `938aaa80396815f0ec52e02131418d045ca92f22d966abdec56a4ddd2bd4403f`
- `calibrations/style3_fp001_two_speed_joint_AB.json` — `6914b14f00ff249886bfb95363bc74a012786c813c9193efaaa7d44db760c3e8`
- `calibrations/style4_fp007_one_speed_joint_AB.json` — `ff5a141dd7049b63d8f2202fbf2dc82a7f0e22890e97fcb656c17ea3e44b6180`
- `calibrations/style4_fp007_two_speed_joint_AB.json` — `6fcd8d3f4aa9ef9ba67b9611b30df5fc072c7f86a73d84ce9d042329efcc438b`

## 6. Verification Test Results & Reported Failure

Running `python -m unittest test_generalized_pilot.py test_checkpoint3.py -v`:
- **Checkpoint 2 (`test_generalized_pilot.py`)**: **`8/8` PASSED**
- **Checkpoint 3 (`test_checkpoint3.py`)**: **`3/4` PASSED, `1` FAILED (`test_03_frozen_calibrated_models_and_constraints`)**
  - **Root Cause Investigated**: In `style2_fp003_two_speed_joint_AB.json`, `Core_4_L0` terminated at iteration `34` (`nfev = 82`) with `status = 2` (`success = false`) and `max_grad_abs = 6.11e-7` (`mse = 0.6021 °C²`, `RMSE = 0.7759 °C`). Because `max_grad_abs < 1e-6`, `L-BFGS-B` hit floating-point line-search precision against `ftol = 1e-11` near the flat $\tau_{\text{slow}}$ minimum. All other `23/24` two-speed cores and all `3/3` one-speed models converged with `status = 0, success = true`, and **all `24/24` cores satisfy every physical constraint** ($0 < \beta_i < 1$, $0 < \tau_{\text{fast},i} < \tau_{\text{slow},i}$).
  - Per instructions, the test was **not** altered or bypassed, and the failure is reported accurately here and in `CHECKPOINT3_SIMULATION_AND_CALIBRATION.md`.
