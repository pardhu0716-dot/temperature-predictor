# Stage C Step 7 — Checkpoint 3 Convergence Audit & Repair Report

## 1. Audited Anomaly

During Checkpoint 3 verification, `test_03_frozen_calibrated_models_and_constraints` failed solely on `Style_2/fp_003`, `Core_4_L0` in `style2_fp003_two_speed_joint_AB.json`:
- **Optimizer**: SciPy `L-BFGS-B` (`ftol = 1e-11`, `gtol = 1e-9`, `maxiter = 2000`, `maxfun = 10000`)
- **Original Status**: `status = 2`, `success = False`, `message = "ABNORMAL: "` (line search could not reduce objective further due to floating-point rounding)
- **Original Metrics**: `nit = 34`, `nfev = 82`, `MSE = 0.602067494414100 °C²`, `max|g| = 6.112e-7`
- **All other 23 two-speed cores** across `Style_2/fp_003`, `Style_3/fp_001`, and `Style_4/fp_007` converged cleanly (`status = 0`, `success = True`).

---

## 2. Diagnostic Findings & Root Cause

Running `calibrations/audit_core4_convergence.py` on **Workloads A and B only** established:

1. **Analytical Gradient Is Exact**:
   - Analytical gradient at saved `(u, v, w)`: `[+6.11150067e-07, +1.20698126e-08, -9.64225757e-08]`
   - Central finite-difference gradient ($\epsilon = 10^{-6}$): `[+6.11399820e-07, +1.01585407e-08, -9.89208715e-08]`
   - **Maximum discrepancy**: `2.498e-09` (no gradient bug).
2. **No Boundary Effect & Strictly Convex Local Minimum**:
   - Parameters are strictly interior: `u = -1.5434` in `[-9.21, +9.21]`, `v = -5.0420` in `[-9.21, +4.61]`, `w = +3.6709` in `[-9.21, +8.52]`.
   - Finite-difference Hessian eigenvalues are all strictly positive: `[0.3667, 3.0649, 450.0658]` (condition number `1227.32`).
3. **Exact Root Cause (Multi-Start Selector Tie-Break Bug)**:
   - Inspecting all 6 deterministic multi-start `L-BFGS-B` runs on `Core_4_L0` revealed that **5 of the 6 starts converged cleanly (`status = 0, success = True`)** to the exact same global minimum (`MSE = 0.6020674944141xx`):

| Start Index | Init $(\beta, \tau_{\text{fast}}, \tau_{\text{slow}})$ | `success` | `status` | `nit` / `nfev` | Final MSE ($^\circ\text{C}^2$) | `max|g|` | Termination Message |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `0` | `(0.15, 0.020, 100.0)` | `True` | `0` | `20 / 22` | `0.602067494414120` | `2.985e-06` | `CONVERGENCE: RELATIVE REDUCTION OF F <= FACTR*EPSMCH` |
| `1` | `(0.10, 0.005,  50.0)` | `True` | `0` | `18 / 23` | `0.602067494414111` | `7.268e-08` | `CONVERGENCE: RELATIVE REDUCTION OF F <= FACTR*EPSMCH` |
| **`2`** | **`(0.15, 0.008, 120.0)`** | **`True`** | **`0`** | **`25 / 28`** | **`0.602067494414104`** | **`3.137e-09`** | **`CONVERGENCE: RELATIVE REDUCTION OF F <= FACTR*EPSMCH`** |
| `3` | `(0.20, 0.015, 150.0)` | `True` | `0` | `20 / 24` | `0.602067494414106` | `1.382e-08` | `CONVERGENCE: RELATIVE REDUCTION OF F <= FACTR*EPSMCH` |
| `4` *(orig)* | `(0.25, 0.050, 200.0)` | `False` | `2` | `34 / 82` | `0.602067494414100` | `6.112e-07` | `ABNORMAL: ` |
| `5` | `(0.12, 0.100,  80.0)` | `True` | `0` | `19 / 23` | `0.602067494414105` | `1.761e-08` | `CONVERGENCE: RELATIVE REDUCTION OF F <= FACTR*EPSMCH` |

   - Because the multi-start selector in `generalized_models/calibration.py` compared only `res.fun < best_res.fun` without preferring converged (`success = True`) solutions over failed (`success = False`) ones, Start 4 (`status = 2`, `max|g| = 6.11e-7`) overwrote Start 2 (`status = 0`, `max|g| = 3.14e-9`) solely due to **`4 × 10⁻¹⁵ °C²`** of floating-point rounding noise.

---

## 3. Repair Actions & Before/After Comparison

1. **Archived Original Artifact**:
   - Copied original `style2_fp003_two_speed_joint_AB.json` to `calibrations/archived_pre_repair/style2_fp003_two_speed_joint_AB_pre_repair.json` (verified `SHA-256: d5376f8d17453e8868249c9af809d69452205ea2d214c6d1136b119ce1086625`).
2. **Fixed Multi-Start Selector & Repaired `Core_4_L0` Only**:
   - Updated `generalized_models/calibration.py` so multi-start selection prefers converged runs (`res.success == True`) over non-converged runs (`res.success == False`) without altering any stopping tolerance (`ftol = 1e-11`, `gtol = 1e-9`).
   - Ran `calibrations/repair_core4_only.py` on **Workloads A and B only**, updating **only `Core_4_L0`** (`Style_2/fp_003`) to the cleanly converged deterministic Start 2 solution; all other `23/24` two-speed cores remain bit-for-bit identical.

| Quantity (`Style_2/fp_003`, `Core_4_L0`) | Pre-Repair (Archived Start 4) | Post-Repair (Frozen Start 2) | Absolute Difference |
| :--- | :---: | :---: | :---: |
| Optimizer `status` / `success` | `2` / `False` | **`0` / `True`** | Resolved |
| `max_grad_abs` | `6.112e-07` | **`3.137e-09`** | **$195\times$ smaller gradient** |
| Core Training MSE ($^\circ\text{C}^2$) | `0.602067494414100` | `0.602067494414104` | `+4.0e-15 °C²` (machine epsilon) |
| $\beta$ | `0.1760400216` | `0.1760400216` | `< 1e-10` |
| $\tau_{\text{fast}}$ (s) | `0.0064605559` | `0.0064605559` | `< 1e-10 s` |
| $\tau_{\text{slow}}$ (s) | `39.29441698` | `39.29441702` | `+4.0e-8 s` |
| `Style_2/fp_003` Combined A+B RMSE ($^\circ\text{C}$) | `0.743220` | `0.743220` | `0.000000 °C` |

---

## 4. Designated Frozen Model & Updated SHA-256 Hashes for Checkpoint 4

- **Designated Frozen File (Updated Atomically)**:
  - `calibrations/style2_fp003_two_speed_joint_AB.json`
  - **New SHA-256**: `8f36c05006fd29efdc464a56f41927df10407c4e94cd7515c47ea9effd5d0fdb`
  - **Archived Pre-Repair SHA-256**: `d5376f8d17453e8868249c9af809d69452205ea2d214c6d1136b119ce1086625`
- **All Other 5 Frozen Model Files**: Unchanged bit-for-bit.

---

## 5. Verification Suite Results & Recommendation

- **Complete Verification Suite (`test_generalized_pilot.py` + `test_checkpoint3.py`)**: **`12/12` PASSED** (`Ran 12 tests in 0.246s — OK`), with zero test modifications and `0.000e+00 °C` compatibility difference against original Stage C 8-core predictors.
- **Recommendation**: All 9 HotSpot simulations and all 6 frozen models (`24/24` two-speed cores and `24/24` one-speed cores) are verified, cleanly converged (`status = 0, success = True`), and free of validation leakage. **Ready to proceed to Checkpoint 4 (Frozen Unseen Validation on Workload C) upon approval.**
