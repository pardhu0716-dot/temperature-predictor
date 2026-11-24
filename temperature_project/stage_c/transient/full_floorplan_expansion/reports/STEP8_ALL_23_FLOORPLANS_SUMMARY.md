# Stage C — Step 8: Consolidated All-23 Floorplans Transient Validation Summary

## 1. Executive Summary

All **23 original Stage A 2D floorplans** (`184` active cores total across `Style_1`, `Style_2`, `Style_3`, and `Style_4`) have been simulated in HotSpot 6.0 ($64\times64$ grid mode, `200` steps, $\Delta t = 0.01\text{ s}$, `2.00 s` horizon), calibrated independently on Workloads A + B using each floorplan's fixed Stage A $8\times8$ resistance matrix $R$, frozen with SHA-256 verification, and evaluated on independent held-out asynchronous Workload C traces.

### Headline Results Across All `23/23` Floorplans
- **100% Consistent Two-Speed Superiority**: On **23 out of 23 floorplans (`100%`)** and **184 out of 184 active cores (`100%`)**, the frozen Two-Speed (dual-RC) model substantially outperforms the One-Speed baseline on unseen asynchronous workloads:
  - **One-Speed Equal-Weight Mean Unseen RMSE**: **`6.4225 °C`** (Mean MAE: `5.2268 °C`; range `5.2698–7.8634 °C`)
  - **Two-Speed Equal-Weight Mean Unseen RMSE**: **`1.6781 °C`** (Median: `1.7004 °C`, Mean MAE: `1.3497 °C`; full range **`1.4505–1.8720 °C`** across all 23 dies!)
  - **Average RMSE Reduction**: **`73.41%`** (**`3.84×`** average improvement factor; range `3.07×–4.81×`)
- **Inference Speed & Tiny Footprint**:
  - **Median 200-Step Trajectory Inference Latency**: **`405.91 µs`** (`~2.03 µs/step`) in pure Python/NumPy — sub-millisecond across all 23 floorplans.
  - **Raw `float64` Parameter Storage**: **`704 bytes`** per floorplan (`88` params: `64` fixed Stage A $R$ + `24` transient parameters), only `+128 bytes` (`+22.2%`) over One-Speed (`576 bytes`).
- **Total HotSpot Ground-Truth Simulation Compute**: **`39,395.75 seconds` (`10.94 hours`)** across `69` verified 200-step grid simulations (`23 × 3`, excluding the separate `C-01C` run on `Style_1/fp_001`).
- **Convergence & Verification**: **`100%` optimizer convergence** (`status = 0, success = True` on all `184/184` two-speed cores and `23/23` one-speed models) and **`35/35` automated verification tests PASSED**.

---

## 2. Per-Style Unseen Accuracy Breakdown (`23` Floorplans)

| Style Family | Floorplans | Die Area ($\text{mm}^2$) | `FILL` Range | 1-Spd Mean Unseen RMSE ($^\circ\text{C}$) | 2-Spd Mean Unseen RMSE ($^\circ\text{C}$) | 2-Spd Range [Min, Max] ($^\circ\text{C}$) | Mean Reduction (%) | Mean Improvement |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Style_1`** | `3` | `90–128` | `3` | `7.1888` | **`1.7553`** | `[1.7022, 1.8615]` | `75.58%` | `4.10×` |
| **`Style_2`** | `5` | `60–90` | `1–4` | `7.5032` | **`1.7216`** | `[1.6896, 1.7648]` | `77.02%` | `4.36×` |
| **`Style_3`** | `5` | `84–156` | `3–12` | `6.5512` | **`1.6093`** | `[1.4505, 1.8720]` | `75.11%` | `4.12×` |
| **`Style_4`** | `10` | `196` | `10–17` | `5.5879` | **`1.6677`** | `[1.5645, 1.7683]` | `70.11%` | `3.36×` |
| **All 23 Dies** | **`23`** | **`60–196`** | **`1–17`** | **`6.4225`** | **`1.6781`** | **`[1.4505, 1.8720]`** | **`73.41%`** | **`3.84×`** |

---

## 3. Complete 23-Floorplan Results Table

Full machine-readable tables are saved in `consolidated/all_23_floorplans_summary.csv`, `consolidated/all_23_per_core_parameters.csv` (`184` cores), `consolidated/all_23_consolidated_summary.json`, and `consolidated/all_23_unseen_rmse_comparison.svg`.

| Floorplan | Cohort | Area / FILL | HotSpot 3-Run Total (s) | 1-Spd Train A+B | 2-Spd Train A+B | 1-Spd Unseen RMSE | 2-Spd Unseen RMSE | 2-Spd MAE / Max ($^\circ\text{C}$) | Reduction (%) | Factor | 2-Spd Lat (µs) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Style_1/fp_001` | `orig_c01d` | `90 / 3` | `1413.3` | `7.9212` | `0.7620` | `7.1890` | **`1.8615`** | `1.5061 / 5.0555` | `74.11%` | `3.86×` | `512.1` |
| `Style_1/fp_002` | `step8_b2` | `99 / 3` | `1253.0` | `7.8077` | `0.7630` | `7.2018` | **`1.7022`** | `1.3386 / 5.0433` | `76.36%` | `4.23×` | `476.3` |
| `Style_1/fp_003` | `step8_b2` | `128 / 3` | `2127.2` | `7.7757` | `0.7802` | `7.1755` | **`1.7024`** | `1.3636 / 5.6226` | `76.28%` | `4.21×` | `559.5` |
| `Style_2/fp_001` | `step8_b2` | `80 / 2` | `3229.3` | `7.7602` | `0.6926` | `7.1043` | **`1.7465`** | `1.3903 / 5.1420` | `75.42%` | `4.07×` | `568.0` |
| `Style_2/fp_002` | `step8_b3` | `90 / 4` | `1598.3` | `7.6666` | `0.6670` | `7.1770` | **`1.7004`** | `1.3571 / 4.8209` | `76.31%` | `4.22×` | `405.9` |
| `Style_2/fp_003` | `step7_pilot` | `72 / 1` | `5304.6` | `8.4938` | `0.7432` | `7.8370` | **`1.7066`** | `1.3902 / 5.0598` | `78.22%` | `4.59×` | `400.8` |
| `Style_2/fp_004` | `step8_b3` | `60 / 1` | `2452.7` | `8.3474` | `0.6762` | `7.5345` | **`1.6896`** | `1.3161 / 5.6828` | `77.58%` | `4.46×` | `404.5` |
| `Style_2/fp_005` | `step8_b1` | `60 / 1` | `2243.1` | `8.5646` | `0.7006` | `7.8634` | **`1.7648`** | `1.4439 / 5.0493` | `77.56%` | `4.46×` | `411.9` |
| `Style_3/fp_001` | `step7_pilot` | `98 / 9` | `2514.6` | `6.4072` | `0.6290` | `5.8893` | **`1.5085`** | `1.2111 / 5.3578` | `74.39%` | `3.90×` | `386.3` |
| `Style_3/fp_002` | `step8_b1` | `156 / 12` | `800.5` | `6.0846` | `0.6322` | `5.7552` | **`1.8720`** | `1.4874 / 5.6734` | `67.47%` | `3.07×` | `411.4` |
| `Style_3/fp_003` | `step8_b3` | `84 / 3` | `2046.2` | `7.6729` | `0.6019` | `6.9710` | **`1.4505`** | `1.1567 / 4.2378` | `79.19%` | `4.81×` | `399.2` |
| `Style_3/fp_004` | `step8_b4` | `84 / 3` | `2910.6` | `7.7048` | `0.6174` | `7.0536` | **`1.5915`** | `1.2726 / 5.5315` | `77.44%` | `4.43×` | `434.4` |
| `Style_3/fp_005` | `step8_b4` | `84 / 3` | `4377.9` | `7.7048` | `0.6175` | `7.0869` | **`1.6239`** | `1.3130 / 5.1406` | `77.09%` | `4.36×` | `423.2` |
| `Style_4/fp_001` | `step8_b1` | `196 / 17` | `626.7` | `5.6254` | `0.5778` | `5.2698` | **`1.6424`** | `1.3319 / 4.4561` | `68.83%` | `3.21×` | `422.5` |
| `Style_4/fp_002` | `step8_b4` | `196 / 12` | `713.7` | `5.8301` | `0.6339` | `5.5216` | **`1.7683`** | `1.3931 / 5.1977` | `67.98%` | `3.12×` | `441.4` |
| `Style_4/fp_003` | `step8_b5` | `196 / 16` | `665.7` | `6.0955` | `0.6554` | `5.6407` | **`1.7453`** | `1.4016 / 4.8019` | `69.06%` | `3.23×` | `399.7` |
| `Style_4/fp_004` | `step8_b5` | `196 / 16` | `904.5` | `5.8465` | `0.6162` | `5.5102` | **`1.7030`** | `1.3966 / 4.2829` | `69.09%` | `3.24×` | `386.4` |
| `Style_4/fp_005` | `step8_b5` | `196 / 14` | `1067.5` | `5.7228` | `0.5731` | `5.4330` | **`1.7663`** | `1.4813 / 4.1920` | `67.49%` | `3.08×` | `397.2` |
| `Style_4/fp_006` | `step8_b6` | `196 / 16` | `660.2` | `6.0128` | `0.6655` | `5.5100` | **`1.5645`** | `1.2533 / 4.5655` | `71.61%` | `3.52×` | `424.3` |
| `Style_4/fp_007` | `step7_pilot` | `196 / 10` | `634.3` | `6.2074` | `0.6259` | `5.5761` | **`1.6059`** | `1.2896 / 4.7233` | `71.20%` | `3.47×` | `385.1` |
| `Style_4/fp_008` | `step8_b6` | `196 / 16` | `616.4` | `6.1228` | `0.6605` | `5.7158` | **`1.6484`** | `1.3358 / 4.6442` | `71.16%` | `3.47×` | `388.6` |
| `Style_4/fp_009` | `step8_b6` | `196 / 13` | `618.3` | `6.1498` | `0.6754` | `5.6999` | **`1.6494`** | `1.3298 / 4.7354` | `71.06%` | `3.46×` | `395.9` |
| `Style_4/fp_010` | `step8_b6` | `196 / 11` | `617.4` | `6.4409` | `0.7048` | `6.0020` | **`1.5837`** | `1.2836 / 4.3752` | `73.61%` | `3.79×` | `385.0` |

---

## 4. Technical Challenges, Shutdown Recoveries & Resolutions

1. **Step 7 Convergence Tie-Break Bug (Resolved)**: During Step 7 Checkpoint 3, `Style_2/fp_003` `Core_4_L0` picked non-converged Start 4 (`status=2`, `max|g|=6.11e-7`) over converged Start 2 (`status=0`, `max|g|=3.14e-9`) due to `4e-15` floating-point noise. Fixing the multi-start selector in `generalized_models/calibration.py` to prefer `res.success == True` resulted in **`100%` first-pass convergence across all 19 subsequent Step 8 floorplans (`152/152` two-speed cores)**.
2. **Two Unexpected Laptop Battery Shutdowns (Recovered Zero-Loss)**:
   - *Step 7 Checkpoint 3*: Recovered `4/9` verified runs without rerunning, archived the truncated `138`-line `Style_3/fp_001` B trace, and resumed only the remaining `5` runs.
   - *Step 8 Batch 5*: Confirmed `36` Batches 1–4 completion markers untouched, archived the truncated `48`-line `Style_4/fp_003` A trace, and resumed cleanly.
3. **Permuted Big-Core IDs & Non-Numeric `.flp` Ordering**: `Style_2` Big-core permutations (`Core_3/7`, `Core_3/5`, `Core_6/7`) and `Style_3` non-numeric `.flp` listings were handled automatically via geometry-based classification and exact `.flp`/R-matrix header verification.

---

## 5. Limitations & Recommended Next Steps

1. **Per-Floorplan Calibration vs. Geometry-Conditioned Parameter Prediction**: All 23 models were calibrated per floorplan using their Stage A $R$ matrices. With `all_23_per_core_parameters.csv` (`184` core instances with fitted $\beta_i, \tau_{\text{fast},i}, \tau_{\text{slow},i}$) now complete, the natural next research milestone is **Stage B + Stage C integration**: training a lightweight geometry-aware regressor to predict $(\beta_i, \tau_{\text{fast},i}, \tau_{\text{slow},i})$ directly from floorplan geometry for zero-shot transient prediction on unseen 2D layouts.
2. **2.00 s Horizon & Diagonal Filtering**: Peak unseen errors (`4.19–5.68 °C`) occur during instantaneous opposing neighbor power jumps due to off-diagonal lateral diffusion lag; longer-horizon ($>10\text{ s}$) package saturation remains outside the 2.00 s validation window.
3. **Uniform $N = 8$ in Original Stage A**: All 23 Stage A floorplans have $8$ active cores (`2` Big `4×4 mm` + `6` Little `2×2 mm`); variable-$N$ ($N=4,6,8,10$) is validated in code via synthetic unit tests.
