# Stage C — Step 8, Checkpoint 2: Batch 1 Results & Automation Readiness Report

## 1. Executive Summary

Batch 1 (`Style_2/fp_005`, `Style_3/fp_002`, `Style_4/fp_001`) executed end-to-end through the new resumable expansion pipeline (`stage_c/transient/full_floorplan_expansion/scripts/`), reusing the Step 7 generalized models read-only without modification:
- **Simulations (`9/9` Verified)**: All 9 isolated HotSpot 6.0 ($64\times64$ grid mode) simulations completed sequentially with `exit_code = 0`, 200 valid Kelvin rows, exact `.flp` column ordering, and atomic `*.completed.json` markers. Total wall-clock simulation time: **`61.2 minutes`** (`3,670.3 s`).
- **Calibration (`6/6` Frozen Models, `100%` First-Pass Convergence)**: Every single core (`24/24` two-speed cores and `3/3` one-speed models) converged cleanly on Workloads A + B with `status = 0, success = True` and all physical constraints satisfied.
- **Unseen Validation (Workload C — Strictly Held Out)**:
  - `Style_2/fp_005` (`60 mm²`, `1` FILL, `Core_6/7` Big): `7.8634 °C` $\to$ **`1.7648 °C`** (**`77.56%` reduction / `4.46×`**)
  - `Style_3/fp_002` (`156 mm²`, `12` FILL, non-numeric `.flp`): `5.7552 °C` $\to$ **`1.8720 °C`** (**`67.47%` reduction / `3.07×`**)
  - `Style_4/fp_001` (`196 mm²`, `17` FILL / `25` total blocks): `5.2698 °C` $\to$ **`1.6424 °C`** (**`68.83%` reduction / `3.21×`**)
- **Verification Tests**: **`20/20` PASSED** (`16/16` existing Step 7 tests + `4/4` new Batch 1 tests).
- **Automation Readiness Recommendation**: **READY** to scale to the remaining 16 floorplans (`Batches 2–6`).

---

## 2. Batch 1 HotSpot Simulation Status & Runtimes (`9/9 COMPLETE & VERIFIED`)

| Floorplan | Workload | Seed (C) | Exit | Runtime (s) | Temp Range ($^\circ\text{C}$) | Verified `.ttrace` SHA-256 |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `Style_2/fp_005` | `A_constant` | — | `0` | `728.37` | `[56.04, 69.52]` | `712650a3213a...` |
| `Style_2/fp_005` | `B_dynamic` | — | `0` | `731.57` | `[50.68, 72.34]` | `2e5a4fcf8623...` |
| `Style_2/fp_005` | `C_validation` | `20261201` | `0` | `783.13` | `[52.05, 70.67]` | `d51e1edf0713...` |
| `Style_3/fp_002` | `A_constant` | — | `0` | `290.92` | `[54.22, 63.54]` | `8fc2cfff2722...` |
| `Style_3/fp_002` | `B_dynamic` | — | `0` | `254.13` | `[49.63, 65.25]` | `a92e015a1f47...` |
| `Style_3/fp_002` | `C_validation` | `20261202` | `0` | `255.45` | `[49.81, 65.04]` | `68808a102333...` |
| `Style_4/fp_001` | `A_constant` | — | `0` | `200.60` | `[53.76, 62.33]` | `7d8a926d998c...` |
| `Style_4/fp_001` | `B_dynamic` | — | `0` | `200.47` | `[49.38, 63.70]` | `d8ec21ab549b...` |
| `Style_4/fp_001` | `C_validation` | `20261203` | `0` | `225.65` | `[49.43, 62.57]` | `453e06f4271a...` |

---

## 3. Training Results (Workloads A + B Only) & Frozen Model Hashes

| Floorplan | 1-Spd Train A+B RMSE ($^\circ\text{C}$) | 2-Spd Train A+B RMSE ($^\circ\text{C}$) | Train Improvement | Frozen 1-Spd SHA-256 (Verified Before & After) | Frozen 2-Spd SHA-256 (Verified Before & After) |
| :--- | :---: | :---: | :---: | :--- | :--- |
| `Style_2/fp_005` | `8.5646` | **`0.7006`** | `12.22×` | `c4aa1f9a2179e7f5...` | `a5af9de3cb41bfd3...` |
| `Style_3/fp_002` | `6.0846` | **`0.6322`** | `9.62×` | `0197500b0107f2db...` | `f246f183d72900fc...` |
| `Style_4/fp_001` | `5.6254` | **`0.5778`** | `9.74×` | `50b2de702fee2058...` | `6fda3b722c1e14b2...` |

---

## 4. Frozen Unseen Validation Results (Workload C) & Comparison Across All 7 Validated Floorplans

| Floorplan | Cohort | Die Area / FILL | 1-Spd Unseen RMSE ($^\circ\text{C}$) | 2-Spd Unseen RMSE ($^\circ\text{C}$) | 2-Spd MAE / Max ($^\circ\text{C}$) | RMSE Reduction (%) | Factor | 2-Spd Median Latency (200 steps) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Style_2/fp_005`** | **Step 8 Batch 1** | `60 mm²` / `1` | `7.8634` | **`1.7648`** | `1.4439` / `5.0493` | **`77.56%`** | **`4.46×`** | `411.9 µs` |
| **`Style_3/fp_002`** | **Step 8 Batch 1** | `156 mm²` / `12` | `5.7552` | **`1.8720`** | `1.4874` / `5.6734` | **`67.47%`** | **`3.07×`** | `411.4 µs` |
| **`Style_4/fp_001`** | **Step 8 Batch 1** | `196 mm²` / `17` | `5.2698` | **`1.6424`** | `1.3319` / `4.4561` | **`68.83%`** | **`3.21×`** | `422.5 µs` |
| *`Style_1/fp_001`* | *Ref C-01D* | `90 mm²` / `3` | `7.1890` | `1.8615` | `1.5061` / `5.0555` | `74.11%` | `3.86×` | `512.1 µs` |
| *`Style_2/fp_003`* | *Step 7 Pilot* | `72 mm²` / `1` | `7.8370` | `1.7066` | `1.3902` / `5.0598` | `78.22%` | `4.59×` | `400.8 µs` |
| *`Style_3/fp_001`* | *Step 7 Pilot* | `98 mm²` / `9` | `5.8893` | `1.5085` | `1.2111` / `5.3578` | `74.39%` | `3.90×` | `386.3 µs` |
| *`Style_4/fp_007`* | *Step 7 Pilot* | `196 mm²` / `10` | `5.5761` | `1.6059` | `1.2896` / `4.7233` | `71.20%` | `3.47×` | `385.1 µs` |

### Early / Mid / Late Unseen Transient Breakdown (`Batch 1`)
- **`Style_2/fp_005`**: Early (`1..10`) `14.67 → 2.11 °C` (`6.94×`), Mid (`11..100`) `9.55 → 1.74 °C` (`5.49×`), Late (`101..200`) `4.47 → 1.75 °C` (`2.56×`).
- **`Style_3/fp_002`**: Early (`1..10`) `10.52 → 2.61 °C` (`4.03×`), Mid (`11..100`) `6.97 → 1.84 °C` (`3.79×`), Late (`101..200`) `3.38 → 1.81 °C` (`1.86×`). *(Notable observation: `Style_3/fp_002` had the highest Two-Speed unseen RMSE `1.8720 °C` and Max Error `5.6734 °C` of the 7 validated floorplans so far, still a `3.07×` improvement over One-Speed.)*
- **`Style_4/fp_001`**: Early (`1..10`) `9.54 → 2.17 °C` (`4.39×`), Mid (`11..100`) `6.33 → 1.63 °C` (`3.89×`), Late (`101..200`) `3.22 → 1.59 °C` (`2.02×`).

---

## 5. Verification Tests, Artifacts & Readiness Recommendation

- **Verification Tests**: **`20/20` PASSED** (`test_generalized_pilot.py` `8/8`, `test_checkpoint3.py` `4/4`, `test_checkpoint4.py` `4/4`, `test_batch1.py` `4/4`).
- **Generated Plots**: `plots/batch1_unseen_rmse_vs_prior4.svg`, `plots/batch1_unseen_trajectories.svg`.
- **Storage**: Raw `float64` model size remains `576 B` (One-Speed, `72` params) and `704 B` (Two-Speed, `88` params).
- **Recommendation**: The resumable batch pipeline executed all 9 simulations, 6 calibrations (`100%` convergence), frozen unseen validations, and 20 tests with zero errors in ~61 minutes. **Automation is fully verified and ready for the remaining 16 floorplans (`Batches 2–6`) upon your approval.**
