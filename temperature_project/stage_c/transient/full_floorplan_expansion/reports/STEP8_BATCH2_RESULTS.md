# Stage C — Step 8: Batch 2 Results Report (`10/23` Floorplans Validated)

## 1. Executive Summary

Batch 2 (`Style_1/fp_002`, `Style_1/fp_003`, `Style_2/fp_001`) completed cleanly using the exact verified Batch 1 automation without modifying any core prediction or calibration code:
- **HotSpot Simulations (`9/9` Verified)**: All 9 sequential 200-step ($2.00\text{ s}$) $64\times64$ grid runs exited with `0`, passed 200-row Kelvin verification, and saved atomic `*.completed.json` markers. Total Batch 2 simulation runtime: **`110.2 minutes`** (`6,609.5 s`).
- **Calibration (`6/6` Frozen Models, `100%` First-Pass Convergence)**: Every core (`24/24` two-speed cores and `3/3` one-speed models) converged with `status = 0, success = True` on Workloads A + B only.
- **Unseen Validation (Workload C — Strictly Held Out)**:
  - `Style_1/fp_002` (`9×11 mm = 99 mm²`, `3` FILL): `7.2018 °C` $\to$ **`1.7022 °C`** (**`76.36%` reduction / `4.23×`**)
  - `Style_1/fp_003` (`16×8 mm = 128 mm²`, `3` FILL): `7.1755 °C` $\to$ **`1.7024 °C`** (**`76.28%` reduction / `4.21×`**)
  - `Style_2/fp_001` (`10×8 mm = 80 mm²`, `2` FILL, permuted Big cores `Core_3, Core_7`): `7.1043 °C` $\to$ **`1.7465 °C`** (**`75.42%` reduction / `4.07×`**)
- **Verification Tests**: **`23/23` PASSED** (`16/16` Step 7 tests + `4/4` Batch 1 tests + `3/3` Batch 2 tests).
- **Overall Expansion Progress**: **`10 / 23` floorplans validated (`43.5%`)**; **`13` floorplans remaining (`Batches 3–6`, `39` simulations)**.

---

## 2. Batch 2 HotSpot Simulation Status & Runtimes (`9/9 COMPLETE & VERIFIED`)

| Floorplan | Workload | Seed (C) | Exit | Runtime (s) | Temp Range ($^\circ\text{C}$) | Verified `.ttrace` SHA-256 |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `Style_1/fp_002` | `A_constant` | — | `0` | `415.24` | `[54.54, 69.38]` | `a936a9cc400c...` |
| `Style_1/fp_002` | `B_dynamic` | — | `0` | `409.50` | `[49.78, 72.54]` | `e04b71751dd9...` |
| `Style_1/fp_002` | `C_validation` | `20261204` | `0` | `428.27` | `[50.44, 70.26]` | `b7e0ed114a99...` |
| `Style_1/fp_003` | `A_constant` | — | `0` | `406.37` | `[54.38, 69.19]` | `a738c72ae321...` |
| `Style_1/fp_003` | `B_dynamic` | — | `0` | `634.73` | `[49.71, 72.12]` | `1d900d22f893...` |
| `Style_1/fp_003` | `C_validation` | `20261205` | `0` | `1086.05` | `[50.77, 70.99]` | `482b5872a3ee...` |
| `Style_2/fp_001` | `A_constant` | — | `0` | `1335.64` | `[55.62, 67.62]` | `0e4ae0e027b9...` |
| `Style_2/fp_001` | `B_dynamic` | — | `0` | `1269.25` | `[50.39, 70.24]` | `7e3370ce60e1...` |
| `Style_2/fp_001` | `C_validation` | `20261206` | `0` | `624.42` | `[51.44, 69.48]` | `d583a706f78a...` |

---

## 3. Training Results (Workloads A + B Only) & Frozen Parameter Hashes

| Floorplan | 1-Spd Train A+B RMSE ($^\circ\text{C}$) | 2-Spd Train A+B RMSE ($^\circ\text{C}$) | Train Factor | Frozen 1-Spd SHA-256 (Verified Before & After) | Frozen 2-Spd SHA-256 (Verified Before & After) |
| :--- | :---: | :---: | :---: | :--- | :--- |
| `Style_1/fp_002` | `7.8077` | **`0.7630`** | `10.23×` | `6e5a429f281e51d7...` | `71e78ed881838d54...` |
| `Style_1/fp_003` | `7.7757` | **`0.7802`** | `9.97×` | `e08fe40635b66496...` | `79272b9bc8a9f85d...` |
| `Style_2/fp_001` | `7.7602` | **`0.6926`** | `11.21×` | `377de31e53abe2a7...` | `f5b1ca7bb74bfd84...` |

---

## 4. Frozen Unseen Validation Results (Workload C) — All `10/23` Validated Floorplans

| Floorplan | Cohort | Die Area / FILL | 1-Spd Unseen RMSE ($^\circ\text{C}$) | 2-Spd Unseen RMSE ($^\circ\text{C}$) | 2-Spd MAE / Max ($^\circ\text{C}$) | RMSE Reduction (%) | Factor | 2-Spd Median Latency (200 steps) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Style_1/fp_002`** | **Step 8 Batch 2** | `99 mm²` / `3` | `7.2018` | **`1.7022`** | `1.3386` / `5.0433` | **`76.36%`** | **`4.23×`** | `476.3 µs` |
| **`Style_1/fp_003`** | **Step 8 Batch 2** | `128 mm²` / `3` | `7.1755` | **`1.7024`** | `1.3636` / `5.6226` | **`76.28%`** | **`4.21×`** | `559.5 µs` |
| **`Style_2/fp_001`** | **Step 8 Batch 2** | `80 mm²` / `2` | `7.1043` | **`1.7465`** | `1.3903` / `5.1420` | **`75.42%`** | **`4.07×`** | `568.0 µs` |
| *`Style_2/fp_005`* | *Step 8 Batch 1* | `60 mm²` / `1` | `7.8634` | `1.7648` | `1.4439` / `5.0493` | `77.56%` | `4.46×` | `411.9 µs` |
| *`Style_3/fp_002`* | *Step 8 Batch 1* | `156 mm²` / `12` | `5.7552` | `1.8720` | `1.4874` / `5.6734` | `67.47%` | `3.07×` | `411.4 µs` |
| *`Style_4/fp_001`* | *Step 8 Batch 1* | `196 mm²` / `17` | `5.2698` | `1.6424` | `1.3319` / `4.4561` | `68.83%` | `3.21×` | `422.5 µs` |
| *`Style_2/fp_003`* | *Step 7 Pilot* | `72 mm²` / `1` | `7.8370` | `1.7066` | `1.3902` / `5.0598` | `78.22%` | `4.59×` | `400.8 µs` |
| *`Style_3/fp_001`* | *Step 7 Pilot* | `98 mm²` / `9` | `5.8893` | `1.5085` | `1.2111` / `5.3578` | `74.39%` | `3.90×` | `386.3 µs` |
| *`Style_4/fp_007`* | *Step 7 Pilot* | `196 mm²` / `10` | `5.5761` | `1.6059` | `1.2896` / `4.7233` | `71.20%` | `3.47×` | `385.1 µs` |
| *`Style_1/fp_001`* | *Ref C-01D* | `90 mm²` / `3` | `7.1890` | `1.8615` | `1.5061` / `5.0555` | `74.11%` | `3.86×` | `512.1 µs` |

- **Early / Mid / Late Unseen Transient Breakdown (`Batch 2`)**:
  - `Style_1/fp_002`: Early `12.69 → 2.14 °C` (`5.92×`), Mid `8.79 → 1.73 °C` (`5.07×`), Late `4.25 → 1.62 °C` (`2.62×`).
  - `Style_1/fp_003`: Early `12.61 → 1.96 °C` (`6.45×`), Mid `8.81 → 1.67 °C` (`5.28×`), Late `4.15 → 1.71 °C` (`2.43×`).
  - `Style_2/fp_001`: Early `13.20 → 2.16 °C` (`6.11×`), Mid `8.69 → 1.82 °C` (`4.78×`), Late `3.95 → 1.63 °C` (`2.42×`).
- **Model Storage**: `576 B` raw `float64` (One-Speed, `72` params) / `704 B` raw `float64` (Two-Speed, `88` params).

---

## 5. Updated Runtime Estimate for Remaining Batches (`Batches 3–6`: `13` Floorplans / `39` Simulations)

Empirical runtimes across the 18 completed Step 8 simulations (`Batch 1 + Batch 2`) show strong dependence on die geometry and CPU power state:
- Large `Style_4` (`14×14 mm`) dies: **`~200–226 s/run`** (`~10–11 min` per floorplan).
- `Style_3` dies: **`~254–291 s/run`** (`~13–15 min` per floorplan).
- `Style_1` & compact `Style_2` dies: **`~406–783 s/run`** on AC (up to `1,086–1,336 s/run` under thermal/power throttling).

| Remaining Batch | Floorplans (`13` Total) | Sims | Estimated Runtime (AC) |
| :--- | :--- | :---: | :---: |
| **Batch 3** | `Style_2/fp_002`, `Style_2/fp_004`, `Style_3/fp_003` | `9` | `~60–90 min` |
| **Batch 4** | `Style_3/fp_004`, `Style_3/fp_005`, `Style_4/fp_002` | `9` | `~35–55 min` |
| **Batch 5** | `Style_4/fp_003`, `Style_4/fp_004`, `Style_4/fp_005` | `9` | `~30–40 min` |
| **Batch 6** | `Style_4/fp_006`, `Style_4/fp_008`, `Style_4/fp_009`, `Style_4/fp_010` | `12` | `~40–55 min` |
| **Total Remaining** | **`13` floorplans** | **`39`** | **`~2.8–4.0 hours`** *(up to ~6h if throttled)* |

---

## 6. Verification & Artifacts

- **Tests**: **`23/23` PASSED** (`16/16` Step 7 + `4/4` Batch 1 + `3/3` Batch 2).
- **Plots**: `plots/batch2_unseen_rmse_vs_prior4.svg`, `plots/batch2_unseen_trajectories.svg`.
- **CSVs / JSON**: `validations/batch2_unseen_comparison.csv`, `calibrations/batch2_training_comparison.csv`, `validations/batch2_validation_summary.json`.
