# Stage C — Step 8: Batch 3 Results Report (`13/23` Floorplans Validated)

## 1. Executive Summary

Batch 3 (`Style_2/fp_002`, `Style_2/fp_004`, `Style_3/fp_003`) completed cleanly using the exact verified Step 8 automation:
- **HotSpot Simulations (`9/9` Verified)**: All 9 sequential 200-step ($2.00\text{ s}$) $64\times64$ grid simulations exited with `0` and passed 200-row Kelvin verification. Total Batch 3 simulation runtime: **`101.6 minutes`** (`6,097.1 s`).
- **Calibration (`6/6` Frozen Models, `100%` First-Pass Convergence)**: All `24/24` two-speed cores and `3/3` one-speed models converged cleanly (`status = 0, success = True`) on Workloads A + B only.
- **Unseen Validation (Workload C — Strictly Held Out)**:
  - `Style_2/fp_002` (`9×10 mm = 90 mm²`, `4` FILL, permuted Big cores `Core_3, Core_5`): `7.1770 °C` $\to$ **`1.7004 °C`** (**`76.31%` reduction / `4.22×`**)
  - `Style_2/fp_004` (`10×6 mm = 60 mm²`, `1` FILL, ultra-dense `93.3%` active): `7.5345 °C` $\to$ **`1.6896 °C`** (**`77.58%` reduction / `4.46×`**)
  - `Style_3/fp_003` (`14×6 mm = 84 mm²`, `3` FILL, non-numeric `.flp` ordering): `6.9710 °C` $\to$ **`1.4505 °C`** (**`79.19%` reduction / `4.81×`** — best Two-Speed unseen RMSE across all 13 validated floorplans so far)
- **Verification Tests**: **`26/26` PASSED** (`16/16` Step 7 + `4/4` Batch 1 + `3/3` Batch 2 + `3/3` Batch 3).
- **Overall Progress**: **`13 / 23` floorplans validated (`56.5%`)**; **`10` floorplans remaining (`Batches 4–6`, `30` simulations)**.

---

## 2. Batch 3 HotSpot Simulation Status & Runtimes (`9/9 COMPLETE & VERIFIED`)

| Floorplan | Workload | Seed (C) | Exit | Runtime (s) | Temp Range ($^\circ\text{C}$) | Verified `.ttrace` SHA-256 |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `Style_2/fp_002` | `A_constant` | — | `0` | `562.77` | `[55.68, 68.93]` | `b16a76efc0d1...` |
| `Style_2/fp_002` | `B_dynamic` | — | `0` | `545.49` | `[50.40, 71.44]` | `97e75c8f0aaf...` |
| `Style_2/fp_002` | `C_validation` | `20261207` | `0` | `490.00` | `[52.19, 69.07]` | `d8e7e8343b18...` |
| `Style_2/fp_004` | `A_constant` | — | `0` | `829.56` | `[56.10, 69.21]` | `c84bf89329bf...` |
| `Style_2/fp_004` | `B_dynamic` | — | `0` | `827.45` | `[50.68, 71.98]` | `6dcece73ecc7...` |
| `Style_2/fp_004` | `C_validation` | `20261208` | `0` | `795.69` | `[51.35, 68.82]` | `b2a092c3b1e6...` |
| `Style_3/fp_003` | `A_constant` | — | `0` | `690.65` | `[55.20, 67.40]` | `9e5e04522228...` |
| `Style_3/fp_003` | `B_dynamic` | — | `0` | `662.94` | `[50.38, 70.05]` | `dac2020949e3...` |
| `Style_3/fp_003` | `C_validation` | `20261209` | `0` | `692.56` | `[51.65, 66.86]` | `482b7b44657e...` |

---

## 3. Training Results (Workloads A + B Only) & Frozen Model Hashes

| Floorplan | 1-Spd Train A+B RMSE ($^\circ\text{C}$) | 2-Spd Train A+B RMSE ($^\circ\text{C}$) | Train Factor | Frozen 1-Spd SHA-256 (Verified Before & After) | Frozen 2-Spd SHA-256 (Verified Before & After) |
| :--- | :---: | :---: | :---: | :--- | :--- |
| `Style_2/fp_002` | `7.6666` | **`0.6670`** | `11.49×` | `b5f2a31a3964904a...` | `0c5fb1fdacdf6a47...` |
| `Style_2/fp_004` | `8.3474` | **`0.6762`** | `12.34×` | `214cd6a37b726624...` | `4e82b866e4ee8098...` |
| `Style_3/fp_003` | `7.6729` | **`0.6019`** | `12.75×` | `3b4b9415e009d52b...` | `15da0b96719e2694...` |

---

## 4. Frozen Unseen Validation Results (Workload C) — Batch 3 vs. Prior 10 Floorplans

| Floorplan | Cohort | Die Area / FILL | 1-Spd Unseen RMSE ($^\circ\text{C}$) | 2-Spd Unseen RMSE ($^\circ\text{C}$) | 2-Spd MAE / Max ($^\circ\text{C}$) | RMSE Reduction (%) | Factor | 2-Spd Median Latency (200 steps) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Style_2/fp_002`** | **Step 8 Batch 3** | `90 mm²` / `4` (`Core_3/5` Big) | `7.1770` | **`1.7004`** | `1.3571` / `4.8209` | **`76.31%`** | **`4.22×`** | `405.9 µs` |
| **`Style_2/fp_004`** | **Step 8 Batch 3** | `60 mm²` / `1` | `7.5345` | **`1.6896`** | `1.3161` / `5.6828` | **`77.58%`** | **`4.46×`** | `404.5 µs` |
| **`Style_3/fp_003`** | **Step 8 Batch 3** | `84 mm²` / `3` (non-num) | `6.9710` | **`1.4505`** | `1.1567` / `4.2378` | **`79.19%`** | **`4.81×`** | `399.2 µs` |
| *Prior 10 Floorplans* | *Ref + Step 7 + B1–B2* | `60–196 mm²` / `1–17` | `5.27–7.86` | `1.51–1.87` | `1.21–1.51` / `4.46–5.67` | `67.47–78.22%` | `3.07–4.59×` | `385–568 µs` |

- **Early / Mid / Late Unseen Transient Breakdown (`Batch 3`)**:
  - `Style_2/fp_002`: Early `12.76 → 2.29 °C` (`5.57×`), Mid `8.70 → 1.83 °C` (`4.75×`), Late `4.31 → 1.50 °C` (`2.88×`).
  - `Style_2/fp_004`: Early `13.60 → 2.47 °C` (`5.52×`), Mid `9.22 → 1.73 °C` (`5.32×`), Late `4.29 → 1.55 °C` (`2.77×`).
  - `Style_3/fp_003`: Early `12.97 → 2.03 °C` (`6.39×`), Mid `8.35 → 1.43 °C` (`5.86×`), Late `4.19 → 1.40 °C` (`2.99×`).
- **Model Storage**: `576 B` raw `float64` (One-Speed, `72` params) / `704 B` raw `float64` (Two-Speed, `88` params).

---

## 5. Updated Runtime Estimate for Remaining 10 Floorplans (`Batches 4–6`, `30` Simulations)

`8` of the `10` remaining floorplans are `Style_4` (`14×14 mm`, observed `~200–226 s/run`), and `2` are `Style_3` (`84 mm²`, observed `~660–695 s/run`):

| Remaining Batch | Floorplans (`10` Total) | Sims | Estimated Runtime (AC) |
| :--- | :--- | :---: | :---: |
| **Batch 4** | `Style_3/fp_004`, `Style_3/fp_005`, `Style_4/fp_002` | `9` | `~75–85 min` |
| **Batch 5** | `Style_4/fp_003`, `Style_4/fp_004`, `Style_4/fp_005` | `9` | `~30–40 min` |
| **Batch 6** | `Style_4/fp_006`, `Style_4/fp_008`, `Style_4/fp_009`, `Style_4/fp_010` | `12` | `~40–55 min` |
| **Total Remaining** | **`10` floorplans** | **`30`** | **`~2.4–3.0 hours`** |

---

## 6. Verification & Artifacts

- **Tests**: **`26/26` PASSED** (`16/16` Step 7 + `4/4` Batch 1 + `3/3` Batch 2 + `3/3` Batch 3).
- **Plots**: `plots/batch3_unseen_rmse_vs_prior4.svg`, `plots/batch3_unseen_trajectories.svg`.
- **CSVs / JSON**: `validations/batch3_unseen_comparison.csv`, `calibrations/batch3_training_comparison.csv`, `validations/batch3_validation_summary.json`.
