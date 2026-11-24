# Stage C — Step 8: Batch 4 Results Report (`16/23` Floorplans Validated)

## 1. Executive Summary

Batch 4 (`Style_3/fp_004`, `Style_3/fp_005`, `Style_4/fp_002`) completed cleanly using the exact verified Step 8 automation:
- **HotSpot Simulations (`9/9` Verified)**: All 9 sequential 200-step ($2.00\text{ s}$) $64\times64$ grid runs exited with `0` and passed 200-row Kelvin verification. Total Batch 4 simulation runtime: **`133.4 minutes`** (`8,002.1 s`; `Style_4/fp_002` ran in `227–246 s/run`).
- **Calibration (`6/6` Frozen Models, `100%` First-Pass Convergence)**: All `24/24` two-speed cores and `3/3` one-speed models converged cleanly (`status = 0, success = True`) on Workloads A + B only.
- **Unseen Validation (Workload C — Strictly Held Out)**:
  - `Style_3/fp_004` (`6×14 mm = 84 mm²`, `3` FILL, non-numeric `.flp`): `7.0536 °C` $\to$ **`1.5915 °C`** (**`77.44%` reduction / `4.43×`**)
  - `Style_3/fp_005` (`14×6 mm = 84 mm²`, `3` FILL, non-numeric `.flp`, 90°-rotated twin of `fp_004`): `7.0869 °C` $\to$ **`1.6239 °C`** (**`77.09%` reduction / `4.36×`**)
  - `Style_4/fp_002` (`14×14 mm = 196 mm²`, `12` FILL): `5.5216 °C` $\to$ **`1.7683 °C`** (**`67.98%` reduction / `3.12×`**)
- **Verification Tests**: **`29/29` PASSED** (`16/16` Step 7 + `4/4` Batch 1 + `3/3` Batch 2 + `3/3` Batch 3 + `3/3` Batch 4).
- **Overall Progress**: **`16 / 23` floorplans validated (`69.6%`)**; **`7` floorplans remaining (`Batches 5–6`, `21` simulations, all fast `Style_4` `14×14 mm` dies)**.

---

## 2. Batch 4 HotSpot Simulation Status & Runtimes (`9/9 COMPLETE & VERIFIED`)

| Floorplan | Workload | Seed (C) | Exit | Runtime (s) | Temp Range ($^\circ\text{C}$) | Verified `.ttrace` SHA-256 |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `Style_3/fp_004` | `A_constant` | — | `0` | `697.11` | `[55.34, 67.46]` | `195677f53159...` |
| `Style_3/fp_004` | `B_dynamic` | — | `0` | `669.24` | `[50.45, 70.10]` | `0f60326ef8cc...` |
| `Style_3/fp_004` | `C_validation` | `20261210` | `0` | `1544.23` | `[51.74, 68.04]` | `dc16a8f0de74...` |
| `Style_3/fp_005` | `A_constant` | — | `0` | `1714.45` | `[55.34, 67.46]` | `dcba05643997...` |
| `Style_3/fp_005` | `B_dynamic` | — | `0` | `1843.10` | `[50.45, 70.10]` | `17b3eca27e9a...` |
| `Style_3/fp_005` | `C_validation` | `20261211` | `0` | `820.31` | `[51.62, 68.46]` | `6af89a885f1a...` |
| `Style_4/fp_002` | `A_constant` | — | `0` | `246.04` | `[53.53, 63.26]` | `3008577f7864...` |
| `Style_4/fp_002` | `B_dynamic` | — | `0` | `240.41` | `[49.27, 64.78]` | `18d6ac9cf860...` |
| `Style_4/fp_002` | `C_validation` | `20261212` | `0` | `227.23` | `[50.14, 63.78]` | `bf9c64bfb4a8...` |

---

## 3. Training Results (Workloads A + B Only) & Frozen Model Hashes

| Floorplan | 1-Spd Train A+B RMSE ($^\circ\text{C}$) | 2-Spd Train A+B RMSE ($^\circ\text{C}$) | Train Factor | Frozen 1-Spd SHA-256 (Verified Before & After) | Frozen 2-Spd SHA-256 (Verified Before & After) |
| :--- | :---: | :---: | :---: | :--- | :--- |
| `Style_3/fp_004` | `7.7048` | **`0.6174`** | `12.48×` | `40c41768484e7e2d...` | `a2673e752b6c5fec...` |
| `Style_3/fp_005` | `7.7048` | **`0.6175`** | `12.48×` | `79062a697041f063...` | `a414eb42ed6fe005...` |
| `Style_4/fp_002` | `5.8301` | **`0.6339`** | `9.20×` | `436dc83936056ed7...` | `2accef949a0769b4...` |

*(Physical sanity check: `Style_3/fp_004` (`6×14 mm`) and `Style_3/fp_005` (`14×6 mm`) are 90°-rotated geometric twins; their identical A & B temperature ranges `[55.34, 67.46] °C` / `[50.45, 70.10] °C` and identical training RMSEs `7.7048 °C` / `0.6174–0.6175 °C` confirm rotational symmetry of both HotSpot and our generalized calibration pipeline.)*

---

## 4. Frozen Unseen Validation Results (Workload C) — Batch 4 vs. Prior 13 Floorplans

| Floorplan | Cohort | Die Area / FILL | 1-Spd Unseen RMSE ($^\circ\text{C}$) | 2-Spd Unseen RMSE ($^\circ\text{C}$) | 2-Spd MAE / Max ($^\circ\text{C}$) | RMSE Reduction (%) | Factor | 2-Spd Median Latency (200 steps) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Style_3/fp_004`** | **Step 8 Batch 4** | `84 mm²` / `3` (non-num) | `7.0536` | **`1.5915`** | `1.2726` / `5.5315` | **`77.44%`** | **`4.43×`** | `434.4 µs` |
| **`Style_3/fp_005`** | **Step 8 Batch 4** | `84 mm²` / `3` (non-num) | `7.0869` | **`1.6239`** | `1.3130` / `5.1406` | **`77.09%`** | **`4.36×`** | `423.2 µs` |
| **`Style_4/fp_002`** | **Step 8 Batch 4** | `196 mm²` / `12` | `5.5216` | **`1.7683`** | `1.3931` / `5.1977` | **`67.98%`** | **`3.12×`** | `441.4 µs` |
| *Prior 13 Floorplans* | *Ref + Step 7 + B1–B3* | `60–196 mm²` / `1–17` | `5.27–7.86` | `1.45–1.87` | `1.16–1.51` / `4.24–5.68` | `67.47–79.19%` | `3.07–4.81×` | `385–568 µs` |

- **Early / Mid / Late Unseen Transient Breakdown (`Batch 4`)**:
  - `Style_3/fp_004`: Early `12.57 → 1.94 °C` (`6.47×`), Mid `8.52 → 1.56 °C` (`5.47×`), Late `4.30 → 1.58 °C` (`2.71×`).
  - `Style_3/fp_005`: Early `12.64 → 2.15 °C` (`5.87×`), Mid `8.72 → 1.65 °C` (`5.29×`), Late `4.00 → 1.54 °C` (`2.60×`).
  - `Style_4/fp_002`: Early `10.09 → 2.37 °C` (`4.26×`), Mid `6.68 → 1.74 °C` (`3.83×`), Late `3.27 → 1.72 °C` (`1.90×`).
- **Model Storage**: `576 B` raw `float64` (One-Speed, `72` params) / `704 B` raw `float64` (Two-Speed, `88` params).

---

## 5. Updated Runtime Estimate for Remaining 7 Floorplans (`Batches 5–6`, `21` Simulations)

All `7` remaining floorplans are `Style_4` (`14×14 mm`) dies, which consistently run in **`~200–246 s/run`** (`~3.5–4.1 min/run`):

| Remaining Batch | Floorplans (`7` Total) | Sims | Estimated Runtime (AC) |
| :--- | :--- | :---: | :---: |
| **Batch 5** | `Style_4/fp_003`, `Style_4/fp_004`, `Style_4/fp_005` | `9` | **`~32–38 min`** |
| **Batch 6** | `Style_4/fp_006`, `Style_4/fp_008`, `Style_4/fp_009`, `Style_4/fp_010` | `12` | **`~42–50 min`** |
| **Total Remaining** | **`7` floorplans (all `Style_4`)** | **`21`** | **`~1.2–1.5 hours`** |

---

## 6. Verification & Artifacts

- **Tests**: **`29/29` PASSED** (`16/16` Step 7 + `4/4` Batch 1 + `3/3` Batch 2 + `3/3` Batch 3 + `3/3` Batch 4).
- **Plots**: `plots/batch4_unseen_rmse_vs_prior4.svg`, `plots/batch4_unseen_trajectories.svg`.
- **CSVs / JSON**: `validations/batch4_unseen_comparison.csv`, `calibrations/batch4_training_comparison.csv`, `validations/batch4_validation_summary.json`.
