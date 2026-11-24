# Stage C — Step 8: Batch 5 Recovery & Results Report (`19/23` Floorplans Validated)

## 1. Executive Summary & Shutdown Recovery

Batch 5 (`Style_4/fp_003`, `Style_4/fp_004`, `Style_4/fp_005`) was safely recovered after an unexpected laptop shutdown and completed cleanly using the verified resumable Step 8 automation:
- **Shutdown Recovery State**:
  - `0` Batch 5 completion markers existed at restart (`36` completion markers for Batches 1–4 were verified untouched).
  - All `9/9` Batch 5 `.ptrace` workloads passed SHA-256 verification against their manifests without regeneration (`Style_4/fp_003` `seed=20261213`, `Style_4/fp_004` `seed=20261214`, `Style_4/fp_005` `seed=20261215`).
  - `Style_4/fp_003` `A_constant` had a truncated `48`-line `.ttrace` (`1` header + `47` data rows, no `.steady`, no log). It was automatically archived as `style4_fp003_a_constant_interrupted_partial.ttrace` before rerunning.
  - All `9` Batch 5 HotSpot simulations then completed sequentially with `exit_code = 0` in **`44.0 minutes`** (`2,637.7 s`).
- **Calibration (`6/6` Frozen Models, `100%` First-Pass Convergence)**: Every core (`24/24` two-speed cores and `3/3` one-speed models) converged with `status = 0, success = True` on Workloads A + B only.
- **Unseen Validation (Workload C — Strictly Held Out)**:
  - `Style_4/fp_003` (`14×14 mm = 196 mm²`, `16` FILL): `5.6407 °C` $\to$ **`1.7453 °C`** (**`69.06%` reduction / `3.23×`**)
  - `Style_4/fp_004` (`14×14 mm = 196 mm²`, `16` FILL): `5.5102 °C` $\to$ **`1.7030 °C`** (**`69.09%` reduction / `3.24×`**)
  - `Style_4/fp_005` (`14×14 mm = 196 mm²`, `14` FILL): `5.4330 °C` $\to$ **`1.7663 °C`** (**`67.49%` reduction / `3.08×`**)
- **Verification Tests**: **`32/32` PASSED** (`16/16` Step 7 + `4/4` Batch 1 + `3/3` Batch 2 + `3/3` Batch 3 + `3/3` Batch 4 + `3/3` Batch 5).
- **Overall Progress**: **`19 / 23` floorplans validated (`82.6%`)**; only **Batch 6 (`4` `Style_4` floorplans, `12` simulations, `~45–60 min`)** remains to reach `23/23`!

---

## 2. Batch 5 HotSpot Simulation Status & Runtimes (`9/9 COMPLETE & VERIFIED`)

| Floorplan | Workload | Seed (C) | Exit | Runtime (s) | Temp Range ($^\circ\text{C}$) | Verified `.ttrace` SHA-256 |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `Style_4/fp_003` | `A_constant` *(partial preserved & rerun)* | — | `0` | `222.43` | `[53.31, 64.49]` | `103d79568b59...` |
| `Style_4/fp_003` | `B_dynamic` | — | `0` | `223.17` | `[49.16, 66.48]` | `a65548a3f4af...` |
| `Style_4/fp_003` | `C_validation` | `20261213` | `0` | `220.12` | `[49.45, 64.84]` | `16d9f07b07e5...` |
| `Style_4/fp_004` | `A_constant` | — | `0` | `220.14` | `[53.48, 63.68]` | `8c14952fc277...` |
| `Style_4/fp_004` | `B_dynamic` | — | `0` | `214.48` | `[49.26, 65.17]` | `0b2145da6988...` |
| `Style_4/fp_004` | `C_validation` | `20261214` | `0` | `469.88` | `[49.59, 64.92]` | `0bde71455b8f...` |
| `Style_4/fp_005` | `A_constant` | — | `0` | `409.30` | `[53.43, 62.00]` | `b978901d37ac...` |
| `Style_4/fp_005` | `B_dynamic` | — | `0` | `430.72` | `[49.23, 63.21]` | `33eed021e443...` |
| `Style_4/fp_005` | `C_validation` | `20261215` | `0` | `227.43` | `[49.35, 62.96]` | `891cde7140f4...` |

---

## 3. Training Results (Workloads A + B Only) & Frozen Model Hashes

| Floorplan | 1-Spd Train A+B RMSE ($^\circ\text{C}$) | 2-Spd Train A+B RMSE ($^\circ\text{C}$) | Train Factor | Frozen 1-Spd SHA-256 (Verified Before & After) | Frozen 2-Spd SHA-256 (Verified Before & After) |
| :--- | :---: | :---: | :---: | :--- | :--- |
| `Style_4/fp_003` | `6.0955` | **`0.6554`** | `9.30×` | `b40630314461ecf1...` | `354c428d05380a7f...` |
| `Style_4/fp_004` | `5.8465` | **`0.6162`** | `9.49×` | `1dc9361241721ac8...` | `ce26bcf486df75ef...` |
| `Style_4/fp_005` | `5.7228` | **`0.5731`** | `9.99×` | `2cf5824ff21504f1...` | `07d581245102d812...` |

---

## 4. Frozen Unseen Validation Results (Workload C) — Batch 5 vs. Prior 16 Floorplans

| Floorplan | Cohort | Die Area / FILL | 1-Spd Unseen RMSE ($^\circ\text{C}$) | 2-Spd Unseen RMSE ($^\circ\text{C}$) | 2-Spd MAE / Max ($^\circ\text{C}$) | RMSE Reduction (%) | Factor | 2-Spd Median Latency (200 steps) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Style_4/fp_003`** | **Step 8 Batch 5** | `196 mm²` / `16` | `5.6407` | **`1.7453`** | `1.4016` / `4.8019` | **`69.06%`** | **`3.23×`** | `399.7 µs` |
| **`Style_4/fp_004`** | **Step 8 Batch 5** | `196 mm²` / `16` | `5.5102` | **`1.7030`** | `1.3966` / `4.2829` | **`69.09%`** | **`3.24×`** | `386.4 µs` |
| **`Style_4/fp_005`** | **Step 8 Batch 5** | `196 mm²` / `14` | `5.4330` | **`1.7663`** | `1.4813` / `4.1920` | **`67.49%`** | **`3.08×`** | `397.2 µs` |
| *Prior 16 Floorplans* | *Ref + Step 7 + B1–B4* | `60–196 mm²` / `1–17` | `5.27–7.86` | `1.45–1.87` | `1.16–1.51` / `4.24–5.68` | `67.47–79.19%` | `3.07–4.81×` | `385–568 µs` |

- **Early / Mid / Late Unseen Transient Breakdown (`Batch 5`)**:
  - `Style_4/fp_003`: Early `9.72 → 2.29 °C` (`4.24×`), Mid `6.92 → 1.65 °C` (`4.20×`), Late `3.33 → 1.77 °C` (`1.89×`).
  - `Style_4/fp_004`: Early `9.91 → 2.40 °C` (`4.13×`), Mid `6.62 → 1.74 °C` (`3.81×`), Late `3.38 → 1.58 °C` (`2.14×`).
  - `Style_4/fp_005`: Early `9.93 → 2.57 °C` (`3.87×`), Mid `6.55 → 1.71 °C` (`3.83×`), Late `3.25 → 1.72 °C` (`1.89×`).
- **Model Storage**: `576 B` raw `float64` (One-Speed, `72` params) / `704 B` raw `float64` (Two-Speed, `88` params).

---

## 5. Remaining Work (Final Batch 6)

- **Batch 6** (`Style_4/fp_006`, `Style_4/fp_008`, `Style_4/fp_009`, `Style_4/fp_010` — `4` floorplans, `12` simulations): Estimated **`~45–60 minutes`** on AC, completing **all `23/23` original Stage A floorplans**!

## 6. Verification & Artifacts

- **Tests**: **`32/32` PASSED** (`16/16` Step 7 + `16/16` Step 8 Batches 1–5).
- **Plots**: `plots/batch5_unseen_rmse_vs_prior4.svg`, `plots/batch5_unseen_trajectories.svg`.
- **CSVs / JSON**: `validations/batch5_unseen_comparison.csv`, `calibrations/batch5_training_comparison.csv`, `validations/batch5_validation_summary.json`.
