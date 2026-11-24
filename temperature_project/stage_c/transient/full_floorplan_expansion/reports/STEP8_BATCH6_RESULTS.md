# Stage C — Step 8: Batch 6 (Final Batch) Results Report (`23/23` Floorplans Validated)

## 1. Executive Summary

Batch 6 (`Style_4/fp_006`, `Style_4/fp_008`, `Style_4/fp_009`, `Style_4/fp_010`) completed cleanly, finishing **all 23/23 original Stage A 2D floorplans**:
- **HotSpot Simulations (`12/12` Verified)**: All 12 sequential 200-step ($2.00\text{ s}$) $64\times64$ grid runs exited with `0` in **`41.9 minutes`** (`2,512.3 s`, every run `203–236 s`).
- **Calibration (`8/8` Frozen Models, `100%` First-Pass Convergence)**: All `32/32` two-speed cores and `4/4` one-speed models converged cleanly (`status = 0, success = True`) on Workloads A + B only.
- **Unseen Validation (Workload C — Strictly Held Out)**:
  - `Style_4/fp_006` (`196 mm²`, `16` FILL): `5.5100 °C` $\to$ **`1.5645 °C`** (**`71.61%` reduction / `3.52×`**)
  - `Style_4/fp_008` (`196 mm²`, `16` FILL): `5.7158 °C` $\to$ **`1.6484 °C`** (**`71.16%` reduction / `3.47×`**)
  - `Style_4/fp_009` (`196 mm²`, `13` FILL): `5.6999 °C` $\to$ **`1.6494 °C`** (**`71.06%` reduction / `3.46×`**)
  - `Style_4/fp_010` (`196 mm²`, `11` FILL): `6.0020 °C` $\to$ **`1.5837 °C`** (**`73.61%` reduction / `3.79×`**)
- **Verification Tests**: **`35/35` PASSED** (`16/16` Step 7 + `19/19` Step 8 Batches 1–6).

---

## 2. Batch 6 HotSpot Simulation Status & Runtimes (`12/12 COMPLETE & VERIFIED`)

| Floorplan | Workload | Seed (C) | Exit | Runtime (s) | Temp Range ($^\circ\text{C}$) | Verified `.ttrace` SHA-256 |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `Style_4/fp_006` | `A` / `B` / `C` | `20261216` | `0` | `217.5` / `236.2` / `206.5` | `[49.44, 64.95]` | `99f9bdc3...` / `ab5a74a0...` / `ace88295...` |
| `Style_4/fp_008` | `A` / `B` / `C` | `20261217` | `0` | `209.0` / `203.9` / `203.5` | `[49.51, 65.94]` | `a4c81c0d...` / `e4e402ff...` / `03609153...` |
| `Style_4/fp_009` | `A` / `B` / `C` | `20261218` | `0` | `206.8` / `206.0` / `205.5` | `[49.32, 65.47]` | `9a2ed731...` / `0bac61ea...` / `b5cd5f45...` |
| `Style_4/fp_010` | `A` / `B` / `C` | `20261219` | `0` | `207.4` / `205.2` / `204.9` | `[49.38, 67.24]` | `b04117f8...` / `5233af88...` / `39e3e20e...` |

---

## 3. Training & Frozen Unseen Validation Results (`Batch 6`)

| Floorplan | 1-Spd Train A+B | 2-Spd Train A+B | 1-Spd Unseen RMSE | 2-Spd Unseen RMSE | 2-Spd MAE / Max ($^\circ\text{C}$) | Reduction (%) | Factor | 2-Spd Latency (200 steps) | Frozen 2-Spd SHA-256 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `Style_4/fp_006` | `6.0128` | `0.6655` | `5.5100` | **`1.5645`** | `1.2533` / `4.5655` | `71.61%` | `3.52×` | `424.3 µs` | `a090e930bf3c6dc2...` |
| `Style_4/fp_008` | `6.1228` | `0.6605` | `5.7158` | **`1.6484`** | `1.3358` / `4.6442` | `71.16%` | `3.47×` | `388.6 µs` | `59a2e7078e8c0f9a...` |
| `Style_4/fp_009` | `6.1498` | `0.6754` | `5.6999` | **`1.6494`** | `1.3298` / `4.7354` | `71.06%` | `3.46×` | `395.9 µs` | `7974ea571c563684...` |
| `Style_4/fp_010` | `6.4409` | `0.7048` | `6.0020` | **`1.5837`** | `1.2836` / `4.3752` | `73.61%` | `3.79×` | `385.0 µs` | `cd3b34d560363f75...` |

- **Model Storage**: `576 B` raw `float64` (One-Speed, `72` params) / `704 B` raw `float64` (Two-Speed, `88` params).
- **Tests**: **`35/35` PASSED** (`16/16` Step 7 + `19/19` Step 8 Batches 1–6).
- **Plots**: `plots/batch6_unseen_rmse_vs_prior4.svg`, `plots/batch6_unseen_trajectories.svg`.
