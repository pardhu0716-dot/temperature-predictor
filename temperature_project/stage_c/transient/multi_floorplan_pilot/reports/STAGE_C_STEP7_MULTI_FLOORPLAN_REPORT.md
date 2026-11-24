# Stage C — Step 7: Multi-Floorplan Transient Pilot Final Report

## 1. Executive Summary & Core Conclusion

**Research Question**: *Does the two-speed transient predictor consistently outperform the one-speed model on unseen power workloads across these three different geometries?*

**Answer**: **Yes — decisively and consistently across every tested floorplan, every core (`24/24` active cores), and every transient time window (early, mid, and late).**

Evaluating the six frozen models (calibrated strictly on Workloads A and B using each floorplan's own fixed Stage A $8\times8$ resistance matrix $R$, with zero recalibration on Workload C) against independent seeded asynchronous Workload C HotSpot 6.0 ($64\times64$ grid mode) reference traces yields:

- **`Style_2/fp_003`** (`12×6 mm = 72 mm²`, `1 FILL`, permuted Big cores `Core_6_L0` & `Core_7_L0`, highest off-diagonal coupling `3.741`):
  - One-Speed Unseen RMSE: `7.8370 °C` $\to$ Two-Speed Unseen RMSE: **`1.7066 °C`** (**`78.22%` reduction / `4.59×` improvement**; Max Error `18.28 °C` $\to$ `5.06 °C`).
- **`Style_3/fp_001`** (`7×14 mm = 98 mm²`, `9 FILL`, non-numeric `.flp` ordering, `8.0 mm` Big-core spacing):
  - One-Speed Unseen RMSE: `5.8893 °C` $\to$ Two-Speed Unseen RMSE: **`1.5085 °C`** (**`74.39%` reduction / `3.90×` improvement**; Max Error `14.68 °C` $\to$ `5.36 °C`).
- **`Style_4/fp_007`** (`14×14 mm = 196 mm²`, `10 FILL`, sparse square die, maximum `11.66 mm` Big-core spacing):
  - One-Speed Unseen RMSE: `5.5761 °C` $\to$ Two-Speed Unseen RMSE: **`1.6059 °C`** (**`71.20%` reduction / `3.47×` improvement**; Max Error `14.12 °C` $\to$ `4.72 °C`).
- **Equal-Weight 3-Floorplan Unseen Average**:
  - One-Speed Mean RMSE: `6.4341 °C` (Mean MAE `5.2022 °C`) $\to$ Two-Speed Mean RMSE: **`1.6070 °C`** (Mean MAE **`1.2970 °C`**), an average **`74.60%` RMSE reduction (`3.99×` improvement)**.
- **Efficiency**:
  - Two-Speed inference executes a full 200-step ($2.00\text{ s}$) trajectory in **`385.1–400.8 µs` median** (`1.93–2.00 µs/step`) with only **`704 bytes`** of raw `float64` parameters (`88` params including $R$, i.e., `+128 bytes` over One-Speed's `576 bytes`).

---

## 2. Floorplan Selection Rationale & Dataset Context

Inspection of all 23 original Stage A 2D floorplans (`CHECKPOINT1_INVENTORY_AND_SELECTION.md`) established that all 23 Stage A dies have $N = 8$ active cores (`2` Big `4×4 mm` + `6` Little `2×2 mm` = `56.0 mm²` active silicon). Within this verified dataset, three additional floorplans were chosen to maximize geometric, topological, and block-ordering diversity (with `Style_1/fp_001` retained as a published reference):
1. **`Style_2/fp_003`**: Ultra-compact elongated `12×6 mm` (`72 mm²`), `1` passive `FILL`, permuted Big-core IDs (`Core_6_L0`, `Core_7_L0`), highest off-diagonal coupling (`3.741`).
2. **`Style_3/fp_001`**: Tall narrow `7×14 mm` (`98 mm²`), `9` passive `FILL` blocks, **non-numeric `.flp` core ordering** (`Core_0, Core_2, Core_1, ...`), `8.0 mm` Big-core separation.
3. **`Style_4/fp_007`**: Largest sparse square `14×14 mm` (`196 mm²`, `28.57%` active silicon), `10` passive `FILL` blocks, maximum Big-to-Big separation (`11.66 mm`) and lowest Big-to-Big coupling (`1.0563 K/W`).

---

## 3. Generalized Model Architecture & Training Methodology

Both predictors were implemented dynamically for arbitrary active core count $N$ (`generalized_models/transient_models.py`, verified bit-for-bit against the original 8-core Stage C models with `max|diff| = 0.000e+00 °C`):
- **Steady-State Driving Rise**: $D[k] = R P[k]$ with floorplan-specific fixed Stage A $R \in \mathbb{R}^{N \times N}$ (never fitted during Stage C).
- **One-Speed ($N$ transient params)**: $T_i[k+1] = T_i[k] + (1 - e^{-\Delta t / \tau_i})(45 + D_i[k] - T_i[k])$, $T_i[0] = 45.0\text{ }^\circ\text{C}$.
- **Two-Speed ($3N$ transient params)**: $F_i[k+1] = F_i[k] + (1 - e^{-\Delta t / \tau_{\text{fast},i}})(\beta_i D_i[k] - F_i[k])$, $S_i[k+1] = S_i[k] + (1 - e^{-\Delta t / \tau_{\text{slow},i}})((1-\beta_i) D_i[k] - S_i[k])$, $T_i[k+1] = 45 + F_i[k+1] + S_i[k+1]$, $F_i[0] = S_i[0] = 0$, subject to $0 < \beta_i < 1$ and $0 < \tau_{\text{fast},i} < \tau_{\text{slow},i}$.
- **Calibration**: Joint A+B training via deterministic multi-start `L-BFGS-B` with exact analytical gradients on Workloads A (constant `20/8 W`) and B (4-phase synchronous `10/5 → 20/10 → 10/5 → 15/8 W`) only. Following the Checkpoint 3 convergence audit (`CHECKPOINT3_CONVERGENCE_AUDIT.md`), all `24/24` two-speed cores and `24/24` one-speed cores converged with `status = 0, success = True`.

---

## 4. Frozen Parameter Verification (Before & After Checkpoint 4)

All six frozen parameter JSON files were SHA-256 verified before and after Checkpoint 4 evaluation (`pre_hashes == post_hashes`), confirming zero parameter modification and explicit use of the repaired `Style_2/fp_003` two-speed model:

| Floorplan | Model | Frozen Parameter File (`calibrations/`) | Verified SHA-256 (Before & After) |
| :--- | :--- | :--- | :--- |
| `Style_2/fp_003` | One-Speed | `style2_fp003_one_speed_joint_AB.json` | `f1722c6109d167401d248ea33cb121facb0a1053392baa64aa1427254b524630` |
| `Style_2/fp_003` | Two-Speed *(Repaired)* | `style2_fp003_two_speed_joint_AB.json` | `8f36c05006fd29efdc464a56f41927df10407c4e94cd7515c47ea9effd5d0fdb` |
| `Style_3/fp_001` | One-Speed | `style3_fp001_one_speed_joint_AB.json` | `938aaa80396815f0ec52e02131418d045ca92f22d966abdec56a4ddd2bd4403f` |
| `Style_3/fp_001` | Two-Speed | `style3_fp001_two_speed_joint_AB.json` | `6914b14f00ff249886bfb95363bc74a012786c813c9193efaaa7d44db760c3e8` |
| `Style_4/fp_007` | One-Speed | `style4_fp007_one_speed_joint_AB.json` | `ff5a141dd7049b63d8f2202fbf2dc82a7f0e22890e97fcb656c17ea3e44b6180` |
| `Style_4/fp_007` | Two-Speed | `style4_fp007_two_speed_joint_AB.json` | `6fcd8d3f4aa9ef9ba67b9611b30df5fc072c7f86a73d84ce9d042329efcc438b` |

---

## 5. Held-Out Unseen Validation Results (Workload C) vs. Training (A+B)

### A. Overall Unseen Accuracy Across All Three Pilot Floorplans (+ Published Reference)

| Floorplan | Workload Identity | Die Area / FILL | 1-Spd Unseen MSE ($^\circ\text{C}^2$) | 1-Spd Unseen RMSE ($^\circ\text{C}$) | 1-Spd MAE / Max ($^\circ\text{C}$) | 2-Spd Unseen MSE ($^\circ\text{C}^2$) | 2-Spd Unseen RMSE ($^\circ\text{C}$) | 2-Spd MAE / Max ($^\circ\text{C}$) | RMSE Reduction (%) | Improvement Factor |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Style_2/fp_003`** | Workload C (`seed=20261121`) | `72 mm²` / `1` | `61.4181` | `7.8370` | `6.3549` / `18.2761` | **`2.9123`** | **`1.7066`** | **`1.3902`** / **`5.0598`** | **`78.22%`** | **`4.59×`** |
| **`Style_3/fp_001`** | Workload C (`seed=20261122`) | `98 mm²` / `9` | `34.6843` | `5.8893` | `4.7636` / `14.6841` | **`2.2756`** | **`1.5085`** | **`1.2111`** / **`5.3578`** | **`74.39%`** | **`3.90×`** |
| **`Style_4/fp_007`** | Workload C (`seed=20261123`) | `196 mm²` / `10` | `31.0926` | `5.5761` | `4.4881` / `14.1170` | **`2.5791`** | **`1.6059`** | **`1.2896`** / **`4.7233`** | **`71.20%`** | **`3.47×`** |
| **3-Floorplan Mean** | Equal-weight pilot average | — | `42.3983` | `6.4341` | `5.2022` / — | **`2.5890`** | **`1.6070`** | **`1.2970`** / — | **`74.60%`** | **`3.99×`** |
| *`Style_1/fp_001` (Ref)* | *Published Pilot C-01C (Case 3)* | *`90 mm²` / `3`* | *`48.3004`* | *`6.9498`* | *`5.6400` / `20.0001`* | *`2.7417`* | *`1.6558`* | *`1.2829` / `4.8773`* | *`76.18%`* | *`4.20×`* |
| *`Style_1/fp_001` (Ref)* | *Published Pilot C-01D (Case 3)* | *`90 mm²` / `3`* | *`51.6823`* | *`7.1890`* | *`5.7677` / `18.8466`* | *`3.4651`* | *`1.8615`* | *`1.5061` / `5.0555`* | *`74.11%`* | *`3.86×`* |

*(Note: Checkpoint 3 combined A+B **training** RMSE was `8.4938 / 0.7432 °C` for `Style_2/fp_003`, `6.4072 / 0.6290 °C` for `Style_3/fp_001`, and `6.2074 / 0.6259 °C` for `Style_4/fp_007`. Held-out Workload C errors are higher than training errors for Two-Speed—`1.51–1.71 °C` vs. `0.63–0.74 °C`—because Workload C introduces rapid asynchronous opposing per-core power bursts not present in synchronous training workloads A and B.)*

### B. Transient Time-Window Breakdown (Exact Non-Overlapping 1-Based Step Indices)

| Floorplan | Window (1-Based Steps) | 1-Spd RMSE / MAE / Max ($^\circ\text{C}$) | 2-Spd RMSE / MAE / Max ($^\circ\text{C}$) | RMSE Improvement |
| :--- | :--- | :---: | :---: | :---: |
| `Style_2/fp_003` | Early (`1..10`, `0.01–0.10 s`) | `14.0169` / `13.4721` / `18.2761` | **`2.0638`** / `1.8312` / `4.2013` | **`6.79×`** |
| `Style_2/fp_003` | Mid (`11..100`, `0.11–1.00 s`) | `9.5934` / `8.7879` / `18.0536` | **`1.6292`** / `1.3330` / `4.8434` | **`5.89×`** |
| `Style_2/fp_003` | Late (`101..200`, `1.01–2.00 s`) | `4.5122` / `3.4535` / `10.8707` | **`1.7349`** / `1.3976` / `5.0598` | **`2.60×`** |
| `Style_3/fp_001` | Early (`1..10`, `0.01–0.10 s`) | `10.4011` / `10.0457` / `14.6841` | **`2.1094`** / `1.8907` / `3.2775` | **`4.93×`** |
| `Style_3/fp_001` | Mid (`11..100`, `0.11–1.00 s`) | `7.2701` / `6.5262` / `14.2440` | **`1.4995`** / `1.2080` / `5.3578` | **`4.85×`** |
| `Style_3/fp_001` | Late (`101..200`, `1.01–2.00 s`) | `3.3138` / `2.6490` / `7.7072` | **`1.4432`** / `1.1459` / `4.1410` | **`2.30×`** |
| `Style_4/fp_007` | Early (`1..10`, `0.01–0.10 s`) | `9.9669` / `9.5652` / `14.1170` | **`2.2422`** / `1.9881` / `3.9245` | **`4.45×`** |
| `Style_4/fp_007` | Mid (`11..100`, `0.11–1.00 s`) | `6.9249` / `6.3015` / `13.2744` | **`1.6051`** / `1.2642` / `4.2505` | **`4.31×`** |
| `Style_4/fp_007` | Late (`101..200`, `1.01–2.00 s`) | `3.0153` / `2.3483` / `7.8399` | **`1.5286`** / `1.2427` / `4.7233` | **`1.97×`** |

### C. Cross-Floorplan & Per-Core Observations
1. **Big vs. Little Core Error Pattern**: Across all 3 floorplans, Big cores (`4×4 mm`, larger thermal capacitance) consistently exhibit lower Two-Speed unseen RMSE (`0.94–1.32 °C`) than Little cores (`2×2 mm`, `1.38–2.40 °C`), regardless of whether Big cores are `Core_6/7` (`Style_2/fp_003`) or `Core_0/1` (`Style_3/fp_001`, `Style_4/fp_007`).
2. **Permuted & Non-Numeric Core Ordering**: Both `Style_2/fp_003` (`Core_6/7` Big) and `Style_3/fp_001` (non-numeric `.flp` order `Core_0, Core_2, Core_1, ...`) achieved clean sub-`1.71 °C` Two-Speed RMSE, confirming correct end-to-end mapping.
3. **Strong Coupling vs. Sparse Die**: The compact, highest-coupling die (`Style_2/fp_003`, `72 mm²`, `1 FILL`, `Off/Diag = 3.741`) had the highest One-Speed error (`7.84 °C`) and largest Two-Speed improvement factor (`4.59×`, down to `1.71 °C`). With only 3 pilot dies, these observations are exploratory and do not establish a causal law between die area/FILL count and accuracy.

---

## 6. Prediction Latency & Model Size Comparison

- **Benchmark Environment**: Python `3.14.4`, NumPy `2.5.4`, `Linux-6.18.58.1-microsoft-standard-WSL2-x86_64`, `8` vCPUs; `200` warm-up runs + `2,000` measured runs (pure `predict_sequence_c` inference only, excluding file I/O and plotting).

| Floorplan | HotSpot C Grid Sim Runtime (s) | 1-Spd Median / Mean / p95 (200 steps, µs) | 2-Spd Median / Mean / p95 (200 steps, µs) | 2-Spd Per-Step Median (µs) | Raw `float64` Size (1-Spd / 2-Spd w/ $R$) | Serialized JSON Size (1-Spd / 2-Spd) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Style_2/fp_003` | `1843.21 s` | `157.3 / 169.3 / 221.0 µs` | **`400.8 / 428.0 / 569.5 µs`** | `2.00 µs/step` | `576 B` / **`704 B`** | `4,832 B` / `8,101 B` |
| `Style_3/fp_001` | `536.25 s` | `168.6 / 181.2 / 243.4 µs` | **`386.3 / 412.2 / 529.4 µs`** | `1.93 µs/step` | `576 B` / **`704 B`** | `4,836 B` / `7,276 B` |
| `Style_4/fp_007` | `209.69 s` | `158.1 / 169.6 / 218.1 µs` | **`385.1 / 413.1 / 538.6 µs`** | `1.93 µs/step` | `576 B` / **`704 B`** | `4,847 B` / `7,281 B` |

*(Note: HotSpot simulation runtimes reflect full $64\times64$ multi-layer grid PDE integration on this host and varied with battery/power state; predictor latencies are pure NumPy inference times on this specific WSL2 environment and are not claimed as hardware-independent speedups.)*

---

## 7. Generated Visualizations (`plots/`) & Verification Results

All **9 required SVG visualizations** were generated from actual dataset geometry and Workload C results:
1. `plots/plot1_three_floorplan_geometries.svg`
2. `plots/plot2_core_composition_and_area_comparison.svg`
3. `plots/plot3_unseen_workload_c_trajectories.svg`
4. `plots/plot4_unseen_rmse_comparison_across_floorplans.svg`
5. `plots/plot5_per_core_unseen_rmse_comparison.svg`
6. `plots/plot6_early_mid_late_transient_errors.svg`
7. `plots/plot7_unseen_rmse_vs_die_area.svg`
8. `plots/plot8_unseen_rmse_vs_raw_model_size.svg`
9. `plots/plot9_prediction_latency_comparison.svg`

- **Complete Verification Suite (`test_generalized_pilot.py` + `test_checkpoint3.py` + `test_checkpoint4.py`)**: **`16/16` PASSED** (`Ran 16 tests in 0.254s — OK`).

---

## 8. Limitations & Recommendations for Scaling to All 23 Floorplans

### Explicit Scientific Distinctions & Limitations
1. **Per-Floorplan Calibration vs. Zero-Shot Parameter Transfer**: This pilot demonstrates **architecture generalization** (the same variable-$N$ two-speed formulation calibrates cleanly and generalizes to unseen workloads on each distinct geometry). It does **not** test zero-shot transfer of one floorplan's trained $(\beta, \tau_{\text{fast}}, \tau_{\text{slow}})$ to another floorplan.
2. **Uniform Core Count & Core Sizes in Stage A**: All 23 real Stage A floorplans have $N = 8$ (`2` Big `4×4 mm` + `6` Little `2×2 mm`). Variable-$N$ ($N=4,6,8,10$) was verified via unit tests on synthetic fixtures only.
3. **2.00 s Horizon & Diagonal Filtering**: Slow package saturation beyond $2.00\text{ s}$ and off-diagonal lateral diffusion lag (which causes peak errors of `4.7–5.4 °C` during instantaneous opposing neighbor jumps) remain outside the 24-parameter diagonal dual-RC scope.

### Recommendations for Scaling to All 23 Floorplans
1. Reuse the resumable HotSpot runner (`run_checkpoint3_simulations.py` pattern with atomic `*.completed.json` markers) to simulate Workloads A, B, and C across the remaining 19 Stage A floorplans.
2. Calibrate per-floorplan two-speed parameters with the fixed multi-start selector (`res.success` priority) to build a 23-floorplan ($\times 8$ cores = `184` core instances) transient parameter dataset.
3. Combine Stage B geometry-aware ML with this 23-floorplan transient parameter dataset to predict $(\beta_i, \tau_{\text{fast},i}, \tau_{\text{slow},i})$ directly from floorplan geometry for zero-shot transient prediction on unseen dies.
