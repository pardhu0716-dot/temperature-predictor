# Stage C Step 7 — Checkpoint 3: Multi-Floorplan HotSpot Simulation & Calibration Report

## 1. Executive Summary

Checkpoint 3 executed all **9 isolated HotSpot 6.0 ($64\times64$ grid mode) transient simulations** (Workloads A, B, and C across `Style_2/fp_003`, `Style_3/fp_001`, and `Style_4/fp_007`) and independently calibrated the generalized **One-Speed** ($N$ transient params) and **Two-Speed** ($3N$ transient params) models using **Joint A+B training only**.

- **Strict Leakage Prevention**: Workload C (`*_c_validation.ttrace`) was structurally verified for 200-row / block-column integrity and reserved exclusively for Checkpoint 4. It was never loaded into calibration code or used for parameter selection.
- **Training Accuracy Summary (Workloads A + B Combined)**:
  - `Style_2/fp_003`: One-Speed `8.4938 °C` $\to$ Two-Speed **`0.7432 °C`** (**$11.43\times$ improvement**)
  - `Style_3/fp_001`: One-Speed `6.4072 °C` $\to$ Two-Speed **`0.6290 °C`** (**$10.19\times$ improvement**)
  - `Style_4/fp_007`: One-Speed `6.2074 °C` $\to$ Two-Speed **`0.6259 °C`** (**$9.92\times$ improvement**)

---

## 2. HotSpot Simulation Details (`9/9` Complete & Verified)

All runs used `/home/pardhu/HotSpot/hotspot`, `hotspot.config` (`SHA-256: 366a046502053f3846d7cbc462d8939485ec905bbeb52b929200cd8656edf940`), `-model_type grid`, `-init_temp 318.15`, `-sampling_intvl 0.01`, `200` steps (`2.00 s`), and each floorplan's own `.flp`, `_tim.flp`, and `.lcf`.

| Floorplan | Workload | Command (abbreviated) | Exit | Runtime (s) | Temp Range ($^\circ\text{C}$) | `.ttrace` SHA-256 |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| `Style_2/fp_003` | `A_constant` | `hotspot -f fp_003_layer_0.flp -p style2_fp003_a_constant.ptrace ...` | `0` | `1574.66` | `[55.00, 69.55]` | `93722f69eb00176b...` |
| `Style_2/fp_003` | `B_dynamic` | `hotspot -f fp_003_layer_0.flp -p style2_fp003_b_dynamic.ptrace ...` | `0` | `1886.72` | `[50.08, 72.43]` | `bb3448eb64a34d8b...` |
| `Style_2/fp_003` | `C_validation` | `hotspot -f fp_003_layer_0.flp -p style2_fp003_c_validation.ptrace ...` | `0` | `1843.21` | `[51.43, 71.08]` | `f19500060eaae111...` |
| `Style_3/fp_001` | `A_constant` | `hotspot -f fp_001_layer_0.flp -p style3_fp001_a_constant.ptrace ...` | `0` | `1398.96` | `[53.51, 64.24]` | `73038280c91f3023...` |
| `Style_3/fp_001` | `B_dynamic` | `hotspot -f fp_001_layer_0.flp -p style3_fp001_b_dynamic.ptrace ...` | `0` | `579.38` | `[49.30, 66.22]` | `7075e820ef4e09f8...` |
| `Style_3/fp_001` | `C_validation` | `hotspot -f fp_001_layer_0.flp -p style3_fp001_c_validation.ptrace ...` | `0` | `536.25` | `[50.43, 65.79]` | `d7bdcaaca111217e...` |
| `Style_4/fp_007` | `A_constant` | `hotspot -f fp_007_layer_0.flp -p style4_fp007_a_constant.ptrace ...` | `0` | `210.96` | `[54.84, 64.55]` | `a42654fbc5805f8a...` |
| `Style_4/fp_007` | `B_dynamic` | `hotspot -f fp_007_layer_0.flp -p style4_fp007_b_dynamic.ptrace ...` | `0` | `213.69` | `[50.04, 66.11]` | `b2cedc6ac9b18203...` |
| `Style_4/fp_007` | `C_validation` | `hotspot -f fp_007_layer_0.flp -p style4_fp007_c_validation.ptrace ...` | `0` | `209.69` | `[50.90, 65.19]` | `ccd42955bdb327bc...` |

---

## 3. Training Accuracy Comparison (Workloads A & B Only — NOT Unseen Accuracy)

| Floorplan | Model | Train A RMSE ($^\circ\text{C}$) | Train B RMSE ($^\circ\text{C}$) | Combined A+B RMSE ($^\circ\text{C}$) | Combined MAE ($^\circ\text{C}$) | Combined MaxErr ($^\circ\text{C}$) | Params (Total w/ $R$) | Raw `float64` Size |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Style_2/fp_003` | One-Speed | `8.7297` | `8.2512` | `8.4938` | `7.0515` | `17.9880` | `8` (`72`) | `576 B` |
| `Style_2/fp_003` | **Two-Speed** | **`0.6973`** | **`0.7865`** | **`0.7432`** | **`0.6314`** | **`2.8030`** | `24` (`88`) | `704 B` |
| `Style_3/fp_001` | One-Speed | `6.6082` | `6.1996` | `6.4072` | `5.3500` | `13.9000` | `8` (`72`) | `576 B` |
| `Style_3/fp_001` | **Two-Speed** | **`0.5916`** | **`0.6644`** | **`0.6290`** | **`0.5208`** | **`2.5189`** | `24` (`88`) | `704 B` |
| `Style_4/fp_007` | One-Speed | `6.4373` | `5.9686` | `6.2074` | `5.2150` | `13.4554` | `8` (`72`) | `576 B` |
| `Style_4/fp_007` | **Two-Speed** | **`0.5966`** | **`0.6538`** | **`0.6259`** | **`0.4829`** | **`2.3691`** | `24` (`88`) | `704 B` |

---

## 4. Per-Core Training Parameters & Combined A+B Errors

Full table saved in `calibrations/checkpoint3_per_core_training_errors.csv`:
- **`Style_2/fp_003`** (`Core_6/7` Big):
  - One-Speed $\tau$: `5.37–5.73 s` (Little `Core_0..5`), `7.76–8.18 s` (Big `Core_6..7`).
  - Two-Speed: $\beta \in [0.1181, 0.1821]$, $\tau_{\text{fast}} \in [0.0061, 0.0119]\text{ s}$, $\tau_{\text{slow}} \in [38.69, 41.79]\text{ s}$; per-core Two-Speed RMSE `0.6765–0.7759 °C` (vs. `5.6883–9.4404 °C` One-Speed).
- **`Style_3/fp_001`** (Non-numeric `.flp` order `Core_0, Core_2, Core_1, ...`):
  - One-Speed $\tau$: `6.79–7.57 s` (Little), `8.77–9.31 s` (Big).
  - Two-Speed: $\beta \in [0.1015, 0.1444]$, $\tau_{\text{fast}} \in [0.0058, 0.0122]\text{ s}$, $\tau_{\text{slow}} \in [40.64, 42.42]\text{ s}$; per-core Two-Speed RMSE `0.4384–0.6652 °C` (vs. `4.8239–7.2044 °C` One-Speed).
- **`Style_4/fp_007`** (Sparse `14×14 mm` die, `10` FILL):
  - One-Speed $\tau$: `6.74–8.16 s` (Little), `8.48–8.73 s` (Big).
  - Two-Speed: $\beta \in [0.1087, 0.1430]$, $\tau_{\text{fast}} \in [0.0066, 0.0092]\text{ s}$, $\tau_{\text{slow}} \in [36.05, 40.65]\text{ s}$; per-core Two-Speed RMSE `0.5810–0.6891 °C` (vs. `5.2387–7.1166 °C` One-Speed).

---

## 5. Frozen Model Files & SHA-256 Hashes

- `calibrations/style2_fp003_one_speed_joint_AB.json` (`f1722c6109d167401d248ea33cb121facb0a1053392baa64aa1427254b524630`)
- `calibrations/style2_fp003_two_speed_joint_AB.json` (`d5376f8d17453e8868249c9af809d69452205ea2d214c6d1136b119ce1086625`)
- `calibrations/style3_fp001_one_speed_joint_AB.json` (`938aaa80396815f0ec52e02131418d045ca92f22d966abdec56a4ddd2bd4403f`)
- `calibrations/style3_fp001_two_speed_joint_AB.json` (`6914b14f00ff249886bfb95363bc74a012786c813c9193efaaa7d44db760c3e8`)
- `calibrations/style4_fp007_one_speed_joint_AB.json` (`ff5a141dd7049b63d8f2202fbf2dc82a7f0e22890e97fcb656c17ea3e44b6180`)
- `calibrations/style4_fp007_two_speed_joint_AB.json` (`6fcd8d3f4aa9ef9ba67b9611b30df5fc072c7f86a73d84ce9d042329efcc438b`)

## 6. Training-Only SVG Plots (`plots/`)

- `plots/ckpt3_training_rmse_comparison.svg`
- `plots/ckpt3_training_fit_style2_fp003_AB.svg`
- `plots/ckpt3_training_fit_style3_fp001_AB.svg`
- `plots/ckpt3_training_fit_style4_fp007_AB.svg`

## 7. Verification Tests & Limitations

- **Tests**: `11/12` passed (`test_generalized_pilot.py` `8/8` OK; `test_checkpoint3.py` `3/4` OK, `1` failed).
- **Reported Failure**: `test_03_frozen_calibrated_models_and_constraints` failed on `Style_2/fp_003` Two-Speed `Core_4_L0` (`status = 2, success = false`, `max_grad_abs = 6.11e-7`, `mse = 0.6021 °C²`), where `L-BFGS-B` hit floating-point line-search precision against `ftol = 1e-11`. All `24/24` cores satisfy all physical constraints ($0 < \beta_i < 1$, $0 < \tau_{\text{fast},i} < \tau_{\text{slow},i}$).
- **Limitation**: Results in Checkpoint 3 are **training-set fits on A and B only**; unseen generalization on Workload C is reserved for Checkpoint 4.
