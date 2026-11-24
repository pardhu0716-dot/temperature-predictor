# Stage C — Step 3: One-Speed Transient Temperature Predictor

## 1. Overview & Mathematical Formulation

This module implements the **8-core discrete-time one-speed transient temperature predictor** for `Style_1/fp_001` (`dt = 0.01 s`) and calibrates it under three training strategies using Pilot `C-01A` (constant power) and Pilot `C-01B` (4-phase changing power).

### Model Equation
For discrete time step $k \in \{0, 1, \dots, 199\}$ ($\Delta t = 0.01\text{ s}$) starting from $T[0] = 45.0^\circ\text{C} \cdot \mathbf{1}_8$:

$$T_{\text{ss}}(P[k]) = 45.0 + R \, P[k]$$

$$T[k+1] = T[k] + \alpha \odot \left(T_{\text{ss}}(P[k]) - T[k]\right), \qquad \alpha_i = 1 - \exp\!\left(-\frac{\Delta t}{\tau_i}\right), \quad \tau_i > 0$$

* **$R \in \mathbb{R}^{8 \times 8}$**: Fixed Stage A thermal resistance matrix for `Style_1/fp_001` (`dataset/Sample_dataset/2D_floorplans/Style_1/fp_001/generated_samples/thermal_matrix_fp001.csv`, SHA-256 `49ad819e...`).
* **$\tau \in \mathbb{R}_{>0}^8$**: Fitted per-core thermal time constants (seconds), optimized in log-space $\theta_i = \ln(\tau_i) \in [\ln(10^{-4}), \ln(10^4)]$ via `scipy.optimize.minimize(..., method="L-BFGS-B", jac=True)` with exact analytical gradients.
* **$\alpha \in (0, 1)^8$**: Discrete-time per-core response factors.

---

## 2. Directory Structure

```text
stage_c/transient/models/one_speed/
├── data_loader.py                             # Read-only loader & validator for R, C-01A, C-01B
├── one_speed_model.py                         # One-speed recurrence engine, error metrics, I/O
├── calibrate_one_speed.py                     # Calibration script for Cases 1, 2, and 3
├── predict_one_speed.py                       # Standalone CLI predictor from .ptrace + init_temp
├── test_one_speed.py                          # Unit and input-validation test suite (6 tests)
├── README.md                                  # Usage and reproduction guide
├── parameters/
│   ├── case1_step1_intermediate_fit_A.{json,csv}
│   ├── case1_final_A_then_B.{json,csv}
│   ├── case2_step1_intermediate_fit_B.{json,csv}
│   ├── case2_final_B_then_A.{json,csv}
│   └── case3_final_joint_AB.{json,csv}
├── predictions/
│   ├── case1_A_then_B_on_c01a.{csv,ttrace}
│   ├── case1_A_then_B_on_c01b.{csv,ttrace}
│   ├── case2_B_then_A_on_c01a.{csv,ttrace}
│   ├── case2_B_then_A_on_c01b.{csv,ttrace}
│   ├── case3_joint_AB_on_c01a.{csv,ttrace}
│   └── case3_joint_AB_on_c01b.{csv,ttrace}
└── reports/
    ├── calibration_comparison_summary.json
    ├── calibration_comparison_summary.csv
    └── COMPARISON_REPORT.md
```

---

## 3. Exact Commands to Reproduce

Run all commands from `/home/pardhu/temperature_project/stage_c/transient/models/one_speed` using the project virtual environment `/home/pardhu/temperature_project/.venv/bin/python`:

### 1. Run Calibration (All 3 Strategies)
```bash
cd /home/pardhu/temperature_project/stage_c/transient/models/one_speed
/home/pardhu/temperature_project/.venv/bin/python calibrate_one_speed.py
```

### 2. Run Unit & Input-Validation Tests
```bash
cd /home/pardhu/temperature_project/stage_c/transient/models/one_speed
/home/pardhu/temperature_project/.venv/bin/python -m unittest test_one_speed.py -v
```

### 3. Run Standalone CLI Predictor
```bash
cd /home/pardhu/temperature_project/stage_c/transient/models/one_speed
/home/pardhu/temperature_project/.venv/bin/python predict_one_speed.py \
  --ptrace /home/pardhu/temperature_project/stage_c/transient/simulations/c01b/c01b_dynamic.ptrace \
  --params parameters/case3_final_joint_AB.json \
  --init-temp-c 45.0
```
