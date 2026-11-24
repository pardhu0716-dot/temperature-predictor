# Stage C — Step 5A: Two-Speed (Dual-RC) Transient Temperature Predictor

## 1. Overview & Mathematical Formulation

This module implements the **physically constrained 8-core discrete-time two-speed (dual-RC) transient temperature predictor** for `Style_1/fp_001` (`dt = 0.01 s`, $T_{\text{ambient}} = 45.0^\circ\text{C}$) and calibrates it under three training strategies using `C-01A` (constant power) and `C-01B` (4-phase changing power).

### State-Space Equations
For each active core $i \in \{0,\dots,7\}$ and time step $k \in \{0,\dots,199\}$ ($\Delta t = 0.01\text{ s}$):

1. **Steady-State Temperature Rise Vector** (using the fixed Stage A resistance matrix $R \in \mathbb{R}^{8 \times 8}$):
   $$D[k] = R \, P[k]$$

2. **Fast & Slow Branch Target Rises**:
   $$\text{Fast\_target}_i[k] = \beta_i \, D_i[k], \qquad \text{Slow\_target}_i[k] = (1 - \beta_i) \, D_i[k]$$

3. **Dual-State Recurrence Updates** (initialized independently per sequence at $F_i[0] = 0.0^\circ\text{C}$, $S_i[0] = 0.0^\circ\text{C}$):
   $$F_i[k+1] = F_i[k] + \alpha_{\text{fast},i} \left(\text{Fast\_target}_i[k] - F_i[k]\right), \qquad \alpha_{\text{fast},i} = 1 - \exp\!\left(-\frac{0.01}{\tau_{\text{fast},i}}\right)$$
   $$S_i[k+1] = S_i[k] + \alpha_{\text{slow},i} \left(\text{Slow\_target}_i[k] - S_i[k]\right), \qquad \alpha_{\text{slow},i} = 1 - \exp\!\left(-\frac{0.01}{\tau_{\text{slow},i}}\right)$$

4. **Predicted Core Temperature**:
   $$T_i[k+1] = 45.0 + F_i[k+1] + S_i[k+1]$$

### Physical Constraints & Bijective Reparameterization
All **24 transient parameters** ($8 \times (\beta_i, \tau_{\text{fast},i}, \tau_{\text{slow},i})$) strictly satisfy:
$$0 < \beta_i < 1, \qquad 0 < \tau_{\text{fast},i} < \tau_{\text{slow},i}$$
enforced via the smooth bijective transformation from unconstrained $(u_i, v_i, w_i) \in \mathbb{R}^3$:
$$\beta_i = \frac{1}{1 + e^{-u_i}}, \qquad \tau_{\text{fast},i} = e^{v_i}, \qquad \tau_{\text{slow},i} = e^{v_i} + e^{w_i}$$

---

## 2. Directory Structure

```text
stage_c/transient/models/two_speed/
├── data_loader.py                             # Read-only loader & validator for R, C-01A, C-01B
├── two_speed_model.py                         # Two-speed recurrence engine, constraints, I/O
├── calibrate_two_speed.py                     # Calibration script for Cases 1, 2, and 3
├── predict_two_speed.py                       # Standalone CLI predictor from .ptrace
├── test_two_speed.py                          # Unit and input-validation test suite (5 tests)
├── README.md                                  # Documentation and reproduction commands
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
    ├── two_speed_calibration_summary.json
    ├── two_speed_calibration_summary.csv
    └── TWO_SPEED_CALIBRATION_REPORT.md
```

---

## 3. Exact Commands to Reproduce

### 1. Run Calibration (All 3 Strategies on C-01A and C-01B)
```bash
cd /home/pardhu/temperature_project/stage_c/transient/models/two_speed
/home/pardhu/temperature_project/.venv/bin/python calibrate_two_speed.py
```

### 2. Run Unit & Constraint Validation Tests
```bash
cd /home/pardhu/temperature_project/stage_c/transient/models/two_speed
/home/pardhu/temperature_project/.venv/bin/python -m unittest test_two_speed.py -v
```

### 3. Run Standalone CLI Predictor
```bash
cd /home/pardhu/temperature_project/stage_c/transient/models/two_speed
/home/pardhu/temperature_project/.venv/bin/python predict_two_speed.py \
  --ptrace /home/pardhu/temperature_project/stage_c/transient/simulations/c01b/c01b_dynamic.ptrace \
  --params parameters/case3_final_joint_AB.json
```
