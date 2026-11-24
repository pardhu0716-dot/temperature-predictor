#!/usr/bin/env python3
"""
Convergence Audit for Style_2/fp_003, Core_4_L0 (Workloads A & B ONLY).

Inspects:
  1. Exact analytical gradient vs. central finite-difference gradient at the saved parameters.
  2. All 6 deterministic multi-start L-BFGS-B runs on Core_4_L0 (messages, status, fun, grad).
  3. Distance from bounds (U_BOUNDS, V_BOUNDS, W_BOUNDS).
  4. Exact Hessian / condition number via finite differences of the analytical gradient.
"""

import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

PROJECT_ROOT = Path("/home/pardhu/temperature_project")
DATASET_2D_DIR = PROJECT_ROOT / "dataset/Sample_dataset/2D_floorplans"
PILOT_ROOT = PROJECT_ROOT / "stage_c/transient/multi_floorplan_pilot"
SIMULATIONS_ROOT = PILOT_ROOT / "simulations"
CALIBRATIONS_ROOT = PILOT_ROOT / "calibrations"

sys.path.insert(0, str(PILOT_ROOT / "generalized_models"))

from calibration import (
    DETERMINISTIC_MULTISTART_CANDIDATES,
    OPTIMIZER_METHOD,
    OPTIMIZER_OPTIONS,
    PER_CORE_UVW_BOUNDS,
    single_core_two_speed_loss_and_grad_uvw,
)
from floorplan_metadata import (
    AMBIENT_TEMP_C,
    load_floorplan_spec,
    parse_ptrace_for_spec,
    parse_ttrace_celsius_for_spec,
)
from transient_models import physical_to_unconstrained, unconstrained_to_physical
from workload_generator import NUM_STEPS


def main() -> None:
    full_name = "Style_2/fp_003"
    tag = "style2_fp003"
    spec = load_floorplan_spec(DATASET_2D_DIR / full_name, full_name)
    sim_base = SIMULATIONS_ROOT / tag

    p_a = parse_ptrace_for_spec(sim_base / "workload_a_constant" / f"{tag}_a_constant.ptrace", spec, NUM_STEPS)
    _, hs_a = parse_ttrace_celsius_for_spec(sim_base / "workload_a_constant" / f"{tag}_a_constant.ttrace", spec, NUM_STEPS)
    p_b = parse_ptrace_for_spec(sim_base / "workload_b_dynamic" / f"{tag}_b_dynamic.ptrace", spec, NUM_STEPS)
    _, hs_b = parse_ttrace_celsius_for_spec(sim_base / "workload_b_dynamic" / f"{tag}_b_dynamic.ttrace", spec, NUM_STEPS)

    d_a = p_a @ spec.r_matrix.T
    d_b = p_b @ spec.r_matrix.T
    r_a = hs_a - AMBIENT_TEMP_C
    r_b = hs_b - AMBIENT_TEMP_C

    core_idx = spec.active_core_names.index("Core_4_L0")
    print(f"Auditing {full_name} core='{spec.active_core_names[core_idx]}' (index={core_idx})")

    def core_obj(uvw: np.ndarray):
        la, ga = single_core_two_speed_loss_and_grad_uvw(uvw, d_a[:, core_idx], r_a[:, core_idx])
        lb, gb = single_core_two_speed_loss_and_grad_uvw(uvw, d_b[:, core_idx], r_b[:, core_idx])
        return 0.5 * (la + lb), 0.5 * (ga + gb)

    # 1. Load saved parameters for Core_4_L0
    saved = json.loads((CALIBRATIONS_ROOT / f"{tag}_two_speed_joint_AB.json").read_text(encoding="utf-8"))
    b0 = saved["beta"][core_idx]
    tf0 = saved["tau_fast_seconds"][core_idx]
    ts0 = saved["tau_slow_seconds"][core_idx]
    u0, v0, w0 = physical_to_unconstrained(np.array([b0]), np.array([tf0]), np.array([ts0]))
    uvw_saved = np.array([u0[0], v0[0], w0[0]], dtype=np.float64)

    loss_saved, grad_ana = core_obj(uvw_saved)
    eps = 1e-6
    grad_fd = np.zeros(3, dtype=np.float64)
    hess_fd = np.zeros((3, 3), dtype=np.float64)
    for j in range(3):
        ej = np.zeros(3, dtype=np.float64)
        ej[j] = eps
        lp, gp = core_obj(uvw_saved + ej)
        lm, gm = core_obj(uvw_saved - ej)
        grad_fd[j] = (lp - lm) / (2.0 * eps)
        hess_fd[:, j] = (gp - gm) / (2.0 * eps)

    hess_sym = 0.5 * (hess_fd + hess_fd.T)
    eigvals = np.linalg.eigvalsh(hess_sym)
    cond = float(np.max(np.abs(eigvals)) / np.min(np.abs(eigvals)))

    print("\n--- Saved Parameters & Gradient Verification ---")
    print(f"beta={b0:.10f}, tau_fast={tf0:.10f} s, tau_slow={ts0:.10f} s")
    print(f"u={uvw_saved[0]:.10f} (bounds {PER_CORE_UVW_BOUNDS[0]})")
    print(f"v={uvw_saved[1]:.10f} (bounds {PER_CORE_UVW_BOUNDS[1]})")
    print(f"w={uvw_saved[2]:.10f} (bounds {PER_CORE_UVW_BOUNDS[2]})")
    print(f"MSE loss = {loss_saved:.15f}")
    print(f"Analytical grad = {grad_ana}")
    print(f"Central FD grad = {grad_fd}")
    print(f"Max |ana - fd|  = {np.max(np.abs(grad_ana - grad_fd)):.3e}")
    print(f"Hessian eigvals = {eigvals}, cond = {cond:.2f}")

    # 2. Inspect all 6 multi-start L-BFGS-B candidates
    print("\n--- All 6 Deterministic Multi-Start L-BFGS-B Candidates ---")
    for idx, (cb, ctf, cts) in enumerate(DETERMINISTIC_MULTISTART_CANDIDATES):
        cu, cv, cw = physical_to_unconstrained(np.array([cb]), np.array([ctf]), np.array([cts]))
        res = minimize(
            core_obj,
            x0=np.array([cu[0], cv[0], cw[0]], dtype=np.float64),
            jac=True,
            method=OPTIMIZER_METHOD,
            bounds=PER_CORE_UVW_BOUNDS,
            options=OPTIMIZER_OPTIONS,
        )
        pb, ptf, pts = unconstrained_to_physical(res.x[0:1], res.x[1:2], res.x[2:3])
        print(
            f"Start {idx} ({cb}, {ctf}, {cts}): success={res.success} status={res.status} "
            f"nit={res.nit} nfev={res.nfev} fun={res.fun:.15f} "
            f"max|g|={np.max(np.abs(res.jac)):.3e} | msg={res.message}"
        )
        print(f"    -> beta={pb[0]:.8f}, tau_fast={ptf[0]:.8f}, tau_slow={pts[0]:.8f}")


if __name__ == "__main__":
    main()
