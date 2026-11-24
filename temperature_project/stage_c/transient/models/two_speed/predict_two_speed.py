#!/usr/bin/env python3
"""
Standalone CLI Predictor for the Stage C Two-Speed Transient Temperature Model.

Runs recursive transient temperature predictions from any valid HotSpot .ptrace file
and initial fast/slow temperature rises F[0] = 0.0, S[0] = 0.0 (T[0] = 45.0 °C) using
a saved 24-parameter JSON (Case 1, Case 2, or Case 3) and the fixed Stage A resistance matrix R.
"""

import argparse
import csv
import sys
import time
from pathlib import Path
from typing import Dict

import numpy as np

from data_loader import (
    AMBIENT_TEMP_C,
    DEFAULT_R_MATRIX_PATH,
    EXPECTED_CORE_NAMES,
    KELVIN_OFFSET,
    _read_trace_table,
    load_resistance_matrix,
)
from two_speed_model import load_model_from_json

HERE = Path(__file__).resolve().parent
DEFAULT_PARAM_JSON = HERE / "parameters/case3_final_joint_AB.json"


def load_ptrace_active_cores(ptrace_path: Path, core_names=EXPECTED_CORE_NAMES) -> np.ndarray:
    """Load active core power columns from a .ptrace file matched by exact block name."""
    headers, rows = _read_trace_table(Path(ptrace_path))
    idx_map: Dict[str, int] = {name: i for i, name in enumerate(headers)}
    missing = [c for c in core_names if c not in idx_map]
    if missing:
        raise ValueError(f"Missing core columns in {ptrace_path}: {missing}")

    power_w = np.zeros((len(rows), len(core_names)), dtype=np.float64)
    for c_i, c_name in enumerate(core_names):
        col = idx_map[c_name]
        for r_i, row in enumerate(rows):
            val = row[col]
            if val < 0.0:
                raise ValueError(f"Negative power {val} W for {c_name} at row {r_i + 1}")
            power_w[r_i, c_i] = val
    return power_w


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ptrace",
        type=Path,
        required=True,
        help="Path to input .ptrace file",
    )
    parser.add_argument(
        "--params",
        type=Path,
        default=DEFAULT_PARAM_JSON,
        help="Path to saved 24-parameter JSON (default: case3_final_joint_AB.json)",
    )
    parser.add_argument(
        "--r-matrix",
        type=Path,
        default=DEFAULT_R_MATRIX_PATH,
        help="Path to fixed Stage A thermal resistance matrix CSV",
    )
    parser.add_argument(
        "--init-fast-c",
        type=float,
        default=0.0,
        help="Initial fast state rise F[0] in Celsius (default: 0.0)",
    )
    parser.add_argument(
        "--init-slow-c",
        type=float,
        default=0.0,
        help="Initial slow state rise S[0] in Celsius (default: 0.0)",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        help="Optional path to save predicted Celsius temperatures as CSV",
    )
    parser.add_argument(
        "--output-ttrace",
        type=Path,
        help="Optional path to save predicted Kelvin temperatures in HotSpot .ttrace format",
    )
    args = parser.parse_args(argv)

    r_data = load_resistance_matrix(args.r_matrix)
    model = load_model_from_json(args.params, r_data.matrix_k_per_w)
    power_w = load_ptrace_active_cores(args.ptrace, model.core_names)

    t0 = time.perf_counter_ns()
    pred_c = model.predict_sequence_c(
        power_w, init_fast_c=args.init_fast_c, init_slow_c=args.init_slow_c
    )
    elapsed_us = (time.perf_counter_ns() - t0) / 1e3

    num_steps, num_cores = pred_c.shape
    init_total_c = model.ambient_temp_c + args.init_fast_c + args.init_slow_c
    print(f"Loaded parameters : {args.params.name}")
    print(f"Input power trace : {args.ptrace} ({num_steps} steps, dt={model.dt_seconds} s)")
    print(f"Initial state     : F[0]={args.init_fast_c:.2f}°C, S[0]={args.init_slow_c:.2f}°C -> T[0]={init_total_c:.2f}°C")
    print(f"Inference time    : {elapsed_us:.2f} us ({elapsed_us / num_steps:.4f} us/step)")
    print("-" * 104)
    print(
        f"{'Core':<10} | {'beta':>8} | {'tau_fast(s)':>11} | {'tau_slow(s)':>11} | "
        f"{'t=0.01s(°C)':>11} | {'Final(°C)':>10} | {'Min(°C)':>9} | {'Max(°C)':>9}"
    )
    print("-" * 104)
    for i, c_name in enumerate(model.core_names):
        print(
            f"{c_name:<10} | {model.beta[i]:>8.5f} | {model.tau_fast_seconds[i]:>11.5f} | "
            f"{model.tau_slow_seconds[i]:>11.4f} | {pred_c[0, i]:>11.2f} | "
            f"{pred_c[-1, i]:>10.2f} | {np.min(pred_c[:, i]):>9.2f} | {np.max(pred_c[:, i]):>9.2f}"
        )

    if args.output_csv:
        args.output_csv.parent.mkdir(parents=True, exist_ok=True)
        with args.output_csv.open("w", encoding="utf-8", newline="\n") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(["step", "time_s"] + [f"{c}_pred_C" for c in model.core_names])
            for k in range(num_steps):
                writer.writerow(
                    [k + 1, f"{(k + 1) * model.dt_seconds:.2f}"]
                    + [f"{pred_c[k, i]:.4f}" for i in range(num_cores)]
                )
        print(f"Saved CSV predictions to: {args.output_csv}")

    if args.output_ttrace:
        args.output_ttrace.parent.mkdir(parents=True, exist_ok=True)
        pred_k = pred_c + KELVIN_OFFSET
        with args.output_ttrace.open("w", encoding="utf-8", newline="\n") as f:
            f.write("\t".join(model.core_names) + "\n")
            for k in range(num_steps):
                f.write("\t".join(f"{pred_k[k, i]:.2f}" for i in range(num_cores)) + "\n")
        print(f"Saved Kelvin .ttrace predictions to: {args.output_ttrace}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
