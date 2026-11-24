#!/usr/bin/env python3
"""
Checkpoint 3 — Resumable Sequential HotSpot Execution & Verification.

Supports safe resumption after interruption:
  - Verifies each of the 9 runs (A, B, C across Style_2/fp_003, Style_3/fp_001, Style_4/fp_007).
  - Skips runs that are already COMPLETE AND VERIFIED (preserves existing outputs & logs).
  - Preserves any interrupted partial .ttrace as *_interrupted_partial.ttrace before rerunning.
  - Runs only missing/incomplete simulations sequentially, one HotSpot process at a time.
  - Writes an atomic completion marker (*.completed.json) only after full 200-row verification.
"""

import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

PROJECT_ROOT = Path("/home/pardhu/temperature_project")
DATASET_2D_DIR = PROJECT_ROOT / "dataset/Sample_dataset/2D_floorplans"
HOTSPOT_BIN = Path("/home/pardhu/HotSpot/hotspot")
HOTSPOT_CFG_SRC = PROJECT_ROOT / "hotspot.config"
PILOT_ROOT = PROJECT_ROOT / "stage_c/transient/multi_floorplan_pilot"
SIMULATIONS_ROOT = PILOT_ROOT / "simulations"

sys.path.insert(0, str(PILOT_ROOT / "generalized_models"))

from floorplan_metadata import (
    load_floorplan_spec,
    parse_ptrace_for_spec,
    parse_ttrace_celsius_for_spec,
)
from workload_generator import FLOORPLAN_TAGS, NUM_STEPS


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def write_json_atomic(path: Path, payload: Dict[str, object]) -> None:
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_path, path)


def check_existing_verified_run(
    spec,
    run_dir: Path,
    base_name: str,
    expected_ptrace_sha: str,
) -> Tuple[bool, Optional[Dict[str, object]]]:
    """Return (True, record) only if log, steady, ptrace, and 200-row ttrace are all verified."""
    ptrace_path = run_dir / f"{base_name}.ptrace"
    ttrace_path = run_dir / f"{base_name}.ttrace"
    steady_path = run_dir / f"{base_name}_time_averaged.steady"
    log_path = run_dir / f"{base_name}_hotspot.log"

    if not (ptrace_path.is_file() and ttrace_path.is_file() and steady_path.is_file() and log_path.is_file()):
        return False, None
    if steady_path.stat().st_size == 0 or ttrace_path.stat().st_size == 0:
        return False, None
    if compute_sha256(ptrace_path) != expected_ptrace_sha:
        return False, None

    log_txt = log_path.read_text(encoding="utf-8")
    if "EXIT_CODE: 0" not in log_txt or "Simulation complete." not in log_txt:
        return False, None

    cmd_str = ""
    runtime_s = 0.0
    for ln in log_txt.splitlines():
        if ln.startswith("CMD: "):
            cmd_str = ln[len("CMD: "):].strip()
        elif ln.startswith("RUNTIME_S: "):
            runtime_s = float(ln.split(":", 1)[1].strip())

    try:
        temp_k, temp_c = parse_ttrace_celsius_for_spec(ttrace_path, spec, expected_steps=NUM_STEPS)
    except Exception:
        return False, None

    t_min_c = float(np.min(temp_c))
    t_max_c = float(np.max(temp_c))
    if not (np.all(np.isfinite(temp_c)) and t_min_c > 45.0 and t_max_c < 150.0):
        return False, None

    input_hashes = {"ptrace_sha256": expected_ptrace_sha}
    for src in (spec.flp_path, spec.tim_path, spec.lcf_path, HOTSPOT_CFG_SRC):
        dst = run_dir / src.name
        if dst.is_file():
            input_hashes[f"{src.name}_sha256"] = compute_sha256(dst)

    rec = {
        "full_name": spec.full_name,
        "tag": spec.fp_dir.parent.name.lower() + "_" + spec.fp_dir.name,
        "run_dir": str(run_dir),
        "command": cmd_str,
        "exit_code": 0,
        "runtime_seconds": round(runtime_s, 4),
        "num_active_cores": spec.num_active_cores,
        "num_passive_blocks": spec.num_passive_blocks,
        "total_blocks": spec.num_total_blocks,
        "output_rows": int(temp_c.shape[0]),
        "output_active_cols": int(temp_c.shape[1]),
        "min_temp_c": round(t_min_c, 4),
        "max_temp_c": round(t_max_c, 4),
        "min_temp_k": round(float(np.min(temp_k)), 4),
        "max_temp_k": round(float(np.max(temp_k)), 4),
        "ttrace_path": str(ttrace_path),
        "ttrace_sha256": compute_sha256(ttrace_path),
        "steady_path": str(steady_path),
        "input_hashes": input_hashes,
        "recovered_without_rerun": True,
    }
    return True, rec


def verify_and_prepare_run_dir(
    spec,
    run_dir: Path,
    ptrace_path: Path,
    expected_ptrace_sha: str,
) -> Dict[str, str]:
    actual_sha = compute_sha256(ptrace_path)
    if actual_sha != expected_ptrace_sha:
        raise ValueError(f"Ptrace SHA mismatch for {ptrace_path}: {actual_sha} != {expected_ptrace_sha}")

    p_mat = parse_ptrace_for_spec(ptrace_path, spec, expected_steps=NUM_STEPS)
    for c_idx, blk in enumerate(spec.active_cores):
        lo, hi = blk.power_range_w
        if not np.all((p_mat[:, c_idx] >= lo) & (p_mat[:, c_idx] <= hi)):
            raise ValueError(f"Power out of range [{lo}, {hi}] for {spec.full_name} {blk.name}")

    copied_hashes: Dict[str, str] = {"ptrace_sha256": actual_sha}
    for src in (spec.flp_path, spec.tim_path, spec.lcf_path, HOTSPOT_CFG_SRC):
        dst = run_dir / src.name
        if not dst.exists():
            shutil.copy2(src, dst)
        copied_hashes[f"{src.name}_sha256"] = compute_sha256(dst)
    return copied_hashes


def main() -> None:
    if not HOTSPOT_BIN.is_file():
        raise FileNotFoundError(f"HotSpot binary not found at {HOTSPOT_BIN}")

    all_runs: List[Dict[str, object]] = []

    for full_name, tag in FLOORPLAN_TAGS.items():
        fp_dir = DATASET_2D_DIR / full_name
        spec = load_floorplan_spec(fp_dir, full_name)
        sim_base = SIMULATIONS_ROOT / tag
        manifest = json.loads((sim_base / f"{tag}_workloads_manifest.json").read_text(encoding="utf-8"))

        workloads = [
            ("A_constant", sim_base / "workload_a_constant", f"{tag}_a_constant", manifest["workload_a"]["sha256"]),
            ("B_dynamic", sim_base / "workload_b_dynamic", f"{tag}_b_dynamic", manifest["workload_b"]["sha256"]),
            ("C_validation", sim_base / "workload_c_validation", f"{tag}_c_validation", manifest["workload_c"]["sha256"]),
        ]

        for w_label, run_dir, base_name, expected_sha in workloads:
            marker_path = run_dir / f"{base_name}.completed.json"
            is_ok, existing_rec = check_existing_verified_run(spec, run_dir, base_name, expected_sha)
            if is_ok and existing_rec is not None:
                existing_rec["tag"] = tag
                existing_rec["workload"] = w_label
                if not marker_path.exists():
                    write_json_atomic(marker_path, existing_rec)
                all_runs.append(existing_rec)
                print(
                    f"[SKIP] {full_name} | {w_label} | ALREADY COMPLETE & VERIFIED "
                    f"({existing_rec['runtime_seconds']:.2f}s, sha={existing_rec['ttrace_sha256'][:12]}...)",
                    flush=True,
                )
                continue

            ptrace_path = run_dir / f"{base_name}.ptrace"
            ttrace_path = run_dir / f"{base_name}.ttrace"
            steady_path = run_dir / f"{base_name}_time_averaged.steady"
            log_path = run_dir / f"{base_name}_hotspot.log"

            # Preserve any interrupted partial output before rerunning
            if ttrace_path.exists():
                partial_backup = run_dir / f"{base_name}_interrupted_partial.ttrace"
                shutil.move(str(ttrace_path), str(partial_backup))
                print(f"[PRESERVED] Interrupted partial trace moved to {partial_backup.name}", flush=True)
            if steady_path.exists():
                steady_path.unlink()

            input_hashes = verify_and_prepare_run_dir(spec, run_dir, ptrace_path, expected_sha)

            cmd = [
                str(HOTSPOT_BIN),
                "-c",
                "hotspot.config",
                "-f",
                spec.flp_path.name,
                "-p",
                ptrace_path.name,
                "-grid_layer_file",
                spec.lcf_path.name,
                "-model_type",
                "grid",
                "-init_temp",
                "318.15",
                "-sampling_intvl",
                "0.01",
                "-o",
                ttrace_path.name,
                "-steady_file",
                steady_path.name,
            ]

            print(f"[RUN] {full_name} | {w_label} | cmd: {' '.join(cmd)}", flush=True)
            t0 = time.perf_counter()
            proc = subprocess.run(cmd, cwd=str(run_dir), capture_output=True, text=True)
            elapsed_s = time.perf_counter() - t0

            log_path.write_text(
                f"CMD: {' '.join(cmd)}\nEXIT_CODE: {proc.returncode}\nRUNTIME_S: {elapsed_s:.4f}\n"
                f"--- STDOUT ---\n{proc.stdout}\n--- STDERR ---\n{proc.stderr}\n",
                encoding="utf-8",
            )

            if proc.returncode != 0:
                raise RuntimeError(
                    f"HotSpot failed for {full_name} {w_label} (exit={proc.returncode}). See {log_path}"
                )

            temp_k, temp_c = parse_ttrace_celsius_for_spec(ttrace_path, spec, expected_steps=NUM_STEPS)
            t_min_c = float(np.min(temp_c))
            t_max_c = float(np.max(temp_c))
            if not (np.all(np.isfinite(temp_c)) and t_min_c > 45.0 and t_max_c < 150.0):
                raise ValueError(f"Implausible temperatures in {ttrace_path}: [{t_min_c}, {t_max_c}] C")

            run_record = {
                "full_name": full_name,
                "tag": tag,
                "workload": w_label,
                "run_dir": str(run_dir),
                "command": " ".join(cmd),
                "exit_code": int(proc.returncode),
                "runtime_seconds": round(elapsed_s, 4),
                "num_active_cores": spec.num_active_cores,
                "num_passive_blocks": spec.num_passive_blocks,
                "total_blocks": spec.num_total_blocks,
                "output_rows": int(temp_c.shape[0]),
                "output_active_cols": int(temp_c.shape[1]),
                "min_temp_c": round(t_min_c, 4),
                "max_temp_c": round(t_max_c, 4),
                "min_temp_k": round(float(np.min(temp_k)), 4),
                "max_temp_k": round(float(np.max(temp_k)), 4),
                "ttrace_path": str(ttrace_path),
                "ttrace_sha256": compute_sha256(ttrace_path),
                "steady_path": str(steady_path),
                "input_hashes": input_hashes,
                "recovered_without_rerun": False,
            }
            write_json_atomic(marker_path, run_record)
            all_runs.append(run_record)
            print(
                f"[OK]  {full_name} | {w_label} | {elapsed_s:.2f}s | "
                f"T=[{t_min_c:.2f}, {t_max_c:.2f}] °C | sha256={run_record['ttrace_sha256'][:12]}...",
                flush=True,
            )

    summary_path = SIMULATIONS_ROOT / "checkpoint3_hotspot_runs_summary.json"
    write_json_atomic(summary_path, {"total_runs": len(all_runs), "runs": all_runs})
    print(f"\nAll {len(all_runs)} HotSpot simulations verified and recorded in {summary_path}.")


if __name__ == "__main__":
    main()
