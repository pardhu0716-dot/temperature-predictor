#!/usr/bin/env python3
"""
Step 8 Phase 3 — Resumable Sequential Batch HotSpot Simulation Runner.

Runs HotSpot 6.0 (64x64 grid, dt = 0.01 s, 200 steps, init 318.15 K) sequentially
for all floorplans in the specified batch.
  - Skips any run that is already COMPLETE AND VERIFIED.
  - Preserves interrupted partial .ttrace files as *_interrupted_partial.ttrace before rerunning.
  - Writes atomic *.completed.json markers only after full 200-row Kelvin verification.
"""

import argparse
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
PILOT_GEN_DIR = PROJECT_ROOT / "stage_c/transient/multi_floorplan_pilot/generalized_models"
EXPANSION_ROOT = PROJECT_ROOT / "stage_c/transient/full_floorplan_expansion"
SIMULATIONS_ROOT = EXPANSION_ROOT / "simulations"

sys.path.insert(0, str(PILOT_GEN_DIR))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from batch_registry import EXPANSION_BATCHES
from floorplan_metadata import load_floorplan_spec, parse_ptrace_for_spec, parse_ttrace_celsius_for_spec
from workload_generator import NUM_STEPS


def compute_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json_atomic(path: Path, payload: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def check_existing_verified(spec, run_dir: Path, base_name: str, expected_ptrace_sha: str) -> Tuple[bool, Optional[dict]]:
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

    cmd_str, runtime_s = "", 0.0
    for ln in log_txt.splitlines():
        if ln.startswith("CMD: "):
            cmd_str = ln[len("CMD: "):].strip()
        elif ln.startswith("RUNTIME_S: "):
            runtime_s = float(ln.split(":", 1)[1].strip())

    try:
        temp_k, temp_c = parse_ttrace_celsius_for_spec(ttrace_path, spec, expected_steps=NUM_STEPS)
    except Exception:
        return False, None

    t_min_c, t_max_c = float(np.min(temp_c)), float(np.max(temp_c))
    if not (np.all(np.isfinite(temp_c)) and t_min_c > 45.0 and t_max_c < 150.0):
        return False, None

    input_hashes = {"ptrace_sha256": expected_ptrace_sha}
    for src in (spec.flp_path, spec.tim_path, spec.lcf_path, HOTSPOT_CFG_SRC):
        dst = run_dir / src.name
        if dst.is_file():
            input_hashes[f"{src.name}_sha256"] = compute_sha256(dst)

    return True, {
        "full_name": spec.full_name,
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", required=True, choices=list(EXPANSION_BATCHES.keys()))
    args = parser.parse_args()

    if not HOTSPOT_BIN.is_file():
        raise FileNotFoundError(f"HotSpot binary not found at {HOTSPOT_BIN}")

    all_runs: List[dict] = []
    for full_name, tag, _ in EXPANSION_BATCHES[args.batch]:
        spec = load_floorplan_spec(DATASET_2D_DIR / full_name, full_name)
        sim_base = SIMULATIONS_ROOT / tag
        manifest = json.loads((sim_base / f"{tag}_workloads_manifest.json").read_text(encoding="utf-8"))

        workloads = [
            ("A_constant", sim_base / "workload_a_constant", f"{tag}_a_constant", manifest["workload_a"]["sha256"]),
            ("B_dynamic", sim_base / "workload_b_dynamic", f"{tag}_b_dynamic", manifest["workload_b"]["sha256"]),
            ("C_validation", sim_base / "workload_c_validation", f"{tag}_c_validation", manifest["workload_c"]["sha256"]),
        ]

        for w_label, run_dir, base_name, expected_sha in workloads:
            marker_path = run_dir / f"{base_name}.completed.json"
            is_ok, existing = check_existing_verified(spec, run_dir, base_name, expected_sha)
            if is_ok and existing is not None:
                existing["batch"] = args.batch
                existing["tag"] = tag
                existing["workload"] = w_label
                if not marker_path.exists():
                    write_json_atomic(marker_path, existing)
                all_runs.append(existing)
                print(f"[SKIP] {full_name} | {w_label} | VERIFIED ({existing['runtime_seconds']:.2f}s)", flush=True)
                continue

            ptrace_path = run_dir / f"{base_name}.ptrace"
            ttrace_path = run_dir / f"{base_name}.ttrace"
            steady_path = run_dir / f"{base_name}_time_averaged.steady"
            log_path = run_dir / f"{base_name}_hotspot.log"

            if ttrace_path.exists():
                backup = run_dir / f"{base_name}_interrupted_partial.ttrace"
                shutil.move(str(ttrace_path), str(backup))
                print(f"[PRESERVED] Interrupted trace moved to {backup.name}", flush=True)
            if steady_path.exists():
                steady_path.unlink()

            assert compute_sha256(ptrace_path) == expected_sha
            parse_ptrace_for_spec(ptrace_path, spec, expected_steps=NUM_STEPS)

            input_hashes: Dict[str, str] = {"ptrace_sha256": expected_sha}
            for src in (spec.flp_path, spec.tim_path, spec.lcf_path, HOTSPOT_CFG_SRC):
                dst = run_dir / src.name
                if not dst.exists():
                    shutil.copy2(src, dst)
                input_hashes[f"{src.name}_sha256"] = compute_sha256(dst)

            cmd = [
                str(HOTSPOT_BIN),
                "-c", "hotspot.config",
                "-f", spec.flp_path.name,
                "-p", ptrace_path.name,
                "-grid_layer_file", spec.lcf_path.name,
                "-model_type", "grid",
                "-init_temp", "318.15",
                "-sampling_intvl", "0.01",
                "-o", ttrace_path.name,
                "-steady_file", steady_path.name,
            ]
            print(f"[RUN]  {full_name} | {w_label} | cmd: {' '.join(cmd)}", flush=True)
            t0 = time.perf_counter()
            proc = subprocess.run(cmd, cwd=str(run_dir), capture_output=True, text=True)
            elapsed_s = time.perf_counter() - t0

            log_path.write_text(
                f"CMD: {' '.join(cmd)}\nEXIT_CODE: {proc.returncode}\nRUNTIME_S: {elapsed_s:.4f}\n"
                f"--- STDOUT ---\n{proc.stdout}\n--- STDERR ---\n{proc.stderr}\n",
                encoding="utf-8",
            )
            if proc.returncode != 0:
                raise RuntimeError(f"HotSpot failed for {full_name} {w_label} (exit={proc.returncode})")

            temp_k, temp_c = parse_ttrace_celsius_for_spec(ttrace_path, spec, expected_steps=NUM_STEPS)
            t_min_c, t_max_c = float(np.min(temp_c)), float(np.max(temp_c))
            if not (np.all(np.isfinite(temp_c)) and t_min_c > 45.0 and t_max_c < 150.0):
                raise ValueError(f"Implausible temps in {ttrace_path}: [{t_min_c}, {t_max_c}] C")

            rec = {
                "batch": args.batch,
                "full_name": full_name,
                "tag": tag,
                "workload": w_label,
                "run_dir": str(run_dir),
                "command": " ".join(cmd),
                "exit_code": 0,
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
            write_json_atomic(marker_path, rec)
            all_runs.append(rec)
            print(
                f"[OK]   {full_name} | {w_label} | {elapsed_s:.2f}s | "
                f"T=[{t_min_c:.2f}, {t_max_c:.2f}] °C | sha={rec['ttrace_sha256'][:12]}...",
                flush=True,
            )

    summary_path = SIMULATIONS_ROOT / f"{args.batch}_hotspot_runs_summary.json"
    write_json_atomic(summary_path, {"batch": args.batch, "total_runs": len(all_runs), "runs": all_runs})
    print(f"\nBatch {args.batch}: All {len(all_runs)} HotSpot simulations verified and recorded.")


if __name__ == "__main__":
    main()
