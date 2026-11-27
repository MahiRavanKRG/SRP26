"""Shared --jobs loop for run.py, foundation.py and finetune.py.

A CUDA "illegal memory access" (or any other sticky CUDA error) corrupts the process's CUDA context:
every later job in the same process then fails too. So on such an error the loop records the job in
``results/v2/<set>/cuda_failed.jsonl`` and exits with code 3. The Slurm script restarts the shard
(results that exist are skipped, and recorded jobs are skipped), so one bad job costs one job, not
the rest of the shard. Recorded jobs are retried later on purpose (e.g. on another GPU type).
"""

import json
from pathlib import Path
from typing import Callable, Dict, List

from srp26.bench.env import REPO_ROOT

CUDA_FATAL_EXIT = 3
_STICKY = ("illegal memory access", "unspecified launch failure", "device-side assert", "misaligned address",
           "CUDA error: an illegal instruction")


def is_sticky_cuda_error(exc: BaseException) -> bool:
    msg = f"{type(exc).__name__}: {exc}"
    return any(s in msg for s in _STICKY)


def failed_path(set_label: str) -> Path:
    return REPO_ROOT / "results" / "v2" / set_label / "cuda_failed.jsonl"


def _key(job: Dict) -> str:
    return json.dumps(job, sort_keys=True)


def load_failed(set_label: str) -> set:
    p = failed_path(set_label)
    if not p.exists():
        return set()
    return {_key(json.loads(l)) for l in p.read_text().splitlines() if l.strip()}


def run_shard(set_label: str, mine: List[Dict], run_job: Callable[[str, Dict], object], shard: int,
              after_job: Callable[[], None] = None) -> None:
    failed = load_failed(set_label)
    failures = 0
    for j in mine:
        if _key(j) in failed:
            print(f"[SKIP-CUDA] {j}: recorded in {failed_path(set_label).name}")
            continue
        try:
            run_job(set_label, j)
        except Exception as exc:  # record and continue; completeness check reports the gap
            failures += 1
            print(f"[FAIL] {j}: {type(exc).__name__}: {exc}", flush=True)
            if is_sticky_cuda_error(exc):
                p = failed_path(set_label)
                p.parent.mkdir(parents=True, exist_ok=True)
                with p.open("a") as f:
                    f.write(json.dumps(j) + "\n")
                print(f"[CUDA-FATAL] context is corrupt; recorded the job and exiting with {CUDA_FATAL_EXIT} "
                      "so the shard restarts in a fresh process", flush=True)
                raise SystemExit(CUDA_FATAL_EXIT)
        finally:
            if after_job:
                after_job()
    print(f"shard {shard} finished, failures={failures}")
    raise SystemExit(1 if failures else 0)
