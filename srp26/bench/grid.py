"""Pre-registered v2 grid (protocol §4): job lists, LR selection, completeness check.

    uv run python -m srp26.bench.grid jobs                 # write configs/v2/jobs_*.jsonl
    uv run python -m srp26.bench.grid extra-jobs           # jobs_{lrsel,final}_extra[_2070|_6000].jsonl
    uv run python -m srp26.bench.grid edge-jobs --set bigmama --extra
    uv run python -m srp26.bench.grid select-lr --set bigmama --extra   # merges, original cells unchanged
    uv run python -m srp26.bench.grid select-lr --set bigmama
    uv run python -m srp26.bench.grid check --set bigmama --phase final
    uv run python -m srp26.bench.grid stage2-jobs          # configs/v2/jobs_stage2_{foundation,teacher,dsof}.jsonl
    uv run python -m srp26.bench.grid stage2-check --set bigmama

Stage-2 job lists run through the same dispatcher as stage 1 (it switches on ``phase``):
    uv run python -m srp26.bench.run --set bigmama --jobs configs/v2/jobs_stage2_foundation.jsonl --shard $I --n-shards $N
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

from srp26.bench.env import REPO_ROOT
from srp26.bench.models import EXTRA_MODELS, TIER1_TRAINED, TRANSFORM_MODELS, UNTRAINED
from srp26.bench.run import LR_GRID, SELECTED_LR_FILE, result_path

DATASETS = ["ETTh1", "ETTh2", "ETTm1", "ETTm2", "weather", "electricity", "traffic", "solar"]
HORIZONS = [96, 192, 336, 720]
SEEDS = [2024, 2025, 2026]
LRSEL_SEED = 2024
TUNED = TIER1_TRAINED + TRANSFORM_MODELS
CONFIG_DIR = REPO_ROOT / "configs" / "v2"
BIG = {"electricity", "traffic", "solar"}


def lrsel_jobs(models: List[str] = None) -> List[Dict]:
    models = TUNED if models is None else models
    return [{"phase": "lrsel", "dataset": d, "horizon": h, "model": m, "seed": LRSEL_SEED, "lr": lr}
            for d in DATASETS for h in HORIZONS for m in models for lr in LR_GRID]


def final_jobs(include_patchtst_big: bool = True) -> List[Dict]:
    jobs = []
    for d in DATASETS:
        for h in HORIZONS:
            for m in UNTRAINED:  # deterministic: one seed
                jobs.append({"phase": "final", "dataset": d, "horizon": h, "model": m, "seed": LRSEL_SEED})
            models = TUNED + (["patchtst"] if (include_patchtst_big or d not in BIG) else [])
            for m in models:
                for s in SEEDS:
                    jobs.append({"phase": "final", "dataset": d, "horizon": h, "model": m, "seed": s})
    return jobs


def _sort_heavy_last(jobs: List[Dict]) -> List[Dict]:
    """Small datasets first so results arrive early; PatchTST on big data last."""
    order = {d: i for i, d in enumerate(DATASETS)}
    return sorted(jobs, key=lambda j: (j["model"] == "patchtst", order[j["dataset"]], j["horizon"]))


def write_jobs() -> None:
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    sets = {
        "jobs_lrsel.jsonl": lrsel_jobs(),
        "jobs_final_bigmama.jsonl": final_jobs(include_patchtst_big=True),
        "jobs_final_local.jsonl": final_jobs(include_patchtst_big=False),
    }
    for name, jobs in sets.items():
        (CONFIG_DIR / name).write_text("\n".join(json.dumps(j) for j in _sort_heavy_last(jobs)) + "\n")
        print(f"{name}: {len(jobs)} jobs")


NL = chr(10)
EXT_LOW = [5e-5, 1e-5]   # tried only when 1e-4 (grid minimum) wins
EXT_HIGH = [1e-2]        # tried only when 5e-3 (grid maximum) wins


def _cell_values(root: Path, d: str, h: int, m: str):
    vals, missing = {}, []
    for lr in LR_GRID + EXT_LOW + EXT_HIGH:
        p = result_path(root, "lrsel", d, h, m, LRSEL_SEED, lr)
        if p.exists():
            vals[lr] = json.loads(p.read_text())["val_mse"]
        elif lr in LR_GRID:
            missing.append(str(p.relative_to(root)))
    return vals, missing


def _needed_extension(vals: Dict[float, float]):
    """LRs still to try so the selected LR is not on an unexplored grid edge."""
    best = min(vals, key=lambda lr: (vals[lr], lr))
    tried = sorted(vals)
    if best == tried[0]:
        return [lr for lr in EXT_LOW if lr not in vals and lr < best][:1]
    if best == tried[-1]:
        return [lr for lr in EXT_HIGH if lr not in vals and lr > best][:1]
    return []


def select_lr(set_label: str, allow_partial: bool = False, extra: bool = False) -> None:
    """Lowest validation MSE (ties -> smaller LR). Cells whose best LR lies on an
    unexplored grid edge are left out until the edge extension has been run.

    ``extra=True`` selects only the EXTRA_MODELS cells and merges them into the existing
    selected_lr.json; entries of the original models are never changed."""
    root = REPO_ROOT / "results" / "v2" / set_label
    models = EXTRA_MODELS if extra else TUNED
    table, missing, edge = {}, [], []
    for d in DATASETS:
        for h in HORIZONS:
            for m in models:
                vals, miss = _cell_values(root, d, h, m)
                if miss:
                    missing += miss
                    continue
                if _needed_extension(vals):
                    edge.append(f"{d}|{h}|{m}")
                    continue
                table[f"{d}|{h}|{m}"] = min(vals, key=lambda lr: (vals[lr], lr))
    if missing and not allow_partial:
        raise SystemExit(f"LR selection incomplete: {len(missing)} lrsel results missing, e.g. {missing[:3]}")
    if missing or edge:
        print(f"PARTIAL selection: {len(missing)} base-grid results missing; {len(edge)} cells on an unexplored edge "
              f"(run `grid edge-jobs`). Omitted cells' final runs fail fast and are resubmitted later.")
    SELECTED_LR_FILE.parent.mkdir(parents=True, exist_ok=True)
    if extra:
        old = json.loads(SELECTED_LR_FILE.read_text()) if SELECTED_LR_FILE.exists() else {}
        extra_keys = {k for k in old if k.split("|")[2] in EXTRA_MODELS}
        merged = {k: v for k, v in old.items() if k not in extra_keys}  # original cells untouched
        n_orig = len(merged)
        merged.update(table)
        assert all(merged[k] == old[k] for k in old if k not in extra_keys)
        print(f"extra merge: kept {n_orig} original cells, wrote {len(table)} extra cells")
        SELECTED_LR_FILE.write_text(json.dumps(merged, indent=1, sort_keys=True))
    else:
        old = json.loads(SELECTED_LR_FILE.read_text()) if SELECTED_LR_FILE.exists() else {}
        table.update({k: v for k, v in old.items() if k.split("|")[2] in EXTRA_MODELS})  # keep extra cells
        SELECTED_LR_FILE.write_text(json.dumps(table, indent=1, sort_keys=True))
    counts = defaultdict(int)
    for v in table.values():
        counts[v] += 1
    print(f"selected LR for {len(table)} cells -> {SELECTED_LR_FILE}; distribution {dict(sorted(counts.items()))}")


def edge_jobs(set_label: str, extra: bool = False, out_name: str = None) -> None:
    root = REPO_ROOT / "results" / "v2" / set_label
    jobs = []
    for d in DATASETS:
        for h in HORIZONS:
            for m in (EXTRA_MODELS if extra else TUNED):
                vals, miss = _cell_values(root, d, h, m)
                if not miss:
                    jobs += [{"phase": "lrsel", "dataset": d, "horizon": h, "model": m, "seed": LRSEL_SEED, "lr": lr}
                             for lr in _needed_extension(vals)]
    out = CONFIG_DIR / (out_name or ("jobs_lrsel_edge_extra.jsonl" if extra else "jobs_lrsel_edge.jsonl"))
    out.write_text(NL.join(json.dumps(j) for j in _sort_heavy_last(jobs)) + NL)
    print(f"{len(jobs)} edge-extension jobs -> {out.relative_to(REPO_ROOT)}")


# --------------------------------------------------------------------------
# Extra models (EXTRA_MODELS, added 2026-11-27): separate job lists, same protocol
# --------------------------------------------------------------------------


def extra_final_jobs() -> List[Dict]:
    return [{"phase": "final", "dataset": d, "horizon": h, "model": m, "seed": s}
            for d in DATASETS for h in HORIZONS for m in EXTRA_MODELS for s in SEEDS]


def _split_gpu(jobs: List[Dict]):
    """Small datasets (ETT, Weather) -> RTX 2070 lists, Electricity/Traffic/Solar -> RTX PRO 6000."""
    return [j for j in jobs if j["dataset"] not in BIG], [j for j in jobs if j["dataset"] in BIG]


def write_extra_jobs() -> None:
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    for stem, jobs in (("jobs_lrsel_extra", lrsel_jobs(EXTRA_MODELS)), ("jobs_final_extra", extra_final_jobs())):
        small, big = _split_gpu(_sort_heavy_last(jobs))
        for name, js in ((f"{stem}.jsonl", _sort_heavy_last(jobs)), (f"{stem}_2070.jsonl", small),
                         (f"{stem}_6000.jsonl", big)):
            (CONFIG_DIR / name).write_text(NL.join(json.dumps(j) for j in js) + NL)
            print(f"{name}: {len(js)} jobs")


def check(set_label: str, phase: str, jobs_file: str) -> None:
    root = REPO_ROOT / "results" / "v2" / set_label
    jobs = [json.loads(l) for l in (CONFIG_DIR / jobs_file).read_text().splitlines() if l.strip()]
    missing = [j for j in jobs if j["phase"] == phase and not result_path(
        root, phase, j["dataset"], j["horizon"], j["model"], j["seed"], j.get("lr")).exists()]
    n = sum(j["phase"] == phase for j in jobs)
    print(f"{set_label}/{phase}: {n - len(missing)}/{n} complete")
    for j in missing[:20]:
        print("  missing:", j)


# --------------------------------------------------------------------------
# Stage 2 (Tier 2): zero-shot foundation models and DSOF-SD distillation
# --------------------------------------------------------------------------

STAGE2_SEED = 2024
STAGE2_FOUNDATION = ["timesfm", "chronos_bolt", "chronos_t5"]
STAGE2_DSOF_DATASETS = ["ETTh1", "ETTh2"]
STAGE2_DSOF_VARIANTS = [("linear", "hard"), ("linear", "control"),
                        ("sor", "hard"), ("sor", "soft"), ("sor", "benefit"), ("sor", "consensus"), ("sor", "control"),
                        ("cnn", "benefit"), ("cnn", "control")]


def stage2_foundation_jobs() -> List[Dict]:
    """Model-major order, so a strided shard mostly reuses the loaded model."""
    def job(d, h, m, f):
        return {"phase": "foundation", "dataset": d, "horizon": h, "model": m, "fourier": f, "seed": STAGE2_SEED}
    jobs = []
    for m in STAGE2_FOUNDATION:
        jobs += [job(d, h, m, f) for f in (False, True) for d in DATASETS for h in HORIZONS]
    jobs += [job(d, 96, "ttm", f) for f in (False, True) for d in DATASETS]  # TTM-R1 supports H=96 only
    jobs += [job(d, h, "fourier_base", False) for d in DATASETS for h in HORIZONS]
    return jobs


def stage2_teacher_jobs() -> List[Dict]:
    return [{"phase": "dsof_teacher", "dataset": d, "horizon": h, "teacher": "timesfm"}
            for d in STAGE2_DSOF_DATASETS for h in HORIZONS]


def stage2_dsof_jobs() -> List[Dict]:
    return [{"phase": "dsof", "dataset": d, "horizon": h, "student": st, "gate": g, "seed": s, "teacher": "timesfm"}
            for d in STAGE2_DSOF_DATASETS for h in HORIZONS for st, g in STAGE2_DSOF_VARIANTS for s in SEEDS]


def write_stage2_jobs() -> None:
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    sets = {
        "jobs_stage2_foundation.jsonl": stage2_foundation_jobs(),
        "jobs_stage2_teacher.jsonl": stage2_teacher_jobs(),  # run before jobs_stage2_dsof.jsonl
        "jobs_stage2_dsof.jsonl": stage2_dsof_jobs(),
    }
    for name, jobs in sets.items():
        (CONFIG_DIR / name).write_text("\n".join(json.dumps(j) for j in jobs) + "\n")
        print(f"{name}: {len(jobs)} jobs")


def stage2_check(set_label: str) -> None:
    from srp26.bench import dsof, foundation

    root = REPO_ROOT / "results" / "v2" / set_label
    for name, jobs, path_of in (
        ("foundation", stage2_foundation_jobs(),
         lambda j: foundation.result_path(root, j["dataset"], j["horizon"], j["model"], j["fourier"], j["seed"])),
        ("dsof", stage2_dsof_jobs(),
         lambda j: dsof.result_path(root, j["dataset"], j["horizon"], j["student"], j["gate"], j["seed"]))):
        missing = [j for j in jobs if not path_of(j).exists()]
        print(f"{set_label}/{name}: {len(jobs) - len(missing)}/{len(jobs)} complete")
        for j in missing[:20]:
            print("  missing:", j)


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("jobs")
    sub.add_parser("extra-jobs", help="job lists for EXTRA_MODELS (lrsel + final, split by GPU)")
    sub.add_parser("stage2-jobs")
    s2 = sub.add_parser("stage2-check")
    s2.add_argument("--set", required=True)
    s = sub.add_parser("select-lr")
    s.add_argument("--set", required=True)
    s.add_argument("--allow-partial", action="store_true")
    s.add_argument("--extra", action="store_true", help="select only EXTRA_MODELS cells and merge them in")
    e = sub.add_parser("edge-jobs")
    e.add_argument("--set", required=True)
    e.add_argument("--extra", action="store_true")
    e.add_argument("--out", help="output file name in configs/v2 (default jobs_lrsel_edge[_extra].jsonl)")
    c = sub.add_parser("check")
    c.add_argument("--set", required=True)
    c.add_argument("--phase", default="final")
    c.add_argument("--jobs", default="jobs_final_bigmama.jsonl")
    a = p.parse_args()
    if a.cmd == "jobs":
        write_jobs()
    elif a.cmd == "extra-jobs":
        write_extra_jobs()
    elif a.cmd == "edge-jobs":
        edge_jobs(a.set, a.extra, a.out)
    elif a.cmd == "stage2-jobs":
        write_stage2_jobs()
    elif a.cmd == "stage2-check":
        stage2_check(a.set)
    elif a.cmd == "select-lr":
        select_lr(a.set, a.allow_partial, a.extra)
    else:
        check(a.set, a.phase, a.jobs)


if __name__ == "__main__":
    main()
