"""Geometric red-teaming sweeps on top of eval_offline's worker.

E1  zero-shot object sweep: tight_insertion's finetuned policy (and the Stage-1
    play-only policy) on every geometric variant of the L-peg, under the
    mass {density, mass} x object-size-obs {honest, stale} conditions.
E2  cross-task swap matrix: every released policy (6 finetuned + play-only) on
    every released task.

Each run is one eval_offline worker subprocess (Kit cannot re-init in-process).
Its full log goes to <log_dir>/<run_id>.log; a run whose log contains a PhysX /
CUDA failure is recorded with valid=false (such runs can still print a bogus
RESULT_JSON). Results append to a JSONL file, so an interrupted sweep resumes.

Usage:
    python evaluation/redteam_sweep.py --experiment e1 --out results/redteam/e1.jsonl
    python evaluation/redteam_sweep.py --experiment e2 --out results/redteam/e2.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

EVAL = REPO / "evaluation" / "eval_offline.py"
RESULT_PREFIX = "RESULT_JSON "
GPU_FAILURE = re.compile(r"fail to launch|out of memory|failed to allocate|Cuda context manager error"
                         r"|Unable to create scene|CUDA error")

CHECKPOINTS = {
    "tight_insertion": "pretrained_assembly/tight_insertion/model.pth",
    "beam_assembly_step1": "pretrained_assembly/beam_assembly_step1/model.pth",
    "beam_assembly_step2": "pretrained_assembly/beam_assembly_step2/model.pth",
    "screwing": "pretrained_assembly/screwing/model.pth",
    "fork_insertion": "pretrained_assembly/fork_insertion/model.pth",
    "plug_insertion": "pretrained_assembly/plug_insertion/model.pth",
    "play_only": "pretrained_policy/model.pth",
}
TASKS = ["tight_insertion", "beam_assembly_step1", "beam_assembly_step2",
         "screwing", "fork_insertion", "plug_insertion"]

# Largest batch that runs without PhysX GPU failures on a 12 GB card, and seeds
# per task so the small-batch tasks still get a few hundred trials.
TASK_ENVS = {"beam_assembly_step1": 256, "beam_assembly_step2": 256, "screwing": 64}
TASK_SEEDS = {"beam_assembly_step1": (1, 2), "beam_assembly_step2": (1, 2), "screwing": (1, 2, 3, 4)}


def e1_runs():
    from evaluation.problems.redteam import load_variants

    runs = []
    for v in load_variants():
        masses = ["density"]
        if abs(v["mass_density_g"] - v["mass_matched_g"]) / v["mass_matched_g"] > 0.01:
            masses.append("mass")
        obs = ["honest"]
        if any(abs(a - b) > 1e-6 for a, b in zip(v["scale_honest"], v["scale_stale"])):
            obs.append("stale")
        for m in masses:
            for o in obs:
                runs.append(dict(ckpt="tight_insertion", problem=f"rt.{v['name']}.{m}.{o}",
                                 variant=v["name"], mass=m, obs=o, num_envs=1024, seed=1))
        runs.append(dict(ckpt="play_only", problem=f"rt.{v['name']}.density.honest",
                         variant=v["name"], mass="density", obs="honest", num_envs=1024, seed=1))
    for ctrl in ("rt.ctrl.released_peg_rebuilt_hole", "rt.ctrl.rebuilt_peg_released_hole"):
        runs.append(dict(ckpt="tight_insertion", problem=ctrl, variant=ctrl.split(".")[-1],
                         mass="-", obs="-", num_envs=1024, seed=1))
    for s in (1, 2, 3):  # released reference at the same seeds as the controls
        runs.append(dict(ckpt="tight_insertion", problem="tight_insertion", variant="released",
                         mass="-", obs="-", num_envs=1024, seed=s))
        runs.append(dict(ckpt="play_only", problem="tight_insertion", variant="released",
                         mass="-", obs="-", num_envs=1024, seed=s))
    return runs


def e2_runs():
    runs = []
    for ck in CHECKPOINTS:
        for t in TASKS:
            for s in TASK_SEEDS.get(t, (1,)):
                runs.append(dict(ckpt=ck, problem=t, num_envs=TASK_ENVS.get(t, 1024), seed=s))
    return runs


def run_id(r) -> str:
    return f"{r['ckpt']}__{r['problem']}__n{r['num_envs']}__s{r['seed']}"


def run_one(r, log_dir: Path, timeout_s: int) -> dict:
    rid = run_id(r)
    log = log_dir / f"{rid}.log"
    cmd = [sys.executable, "-u", str(EVAL), "--worker",
           "--problem", r["problem"], "--checkpoint-path", str(REPO / CHECKPOINTS[r["ckpt"]]),
           "--num-envs", str(r["num_envs"]), "--seed", str(r["seed"])]
    env = os.environ.copy()
    env.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
    t0 = time.time()
    timed_out = False
    with open(log, "w") as fh:
        proc = subprocess.Popen(cmd, cwd=str(REPO), env=env, stdout=fh, stderr=subprocess.STDOUT,
                                start_new_session=True)
        try:
            proc.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            timed_out = True
        finally:
            # Kit sometimes leaves children holding the GPU; kill the whole group.
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
    text = log.read_text(errors="replace")
    n_gpu_err = len(GPU_FAILURE.findall(text))
    res = None
    for line in text.splitlines():
        if line.startswith(RESULT_PREFIX):
            res = json.loads(line[len(RESULT_PREFIX):])
    row = dict(r, run_id=rid, seconds=round(time.time() - t0, 1), gpu_errors=n_gpu_err,
               timed_out=timed_out, log=str(log.relative_to(REPO.parent)) if log.is_relative_to(REPO.parent) else str(log))
    row["valid"] = bool(res) and n_gpu_err == 0 and not timed_out
    if res:
        row.update({k: v for k, v in res.items() if k not in ("problem", "checkpoint", "seed")})
    return row


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiment", choices=["e1", "e2"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--log-dir", default=None)
    ap.add_argument("--timeout", type=int, default=1500)
    ap.add_argument("--limit", type=int, default=None, help="Only the first N runs (debug).")
    args = ap.parse_args()

    out = Path(args.out)
    if not out.is_absolute():
        out = REPO / out
    out.parent.mkdir(parents=True, exist_ok=True)
    log_dir = Path(args.log_dir) if args.log_dir else out.parent / f"logs_{args.experiment}"
    log_dir.mkdir(parents=True, exist_ok=True)

    runs = e1_runs() if args.experiment == "e1" else e2_runs()
    if args.limit:
        runs = runs[: args.limit]
    done = set()
    if out.is_file():
        for line in out.read_text().splitlines():
            row = json.loads(line)
            if row.get("valid"):
                done.add(row["run_id"])
    todo = [r for r in runs if run_id(r) not in done]
    print(f"[{args.experiment}] {len(runs)} runs, {len(done)} already valid, {len(todo)} to go", flush=True)
    for i, r in enumerate(todo, 1):
        row = run_one(r, log_dir, args.timeout)
        with open(out, "a") as fh:
            fh.write(json.dumps(row) + "\n")
        sr = f"{100 * row['success_rate']:5.1f}%" if "success_rate" in row else "  -  "
        print(f"[{args.experiment} {i}/{len(todo)}] {row['run_id']:70s} {sr} "
              f"n={row.get('n_first_episodes', '-')} valid={row['valid']} gpu_err={row['gpu_errors']} "
              f"{row['seconds']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
