"""Launch many (dataset x preset x seed) runs in parallel across DGX GPUs.

Each run trains only the 3-4M-parameter head on cached features, so several
runs share one GPU comfortably (--jobs_per_gpu). Finished runs (json exists)
are skipped, so the grid can be re-launched after interruption.

Example (DGX-2, 16 GPUs, 4 jobs each = 64 concurrent runs):
  python scripts/run_grid.py --groups rebuttal gamma --seeds 0 1 2 3 4 \
      --datasets crisismmd=cache/crisismmd.pt tseqd=cache/tseqd.pt \
      --gpus 0-15 --jobs_per_gpu 4 --out results
"""
import argparse
import itertools
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vrcsl.presets import GROUPS, PRESETS  # noqa: E402


def parse_gpus(s):
    out = []
    for part in s.split(","):
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", nargs="+", default=["rebuttal"])
    ap.add_argument("--presets", nargs="*", default=[], help="extra individual presets")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--datasets", nargs="+", required=True, help="name=path/to/features.pt")
    ap.add_argument("--gpus", default="0")
    ap.add_argument("--jobs_per_gpu", type=int, default=4)
    ap.add_argument("--out", default="results")
    ap.add_argument("--logs", default="logs")
    ap.add_argument("--extra", default="", help="extra args passed to vrcsl.train")
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()

    presets = []
    for g in a.groups:
        presets += GROUPS[g]
    presets += a.presets
    presets = list(dict.fromkeys(presets))
    for p in presets:
        assert p in PRESETS, p
    datasets = {k: str(Path(v).resolve()) for k, v in (x.split("=", 1) for x in a.datasets)}
    a.out = str(Path(a.out).resolve())
    a.logs = str(Path(a.logs).resolve())

    jobs = []
    for (dname, path), p, s in itertools.product(datasets.items(), presets, a.seeds):
        if (Path(a.out) / dname / p / f"seed{s}.json").exists():
            continue
        jobs.append((dname, path, p, s))
    print(f"{len(jobs)} runs to do ({len(presets)} presets x {len(a.seeds)} seeds x "
          f"{len(datasets)} datasets, finished ones skipped)")
    if a.dry:
        for j in jobs:
            print(j)
        return

    slots = [g for g in parse_gpus(a.gpus) for _ in range(a.jobs_per_gpu)]
    Path(a.logs).mkdir(exist_ok=True)
    running = {}  # slot index -> (Popen, job)
    queue = list(jobs)
    failed = []
    while queue or running:
        for si, gpu in enumerate(slots):
            if si in running:
                proc, job = running[si]
                if proc.poll() is None:
                    continue
                if proc.returncode != 0:
                    failed.append(job)
                    print(f"FAILED {job} (see logs)")
                del running[si]
            if queue:
                dname, path, p, s = queue.pop(0)
                log = open(Path(a.logs) / f"{dname}_{p}_s{s}.log", "w")
                cmd = [sys.executable, "-m", "vrcsl.train", "--features", path,
                       "--dataset", dname, "--preset", p, "--seed", str(s),
                       "--out", a.out] + a.extra.split()
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS="2")
                running[si] = (subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT,
                                                cwd=ROOT, env=env), (dname, p, s))
        time.sleep(1)
    print(f"done. {len(failed)} failed: {failed}")


if __name__ == "__main__":
    main()
