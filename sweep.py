"""Compare sets of four moment profile thresholds, which the thesis does not list, on tests 4 and 5.

Usage: python sweep.py          (finished runs are skipped; results in sweep/results.csv)
"""
import csv, os, subprocess, sys, time
from multiprocessing import get_context
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.argv = [sys.argv[0], str(HERE / "runs/train_mask.npy")]  # the same training pixels as the 25 runs
import train  # noqa: E402

SETS = {"first": [0.2, 0.3, 0.4, 0.5], "low": [0.18, 0.2, 0.22, 0.25], "quartiles": [0.21, 0.26, 0.37, 0.56],
        "wide": [0.2, 0.4, 0.6, 0.8], "high": [0.3, 0.5, 0.7, 0.9], "tail": [0.5, 1.0, 1.5, 2.0]}
# cheap networks on three seeds, AlexNet on one; tests 4 and 5 are the ones that read moments
JOBS = [(net, t, seed) for seed in (0, 1, 2) for t in (4, 5) for net in ("patches", "ConfNet")] + [("AlexNet", 4, 0)]
OUT = HERE / "sweep/results.csv"
FIELDS = ["set", "thresholds", "model", "test", "seed", "kappa_test", "oa_test", "kappa_all", "seconds"]
MOMENTS = {}


def moments():
    """Profiles for every set, one after another: features.js writes to one file."""
    for name, values in SETS.items():
        subprocess.run(["node", str(HERE / "features.js")], check=True, env={**os.environ, "MOMENT": str(values)},
                       stdout=subprocess.DEVNULL)
        p = np.fromfile(HERE / "features/profiles.bin", np.uint8).reshape(148, train.H, train.W)
        MOMENTS[name] = p[116:].astype(np.float32)
    train.features()  # leave the default profiles on disk


def one(job):
    name, net, t, seed = job
    train.moment, train.SEED = MOMENTS[name], seed
    start = time.time()
    predicted = train.run(net, t, train.ITERATIONS)
    truth = train.gt[tuple(train.labelled.T)]
    k, oa = train.kappa(truth[train.test], predicted[train.test])
    return {"set": name, "thresholds": " ".join(map(str, SETS[name])), "model": net, "test": t, "seed": seed,
            "kappa_test": round(k, 6), "oa_test": round(oa, 6), "kappa_all": round(train.kappa(truth, predicted)[0], 6),
            "seconds": round(time.time() - start)}


def main():
    OUT.parent.mkdir(exist_ok=True)
    done = set()
    if OUT.exists():
        done = {(r["set"], r["model"], int(r["test"]), int(r["seed"])) for r in csv.DictReader(OUT.open())}
    else:
        OUT.write_text(",".join(FIELDS) + "\n")
    jobs = [(s, *j) for j in JOBS for s in SETS if (s, *j) not in done]
    print(len(jobs), "runs to do", flush=True)
    moments()
    with get_context("fork").Pool(3, maxtasksperchild=1) as pool, OUT.open("a", newline="") as f:
        for i, r in enumerate(pool.imap_unordered(one, jobs), 1):
            csv.DictWriter(f, FIELDS, lineterminator="\n").writerow(r)
            f.flush()
            print(f"{time.strftime('%T')} {i}/{len(jobs)} {r['set']} {r['model']} test {r['test']} seed {r['seed']}: {r['kappa_test']:.4f}", flush=True)
    print("sweep finished", flush=True)


if __name__ == "__main__":
    main()
