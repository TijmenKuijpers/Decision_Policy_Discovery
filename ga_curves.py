"""
ga_curves.py
------------
Rerun DPDGen to record the convergence curves (best fitness so far per
generation) for the convergence figure, without touching the result files of
ga_known.py and ga_pools.py.  The search is deterministic, so every rerun must
find the policy stored in those files; this is checked.

    python ga_curves.py [--processes ...] [--workers 7]

Output: evaluation_results_curves/{name}.json, one list of
{ga_seed, fitness, policy, curve} per process and pre-knowledge or reference.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import ga_known
import ga_pools

OUT = Path(__file__).resolve().parent / "evaluation_results_curves"

# name -> (runner, job without the seed, stored results)
CASES = {**{f"{k}_{p.lower()}": (ga_known.run_one, (k, p), ga_known.result_file(k, p))
            for k in ga_known.PROCESSES for p in ga_known.PRE_KNOWLEDGE},
         **{f"{d}_{r}": (ga_pools.run_one, (d, r), ga_pools.result_file(d, r))
            for d in ga_pools.MODELS for r in ga_pools.REFERENCES}}


def run(job):
    name, seed = job
    runner, args, _ = CASES[name]
    r = runner((*args, seed))
    return {"ga_seed": seed, "fitness": r["fitness"], "policy": r["policy"], "curve": r["curve"]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    parser.add_argument("--workers", type=int, default=7)
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    stored = {n: json.loads(CASES[n][2].read_text(encoding="utf-8")) for n in args.cases}
    # the slowest cases first, so the pool is not left waiting for them at the end
    jobs = sorted(((n, r["ga_seed"]) for n in args.cases for r in stored[n]),
                  key=lambda j: -max(r["cpu_seconds"] for r in stored[j[0]]))
    with ProcessPoolExecutor(args.workers) as pool:
        done = dict(zip(jobs, pool.map(run, jobs)))
    for n in args.cases:
        runs = [done[(n, r["ga_seed"])] for r in stored[n]]
        same = sum(a["policy"] == b["policy"] for a, b in zip(runs, stored[n]))
        (OUT / f"{n}.json").write_text(json.dumps(runs), encoding="utf-8")
        print(f"{n:<16} {same}/{len(runs)} policies identical to the stored runs", flush=True)


if __name__ == "__main__":
    main()
