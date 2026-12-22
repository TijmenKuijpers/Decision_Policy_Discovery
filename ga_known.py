"""
ga_known.py
-----------
The four processes with a known normative policy (Cat I to II-c), 20 replications
each, run in parallel.  Needs gympn >= 0.2.0.

    python ga_known.py [--processes ...] [--seeds ...] [--workers 3]

Same experiment as run_n20.py: targets, logs, seed policies, seeds and search
settings.  Also reported: the conformance on a separate log of TEST_ROLLOUTS rollouts with
other random seeds, which plays no role in the search, and the compute time.

Output lands in evaluation_results_known/; `python ga_pools.py tables` puts it in
the results table.
"""

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import numpy as np

import evaluation as ev
import symbolic_regression as sr
from ga_fitness import cosmetic_penalty
from ga_pools import best_run, to_json
from policy_listing import listing
from run_n20 import ALL_SEEDS

OUT = Path(__file__).resolve().parent / "evaluation_results_known"
PROCESSES = tuple(ev.SPEC_BUILDERS)                 # batching, choice_sl, ratelimit, priority
PRE_KNOWLEDGE = ("No", "Yes")
TEST_ROLLOUTS, TEST_SEED_OFFSET = 10, 500           # the training log uses offsets 0, 1, ...


@lru_cache(maxsize=None)
def spec(key):
    return ev.SPEC_BUILDERS[key]()


@lru_cache(maxsize=None)
def test_log(key):
    m = spec(key).module
    cache = sr.TraceCache(m._TRACES.make_system, m._TRACES.seed_base + TEST_SEED_OFFSET, m._TRACES.pick_binding)
    return cache.trace(m.REFERENCE_POLICY, TEST_ROLLOUTS, m.HORIZON)


def run_one(job):
    key, pre_knowledge, seed = job
    m, seeds = spec(key).module, spec(key).seed_sets[PRE_KNOWLEDGE.index(pre_knowledge)].trees
    experiment = replace(m.EXPERIMENT, seed_policies=list(seeds), seed_policy=seeds[0])
    wrong_ref, n = m.conformance_counts(m.REFERENCE_POLICY)     # records the log: not part of the compute time
    assert wrong_ref == 0
    test = test_log(key)
    wall, cpu = time.perf_counter(), time.process_time()
    curve = []                                                  # best fitness so far per generation
    tree, fitness = sr.run_ga(experiment, seed=seed, verbose=False,
                              on_generation=lambda rec: curve.append(1 + rec["best_fit"]))
    wall, cpu = time.perf_counter() - wall, time.process_time() - cpu
    wrong, _ = m.conformance_counts(tree)
    scored = test.counts(tree)                                  # None: cannot be evaluated on some state
    return {"process": key, "pre_knowledge": pre_knowledge, "ga_seed": seed, "fitness": 1 + fitness,
            "conformance": 1 - wrong / n, "penalty": cosmetic_penalty(tree, m.COSMETIC_CONFIG),
            "conformance_test": 1 - scored[0] / scored[1] if scored else None, "decisions": n,
            "decisions_test": len(test), "rules": len(sr.ite_nodes(tree)), "seconds": wall, "cpu_seconds": cpu,
            "policy": repr(tree), "tree": to_json(tree), "listing": listing(tree, 64), "curve": curve}


def result_file(key, pre_knowledge):
    return OUT / f"{key}_{pre_knowledge.lower()}.json"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--processes", nargs="+", choices=PROCESSES, default=list(PROCESSES))
    parser.add_argument("--seeds", type=int, nargs="+", default=list(ALL_SEEDS))
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    print(f"{'process':<11}{'pre-know.':<10}{'fitness':<9}{'conf.':<7}{'test':<7}{'mean +- sd':<16}{'rules':<6}CPU s per run", flush=True)
    with ProcessPoolExecutor(args.workers) as pool:
        futures = {(k, p): [pool.submit(run_one, (k, p, s)) for s in args.seeds]
                   for k in args.processes for p in PRE_KNOWLEDGE}
        for (k, p), fs in futures.items():
            runs = [f.result() for f in fs]
            result_file(k, p).write_text(json.dumps(runs, indent=1), encoding="utf-8")
            b, c = best_run(runs), [r["conformance"] for r in runs]
            test = "n/a" if b["conformance_test"] is None else f"{b['conformance_test']:.3f}"
            print(f"{k:<11}{p:<10}{b['fitness']:<9.3f}{b['conformance']:<7.3f}{test:<7}"
                  f"{f'{np.mean(c):.3f} +- {np.std(c, ddof=1):.3f}':<16}{b['rules']:<6}{np.mean([r['cpu_seconds'] for r in runs]):.0f}", flush=True)


if __name__ == "__main__":
    main()
