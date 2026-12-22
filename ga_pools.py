r"""
ga_pools.py
-----------
How does the number of action transitions affect how well DPDGen recovers a
policy?  Two processes (BPI2012, BPI2017), each with two and with four resource
pools: 11, 21, 14 and 28 action transitions at the same capacity.

    python ga_pools.py run [--models ...] [--reference spt dcl] [--workers 7]
    python ga_pools.py kpi [--workers 7]
    python ga_pools.py tables

Differences from ga_assignment_conf.py:

  * depth      as many rules as there are action transitions, so that a policy can
               name every action, POSTPONE included.
  * log        whole office days until there are MIN_DECISIONS decisions.
  * test log   TEST_LOG_DAYS further days.  Played no role in the search; the best
               run is chosen on the fitness, which only uses the training log.
  * seeds      no pre-knowledge only.

`kpi` simulates the best discovered policy of every case, and its reference, on
the days assignment_train.compare uses.  The net does not offer moments with one
possible assignment as decisions, so that assignment is made for either policy.
If a discovered policy decides to POSTPONE, nothing starts until the next arrival
or completion, when it is asked again.

Output lands in evaluation_results_pools/.
"""

import argparse
import contextlib
import io
import json
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np

import assignment_model as model
import ga_assignment_conf as conf
import ga_shared as shared
import policy_grammar as grammar
import symbolic_regression as sr
from ga_fitness import cosmetic_penalty
from policy_listing import listing

OUT = Path(__file__).resolve().parent / "evaluation_results_pools"

MODELS = {"bpi2012": ("BPI2012", 2), "bpi2012_4c": ("BPI2012", 4),
          "bpi2017_2c": ("BPI2017", 2), "bpi2017_4c": ("BPI2017", 4)}
REFERENCES    = ("spt", "dcl")
DAY           = 8.0
MIN_DECISIONS = shared.TARGET_DECISIONS
LOG_SEED      = conf.LOG_SEED          # 5000, 5001, ...
TEST_LOG_SEED, TEST_LOG_DAYS = 6000, 10
KPI_DAYS      = range(30_000, 30_200)  # assignment_train.TEST_DAYS


# ─── logs ─────────────────────────────────────────────────────────────────────

def _day_log(dataset, reference, seed):
    if reference == "spt":
        def make_system(s):
            pn = model.make_problem(dataset)
            pn.stream_seed = s
            return pn
        return sr.record_trace(conf.ShortestProcessingTime(conf.domain(dataset).transitions), make_system, 1, DAY, seed)
    import assignment_train as train            # only here: it needs torch
    import torch
    torch.set_num_threads(1)
    return train.record_log(dataset, train.DRLSolver(train.policy_file(dataset, reference)), [seed], DAY)


def _join(days):
    return sr.TargetTrace(sum((d.states for d in days), ()), sum((d.actions for d in days), ()))


@lru_cache(maxsize=None)
def log(dataset, reference):
    """Training log; returns it with its number of days."""
    days = []
    while sum(len(d) for d in days) < MIN_DECISIONS:
        days.append(_day_log(dataset, reference, LOG_SEED + len(days)))
    return _join(days), len(days)


@lru_cache(maxsize=None)
def test_log(dataset, reference):
    return _join([_day_log(dataset, reference, TEST_LOG_SEED + d) for d in range(TEST_LOG_DAYS)])


# ─── search ───────────────────────────────────────────────────────────────────

def make_experiment(dataset, reference):
    trace, d = log(dataset, reference)[0], conf.domain(dataset)

    def evaluate_primary(tree):
        return sr.primary_rate(trace.counts(tree))

    seed_policy = d.seed_policies["No"]
    return sr.Experiment(
        name=f"{dataset} {reference}", reference_label=f"pi_{reference}",
        config=shared.make_config(d.vocab, d.transitions, max_depth=len(d.transitions)),
        evaluate=sr.make_evaluator(evaluate_primary, conf.COSMETIC_CONFIG), evaluate_primary=evaluate_primary,
        cosmetic_config=conf.COSMETIC_CONFIG, seed_policies=[seed_policy], seed_policy=seed_policy,
        pop_size=shared.POP_SIZE, n_generations=shared.N_GENERATIONS, tournament_k=shared.TOURNAMENT_K,
        p_crossover=shared.P_CROSSOVER, elite_k=shared.ELITE_K, conformance_counts=trace.counts,
        scale_config=shared.SCALE_CONFIG)


def run_one(job):
    dataset, reference, seed = job
    experiment = make_experiment(dataset, reference)            # the log is not part of the compute time
    test_log(dataset, reference)
    wall, cpu = time.perf_counter(), time.process_time()
    curve = []                                                  # best fitness so far per generation
    tree, fitness = sr.run_ga(experiment, seed=seed, verbose=False,
                              on_generation=lambda rec: curve.append(1 + rec["best_fit"]))
    wall, cpu = time.perf_counter() - wall, time.process_time() - cpu
    (trace, days), test = log(dataset, reference), test_log(dataset, reference)
    wrong, n = trace.counts(tree)
    scored = test.counts(tree)                                  # None: cannot be evaluated on some state
    return {"model": dataset, "reference": reference, "ga_seed": seed, "fitness": 1 + fitness,
            "conformance": 1 - wrong / n, "penalty": cosmetic_penalty(tree, conf.COSMETIC_CONFIG),
            "conformance_test": 1 - scored[0] / scored[1] if scored else None,
            "decisions": n, "days": days, "decisions_test": len(test), "rules": len(sr.ite_nodes(tree)),
            "max_depth": len(conf.domain(dataset).transitions), "seconds": wall, "cpu_seconds": cpu,
            "policy": repr(tree), "tree": to_json(tree), "listing": listing(tree, 64), "curve": curve}


def to_json(node):
    """A policy tree as nested lists; `from_json` is the inverse.  Needed because repr is not parsed back."""
    if hasattr(node, "__dataclass_fields__"):
        return [type(node).__name__, *(to_json(getattr(node, f)) for f in node.__dataclass_fields__)]
    return node


def from_json(x):
    return getattr(grammar, x[0])(*map(from_json, x[1:])) if isinstance(x, list) else x


def result_file(dataset, reference):
    return OUT / f"{dataset}_{reference}.json"


def load(dataset, reference):
    f = result_file(dataset, reference)
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None


def best_run(runs):
    return max(runs, key=lambda r: r["fitness"])


def run(models, references, seeds, workers):
    OUT.mkdir(exist_ok=True)
    print(f"{'model':<12}{'policy':<7}{'days':<5}{'dec.':<6}{'fitness':<9}{'conf.':<7}{'test':<7}{'mean +- sd':<16}{'rules':<6}CPU s per run", flush=True)
    with ProcessPoolExecutor(workers) as pool:
        cases = [(d, r) for d in models for r in references]
        futures = {c: [pool.submit(run_one, (*c, s)) for s in seeds] for c in cases}
        for (d, r), fs in futures.items():
            runs = [f.result() for f in fs]
            result_file(d, r).write_text(json.dumps(runs, indent=1), encoding="utf-8")
            b, c = best_run(runs), [x["conformance"] for x in runs]
            print(f"{d:<12}{r:<7}{b['days']:<5}{b['decisions']:<6}{b['fitness']:<9.3f}{b['conformance']:<7.3f}{b['conformance_test']:<7.3f}"
                  f"{f'{np.mean(c):.3f} +- {np.std(c, ddof=1):.3f}':<16}{b['rules']:<6}{np.mean([x['cpu_seconds'] for x in runs]):.0f}", flush=True)


# ─── KPI ──────────────────────────────────────────────────────────────────────

class TreeSolver:
    """Drives the net with a policy tree; see the docstring of this file."""

    def __init__(self, tree):
        self.tree, self.decisions, self.waits = tree, 0, 0

    def choose(self, net, _tokens, bindings):
        options = {}
        for i, b in enumerate(bindings):
            if b[2] is not None:                                # the entry for postponing has no transition
                options.setdefault(b[2]._id, []).append(i)
        action = next(iter(options))
        if len(options) > 1:
            self.decisions += 1
            action = self.tree.evaluate(sr.RecordedState(net, options))
        if action == "postpone":
            self.waits += 1
            return "postpone"
        return min(options[action], key=lambda i: bindings[i][0][0][1].time)     # oldest work item


def tree_day(dataset, tree, day):
    from gympn.solvers import HeuristicSolver
    pn = model.make_problem(dataset, allow_postpone=True)
    pn.stream_seed, pn.record, solver = day, True, TreeSolver(tree)
    with contextlib.redirect_stdout(io.StringIO()):
        pn.testing_run(HeuristicSolver(solver.choose), length=DAY)
    return pn, solver


def _kpi_days(job):
    """Per day: case-hours in the system, mean cycle time, finished cases, decisions, decisions without an assignment."""
    dataset, policy, days = job
    if policy in REFERENCES:
        import assignment_train as train
        import torch
        torch.set_num_threads(1)
        solver = (model.heuristic_solver(model.spt) if policy == "spt" else
                  train.DRLSolver(train.policy_file(dataset, policy)))
        runs = [(train.run_day(dataset, solver, d), None) for d in days]
    else:
        tree = from_json(json.loads(policy))
        runs = [tree_day(dataset, tree, d) for d in days]
    return [(-pn.reward, float(np.mean([c["cycle_time"] for c in pn.case_log])), len(pn.case_log),
             s.decisions if s else 0, s.waits if s else 0) for pn, s in runs]


def kpi(workers, days=KPI_DAYS):
    jobs = {}
    for d in MODELS:
        for r in REFERENCES:
            if runs := load(d, r):
                jobs[d, r, "reference"] = r
                jobs[d, r, "discovered"] = json.dumps(best_run(runs)["tree"])
    chunks, out = [list(days)[i::workers] for i in range(workers)], []
    with ProcessPoolExecutor(workers) as pool:
        futures = {k: [pool.submit(_kpi_days, (k[0], p, c)) for c in chunks] for k, p in jobs.items()}
        for (d, r, which), fs in futures.items():
            rows = {day: x for c, f in zip(chunks, fs) for day, x in zip(c, f.result())}
            out.append({"model": d, "reference": r, "policy": which, "days": [rows[day] for day in days]})
    (OUT / "kpi.json").write_text(json.dumps(out), encoding="utf-8")
    for row in kpi_table().values():
        print(row)


def kpi_table():
    """Per case: mean cycle time and cost, and their paired differences with the reference (95% CI).

    The results table reports the cost, the case-hours in the system: the cycle
    time only covers finished cases, so leaving cases unfinished makes it look better."""
    data = {(x["model"], x["reference"], x["policy"]): np.array(x["days"], float)
            for x in json.loads((OUT / "kpi.json").read_text(encoding="utf-8"))}
    table = {}
    for (d, r, which), t in data.items():
        ref = data[d, r, "reference"]
        diff, ct = t[:, 0] - ref[:, 0], t[:, 1] - ref[:, 1]
        table[d, r, which] = {
            "case": (d, r, which), "cycle_time": round(t[:, 1].mean(), 4), "cost": round(t[:, 0].mean(), 2),
            "cost_diff": round(diff.mean(), 2), "cost_ci": round(1.96 * diff.std(ddof=1) / len(diff) ** 0.5, 2),
            "cycle_time_diff": round(ct.mean(), 4), "cycle_time_ci": round(1.96 * ct.std(ddof=1) / len(ct) ** 0.5, 4),
            "no_assignment": round(t[:, 4].sum() / max(1, t[:, 3].sum()), 3)}
    return table


# ─── tables ───────────────────────────────────────────────────────────────────

# The four processes with a known policy: label, policy and, for reference, the published runs
# (from before FIRE implied availability) per pre-knowledge setting: fitness, conformance, penalty,
# mean and SD of the conformance over the 20 runs and seconds per run.  The table uses only the
# label and policy; its numbers come from ga_known.py (evaluation_results_known).
PUBLISHED = [
    ("Cat I",    "batch", ((0.992, 1.000,  8, 0.994, 0.028, 13), (0.990, 1.000, 10, 0.975, 0.051, 13))),
    ("Cat II-a", "sla",   ((0.983, 0.998, 15, 0.987, 0.004, 13), (0.983, 0.998, 15, 0.988, 0.005, 13))),
    ("Cat II-b", "rate",  ((0.612, 0.630, 18, 0.465, 0.042, 17), (0.777, 0.798, 21, 0.781, 0.031, 15))),
    ("Cat II-c", "prio",  ((0.993, 1.000,  7, 0.952, 0.068, 21), (0.993, 1.000,  7, 0.956, 0.069, 17))),
]

HEAD = r"""\begin{table*}[t]
  \centering
  \captionsetup{font={sf,small}, labelfont={bf,color=scolor}, labelsep=colon}
  \caption{%s}
  \label{%s}
  \small
  \setlength{\tabcolsep}{%s}
  \renewcommand{\arraystretch}{1.05}
  \begin{tabular}{@{}%s@{}}
  \toprule
%s
  \midrule
%s
  \bottomrule
  \end{tabular}
\end{table*}
"""

COMMON = (r"\emph{Best run} is the run with the highest fitness out of 20; \emph{Separate log} is its conformance "
          r"on a log that is not used during discovery. \emph{All runs} gives the mean and standard deviation "
          r"of the conformance over the 20 runs.")
TIME = r" \emph{Time} is the mean compute time per run."

ISC_CAPTION = (r"DPDGen results for the processes with a known normative policy (Category I to II-c, "
               r"normative policy in parentheses), with and without pre-knowledge. " + COMMON + TIME)

BPI_CAPTION = (r"DPDGen results for the semi-synthetic processes from the BPI2012 and BPI2017 event logs "
               r"with 2 and 4 resource pools (normative policy in parentheses), without pre-knowledge. " + COMMON +
               r" \emph{Total time in system} is the time that all cases together spend in the process "
               r"during an 8-hour day, averaged over 200 simulated days, under the normative and the "
               r"discovered policy." + TIME)

ISC_HEADER = r"""   &  & \multicolumn{4}{c}{\textbf{Best run}} & \textbf{All runs} & \\
  \cmidrule(lr){3-6}\cmidrule(lr){7-7}
  \textbf{Process} & \textbf{Pre-knowledge} & \textbf{Fitness} & \textbf{Conformance} & \textbf{Penalty} & \textbf{Separate log} & \textbf{Conformance} & \textbf{Time (s)} \\"""

BPI_HEADER = r"""   &  & \multicolumn{4}{c}{\textbf{Best run}} & \textbf{All runs} & \multicolumn{2}{c}{\textbf{Total time in system}} & \\
  \cmidrule(lr){3-6}\cmidrule(lr){7-7}\cmidrule(lr){8-9}
   &  &  &  &  &  &  & \textbf{Normative} & \textbf{Discovered} & \textbf{Time} \\
  \textbf{Process} & \textbf{Pools} & \textbf{Fitness} & \textbf{Conformance} & \textbf{Penalty} & \textbf{Separate log} & \textbf{Conformance} & \textbf{(h/day)} & \textbf{(h/day)} & \textbf{(s)} \\"""


def tables():
    """The two results tables of the paper (ISC processes, BPI processes); empty where a run has not finished."""
    kpis = kpi_table() if (OUT / "kpi.json").exists() else {}

    def lines(rows):
        return "\n".join("  " + " & ".join(row) + r" \\" for row in rows)

    def cell(text, n):
        return [rf"\multirow{{{n}}}{{*}}{{{text}}}"]

    def results(runs):
        b, c = best_run(runs), [x["conformance"] for x in runs]
        return [rf"\textbf{{{b['fitness']:.3f}}}", f"{b['conformance']:.3f}", f"{b['penalty']:.3f}",
                "--" if b["conformance_test"] is None else f"{b['conformance_test']:.3f}",
                f"{np.mean(c):.3f} $\\pm$ {np.std(c, ddof=1):.3f}"]

    def seconds_per_run(runs):
        return f"{np.mean([x['cpu_seconds'] for x in runs]):.0f}"

    known, semi = [], []
    files = [[OUT.parent / "evaluation_results_known" / f"{key}_{pre}.json" for pre in ("no", "yes")]
             for key in ("batching", "choice_sl", "ratelimit", "priority")]
    for (name, policy, _), fs in zip(PUBLISHED, files):
        rows = []
        for i, f in enumerate(fs):
            runs = json.loads(f.read_text(encoding="utf-8"))
            first = cell(rf"{name.replace('Cat', 'Category')} ($\pi_{{{policy}}}$)", 2) if i == 0 else [""]
            rows.append([*first, ("No", "Yes")[i], *results(runs), seconds_per_run(runs)])
        known.append(lines(rows))
    for name in dict.fromkeys(name for name, _ in MODELS.values()):
        own, rows = [(d, pools) for d, (n, pools) in MODELS.items() if n == name], []
        for r in REFERENCES:
            for i, (d, pools) in enumerate(own):
                row = cell(rf"\begin{{tabular}}{{@{{}}l@{{}}}}{name}\\($\pi_{{{r.upper()}}}$)\end{{tabular}}", len(own)) if i == 0 else [""]
                row.append(str(pools))
                runs = load(d, r)
                row += results(runs) if runs else [""] * 5
                row += [f"{k['cost']:.1f}" if (k := kpis.get((d, r, which))) else ""
                        for which in ("reference", "discovered")]
                row.append(seconds_per_run(runs) if runs else "")
                rows.append(row)
        semi.append(lines(rows))
    space = "\n  \\addlinespace\n"
    out = OUT.parent / "paper_tables"
    isc = HEAD % (ISC_CAPTION, "tab:quantitative_isc", "3pt", "l c r r r r c r", ISC_HEADER, space.join(known))
    bpi = HEAD % (BPI_CAPTION, "tab:quantitative_bpi", "3pt", "l c r r r r c r r r", BPI_HEADER, space.join(semi))
    (out / "results_isc.tex").write_text(isc, encoding="utf-8")
    (out / "results_bpi.tex").write_text(bpi, encoding="utf-8")
    print(isc, bpi, sep="\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["run", "kpi", "tables"])
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--reference", nargs="+", choices=REFERENCES, default=list(REFERENCES))
    parser.add_argument("--seeds", type=int, nargs="+", default=list(conf.GA_SEEDS))
    parser.add_argument("--workers", type=int, default=7)
    args = parser.parse_args()
    if args.command == "run":
        run(args.models, args.reference, args.seeds, args.workers)
    elif args.command == "kpi":
        kpi(args.workers)
    else:
        tables()


if __name__ == "__main__":
    main()
