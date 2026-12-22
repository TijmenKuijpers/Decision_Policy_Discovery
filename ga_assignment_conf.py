r"""
ga_assignment_conf.py
---------------------
Genetic-algorithm conformance search on the semi-synthetic task-assignment
processes (assignment_model.py).  Needs gympn >= 0.2.0.

    python ga_assignment_conf.py bpi2012 [--reference spt dcl ppo] [--depth 6] [--seeds 42 7 ...]

Reference policies
------------------
    spt   Shortest processing time: of all transitions that can fire, fire the
          one with the smallest `processing_time` * `factor`.
    dcl   The policy trained with Deep Controlled Learning (assignment_dcl.py).
    ppo   The policy trained with PPO (assignment_train.py).

Unlike in the other four drivers a reference is not a tree of the policy grammar
but a black box.  Discovery only sees the log of (state, action) pairs it
leaves behind.

Seed policies
-------------
As in evaluation.py, every reference is searched from a random policy ("no
pre-knowledge") and from a partial one ("some pre-knowledge"): work on the
shortest activity first, otherwise on the most common one (PARTIAL), both with a
fast resource.

All genetic-algorithm settings are the shared ones.  Only the depth deviates
from them: there are 11 or more action transitions here, and MAX_DEPTH = 3 allows
a policy to name at most four.  It is the number of activities instead.

Output lands in evaluation_results_<dataset>/: results_<reference>.json and, as in
Table 5 of the paper, table5.tex with the seed and best discovered policies.
"""

import argparse
import json
import random
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import assignment_model as model
import ga_shared as shared
from ga_fitness import cosmetic_penalty
import symbolic_regression as sr
from policy_grammar import ALL, ENABLED, Compare, Count, Fire, IfThenElse, Number
from policy_listing import listing

# ─── domain ───────────────────────────────────────────────────────────────────

# The log: office days, each starting empty, or the first HORIZON hours of one.
# Together these yield about 500 decision points, the shared log size.
N_ROLLOUTS = {"bpi2012": 3, "bpi2017": 1, "bpi2017_2c": 1, "micro": 3, "cons": 3}
HORIZON    = {"bpi2012": 8.0, "bpi2017": 2.5, "bpi2017_2c": 8.0, "micro": 160.0, "cons": 40.0}
LOG_SEED   = 5000

# The partial seed policy: this activity first, otherwise that one.
PARTIAL = {"bpi2012": ("call_after_offers", "complete_application"),
           "bpi2017": ("call_after_offers", "complete_application"),
           "bpi2012_4c": ("call_after_offers", "complete_application"),
           "bpi2017_2c": ("call_after_offers", "complete_application"),
           "bpi2017_4c": ("call_after_offers", "complete_application"),
           "micro":   ("reissue_invoice", "invoice_entry"),
           "cons":    ("submit_request", "validate_request")}

# The twenty replications of run_n20.py.
GA_SEEDS = (42, 7, 13, 101, 2024, 100, 200, 300, 400, 500, 600, 700, 800, 900,
            1000, 1100, 1200, 1300, 1400, 1500)


def out_dir(dataset: str) -> Path:
    return Path(__file__).resolve().parent / f"evaluation_results_{dataset}"


class Domain:
    """What a driver fixes per process: places, features, actions and seeds."""

    def __init__(self, dataset: str):
        net = model.make_problem(dataset)
        queues, resources = list(net.activity_names), [f"resource_{f}" for f in net.factors]
        self.places = ["arrival", *queues, *resources, "in_progress"]
        self.transitions = list(net.transition_names)
        self.attr_features = [(q, "processing_time") for q in queues] + [(r, "factor") for r in resources]
        self.vocab = shared.make_vocab(self.places, self.attr_features)
        self.max_depth = len(queues)
        fast, (first, otherwise) = min(net.factors), PARTIAL[dataset]
        self.seed_policies = {
            # No pre-knowledge: one policy drawn at random from the grammar.
            "No": sr.rnd_policy(random.Random(15), self.config()),
            # Some pre-knowledge: one right rule and the most common action.
            "Yes": IfThenElse(
                condition=Compare(">", Count(first, ALL), Number(0)),
                then=Fire(f"{first}_{fast}"),
                else_=Fire(f"{otherwise}_{fast}"),
            )}

    def config(self, max_depth: int | None = None):
        return shared.make_config(self.vocab, self.transitions, max_depth=max_depth or self.max_depth)


domain = lru_cache(maxsize=None)(Domain)

# ─── reference policy (pi_spt) ────────────────────────────────────────────────

class ShortestProcessingTime:
    """pi_spt as a black box: state -> name of the transition to fire."""

    def __init__(self, transitions):
        self.transitions = transitions

    def evaluate(self, state):
        best, best_time = "postpone", float("inf")
        for transition in self.transitions:
            queue, factor = transition.rsplit("_", 1)
            items = state.selected(queue, ENABLED)
            resources = state.selected(f"resource_{factor}", ENABLED)
            if items and resources:
                t = (min(i.value["processing_time"] for i in items)
                     * min(r.value["factor"] for r in resources))
                if t < best_time:
                    best, best_time = transition, t
        return best

    def __repr__(self):
        return "SPT"


REFERENCES = ("spt", "dcl", "ppo")

COSMETIC_CONFIG = shared.COSMETIC_CONFIG

# ─── the logs ─────────────────────────────────────────────────────────────────

@lru_cache(maxsize=None)
def log(dataset: str, reference: str) -> sr.TargetTrace:
    """The decision points *reference* reaches, with the actions it takes."""
    if reference == "spt":
        def make_system(seed):
            pn = model.make_problem(dataset)
            pn.stream_seed = seed
            return pn

        return sr.record_trace(ShortestProcessingTime(domain(dataset).transitions), make_system,
                               N_ROLLOUTS[dataset], HORIZON[dataset], LOG_SEED)
    import assignment_train as train            # only here: it needs torch
    solver = train.DRLSolver(train.policy_file(dataset, reference))
    return train.record_log(dataset, solver, range(LOG_SEED, LOG_SEED + N_ROLLOUTS[dataset]),
                            HORIZON[dataset])


# ─── experiment record ────────────────────────────────────────────────────────

def make_experiment(dataset: str, reference: str, pre_knowledge: str, max_depth: int) -> sr.Experiment:
    trace = log(dataset, reference)

    def evaluate_primary(tree):
        return sr.primary_rate(trace.counts(tree))

    seed_policy = domain(dataset).seed_policies[pre_knowledge]
    return sr.Experiment(
        name=f"{dataset} task assignment, max depth {max_depth}",
        reference_label=f"pi_{reference}",
        config=domain(dataset).config(max_depth),
        evaluate=sr.make_evaluator(evaluate_primary, COSMETIC_CONFIG),
        evaluate_primary=evaluate_primary,
        cosmetic_config=COSMETIC_CONFIG,
        seed_policies=[seed_policy],
        seed_policy=seed_policy,
        pop_size=shared.POP_SIZE,
        n_generations=shared.N_GENERATIONS,
        tournament_k=shared.TOURNAMENT_K,
        p_crossover=shared.P_CROSSOVER,
        elite_k=shared.ELITE_K,
        conformance_counts=trace.counts,
        scale_config=shared.SCALE_CONFIG,
    )


def run_one(job) -> dict:
    """One replication, scored as in Table 4."""
    dataset, reference, pre_knowledge, depth, seed = job
    t0 = time.time()
    curve = []
    tree, fitness = sr.run_ga(make_experiment(dataset, reference, pre_knowledge, depth), seed=seed, verbose=False,
                              on_generation=lambda g: curve.append(g["best_fit"]))
    divergences, decisions = log(dataset, reference).counts(tree)
    return {"reference": reference, "pre_knowledge": pre_knowledge, "max_depth": depth, "ga_seed": seed,
            "fitness": 1 + fitness,                       # run_ga maximises fitness - 1
            "conformance": 1 - divergences / decisions,
            "penalty": cosmetic_penalty(tree, COSMETIC_CONFIG),
            "divergences": divergences, "decisions": decisions, "seconds": time.time() - t0,
            "seed_policy": listing(domain(dataset).seed_policies[pre_knowledge]),
            "policy": repr(tree), "listing": listing(tree, 64), "curve": curve}


def best_run(runs):
    return max(runs, key=lambda r: r["fitness"])


# ─── Table 5 ──────────────────────────────────────────────────────────────────

_TEX_HEAD = r"""\documentclass{article}
\usepackage[paperwidth=297mm,paperheight=340mm,margin=12mm]{geometry}
\usepackage{xcolor,listings,booktabs,array}
\pagestyle{empty}
\definecolor{kw}{HTML}{5B2C83}\definecolor{op}{HTML}{1F4E9E}
\definecolor{feat}{HTML}{1B7F6B}\definecolor{act}{HTML}{A03A2A}
\lstdefinelanguage{policy}{
  morekeywords={IF,THEN,ELSE}, morekeywords=[2]{AND,OR,NOT},
  morekeywords=[3]{COUNT,SUM,MIN,MAX,MEAN,CLOCK}, morekeywords=[4]{FIRE,POSTPONE},
  alsoletter={_}, sensitive=true}
\lstset{language=policy, basicstyle=\ttfamily\scriptsize, columns=fullflexible, keepspaces=true,
  keywordstyle=\color{kw}\bfseries, keywordstyle=[2]\color{op}\bfseries,
  keywordstyle=[3]\color{feat}\bfseries, keywordstyle=[4]\color{act}\bfseries,
  aboveskip=2pt, belowskip=2pt}
\begin{document}
"""


def table5(dataset: str, results, depth: int) -> str:
    """Seed and discovered policies, best-fitness run per configuration."""
    head = _TEX_HEAD if depth <= 7 else _TEX_HEAD.replace("paperheight=340mm", "paperheight=450mm")
    tex = [head + r"\begin{tabular}{@{}llp{0.40\linewidth}p{0.40\linewidth}@{}}",
           r"\toprule", r"\textbf{Policy} & \textbf{Pre-know.} & \textbf{Seed policy} & \textbf{Discovered policy} \\"]
    for reference in dict.fromkeys(r["reference"] for r in results):
        tex.append(r"\midrule")
        for i, pre in enumerate(("No", "Yes")):
            runs = [r for r in results
                    if (r["reference"], r["pre_knowledge"], r["max_depth"]) == (reference, pre, depth)]
            cell = "\\begin{{lstlisting}}\n{}\n\\end{{lstlisting}}".format
            name = rf"$\pi_{{\mathit{{{reference.upper()}}}}}$" if i == 0 else ""
            tex.append(f"{name} & {pre} &\n{cell(listing(domain(dataset).seed_policies[pre], 64))}\n&\n"
                       f"{cell(best_run(runs)['listing'])}\n\\\\")
    return "\n".join(tex + [r"\bottomrule", r"\end{tabular}", r"\end{document}", ""])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=model.DATASETS)
    parser.add_argument("--reference", nargs="+", choices=REFERENCES, default=list(REFERENCES))
    parser.add_argument("--depth", type=int, nargs="+", help="default: the number of activities")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(GA_SEEDS))
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    args.out = args.out or out_dir(args.dataset)
    args.depth = args.depth or [domain(args.dataset).max_depth]

    jobs = [(args.dataset, r, k, d, s) for r in args.reference for k in ("No", "Yes") for d in args.depth for s in args.seeds]
    with ProcessPoolExecutor(min(args.workers, len(jobs))) as pool:
        results = list(pool.map(run_one, jobs))
    args.out.mkdir(exist_ok=True)

    print(f"{'policy':<7}{'pre-know.':<10}{'depth':<6}{'fitness':<9}{'conform.':<10}{'pen. x1e-3':<11}"
          f"{'remine':<8}{'conformance min / median':<26}s per run")
    for reference in args.reference:
        own = [r for r in results if r["reference"] == reference]
        (args.out / f"results_{reference}.json").write_text(json.dumps(own, indent=1), encoding="utf-8")
        for depth in args.depth:
            for pre in ("No", "Yes"):
                runs = [r for r in own if (r["pre_knowledge"], r["max_depth"]) == (pre, depth)]
                b, c = best_run(runs), sorted(r["conformance"] for r in runs)
                remine = sum(r["divergences"] <= 0.05 * r["decisions"] for r in runs)
                print(f"{reference:<7}{pre:<10}{depth:<6}{b['fitness']:<9.3f}{b['conformance']:<10.3f}"
                      f"{1000 * b['penalty']:<11.1f}{f'{remine}/{len(runs)}':<8}"
                      f"{f'{c[0]:.3f} / {c[len(c) // 2]:.3f}':<26}{sum(r['seconds'] for r in runs) / len(runs):.0f}")

    # The table covers every reference with results on disk, also from earlier runs.
    stored = [r for ref in REFERENCES if (f := args.out / f"results_{ref}.json").exists()
              for r in json.loads(f.read_text(encoding="utf-8"))]
    for depth in args.depth:
        name = "table5.tex" if depth == domain(args.dataset).max_depth else f"table5_depth{depth}.tex"
        rows = [r for r in stored if r["max_depth"] == depth]
        (args.out / name).write_text(table5(args.dataset, rows, depth), encoding="utf-8")


if __name__ == "__main__":
    main()
