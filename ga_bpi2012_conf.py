r"""
ga_bpi2012_conf.py
------------------
Genetic-algorithm conformance search on the semi-synthetic BPI2012
task-assignment process (bpi2012_model.py).  Needs gympn >= 0.2.0.

    python ga_bpi2012_conf.py [--reference spt dcl ppo] [--depth 6] [--seeds 42 7 ...]

Reference policies
------------------
    spt   Shortest processing time: of all transitions that can fire, fire the
          one with the smallest `processing_time` * `factor`.
    dcl   The policy trained with Deep Controlled Learning (bpi2012_dcl.py).
    ppo   The policy trained with PPO (bpi2012_train.py).

Unlike in the other four drivers a reference is not a tree of the policy grammar
but a black box.  Discovery only sees the log of (state, action) pairs it
leaves behind.

Seed policies
-------------
As in evaluation.py, every reference is searched from a random policy ("no
pre-knowledge") and from a partial one ("some pre-knowledge"): work on
call_after_offers first, otherwise on complete_application, both with a fast
resource.

All genetic-algorithm settings are the shared ones.  Only the depth deviates
from them: there are 11 action transitions here, and MAX_DEPTH = 3 allows a
policy to name at most four.

Output lands in evaluation_results_bpi2012/: results_<reference>.json and, as in
Table 5 of the paper, table5.tex with the seed and best discovered policies.
"""

import argparse
import json
import random
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import bpi2012_model as model
import ga_shared as shared
from ga_fitness import cosmetic_penalty
import symbolic_regression as sr
from policy_grammar import ALL, ENABLED, Compare, Count, Fire, IfThenElse, Number
from policy_listing import listing

# ─── domain ───────────────────────────────────────────────────────────────────

_NET = model.make_bpi2012()

QUEUES        = list(_NET.activity_names)
RESOURCES     = [f"resource_{f}" for f in _NET.factors]
PLACES        = ["arrival", *QUEUES, *RESOURCES, "in_progress"]
TRANSITIONS   = list(_NET.transition_names)
ATTR_FEATURES = [(q, "processing_time") for q in QUEUES] + [(r, "factor") for r in RESOURCES]

# The log: office days of 8 hours, each starting empty.  3 days yield about 500
# decision points, the shared log size.
N_ROLLOUTS = 3
HORIZON    = 8.0
LOG_SEED   = 5000

MAX_DEPTH = 6

# The twenty replications of run_n20.py.
GA_SEEDS = (42, 7, 13, 101, 2024, 100, 200, 300, 400, 500, 600, 700, 800, 900,
            1000, 1100, 1200, 1300, 1400, 1500)

OUT_DIR = Path(__file__).resolve().parent / "evaluation_results_bpi2012"

# ─── reference policy (pi_spt) ────────────────────────────────────────────────

class ShortestProcessingTime:
    """pi_spt as a black box: state -> name of the transition to fire."""

    def evaluate(self, state):
        best, best_time = "postpone", float("inf")
        for transition in TRANSITIONS:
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

# ─── seed policies ────────────────────────────────────────────────────────────

COSMETIC_CONFIG = shared.COSMETIC_CONFIG

VOCAB = shared.make_vocab(PLACES, ATTR_FEATURES)


def make_config(max_depth: int = MAX_DEPTH):
    return shared.make_config(VOCAB, TRANSITIONS, max_depth=max_depth)


# No pre-knowledge: one policy drawn at random from the grammar.
SEED_NONE = sr.rnd_policy(random.Random(15), make_config())

# Some pre-knowledge: one right rule and the most common action.
SEED_SOME = IfThenElse(
    condition=Compare(">", Count("call_after_offers", ALL), Number(0)),
    then=Fire("call_after_offers_0.86"),
    else_=Fire("complete_application_0.86"),
)

SEED_POLICIES = {"No": SEED_NONE, "Yes": SEED_SOME}

# ─── the logs ─────────────────────────────────────────────────────────────────

def make_system(seed):
    pn = model.make_bpi2012()
    pn.stream_seed = seed
    return pn


@lru_cache(maxsize=None)
def log(reference: str, n_rollouts: int = N_ROLLOUTS, seed_base: int = LOG_SEED) -> sr.TargetTrace:
    """The decision points *reference* reaches, with the actions it takes."""
    if reference == "spt":
        return sr.record_trace(ShortestProcessingTime(), make_system, n_rollouts, HORIZON, seed_base)
    import bpi2012_train            # only here: it needs torch
    solver = bpi2012_train.DRLSolver(bpi2012_train.POLICY_FILES[reference])
    return bpi2012_train.record_log(solver, range(seed_base, seed_base + n_rollouts))


# ─── experiment record ────────────────────────────────────────────────────────

def make_experiment(reference: str = "spt", pre_knowledge: str = "No",
                    max_depth: int = MAX_DEPTH) -> sr.Experiment:
    trace = log(reference)

    def evaluate_primary(tree):
        return sr.primary_rate(trace.counts(tree))

    seed_policy = SEED_POLICIES[pre_knowledge]
    return sr.Experiment(
        name=f"BPI2012 task assignment, max depth {max_depth}",
        reference_label=f"pi_{reference}",
        config=make_config(max_depth),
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
    reference, pre_knowledge, depth, seed = job
    t0 = time.time()
    curve = []
    tree, fitness = sr.run_ga(make_experiment(reference, pre_knowledge, depth), seed=seed, verbose=False,
                              on_generation=lambda g: curve.append(g["best_fit"]))
    divergences, decisions = log(reference).counts(tree)
    return {"reference": reference, "pre_knowledge": pre_knowledge, "max_depth": depth, "ga_seed": seed,
            "fitness": 1 + fitness,                       # run_ga maximises fitness - 1
            "conformance": 1 - divergences / decisions,
            "penalty": cosmetic_penalty(tree, COSMETIC_CONFIG),
            "divergences": divergences, "decisions": decisions, "seconds": time.time() - t0,
            "seed_policy": listing(SEED_POLICIES[pre_knowledge]),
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


def table5(results, depth: int) -> str:
    """Seed and discovered policies, best-fitness run per configuration."""
    tex = [_TEX_HEAD + r"\begin{tabular}{@{}llp{0.40\linewidth}p{0.40\linewidth}@{}}",
           r"\toprule", r"\textbf{Policy} & \textbf{Pre-know.} & \textbf{Seed policy} & \textbf{Discovered policy} \\"]
    for reference in dict.fromkeys(r["reference"] for r in results):
        tex.append(r"\midrule")
        for i, pre in enumerate(SEED_POLICIES):
            runs = [r for r in results
                    if (r["reference"], r["pre_knowledge"], r["max_depth"]) == (reference, pre, depth)]
            cell = "\\begin{{lstlisting}}\n{}\n\\end{{lstlisting}}".format
            name = rf"$\pi_{{\mathit{{{reference.upper()}}}}}$" if i == 0 else ""
            tex.append(f"{name} & {pre} &\n{cell(listing(SEED_POLICIES[pre], 64))}\n&\n"
                       f"{cell(best_run(runs)['listing'])}\n\\\\")
    return "\n".join(tex + [r"\bottomrule", r"\end{tabular}", r"\end{document}", ""])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", nargs="+", choices=REFERENCES, default=list(REFERENCES))
    parser.add_argument("--depth", type=int, nargs="+", default=[MAX_DEPTH])
    parser.add_argument("--seeds", type=int, nargs="+", default=list(GA_SEEDS))
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    args = parser.parse_args()

    jobs = [(r, k, d, s) for r in args.reference for k in SEED_POLICIES for d in args.depth for s in args.seeds]
    with ProcessPoolExecutor(min(10, len(jobs))) as pool:
        results = list(pool.map(run_one, jobs))
    args.out.mkdir(exist_ok=True)

    print(f"{'policy':<7}{'pre-know.':<10}{'depth':<6}{'fitness':<9}{'conform.':<10}{'pen. x1e-3':<11}"
          f"{'remine':<8}{'conformance min / median':<26}s per run")
    for reference in args.reference:
        own = [r for r in results if r["reference"] == reference]
        (args.out / f"results_{reference}.json").write_text(json.dumps(own, indent=1), encoding="utf-8")
        for depth in args.depth:
            for pre in SEED_POLICIES:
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
        name = "table5.tex" if depth == MAX_DEPTH else f"table5_depth{depth}.tex"
        rows = [r for r in stored if r["max_depth"] == depth]
        (args.out / name).write_text(table5(rows, depth), encoding="utf-8")


if __name__ == "__main__":
    main()
