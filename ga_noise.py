"""
ga_noise.py
-----------
Noise in policy execution on the four processes with a known normative policy
(Cat I to II-c).  Needs gympn >= 0.2.0.

    python ga_noise.py run [--processes ...] [--epsilons ...] [--seeds ...] [--workers 7]
    python ga_noise.py table
    python ga_noise.py figure

The training log is recorded under the normative policy executed with noise
(symbolic_regression.NoisyPolicy): at each decision point, with probability
epsilon, the action is drawn uniformly from the actions that can fire and
POSTPONE.  The noise acts during the simulation, so a deviation also changes the
states that follow.  Everything else is as in ga_known.py: environment seeds,
log size, seed policies, search settings and the 20 replications.

Per run it records the conformance of the discovered policy on
  * the noisy training log, next to that of the normative policy itself, and
  * the noise-free training log and the separate noise-free log of ga_known.py:
    does DPDGen still recover the normative policy?

Results land in evaluation_results_noise/, one file per process, pre-knowledge
setting and epsilon, written after every finished run; `run` skips the runs a
file already holds.
"""

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import numpy as np

import symbolic_regression as sr
from ga_fitness import cosmetic_penalty
from ga_known import PRE_KNOWLEDGE, PROCESSES, spec, test_log
from ga_pools import best_run, to_json
from policy_listing import listing
from run_n20 import ALL_SEEDS

OUT = Path(__file__).resolve().parent / "evaluation_results_noise"
EPSILONS = (0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
NOISE_SEED = 777
RECOVERED = 0.999                 # conformance with the normative policy on the separate log


@lru_cache(maxsize=None)
def noisy_log(key, epsilon):
    """The training log under the normative policy with noise *epsilon*."""
    m = spec(key).module
    return m._TRACES.trace(sr.NoisyPolicy(m.REFERENCE_POLICY, epsilon, NOISE_SEED), m.N_ROLLOUTS, m.HORIZON)


def rate(counts):
    return None if counts is None else 1 - counts[0] / counts[1]


def run_one(job):
    key, pre_knowledge, epsilon, seed = job
    m, seeds = spec(key).module, spec(key).seed_sets[PRE_KNOWLEDGE.index(pre_knowledge)].trees
    log, test = noisy_log(key, epsilon), test_log(key)          # recorded before the clock starts
    clean = m._TRACES.trace(m.REFERENCE_POLICY, m.N_ROLLOUTS, m.HORIZON)

    def evaluate_primary(tree):
        return sr.primary_rate(log.counts(tree))

    experiment = replace(m.EXPERIMENT, seed_policies=list(seeds), seed_policy=seeds[0],
                         evaluate=sr.make_evaluator(evaluate_primary, m.COSMETIC_CONFIG),
                         evaluate_primary=evaluate_primary, conformance_counts=log.counts)
    wall, cpu = time.perf_counter(), time.process_time()
    curve = []
    tree, fitness = sr.run_ga(experiment, seed=seed, verbose=False,
                              on_generation=lambda rec: curve.append(1 + rec["best_fit"]))
    wall, cpu = time.perf_counter() - wall, time.process_time() - cpu
    return {"process": key, "pre_knowledge": pre_knowledge, "epsilon": epsilon, "ga_seed": seed,
            "fitness": 1 + fitness, "conformance": rate(log.counts(tree)),
            "reference_conformance": rate(log.counts(m.REFERENCE_POLICY)),
            "conformance_clean": rate(clean.counts(tree)), "conformance_test": rate(test.counts(tree)),
            "penalty": cosmetic_penalty(tree, m.COSMETIC_CONFIG), "rules": len(sr.ite_nodes(tree)),
            "decisions": len(log), "seconds": wall, "cpu_seconds": cpu,
            "policy": repr(tree), "tree": to_json(tree), "listing": listing(tree, 64), "curve": curve}


def result_file(key, pre_knowledge, epsilon):
    return OUT / f"{key}_{pre_knowledge.lower()}_{epsilon:.2f}.json"


def load(key, pre_knowledge, epsilon):
    f = result_file(key, pre_knowledge, epsilon)
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else []


def run(processes, epsilons, seeds, workers):
    OUT.mkdir(exist_ok=True)
    groups = {(k, p, e): {r["ga_seed"]: r for r in load(k, p, e)}
              for e in epsilons for k in processes for p in PRE_KNOWLEDGE}
    jobs = [(k, p, e, s) for (k, p, e), done in groups.items() for s in seeds if s not in done]
    print(f"{len(jobs)} runs to do", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(workers) as pool:
        futures = {pool.submit(run_one, job): job for job in jobs}
        for i, f in enumerate(as_completed(futures), 1):
            k, p, e, s = futures[f]
            groups[k, p, e][s] = f.result()
            runs = [groups[k, p, e][x] for x in sorted(groups[k, p, e])]
            result_file(k, p, e).write_text(json.dumps(runs, indent=1), encoding="utf-8")
            if len(runs) == len(seeds):
                print(summary(runs), flush=True)
            if i % 20 == 0:
                print(f"  {i}/{len(jobs)} runs done after {(time.time() - t0) / 60:.0f} min", flush=True)


def summary(runs):
    b, test = best_run(runs), [r["conformance_test"] for r in runs]
    return (f"{runs[0]['process']:<10} {runs[0]['pre_knowledge']:<4} eps {runs[0]['epsilon']:.2f}  "
            f"pi on noisy log {b['reference_conformance']:.3f}  best: noisy {b['conformance']:.3f} "
            f"clean {b['conformance_test']:.3f}  all clean {np.mean(test):.3f} +- {np.std(test, ddof=1):.3f}  "
            f"recovered {sum(t >= RECOVERED for t in test)}/{len(runs)}  rules {b['rules']}  "
            f"CPU {np.mean([r['cpu_seconds'] for r in runs]):.0f} s")


# ─── table and figure ─────────────────────────────────────────────────────────

KNOWN = Path(__file__).resolve().parent / "evaluation_results_known"
NAMES = {"batching": ("Category I", r"\pi_{batch}"), "choice_sl": ("Category II-a", r"\pi_{sla}"),
         "ratelimit": ("Category II-b", r"\pi_{rate}"), "priority": ("Category II-c", r"\pi_{prio}")}


def runs_at(key, pre_knowledge, epsilon):
    """The runs at *epsilon*; at 0 those of ga_known.py, whose log is noise-free."""
    if epsilon == 0:
        f = KNOWN / f"{key}_{pre_knowledge.lower()}.json"
        runs = json.loads(f.read_text(encoding="utf-8")) if f.exists() else []
        return [{**r, "epsilon": 0.0, "reference_conformance": 1.0} for r in runs]
    return load(key, pre_knowledge, epsilon)


def stats(runs):
    test = [r["conformance_test"] for r in runs]
    return {"reference": runs[0]["reference_conformance"], "best": best_run(runs)["conformance"],
            "mean": float(np.mean(test)), "sd": float(np.std(test, ddof=1)),
            "recovered": sum(t >= RECOVERED for t in test), "n": len(runs)}


TABLE = r"""\begin{table*}[t]
  \centering
  \captionsetup{font={sf,small}, labelfont={bf,color=scolor}, labelsep=colon}
  \caption{DPDGen on logs of the normative policy executed with noise: at each decision point, with probability
  $\varepsilon$, the action is drawn uniformly from the actions that can fire and POSTPONE. \emph{Normative policy}
  is the conformance of the normative policy itself on the noisy log. \emph{Best run} is the conformance on the noisy
  log of the run with the highest fitness out of 20. \emph{All runs} gives the mean and standard deviation over the
  20 runs of the conformance with the normative policy on a separate log without noise; \emph{Recovered} counts the
  runs where it is at least %(recovered)s. The rows with $\varepsilon = 0$ are the runs of Table~\ref{tab:quantitative_isc}.}
  \label{tab:noise}
  \small
  \setlength{\tabcolsep}{3pt}
  \renewcommand{\arraystretch}{1.0}
  \begin{tabular}{@{}l c c r c r r c r@{}}
  \toprule
   &  &  & \multicolumn{3}{c}{\textbf{No pre-knowledge}} & \multicolumn{3}{c}{\textbf{Pre-knowledge}} \\
  \cmidrule(lr){4-6}\cmidrule(lr){7-9}
   &  & \textbf{Normative} & \textbf{Best} & \textbf{All} &  & \textbf{Best} & \textbf{All} &  \\
  \textbf{Process} & $\bm{\varepsilon}$ & \textbf{policy} & \textbf{run} & \textbf{runs} & \textbf{Recovered} & \textbf{run} & \textbf{runs} & \textbf{Recovered} \\
  \midrule
%(body)s
  \bottomrule
  \end{tabular}
\end{table*}
"""


def table():
    blocks = []
    for key in PROCESSES:
        name, policy = NAMES[key]
        rows = []
        for i, e in enumerate((0.0, *EPSILONS)):
            got = {p: runs_at(key, p, e) for p in PRE_KNOWLEDGE}
            first = (rf"\multirow{{{1 + len(EPSILONS)}}}{{*}}{{\begin{{tabular}}{{@{{}}l@{{}}}}{name}\\"
                     rf"(${policy}$)\end{{tabular}}}}" if i == 0 else "")
            ref = next((stats(r)["reference"] for r in got.values() if r), None)
            row = [first, f"{e:.2f}", "" if ref is None else f"{ref:.3f}"]
            for p in PRE_KNOWLEDGE:
                if got[p]:
                    s = stats(got[p])
                    row += [f"{s['best']:.3f}", f"{s['mean']:.3f} $\\pm$ {s['sd']:.3f}", f"{s['recovered']}/{s['n']}"]
                else:
                    row += ["", "", ""]
            rows.append("  " + " & ".join(row) + r" \\")
        blocks.append("\n".join(rows))
    tex = TABLE % {"body": "\n  \\addlinespace\n".join(blocks), "recovered": f"{RECOVERED}"}
    out = Path(__file__).resolve().parent / "paper_tables"
    (out / "noise_table.tex").write_text(tex, encoding="utf-8")
    print(tex)


def figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from paper_figures import COLOR, GRID, LABEL, TEXT, TEXT_2

    epsilons = (0.0, *EPSILONS)
    fig, axes = plt.subplots(1, 4, figsize=(7.0, 2.2), dpi=300, sharey=True)
    for ax, key in zip(axes.flat, PROCESSES):
        ref = []
        for p in PRE_KNOWLEDGE:
            xs, mean, sd, best = [], [], [], []
            for e in epsilons:
                runs = runs_at(key, p, e)
                if runs:
                    s = stats(runs)
                    xs.append(e); mean.append(s["mean"]); sd.append(s["sd"])
                    best.append(best_run(runs)["conformance_test"])
                    if p == PRE_KNOWLEDGE[0]:
                        ref.append((e, s["reference"]))
            if not xs:
                continue
            m, d = np.array(mean), np.array(sd)
            ax.fill_between(xs, m - d, np.minimum(m + d, 1), color=COLOR[p], alpha=0.15, linewidth=0)
            ax.plot(xs, m, color=COLOR[p], linewidth=1.2, marker="o", markersize=2.2)
            ax.plot(xs, best, color=COLOR[p], linewidth=0, marker="x", markersize=3, markeredgewidth=0.9)
        if ref:
            ax.plot(*zip(*ref), color=TEXT_2, linewidth=0.9, linestyle=(0, (2, 2.5)))
        ax.set_title(f"ISC {NAMES[key][0]}", color=TEXT, fontsize=7.5, fontweight="bold", loc="left", pad=4)
        ax.grid(True, color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
        ax.tick_params(colors=TEXT_2, labelsize=7, length=2)
        ax.set_xlim(-0.02, 1.02)
        ax.set_xticks([i / 10 for i in range(0, 11, 2)], [f"{i / 10:.1f}" for i in range(0, 11, 2)])
        ax.set_xticks([i / 10 for i in range(11)], minor=True)
        ax.tick_params(which="minor", length=0)
        ax.grid(True, which="minor", color=GRID, linewidth=0.4)
        ax.set_xlabel(r"noise $\varepsilon$", color=TEXT_2, fontsize=7.5, labelpad=1)
        ax.set_ylim(0, 1.02)
        ax.tick_params(axis="y", labelleft=ax is axes[0])
    axes[0].set_ylabel("conformance with the\nnormative policy", color=TEXT_2, fontsize=7.5, labelpad=2)
    handles = [plt.Line2D([], [], color=COLOR[p], linewidth=1.5, marker="o", markersize=3) for p in PRE_KNOWLEDGE]
    handles += [plt.Line2D([], [], color=TEXT_2, linewidth=0, marker="x", markersize=4),
                plt.Line2D([], [], color=TEXT_2, linewidth=0.9, linestyle=(0, (2, 2.5)))]
    fig.legend(handles, [f"{LABEL[p]}: mean $\\pm$ SD of 20 runs" for p in PRE_KNOWLEDGE]
               + ["best run", "normative policy on the noisy log"],
               loc="lower center", ncol=2, frameon=False, fontsize=7, bbox_to_anchor=(0.5, 0.0),
               columnspacing=1.5, handletextpad=0.6)
    fig.subplots_adjust(left=0.085, right=0.98, top=0.9, bottom=0.36, wspace=0.12)
    out = Path(__file__).resolve().parent / "paper_tables"
    for ext in ("pdf", "png"):
        fig.savefig(out / f"noise.{ext}", facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["run", "table", "figure"])
    parser.add_argument("--processes", nargs="+", choices=PROCESSES, default=list(PROCESSES))
    parser.add_argument("--epsilons", type=float, nargs="+", default=list(EPSILONS))
    parser.add_argument("--seeds", type=int, nargs="+", default=list(ALL_SEEDS))
    parser.add_argument("--workers", type=int, default=7)
    args = parser.parse_args()
    if args.command == "run":
        run(args.processes, args.epsilons, args.seeds, args.workers)
    elif args.command == "table":
        table()
    else:
        figure()


if __name__ == "__main__":
    main()
