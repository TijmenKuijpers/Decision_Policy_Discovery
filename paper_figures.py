"""
paper_figures.py
----------------
The convergence figure and the tables of seed and discovered policies for the
paper, from the results of ga_known.py (Cat I to II-c), ga_pools.py (BPI) and
the curves of ga_curves.py.

    python paper_figures.py              # all of it
    python paper_figures.py figure       # paper_tables/convergence.pdf and .png
    python paper_figures.py tables       # paper_tables/table5.tex, policies_bpi.tex

Curves of Cat I and Cat II-c that ga_curves.py has not rerun come from the
published runs (evaluation_results_n20): the new meaning of FIRE does not change
their logs, and the reruns find the same policies with the same curves.
Fitness is shown as in the results table, conformance minus penalty.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import ga_known
import ga_pools
from ga_fitness import cosmetic_penalty
from policy_listing import listing

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "paper_tables"
CURVES = ROOT / "evaluation_results_curves"
PUBLISHED = ROOT / "evaluation_results_n20" / "results.json"

KNOWN = {"batching": ("Cat I", r"\pi_{batch}", "transportation, simultaneous execution"),
         "choice_sl": ("Cat II-a", r"\pi_{sla}", "assembly, time-based SLA"),
         "ratelimit": ("Cat II-b", r"\pi_{rate}", "dual manufacturing, execution rate"),
         "priority": ("Cat II-c", r"\pi_{prio}", "manufacturing, priority on data")}
POOLS = ["bpi2012", "bpi2012_4c", "bpi2017_2c", "bpi2017_4c"]

TEXT, TEXT_2, GRID = "#191919", "#666666", "#e4e3df"
COLOR = {"No": "#2a78d6", "Yes": "#eb6834",          # the colours of the published figure, swapped
         "spt": "#00b894", "dcl": "#6a4ce2"}
LABEL = {"No": "no pre-knowledge (random seed)", "Yes": "some pre-knowledge",
         "spt": r"$\pi_{SPT}$", "dcl": r"$\pi_{DCL}$"}


# ─── data ─────────────────────────────────────────────────────────────────────

def curves(name: str) -> list[list[float]]:
    f = CURVES / f"{name}.json"
    if f.exists():
        return [r["curve"] for r in json.loads(f.read_text(encoding="utf-8"))]
    key, pre = name.rsplit("_", 1)
    if key in ("batching", "priority"):
        runs = json.loads(PUBLISHED.read_text(encoding="utf-8"))["runs"][key]
        short = "S0" if pre == "no" else "S1"
        return [[1 + v for v in r["curve"]] for r in runs if r["seed_short"] == short]
    return []


def normative_fitness(key: str) -> float:
    """Fitness of the normative policy itself: conformance 1 less its own penalty."""
    m = ga_known.spec(key).module
    return 1 - cosmetic_penalty(m.REFERENCE_POLICY, m.COSMETIC_CONFIG)


# ─── figure ───────────────────────────────────────────────────────────────────

def _panel(ax, title, lines, target=None):
    for color, curve in lines:
        ax.plot(range(len(curve)), curve, color=color, linewidth=1.0, alpha=0.75,
                solid_capstyle="round")
    if target is not None:
        ax.axhline(target, color=TEXT_2, linewidth=0.9, linestyle=(0, (2, 2.5)))
    ax.set_title(title, color=TEXT, fontsize=7.5, fontweight="bold", loc="left", pad=4)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=TEXT_2, labelsize=7, length=2)
    ax.set_xlim(0, 300)
    ax.set_xlabel("generation", color=TEXT_2, fontsize=7.5, labelpad=1)
    ax.set_ylabel("best fitness so far", color=TEXT_2, fontsize=7.5, labelpad=2)


def figure(width=7.0, height=8.4):
    fig = plt.figure(figsize=(width, height), dpi=300)
    top, bottom = fig.subfigures(2, 1, hspace=0.0)

    axes = top.subplots(2, 2)
    for ax, (key, (cat, _, desc)) in zip(axes.flat, KNOWN.items()):
        lines = [(COLOR[p], c) for p in ga_known.PRE_KNOWLEDGE for c in curves(f"{key}_{p.lower()}")]
        _panel(ax, f"ISC {cat.replace('Cat', 'Category')}", lines, normative_fitness(key))
    handles = [plt.Line2D([], [], color=COLOR[p], linewidth=1.5) for p in ga_known.PRE_KNOWLEDGE]
    handles.append(plt.Line2D([], [], color=TEXT_2, linewidth=0.9, linestyle=(0, (2, 2.5))))
    top.legend(handles, [LABEL["No"], LABEL["Yes"], "fitness of the normative policy"],
               loc="lower center", ncol=3, frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, 0.0))
    top.subplots_adjust(left=0.08, right=0.975, top=0.95, bottom=0.17, hspace=0.62, wspace=0.22)

    axes = bottom.subplots(2, 2)
    for ax, dataset in zip(axes.flat, POOLS):
        name, pools = ga_pools.MODELS[dataset]
        lines = [(COLOR[r], c) for r in ga_pools.REFERENCES for c in curves(f"{dataset}_{r}")]
        _panel(ax, f"{name} - {pools} resource pools", lines)
    handles = [plt.Line2D([], [], color=COLOR[r], linewidth=1.5) for r in ga_pools.REFERENCES]
    bottom.legend(handles, [f"normative policy {LABEL[r]}" for r in ga_pools.REFERENCES],
                  loc="lower center", ncol=2, frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, 0.0))
    bottom.subplots_adjust(left=0.08, right=0.975, top=0.95, bottom=0.17, hspace=0.62, wspace=0.22)

    OUT.mkdir(exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"convergence.{ext}", facecolor="white")
    plt.close(fig)


FIGURE_TEX = r"""\begin{figure*}[p]
  \centering
  \includegraphics[width=\textwidth]{convergence.pdf}
  \caption{Convergence of DPDGen: the best fitness found so far against the generation, one line per
  run (20 runs per normative policy and seed). Top: the ISC processes, Category I to II-c, with a random
  seed and with a seed with some pre-knowledge; the dotted line is the fitness of the normative policy
  itself. Bottom: the semi-synthetic processes from the BPI2012 and BPI2017 event logs with 2 and 4
  resource pools, for the normative policies $\pi_{SPT}$ and $\pi_{DCL}$, from a random seed.}
  \label{fig:convergence}
\end{figure*}
"""


# ─── tables ───────────────────────────────────────────────────────────────────

LST = r"""\lstdefinelanguage{policy}{
  morekeywords={IF,THEN,ELSE}, morekeywords=[2]{AND,OR,NOT},
  morekeywords=[3]{COUNT,SUM,MIN,MAX,MEAN,CLOCK,ALL,ENABLED}, morekeywords=[4]{FIRE,POSTPONE},
  alsoletter={_}, sensitive=true}
\lstset{language=policy, basicstyle=\ttfamily\scriptsize, columns=fullflexible, keepspaces=true,
  keywordstyle=\bfseries, keywordstyle=[2]\bfseries, keywordstyle=[3]\bfseries, keywordstyle=[4]\bfseries,
  aboveskip=1pt, belowskip=1pt}
% A table of listings is set in \policybox and scaled down to fit the page: \fitpolicy{max width}{max height}.
% (Listings cannot go in the argument of \resizebox, but they can go in an lrbox.)
\newsavebox{\policybox}
\ExplSyntaxOn
\NewDocumentCommand \fitpolicy { m m } {
  \scalebox { \fp_eval:n { min(1, \dim_to_fp:n {#1} / \dim_to_fp:n { \box_wd:N \policybox },
                                  \dim_to_fp:n {#2} / \dim_to_fp:n { \box_ht:N \policybox + \box_dp:N \policybox }) } }
    { \usebox \policybox } }
\ExplSyntaxOff
"""


def _cell(text: str, in_cell: bool = True) -> str:
    """A listing; in a table cell it is raised to start on the first line of the row."""
    opt = r"[aboveskip=-0.7\baselineskip]" if in_cell else ""
    return f"\\begin{{lstlisting}}{opt}\n{text}\n\\end{{lstlisting}}"


def table5() -> str:
    """Seed and discovered policy (best run) for Cat I to II-c, with and without pre-knowledge."""
    rows = []
    for key, (cat, norm, _) in KNOWN.items():
        seeds = ga_known.spec(key).seed_sets
        rows.append(r"\midrule")
        for i, pre in enumerate(ga_known.PRE_KNOWLEDGE):
            best = ga_pools.best_run(json.loads(ga_known.result_file(key, pre).read_text(encoding="utf-8")))
            name = rf"\begin{{tabular}}[t]{{@{{}}l@{{}}}}{cat}\\${norm}$\end{{tabular}}" if i == 0 else ""
            seed = listing(seeds[i].trees[0], 64)
            rows.append(f"{name} & {pre} &\n{_cell(seed)}\n&\n{_cell(best['listing'])}\n\\\\")
    return "\n".join([
        r"\begin{table*}[p]", r"\centering",
        r"\caption{Seed policy and the discovered policy of the best run (highest fitness out of 20) for the"
        r" processes with a known normative policy, without and with pre-knowledge.}",
        r"\label{tab:policies}",
        r"\begin{lrbox}{\policybox}",
        r"\begin{tabular}{@{}l l p{8.5cm} p{8.5cm}@{}}", r"\toprule",
        r"\textbf{Process} & \textbf{Pre-know.} & \textbf{Seed policy} & \textbf{Discovered policy} \\",
        *rows, r"\bottomrule", r"\end{tabular}", r"\end{lrbox}",
        r"\fitpolicy{\textwidth}{0.92\textheight}", r"\end{table*}", ""])


def policies_bpi() -> str:
    """Per process and number of pools: the random seed, and the best discovered policy for SPT and DCL."""
    import ga_assignment_conf as conf
    out = []
    for dataset in POOLS:
        name, pools = ga_pools.MODELS[dataset]
        best = {r: ga_pools.best_run(ga_pools.load(dataset, r)) for r in ga_pools.REFERENCES}
        seed = listing(conf.domain(dataset).seed_policies["No"], 64)
        cells = "\n&\n".join(_cell(best[r]["listing"]) for r in ga_pools.REFERENCES)
        out += [
            r"\begin{table*}[p]", r"\centering",
            rf"\caption{{{name} with {pools} resource pools: the discovered policy of the best run (highest"
            rf" fitness out of 20) for the normative policies $\pi_{{SPT}}$ (conformance"
            rf" {best['spt']['conformance']:.3f}) and $\pi_{{DCL}}$ (conformance {best['dcl']['conformance']:.3f}),"
            rf" and the random seed policy both searches start from.}}",
            rf"\label{{tab:policies_{dataset}}}",
            r"\begin{lrbox}{\policybox}", r"\begin{minipage}{17.8cm}", r"\hrule height 0.8pt\vspace{3pt}",
            r"\textbf{Seed policy (random)}", _cell(seed, in_cell=False), r"\par\vspace{2pt}\hrule\vspace{4pt}",
            r"\begin{tabular}{@{}p{8.6cm} p{8.6cm}@{}}",
            r"\textbf{Discovered policy for $\pi_{SPT}$} & \textbf{Discovered policy for $\pi_{DCL}$} \\",
            cells, r"\\", r"\bottomrule", r"\end{tabular}", r"\end{minipage}", r"\end{lrbox}",
            r"\fitpolicy{\textwidth}{0.92\textheight}", r"\end{table*}", ""]
    return "\n".join(out)


def tables():
    OUT.mkdir(exist_ok=True)
    (OUT / "table5.tex").write_text(table5(), encoding="utf-8")
    (OUT / "policies_bpi.tex").write_text(policies_bpi(), encoding="utf-8")
    (OUT / "convergence_figure.tex").write_text(FIGURE_TEX, encoding="utf-8")
    (OUT / "listings_style.tex").write_text(LST, encoding="utf-8")


if __name__ == "__main__":
    what = sys.argv[1:] or ["figure", "tables"]
    if "figure" in what:
        figure()
    if "tables" in what:
        tables()
