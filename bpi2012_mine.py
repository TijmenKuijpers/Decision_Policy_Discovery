"""
bpi2012_mine.py
---------------
Mine the parameters of the semi-synthetic BPI2012 task-assignment process.

    python bpi2012_mine.py <BPI_Challenge_2012.xes> [--classes 2]

Writes data/bpi2012_params.json, the only input of bpi2012_model.py.  The log
itself (4TU, doi:10.4121/uuid:3926db30-f712-4394-aebc-75976070e91f) is not part
of this repository.

What is mined, and how
----------------------
Task instances follow Lo Bianco et al., "Automated decision-making for dynamic
task assignment at scale": only the W_ work items, at most one instance per
(case, activity), running from its first to its second START/COMPLETE event.
This reproduces the BPI2012 row of their Table 2 (6 activities, 55 resources,
pool size 33.2 +- 15.2), see `log_statistics` in the output.

On top of that instance three simplifications are made:

  1. Resource classes.  Mean processing time is modelled as

         E[duration(activity, resource)] = base_time(activity) * factor(resource)

     The factors are clustered into `--classes` classes, weighted by the number
     of tasks a resource performed (exact 1-D clustering on log factor), and
     the model is refitted with one factor per class.
  2. Outliers.  Instances longer than MAX_HOURS are work items left open
     overnight or over a weekend.  Resources with a factor below MIN_FACTOR
     close work items rather than perform them (typically within half a
     minute); the log has a clear gap there, between 0.24 and 0.58.  Both are
     excluded from the duration model, not from the routing.
  3. No calendar.  Time is office time: staffing per class is the mean number
     of distinct resources active per office hour, and stays constant.
"""

from __future__ import annotations

import argparse
import itertools
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent / "data" / "bpi2012_params.json"

# English labels as used in the BPI Challenge 2017 log of the same institution.
LABELS = {
    "W_Afhandelen leads":             "handle_leads",
    "W_Beoordelen fraude":            "assess_fraud",
    "W_Completeren aanvraag":         "complete_application",
    "W_Nabellen incomplete dossiers": "call_incomplete_files",
    "W_Nabellen offertes":            "call_after_offers",
    "W_Valideren aanvraag":           "validate_application",
}

MAX_HOURS = 8.0
MIN_FACTOR = 1 / 3
MIN_COUNT = 3            # a resource is in an activity's pool from 3 instances on
OFFICE_HOURS = (9, 17)   # Mon-Fri, local time
TIMEZONE = "Europe/Amsterdam"
N_QUANTILES = 200
END = "END"


# ─── log -> task instances ───────────────────────────────────────────────────

def read_events(path) -> pd.DataFrame:
    """The START/COMPLETE events of the work items that name a resource."""
    rows, events, case, in_event = [], [], None, False
    for ev, el in ET.iterparse(path, events=("start", "end")):
        tag = el.tag.rsplit("}", 1)[-1]
        if tag == "event":
            in_event = ev == "start"
            if ev == "end":
                a = {c.get("key"): c.get("value") for c in el}
                events.append((a.get("concept:name"), a.get("lifecycle:transition"),
                               a.get("org:resource"), a.get("time:timestamp")))
                el.clear()
        elif ev == "end" and tag == "trace":
            rows += [(case, *e) for e in events]
            events = []
            el.clear()
        elif ev == "end" and not in_event and el.get("key") == "concept:name":
            case = el.get("value")
    df = pd.DataFrame(rows, columns=["case", "activity", "lifecycle", "resource", "time"])
    df = df[df.activity.isin(LABELS) & df.lifecycle.isin(["START", "COMPLETE"])].dropna()
    df["activity"] = df.activity.map(LABELS)
    df["time"] = pd.to_datetime(df.time, utc=True, format="ISO8601").dt.tz_convert(TIMEZONE)
    return df.sort_values(["case", "time"], kind="stable").reset_index(drop=True)


def task_instances(events: pd.DataFrame) -> pd.DataFrame:
    """One row per (case, activity), as in the reference paper."""
    out = []
    for (case, activity), g in events.groupby(["case", "activity"], sort=False):
        steps = list(zip(g.lifecycle, g.resource))
        paired = any(l1 == "START" and ("COMPLETE", r1) in steps[i + 1:]
                     for i, (l1, r1) in enumerate(steps))
        if paired:
            out.append((case, activity, g.resource.iloc[0], g.time.iloc[0], g.time.iloc[1]))
    df = pd.DataFrame(out, columns=["case", "activity", "resource", "start", "complete"])
    df["hours"] = (df.complete - df.start).dt.total_seconds() / 3600
    return df.sort_values(["case", "start"], kind="stable").reset_index(drop=True)


# ─── duration model ──────────────────────────────────────────────────────────

def fit_factors(cells: pd.DataFrame, group: pd.Series):
    """Fit mean = base(activity) * factor(group) by alternating exact updates.

    The fixed point matches the total time of every activity and every group.
    Factors are scaled to a task-weighted mean of 1.
    """
    size, total = cells["size"], cells["sum"]
    factor = pd.Series(1.0, index=sorted(group.unique()))
    for _ in range(5000):
        base = total.groupby(cells.activity).sum() / (size * group.map(factor)).groupby(cells.activity).sum()
        new = total.groupby(group).sum() / (size * cells.activity.map(base)).groupby(group).sum()
        done = np.allclose(new, factor, rtol=1e-12)
        factor = new
        if done:
            break
    weight = size.groupby(group).sum()
    scale = (factor * weight).sum() / weight.sum()
    return base * scale, factor / scale


def fit_quality(cells: pd.DataFrame, predicted: pd.Series, min_size: int = 20) -> float:
    """Task-weighted R^2 of the (activity, resource) mean durations."""
    c = cells[cells["size"] >= min_size]
    w, y, p = c["size"], c["mean"], predicted[c.index]
    return float(1 - (w * (y - p) ** 2).sum() / (w * (y - np.average(y, weights=w)) ** 2).sum())


def cluster(factor: pd.Series, weight: pd.Series, k: int) -> dict:
    """Optimal weighted 1-D clustering of log(factor) into *k* classes."""
    order = factor.sort_values().index
    x, w = np.log(factor[order].to_numpy()), weight[order].to_numpy(float)
    n = len(order)

    def cost(i, j):
        return float((w[i:j] * (x[i:j] - np.average(x[i:j], weights=w[i:j])) ** 2).sum())

    costs = {(i, j): cost(i, j) for i in range(n) for j in range(i + 1, n + 1)}
    cuts = min(itertools.combinations(range(1, n), k - 1),
               key=lambda c: sum(costs[p] for p in zip((0, *c), (*c, n))))
    edges = (0, *cuts, n)
    return {r: i for i in range(k) for r in order[edges[i]:edges[i + 1]]}


# ─── everything ──────────────────────────────────────────────────────────────

def mine(path, n_classes: int = 2) -> dict:
    tasks = task_instances(read_events(path))

    # routing and arrivals: all instances
    traces = tasks.groupby("case").activity.agg(list)
    initial = traces.str[0].value_counts(normalize=True)
    pairs = pd.DataFrame([(a, b) for t in traces for a, b in zip(t, t[1:] + [END])],
                         columns=["from", "to"])
    routing = pd.crosstab(pairs["from"], pairs["to"], normalize="index")

    # durations: without outliers
    work = tasks[tasks.hours <= MAX_HOURS]

    def cell_means(rows):
        c = rows.groupby(["activity", "resource"]).hours.agg(["size", "sum", "mean"]).reset_index()
        return c[c["size"] >= MIN_COUNT].reset_index(drop=True)

    cells = cell_means(work)
    _, factor_i = fit_factors(cells, cells.resource)
    closers = sorted(factor_i[factor_i < MIN_FACTOR].index)
    work = work[~work.resource.isin(closers)]
    cells = cell_means(work)

    base_i, factor_i = fit_factors(cells, cells.resource)
    weight = cells.groupby("resource")["size"].sum()
    klass = cluster(factor_i, weight, n_classes)
    group = cells.resource.map(klass)
    base, factor = fit_factors(cells, group)
    factor = factor.round(2)          # the factor is part of the transition names
    base = cells["sum"].groupby(cells.activity).sum() / \
        (cells["size"] * group.map(factor)).groupby(cells.activity).sum()

    mean_activity = cells["sum"].groupby(cells.activity).sum() / cells["size"].groupby(cells.activity).sum()
    quality = {
        "activity_only":        fit_quality(cells, cells.activity.map(mean_activity)),
        "factor_per_class":     fit_quality(cells, cells.activity.map(base) * group.map(factor)),
        "factor_per_resource":  fit_quality(cells, cells.activity.map(base_i) * cells.resource.map(factor_i)),
    }

    # spread around the mean, pooled over resources, as a quantile table
    work = work.merge(cells[["activity", "resource"]])
    work["class"] = work.resource.map(klass)
    ratio = work.hours / (work.activity.map(base) * work["class"].map(factor))
    grid = (np.arange(N_QUANTILES) + 0.5) / N_QUANTILES

    # staffing: distinct resources of a class active in an office hour
    in_office = (work.start.dt.dayofweek < 5) & work.start.dt.hour.between(OFFICE_HOURS[0], OFFICE_HOURS[1] - 1)
    office = work[in_office].assign(hour=lambda d: d.start.dt.floor("h"))
    staff = office.groupby(["hour", "class"]).resource.nunique().unstack(fill_value=0).mean()
    first = tasks.groupby("case").start.min()
    first_in_office = (first.dt.dayofweek < 5) & first.dt.hour.between(OFFICE_HOURS[0], OFFICE_HOURS[1] - 1)

    counts = cells["size"].groupby([cells.activity, group]).sum()
    pool = tasks.groupby(["activity", "resource"]).size()
    pool = pool[pool >= MIN_COUNT].groupby("activity").size()
    gaps = first.sort_values().diff().dt.total_seconds().mean() / 3600

    activities = []
    for dutch, label in LABELS.items():
        q = np.quantile(ratio[work.activity == label], grid)
        activities.append({
            "label": label,
            "log_label": dutch,
            "n_instances": int((tasks.activity == label).sum()),
            "base_time": round(float(base[label]), 5),
            "initial_probability": round(float(initial.get(label, 0.0)), 6),
            "next": {to: round(float(p), 6) for to, p in routing.loc[label].items() if p > 0},
            "duration_quantiles": [round(float(v), 5) for v in q / q.mean()],
        })
    classes = []
    for i in range(n_classes):
        classes.append({
            "factor": float(factor[i]),
            "staff": max(1, int(round(staff[i]))),
            "staff_mean_in_log": round(float(staff[i]), 2),
            "n_resources_in_log": sum(1 for c in klass.values() if c == i),
            "activities": [label for label in LABELS.values() if (label, i) in counts.index],
            "n_instances": {label: int(counts[label, i]) for label in LABELS.values() if (label, i) in counts.index},
            "resources": sorted(r for r, c in klass.items() if c == i),
        })

    return {
        "source": "BPI Challenge 2012, doi:10.4121/uuid:3926db30-f712-4394-aebc-75976070e91f",
        "time_unit": "hours",
        "activities": activities,
        "resource_classes": classes,
        "arrivals_per_office_hour_in_log": round(float(first_in_office.sum() / office.hour.nunique()), 3),
        "duration_model_r2": {k: round(v, 3) for k, v in quality.items()},
        "excluded": {
            "instances_longer_than_max_hours": int((tasks.hours > MAX_HOURS).sum()),
            "resources_closing_work_items": closers,
            "instances_of_those_resources": int(tasks.resource.isin(closers).sum()),
        },
        "log_statistics": {
            "cases": int(len(traces)),
            "task_instances": int(len(tasks)),
            "resources": int(tasks.resource.nunique()),
            "tasks_per_case": [round(float(traces.str.len().mean()), 2), round(float(traces.str.len().std()), 2)],
            "pool_size": [round(float(pool.mean()), 1), round(float(pool.std(ddof=0)), 1)],
            # 0.6 is the interarrival-time adjustment of the reference paper
            "arrivals_per_hour_paper": round(float(1 / (0.6 * gaps)), 2),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("log", help="path to BPI_Challenge_2012.xes")
    parser.add_argument("--classes", type=int, default=2, help="number of resource classes (default 2)")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()

    params = mine(args.log, args.classes)
    args.out.write_text(json.dumps(params, indent=1), encoding="utf-8")
    print(f"written {args.out}")
    print("log statistics   ", params["log_statistics"])
    print("duration model R2", params["duration_model_r2"])
    for c in params["resource_classes"]:
        print(f"class {c['factor']}: {c['n_resources_in_log']} resources, staff {c['staff']} "
              f"({c['staff_mean_in_log']} in log), {c['n_instances']}")
    for a in params["activities"]:
        print(f"{a['label']:<22} base {a['base_time']:.3f} h, first {a['initial_probability']:.2f}, next {a['next']}")


if __name__ == "__main__":
    main()
