"""
assignment_mine.py
------------------
Mine the parameters of a semi-synthetic task-assignment process.

    python assignment_mine.py bpi2012 <BPI_Challenge_2012.xes>
    python assignment_mine.py bpi2017 <BPI Challenge 2017.xes.gz>
    python assignment_mine.py cons    <ConsultaDataMining201618.csv.gz>
    python assignment_mine.py micro   <SampleData_AP_Refunds_Financial_EventLog.csv>

The variant bpi2017_2c is BPI2017 with two classes instead of the number that
follows from MIN_SHARE:

    python assignment_mine.py bpi2017 <log> --classes 2 --staff 5 --out data/bpi2017_2c_params.json

It has 5 active resources: the smallest number for which the share of each class is
within 5 percentage points of its share in the log, which has 20 per office hour.
BPI2012 with two classes has 5 by the same rule.  The variants with four classes have
the same number of active resources, so that only the number of actions differs:

    python assignment_mine.py bpi2012 <log> --classes 4 --staff 5 --out data/bpi2012_4c_params.json
    python assignment_mine.py bpi2017 <log> --classes 4 --staff 5 --out data/bpi2017_4c_params.json

Writes data/<dataset>_params.json, the only input of assignment_model.py.  The
logs themselves (see SOURCES) are not part of this repository.

What is mined, and how
----------------------
Task instances follow Lo Bianco et al., "Automated decision-making for dynamic
task assignment at scale": only the W_ work items, and

  bpi2012  at most one instance per (case, activity), running from its first to
           its second START/COMPLETE event.  This reproduces the BPI2012 row of
           their Table 2 (6 activities, 55 resources, pool size 33.2 +- 15.2).
  bpi2017  one instance per session, from a start or resume to the next suspend
           or complete; cases in which these do not alternate (5%) are left out.
           This gives 7 activities and 7.8 +- 5.1 tasks per case as in their
           Table 2, and 148 resources where they report 145.
  micro    every row of the log is one instance.  13 activities, 8 resources and
           7.5 +- 3.6 tasks per case as in their Table 2.
  cons     the rows with a positive duration, of activities with more than three
           resources, as in their data preparation.  Before that the log has 16
           activities, 559 resources and 5.2 tasks per case as in their Table 2;
           five activities and 46% of the rows take no or hardly ever any time.  Two
           more activities are left out because they are too rare to model: Cancelar
           curso (9 tasks) and Recepcion de documentos (22), 1% of the tasks.

See `log_statistics` in the output.  On top of that three simplifications are
made:

  1. Resource classes.  Mean processing time is modelled as

         E[duration(activity, resource)] = base_time(activity) * factor(resource)

     The factors are clustered into `--classes` classes, weighted by the number
     of tasks a resource performed (exact 1-D clustering on log factor), and
     the model is refitted with one factor per class.  Resources that share no
     activity, directly or through others, are in different roles.  How fast
     one role is relative to another cannot be told from the log, so each role has
     its own classes, with factors scaled to a mean of 1 within the role.  The
     BPI logs have a single role, MICRO has two (processors and approvers).
  2. Outliers.  Instances longer than MAX_HOURS are work items left open
     overnight or over a weekend.  Resources with a factor below MIN_FACTOR
     close work items rather than perform them (typically within half a
     minute); the BPI2012 log has a clear gap there, between 0.24 and 0.58.  Both
     are excluded from the duration model, not from the routing.  MICRO is sample
     data without such artefacts: tasks of more than a working day are normal
     there, so nothing is left out.
  3. No calendar.  Time is office time and staffing is constant: per class the
     mean number of distinct resources that start a task in an office hour.  In
     MICRO, where a task takes hours, that misses people who are busy; there it is
     the mean number at work on a task (see STAFF_BY).

The number of classes follows from the log too: the smallest that captures
MIN_SHARE of what a factor per resource adds to a duration model without factors.
"""

from __future__ import annotations

import argparse
import gzip
import itertools
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parent / "data"

SOURCES = {
    "bpi2012": "BPI Challenge 2012, doi:10.4121/uuid:3926db30-f712-4394-aebc-75976070e91f",
    "bpi2017": "BPI Challenge 2017, doi:10.4121/uuid:5f3067df-f10b-45da-b98b-86ae4c7a310b",
    "micro":   "Microsoft Power Automate process mining sample data (accounts payable refunds), "
               "https://go.microsoft.com/fwlink/?linkid=2181220",
    "cons":    "Academic credentials recognition process of a Colombian university (2016), "
               "https://github.com/AutomatedProcessImprovement/pix-framework",
}

# Both logs come from the same institution; BPI2012 gets the labels of BPI2017.
LABELS = {"bpi2012": {
    "W_Afhandelen leads":             "handle_leads",
    "W_Beoordelen fraude":            "assess_fraud",
    "W_Completeren aanvraag":         "complete_application",
    "W_Nabellen incomplete dossiers": "call_incomplete_files",
    "W_Nabellen offertes":            "call_after_offers",
    "W_Valideren aanvraag":           "validate_application",
}, "bpi2017": {
    "W_Handle leads":                 "handle_leads",
    "W_Assess potential fraud":       "assess_fraud",
    "W_Complete application":         "complete_application",
    "W_Shortened completion ":        "shortened_completion",
    "W_Call incomplete files":        "call_incomplete_files",
    "W_Call after offers":            "call_after_offers",
    "W_Validate application":         "validate_application",
    "W_Personal Loan collection":     "personal_loan_collection",
}, "micro": {
    "Invoice Entry":                  "invoice_entry",
    "Check Customer Payment":         "check_payment",
    "Credit Memo Entry":              "enter_credit_memo",
    "Refund Customer":                "refund_customer",
    "Confirm Payment Received":       "confirm_payment",
    "Refund With Standard Voucher":   "refund_standard_voucher",
    "Refund With Special Voucher":    "refund_special_voucher",
    "Complete the Customer Memo":     "complete_customer_memo",
    "Approve Invoice":                "approve_invoice",
    "Reject Invoice":                 "reject_invoice",
    "Credit Memo Creation":           "create_credit_memo",
    "Fill Credit Memo":               "fill_credit_memo",
    "Re-issuing the invoice":         "reissue_invoice",
}, "cons": {
    "Radicar Solicitud Homologacion":       "submit_request",
    "Validar solicitud":                    "validate_request",
    "Validar solicitud / pre-homologacion": "validate_prerecognition",
    "Evaluacion curso":                     "evaluate_course",
    "Homologacion por grupo de cursos":     "recognise_courses",
    "Revisar curso":                        "review_course",
    "Validacion final":                     "final_validation",
    "Visto Bueno Cierre Proceso":           "approve_closure",
    "Cancelar Solicitud":                   "cancel_request",
}}
LIFECYCLES = {"bpi2012": ["START", "COMPLETE"], "bpi2017": ["start", "resume", "suspend", "complete"]}

MAX_HOURS = {"bpi2012": 8.0, "bpi2017": 8.0, "micro": float("inf"), "cons": 8.0}
MIN_FACTOR = 1 / 3
MIN_COUNT = 3            # a resource is in an activity's pool from 3 instances on
OFFICE_HOURS = (9, 17)   # Mon-Fri, local time
TIMEZONE = "Europe/Amsterdam"         # MICRO has local times already
TIMEZONE_CONS = "America/Bogota"
N_QUANTILES = 200
# (activity, resource) pairs with fewer instances do not count in the R^2.  MICRO has
# 1004 instances in all; its slower resources have 2 to 16 per activity.
MIN_CELL = {"bpi2012": 20, "bpi2017": 20, "micro": MIN_COUNT, "cons": 20}
# Which resources count as active in an hour: those that start a task, or those that
# work on one.  With the short tasks of the BPI logs the two are close (5.5 against
# 6.1 resources in BPI2012, 19.6 against 20.2 in BPI2017), and in CONS
# they give the same staff; in MICRO they are 2.4 and 4.6.
STAFF_BY = {"bpi2012": "start", "bpi2017": "start", "micro": "work", "cons": "start"}
MIN_SHARE = 0.80         # see above; decides the number of classes
END = "END"


# ─── log -> task instances ───────────────────────────────────────────────────

def read_events(dataset: str, path) -> pd.DataFrame:
    """The events of the work items that start or end work and name a resource.
    For a csv log: one row per task instance."""
    if dataset == "cons":
        df = pd.read_csv(path)
        start, complete = (pd.to_datetime(df[c], utc=True, format="ISO8601").dt.tz_convert(TIMEZONE_CONS)
                           for c in ("start_timestamp", "time:timestamp"))
        df = pd.DataFrame({"case": df["case:concept:name"], "activity": df.Activity.map(LABELS[dataset]),
                           "resource": df.Resource.astype(str), "start": start, "complete": complete})
        return df[df.complete > df.start].dropna()
    if dataset == "micro":
        df = pd.read_csv(path)
        return pd.DataFrame({"case": df.CaseId, "activity": df.ActivityName.map(LABELS[dataset]),
                             "resource": df.Resource,
                             "start": pd.to_datetime(df.StartTimestamp, format="ISO8601"),
                             "complete": pd.to_datetime(df.EndTimestamp, format="ISO8601")}).dropna()
    rows, events, case, in_event = [], [], None, False
    source = gzip.open(path) if str(path).endswith(".gz") else path
    for ev, el in ET.iterparse(source, events=("start", "end")):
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
    df = df[df.activity.isin(LABELS[dataset]) & df.lifecycle.isin(LIFECYCLES[dataset])].dropna()
    df["activity"] = df.activity.map(LABELS[dataset])
    df["time"] = pd.to_datetime(df.time, utc=True, format="ISO8601").dt.tz_convert(TIMEZONE)
    return df.sort_values(["case", "time"], kind="stable").reset_index(drop=True)


def one_per_activity(events: pd.DataFrame) -> list:
    """BPI2012: one instance per (case, activity)."""
    out = []
    for (case, activity), g in events.groupby(["case", "activity"], sort=False):
        steps = list(zip(g.lifecycle, g.resource))
        paired = any(l1 == "START" and ("COMPLETE", r1) in steps[i + 1:]
                     for i, (l1, r1) in enumerate(steps))
        if paired:
            out.append((case, activity, g.resource.iloc[0], g.time.iloc[0], g.time.iloc[1]))
    return out


def sessions(events: pd.DataFrame) -> list:
    """BPI2017: one instance per start/resume .. suspend/complete.  The resource
    is the one that started it."""
    out = []
    for case, g in events.groupby("case", sort=False):
        running, done, valid = {}, [], True
        for activity, lifecycle, resource, time in zip(g.activity, g.lifecycle, g.resource, g.time):
            begins = lifecycle in ("start", "resume")
            valid &= begins != (activity in running)
            if begins:
                running[activity] = (resource, time)
            elif activity in running:
                done.append((case, activity, *running.pop(activity), time))
        if valid and not running:
            out += done
    return out


def rows(events: pd.DataFrame) -> list:
    """MICRO: the log already has one row per task."""
    return list(events[["case", "activity", "resource", "start", "complete"]].itertuples(index=False, name=None))


INSTANCES = {"bpi2012": one_per_activity, "bpi2017": sessions, "micro": rows, "cons": rows}


def task_instances(dataset: str, events: pd.DataFrame) -> pd.DataFrame:
    """One row per task, as in the reference paper."""
    df = pd.DataFrame(INSTANCES[dataset](events), columns=["case", "activity", "resource", "start", "complete"])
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


def fit_quality(cells: pd.DataFrame, predicted: pd.Series, min_size: int) -> float:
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


def divide(n: int, weight) -> tuple:
    """Divide *n* resources over classes, at least one each, such that the largest
    difference between a class's share and its share of *weight* is smallest."""
    share, k = np.asarray(weight, float) / np.sum(weight), len(weight)
    splits = (tuple(b - a for a, b in zip((0, *c), (*c, n))) for c in itertools.combinations(range(1, n), k - 1))
    return min(splits, key=lambda s: np.abs(np.array(s) / n - share).max())


def roles(cells: pd.DataFrame) -> pd.Series:
    """Number the groups of resources that share no activity with each other,
    in the order of `cells`; returns the group of every cell."""
    group = pd.Series(range(len(cells)), index=cells.index)
    while True:
        new = group.groupby(cells.activity).transform("min")
        new = new.groupby(cells.resource).transform("min")
        if new.equals(group):
            return group.map({g: i for i, g in enumerate(sorted(group.unique()))})
        group = new


def classes_of_role(cells: pd.DataFrame, n_classes: int | None, min_size: int) -> dict:
    """The class (0, 1, ... from fast to slow) of every resource of one role."""
    base_i, factor_i = fit_factors(cells, cells.resource)
    weight = cells.groupby("resource")["size"].sum()
    mean_activity = cells["sum"].groupby(cells.activity).sum() / cells["size"].groupby(cells.activity).sum()
    r2_none = fit_quality(cells, cells.activity.map(mean_activity), min_size)
    r2_each = fit_quality(cells, cells.activity.map(base_i) * cells.resource.map(factor_i), min_size)
    for k in [n_classes] if n_classes else range(2, len(factor_i) + 1):
        klass = cluster(factor_i, weight, k)
        group = cells.resource.map(klass)
        base, factor = fit_factors(cells, group)
        r2 = fit_quality(cells, cells.activity.map(base) * group.map(factor), min_size)
        if r2 - r2_none >= MIN_SHARE * (r2_each - r2_none):
            break
    return klass


# ─── everything ──────────────────────────────────────────────────────────────

def mine(dataset: str, path, n_classes: int | None = None, n_staff: int | None = None) -> dict:
    tasks = task_instances(dataset, read_events(dataset, path))
    labels = [(raw, label) for raw, label in LABELS[dataset].items() if (tasks.activity == label).any()]

    # routing and arrivals: all instances
    traces = tasks.groupby("case").activity.agg(list)
    initial = traces.str[0].value_counts(normalize=True)
    pairs = pd.DataFrame([(a, b) for t in traces for a, b in zip(t, t[1:] + [END])],
                         columns=["from", "to"])
    routing = pd.crosstab(pairs["from"], pairs["to"], normalize="index")

    # durations: without outliers
    work = tasks[tasks.hours <= MAX_HOURS[dataset]]

    def cell_means(rows):
        c = rows.groupby(["activity", "resource"]).hours.agg(["size", "sum", "mean"]).reset_index()
        return c[c["size"] >= MIN_COUNT].reset_index(drop=True)

    cells = cell_means(work)
    _, factor_i = fit_factors(cells, cells.resource)
    closers = sorted(factor_i[factor_i < MIN_FACTOR].index)
    work = work[~work.resource.isin(closers)]
    cells = cell_means(work)

    # The model is fitted per role; classes are numbered over all roles.
    role, min_size, klass, factor, base_i, factor_i = roles(cells), MIN_CELL[dataset], {}, {}, {}, {}
    for _, c in cells.groupby(role):
        first_class = len(factor)
        own = classes_of_role(c, n_classes, min_size)
        klass.update({r: first_class + i for r, i in own.items()})
        factor.update(fit_factors(c, c.resource.map(klass))[1])
        base_r, factor_r = fit_factors(c, c.resource)
        base_i.update(base_r)
        factor_i.update(factor_r)
    n_classes = len(factor)
    group = cells.resource.map(klass)
    factor = pd.Series(factor).round(2)          # the factor is part of the transition names
    assert factor.is_unique
    base = cells["sum"].groupby(cells.activity).sum() / \
        (cells["size"] * group.map(factor)).groupby(cells.activity).sum()

    mean_activity = cells["sum"].groupby(cells.activity).sum() / cells["size"].groupby(cells.activity).sum()
    quality = {
        "activity_only":        fit_quality(cells, cells.activity.map(mean_activity), min_size),
        "factor_per_class":     fit_quality(cells, cells.activity.map(base) * group.map(factor), min_size),
        "factor_per_resource":  fit_quality(cells, cells.activity.map(base_i) * cells.resource.map(factor_i), min_size),
    }

    # spread around the mean, pooled over resources, as a quantile table
    work = work.merge(cells[["activity", "resource"]])
    work["class"] = work.resource.map(klass)
    ratio = work.hours / (work.activity.map(base) * work["class"].map(factor))
    grid = (np.arange(N_QUANTILES) + 0.5) / N_QUANTILES

    # staffing: distinct resources of a class active in an office hour
    if STAFF_BY[dataset] == "start":
        active = work.assign(hour=work.start.dt.floor("h"))
    else:
        active = work.assign(hour=[pd.date_range(s.floor("h"), e, freq="h")
                                   for s, e in zip(work.start, work.complete)]).explode("hour")
        active["hour"] = pd.to_datetime(active.hour)
    in_office = (active.hour.dt.dayofweek < 5) & active.hour.dt.hour.between(OFFICE_HOURS[0], OFFICE_HOURS[1] - 1)
    office = active[in_office]
    staff = office.groupby(["hour", "class"]).resource.nunique().unstack(fill_value=0).mean()
    chosen = divide(n_staff, staff) if n_staff else [max(1, int(round(s))) for s in staff]
    first = tasks.groupby("case").start.min()
    first_in_office = (first.dt.dayofweek < 5) & first.dt.hour.between(OFFICE_HOURS[0], OFFICE_HOURS[1] - 1)

    counts = cells["size"].groupby([cells.activity, group]).sum()
    pool = tasks.groupby(["activity", "resource"]).size()
    pool = pool[pool >= MIN_COUNT].groupby("activity").size()
    gaps = first.sort_values().diff().dt.total_seconds().mean() / 3600

    activities = []
    for raw, label in labels:
        q = np.quantile(ratio[work.activity == label], grid)
        activities.append({
            "label": label,
            "log_label": raw,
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
            "staff": int(chosen[i]),
            "staff_mean_in_log": round(float(staff[i]), 2),
            "n_resources_in_log": sum(1 for c in klass.values() if c == i),
            "activities": [label for _, label in labels if (label, i) in counts.index],
            "n_instances": {label: int(counts[label, i]) for _, label in labels if (label, i) in counts.index},
            "resources": sorted(r for r, c in klass.items() if c == i),
        })

    return {
        "source": SOURCES[dataset],
        "time_unit": "hours",
        "activities": activities,
        "resource_classes": classes,
        "arrivals_per_office_hour_in_log": round(float(first_in_office.sum() / office.hour.nunique()), 3),
        "duration_model_r2": {k: round(v, 3) for k, v in quality.items()},
        "excluded": {
            "instances_longer_than_max_hours": int((tasks.hours > MAX_HOURS[dataset]).sum()),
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
    parser.add_argument("dataset", choices=SOURCES)
    parser.add_argument("log", help="path to the .xes, .xes.gz or .csv file")
    parser.add_argument("--classes", type=int, help="number of resource classes per role (default: see MIN_SHARE)")
    parser.add_argument("--staff", type=int, help="total number of active resources (default: as in the log)")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    out = args.out or DATA / f"{args.dataset}_params.json"
    params = mine(args.dataset, args.log, args.classes, args.staff)
    out.write_text(json.dumps(params, indent=1), encoding="utf-8")
    print(f"written {out}")
    print("log statistics   ", params["log_statistics"])
    print("duration model R2", params["duration_model_r2"])
    for c in params["resource_classes"]:
        print(f"class {c['factor']}: {c['n_resources_in_log']} resources, staff {c['staff']} "
              f"({c['staff_mean_in_log']} in log), {c['n_instances']}")
    for a in params["activities"]:
        print(f"{a['label']:<22} base {a['base_time']:.3f} h, first {a['initial_probability']:.2f}, next {a['next']}")


if __name__ == "__main__":
    main()
