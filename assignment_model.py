r"""
assignment_model.py
-------------------
Semi-synthetic task-assignment process mined from an event log, as a GymPN
problem.  The parameters of a dataset come from data/<dataset>_params.json
(assignment_mine.py).  Needs gympn >= 0.2.0.

Process
-------
Cases arrive, go through a stochastic sequence of activities, and wait in one
queue per activity.  Whenever a work item is waiting and a resource is idle, the
policy decides which activity is worked on next, and by which resource class.

    places       arrival                     timer of the next case
                 <activity>                  work items waiting for that activity
                 resource_<factor>           idle resources of a class
                 in_progress                 assignments being worked on
                 completed                   finished cases
    evolutions   arrive, complete
    actions      <activity>_<factor>         a class-<factor> resource starts the
                                             oldest work item of <activity>

Processing times
----------------
A work item carries the expected time of its activity (`processing_time`,
hours) and a resource its multiplication `factor` (< 1 is faster than average).
The expected duration of an assignment is their product.  The realised duration
also has random spread, taken from the log, and is only drawn when the work
starts: the policy never sees it.

A class can only perform the activities it performed in the log.  That is
encoded in which action transitions exist, not in guards: gympn 0.2.0 offers a
policy network every token combination of an enabled transition, also the ones a
guard forbids.

Objective
---------
The reward is minus the number of cases in the system integrated over time,
which sums to minus the total cycle time (Lo Bianco et al., Definition 4.3).
"""

from __future__ import annotations

import json
import random
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
from simpn.simulator import SimToken
from gympn.simulator import GymProblem
from gympn.solvers import HeuristicSolver

DATA = Path(__file__).resolve().parent / "data"
# _2c and _4c: two or four resource classes with 5 active resources in all, as in bpi2012
DATASETS = ("bpi2012", "bpi2012_4c", "bpi2017", "bpi2017_2c", "bpi2017_4c", "micro", "cons")
END = "END"

# Offered work / capacity; sets the arrival rate.  This is chosen, not mined: at
# the log's own rate the staff would be idle about half the time or more, and
# there would be little to decide.
UTILISATION = 0.90
# Office hours per episode of `simulate`: a working week, or more where a case takes
# several hours (CONS) or days (MICRO) rather than about one hour.
HORIZON = {"bpi2012": 40.0, "bpi2012_4c": 40.0, "bpi2017": 40.0, "bpi2017_2c": 40.0, "bpi2017_4c": 40.0,
           "micro": 800.0, "cons": 200.0}


@lru_cache(maxsize=None)
def load_params(dataset: str) -> dict:
    return json.loads((DATA / f"{dataset}_params.json").read_text(encoding="utf-8"))


# ─── capacity ────────────────────────────────────────────────────────────────

def roles(params: dict) -> list:
    """The resource classes, grouped such that groups share no activity."""
    groups = []
    for c in params["resource_classes"]:
        linked = [g for g in groups if any(set(c["activities"]) & set(d["activities"]) for d in g)]
        groups = [g for g in groups if g not in linked] + [[d for g in linked for d in g] + [c]]
    return groups


def expected_work_per_case(params: dict, activities=None) -> float:
    """Expected processing time of one case at factor 1, over its whole route;
    optionally of some activities only."""
    labels = [a["label"] for a in params["activities"]]
    first = np.array([a["initial_probability"] for a in params["activities"]])
    route = np.array([[a["next"].get(to, 0.0) for to in labels] for a in params["activities"]])
    visits = np.linalg.solve(np.eye(len(labels)) - route.T, first / first.sum())
    return float(visits @ [a["base_time"] if activities is None or a["label"] in activities else 0.0
                           for a in params["activities"]])


def capacity(classes: list) -> float:
    """Factor-1 hours of work the staff of these resource classes performs per hour."""
    return sum(c["staff"] / c["factor"] for c in classes)


def arrival_rate(params: dict, utilisation: float) -> float:
    """Cases per hour that keep the staff busy a share *utilisation* of the time;
    with several roles, the staff of the busiest."""
    return min(utilisation * capacity(classes)
               / expected_work_per_case(params, {a for c in classes for a in c["activities"]})
               for classes in roles(params))


# ─── the net ─────────────────────────────────────────────────────────────────

class AssignmentProblem(GymProblem):
    """The net above.

    Behaviours are methods rather than closures because gympn deep-copies the
    problem for every episode: a copied bound method refers to the copy, so
    `self.clock` is the clock of the episode it runs in.
    """

    def __init__(self, dataset: str, utilisation: float = UTILISATION,
                 allow_postpone: bool = False):
        super().__init__(allow_postpone=allow_postpone)
        self.dataset = dataset
        self.params = params = load_params(dataset)
        self.arrival_rate = arrival_rate(params, utilisation)
        self.activity = {a["label"]: a for a in params["activities"]}
        self.activity_names = list(self.activity)
        self.factors = [c["factor"] for c in params["resource_classes"]]

        # cycle-time bookkeeping, part of the state (see save_state)
        self._cases = 0            # cases in the system
        self._last_event = 0.0     # time of the last arrival or completion
        self._cost = 0.0           # case-hours accrued by the event being fired

        # Training only: with `case_streams` and a `stream_seed`, a case keeps its
        # route and its duration spreads whatever order the work is done in (see
        # _rng).  The process is the same; two policies just share more chance.
        self.case_streams = False

        # the simulated event log, filled when `record` is set
        self.record = False
        self.task_log: list[dict] = []
        self.case_log: list[dict] = []

        # ── places ───────────────────────────────────────────────────────────
        case = ["processing_time", "case_id", "case_start", "waiting_since", "step"]
        resource = ["factor", "resource_id"]
        self.add_var("arrival", var_attributes=["case_id"])
        queues = [self.add_var(name, var_attributes=list(case)) for name in self.activity_names]
        pools = [self.add_var(f"resource_{f}", var_attributes=list(resource)) for f in self.factors]
        self.add_var("in_progress", var_attributes=[
            "activity", "factor", "resource_id", "case_id", "case_start", "waiting_since", "step", "start"])
        self.add_var("completed", var_attributes=["cycle_time", "case_id"])

        # ── evolutions ───────────────────────────────────────────────────────
        place = self.id2node
        self.add_event([place["arrival"]], [place["arrival"], *queues],
                       behavior=self._arrive, name="arrive", reward_function=self._holding_cost)
        self.add_event([place["in_progress"]], [*pools, *queues, place["completed"]],
                       behavior=self._complete, name="complete", reward_function=self._holding_cost)

        # ── actions ──────────────────────────────────────────────────────────
        # One transition per (activity, class) that occurs in the log.
        self.transition_names = []
        for name in self.activity_names:
            for c in params["resource_classes"]:
                if name in c["activities"]:
                    transition = f"{name}_{c['factor']}"
                    self.add_action([place[name], place[f"resource_{c['factor']}"]], [place["in_progress"]],
                                    behavior=_Start(self, name), name=transition)
                    self.transition_names.append(transition)

        # ── observation ──────────────────────────────────────────────────────
        # Identifiers and timestamps are bookkeeping.  Hiding them also makes
        # work items in one queue interchangeable for gympn's merge_options.
        self.set_unobservable(simvars=["completed"], token_attrs={
            "arrival": ["case_id"],
            **{name: case[1:] for name in self.activity_names},
            **{f"resource_{f}": ["resource_id"] for f in self.factors},
            "in_progress": ["resource_id", "case_id", "case_start", "waiting_since", "step", "start"],
        })

        # ── initial marking ──────────────────────────────────────────────────
        place["arrival"].put({"case_id": 0})
        i = 0
        for c in params["resource_classes"]:
            for _ in range(c["staff"]):
                place[f"resource_{c['factor']}"].put({"factor": c["factor"], "resource_id": i})
                i += 1

    # ── behaviours ───────────────────────────────────────────────────────────

    def _accrue(self):
        self._cost = self._cases * (self.clock - self._last_event)
        self._last_event = self.clock

    def _holding_cost(self, _token):
        return -float(self._cost)

    def _rng(self, what, item):
        """Source of randomness for the route or duration of a work item."""
        if self.case_streams and self.stream_seed is not None:
            return random.Random(f"{self.stream_seed}/{what}/{item['case_id']}/{item['step']}")
        return random

    def _work_item(self, activity, case_id, case_start, step):
        return SimToken({"processing_time": self.activity[activity]["base_time"], "case_id": case_id,
                         "case_start": case_start, "waiting_since": self.clock, "step": step})

    def _enqueue(self, activity, case_id, case_start, step):
        """One output per queue: the work item in its own, nothing in the rest."""
        return [self._work_item(activity, case_id, case_start, step) if name == activity else None
                for name in self.activity_names]

    def _arrive(self, timer):
        self._accrue()
        self._cases += 1
        first = _draw({a: self.activity[a]["initial_probability"] for a in self.activity_names})
        return [SimToken({"case_id": timer["case_id"] + 1}, delay=random.expovariate(self.arrival_rate)),
                *self._enqueue(first, timer["case_id"], float(self.clock), 0)]

    def _complete(self, work):
        self._accrue()
        pools = [SimToken({"factor": f, "resource_id": work["resource_id"]}) if f == work["factor"] else None
                 for f in self.factors]
        activity = self.activity_names[work["activity"]]
        if self.record:
            self.task_log.append({
                "case_id": work["case_id"], "activity": activity,
                "resource": work["resource_id"], "factor": work["factor"],
                "waiting_since": work["waiting_since"], "start": work["start"], "complete": self.clock})
        following = _draw(self.activity[activity]["next"], self._rng("route", work))
        if following != END:
            return [*pools, *self._enqueue(following, work["case_id"], work["case_start"], work["step"] + 1), None]
        self._cases -= 1
        cycle_time = float(self.clock - work["case_start"])
        if self.record:
            self.case_log.append({"case_id": work["case_id"], "start": work["case_start"],
                                  "complete": self.clock, "cycle_time": cycle_time})
        return [*pools, *[None] * len(self.activity_names),
                SimToken({"cycle_time": cycle_time, "case_id": work["case_id"]})]

    def _start(self, activity, item, resource):
        spread = self._rng("duration", item).choice(self.activity[activity]["duration_quantiles"])
        duration = item["processing_time"] * resource["factor"] * spread
        return [SimToken({"activity": self.activity_names.index(activity),
                          "factor": resource["factor"], "resource_id": resource["resource_id"],
                          "case_id": item["case_id"], "case_start": item["case_start"],
                          "waiting_since": item["waiting_since"], "step": item["step"], "start": float(self.clock)},
                         delay=float(duration))]

    # ── state ────────────────────────────────────────────────────────────────

    def save_state(self):
        return {**super().save_state(), "assignment": (self._cases, self._last_event, self._cost)}

    def restore_state(self, state):
        super().restore_state(state)
        self._cases, self._last_event, self._cost = state["assignment"]

    def redraw_hidden(self):
        """Redraw what no policy can know yet: when the next case arrives and
        when the running tasks end.  For simulations that start from a state
        in the middle of a day.  Both are drawn from their distribution given
        the time that has already passed."""
        timers = self.id2node["arrival"].marking
        waiting = list(timers)
        timers.clear()
        for timer in waiting:          # exponential, so the time already waited is irrelevant
            timer.time = self.clock + random.expovariate(self.arrival_rate)
            timers.add(timer)
        running = self.id2node["in_progress"].marking
        tasks = list(running)
        running.clear()
        for task in tasks:
            v = task.value
            activity = self.activity[self.activity_names[v["activity"]]]
            ends = [v["start"] + activity["base_time"] * v["factor"] * spread
                    for spread in activity["duration_quantiles"]]
            ends = [t for t in ends if t > self.clock]
            if ends:
                task.time = random.choice(ends)
            running.add(task)

    def get_heuristic_observation(self):
        # Copying the net for every choice of a rollout's base heuristic takes
        # most of the training time, and the heuristics below read bindings only.
        return self if self.case_streams else super().get_heuristic_observation()

    def state_fingerprint(self):
        # gympn treats states with equal fingerprints as having equal futures;
        # the next holding cost also depends on when it was last settled.
        own = (self._cases, self._last_event)
        if not self.case_streams:
            return (super().state_fingerprint(), *own)
        # With case streams the future no longer depends on who worked on what
        # before, so finished cases and resource identities can be left out.
        marks = tuple((p._id, tuple(sorted((t.time, *(t.value.get(a, -1) for a in ("case_id", "step", "factor")))
                                           for t in p.marking)))
                      for p in self.places if p._id != "completed")
        return (self.clock, self.network_tag.tag, marks, self.stream_seed, *own)



class _Start:
    """Behaviour of one action transition: `_start` for a fixed activity."""

    def __init__(self, problem, activity):
        self.problem, self.activity = problem, activity

    def __call__(self, item, resource):
        return self.problem._start(self.activity, item, resource)


def _draw(distribution: dict, rng=random):
    return rng.choices(list(distribution), weights=list(distribution.values()))[0]


def make_problem(dataset: str, **kwargs) -> AssignmentProblem:
    return AssignmentProblem(dataset, **kwargs)


# ─── reference heuristics ────────────────────────────────────────────────────
# Each maps the enabled bindings to the index of the one to fire.

def _item_and_resource(binding):
    return binding[0][0][1], binding[0][1][1]


def spt(bindings):
    """Shortest (expected) processing time, oldest work item first."""
    def key(i):
        item, resource = _item_and_resource(bindings[i])
        return item.value["processing_time"] * resource.value["factor"], item.time
    return min(range(len(bindings)), key=key)


def fifo(bindings):
    """Longest-waiting work item, on the fastest idle resource."""
    def key(i):
        item, resource = _item_and_resource(bindings[i])
        return item.time, resource.value["factor"]
    return min(range(len(bindings)), key=key)


def longest_queue(bindings):
    """Activity with most waiting work items, on the fastest idle resource."""
    waiting = {}
    for b in bindings:
        waiting.setdefault(b[0][0][0]._id, set()).add(id(b[0][0][1]))

    def key(i):
        item, resource = _item_and_resource(bindings[i])
        return -len(waiting[bindings[i][0][0][0]._id]), resource.value["factor"], item.time
    return min(range(len(bindings)), key=key)


def uniform(bindings):
    """Random enabled transition, oldest work item first."""
    transition = random.choice(sorted({b[2]._id for b in bindings}))
    return min((i for i, b in enumerate(bindings) if b[2]._id == transition),
               key=lambda i: _item_and_resource(bindings[i])[0].time)


HEURISTICS = {"random": uniform, "fifo": fifo, "longest_queue": longest_queue, "spt": spt}


def heuristic_solver(choose) -> HeuristicSolver:
    """Wrap a heuristic as a gympn solver."""
    return HeuristicSolver(lambda net, tokens, bindings: choose(bindings))


# ─── simulation ──────────────────────────────────────────────────────────────

def simulate(dataset: str, choose, seed: int, horizon: float | None = None, on_decision=None,
             **kwargs) -> AssignmentProblem:
    """Run one episode under the heuristic *choose* and return the problem,
    with `task_log`, `case_log` and `reward` filled.

    Random numbers are keyed by transition (gympn's `stream_seed`), so two
    policies at the same seed face the same arrivals.  `on_decision(problem,
    bindings, chosen)` is called at every real decision, i.e. when at least two
    different transitions are enabled, before the chosen one fires.
    """
    pn = make_problem(dataset, **kwargs)
    pn.record = True
    horizon = horizon or HORIZON[dataset]
    pn.length = horizon
    pn.stream_seed = seed
    rng = random.Random(seed)          # only `uniform` draws outside a behaviour
    while True:
        bindings, active = pn.bindings()
        if not active or not bindings or pn.clock > horizon:
            return pn
        if pn.network_tag.is_action():
            random.seed(rng.random())
            chosen = bindings[choose(bindings)]
            if on_decision is not None and len({b[2]._id for b in bindings}) > 1:
                on_decision(pn, bindings, chosen)
        else:
            chosen = bindings[0]
        pn.fire(chosen)
        pn.update_reward(chosen)


if __name__ == "__main__":
    dataset = sys.argv[1]
    problem = make_problem(dataset)
    p = problem.params
    for classes in roles(p):
        load = expected_work_per_case(p, {a for c in classes for a in c["activities"]})
        print(f"classes {[c['factor'] for c in classes]}: work per case {load:.3f} h, capacity {capacity(classes):.2f}, "
              f"busy {problem.arrival_rate * load / capacity(classes):.0%}")
    print(f"arrival rate {problem.arrival_rate:.2f} cases/h "
          f"({p['arrivals_per_office_hour_in_log']} in the log)")
    print(f"{len(problem.places)} places, {len(problem.events)} evolutions, {len(problem.actions)} actions:")
    for t in problem.transition_names:
        print("  ", t)
    print(f"\n{'policy':<14} cycle time (h)  cases  decisions   [20 episodes]")
    for name, choose in HEURISTICS.items():
        decisions = []
        runs = [simulate(dataset, choose, seed, on_decision=lambda pn, b, c: decisions.append(c[2]._id))
                for seed in range(20)]
        cycle = [np.mean([c["cycle_time"] for c in r.case_log]) for r in runs]
        print(f"{name:<14} {np.mean(cycle):.3f} +- {np.std(cycle):.3f}  "
              f"{np.mean([len(r.case_log) for r in runs]):6.0f} {len(decisions) / len(runs):9.0f}")
