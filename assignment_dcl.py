"""
assignment_dcl.py
-----------------
Train a policy on a semi-synthetic task-assignment process with Deep Controlled
Learning (Temizoz et al., EJOR 2025), as implemented in gympn >= 0.2.0
(gympn.policy_iteration).

    python assignment_dcl.py bpi2012 round 1     # improves on FIFO
    python assignment_dcl.py bpi2012 round 2     # improves on the network of round 1

One round has two steps.

  collect  Play DAYS office days.  At every decision with a choice, simulate the
           rest of the day after each option, or the next LOOKAHEAD hours of it,
           with the current policy (FIFO in round 1) taking the later decisions,
           and take the best option.
           Sequential Halving spends ROLLOUTS simulations per option, all
           options on the same random futures.
  distill  Train the policy network to make the same choices.

The simulations must not know more than a policy can: the next arrival and the
end times of running tasks are redrawn in each (AssignmentProblem.redraw_hidden).

Networks are selected on validation days; assignment_train.TEST_DAYS play no role.
Unlike the PPO policy, these networks also observe the time of day.

Outcome on BPI2012: on 200 further days (22000-22199) the round 2 network cost 0.62 +- 1.01
case-hours per day less than the PPO policy of assignment_train.py, and 0.04 +- 1.08
less than the round 1 network.  Both differences are within the noise.

Each round stores its best network in data/<dataset>_dcl_policy.pth, where
ga_assignment_conf.py reads it.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import torch
from gympn.environment import AEPN_Env
from gympn.policy_iteration import HeuristicBase, NetworkBase, RolloutPlanner, collect_decisions, distill
from gympn.train import make_parser, make_policy_network

import assignment_train as base

DAYS      = 40
ROLLOUTS  = 32
EPOCHS    = 15
TAUS      = (0.0, 0.1, 0.25)      # 0: learn the best option; > 0: softmax(scores / tau)
NET_SEEDS = (0, 1, 2)

# Hours simulated after each option.  A full day where that is affordable; with many
# resources a day has many more decisions, and the effect of one fades quickly.
LOOKAHEAD = {"bpi2012": 8.0, "bpi2012_4c": 8.0, "bpi2017": 1.0, "bpi2017_2c": 8.0, "bpi2017_4c": 8.0,
             "micro": 80.0, "cons": 40.0}
# Share of the decisions that is labelled; the current policy takes the others.
SHARE = {"bpi2012": 1.0, "bpi2012_4c": 1.0, "bpi2017": 0.125, "bpi2017_2c": 1.0, "bpi2017_4c": 1.0,
         "micro": 1.0, "cons": 1.0}
# Input features the network accepts, where gympn's 32 are too few for the transitions.
INPUT_FEATURES = {"cons": 64}


def round_dir(dataset: str, k: int) -> Path:
    return base.run_dir(dataset) / "dcl" / f"round{k}"


class Env(AEPN_Env):
    """AEPN_Env whose snapshots leave out `run`, the list of everything fired
    so far.  It does not influence the simulation, but gympn copies it for every
    simulated future, which made a day ten times slower to label."""

    def get_state(self):
        run, self.run = self.run, []
        try:
            return {**super().get_state(), "fired": list(run)}
        finally:
            self.run = run

    def set_state(self, snapshot):
        super().set_state(snapshot)
        self.run = list(snapshot["fired"])


def make_env(dataset):
    pn = base.make_training_problem(dataset, clock_node=True)
    pn.day = pn.length = base.DAY[dataset]
    pn.case_streams = True
    pn.lookahead = LOOKAHEAD[dataset]
    return Env(pn)


def redraw(pn):
    """Prepare a simulated future; gympn calls it at the start of each."""
    pn.redraw_hidden()
    pn.length = min(pn.day, pn.clock + pn.lookahead)


class DayPlanner(RolloutPlanner):
    share = 1.0

    def choose(self, env, tag=()):
        if self.share < 1 and random.Random(f"label/{tag}").random() >= self.share:
            h = self.base(env)                # a single option: run_round leaves it out
            self.last = {"options": 1, "base": h, "scores": None, "reps": [h], "chosen": h}
            return h
        try:
            return super().choose(env, tag)
        finally:
            env.pn.length = env.pn.day        # `env` itself also plays the simulated futures


class Planner:
    """Builds the planner of round *k*; a class so that worker processes can unpickle it."""

    def __init__(self, dataset: str, k: int, rollouts: int = ROLLOUTS):
        self.dataset, self.k, self.rollouts = dataset, k, rollouts

    def __call__(self, env):
        policy = (HeuristicBase(base.rollout_base) if self.k == 1 else
                  NetworkBase(torch.load(round_dir(self.dataset, self.k - 1) / "policy.pth", weights_only=False)))
        planner = DayPlanner(policy, sh_budget=self.rollouts, component=False, seed=self.k, resample=redraw)
        planner.share = SHARE[self.dataset]
        return planner


def new_network(dataset: str, seed: int):
    args = make_parser().parse_args([])
    args.policy_kwargs = {"encoder": "aepn"}
    if dataset in INPUT_FEATURES:
        args.policy_kwargs["encoder_kwargs"] = {"max_in_features": INPUT_FEATURES[dataset]}
    args.flat_obs = True
    torch.manual_seed(seed)
    policy = make_policy_network(args, metadata=make_env(dataset).pn.make_metadata())
    policy.clock_node = True          # read by DRLSolver
    return policy


def _train(job):
    dataset, k, tau, seed = job
    torch.set_num_threads(1)
    out = round_dir(dataset, k)
    graphs = torch.load(out / "decisions.pt", weights_only=False)
    policy = (new_network(dataset, seed) if k == 1 else
              torch.load(round_dir(dataset, k - 1) / "policy.pth", weights_only=False))
    path = out / f"tau{tau:g}_seed{seed}.pth"

    def evaluate(p):
        torch.save(p, path)
        return {"value": -float(np.mean(base.day_costs(dataset, ("policy", str(path)), base.VALIDATION_DAYS)))}

    history = distill(policy, graphs, epochs=EPOCHS, seed=seed, tau=tau,
                      evaluate=evaluate, eval_every=5, select="value")
    torch.save(policy, path)
    return {"tau": tau, "seed": seed, "path": str(path), "epoch": history["selected_epoch"],
            "validation_costs": {e["epoch"]: -e["value"] for e in history["evals"]},
            "loss": history["loss"]}


def run_round(dataset: str, k: int, days: int, workers: int, train_workers: int, reuse: bool = False):
    out = round_dir(dataset, k)
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()

    def log(message):
        print(f"{(time.time() - started) / 60:6.1f} min  {message}", flush=True)

    if reuse:
        graphs = torch.load(out / "decisions.pt", weights_only=False)
    else:
        seeds = [2_000_000 + 100_000 * (k - 1) + d for d in range(days)]
        graphs = collect_decisions(partial(make_env, dataset), Planner(dataset, k), seeds, workers=workers, log=log)
        graphs = [g for g in graphs if int(g.t_ncls) > 1]     # decisions with a choice
        torch.save(graphs, out / "decisions.pt")
    changed = np.mean([int(g.t_chosen) != int(g.t_base) for g in graphs])
    log(f"{len(graphs)} decisions with a choice; the planner departs from its base in {changed:.0%}")

    del graphs                                                # each process below loads its own
    jobs = [(dataset, k, tau, seed) for tau in TAUS for seed in NET_SEEDS]
    with ProcessPoolExecutor(min(train_workers, len(jobs))) as pool:
        runs = list(pool.map(_train, jobs))
    for r in runs:
        curve = ", ".join(f"{c:.2f} (epoch {e})" for e, c in r["validation_costs"].items())
        log(f"tau {r['tau']:g} seed {r['seed']}: validation cost {curve}")
    best = min(runs, key=lambda r: min(r["validation_costs"].values()))
    torch.save(torch.load(best["path"], weights_only=False), out / "policy.pth")
    shutil.copyfile(out / "policy.pth", base.policy_file(dataset, "dcl"))
    (out / "runs.json").write_text(json.dumps(runs, indent=1), encoding="utf-8")
    for name in ("fifo", "spt"):
        log(f"{name}: validation cost {np.mean(base.day_costs(dataset, ('heuristic', name), base.VALIDATION_DAYS)):.2f}")
    log(f"tau {best['tau']:g} seed {best['seed']} epoch {best['epoch']} stored in {out / 'policy.pth'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=base.model.DATASETS)
    parser.add_argument("command", choices=["round"])
    parser.add_argument("k", type=int)
    parser.add_argument("--days", type=int, default=DAYS)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--train-workers", type=int, default=5, help="networks trained at once; each loads all decisions")
    parser.add_argument("--reuse", action="store_true", help="train on the decisions collected before")
    args = parser.parse_args()
    run_round(args.dataset, args.k, args.days, args.workers, args.train_workers, args.reuse)
