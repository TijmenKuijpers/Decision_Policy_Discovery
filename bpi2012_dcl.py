"""
bpi2012_dcl.py
--------------
Train a policy on the semi-synthetic BPI2012 process with Deep Controlled
Learning (Temizoz et al., EJOR 2025), as implemented in gympn >= 0.2.0
(gympn.policy_iteration).

    python bpi2012_dcl.py round 1          # improves on FIFO
    python bpi2012_dcl.py round 2          # improves on the network of round 1

One round has two steps.

  collect  Play DAYS office days.  At every decision with a choice, simulate the
           rest of the day after each option, with the current policy (FIFO in
           round 1) taking the later decisions, and take the best option.
           Sequential Halving spends ROLLOUTS simulations per option, all
           options on the same random futures.
  distill  Train the policy network to make the same choices.

The simulations must not know more than a policy can: the next arrival and the
end times of running tasks are redrawn in each (BPI2012Problem.redraw_hidden).

Networks are selected on validation days; bpi2012_train.TEST_DAYS play no role.
Unlike the PPO policy, these networks also observe the time of day.

Outcome: on 200 further days (22000-22199) the round 2 network cost 0.62 +- 1.01
case-hours per day less than the PPO policy of bpi2012_train.py, and 0.04 +- 1.08
less than the round 1 network.  Both differences are within the noise.

Each round stores its best network in data/bpi2012_dcl_policy.pth, where
ga_bpi2012_conf.py reads it.
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from gympn.environment import AEPN_Env
from gympn.policy_iteration import HeuristicBase, NetworkBase, RolloutPlanner, collect_decisions, distill
from gympn.train import make_parser, make_policy_network

import bpi2012_train as base

DAYS      = 40
ROLLOUTS  = 32
EPOCHS    = 15
TAUS      = (0.0, 0.1, 0.25)      # 0: learn the best option; > 0: softmax(scores / tau)
NET_SEEDS = (0, 1, 2)

RUN_DIR = base.RUN_DIR / "dcl"


def round_dir(k: int) -> Path:
    return RUN_DIR / f"round{k}"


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


def make_env():
    pn = base.make_training_problem(clock_node=True)
    pn.length = base.DAY
    pn.case_streams = True
    return Env(pn)


def redraw(pn):
    pn.redraw_hidden()


class Planner:
    """Builds the planner of round *k*; a class so that worker processes can unpickle it."""

    def __init__(self, k: int, rollouts: int = ROLLOUTS):
        self.k, self.rollouts = k, rollouts

    def __call__(self, env):
        policy = (HeuristicBase(base.rollout_base) if self.k == 1 else
                  NetworkBase(torch.load(round_dir(self.k - 1) / "policy.pth", weights_only=False)))
        return RolloutPlanner(policy, sh_budget=self.rollouts, component=False, seed=self.k, resample=redraw)


def new_network(seed: int):
    args = make_parser().parse_args([])
    args.policy_kwargs = {"encoder": "aepn"}
    args.flat_obs = True
    torch.manual_seed(seed)
    policy = make_policy_network(args, metadata=make_env().pn.make_metadata())
    policy.clock_node = True          # read by DRLSolver
    return policy


def _train(job):
    k, tau, seed = job
    torch.set_num_threads(1)
    out = round_dir(k)
    graphs = torch.load(out / "decisions.pt", weights_only=False)
    policy = (new_network(seed) if k == 1 else
              torch.load(round_dir(k - 1) / "policy.pth", weights_only=False))
    path = out / f"tau{tau:g}_seed{seed}.pth"

    def evaluate(p):
        torch.save(p, path)
        return {"value": -float(np.mean(base.day_costs(("policy", str(path)), base.VALIDATION_DAYS)))}

    history = distill(policy, graphs, epochs=EPOCHS, seed=seed, tau=tau,
                      evaluate=evaluate, eval_every=5, select="value")
    torch.save(policy, path)
    return {"tau": tau, "seed": seed, "path": str(path), "epoch": history["selected_epoch"],
            "validation_costs": {e["epoch"]: -e["value"] for e in history["evals"]},
            "loss": history["loss"]}


def run_round(k: int, days: int, workers: int):
    out = round_dir(k)
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()

    def log(message):
        print(f"{(time.time() - started) / 60:6.1f} min  {message}", flush=True)

    seeds = [2_000_000 + 100_000 * (k - 1) + d for d in range(days)]
    graphs = collect_decisions(make_env, Planner(k), seeds, workers=workers, log=log)
    graphs = [g for g in graphs if int(g.t_ncls) > 1]         # decisions with a choice
    torch.save(graphs, out / "decisions.pt")
    changed = np.mean([int(g.t_chosen) != int(g.t_base) for g in graphs])
    log(f"{len(graphs)} decisions with a choice; the planner departs from its base in {changed:.0%}")

    jobs = [(k, tau, seed) for tau in TAUS for seed in NET_SEEDS]
    with ProcessPoolExecutor(min(workers, len(jobs))) as pool:
        runs = list(pool.map(_train, jobs))
    for r in runs:
        curve = ", ".join(f"{c:.2f} (epoch {e})" for e, c in r["validation_costs"].items())
        log(f"tau {r['tau']:g} seed {r['seed']}: validation cost {curve}")
    best = min(runs, key=lambda r: min(r["validation_costs"].values()))
    torch.save(torch.load(best["path"], weights_only=False), out / "policy.pth")
    shutil.copyfile(out / "policy.pth", base.POLICY_FILES["dcl"])
    (out / "runs.json").write_text(json.dumps(runs, indent=1), encoding="utf-8")
    for name in ("fifo", "spt"):
        log(f"{name}: validation cost {np.mean(base.day_costs(('heuristic', name), base.VALIDATION_DAYS)):.2f}")
    log(f"tau {best['tau']:g} seed {best['seed']} epoch {best['epoch']} stored in {out / 'policy.pth'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["round"])
    parser.add_argument("k", type=int)
    parser.add_argument("--days", type=int, default=DAYS)
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    run_round(args.k, args.days, args.workers)
