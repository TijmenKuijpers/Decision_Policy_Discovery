"""
bpi2012_train.py
----------------
Train a DRL policy with PPO on the semi-synthetic BPI2012 process and compare the
DRL policies, this one and that of bpi2012_dcl.py, with the reference heuristics.
Needs gympn >= 0.2.0.

    python bpi2012_train.py train   [--seeds 0 1 2 3 4] [--epochs 30]
    python bpi2012_train.py compare

`train` runs PPO once per seed and scores checkpoints on VALIDATION_DAYS; the
best one is stored in data/bpi2012_ppo_policy.pth.  `compare` uses TEST_DAYS, which play no role in training or selection.

Settings
--------
Network and optimiser settings are those gympn uses for its own business-process
experiments (examples/paper_examples/suite: envs/common.py, scripts/run_bpm.py).
With those alone PPO did no better than FIFO here, for two reasons:

  discount   gympn discounts by exp(-beta * t) with beta = 0.05 per time unit, in
             nets where a task takes about one unit.  Here it takes about 0.1
             hours, so every decision was credited with nearly the rest of the
             day.  beta = 1 per hour was best on validation days (of 0.5, 1, 2, 4).
  noise      A single choice moves the cost of a day by a few tenths of a
             case-hour, the day itself varies by 22.  At a share VINE_PROB of the
             decisions, gympn's paired rollouts therefore simulate every option
             on the same random future, and their difference enters the policy
             loss.  After the option, these rollouts continue with FIFO.  They keep the
             true end times of running tasks and the true next arrival, which
             the policy itself cannot see (training only).
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from gympn.solvers import GymSolver

import bpi2012_model as model
import symbolic_regression as sr

ROOT        = Path(__file__).resolve().parent
POLICY_FILES = {a: ROOT / "data" / f"bpi2012_{a}_policy.pth" for a in ("ppo", "dcl")}
RUN_DIR     = ROOT / "bpi2012_training"       # checkpoints and logs, not tracked

DAY = 8.0                                     # office hours per episode, starting empty

HYPER = dict(
    algorithm="ppo-clip", episodes=8, batch_size=128,
    policy_lr=3e-4, value_lr=3e-4, policy_updates=3, value_updates=4, lr_schedule=True,
    eps=0.2, lam=0.95, beta=1.0, smdp_discount=True,
    ent_bonus=0.01, policy_kld_limit=0.15,
    policy_kwargs={"encoder": "aepn"}, value_kwargs={"encoder": "aepn"},
    flat_obs=True, rollout_batch=8,
    vine_prob=0.1, vine_rollouts=4, vine_weight=3.0,
    test_in_train=False, save_freq=10,
)
VALIDATION_DAYS = range(20_000, 20_060)
TEST_DAYS       = range(30_000, 30_200)


# ─── the trained policy ──────────────────────────────────────────────────────

class DRLSolver(GymSolver):
    """The greedy policy, optionally recording every (state, action) it meets."""

    def __init__(self, path):
        super().__init__(str(path), None)
        # whether the network was trained with the time of day in its observation
        self.clock_node = getattr(self.policy_model, "clock_node", False)
        self.net = None               # the problem being simulated, set by run_day
        self.recording = None         # (states, actions) when recording

    def solve(self, obs):
        scores = super().solve(obs)
        if self.recording is not None:
            chosen = obs["actions_dict"][int(torch.argmax(scores.reshape(-1)))]
            states, actions = self.recording
            states.append(sr.RecordedState(self.net.get_heuristic_observation()))
            actions.append(chosen[2]._id)
        return scores


def make_training_problem(day=None, clock_node=False):
    pn = model.make_bpi2012()
    pn.flat_obs = True
    pn.merge_options = True           # one option per transition, oldest work item first
    pn.clock_node = clock_node
    pn.stream_seed = day
    return pn


def run_day(solver, day: int):
    """Simulate one office day; random numbers depend only on *day*."""
    pn = (make_training_problem(day, solver.clock_node) if isinstance(solver, DRLSolver)
          else model.make_bpi2012())
    pn.stream_seed = day
    pn.record = True
    if isinstance(solver, DRLSolver):
        solver.net = pn
    with contextlib.redirect_stdout(io.StringIO()):
        pn.testing_run(solver, length=DAY)
    return pn


def record_log(solver: DRLSolver, days) -> sr.TargetTrace:
    """The log DPDGen needs: every decision point with the action taken there."""
    solver.recording = ([], [])
    for day in days:
        run_day(solver, day)
    states, actions = solver.recording
    solver.recording = None
    return sr.TargetTrace(tuple(states), tuple(actions))


# ─── training ────────────────────────────────────────────────────────────────

def rollout_base(net, tokens, bindings):
    return model.fifo(bindings)


def train_one(job):
    seed, epochs, threads = job
    torch.set_num_threads(threads)
    t0 = time.time()
    run = RUN_DIR / f"seed{seed}"
    shutil.rmtree(run, ignore_errors=True)
    pn = make_training_problem()
    pn.case_streams = True
    pn.rollout_base = rollout_base
    with contextlib.redirect_stdout(io.StringIO()):
        pn.training_run(length=DAY, args_dict={
            **HYPER, "epochs": epochs, "agent_seed": seed, "name": "run",
            "logdir": str(run), "verbose": 0, "use_wandb": False, "open_tensorboard": False})
    minutes = (time.time() - t0) / 60
    # The second half of the checkpoints; earlier ones are still exploring.
    files = {int(f.stem.split("-")[1]): f for f in run.rglob("network-*.pth")}
    costs = {e: float(np.mean(day_costs(("policy", str(files[e])), VALIDATION_DAYS)))
             for e in sorted(files) if 2 * e >= epochs}
    best = min(costs, key=costs.get)
    return {"seed": seed, "path": str(files[best]), "epoch": best, "validation_cost": costs[best],
            "validation_costs": costs, "minutes": minutes,
            "mean_returns": np.asarray(pn.training_history["mean_returns"], dtype=float).tolist()}


def day_costs(policy, days):
    kind, what = policy
    solver = DRLSolver(what) if kind == "policy" else model.heuristic_solver(model.HEURISTICS[what])
    return [-run_day(solver, d).reward for d in days]


def train(seeds, epochs):
    RUN_DIR.mkdir(exist_ok=True)
    with ProcessPoolExecutor(len(seeds)) as pool:
        runs = list(pool.map(train_one, [(s, epochs, 2) for s in seeds]))
    spt = float(np.mean(day_costs(("heuristic", "spt"), VALIDATION_DAYS)))
    for r in runs:
        curve = ", ".join(f"{c:.2f} (epoch {e})" for e, c in r["validation_costs"].items())
        print(f"seed {r['seed']}: validation cost {curve} case-hours per day; "
              f"SPT {spt:.2f}; trained in {r['minutes']:.0f} min")
    best = min(runs, key=lambda r: r["validation_cost"])
    shutil.copyfile(best["path"], POLICY_FILES["ppo"])
    (RUN_DIR / "runs.json").write_text(json.dumps(runs, indent=1), encoding="utf-8")
    print(f"seed {best['seed']}, epoch {best['epoch']} stored in {POLICY_FILES['ppo']}")


# ─── comparison ──────────────────────────────────────────────────────────────

def _day(job):
    torch.set_num_threads(1)
    (kind, what), days = job
    solver = DRLSolver(what) if kind == "policy" else model.heuristic_solver(model.HEURISTICS[what])
    out = []
    for d in days:
        pn = run_day(solver, d)
        out.append((-pn.reward, float(np.mean([c["cycle_time"] for c in pn.case_log])), len(pn.case_log)))
    return out


def compare(days=TEST_DAYS):
    policies = {name: ("heuristic", name) for name in model.HEURISTICS}
    policies.update({a: ("policy", str(f)) for a, f in POLICY_FILES.items() if f.exists()})
    chunks = [list(days)[i::8] for i in range(8)]
    table = {}
    with ProcessPoolExecutor(8) as pool:
        for name, p in policies.items():
            parts = list(pool.map(_day, [(p, c) for c in chunks]))
            rows = {d: r for c, part in zip(chunks, parts) for d, r in zip(c, part)}
            table[name] = np.array([rows[d] for d in days])
    print(f"{len(days)} test days of {DAY:g} h; cost = case-hours in the system per day (what training minimises)")
    for name, t in table.items():
        diff = t[:, 0] - table["spt"][:, 0]
        half = 1.96 * diff.std(ddof=1) / np.sqrt(len(diff))
        print(f"{name:<14} cost {t[:, 0].mean():6.2f}  cycle time {t[:, 1].mean():.3f} h  "
              f"cases {t[:, 2].mean():5.1f}  cost vs SPT {diff.mean():+6.2f} +- {half:.2f}")
    return table


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["train", "compare"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--epochs", type=int, default=30)
    args = parser.parse_args()
    if args.command == "train":
        train(args.seeds, args.epochs)
    else:
        compare()
