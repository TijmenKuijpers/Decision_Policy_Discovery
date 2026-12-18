"""The semi-synthetic BPI2012 process (bpi2012_model.py).  Needs gympn >= 0.2.0."""

import copy
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

gympn = pytest.importorskip("gympn")
if not hasattr(gympn, "seed_everything"):
    pytest.skip("needs gympn >= 0.2.0", allow_module_level=True)

import bpi2012_model as m
from policy_grammar import ALL, ENABLED, Compare, Count, Fire, IfThenElse, Min
from symbolic_regression import RecordedState


@pytest.fixture(scope="module")
def runs():
    return [m.simulate(m.spt, seed) for seed in range(12)]


def test_routing_is_a_distribution():
    p = m.load_params()
    assert sum(a["initial_probability"] for a in p["activities"]) == pytest.approx(1, abs=1e-4)
    for a in p["activities"]:
        assert sum(a["next"].values()) == pytest.approx(1, abs=1e-4)


def test_one_transition_per_activity_and_class_in_the_log():
    pn = m.make_bpi2012()
    assert len(pn.transition_names) == 11
    assert "assess_fraud_0.86" in pn.transition_names
    assert "assess_fraud_1.85" not in pn.transition_names


def test_reward_is_minus_the_cases_in_system_over_time(runs):
    for pn in runs:
        open_since = [t.value["case_start"] for name in (*pn.activity_names, "in_progress")
                      for t in pn.id2node[name].marking]
        assert len(open_since) == pn._cases
        expected = sum(c["cycle_time"] for c in pn.case_log) + sum(pn._last_event - s for s in open_since)
        assert -pn.reward == pytest.approx(expected)


def test_resources_are_conserved_and_never_double_booked(runs):
    for pn in runs:
        idle = sum(len(pn.id2node[f"resource_{f}"].marking) for f in pn.factors)
        assert idle + len(pn.id2node["in_progress"].marking) == 5
        for r in range(5):
            tasks = sorted((t["start"], t["complete"]) for t in pn.task_log if t["resource"] == r)
            assert all(c1 <= s2 + 1e-9 for (_, c1), (s2, _) in zip(tasks, tasks[1:]))


def test_same_seed_same_arrivals_for_every_policy():
    a, b = m.simulate(m.spt, 3), m.simulate(m.fifo, 3)
    starts = [{c["case_id"]: c["start"] for c in pn.case_log} for pn in (a, b)]
    common = starts[0].keys() & starts[1].keys()
    assert len(common) > 400
    assert all(starts[0][c] == pytest.approx(starts[1][c]) for c in common)


def test_durations_follow_base_time_times_factor(runs):
    tasks = [t for pn in runs for t in pn.task_log]
    activity = runs[0].activity
    ratio = [(t["complete"] - t["start"]) / (activity[t["activity"]]["base_time"] * t["factor"]) for t in tasks]
    assert np.mean(ratio) == pytest.approx(1, abs=0.08)


def test_copies_do_not_share_state():
    pn = m.make_bpi2012()
    twin = copy.deepcopy(pn)
    twin.testing_run(m.heuristic_solver(m.spt), length=5, seed=1)
    assert twin.reward < 0 and twin._cases >= 0 and twin._last_event > 0
    assert pn.reward == 0 and pn._last_event == 0 and pn.clock == 0


def test_dpdgen_grammar_reads_the_state():
    """Places, attributes and transitions are usable as grammar terminals."""
    seen = []
    m.simulate(m.spt, 0, horizon=5, on_decision=lambda pn, b, c: seen.append((RecordedState(pn), c[2]._id)))
    assert seen
    state, action = seen[-1]
    assert action in m.make_bpi2012().transition_names
    assert Count("resource_0.86", ENABLED).evaluate(state) <= 4
    policy = IfThenElse(Compare("<=", Min("handle_leads", "processing_time", ALL), Min("complete_application", "processing_time", ALL)),
                        Fire("handle_leads_0.86"), Fire("complete_application_0.86"))
    assert policy.evaluate(state) in m.make_bpi2012().transition_names
