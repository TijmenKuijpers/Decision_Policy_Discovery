"""The rerun of the processes with a known policy (ga_known.py).  Needs gympn >= 0.2.0."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

gympn = pytest.importorskip("gympn")
if not hasattr(gympn, "seed_everything"):
    pytest.skip("needs gympn >= 0.2.0", allow_module_level=True)

import ga_known as k

PUBLISHED = json.loads((ROOT / "evaluation_results_n20" / "results.json").read_text(encoding="utf-8"))["runs"]


@pytest.mark.parametrize("key", k.PROCESSES)
def test_every_logged_action_can_fire(key):
    m = k.spec(key).module
    trace = m._TRACES.trace(m.REFERENCE_POLICY, m.N_ROLLOUTS, m.HORIZON)
    assert m.conformance_counts(m.REFERENCE_POLICY) == (0, len(trace))
    assert all(a == "postpone" or a in s.can_fire for s, a in zip(trace.states, trace.actions))
    assert all(s.can_fire and s.can_fire <= set(m.TRANSITIONS) for s in trace.states)


@pytest.mark.parametrize("key", ["batching", "priority"])
def test_nothing_changes_where_the_only_action_can_always_fire(key):
    """The log of these processes is the one published before FIRE implied availability."""
    m = k.spec(key).module
    trace = m._TRACES.trace(m.REFERENCE_POLICY, m.N_ROLLOUTS, m.HORIZON)
    assert len(trace) == PUBLISHED[key][0]["decisions"]
    assert all(s.can_fire == set(m.TRANSITIONS) for s in trace.states)
