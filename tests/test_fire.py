"""FIRE(t) implies that t can fire; otherwise the next rule decides."""

import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from policy_grammar import Compare, Fire, IfThenElse, Number, Postpone, make_heuristic

TRUE, FALSE = Compare("=", Number(1), Number(1)), Compare("=", Number(1), Number(0))


def state(*can_fire):
    return SimpleNamespace(clock=0.0, places=[], can_fire=frozenset(can_fire))


def test_a_rule_whose_action_cannot_fire_is_passed_over():
    policy = IfThenElse(TRUE, Fire("a"), IfThenElse(TRUE, Fire("b"), Postpone()))
    assert policy.evaluate(state("a", "b")) == "a"
    assert policy.evaluate(state("b")) == "b"
    assert policy.evaluate(state("c")) == "postpone"


def test_the_condition_still_decides():
    assert IfThenElse(FALSE, Fire("a"), Fire("b")).evaluate(state("a", "b")) == "b"


def test_postpone_always_applies():
    assert IfThenElse(TRUE, Postpone(), Fire("a")).evaluate(state("a")) == "postpone"


def test_a_final_action_that_cannot_fire_postpones():
    assert Fire("a").evaluate(state("b")) == "postpone"
    assert IfThenElse(FALSE, Fire("b"), Fire("a")).evaluate(state("b")) == "postpone"


def test_without_availability_every_action_is_available():
    assert Fire("a").evaluate({}) == "a"


def test_the_gympn_adapter_passes_availability_on():
    heuristic = make_heuristic(IfThenElse(TRUE, Fire("a"), Fire("b")))
    assert heuristic(SimpleNamespace(clock=0.0, places=[]), {"a": [], "b": ["binding"]}) == {"b": "binding"}
