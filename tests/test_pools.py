"""The experiment on the number of action transitions (ga_pools.py).  Needs gympn >= 0.2.0."""

import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

gympn = pytest.importorskip("gympn")
if not hasattr(gympn, "seed_everything"):
    pytest.skip("needs gympn >= 0.2.0", allow_module_level=True)

import assignment_model as m
import assignment_train as train
import ga_pools as p
import symbolic_regression as sr
from policy_grammar import Compare, Fire, IfThenElse, Number, Postpone


def spt_tree(dataset):
    """SPT written out: every action in order of expected duration.  FIRE applies only if it can."""
    params = m.load_params(dataset)
    base = {a["label"]: a["base_time"] for a in params["activities"]}

    def duration(t):
        task, factor = t.rsplit("_", 1)
        return base[task] * float(factor)
    tree = Postpone()
    for t in sorted(p.conf.domain(dataset).transitions, key=duration, reverse=True):
        tree = IfThenElse(Compare("=", Number(1), Number(1)), Fire(t), tree)
    return tree


@pytest.mark.parametrize("dataset", p.MODELS)
def test_spt_as_a_policy_tree(dataset):
    tree = spt_tree(dataset)
    assert len(sr.ite_nodes(tree)) == len(p.conf.domain(dataset).transitions)     # fits the maximum depth
    log = p._day_log(dataset, "spt", 1)
    assert log.counts(tree) == (0, len(log))
    # simulated, it does what SPT does, although its net allows postponing
    pn, solver = p.tree_day(dataset, tree, 3)
    ref = train.run_day(dataset, m.heuristic_solver(m.spt), 3)
    assert pn.reward == pytest.approx(ref.reward) and pn.case_log == ref.case_log
    assert solver.decisions > 0 and solver.waits == 0


def test_a_policy_that_never_assigns_waits_and_costs_more():
    pn, solver = p.tree_day("bpi2012", Postpone(), 3)
    ref = train.run_day("bpi2012", m.heuristic_solver(m.spt), 3)
    assert solver.waits == solver.decisions > 0
    assert pn.reward < ref.reward


def test_the_models_differ_in_actions_but_not_in_capacity():
    staff = [sum(c["staff"] for c in m.load_params(d)["resource_classes"]) for d in p.MODELS]
    assert staff == [5, 5, 5, 5]
    assert [len(p.conf.domain(d).transitions) for d in p.MODELS] == [11, 21, 14, 28]
    capacity = {d: m.capacity(m.load_params(d)["resource_classes"]) for d in p.MODELS}
    assert capacity["bpi2012_4c"] == pytest.approx(capacity["bpi2012"], rel=0.02)
    assert capacity["bpi2017_4c"] == pytest.approx(capacity["bpi2017_2c"], rel=0.02)


def test_trees_survive_storage():
    d, rng = p.conf.domain("bpi2017_2c"), random.Random(2)
    cfg = p.shared.make_config(d.vocab, d.transitions, max_depth=14)
    for _ in range(100):
        tree = sr.rnd_policy(rng, cfg)
        assert repr(p.from_json(p.to_json(tree))) == repr(tree)
