"""Noise in policy execution (symbolic_regression.NoisyPolicy, ga_noise.py)."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import symbolic_regression as sr


class Always:
    def __init__(self, action):
        self.action = action

    def evaluate(self, state):
        return self.action

    def __repr__(self):
        return f"ALWAYS({self.action})"


STATE = SimpleNamespace(can_fire=frozenset({"a", "b", "c"}))


def test_without_noise_the_policy_acts_alone():
    noisy = sr.NoisyPolicy(Always("a"), 0.0, 1)
    assert all(noisy.evaluate(STATE) == "a" for _ in range(1000))


def test_noise_draws_from_the_available_actions_and_postpone():
    noisy = sr.NoisyPolicy(Always("a"), 1.0, 1)
    drawn = {noisy.evaluate(STATE) for _ in range(1000)}
    assert drawn == {"a", "b", "c", "postpone"}


@pytest.mark.parametrize("epsilon", [0.1, 0.3, 0.5])
def test_the_share_of_deviations_is_epsilon_times_the_chance_of_another_action(epsilon):
    noisy, n = sr.NoisyPolicy(Always("a"), epsilon, 2), 40_000
    share = sum(noisy.evaluate(STATE) != "a" for _ in range(n)) / n
    assert share == pytest.approx(epsilon * 3 / 4, abs=0.01)


def test_the_same_seed_gives_the_same_actions():
    first, second = (sr.NoisyPolicy(Always("a"), 0.4, 3) for _ in range(2))
    assert [first.evaluate(STATE) for _ in range(500)] == [second.evaluate(STATE) for _ in range(500)]


def test_policies_with_other_noise_have_other_logs():
    assert repr(sr.NoisyPolicy(Always("a"), 0.1, 3)) != repr(sr.NoisyPolicy(Always("a"), 0.2, 3))


# ─── on a simulated process ──────────────────────────────────────────────────

gympn = pytest.importorskip("gympn")
if not hasattr(gympn, "seed_everything"):
    pytest.skip("needs gympn >= 0.2.0", allow_module_level=True)

import ga_known as k


def record(epsilon):
    m = k.spec("priority").module
    cache = sr.TraceCache(m._TRACES.make_system, m._TRACES.seed_base, m._TRACES.pick_binding)
    return cache.trace(sr.NoisyPolicy(m.REFERENCE_POLICY, epsilon, 777), m.N_ROLLOUTS, m.HORIZON)


def test_on_a_process_no_noise_gives_the_noise_free_log():
    m = k.spec("priority").module
    clean = m._TRACES.trace(m.REFERENCE_POLICY, m.N_ROLLOUTS, m.HORIZON)
    assert record(0.0).actions == clean.actions


def test_on_a_process_noise_is_reproducible_and_deviates_about_as_expected():
    m = k.spec("priority").module
    log = record(0.2)
    assert record(0.2).actions == log.actions
    # one action that can fire and POSTPONE: half of the noisy draws deviate
    wrong, n = log.counts(m.REFERENCE_POLICY)
    assert 0.05 < wrong / n < 0.15
