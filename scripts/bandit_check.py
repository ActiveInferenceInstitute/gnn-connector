"""Check the public bandit's policy and a synthetic change to its likelihoods.

The reader checks the original symmetric fixture. Running this script directly
checks the asymmetric example. An outcome with zero mass has no posterior.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from fractions import Fraction as F
from pathlib import Path
from typing import Any


def _check(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def _entropy(p: F) -> float:
    return -sum(float(x) * math.log(x) for x in (p, 1 - p) if x)


def _ratio(x: object) -> F:
    if type(x) not in (int, float):
        raise ValueError("expected a numeric tensor entry")
    return F(str(x))


def _channels(record: dict[str, Any]) -> list[tuple[F, F]]:
    """Reduce B and A to win probabilities given each action and context."""
    _check(
        record["model_parameters"]["b_tensor_order"] == "next_state_previous_state_action",
        "unexpected transition axes",
    )
    a, b = record["A_matrix"], record["B_matrix"]
    _check(len(a) == 3 and all(len(row) == 6 for row in a), "invalid likelihood shape")
    _check(
        len(b) == 6 and all(len(row) == 6 and all(len(pair) == 2 for pair in row) for row in b),
        "invalid transition shape",
    )
    for state in range(6):
        for arm in (0, 1):
            target = 3 * (state // 3) + 1 + arm
            column = [_ratio(b[i][state][arm]) for i in range(6)]
            _check(column == [int(i == target) for i in range(6)], "wrong context or arm in B")
    for state in range(6):
        column = [_ratio(row[state]) for row in a]
        _check(min(column) >= 0 and sum(column) == 1, "non-stochastic likelihood")
        _check(column[0] == int(state % 3 == 0), "unexpected no-observation support")
    channels = [(_ratio(a[2][i]), _ratio(a[2][i + 3])) for i in (1, 2)]
    _check(
        channels == [(F(4, 5), F(1, 5)), (F(1, 5), F(4, 5))], "expected complementary 80/20 arms"
    )
    return channels


def _step(p: F, rates: tuple[F, F]) -> tuple[F, dict[F, F], float, float]:
    """Return win probability, posterior law, information and expected free energy."""
    left, right = rates
    win = p * left + (1 - p) * right
    law: defaultdict[F, F] = defaultdict(F)
    for prob, rate in ((win, left), (1 - win, 1 - left)):
        if prob:
            law[p * rate / prob] += prob
    _check(
        sum(law.values()) == 1 and sum(q * w for q, w in law.items()) == p,
        "posterior law violates total probability",
    )
    gain = _entropy(p) - sum(float(w) * _entropy(q) for q, w in law.items())
    log_z = math.log(1 + math.exp(-1) + math.exp(1))
    risk = sum(float(w) * (math.log(w) + log_z - c) for w, c in ((win, 1), (1 - win, -1)) if w)
    ambiguity = float(p) * _entropy(left) + float(1 - p) * _entropy(right)
    score = risk + ambiguity
    _check(
        abs(score - (log_z + 1 - 2 * float(win) - gain)) < 1e-12,
        "risk and ambiguity disagree with negative log preference minus information",
    )
    return win, dict(law), gain, score


def evaluate(record: dict[str, Any]) -> dict[str, Any]:
    """Propagate beliefs under the minimum-score feedback policy for eight choices."""
    rates = _channels(record)
    d = [_ratio(v) for v in record["D_vector"]]
    _check(d == [F(1, 2), 0, 0, F(1, 2), 0, 0], "expected the symmetric start prior")
    _check([_ratio(v) for v in record["C_vector"]] == [0, -1, 1], "unexpected log preferences")
    horizon = record["num_timesteps"]
    _check(horizon == 8 and type(horizon) is int, "expected eight trials")
    prior = d[0]
    beliefs = {prior: F(1)}
    wins, info, score = F(0), 0.0, 0.0
    decisions = 0
    for _ in range(horizon):
        updated: defaultdict[F, F] = defaultdict(F)
        for p, mass in beliefs.items():
            left, right = (_step(p, r) for r in rates)
            _check(left[1] == right[1], "continuation law depends on the action")
            gap = F(6, 5) * (2 * p - 1)
            _check(abs(right[3] - left[3] - float(gap)) < 1e-12, "unexpected score gap")
            win, law, gain, cost = left if gap >= 0 else right
            wins += mass * win
            info += float(mass) * gain
            score += float(mass) * cost
            for posterior, w in law.items():
                updated[posterior] += mass * w
            decisions += 1
        beliefs = dict(updated)
        _check(sum(beliefs.values()) == 1, "missing belief mass")
    remaining = sum(float(w) * _entropy(q) for q, w in beliefs.items())
    _check(abs(info + remaining - _entropy(prior)) < 1e-12, "information failed to telescope")
    return {
        "trials": horizon,
        "belief_time_pairs": decisions,
        "terminal_beliefs": len(beliefs),
        "expected_wins": str(wins),
        "information_nats": info,
        "total_expected_free_energy": score,
    }


def check_example(root: Path) -> None:
    """Use the connector's leased GNN process. Never parse the source here."""
    from gnn_connector.gnn_bridge.reader import read_gnn

    result = read_gnn(root / "examples/models/two_armed_bandit.gnn.md", project_root=root)
    if not result.outcome.succeeded or result.record is None:
        raise SystemExit(f"Reader failed: {result.outcome.value} {result.reasons}")
    print(json.dumps(evaluate(result.record["extraction"]), sort_keys=True))


def planning_reversal() -> dict[str, Any]:
    """Compare one and two choices in a synthetic variant with the same log preferences.

    The reported advantage is the expected score saved by the best first action.
    Use the Bellman recursion for the values and rational bounds for both signs.
    """
    prior = F(1, 2)
    rate = F(7, 8)
    reveal = (F(1), F(0))
    safe = (rate, rate)
    win, law, _, reveal_cost = _step(prior, reveal)
    safe_win, unchanged, _, safe_cost = _step(prior, safe)
    _check(law == {F(0): prior, F(1): prior}, "revealing arm must identify the context")
    _check(unchanged == {prior: F(1)}, "safe arm must preserve the prior")

    # Revelation leaves no uncertainty. On trial two maximize win probability.
    wins = win
    reveal_total = reveal_cost
    for p, mass in law.items():
        options = [_step(p, arm) for arm in (reveal, safe)]
        best_win, _, _, best_cost = min(options, key=lambda step: step[3])
        _check(best_win == max(p, rate), "wrong continuation at known context")
        wins += mass * best_win
        reveal_total += float(mass) * best_cost
    safe_total = safe_cost + min(reveal_cost, safe_cost)

    # Only revelation earns log(2) nats. Midpoint and trapezoid bounds on
    # integral_1^2 dx/x give 2/3 < log(2) < 3/4, so no float decides either sign.
    one_penalty = 2 * (safe_win - win)
    _check(one_penalty >= F(3, 4), "safe arm is not certified for one trial")
    two_penalty = 2 * (2 * safe_win - wins)
    _check(two_penalty <= F(2, 3), "revelation is not certified for two trials")
    one_gap = reveal_cost - safe_cost
    two_gap = safe_total - reveal_total
    _check(
        abs(one_gap - (float(one_penalty) - math.log(2))) < 1e-12
        and abs(two_gap - (math.log(2) - float(two_penalty))) < 1e-12,
        "Bellman costs disagree with wins and information",
    )
    return {
        "one_trial_first": "safe",
        "two_trial_first": "reveal",
        "one_trial_advantage": one_gap,
        "two_trial_advantage": two_gap,
        "two_trial_expected_wins": str(wins),
    }


if __name__ == "__main__":
    print(json.dumps(planning_reversal(), sort_keys=True))
