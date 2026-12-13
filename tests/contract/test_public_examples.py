# SPDX-FileCopyrightText: 2026 Active Inference Institute
# SPDX-License-Identifier: Apache-2.0
"""Public interoperability checks using the packaged implementations and fixtures."""

import inspect
import json
from importlib.metadata import distribution
from pathlib import Path

import pytest

import gnn_connector
from gnn_connector import export, import_, roundtrip
from gnn_connector.interfaces import api
from gnn_connector.registry.manifest import MANIFEST_DIR, load_manifest

ROOT = Path(__file__).resolve().parents[2]


def test_manifest_catalog() -> None:
    catalog = (ROOT / "docs/connectors/README.md").read_text()
    entries = sorted(MANIFEST_DIR.glob("*.yaml"))
    assert entries
    for path in entries:
        manifest = load_manifest(path)
        assert manifest.id == path.stem
        assert f"[`{manifest.id}`](../../src/gnn_connector/data/manifests/{path.name})" in catalog


def test_dot_layout_loss_does_not_hide_structural_agreement() -> None:
    result = roundtrip("dot.graph", ROOT / "tests/corpus/tools/graphviz_appendix_e.dot")
    assert result.outcome.succeeded
    assert result.data["level_achieved"] == "L1"
    assert result.data["pass"] and not result.data["differences"]
    losses = result.data["stages"][0]["loss"]["items"]
    assert [loss["code"] for loss in losses] == ["LOSS-DOT-ATTRIBUTES"]


def test_graphml_preserves_structure_without_loss() -> None:
    result = roundtrip("graphml.graph", ROOT / "tests/corpus/tools/networkx_style_lab.graphml")
    assert result.outcome.succeeded
    assert result.data["pass"] and not result.data["differences"]
    assert all(not stage["loss"]["items"] for stage in result.data["stages"])


def test_bpmn_to_dot() -> None:
    model = import_("bpmn.process", ROOT / "examples/bpmn/order_to_cash.bpmn")
    assert model.outcome.succeeded and model.cir is not None
    graph = export("dot.graph", model.cir)
    assert graph.outcome.succeeded and graph.artifacts


def test_installed_connect_command(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Invoke the installed provider with the argument list sent by a GNN host."""
    commands = distribution("gnn-connector").entry_points
    (extension,) = commands.select(group="gnn.cli", name="connect")
    (standalone,) = commands.select(group="console_scripts", name="gnn-connector")
    assert extension.value == standalone.value
    connect = extension.load()

    assert connect(["list", "--family", "diagram"]) == 0
    diagrams = json.loads(capsys.readouterr().out)["connectors"]
    assert "dot.graph" in {item["id"] for item in diagrams}
    assert all(item["family"] == "diagram" for item in diagrams)

    source = tmp_path / "two nodes.dot"
    source.write_text("digraph { sensor -> estimate; }", encoding="utf-8")
    assert connect(["roundtrip", "dot.graph", str(source)]) == 0
    data = json.loads(capsys.readouterr().out)["data"]
    assert data["pass"] and data["level_achieved"] == "L1"

    assert connect(["describe", "unknown.connector"]) == 1
    assert json.loads(capsys.readouterr().out)["outcome"] == "failed"


def test_bandit_feedback_policy_agrees_with_all_outcome_histories() -> None:
    from fractions import Fraction as F
    from itertools import product

    from scripts.bandit_check import evaluate

    # Independent event tree. A left win or a right loss adds one to
    # log base four of the posterior odds. The other observations subtract one.
    expected = F()
    total = F()
    for context in (0, 1):
        for outcomes in product((0, 1), repeat=8):
            odds_exponent = 0
            probability = F(1, 2)
            for win in outcomes:
                arm = int(odds_exponent < 0)
                probability *= F(4, 5) if (context == arm) == bool(win) else F(1, 5)
                odds_exponent += 1 if (arm == 0) == bool(win) else -1
            expected += probability * sum(outcomes)
            total += probability
    assert total == 1
    result = evaluate(_symmetric_bandit())
    assert F(result["expected_wins"]) == expected == F(882139, 156250)
    assert result["belief_time_pairs"] == 36
    assert result["terminal_beliefs"] == 9
    assert result["information_nats"] == pytest.approx(0.6181512930515095, abs=1e-12)
    assert result["total_expected_free_energy"] == pytest.approx(7.351317222503533, abs=1e-12)


def _symmetric_bandit() -> dict:
    """A deterministic state update and complementary win probabilities."""
    return {
        "model_parameters": {"b_tensor_order": "next_state_previous_state_action"},
        "A_matrix": [
            [1, 0, 0, 1, 0, 0],
            [0, 0.2, 0.8, 0, 0.8, 0.2],
            [0, 0.8, 0.2, 0, 0.2, 0.8],
        ],
        "B_matrix": [
            [[int(i // 3 == j // 3 and i % 3 == u + 1) for u in range(2)] for j in range(6)]
            for i in range(6)
        ],
        "C_vector": [0, -1, 1],
        "D_vector": [0.5, 0, 0, 0.5, 0, 0],
        "num_timesteps": 8,
    }


def test_bandit_check_refuses_invalid_transfer_of_the_symmetry_argument() -> None:
    from fractions import Fraction as F

    from scripts.bandit_check import _step, evaluate

    # Breaking symmetry also changes the law of future beliefs.
    altered = _step(F(1, 2), (F(7, 10), F(1, 5)))
    other = _step(F(1, 2), (F(1, 5), F(4, 5)))
    assert altered[1] != other[1]
    assert altered[2] != pytest.approx(other[2])

    record = _symmetric_bandit()
    # Still a stochastic likelihood, but no longer complementary.
    record["A_matrix"][1][1], record["A_matrix"][2][1] = 0.3, 0.7
    with pytest.raises(ValueError, match="complementary"):
        evaluate(record)
    record = _symmetric_bandit()
    record["B_matrix"][1][0][0], record["B_matrix"][4][0][0] = 0, 1
    with pytest.raises(ValueError, match="wrong context"):
        evaluate(record)
    record = _symmetric_bandit()
    record["C_vector"] = [0, 1, -1]
    with pytest.raises(ValueError, match="preferences"):
        evaluate(record)


def test_api_reference_preserves_every_public_signature() -> None:
    """Check independent signature formatting, including keyword-only separators."""
    page = (ROOT / "docs/api.md").read_text(encoding="utf-8")
    for name in gnn_connector.__all__:
        if name.startswith("_"):
            continue
        heading = f"## `{name}`\n\n```python\n"
        assert page.count(heading) == 1
        signature = page.split(heading, 1)[1].split("\n```", 1)[0]
        unwrapped = signature.replace("(\n    ", "(").replace(",\n    ", ", ").replace(",\n)", ")")
        assert unwrapped == f"{name}{inspect.signature(getattr(api, name))}"
    assert api.describe("dot.graph").outcome.succeeded


def test_asymmetric_planning_against_every_two_trial_policy() -> None:
    """Sum history probabilities without the belief recursion or one-step score."""
    from fractions import Fraction as F
    from itertools import product
    from math import log

    from scripts.bandit_check import planning_reversal

    # Each policy names the first arm, then the arm after a loss and after a win.
    # R reveals the context and S pays with probability 7/8 in either context.
    def utility(policy: str) -> float:
        wins = F()
        information = 0.0
        mass = F()
        for first, second in product((0, 1), repeat=2):
            arms = (policy[0], policy[1 + first])
            joint = []
            for context in (0, 1):
                weight = F(1, 2)
                for arm, outcome in zip(arms, (first, second), strict=True):
                    rate = F(context) if arm == "R" else F(7, 8)
                    weight *= rate if outcome else 1 - rate
                joint.append(weight)
            mass += sum(joint)
            wins += (first + second) * sum(joint)
            # I(context, history) via the joint law. Ignore null histories.
            for weight in joint:
                if weight:
                    information += float(weight) * log(2 * weight / sum(joint))
        assert mass == 1
        return 2 * float(wins) + information

    values = {"".join(p): utility("".join(p)) for p in product("RS", repeat=3)}
    best = max(values.values())
    assert [p for p, value in values.items() if value == best] == ["RSR"]
    assert max(values[p] for p in values if p.startswith("S")) == values["SSS"] == 3.5
    result = planning_reversal()
    assert result["one_trial_first"] == "safe"
    assert result["two_trial_first"] == "reveal"
    assert result["one_trial_advantage"] == pytest.approx(0.75 - log(2), rel=0, abs=1e-12)
    assert result["two_trial_advantage"] == pytest.approx(best - values["SSS"], rel=0, abs=1e-12)
    assert result["two_trial_expected_wins"] == "23/16"


def test_revelation_threshold_matches_bellman_recursion() -> None:
    """Check the closed form against backward induction at all reachable beliefs."""
    from fractions import Fraction as F
    from math import exp, log

    from scripts.bandit_check import _step

    prior = F(1, 2)
    constant = log(1 + exp(-1) + exp(1)) + 1
    for numerator in range(17):
        rate = F(numerator, 16)
        arms = [(F(1), F(0)), (rate, rate)]
        costs = dict.fromkeys((F(0), prior, F(1)), 0.0)
        for horizon in range(1, 9):
            updated = {}
            for belief in costs:
                totals = []
                for arm in arms:
                    _, law, _, score = _step(belief, arm)
                    totals.append(score + sum(float(m) * costs[q] for q, m in law.items()))
                if belief == prior:
                    reveal = horizon + (horizon - 1) * rate + log(2)
                    safe = 2 * horizon * rate
                    assert (totals[0] < totals[1]) == (reveal > safe)
                    expected = horizon * constant - max(reveal, safe)
                    assert min(totals) == pytest.approx(expected, rel=0, abs=1e-12)
                updated[belief] = min(totals)
            costs = updated
