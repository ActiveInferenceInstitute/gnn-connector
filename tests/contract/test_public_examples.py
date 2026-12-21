# SPDX-FileCopyrightText: 2026 Active Inference Institute
# SPDX-License-Identifier: Apache-2.0
"""Public interoperability checks using the packaged implementations and fixtures."""

import inspect
import json
import re
import subprocess
from hashlib import sha256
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


def test_native_gallery_agrees_with_cli_and_mcp_summaries(monkeypatch, capsys):
    from scripts.connector_gallery import measure

    from gnn_connector.interfaces.cli import main
    from gnn_connector.interfaces.mcp_server import gc_roundtrip

    monkeypatch.setenv("GNN_CONNECTOR_GNN_PYTHON", "none")
    report = measure()
    assert measure() == report
    assert "reader" not in report and str(ROOT) not in json.dumps(report)
    assert set(report["roundtrips"]) == {
        "dot.graph",
        "graphml.graph",
        "sysml.v2.text",
        "bpmn.process",
    }
    for connector, case in report["roundtrips"].items():
        path = ROOT / case["fixture"]
        assert case["input"][0]["hash"] == "sha256:" + sha256(path.read_bytes()).hexdigest()
        assert [s["operation"] for s in case["stages"]] == ["import", "export", "import"]
        assert main(["roundtrip", connector, str(path)]) == 0
        for summary in (json.loads(capsys.readouterr().out), gc_roundtrip(connector, str(path))):
            data = summary["data"]
            assert "stages" not in data
            assert summary["outcome"] == case["outcome"] == "ok"
            assert data["pass"] and case["pass"]
            assert data["level_achieved"] == case["level"] == "L1"
            assert data["differences"] == case["differences"] == []
    process = report["roundtrips"]["bpmn.process"]["stages"]
    assert "LOSS-BPMN-GUARD-NOT-IN-GNN" in process[0]["loss_codes"]
    assert "LOSS-BPMN-PARALLEL-SERIALIZED" in process[0]["loss_codes"]
    assert process[1]["loss_codes"] == ["LOSS-LAYOUT"]
    vehicle = report["roundtrips"]["sysml.v2.text"]["stages"]
    assert {"LOSS-SC-EXECUTABLE", "LOSS-SYSML-CONSTRAINT"} <= set(vehicle[0]["loss_codes"])
    assert "LOSS-PROBABILITIES-DROPPED" in vehicle[1]["loss_codes"]
    for target in report["targets"].values():
        assert target["input"][0] in target["artifacts"]
    assert report["targets"]["eventb.machine"]["outcome"] == "ok"
    timed = report["targets"]["tapaal.net"]
    assert timed["outcome"] == "unavailable" and timed["structure_valid"]
    assert timed["structure"]["timed_arcs"] == 2
    with pytest.raises(ValueError, match="pinned reader"):
        measure(gnn=True)


def test_dot_controls_compare_directed_edges_separately_from_style(tmp_path, capsys):
    from gnn_connector.interfaces.cli import main
    from gnn_connector.interfaces.mcp_server import gc_roundtrip

    path = tmp_path / "sample.dot"
    for style in ("", "sensor [color=red]; "):
        path.write_text(f"digraph {{ {style}sensor -> estimate; }}\n")
        graph = import_("dot.graph", path).cir
        assert set(graph.nodes) == {"v:sensor", "v:estimate"}
        assert [(e.source, e.target) for e in graph.edges] == [("v:sensor", "v:estimate")]
        result = roundtrip("dot.graph", path)
        assert result.data["pass"] and result.data["level_achieved"] == "L1"
        items = result.data["stages"][0]["loss"]["items"]
        assert [i["code"] for i in items] == (["LOSS-DOT-ATTRIBUTES"] if style else [])
    path.write_text("digraph { sensor -> }\n")
    assert main(["roundtrip", "dot.graph", str(path)]) == 1
    for report in (json.loads(capsys.readouterr().out), gc_roundtrip("dot.graph", str(path))):
        assert report["outcome"] == "failed" and not report["artifacts"]
        assert report["diagnostics"][0]["code"] == "GC-DOT-001"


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


def _connector_run_args(tmp_path: Path) -> list[str]:
    model = tmp_path / "synthetic.dot"
    model.write_text("digraph { observation -> estimate; }\n", encoding="utf-8")
    return [
        "run",
        "--source",
        f"dot.graph={model}",
        "--connectors",
        "dot.graph",
        "--out-root",
        str(tmp_path / "connector-output"),
    ]


@pytest.mark.parametrize(
    ("identity", "message"),
    [([], "--gnn-run-id"), (["--gnn-run-id", "synthetic"], "gnn-env")],
)
def test_retained_run_option_fails_before_creating_outputs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    identity: list[str],
    message: str,
) -> None:
    from gnn_connector.interfaces.cli import main

    monkeypatch.chdir(ROOT)
    monkeypatch.setenv("GNN_CONNECTOR_GNN_PYTHON", "none")
    evidence = tmp_path / "evidence"
    evidence.mkdir()

    args = [*_connector_run_args(tmp_path), "--gnn-run-dir", str(evidence), *identity]
    assert main(args) != 0
    report = json.loads(capsys.readouterr().out)
    assert report["outcome"] == "failed"
    assert any(message in reason for reason in report["reasons"])
    assert not (tmp_path / "connector-output").exists()


def test_run_id_without_retained_evidence_still_labels_attestations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from gnn_connector.interfaces.cli import main
    from gnn_connector.pipeline.run import reproduce
    from gnn_connector.prov.attestation import AttestationLog, verify_attestation

    monkeypatch.setenv("GNN_CONNECTOR_GNN_PYTHON", "none")
    assert main([*_connector_run_args(tmp_path), "--gnn-run-id", "outer-run"]) == 0
    result = json.loads(capsys.readouterr().out)
    run_dir = Path(result["run_dir"])
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["gnn_run_id"] == "outer-run"
    assert "gnn_run_dir" not in summary and "gnn_run_hash" not in summary
    records = AttestationLog(run_dir / "09_attest/attestations.jsonl").records()
    assert records
    for record in records:
        assert record["run_id"] == "outer-run"
        assert "gnn_run" not in record
        assert verify_attestation(record) == []
    assert reproduce(run_dir)["reproduced"]


def _emit_core_evidence(python: str, evidence: Path, status: str = "SUCCESS") -> Path:
    path = evidence / "00_pipeline_summary/pipeline_execution_summary.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        "run_id": "synthetic-retained-run",
        "run_hash": "1" * 64,
        "run_hash_schema": "synthetic-v1",
        "overall_status": status,
        "steps": [{"script_name": "synthetic.py", "step_number": 3, "status": "SUCCESS"}],
    }
    path.write_text(json.dumps(summary), encoding="utf-8")
    result = evidence / "3_gnn_output/synthetic_result.json"
    result.parent.mkdir(exist_ok=True)
    result.write_text(json.dumps({"observations": [0, 1]}), encoding="utf-8")
    subprocess.run(
        [
            python,
            "-I",
            "-c",
            "from pathlib import Path; import sys; "
            "from gnn.pipeline.run_manifest import emit_run_manifests; "
            "emit_run_manifests(Path(sys.argv[1]))",
            str(evidence),
        ],
        check=True,
        timeout=30,
    )
    return path


@pytest.mark.gnn
def test_retained_core_run_attests_and_reproduces_public_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from gnn_connector.core.hashing import content_hash
    from gnn_connector.gnn_bridge.reader import gnn_identity, locate_interpreter
    from gnn_connector.interfaces.cli import main
    from gnn_connector.pipeline import run as pipeline
    from gnn_connector.prov.attestation import (
        AttestationLog,
        attestation_id,
        redact,
        verify_attestation,
    )

    monkeypatch.chdir(ROOT)
    pin = json.loads((ROOT / ".github/gnn-pin.json").read_text(encoding="utf-8"))
    reader = locate_interpreter(ROOT)
    if reader is None or (gnn_identity(reader.python) or {}).get("commit") != pin["commit"]:
        pytest.skip("requires the pinned GNN reader, provisioned by ./run.sh gnn-env")

    evidence = tmp_path / "synthetic-evidence"
    evidence_summary = _emit_core_evidence(reader.python, evidence)
    args = [
        "run",
        str(ROOT / "examples/models/two_armed_bandit.gnn.md"),
        "--connectors",
        "jsonld.cir",
        "--out-root",
        str(tmp_path / "connector-output"),
        "--gnn-run-dir",
        str(evidence),
        "--gnn-run-id",
    ]
    assert main([*args, "unrelated-run"]) != 0
    assert json.loads(capsys.readouterr().out)["outcome"] == "failed"
    assert not (tmp_path / "connector-output").exists()

    assert main([*args, "synthetic-retained-run"]) in (0, 2)
    result = json.loads(capsys.readouterr().out)
    assert result["steps"]["C9"]["outcome"] == "ok"
    connector_dir = Path(result["run_dir"])
    summary_path = connector_dir / "summary.json"
    summary_text = summary_path.read_text(encoding="utf-8")
    summary = json.loads(summary_text)
    log = AttestationLog(connector_dir / "09_attest/attestations.jsonl")
    records = log.records()
    assert records and log.verify() == []
    assert summary["gnn_run_dir"] == str(evidence.resolve())
    assert summary["gnn_run_hash"] == content_hash(records[0]["gnn_run"])

    index_bytes = (evidence / "v3_run_manifest/index.json").read_bytes()
    index = json.loads(index_bytes)
    for record in records:
        assert verify_attestation(record) == []
        receipt = record["gnn_run"]
        assert record["run_id"] == receipt["replay"]["run_id"] == "synthetic-retained-run"
        assert receipt["gnn"]["commit"] == pin["commit"]
        assert set(receipt["schemas"]) == {
            "run_summary_identity",
            "run_manifest_index",
            "run_replay",
        }
        assert receipt["summary_sha256"] == index["provenance"]["summary_sha256"]
        assert receipt["index_sha256"] == sha256(index_bytes).hexdigest()
        assert receipt["replay"]["evidence_mode"] == "summary"
        assert receipt["replay"]["trace_event_count"] == 1
        assert re.fullmatch(r"[0-9a-f]{64}", receipt["replay"]["trace_sha256"])
        assert evidence.name not in json.dumps(record)
        assert "--replay" not in json.dumps(record.get("leases", []))

    first = records[0]
    invalid_attestations = (
        {**first, "run_id": "different-attested-run"},
        {**first, "run_id": None},
        {key: value for key, value in first.items() if key != "run_id"},
    )
    for invalid in invalid_attestations:
        invalid["attestation_id"] = attestation_id(invalid)
        for candidate in (invalid, redact(invalid, ["inputs"])):
            problems = verify_attestation(candidate)
            assert any("run_id" in problem or "run ID" in problem for problem in problems)
    assert verify_attestation(redact(first, ["gnn_run"])) == []
    assert verify_attestation(redact(first, ["run_id"])) == []
    forged_parent = {
        **first,
        "run_id": {"redacted": True, "commitment": content_hash("different-attested-run")},
    }
    forged_parent["attestation_id"] = attestation_id(forged_parent)
    assert "GNN replay does not match the attested run_id" in verify_attestation(forged_parent)
    assert pipeline.reproduce(connector_dir)["reproduced"]

    def unexpected_work(_: object) -> None:
        pytest.fail("reproduction ran the Connector pipeline before checking retained evidence")

    monkeypatch.setattr(pipeline, "c0_preflight", unexpected_work)
    unbound = {
        key: value for key, value in summary.items() if key not in {"gnn_run_dir", "gnn_run_hash"}
    }
    summary_path.write_text(json.dumps(unbound), encoding="utf-8")
    try:
        report = pipeline.reproduce(connector_dir)
        assert not report["reproduced"]
        assert "evidence" in report["reason"] and "binding" in report["reason"]
    finally:
        summary_path.write_text(summary_text, encoding="utf-8")

    evidence_summary.write_text("{", encoding="utf-8")
    assert not pipeline.reproduce(connector_dir)["reproduced"]
    _emit_core_evidence(reader.python, evidence, "SUCCESS_WITH_WARNINGS")
    changed = pipeline.reproduce(connector_dir)
    assert not changed["reproduced"]
    assert "evidence changed" in changed["reason"]
    evidence_summary.unlink()
    assert not pipeline.reproduce(connector_dir)["reproduced"]
