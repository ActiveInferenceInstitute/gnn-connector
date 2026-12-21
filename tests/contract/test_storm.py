# SPDX-FileCopyrightText: 2026 Active Inference Institute
# SPDX-License-Identifier: Apache-2.0
"""Closed-form controls for Storm and failures that must not produce evidence."""

import argparse
import json
import os
from dataclasses import replace
from fractions import Fraction
from hashlib import sha256
from pathlib import Path

import pytest
from scripts import check_storm

from gnn_connector import export, validate_target
from gnn_connector.cir.annotations import validate_annotations
from gnn_connector.cir.builders import DiscreteModelSpec, build_discrete_model
from gnn_connector.cir.graph import Origin
from gnn_connector.connectors.prism.output import parse_results
from gnn_connector.connectors.storm.output import StormOutputError, parse_output
from gnn_connector.core.hashing import file_hash
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.results import Artifact
from gnn_connector.interfaces import api
from gnn_connector.runtime import tools
from gnn_connector.runtime.lease import LeaseRecord

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
MODELS = [("dtmc", "factored", False), ("mdp", "factored", False), ("mdp", "flat", True)]
CAPTURES = {
    "storm": "1d004d437d634ddac6de427fd54a306d169ff1a6b25840cb3e06a72a0733e6fc",
    "storm_pomdp": "ed12951c31eaefbfc18d9f26a31966039450e331b9c2554b1f9054d5e53f11f3",
}


def retained(name, root=FIXTURES):
    path = root / name / "runs.json"
    store = tools.RunStore.load(path, name)
    assert store.extra == check_storm.BOTTLE.evidence(name), "Storm capture provenance changed"
    assert store.identity == {
        "exit_code": 0,
        "stdout": f"{check_storm.BANNERS[name]} {check_storm.VERSION}\n",
        "stderr": "",
    }, "Storm capture identity changed"
    assert file_hash(path) == "sha256:" + CAPTURES[name], "Storm capture content changed"
    return store


def trial(*, controlled=True, mixed=False):
    """Retry can return to ready. A direct attempt always terminates."""

    def row(direct, retry):
        return [direct, retry] if controlled else [retry]

    spec = DiscreteModelSpec(
        states=["ready", "win", "loss"],
        actions=["direct", "retry"] if controlled else ["retry"],
        controllable=controlled,
        factor="stage",
        action="attempt",
        observation="signal",
        b=[
            [row(0, 0.5), row(0, 0), row(0, 0)],
            [row(0.5, 0.375), row(1, 1), row(0, 0)],
            [row(0.5, 0.125), row(0, 0), row(1, 1)],
        ],
        d=[0.5, 0, 0.5] if mixed else [1, 0, 0],
        # Ready and loss are indistinguishable to a POMDP policy.
        observations=["other", "success"],
        a=[[1, 0, 1], [0, 1, 0]],
        c=[0, 1],
    )
    graph = build_discrete_model(spec, Origin("storm.check"))
    graph.metadata["model_parameters"]["num_timesteps"] = 2
    return graph


def require_engine(name):
    spec = tools.get(name)
    if os.getenv(spec.env_var, "").lower() in tools.DISABLED:
        pytest.skip(f"set {spec.env_var} for the live Storm controls")
    assert tools.locate(spec) is not None, f"cannot run {spec.env_var}"


def switched_trial():
    """Add an independent switch with a second preferred observation and action."""
    switch = DiscreteModelSpec(
        states=["off", "on"],
        actions=["hold", "set"],
        factor="toggle",
        action="flip",
        observation="flag",
        b=[[[1, 0], [0, 0]], [[0, 1], [1, 1]]],
        d=[1, 0],
        observations=["no", "yes"],
        a=[[1, 0], [0, 1]],
        c=[0, 1],
        names={x: x + "2" for x in "ABCD"},
    )
    return build_discrete_model(switch, Origin("storm.check"), graph=trial())


def checked_export(graph, **params):
    """Check the actual export and loss path even when only the leases are replayed."""
    result = export("storm.check", graph, params=params)
    assert result.outcome.succeeded, result.to_dict()
    target = "jani.model" if params.pop("format", "prism") == "jani" else "prism.export"
    plain = export(target, graph, params=params)
    assert plain.outcome.succeeded
    assert result.artifacts == plain.artifacts
    assert result.loss.connector == "storm.check"
    assert result.loss.claimed_level.value == result.loss.resolved_level().value == "L0"
    assert result.loss.items == plain.loss.items and result.loss.sidecars == plain.loss.sidecars
    return result


@pytest.mark.storm
@pytest.mark.live
@pytest.mark.parametrize("fmt", ["prism", "jani"])
@pytest.mark.parametrize("kind,layout,mixed", MODELS)
def test_live_storm_reachability_and_policy(fmt, kind, layout, mixed):
    require_engine("storm")
    reachability_and_policy(fmt, kind, layout, mixed)


def reachability_and_policy(fmt, kind, layout, mixed):
    controlled = kind == "mdp"
    graph = trial(controlled=controlled, mixed=mixed)
    result = checked_export(graph, format=fmt, model_type=kind, layout=layout)
    assert result.tools[0]["version"]
    data = result.data["storm"]
    # v = 3/8 + v/2. On the last step, direct beats retry when available.
    # Cumulative reward over two steps only counts a win on step one.
    win, repeat = Fraction(3, 8), Fraction(1, 2)
    last = Fraction(1, 2) if controlled else win
    expected = [win / (1 - repeat), win + repeat * last]
    if fmt == "prism":
        expected.append(last)
    values = [float(x / (2 if mixed else 1)) for x in expected]
    assert [r["value"] for r in data["results"]] == pytest.approx(values)
    assert result.cir.graph_id == graph.graph_id and graph.annotations is None
    assert result.cir.annotations == data["annotations"]
    assert not validate_annotations(graph, result.cir.annotations)
    items = data["annotations"]["annotations"]
    assert all(item["source"]["artifact_hash"] == result.artifacts[0].hash for item in items)
    points = [item["entries"][0] for item in items if item["kind"] == "value"]
    assert [p["value"] for p in points] == pytest.approx(values)
    if mixed:
        assert points[0]["belief"] == [{"node": "v:stage", "probabilities": [0.5, 0, 0.5]}]
    else:
        assert points[0]["state"] == [{"node": "v:stage", "value": 0}]
    strategies = [item for item in items if item["kind"] == "strategy"]
    if not controlled:
        assert not strategies
        return
    (policy,) = strategies
    assert policy["property"] == items[0]["property"]
    assert len(policy["entries"]) == 3
    (ready,) = [e for e in policy["entries"] if e["state"] == [{"node": "v:stage", "value": 0}]]
    assert ready["actions"] == [{"action": [{"node": "v:attempt", "value": 1}], "probability": 1.0}]
    assert data["leases"]["scheduler0"]["exit_code"] == 0


@pytest.mark.storm
@pytest.mark.live
def test_live_storm_belief_exploration():
    require_engine("storm")
    require_engine("storm_pomdp")
    belief_exploration()


def belief_exploration():
    result = checked_export(trial(), model_type="pomdp")
    assert result.tools[0]["name"] == "storm-pomdp" and result.tools[0]["version"]
    (checked,) = result.data["storm"]["results"]
    # Always retry attains 3/4 even without knowing whether retry is still possible.
    # Full observation cannot improve this value.
    low, high = checked.get("bounds", [checked["value"]] * 2)
    assert 0 <= low <= 0.75 <= high <= 1
    assert checked["value"] == pytest.approx((low + high) / 2)
    (point,) = result.cir.annotations["annotations"]
    assert point["entries"][0]["value"] == checked["value"]
    assert point["source"]["version"] == result.tools[0]["version"]
    return checked


@pytest.mark.storm
@pytest.mark.live
@pytest.mark.parametrize("fmt", ["prism", "jani"])
def test_live_storm_multi_factor_actions(fmt):
    require_engine("storm")
    multi_factor_actions(fmt)


def multi_factor_actions(fmt):
    graph = switched_trial()
    result = checked_export(graph, format=fmt)
    assert not validate_annotations(graph, result.cir.annotations)
    policies = [a for a in result.cir.annotations["annotations"] if a["kind"] == "strategy"]
    # The other action is immaterial to each of the two independent goals.
    assert len(policies) == 2
    for policy, node in zip(policies, ["v:attempt", "v:flip"], strict=True):
        assert len(policy["entries"]) == 6
        (initial,) = [e for e in policy["entries"] if all(s["value"] == 0 for s in e["state"])]
        assert {s["node"] for s in initial["state"]} == {"v:stage", "v:toggle"}
        (choice,) = initial["actions"]
        assert {a["node"] for a in choice["action"]} == {"v:attempt", "v:flip"}
        assert {"node": node, "value": 1} in choice["action"]


@pytest.mark.storm
@pytest.mark.live
def test_live_storm_checks_both_belief_properties():
    require_engine("storm")
    require_engine("storm_pomdp")
    both_belief_properties()


def both_belief_properties():
    result = checked_export(switched_trial(), model_type="pomdp")
    data = result.data["storm"]
    assert len(data["leases"]) == 2
    first, second = data["results"]
    low, high = first.get("bounds", [first["value"]] * 2)
    assert low <= 0.75 <= high
    assert second["value"] == pytest.approx(1)
    assert len(result.cir.annotations["annotations"]) == 2


@pytest.mark.storm
@pytest.mark.prism
@pytest.mark.live
@pytest.mark.parametrize("kind", ["dtmc", "mdp", "pomdp"])
def test_live_storm_agrees_with_prism_on_the_same_bytes(kind):
    require_engine("storm")
    require_engine("prism")
    if kind == "pomdp":
        require_engine("storm_pomdp")
    graph = trial(controlled=kind != "dtmc")
    storm = export("storm.check", graph, params={"model_type": kind})
    assert storm.outcome.succeeded, storm.to_dict()
    model = storm.artifact("model.prism")
    prism = validate_target("prism.export", model)
    assert prism.outcome is Outcome.OK, prism.to_dict()
    comparison = prism.data["comparison"]
    assert comparison["equal"] and comparison["exact"] and comparison["states"] == 3
    assert comparison["rows"] == (3 if kind == "dtmc" else 6)
    # PRISM's exact engine builds the transition matrix. Use its numerical
    # solver for bounded and reward properties, which that engine cannot check.
    run = tools.run(
        "prism",
        ["model.prism", "model.props", "-epsilon", "1e-10"],
        inputs={model.name: model.data, "model.props": storm.artifact("model.props").data},
    )
    assert run.lease.ok and not run.lease.truncated
    answers, errors = parse_results(run.stdout)
    assert not errors and len(answers) == (1 if kind == "pomdp" else 3)
    for reported, reference in zip(storm.data["storm"]["results"], answers, strict=True):
        assert not reference.error and reference.value is not None
        if kind == "pomdp":
            # Compare enclosures, since the midpoint is not a solved probability.
            low, high = reported.get("bounds", [reported["value"]] * 2)
            assert reference.bounds[0] <= 0.75 <= reference.bounds[1]
            assert low <= 0.75 <= high
        else:
            assert reported["value"] == pytest.approx(reference.value, abs=1e-8)


@pytest.mark.storm
@pytest.mark.live
def test_live_storm_rejects_a_broken_model():
    require_engine("storm")
    broken_model()


def broken_model():
    model = export("prism.export", trial()).artifacts[0]
    bad = Artifact(model.name, model.media_type, model.data + b"\nmodule unfinished\n")
    checked = validate_target("storm.check", bad)
    assert checked.outcome is Outcome.FAILED
    assert checked.data["leases"]["check"]["exit_code"] != 0
    assert "annotations" not in checked.data


def exercise():
    """Run the same eleven analytical and failure controls with live or recorded leases."""
    for fmt in ("prism", "jani"):
        for kind, layout, mixed in MODELS:
            reachability_and_policy(fmt, kind, layout, mixed)
        multi_factor_actions(fmt)
    checked = belief_exploration()
    assert checked["bounds"] == [0.7421875, 0.75] and checked["value"] == 0.74609375
    both_belief_properties()
    broken_model()


def check_request(call):
    assert call.stdin is None
    if call.purpose == "identity":
        assert call.argv[1:] == ("--version",) and call.template == ("{identity}",)
        assert not call.inputs and not call.outputs
        return
    assert call.purpose == "run"
    actual = tuple((n, file_hash(call.cwd / n)) for n, _ in call.inputs)
    assert call.inputs == actual, "Storm request input bytes changed"
    assert call.outputs in ((), ("scheduler.json",))
    names = {f"{{input{i}}}": n for i, (n, _) in enumerate(call.inputs)}
    names.update({f"{{output{i}}}": n for i, n in enumerate(call.outputs)})
    assert call.template[0] == "{tool}"
    concrete = tuple(names.get(arg, arg) for arg in call.template[1:])
    assert call.argv[1:] == concrete, "Storm request arguments changed"


def measured_stdout(lease):
    """Retain property and result lines verbatim, omitting paths, times and build logs."""
    raw = lease.stdout.decode()
    if lease.exit_code:
        # The deliberately broken model needs only the error token and exit status.
        (error,) = [line for line in raw.splitlines() if line.startswith("ERROR ")]
        assert lease.exit_code == 1 and "WrongFormatException" in error
        return error.split()[0].encode()
    prefixes = ("Model checking property ", "Analyzing property ", "Result", "Exporting scheduler")
    kept = "".join(line for line in raw.splitlines(keepends=True) if line.startswith(prefixes))
    assert kept and parse_output(kept) == parse_output(raw)
    return kept.encode()


def capture(library_path=None):
    stores = {}

    def record(release, call, lease):
        check_request(call)
        assert not lease.stderr
        if call.purpose == "identity":
            store = tools.RunStore(call.tool, extra=release.evidence(call.tool))
            store.identity = {
                "exit_code": lease.exit_code,
                "stdout": lease.stdout.decode().splitlines(keepends=True)[0],
                "stderr": "",
            }
            stores[call.tool] = store
            return
        files = {name: (call.cwd / name).read_bytes() for name in call.outputs}
        cleaned = replace(lease, stdout=measured_stdout(lease))
        run = tools.CapturedRun.capture(call, cleaned, files)
        store = stores[call.tool]
        assert store.find(call) is None and not run.binary_files
        store.add(run)

    with check_storm.qualified(library_path=library_path, observe=record):
        exercise()
    return stores


@pytest.fixture
def replay(monkeypatch):
    """Replace only location and the lease boundary. No fallback to installed programs."""
    stores = {name: retained(name) for name in CAPTURES}
    seen = set()

    def locate(spec, project_root=None):
        name = tools.get(spec).name
        return tools.Location(name, "replay") if name in stores else None

    def serve(call):
        store = stores[call.tool]
        assert call.argv[0] == store.tool
        check_request(call)
        if call.purpose == "run":
            run = store.find(call)
            assert run and run.inputs == call.inputs, f"Storm request not recorded: {call.key()}"
            assert call.outputs == tuple(run.files), "Storm request outputs changed"
            assert not run.binary_files
        key = call.tool, call.key()
        assert key not in seen
        seen.add(key)
        lease = store.serve(call)
        assert lease is not None
        return lease

    tools.clear_caches()
    monkeypatch.setattr(tools, "locate", locate)
    monkeypatch.setattr(tools, "execute", serve)
    try:
        yield stores, seen
    finally:
        tools.clear_caches()


def test_storm_replays_every_engine_call_and_identity(replay):
    stores, seen = replay
    exercise()
    expected = {(name, run.key()) for name, store in stores.items() for run in store.runs}
    expected.update((name, tools.run_key(("{identity}",), [], None)) for name in stores)
    assert seen == expected
    assert len(stores["storm"].runs) == 17 and len(stores["storm_pomdp"].runs) == 3
    assert sum(bool(run.files) for run in stores["storm"].runs) == 8


@pytest.mark.parametrize("change", ["executable", "version", "scheduler"])
def test_storm_rejects_changed_capture(tmp_path, change):
    store = retained("storm")
    if change == "executable":
        store.extra["executable_sha256"] = check_storm.BOTTLE.digests["storm_pomdp"]
    elif change == "version":
        store.identity["stdout"] = "Storm 2.0.1\n"
    else:
        run = next(r for r in store.runs if r.files)
        run.files["scheduler.json"] = "[]"
    store.write(tmp_path / "storm" / "runs.json")
    with pytest.raises(AssertionError, match="Storm capture"):
        retained("storm", tmp_path)


@pytest.mark.parametrize("change", ["bytes", "query", "name", "argv", "tool", "outputs"])
def test_storm_replay_rejects_an_unrecorded_request(replay, monkeypatch, change):
    serve = tools.execute

    def changed(call):
        if call.purpose == "identity":
            return serve(call)
        (model, digest), props = call.inputs
        if change == "bytes":
            (call.cwd / model).write_bytes(b"changed")
        elif change == "query":
            path = call.cwd / props[0]
            path.write_bytes(path.read_bytes() + b"\n")
            call = replace(call, inputs=((model, digest), (props[0], file_hash(path))))
        elif change == "name":
            (call.cwd / model).rename(call.cwd / "other.prism")
            args = tuple("other.prism" if arg == model else arg for arg in call.argv)
            call = replace(call, inputs=(("other.prism", digest), props), argv=args)
        elif change == "argv":
            call = replace(call, argv=(*call.argv, "--exact"))
        elif change == "tool":
            call = replace(call, tool="storm_pomdp", argv=("storm_pomdp", *call.argv[1:]))
        else:
            call = replace(call, outputs=("scheduler.json",))
        return serve(call)

    monkeypatch.setattr(tools, "execute", changed)
    model = export("prism.export", trial()).artifact("model.prism")
    with pytest.raises(AssertionError, match="Storm request"):
        api.get("storm.check").validate_target(model)


@pytest.fixture(params=["BOTTLE", "DEBIAN"])
def programs(request, tmp_path, monkeypatch):
    """Test-only identities. These files are never executed."""
    release = getattr(check_storm, request.param)
    system, machine = release.host.split("-")
    monkeypatch.setattr(check_storm.platform, "system", lambda: system)
    monkeypatch.setattr(check_storm.platform, "machine", lambda: machine)
    assert check_storm.host_release() is release
    paths, digests = {}, {}
    for name, banner in check_storm.BANNERS.items():
        path = tmp_path / name
        path.write_text(f"{banner} 2.0.0\n")
        path.chmod(0o700)
        monkeypatch.setenv(tools.get(name).env_var, str(path))
        paths[name] = path
        digests[name] = file_hash(path).removeprefix("sha256:")
    monkeypatch.setattr(check_storm, request.param, replace(release, digests=digests))
    return paths


@pytest.mark.parametrize("name", ["storm", "storm_pomdp"])
def test_storm_checks_both_executables_before_starting(programs, monkeypatch, name):
    monkeypatch.setattr(tools, "execute", lambda call: pytest.fail("unexpected execution"))
    with programs[name].open("ab") as stream:
        stream.write(b"same version, different bytes")
    with pytest.raises(ValueError, match=f"{name}: executable SHA-256"), check_storm.qualified():
        pytest.fail("credited a different executable")


@pytest.mark.parametrize("name", ["storm", "storm_pomdp"])
@pytest.mark.parametrize(
    "change", ["failed", "wrong-version", "wrong-engine", "truncated", "replaced"]
)
def test_storm_bad_identity_never_qualifies_a_run(programs, monkeypatch, name, change):
    def probe(call):
        assert call.purpose == "identity"
        stdout = programs[call.tool].read_bytes()
        lease = LeaseRecord(list(call.argv), call.argv[0], 0, 1, 0, 0, False, stdout=stdout)
        if call.tool == name:
            if change == "failed":
                lease.exit_code = 1
            elif change == "wrong-version":
                lease.stdout = stdout.replace(b"2.0.0", b"2.0.1")
            elif change == "wrong-engine":
                other = "storm" if name == "storm_pomdp" else "storm_pomdp"
                lease.stdout = programs[other].read_bytes()
            elif change == "truncated":
                lease.truncated = True
            else:
                programs[call.tool].write_bytes(b"changed")
        return lease

    monkeypatch.setattr(tools, "execute", probe)
    with pytest.raises(ValueError, match=f"{name}:"), check_storm.qualified():
        pytest.fail("credited a bad probe")


@pytest.mark.parametrize("pomdp", [False, True])
def test_storm_requires_fresh_identity_before_model_checks(programs, monkeypatch, pomdp):
    probes = []

    def probe(call):
        assert call.purpose == "identity" and call.argv[1:] == ("--version",)
        probes.append(call.tool)
        stdout = programs[call.tool].read_bytes()
        return LeaseRecord(list(call.argv), call.argv[0], 0, 1, 0, 0, False, stdout=stdout)

    monkeypatch.setattr(tools, "execute", probe)
    if not pomdp:
        monkeypatch.setenv("GNN_CONNECTOR_STORM_POMDP", "off")
    with check_storm.qualified(include_pomdp=pomdp):
        assert probes == (["storm", "storm_pomdp"] if pomdp else ["storm"])
        # An in-place change can preserve both size and modification time.
        path = programs[probes[-1]]
        before = path.stat()
        path.write_bytes(path.read_bytes().replace(b"2.0.0", b"2.0.1"))
        os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
        with pytest.raises(ValueError, match="executable SHA-256"):
            tools.run(probes[-1], ["--prism", "model.prism"], inputs={"model.prism": b"test"})


@pytest.mark.parametrize("connector", ["jani.model", "prism.export"])
def test_storm_without_properties_cannot_claim_a_check(monkeypatch, connector):
    monkeypatch.setattr(tools, "run", lambda *a, **kw: pytest.fail("no check to run"))
    graph = build_discrete_model(
        DiscreteModelSpec(states=["a", "b"], b=[[[1], [0]], [[0], [1]]], d=[1, 0]),
        Origin("storm.check"),
    )
    model = export(connector, graph).artifacts[0]
    checked = api.get("storm.check").validate_target(model)
    assert checked.outcome is Outcome.UNSUPPORTED
    assert "annotations" not in checked.data


def test_storm_public_trial_replays_without_an_engine_or_reader(monkeypatch):
    """Bind synthetic closed-form answers to the exact DTMC and queries sent to Storm."""
    digests = {
        "model.prism": "ca05f7d5c2f13a88b578b4cd90fd1806f8d5bcbd5fcdb7d0c571d471f9c60156",
        "model.props": "f48beab1210c002ddb39d7edc6287bddd9700d088f4c9e7d1b11e18944324621",
    }

    def replay(tool, args, *, inputs):
        assert tool == "storm" and args == ["--prism", "model.prism", "--prop", "model.props"]
        assert {name: sha256(data).hexdigest() for name, data in inputs.items()} == digests
        output = b"Result: 3/4\nResult: 9/16\nResult: 3/8\n"
        lease = LeaseRecord([tool], None, 0, 0, None, None, False, stdout=output)
        return tools.ToolRun(tool, tuple(args), None, lease)

    monkeypatch.setattr(tools, "run", replay)
    graph = trial(controlled=False)
    model = export("prism.export", graph, params={"model_type": "dtmc"}).artifact("model.prism")
    result = api.get("storm.check").validate_target(model)
    assert result.outcome is Outcome.OK and not result.tools
    assert [item["value"] for item in result.data["results"]] == [0.75, 0.5625, 0.375]
    entries = result.data["annotations"]["annotations"]
    assert len(entries) == 3
    assert all(item["source"]["artifact_hash"] == model.hash for item in entries)
    assert not validate_annotations(graph, result.data["annotations"])


def test_missing_engine_and_disabled_belief_engine(monkeypatch):
    monkeypatch.setenv("GNN_CONNECTOR_STORM", "none")
    monkeypatch.setenv("GNN_CONNECTOR_STORM_POMDP", "off")
    monkeypatch.setattr(tools, "execute", lambda call: pytest.fail("disabled engine ran"))
    assert export("storm.check", trial()).outcome is Outcome.UNAVAILABLE
    model = export("prism.export", trial(), params={"model_type": "pomdp"}).artifacts[0]
    assert api.get("storm.check").validate_target(model).outcome is Outcome.UNAVAILABLE


def test_failure_of_second_belief_property_discards_partial_results(monkeypatch):
    attempted = []

    def run(tool, args, **kwargs):
        attempted.append(kwargs["inputs"]["model.props"])
        lease = LeaseRecord(
            [tool],
            None,
            0 if len(attempted) == 1 else 1,
            0,
            None,
            None,
            False,
            stdout=b"Result: 0.75",
        )
        return tools.ToolRun(tool, tuple(args), None, lease)

    monkeypatch.setattr(tools, "run", run)
    model = export("prism.export", switched_trial(), params={"model_type": "pomdp"}).artifacts[0]
    result = api.get("storm.check").validate_target(model)
    assert len(set(attempted)) == 2
    assert result.outcome is Outcome.FAILED
    assert "annotations" not in result.data and "results" not in result.data


@pytest.mark.parametrize(
    "output",
    [
        "Result: 0.75. Solution bounds: [0.2, 0.5]",
        "Result: [1/2, 3/4] (width=-1)",
        "Result: [1/2, 3/4] (approx. missing)",
        'Model checking property "1": Pmax ...\nResult: 1\nModel checking property "2": Pmax ...',
        'Model checking property "1": Pmax ...\nModel checking property "2": Pmax ...\nResult: 1',
    ],
)
def test_unfinished_or_inconsistent_output_is_rejected(output):
    with pytest.raises(StormOutputError):
        parse_output(output)


@pytest.mark.parametrize(
    "stdout,status,truncated",
    [
        ("Result: 0.75\nResult: 0.625\nResult: 0.5", 1, False),
        ("Result: 0.75\nResult: 0.625\nResult: 0.5", 0, True),
        ("Result: 0.75\nResult: 1.1\nResult: 0.5", 0, False),
        ("Result: 0.75\nResult: [0.5, 0.75] invalid\nResult: 0.5", 0, False),
        (
            'Model checking property "2": Pmax ...\nResult: 0.75\nResult: 0.625\nResult: 0.5',
            0,
            False,
        ),
    ],
)
def test_failed_or_ambiguous_checks_do_not_annotate(monkeypatch, stdout, status, truncated):
    lease = LeaseRecord(
        ["storm"], None, status, 0, None, None, False, stdout=stdout.encode(), truncated=truncated
    )
    monkeypatch.setattr(tools, "run", lambda *a, **kw: tools.ToolRun("storm", (), None, lease))
    model = export("prism.export", trial()).artifacts[0]
    result = api.get("storm.check").validate_target(model)
    assert result.outcome is Outcome.FAILED
    assert "annotations" not in result.data


@pytest.mark.parametrize(
    "reason", ["empty", "duplicate", "unlabelled", "memory", "inconsistent", "repeated-action"]
)
def test_unusable_scheduler_never_supplies_a_strategy(monkeypatch, reason):
    entry = {"s": {"stage": 0}, "c": [{"labels": ["attempt_retry"]}]}
    entries = [entry]
    if reason == "empty":
        entries.clear()
    elif reason == "duplicate":
        entries.append(entry)
    elif reason == "unlabelled":
        entry["c"] = [{"labels": []}]
    elif reason == "memory":
        entry["m"] = 1
    elif reason == "repeated-action":
        entry["c"] = [{"labels": ["attempt_retry"], "prob": 0.5}] * 2

    def run(tool, args, **kwargs):
        scheduler = "--exportscheduler" in args
        output = b"Result: 0.75\nResult: 0.625\nResult: 0.5"
        if scheduler:
            output = b"Result: 0.25" if reason == "inconsistent" else b"Result: 0.75"
        lease = LeaseRecord([tool], None, 0, 0, None, None, False, stdout=output)
        files = {"scheduler.json": json.dumps(entries).encode()} if scheduler else {}
        return tools.ToolRun(tool, tuple(args), None, lease, files)

    monkeypatch.setattr(tools, "run", run)
    model = export("prism.export", trial()).artifacts[0]
    result = api.get("storm.check").validate_target(model)
    assert result.outcome is Outcome.OK_WITH_WARNINGS
    assert [a["kind"] for a in result.data["annotations"]["annotations"]] == ["value"] * 3
    assert [d.code for d in result.diagnostics] == ["GC-STORM-005"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Qualify both Storm programs and replay controls.")
    parser.add_argument("--library-path", help="explicit library directories for the raw bottle")
    parser.add_argument("--output", type=Path, help="save fresh measurements in a new directory")
    args = parser.parse_args()
    if not __debug__:
        parser.error("run with Python assertions enabled")
    fresh = capture(args.library_path)
    if args.output:
        args.output.mkdir(mode=0o700)
    for name, store in fresh.items():
        if args.output:
            store.write(args.output / name / "runs.json")
        else:
            reference = retained(name)
            assert store.runs and store.to_dict()["runs"] == reference.to_dict()["runs"]
            assert store.identity == reference.identity
        print(name, store.extra["executable_sha256"], len(store.runs), "calls")
