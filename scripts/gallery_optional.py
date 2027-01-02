# SPDX-FileCopyrightText: 2026 Active Inference Institute
# SPDX-License-Identifier: Apache-2.0
"""Measure fixed examples with separately installed Python tools, only on request."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any

from gnn_connector import admit, import_, ingest, roundtrip
from gnn_connector.cir.agents import agents_of
from gnn_connector.cir.builders import DiscreteModelSpec, build_discrete_model
from gnn_connector.cir.graph import CIRGraph, Origin
from gnn_connector.connectors.toolscript import script_bytes
from gnn_connector.core.hashing import canonical_json, content_hash, sha256_bytes
from gnn_connector.core.outcomes import Outcome
from gnn_connector.interfaces.api import step
from gnn_connector.registry.manifest import MANIFEST_DIR, load_manifest
from gnn_connector.runtime import tools

if TYPE_CHECKING:
    from .connector_gallery import Models

RECORD = "tests/fixtures/gallery/optional.json"
RECORD_PRODUCER = "2026.12.16"
SCRIPTS = {
    "spm.mdp": "spm_mat.py",
    "arviz.posterior": "arviz_read.py",
    "gymnasium.env": "gymnasium_env.py",
    "pettingzoo.env": "pettingzoo_env.py",
}
SESSIONS = {
    "gymnasium.env": (
        {"env": "FrozenLake-v1", "kwargs": {"is_slippery": False}, "seed": 17},
        {"action": 2},
    ),
    "pettingzoo.env": (
        {"env": "rps_v2", "kwargs": {"max_cycles": 2}, "seed": 17},
        {"actions": {"player_0": 0, "player_1": 1}},
    ),
}

# Build the tiny input in the NetCDF lease. Never open a user-supplied file or import
# an optional package in Connector. These are chosen probabilities, not MCMC output.
COIN_WRITER = b"""from netCDF4 import Dataset
with Dataset("coin.nc", "w", format="NETCDF4") as root:
    group = root.createGroup("posterior")
    for name, size in (("chain", 2), ("draw", 4), ("face", 2)):
        group.createDimension(name, size)
        group.createVariable(name, "i4", (name,))[:] = list(range(size))
    coin = group.createVariable("coin", "f8", ("chain", "draw", "face"))
    a, b = [0.5, 0.5], [0.75, 0.25]
    coin[:] = [[a, b, a, b], [b, a, b, a]]
"""


def coin() -> CIRGraph:
    """A hidden coin can stay put or turn over. Its reading is correct 7/8 of the time."""
    spec = DiscreteModelSpec(
        states=["heads", "tails"],
        observations=["read_heads", "read_tails"],
        actions=["stay", "turn"],
        a=[[0.875, 0.125], [0.125, 0.875]],
        b=[[[1.0, 0.0], [0.0, 1.0]], [[0.0, 1.0], [1.0, 0.0]]],
        c=[1.0, 0.0],
        d=[0.5, 0.5],
    )
    graph = build_discrete_model(spec, Origin("gallery"), metadata={"model_name": "Coin"})
    graph.metadata["model_parameters"]["num_timesteps"] = 2
    return graph


def _tool(name: str) -> dict[str, str]:
    manifest = load_manifest(MANIFEST_DIR / f"{name}.yaml")
    (requirement,) = manifest.tool_requirements
    spec = tools.get(requirement["name"])
    return {
        "name": spec.name,
        "distribution": str(spec.distribution),
        "version": requirement["min_version"],
        "script": SCRIPTS[name],
        "script_hash": sha256_bytes(script_bytes(SCRIPTS[name])),
    }


def _operations(name: str) -> list[str]:
    if name in SESSIONS:
        return ["import", "step", "step"]
    return ["export", "import"] if name == "spm.mdp" else ["ingest"]


def _verify_interpreter(name: str) -> dict[str, str]:
    """Use the same explicit bin/python for the leased identity probe and the operation."""
    tool = _tool(name)
    spec = tools.get(tool["name"])
    location = tools.locate(spec)
    path = Path(location.path) if location else None
    if (
        not location
        or location.origin != "env"
        or not path
        or not path.is_absolute()
        or not path.is_file()
        or path.parts[-2:] != ("bin", "python")
        or not (path.parent.parent / "pyvenv.cfg").is_file()
        or path.parent.parent.resolve() == Path(sys.prefix).resolve()
    ):
        raise ValueError(
            f"Tool unavailable. Set {spec.env_var} to a separate trusted venv/bin/python"
        )
    # Respect tighter operator limits before the first invocation of the interpreter.
    for operation in dict.fromkeys(_operations(name)):
        decision = admit(name, operation)
        if not decision.outcome.succeeded:
            raise ValueError(f"{name} {operation} {decision.outcome.value}: {decision.reasons}")
    found = tools.probe_identity(spec, location)
    if found.get("version") != tool["version"]:
        raise ValueError(f"{spec.env_var} requires {spec.distribution}=={tool['version']}")
    return {**tool, "version": found["version"]}


def _stage(name: str, result: dict[str, Any], models: Models) -> dict[str, Any]:
    """Keep measured outcomes, excluding local lease paths and timings."""
    tool = _tool(name)
    measured = result.get("tools", [])
    if not Outcome(result["outcome"]).succeeded:
        raise ValueError(f"{name} {result['operation']} returned {result['outcome']}")
    if (
        result["connector"] != name
        or len(measured) != 1
        or measured[0]["name"] != tools.get(tool["name"]).label
        or measured[0]["version"] != tool["version"]
        or measured[0]["origin"] != "env"
    ):
        raise ValueError(f"{name} {result['operation']} lacks the expected tool identity")
    stage = {key: result[key] for key in ("operation", "outcome", "artifacts")}
    if result["inputs"]:
        stage["input"] = result["inputs"]
    if "cir_graph_id" in result:
        stage["cir_graph_id"] = result["cir_graph_id"]
    if result["diagnostics"]:
        stage["diagnostics"] = [d["code"] for d in result["diagnostics"]]
    if loss := result.get("loss"):
        # Make the details readable from the record even without an installed tool.
        stage["loss"] = loss
        stage.update(models.loss(loss))
    return stage


def _mat(models: Models) -> dict[str, Any]:
    graph = coin()
    models.graph(graph)
    result = roundtrip("spm.mdp", graph)
    if not result.outcome.succeeded:
        raise ValueError(f"spm.mdp comparison returned {result.outcome.value}")
    emitted, restored = result.data["stages"]
    if (
        not emitted["data"]["loads_back"]
        or restored["data"]["format"] != "v5"
        or restored["data"]["horizon"] != 2
        or emitted["artifacts"] != models.artifacts(result)
    ):
        raise ValueError("spm.mdp did not reproduce the two-step MAT v5 model")
    models.reimport(result)
    return {
        "input_cir": graph.graph_id,
        "level": result.data["level_achieved"],
        "pass": result.data["pass"],
        "differences": result.data["differences"],
        "stages": [_stage("spm.mdp", item, models) for item in (emitted, restored)],
    }


def _posterior(models: Models, directory: Path) -> dict[str, Any]:
    run = tools.run(
        "arviz", ["-I", "coin.py"], inputs={"coin.py": COIN_WRITER}, outputs=["coin.nc"]
    )
    if not run.lease or not run.lease.ok or not run.files.get("coin.nc"):
        raise ValueError("arviz.posterior could not write the synthetic NetCDF input")
    path = directory / "coin.nc"
    path.write_bytes(run.files["coin.nc"])
    models.file(run.files["coin.nc"])
    graph = coin()
    before = graph.graph_id
    models.graph(graph)
    result = ingest("arviz.posterior", path, model=graph, params={"name_map": {"coin": "D"}})
    stage = _stage("arviz.posterior", result.to_dict(), models)
    models.artifacts(result)
    summary = json.loads(result.artifact("posterior_summary.json").data)
    variable = summary["variables"]["posterior/coin"]
    if (
        summary["graph_id"] != before
        or summary["source"] != {"name": path.name, "hash": sha256_bytes(run.files["coin.nc"])}
        or result.inputs != [summary["source"]]
        or (variable["chains"], variable["draws"], variable["shape"]) != (2, 4, [2])
        or graph.graph_id != before
        or result.cir is None
        or result.data["model_hash_before"] != before
        or result.data["model_hash_after"] != result.cir.graph_id
        or result.cir.node("d:D").get("values") != variable["mean"]
        or result.cir.node("d:dirichlet_D").get("values") != [7.578125, 4.546875]
    ):
        raise ValueError("arviz.posterior did not summarize the draws into a separate model")
    models.graph(result.cir)
    return {
        "input_cir": before,
        "writer_hash": sha256_bytes(COIN_WRITER),
        "matched": result.data["matched"],
        "mean": variable["mean"],
        "stages": [stage],
    }


def _environment(name: str, models: Models, directory: Path) -> dict[str, Any]:
    declaration, action = SESSIONS[name]
    path = directory / "session.json"
    path.write_bytes(canonical_json(declaration))
    models.file(path.read_bytes())
    loaded = import_(name, path)
    imported = _stage(name, loaded.to_dict(), models)
    if loaded.cir is None:
        raise ValueError(f"{name} import missing CIR")
    models.graph(loaded.cir)
    if name == "gymnasium.env":
        # B[next, previous, action] should predict the same move the simulator makes.
        imported["transition_probability"] = loaded.cir.node("d:B").get("values")[1][0][2]
    else:
        view = agents_of(loaded.cir)
        if view.moves != "simultaneous" or view.unowned_actions or view.unowned_observations:
            raise ValueError(f"{name} did not preserve simultaneous agent ownership")
        imported["controls"] = {agent.name: list(agent.actions) for agent in view.agents}
    stages = [imported]
    session = declaration
    for request in ({"reset": True}, action):
        result = step(name, session, request)
        stage = _stage(name, result.to_dict(), models)
        data = result.data
        key = "action" if name == "gymnasium.env" else "actions"
        history = [] if request.get("reset") else [request[key]]
        if (
            data["target"] != "simulation"
            or data["seed"] != declaration["seed"]
            or data["session"] != {**declaration, "actions": history}
            or data["t"] != len(history)
        ):
            raise ValueError(f"{name} step changed target or session")
        fields = (
            ("observation", "reward", "terminated", "truncated")
            if name == "gymnasium.env"
            else ("observations", "rewards", "terminations", "truncations", "done")
        )
        stages.append(
            {
                **stage,
                "request": request,
                "trajectory_hash": data["trajectory_hash"],
                **{key: data[key] for key in fields},
            }
        )
        session = data["session"]
    return {"declaration": declaration, "stages": stages}


def measure(selection: str, models: Models) -> dict[str, Any]:
    """Run only selected tools. Do not fill a missing case from a retained record."""
    if selection != "all" and selection not in SCRIPTS:
        raise ValueError("Unknown optional gallery case")
    cases = {}
    for name in SCRIPTS if selection == "all" else [selection]:
        tool = _verify_interpreter(name)
        with TemporaryDirectory() as tmp:
            if name == "spm.mdp":
                case = _mat(models)
            elif name == "arviz.posterior":
                case = _posterior(models, Path(tmp))
            else:
                case = _environment(name, models, Path(tmp))
        case["tool"] = tool
        check_case(name, case)
        cases[name] = case
    return cases


def _trajectory(name: str, case: dict[str, Any]) -> bool:
    declaration, request = SESSIONS[name]
    imported, reset, action = case["stages"]
    if name == "gymnasium.env":
        if imported["transition_probability"] != 1 or imported["loss_codes"] != [
            "LOSS-GYM-REWARD-PROXY",
            "LOSS-GYM-TIME-LIMIT",
        ]:
            return False
        initial = 0
        change = {"observation": 1, "reward": 0.0, "terminated": False, "truncated": False}
        start = {"observation": initial, "reward": None, "terminated": False, "truncated": False}
    else:
        if reset.get("done") is not False or action.get("done") is not False:
            return False
        if imported["outcome"] != "ok_with_warnings" or imported["loss_codes"] != [
            "LOSS-PZ-DYNAMICS",
            "LOSS-PZ-REWARD-PROXY",
            "LOSS-PZ-TIME-LIMIT",
        ]:
            return False
        if imported["controls"] != {p: [f"v:u_{p}"] for p in request["actions"]}:
            return False
        initial = {"player_0": 3, "player_1": 3}
        flags = {"player_0": False, "player_1": False}
        change = {
            "observations": {"player_0": 1, "player_1": 0},
            "rewards": {"player_0": -1, "player_1": 1},
            "terminations": flags,
            "truncations": flags,
        }
        start = {"observations": initial, "rewards": None, "terminations": {}, "truncations": {}}
    # The tool hashes the complete trajectory, including the normalized action.
    moved = {**request, **{key: action[key] for key in change}}
    return (
        case["declaration"] == declaration
        and imported["input"] == [{"name": "session.json", "hash": content_hash(declaration)}]
        and reset["request"] == {"reset": True}
        and action["request"] == request
        and start.items() <= reset.items()
        and change.items() <= action.items()
        and reset["trajectory_hash"] == content_hash({"initial": initial, "steps": []})
        and action["trajectory_hash"] == content_hash({"initial": initial, "steps": [moved]})
    )


def check_case(name: str, case: dict[str, Any]) -> None:
    """Apply the same checks to new and retained measurements. Never start a tool here."""
    stages = case["stages"]
    if case["tool"] != _tool(name) or [s["operation"] for s in stages] != _operations(name):
        raise ValueError(f"{name} tool or stages do not match the example")
    for stage in stages:
        operation = stage["operation"]
        if (
            not Outcome(stage["outcome"]).succeeded
            or any(
                (k in stage) != (operation != "step") for k in ("loss", "loss_report", "loss_codes")
            )
            or ("cir_graph_id" in stage) != (operation in ("import", "ingest"))
            or len(stage["artifacts"]) != int(operation in ("ingest", "export"))
        ):
            raise ValueError(f"{name} incomplete or unsuccessful {operation}")
        if operation != "step":
            loss = stage["loss"]
            if (
                loss["connector"] != name
                or loss["direction"] != operation
                or loss["sidecars"]
                or any(item["severity"] == "error" for item in loss["items"])
                or (
                    stage["outcome"] == "ok"
                    and any(item["severity"] == "warn" for item in loss["items"])
                )
                or content_hash(loss) != stage["loss_report"]
                or [item["code"] for item in loss["items"]] != stage["loss_codes"]
            ):
                raise ValueError(f"{name} inconsistent {operation} loss report")
        hashes = [stage[k] for k in ("loss_report", "cir_graph_id") if k in stage]
        hashes.extend(f["hash"] for f in stage.get("input", []) + stage["artifacts"])
        if not all(re.fullmatch("sha256:[0-9a-f]{64}", h) for h in hashes):
            raise ValueError(f"{name} invalid digest")
    if name == "spm.mdp":
        emitted, restored = stages
        (artifact,) = emitted["artifacts"]
        valid = (
            case["input_cir"] == coin().graph_id
            and case["pass"] is True
            and case["level"] == "L2"
            and case["differences"] == []
            and artifact["name"] == "model.mat"
            and restored["input"] == [{"name": "model.mat", "hash": artifact["hash"]}]
            and emitted["loss_codes"] == ["LOSS-SPM-METADATA"]
            and not restored["loss_codes"]
        )
    elif name == "arviz.posterior":
        (ingested,) = stages
        valid = (
            case["input_cir"] == coin().graph_id != ingested["cir_graph_id"]
            and case["writer_hash"] == sha256_bytes(COIN_WRITER)
            and case["matched"] == {"posterior/coin": "d:D"}
            and case["mean"] == [0.625, 0.375]
            and len(ingested["input"]) == 1
            and ingested["input"][0]["name"] == "coin.nc"
            and ingested["artifacts"][0]["name"] == "posterior_summary.json"
            and ingested["loss_codes"] == ["LOSS-ARVIZ-DRAWS"]
        )
    else:
        valid = _trajectory(name, case)
    if not valid:
        raise ValueError(f"{name} result differs from the fixed example")


def read_record(root: Path) -> dict[str, Any]:
    report = json.loads((root / RECORD).read_bytes())
    cases = report["cases"]
    if report["connector_version"] != RECORD_PRODUCER or cases.keys() != SCRIPTS.keys():
        raise ValueError("Optional gallery record has a different version or set of cases")
    for name, case in cases.items():
        check_case(name, case)
    return cases
