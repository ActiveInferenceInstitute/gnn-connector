"""``gnn-connector`` command line (SPEC 14.1).

Every command prints one JSON result on stdout and exits with the GNN
convention: 0 success, 1 error (failed or refused), 2 success with warnings or
skipped (unsupported, unavailable).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from gnn_connector import __version__
from gnn_connector.cir.tensorstore import (
    DEFAULT_MIN_ELEMENTS,
    TensorStore,
    default_store_path,
    externalize,
)
from gnn_connector.core.config import load_config
from gnn_connector.core.diagnostics import error
from gnn_connector.core.fidelity import Level
from gnn_connector.core.hashing import pretty_json
from gnn_connector.core.loss import LossItem, LossReport, Sidecar
from gnn_connector.core.outcomes import Outcome, exit_code
from gnn_connector.core.results import Artifact, OperationResult
from gnn_connector.core.sources import (
    DEFAULT_MAX_BYTES,
    max_bytes_from_config,
    read_bounded_bytes,
)
from gnn_connector.interfaces import api
from gnn_connector.registry.options import OptionsSpec


def _emit(payload: dict[str, Any], outcome: Outcome) -> int:
    sys.stdout.write(pretty_json(payload))
    return exit_code(outcome)


def _artifact_filename(name: str) -> str:
    """Return a plain filename, refusing one that could leave the output directory."""
    if not name or name in {".", ".."} or "/" in name or "\\" in name:
        raise ValueError(f"unsafe artifact name {name!r}: expected a plain filename")
    return name


def _write(result: OperationResult, out: str | None) -> None:
    """Select a named or unambiguous output file, preserving the other artifacts beside it."""
    if not out or not result.artifacts:
        return
    target = Path(out)
    if out.endswith("/") or target.is_dir() or not target.suffix:
        target.mkdir(parents=True, exist_ok=True)
        for artifact in result.artifacts:
            (target / _artifact_filename(artifact.name)).write_bytes(artifact.data)
    else:
        primary = next((a for a in result.artifacts if a.name == target.name), None)
        if primary is None:
            sidecars = {s.name for s in result.loss.sidecars} if result.loss else set()
            matching = [
                a
                for a in result.artifacts
                if a.name not in sidecars and Path(a.name).suffix.lower() == target.suffix.lower()
            ]
            if len(matching) > 1 and result.artifacts[0] not in matching:
                names = ", ".join(a.name for a in matching)
                raise ValueError(
                    f"ambiguous output {target.name}, choose an artifact name: {names}"
                )
            primary = matching[0] if matching else result.artifacts[0]
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(primary.data)
        for extra in result.artifacts:
            if extra is not primary:
                (target.parent / _artifact_filename(extra.name)).write_bytes(extra.data)


def _save(path: str, data: bytes | str) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data.encode("utf-8") if isinstance(data, str) else data)


def _json_max_bytes(max_bytes: int | None) -> int:
    if max_bytes is not None:
        return max_bytes
    try:
        return max_bytes_from_config(load_config())
    except (OSError, ValueError):
        return DEFAULT_MAX_BYTES


def _load_json_object(path: str, what: str, *, max_bytes: int | None = None) -> dict[str, Any]:
    cap = _json_max_bytes(max_bytes)
    try:
        text = read_bounded_bytes(path, max_bytes=cap).decode("utf-8")
        document = json.loads(text)
    except (OSError, ValueError) as exc:
        raise ValueError(f"{what} {path}: {exc}") from exc
    if not isinstance(document, dict):
        raise ValueError(f"{what} {path}: expected a JSON object")
    return document


def _load_keys(path: str, *, max_bytes: int | None = None) -> dict[str, bytes]:
    document = _load_json_object(path, "approval keys file", max_bytes=max_bytes)
    keys: dict[str, bytes] = {}
    for key_id, value in document.items():
        if not isinstance(key_id, str) or not isinstance(value, str):
            raise ValueError(f"approval keys file {path}: key {key_id!r} must map to a hex string")
        try:
            keys[key_id] = bytes.fromhex(value)
        except ValueError as exc:
            raise ValueError(
                f"approval keys file {path}: key {key_id!r} is not hex: {exc}"
            ) from exc
    return keys


@dataclass(frozen=True)
class _RecordedArtifact(Artifact):
    """An artifact reference restored from a result JSON without its bytes."""

    digest: str = ""

    @property
    def hash(self) -> str:
        return self.digest


def _artifacts_from_document(raw: Any) -> list[Artifact]:
    if not isinstance(raw, list):
        return []
    out: list[Artifact] = []
    for entry in raw:
        if isinstance(entry, Mapping) and isinstance(entry.get("name"), str):
            digest = str(entry.get("hash") or "")
            media_type = str(entry.get("media_type") or "application/octet-stream")
            out.append(_RecordedArtifact(entry["name"], media_type, b"", digest))
    return out


def _loss_from_document(raw: Any, connector: str, operation: str) -> LossReport | None:
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        raise ValueError("result loss must be a JSON object")
    try:
        items = [LossItem.from_dict(item) for item in raw.get("items") or []]
        sidecars = [
            Sidecar(str(s["name"]), str(s["hash"]), str(s.get("media_type", "application/json")))
            for s in raw.get("sidecars") or []
        ]
        claimed = Level(str(raw["claimed_level"]))
        achieved = (
            Level(str(raw["achieved_level"])) if raw.get("achieved_level") is not None else None
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"result loss: {exc}") from exc
    return LossReport(
        str(raw.get("connector") or connector),
        str(raw.get("direction") or operation),
        claimed,
        items,
        sidecars,
        achieved,
    )


class ParamError(ValueError):
    """A ``--param`` or ``--map`` value the CLI cannot read (reported as GC-API-023)."""


def _load_yaml(text: str, label: str) -> Any:
    # Explicit tags (e.g. !!timestamp) can raise built-in exceptions during
    # construction, and deeply nested collections can exhaust the parser stack.
    try:
        return yaml.safe_load(text)
    except (
        yaml.YAMLError,
        AttributeError,
        LookupError,
        OverflowError,
        RecursionError,
        TypeError,
        ValueError,
    ) as exc:
        raise ParamError(f"{label}: {exc}") from exc


def _validate_observation_map(value: Any, label: str) -> None:
    # YAML permits non-string keys, which cannot be compared as JSON error paths.
    if not isinstance(value, dict):
        raise ParamError(f"{label}: expected a mapping of observation factors")
    if not all(isinstance(key, str) for key in value):
        raise ParamError(f"{label}: expected string factor names")


def _param_value(
    key: str, raw: str, spec: OptionsSpec | None, *, max_bytes: int = DEFAULT_MAX_BYTES
) -> Any:
    python_type = spec.python_type(key) if spec else None
    declared = (spec.property(key) or {}).get("type") if spec else None
    if raw.startswith("@"):
        path = Path(raw[1:])
        try:
            data = read_bounded_bytes(path, max_bytes=max_bytes)
            if python_type and "bytes" in python_type:
                return data
            text = data.decode("utf-8")
        except (OSError, ValueError) as exc:
            raise ParamError(f"--param {key}=@{path}: cannot read: {exc}") from exc
        if path.suffix in (".yaml", ".yml"):
            return _load_yaml(text, f"--param {key}=@{path}: not JSON or YAML")
        try:
            return json.loads(text)
        except ValueError as exc:
            raise ParamError(f"--param {key}=@{path}: not JSON or YAML: {exc}") from exc
    try:
        value = json.loads(raw)
    except ValueError:
        return raw
    textual = declared == "string" or (python_type is not None and "str" in python_type)
    if textual and not isinstance(value, str):
        return raw  # `factor=1` names a factor "1"; quote JSON only when you mean it
    return value


def _params(
    values: list[str] | None,
    spec: OptionsSpec | None = None,
    *,
    max_bytes: int = DEFAULT_MAX_BYTES,
) -> dict[str, Any]:
    """``KEY=JSON``, ``KEY=text`` or ``KEY=@FILE`` (bytes for binary params such as
    ``sidecar``, YAML for .yaml/.yml, JSON otherwise). The connector's declared
    options (``gnn-connector describe ID``) decide how a value is read."""
    out: dict[str, Any] = {}
    for item in values or []:
        key, sep, raw = item.partition("=")
        if not sep or not key.strip():
            raise ParamError(f"--param expects KEY=VALUE, got {item!r}")
        key = key.strip()
        if key in out:
            raise ParamError(f"--param {key} given twice")
        out[key] = _param_value(key, raw, spec, max_bytes=max_bytes)
        if key == "observation_map":
            label = f"--param {key}={raw}" if raw.startswith("@") else f"--param {key}"
            _validate_observation_map(out[key], label)
    return out


def _connector_params(
    connector_id: str, values: list[str] | None, *, max_bytes: int = DEFAULT_MAX_BYTES
) -> dict[str, Any]:
    return _params(values, api.get(connector_id).manifest.options, max_bytes=max_bytes)


PARAM_HELP = (
    "connector parameter: KEY=JSON, KEY=text or KEY=@FILE (e.g. sidecar=@model.cir-sidecar.json); "
    "`gnn-connector describe ID` lists each connector's parameters and profiles"
)


def _model(path: str | None, args: argparse.Namespace) -> Any:
    """A path (read as GNN) or, with ``--model-from``, a :class:`api.ModelSource`."""
    if path is None or not args.model_from:
        return path
    return api.ModelSource(path, args.model_from, args.model_profile)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="gnn-connector", description=__doc__.splitlines()[0])
    parser.add_argument("--version", action="version", version=f"gnn-connector {__version__}")
    parser.add_argument(
        "--config-dir",
        type=Path,
        default=None,
        help="directory holding gnn-connector.yaml (default: cwd)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("list", help="list connectors")
    p.add_argument("--family")
    p.add_argument("--pattern")
    p.add_argument("--safety")
    p.add_argument("--status")

    p = sub.add_parser(
        "catalog", help="export validated capability manifests without loading plugins"
    )
    p.add_argument(
        "--manifest",
        type=Path,
        action="append",
        default=[],
        metavar="FILE",
        help="include an explicit connector manifest (repeatable)",
    )

    p.add_argument(
        "--cir", type=Path, metavar="FILE", help="include this CIR graph's agent ownership"
    )

    p = sub.add_parser("describe", help="describe one connector")
    p.add_argument("id")

    p = sub.add_parser("admit", help="admission check without execution")
    p.add_argument("id")
    p.add_argument(
        "--direction",
        required=True,
        choices=["import", "export", "ingest", "lower", "step", "dispatch"],
    )
    p.add_argument("--model")
    p.add_argument("--model-from", help="connector that imports --model (default: GNN)")
    p.add_argument("--model-profile", help="profile for --model-from")
    p.add_argument("--backend")
    p.add_argument("--target-compliance")
    p.add_argument("--artifact-compliance")
    p.add_argument(
        "--param",
        action="append",
        metavar="KEY=VALUE",
        help="the request's parameters, as for the operation itself (e.g. an ingest endpoint)",
    )

    p = sub.add_parser("import", help="target format -> CIR (-> GNN)")
    p.add_argument("id")
    p.add_argument("src")
    p.add_argument("--profile")
    p.add_argument("--param", action="append", metavar="KEY=VALUE", help=PARAM_HELP)
    p.add_argument("--emit-gnn", metavar="OUT.md")
    p.add_argument("--cir", metavar="OUT.json")
    p.add_argument(
        "--tensors-out-of-line",
        action="store_true",
        help="with --cir: store large tensors as NPY files beside OUT.json",
    )
    p.add_argument(
        "--tensor-min-elements",
        type=int,
        default=DEFAULT_MIN_ELEMENTS,
        metavar="N",
        help="with --tensors-out-of-line: move tensors of at least N elements",
    )
    p.add_argument("--loss", metavar="OUT.json")

    p = sub.add_parser("export", help="GNN model -> target format")
    p.add_argument("id")
    p.add_argument("model")
    p.add_argument(
        "--model-from", help="connector that imports MODEL (default: a GNN model, GC-CIR-002)"
    )
    p.add_argument("--model-profile", help="profile for --model-from (e.g. bpmn.reactive)")
    p.add_argument("--profile")
    p.add_argument("--param", action="append", metavar="KEY=VALUE", help=PARAM_HELP)
    p.add_argument(
        "-o",
        "--out",
        help="output directory or filename (exact name, unique extension, then primary artifact)",
    )
    p.add_argument("--loss", metavar="OUT.json")

    p = sub.add_parser("roundtrip", help="fidelity check (GC-FID-010)")
    p.add_argument("id")
    p.add_argument("src_or_model")
    p.add_argument("--profile")
    p.add_argument("--param", action="append", metavar="KEY=VALUE", help=PARAM_HELP)

    p = sub.add_parser("ingest", help="observation stream -> trust-tiered records")
    p.add_argument("id")
    p.add_argument("stream")
    p.add_argument("--map", help="observation map JSON/YAML file (observation.jsonl)")
    p.add_argument("--trust-policy", help="trust profile name or YAML path")
    p.add_argument("--append-to", help="durable stream path (idempotent)")
    p.add_argument(
        "--model",
        help="model for exact filtering: CIR .json, GNN .md, or a file imported with --model-from",
    )
    p.add_argument("--model-from", help="connector that imports --model (e.g. bpmn.process)")
    p.add_argument("--model-profile", help="profile for --model-from (e.g. bpmn.reactive)")
    p.add_argument("--session", help="resumable session file (GC-IFC-002)")
    p.add_argument("--param", action="append", metavar="KEY=VALUE", help=PARAM_HELP)
    p.add_argument("-o", "--out")

    p = sub.add_parser("diff", help="structural and parametric CIR diff")
    p.add_argument("a")
    p.add_argument("b")

    p = sub.add_parser("lower", help="policy -> target artifact (S2 targets gated)")
    p.add_argument("id")
    p.add_argument("--plan", required=True)
    p.add_argument("--param", action="append", metavar="KEY=VALUE", help=PARAM_HELP)

    p = sub.add_parser("validate-target", help="run target-side validators")
    p.add_argument("id")
    p.add_argument("artifact")

    p = sub.add_parser("dispatch", help="S2 only: requires a signed approval")
    p.add_argument("id")
    p.add_argument("artifact")
    p.add_argument("--approval", required=True)
    p.add_argument("--keys", required=True, help="JSON file {key_id: hex key}")
    p.add_argument("--target", default="simulation")

    p = sub.add_parser("attest", help="attestation (+ PROV / RO-Crate) for a result JSON")
    p.add_argument("result")
    p.add_argument("--format", choices=["json", "prov"], default="json")

    p = sub.add_parser("run", help="pipeline C0-C10 over models and connectors")
    p.add_argument("models", nargs="*", type=Path)
    p.add_argument(
        "--connectors",
        default="jsonld.cir,mermaid.flowchart,mermaid.stateDiagram,dot.graph,bpmn.process,prov.o",
    )
    p.add_argument(
        "--source",
        action="append",
        default=[],
        metavar="ID=PATH",
        help="native input to import in C1",
    )
    p.add_argument("--out-root", type=Path)
    p.add_argument("--gnn-run-id", help="bind attestations to an enclosing GNN run")
    p.add_argument("--gnn-run-dir", type=Path, help="verify retained GNN evidence for --gnn-run-id")
    p.add_argument("--workers", type=int, help="parallel model loads in C2 (GC-PRF-002)")
    p.add_argument(
        "--include-planned",
        action="store_true",
        help="keep planned connectors in the C3 admission matrix (skipped by default)",
    )

    p = sub.add_parser("reproduce", help="replay a run and compare outputs by hash")
    p.add_argument("run_dir", type=Path)

    p = sub.add_parser("conformance", help="round-trip a corpus for one connector")
    p.add_argument("id")
    p.add_argument("--corpus", type=Path, default=Path("examples"))
    p = sub.add_parser("new", help="scaffold a connector (manifest, module, test, docs, audit)")
    p.add_argument("id", help="connector id, e.g. prism.export")
    p.add_argument("--family", required=True)
    p.add_argument("--directions", required=True, help="comma list, e.g. import,export")
    p.add_argument("--display-name")
    p.add_argument("--root", type=Path, default=Path("."), help="repository root")

    p = sub.add_parser("roadmap", help="connector backlog ranked by SPEC 25.3 scores")
    p.add_argument("--limit", type=int, help="show the first N entries")
    p.add_argument("--format", choices=("json", "table"), default="json")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        config = load_config(args.config_dir)
        handler = globals()[f"cmd_{args.command.replace('-', '_')}"]
        code: int = handler(args, config)
    except ParamError as exc:
        return _emit(
            {
                "outcome": "failed",
                "reasons": [str(exc)],
                "diagnostics": [error("GC-API-023", str(exc)).to_dict()],
            },
            Outcome.FAILED,
        )
    except (LookupError, ValueError, OSError) as exc:
        return _emit(
            {"outcome": "failed", "reasons": [f"{type(exc).__name__}: {exc}"]}, Outcome.FAILED
        )
    return code


def cmd_list(args: argparse.Namespace, config: dict[str, Any]) -> int:
    items = api.registry().list(
        family=args.family, pattern=args.pattern, safety=args.safety, status=args.status
    )
    return _emit({"connectors": [m.summary() for m in items]}, Outcome.OK)


def cmd_catalog(args: argparse.Namespace, config: dict[str, Any]) -> int:
    graph = None
    if args.cir is not None:
        result = api.ModelSource(args.cir, api.CIR_JSON).resolve(config)
        if result.cir is None:
            return _emit(result.to_dict(), result.outcome)
        graph = result.cir
    return _emit(api.capability_catalog(args.manifest, graph=graph), Outcome.OK)


def cmd_describe(args: argparse.Namespace, config: dict[str, Any]) -> int:
    result = api.describe(args.id)
    return _emit(result.to_dict(), result.outcome)


def cmd_admit(args: argparse.Namespace, config: dict[str, Any]) -> int:
    result = api.admit(
        args.id,
        args.direction,
        model=_model(args.model, args),
        params=_connector_params(args.id, args.param, max_bytes=max_bytes_from_config(config))
        if args.param
        else None,
        backend=args.backend,
        target_compliance=args.target_compliance,
        artifact_compliance=args.artifact_compliance,
        config=config,
    )
    return _emit(result.to_dict(), result.outcome)


def cmd_import(args: argparse.Namespace, config: dict[str, Any]) -> int:
    result = api.import_(
        args.id,
        args.src,
        emit_gnn=bool(args.emit_gnn),
        profile=args.profile,
        params=_connector_params(args.id, args.param, max_bytes=max_bytes_from_config(config)),
        config=config,
    )
    if args.emit_gnn:
        gnn = next((a for a in result.artifacts if a.name.endswith(".gnn.md")), None)
        if gnn is not None:
            _save(args.emit_gnn, gnn.data)
    if args.cir and result.cir is not None:
        document = result.cir.to_dict()
        if args.tensors_out_of_line:
            target = Path(args.cir)
            store_dir = default_store_path(target)
            document = externalize(
                document,
                TensorStore(store_dir),
                store_path=store_dir.name,
                min_elements=args.tensor_min_elements,
            )
        _save(args.cir, pretty_json(document))
    if args.loss and result.loss is not None:
        _save(args.loss, pretty_json(result.loss.to_dict()))
    return _emit(result.to_dict(), result.outcome)


def cmd_export(args: argparse.Namespace, config: dict[str, Any]) -> int:
    result = api.export(
        args.id,
        _model(args.model, args),
        profile=args.profile,
        params=_connector_params(args.id, args.param, max_bytes=max_bytes_from_config(config)),
        config=config,
    )
    _write(result, args.out)
    if args.loss and result.loss is not None:
        _save(args.loss, pretty_json(result.loss.to_dict()))
    return _emit(result.to_dict(), result.outcome)


def cmd_roundtrip(args: argparse.Namespace, config: dict[str, Any]) -> int:
    result = api.roundtrip(
        args.id,
        args.src_or_model,
        profile=args.profile,
        params=_connector_params(args.id, args.param, max_bytes=max_bytes_from_config(config)),
        config=config,
    )
    payload = result.to_dict()
    payload["data"] = {k: v for k, v in result.data.items() if k != "stages"}
    return _emit(payload, result.outcome)


def cmd_ingest(args: argparse.Namespace, config: dict[str, Any]) -> int:
    max_bytes = max_bytes_from_config(config)
    params: dict[str, Any] = _connector_params(args.id, args.param, max_bytes=max_bytes)
    if args.map:
        map_text = read_bounded_bytes(Path(args.map), max_bytes=max_bytes).decode("utf-8")
        observation_map = _load_yaml(map_text, f"--map {args.map}: invalid YAML")
        _validate_observation_map(observation_map, f"--map {args.map}")
        params["observation_map"] = observation_map
    if args.trust_policy:
        params["trust_profile"] = args.trust_policy
    if args.append_to:
        params["stream"] = args.append_to
    if args.session:
        params["session"] = args.session
    result = api.ingest(
        args.id,
        args.stream,
        params=params,
        model=args.model,
        model_from=args.model_from,
        model_profile=args.model_profile,
        config=config,
    )
    _write(result, args.out)
    return _emit(result.to_dict(), result.outcome)


def cmd_diff(args: argparse.Namespace, config: dict[str, Any]) -> int:
    report = api.diff(args.a, args.b, config=config)
    if report.get("outcome") == "failed":
        return _emit(report, Outcome.FAILED)
    return _emit(report, Outcome.OK if report["equal"] else Outcome.OK_WITH_WARNINGS)


def cmd_lower(args: argparse.Namespace, config: dict[str, Any]) -> int:
    result = api.lower(
        args.id,
        Path(args.plan),
        params=_connector_params(args.id, args.param, max_bytes=max_bytes_from_config(config)),
        config=config,
    )
    return _emit(result.to_dict(), result.outcome)


def cmd_validate_target(args: argparse.Namespace, config: dict[str, Any]) -> int:
    result = api.validate_target(args.id, Path(args.artifact), config=config)
    return _emit(result.to_dict(), result.outcome)


def cmd_dispatch(args: argparse.Namespace, config: dict[str, Any]) -> int:
    max_bytes = max_bytes_from_config(config)
    approval = _load_json_object(args.approval, "approval file", max_bytes=max_bytes)
    keys = _load_keys(args.keys, max_bytes=max_bytes)
    result = api.dispatch(
        args.id, args.artifact, approval, keys=keys, target=args.target, config=config
    )
    return _emit(result.to_dict(), result.outcome)


def cmd_attest(args: argparse.Namespace, config: dict[str, Any]) -> int:
    from gnn_connector.prov.export import prov_document

    data = _load_json_object(args.result, "result file", max_bytes=max_bytes_from_config(config))
    result = OperationResult(
        str(data["operation"]),
        str(data["connector"]),
        Outcome(data["outcome"]),
        reasons=list(data.get("reasons", [])),
        inputs=list(data.get("inputs", [])),
        tools=list(data.get("tools", [])),
        artifacts=_artifacts_from_document(data.get("artifacts")),
        loss=_loss_from_document(data.get("loss"), str(data["connector"]), str(data["operation"])),
        data=dict(data.get("data") or {}),
    )
    record = api.attest(result, config=config)
    return _emit(prov_document([record]) if args.format == "prov" else record, Outcome.OK)


def cmd_run(args: argparse.Namespace, config: dict[str, Any]) -> int:
    from gnn_connector.pipeline.run import run

    sources = []
    for item in args.source:
        connector_id, _, path = item.partition("=")
        sources.append((connector_id, Path(path)))
    if args.workers:
        config = {**config, "workers": args.workers}
    summary = run(
        models=list(args.models),
        connectors=[c for c in args.connectors.split(",") if c],
        config=config,
        sources=sources,
        out_root=args.out_root,
        gnn_run_id=args.gnn_run_id,
        gnn_run_dir=args.gnn_run_dir,
        include_planned=args.include_planned,
    )
    brief = {k: summary[k] for k in ("run_id", "outcome", "steps", "wall_ms")}
    brief["run_dir"] = str((args.out_root or Path(config["output"]["root"])) / summary["run_id"])
    return _emit(brief, Outcome(str(summary["outcome"])))


def cmd_reproduce(args: argparse.Namespace, config: dict[str, Any]) -> int:
    from gnn_connector.pipeline.run import reproduce

    report = reproduce(args.run_dir)
    return _emit(report, Outcome.OK if report["reproduced"] else Outcome.FAILED)


def cmd_conformance(args: argparse.Namespace, config: dict[str, Any]) -> int:
    connector = api.get(args.id)
    extensions = [
        ext
        for spec in connector.manifest.data.get("inputs", [])
        for ext in spec.get("extensions", [])
    ]
    cases = []
    for path in sorted(args.corpus.rglob("*")):
        if not path.is_file():
            continue
        gnn = path.name.endswith(".gnn.md") and args.id != "gnn.model"
        native = any(path.name.endswith(e) for e in extensions) and not (
            args.id != "gnn.model" and path.name.endswith(".md")
        )
        if gnn or native:
            result = api.roundtrip(args.id, path, config=config)
            cases.append(
                {
                    "case": str(path),
                    "outcome": result.outcome.value,
                    "pass": bool(result.data.get("pass")),
                    "reasons": result.reasons,
                }
            )
    outcomes = [Outcome(str(c["outcome"])) for c in cases]
    from gnn_connector.core.outcomes import worst

    return _emit(
        {
            "connector": args.id,
            "cases": cases,
            "passed": sum(1 for c in cases if c["pass"]),
            "total": len(cases),
        },
        worst(outcomes) if cases else Outcome.UNSUPPORTED,
    )


def cmd_roadmap(args: argparse.Namespace, config: dict[str, Any]) -> int:
    from gnn_connector.registry.roadmap import load_roadmap, text_table

    report = load_roadmap().report(api.registry().manifests.values(), args.limit)
    outcome = Outcome.OK_WITH_WARNINGS if report["problems"] else Outcome.OK
    if args.format == "table":
        sys.stdout.write(text_table(report))
        return exit_code(outcome)
    return _emit(report, outcome)


def cmd_new(args: argparse.Namespace, config: dict[str, Any]) -> int:
    from gnn_connector.interfaces.scaffold import scaffold

    made = scaffold(
        args.id,
        family=args.family,
        directions=[d.strip() for d in args.directions.split(",") if d.strip()],
        display_name=args.display_name,
        root=args.root,
    )
    return _emit(
        {
            "connector": made.connector_id,
            "factory": f"gnn_connector.connectors.{made.module}:{made.class_name}",
            "files": [str(f) for f in made.files],
        },
        Outcome.OK,
    )


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
