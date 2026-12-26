"""Connector run C0-C10 (SPEC 15.2, 15.3, 17.3).

A thin orchestrator: each step is a small function over the shared run state;
domain logic stays in connectors and the core. Output layout::

    output/gnn-connector/<run_id>/
      00_preflight/ 01_import/ 02_validate/ 03_admit/ 04_export/ 05_roundtrip/
      06_ingest/ 07_plan/ 08_simulate/ 09_attest/ 10_report/  summary.json

``summary.json`` is the current-run index: it lists every output this run wrote
with its hash, so nothing inherited from an earlier run can look complete.
Steps that were not requested are ``not_requested``, never an outcome. Planned
connectors (manifest ``status: planned``) stay out of the C3 admission matrix,
and so out of C4/C5, unless the run asks for them (``include_planned``).
"""

from __future__ import annotations

import shutil
import tempfile
import time
from collections import Counter
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from gnn_connector import __version__
from gnn_connector.core.hashing import content_hash, file_hash, pretty_json, sha256_bytes
from gnn_connector.core.outcomes import Outcome, worst
from gnn_connector.core.results import OperationResult
from gnn_connector.gnn_bridge.reader import GNNRunEvidenceError, locate_interpreter, replay_gnn_run
from gnn_connector.interfaces import api
from gnn_connector.prov.attestation import AttestationLog, attestation_id, verify_attestation
from gnn_connector.prov.export import prov_document, rocrate_metadata

STEPS = [
    "00_preflight",
    "01_import",
    "02_validate",
    "03_admit",
    "04_export",
    "05_roundtrip",
    "06_ingest",
    "07_plan",
    "08_simulate",
    "09_attest",
    "10_report",
]
VOLATILE = ("00_preflight/", "09_attest/", "10_report/")  # time-bearing; excluded from reproduce


@dataclass
class RunState:
    run_dir: Path
    config: Mapping[str, Any]
    models: list[Path]
    sources: list[tuple[str, Path]]
    connectors: list[str]
    observations: list[tuple[str, Path, dict[str, Any]]]
    gnn_run_id: str | None
    include_planned: bool = False
    steps: dict[str, dict[str, Any]] = field(default_factory=dict)
    results: list[OperationResult] = field(default_factory=list)
    cirs: dict[str, Any] = field(default_factory=dict)

    def write(self, relative: str, content: str | bytes) -> Path:
        path = self.run_dir / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, str):
            path.write_text(content, encoding="utf-8")
        else:
            path.write_bytes(content)
        return path

    def record(self, step: str, outcome: Outcome | str, **detail: Any) -> None:
        value = outcome.value if isinstance(outcome, Outcome) else outcome
        self.steps[step] = {"outcome": value, **detail}


def new_run_id(config: Mapping[str, Any], inputs: list[Path]) -> str:
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    digest = content_hash({"config": dict(config), "inputs": [str(p) for p in inputs]})
    return f"gc-run-{stamp}-{digest.split(':', 1)[1][:8]}"


def _stem(path: Path) -> str:
    name = path.name
    for suffix in (".gnn.md", ".md"):
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return path.stem


def _path_tag(path: Path) -> str:
    return content_hash(str(path)).split(":", 1)[1][:8]


def _unique_keys(paths: list[Path], values: list[str]) -> list[str]:
    """Keep readable names when unique; path-tag collisions deterministically otherwise."""
    counts = Counter(values)
    seen: Counter[str] = Counter()
    out = []
    for path, value in zip(paths, values, strict=True):
        if counts[value] == 1:
            out.append(value)
            continue
        tag = _path_tag(path)
        seen[tag] += 1
        out.append(f"{value}-{tag}" if seen[tag] == 1 else f"{value}-{tag}-{seen[tag]}")
    return out


def _model_ids(models: list[Path]) -> list[str]:
    return _unique_keys(models, [path.name for path in models])


def _model_folders(models: list[Path]) -> list[str]:
    return _unique_keys(models, [_stem(path) for path in models])


def _save(state: RunState, folder: str, result: OperationResult) -> dict[str, Any]:
    state.results.append(result)
    for artifact in result.artifacts:
        state.write(f"{folder}/{artifact.name}", artifact.data)
    if result.loss is not None:
        state.write(f"{folder}/loss.json", pretty_json(result.loss.to_dict()))
    state.write(f"{folder}/result.json", pretty_json(_strip_volatile(result.to_dict())))
    return {"outcome": result.outcome.value, "reasons": result.reasons}


def _strip_volatile(value: Any) -> Any:
    """Drop measured resource usage so result.json is reproducible (usage lives in 09_attest)."""
    if isinstance(value, dict):
        return {
            k: _strip_volatile(v)
            for k, v in value.items()
            if k not in ("lease", "timing_ms", "wall_ms")
        }
    if isinstance(value, list):
        return [_strip_volatile(v) for v in value]
    return value


def c0_preflight(state: RunState) -> None:
    interpreter = locate_interpreter()
    tools = {cid: api.get(cid).tool_status() for cid in state.connectors}
    payload = {
        "gnn_connector": __version__,
        "gnn_interpreter": interpreter.origin if interpreter else None,
        "registry": api.registry().load_log,
        "tools": tools,
        "network": dict(state.config["network"]),
        "config_hash": content_hash(dict(state.config)),
    }
    state.write("00_preflight/preflight.json", pretty_json(payload))
    if interpreter:
        state.record("C0", Outcome.OK, detail="GNN interpreter found")
    elif not state.models and (state.sources or state.observations):
        # Native imports and observations run their own connector-specific tool checks.
        state.record("C0", Outcome.OK, detail="no GNN input model requested")
    else:
        state.record("C0", Outcome.UNAVAILABLE, detail="no GNN interpreter")


def c1_import(state: RunState) -> None:
    if not state.sources:
        state.record("C1", "not_requested")
        return
    outcomes = []
    source_paths = [path for _, path in state.sources]
    source_keys = _unique_keys(source_paths, [_stem(path) for path in source_paths])
    for (connector_id, path), source_key in zip(state.sources, source_keys, strict=True):
        result = api.import_(
            connector_id, path, emit_gnn=locate_interpreter() is not None, config=state.config
        )
        folder = f"01_import/{source_key}.{connector_id}"
        outcomes.append(Outcome(_save(state, folder, result)["outcome"]))
        if result.cir is not None:
            state.write(f"{folder}/model.cir.json", pretty_json(result.cir.to_dict()))
    state.record("C1", worst(outcomes), count=len(outcomes))


def c2_validate(state: RunState) -> None:
    """Load every model through the pinned GNN (parser, extractor, kinds, type check).

    Loads are subprocess-bound, so they run on ``workers`` threads (GC-PRF-002);
    results are written in input order, so output is identical for any worker count.
    """
    if not state.models:
        state.record("C2", "not_requested")
        return
    workers = max(1, int(state.config.get("workers", 1)))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        loaded = list(pool.map(lambda p: api.load_model(p, state.config), state.models))
    outcomes = []
    folders = _model_folders(state.models)
    for path, result, folder_key in zip(state.models, loaded, folders, strict=True):
        folder = f"02_validate/{folder_key}"
        _save(state, folder, result)
        if result.cir is not None:
            state.cirs[str(path)] = result.cir
            state.write(f"{folder}/model.cir.json", pretty_json(result.cir.to_dict()))
        outcomes.append(result.outcome)
        state.write(f"{folder}/typecheck.json", pretty_json(result.data.get("typecheck")))
    state.record("C2", worst(outcomes), count=len(outcomes), workers=workers)


def c3_admit(state: RunState) -> None:
    """Admission matrix over (model, connector) pairs that can export.

    Planned connectors are skipped (and listed) unless ``include_planned``: their
    admission is always ``unsupported`` and would only pad the matrix."""
    matrix = []
    planned = [
        c
        for c in state.connectors
        if api.get(c).manifest.status == "planned" and not state.include_planned
    ]
    model_ids = _model_ids(state.models)
    for path, model_id in zip(state.models, model_ids, strict=True):
        for connector_id in state.connectors:
            if connector_id in planned:
                continue
            if "export" not in api.get(connector_id).manifest.directions:
                continue
            admission = api.admit(connector_id, "export", model=path, config=state.config)
            matrix.append({"model": model_id, "connector": connector_id, **admission.to_dict()})
    state.write("03_admit/admission.json", pretty_json(matrix))
    state.record(
        "C3",
        Outcome.OK,
        admitted=sum(1 for m in matrix if m["outcome"] == "ok"),
        total=len(matrix),
        **({"skipped_planned": planned} if planned else {}),
    )
    state.steps["C3"]["matrix"] = [(m["model"], m["connector"], m["outcome"]) for m in matrix]


def c4_export(state: RunState) -> None:
    """Export every pair C3 admitted, through ``api.export`` (which admits it again)."""
    outcomes = []
    identities = {
        model_id: (path, folder)
        for path, model_id, folder in zip(
            state.models, _model_ids(state.models), _model_folders(state.models), strict=True
        )
    }
    for model, connector_id, outcome in state.steps.get("C3", {}).get("matrix", []):
        if outcome != "ok":
            continue
        entry = identities.get(model)
        if entry is None:
            continue
        path, folder = entry
        cir = state.cirs.get(str(path))
        if cir is None:
            continue
        result = api.export(connector_id, cir, config=state.config)  # admitted again, with the CIR
        result.inputs = [{"name": path.name, "hash": file_hash(path)}]
        outcomes.append(
            Outcome(_save(state, f"04_export/{folder}/{connector_id}", result)["outcome"])
        )
    state.record("C4", worst(outcomes) if outcomes else "not_requested", count=len(outcomes))


def c5_roundtrip(state: RunState) -> None:
    """Round-trip every admitted (model, connector) pair that has both directions;
    each round trip admits its own import and export (``api.roundtrip``)."""
    report = []
    admitted = {(m, c) for m, c, o in state.steps.get("C3", {}).get("matrix", []) if o == "ok"}
    for path, model_id in zip(state.models, _model_ids(state.models), strict=True):
        cir = state.cirs.get(str(path))
        for connector_id in state.connectors:
            connector = api.get(connector_id)
            if cir is None or (model_id, connector_id) not in admitted:
                continue
            if not {"import", "export"} <= set(connector.manifest.directions):
                continue
            result = api.roundtrip(connector_id, cir, config=state.config)
            state.results.append(result)
            report.append(
                {
                    "model": model_id,
                    "connector": connector_id,
                    "outcome": result.outcome.value,
                    **{
                        k: result.data.get(k)
                        for k in ("level_claimed", "level_achieved", "pass", "differences")
                    },
                }
            )
    state.write("05_roundtrip/report.json", pretty_json(report))
    outcomes = [Outcome(str(r["outcome"])) for r in report]
    state.record("C5", worst(outcomes) if report else "not_requested", count=len(report))


def c6_ingest(state: RunState) -> None:
    if not state.observations:
        state.record("C6", "not_requested")
        return
    outcomes = []
    for connector_id, path, params in state.observations:
        params = {**params, "stream": str(state.run_dir / "06_ingest" / "stream.jsonl")}
        result = api.ingest(connector_id, path, params=params, config=state.config)
        outcomes.append(Outcome(_save(state, f"06_ingest/{path.stem}", result)["outcome"]))
    state.record("C6", worst(outcomes), count=len(outcomes))


def c9_attest(state: RunState, run_id: str, replay: dict[str, Any] | None = None) -> None:
    log = AttestationLog(state.run_dir / "09_attest" / "attestations.jsonl")
    records = []
    for result in state.results:
        record = api.attest(
            result, config=state.config, run_id=state.gnn_run_id or run_id, previous=log.head()
        )
        if replay is not None:
            record["gnn_run"] = replay
            record["attestation_id"] = attestation_id(record)
        log.append(record)
        records.append(record)
    state.write("09_attest/provenance.prov.jsonld", pretty_json(prov_document(records)))
    files = []
    for path in sorted(p for p in state.run_dir.rglob("*") if p.is_file()):
        rel = path.relative_to(state.run_dir).as_posix()
        if not rel.startswith(("09_attest/ro-crate", "summary.json")):
            files.append(
                {
                    "name": rel,
                    "hash": file_hash(path),
                    "size": path.stat().st_size,
                    "media_type": "application/octet-stream",
                }
            )
    state.write(
        "09_attest/ro-crate-metadata.json",
        pretty_json(rocrate_metadata(f"GNN-Connector run {run_id}", files, records)),
    )
    state.record(
        "C9",
        Outcome.OK if not log.verify() else Outcome.FAILED,
        attestations=len(records),
        chain_head=log.head(),
    )


def c10_report(state: RunState, run_id: str) -> None:
    lines = [
        f"# GNN-Connector run {run_id}",
        "",
        "| Step | Outcome | Detail |",
        "| --- | --- | --- |",
    ]
    for step, entry in state.steps.items():
        detail = {k: v for k, v in entry.items() if k not in ("outcome", "matrix")}
        lines.append(f"| {step} | {entry['outcome']} | {detail} |")
    state.write("10_report/report.md", "\n".join(lines) + "\n")
    state.record("C10", Outcome.OK)


def run(
    *,
    models: list[Path],
    connectors: list[str],
    config: Mapping[str, Any],
    sources: list[tuple[str, Path]] | None = None,
    observations: list[tuple[str, Path, dict[str, Any]]] | None = None,
    out_root: Path | None = None,
    run_id: str | None = None,
    gnn_run_id: str | None = None,
    gnn_run_dir: Path | None = None,
    include_planned: bool = False,
    _expected_gnn_run_hash: str | None = None,
) -> dict[str, Any]:
    started = time.monotonic()
    inputs = [*models, *(p for _, p in sources or []), *(p for _, p, _ in observations or [])]
    run_id = run_id or new_run_id(config, inputs)
    run_dir = (out_root or Path(config["output"]["root"])) / run_id
    if run_dir.exists():
        raise FileExistsError(f"{run_dir} exists; a run never reuses inherited output")
    evidence_dir = gnn_run_dir.resolve() if gnn_run_dir is not None else None
    replay = replay_gnn_run(evidence_dir, gnn_run_id) if evidence_dir is not None else None
    evidence_hash = content_hash(replay) if replay is not None else None
    if _expected_gnn_run_hash is not None and evidence_hash != _expected_gnn_run_hash:
        raise GNNRunEvidenceError("GNN run evidence changed")
    state = RunState(
        run_dir,
        config,
        list(models),
        list(sources or []),
        list(connectors),
        list(observations or []),
        gnn_run_id,
        include_planned,
    )
    c0_preflight(state)
    c1_import(state)
    c2_validate(state)
    c3_admit(state)
    c4_export(state)
    c5_roundtrip(state)
    c6_ingest(state)
    state.record("C7", "not_requested", detail="policy lowering needs an audited target (W3)")
    state.record("C8", "not_requested", detail="co-simulation connectors are planned (W4/W6)")
    c9_attest(state, run_id, replay)
    c10_report(state, run_id)
    executed = [
        Outcome(s["outcome"]) for s in state.steps.values() if s["outcome"] != "not_requested"
    ]
    outputs = [
        {"path": p.relative_to(run_dir).as_posix(), "hash": file_hash(p)}
        for p in sorted(run_dir.rglob("*"))
        if p.is_file()
    ]
    summary = {
        "run_id": run_id,
        "gnn_run_id": gnn_run_id,
        "gnn_connector": __version__,
        "created": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "config": dict(config),
        "config_hash": content_hash(dict(config)),
        "connectors": list(connectors),
        "include_planned": include_planned,
        "inputs": [{"path": str(p), "hash": file_hash(p)} for p in inputs],
        "sources": [[c, str(p)] for c, p in sources or []],
        "observations": [[c, str(p), params] for c, p, params in observations or []],
        "steps": state.steps,
        "outputs": outputs,
        "outcome": worst(executed).value,
        "wall_ms": int((time.monotonic() - started) * 1000),
    }
    if replay is not None:
        summary["gnn_run_dir"] = str(evidence_dir)
        summary["gnn_run_hash"] = evidence_hash
    state.write("summary.json", pretty_json(summary))
    return summary


def _attested_replay_hashes(path: Path) -> set[str]:
    records = AttestationLog(path).records()
    bound = [record for record in records if isinstance(record, Mapping) and "gnn_run" in record]
    if bound and (
        len(bound) != len(records) or any(verify_attestation(record) for record in bound)
    ):
        raise GNNRunEvidenceError("Stored GNN run attestations could not be verified")
    return {content_hash(record["gnn_run"]) for record in bound}


def reproduce(run_dir: Path) -> dict[str, Any]:
    """Replay a run from its summary and compare deterministic outputs by hash (SPEC 17.3)."""
    import json

    summary = json.loads((run_dir / "summary.json").read_text("utf-8"))
    changed_inputs = [
        i["path"]
        for i in summary["inputs"]
        if not Path(i["path"]).exists() or file_hash(Path(i["path"])) != i["hash"]
    ]
    if changed_inputs:
        return {"reproduced": False, "reason": "inputs changed", "inputs": changed_inputs}
    evidence_dir = None
    recorded_hash = summary.get("gnn_run_hash")
    has_binding = "gnn_run_dir" in summary or "gnn_run_hash" in summary
    log_name = "09_attest/attestations.jsonl"
    try:
        attested_hashes = _attested_replay_hashes(run_dir / log_name)
    except GNNRunEvidenceError as exc:
        return {"reproduced": False, "reason": str(exc)}
    except (OSError, ValueError):
        if has_binding:
            return {"reproduced": False, "reason": "Stored GNN run attestations could not be read"}
        attested_hashes = set()
    if has_binding or attested_hashes:
        recorded_dir = summary.get("gnn_run_dir")
        if not isinstance(recorded_dir, str) or not isinstance(recorded_hash, str):
            return {"reproduced": False, "reason": "GNN run evidence binding is incomplete"}
        has_attestations = attested_hashes or any(
            output["path"] == log_name for output in summary["outputs"]
        )
        if has_attestations and attested_hashes != {recorded_hash}:
            return {
                "reproduced": False,
                "reason": "GNN run evidence binding differs from attestations",
            }
        evidence_dir = Path(recorded_dir)
    model_paths = (
        {i["path"] for i in summary["inputs"]}
        - {p for _, p in summary["sources"]}
        - {o[1] for o in summary["observations"]}
    )
    with tempfile.TemporaryDirectory(prefix="gnn-connector-reproduce-") as tmp:
        try:
            replay = run(
                models=[Path(p) for p in sorted(model_paths)],
                connectors=summary["connectors"],
                config=summary["config"],
                sources=[(c, Path(p)) for c, p in summary["sources"]],
                observations=[(c, Path(p), prm) for c, p, prm in summary["observations"]],
                out_root=Path(tmp),
                run_id=summary["run_id"],
                gnn_run_id=summary["gnn_run_id"],
                gnn_run_dir=evidence_dir,
                _expected_gnn_run_hash=recorded_hash,
                include_planned=bool(summary.get("include_planned", False)),
            )
        except GNNRunEvidenceError as exc:
            return {"reproduced": False, "reason": str(exc)}

        def stable(outs: list[dict[str, str]]) -> dict[str, str]:
            return {
                o["path"]: o["hash"]
                for o in outs
                if not o["path"].startswith(VOLATILE) and o["path"] != "summary.json"
            }

        before, after = stable(summary["outputs"]), stable(replay["outputs"])
        shutil.rmtree(Path(tmp) / summary["run_id"], ignore_errors=True)
    differing = sorted(k for k in set(before) | set(after) if before.get(k) != after.get(k))
    return {
        "reproduced": not differing,
        "compared": len(before),
        "differing": differing,
        "fingerprint": sha256_bytes("".join(sorted(before.values())).encode()),
    }
