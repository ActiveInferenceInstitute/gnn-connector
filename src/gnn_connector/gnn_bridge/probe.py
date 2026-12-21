"""GNN bridge probe. Runs INSIDE the GNN interpreter, never in the connector process.

Contract: standard library plus the installed ``gnn`` distribution only; this
file must not import ``gnn_connector``. It is executed by path in a leased
child process and prints one JSON document (``gnn-connector/gnn-record/v1``)
on stdout.

It composes three public GNN surfaces:

* ``gnn.parsers.markdown_parser.MarkdownGNNParser`` - every declared variable,
  connection, ontology annotation and raw section;
* ``gnn.extract.pomdp_extractor.extract_pomdp_from_file`` - the headless,
  versioned (schema 1.x) extraction with canonical tensors and factor roles;
* ``gnn.render.pomdp_contract.detect_model_kinds`` - GNN's own model-kind
  classification over the extraction's typed fields (needs numpy in 5.4.x
  and 6.0.0; reported as null when unavailable);

plus GNN's two validation gates (also alone via ``--typecheck``), GNN's
serializers (``--export-format``/``--import-format``), GNN's renderers
(``--render FRAMEWORK FILE``: ``gnn.render.process_render`` for one framework,
returning GNN's verdict, artifacts and render receipt; ``--render-frameworks``)
and GNN's capability document (``--capabilities [KINDS]``: ``gnn.capabilities``,
the ``gnn-capabilities/v1`` document behind ``gnn capabilities``, with the
render admission for a model-kind set); the gates:
``gnn.parsers.basic.validate_gnn_syntax`` (the normative required-section gate,
the same one ``gnn.importers`` conformance uses) and
``GNNTypeChecker.validate_content``. Parser and extractor alone accept a file
that lacks required sections; the type checker alone accepts a file with only
ModelName and StateSpaceBlock; only both gates together match GNN compliance.

Non-deterministic parser fields (uuids, timestamps) are dropped.

GNN builds that ship ``gnn.model_record`` (one ``gnn-model-record/v1`` per
model, composing the same surfaces; GNN 6.0.0 onwards) are read through it and
the record is adapted to this probe's schema; older builds (5.4.x) are composed
here. ``--compose`` forces the composed path, so the two readers can be
compared on one installation. What a build offers is read from its modules and
its capability document, never inferred from its version number.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import re
import sys
import traceback
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any

RECORD_SCHEMA = "gnn-connector/gnn-record/v1"
DISTRIBUTION = "generalized-notation-notation"
STRUCTURED_SECTIONS = frozenset(
    {
        "GNNSection",
        "GNNVersionAndFlags",
        "ModelName",
        "ModelAnnotation",
        "StateSpaceBlock",
        "Connections",
        "InitialParameterization",
        "ActInfOntologyAnnotation",
        "ModelParameters",
    }
)


def gnn_identity() -> dict[str, Any]:
    # Use the identity the model writer actually attests. In particular, a
    # Git commit in distribution metadata need not identify an upstream build.
    try:
        from gnn.model_record import gnn_identity as model_identity
    except ImportError:
        pass  # GNN 5.4 has only the composed reader.
    else:
        return dict(model_identity())

    version = None
    commit = None
    try:
        dist = metadata.distribution(DISTRIBUTION)
        version = dist.version
        # Calendar profiles require a model-record writer. Its absence must
        # also be visible on an in-memory export that never loads a file.
        if re.fullmatch(r"[0-9]{4}", version.partition(".")[0]):
            return {"version": version, "commit": None}
        raw = dist.read_text("direct_url.json")
        if raw:
            commit = (json.loads(raw).get("vcs_info") or {}).get("commit_id")
    except metadata.PackageNotFoundError:
        pass
    if version is None:
        import gnn

        version = getattr(gnn, "__version__", None)
    return {"version": version, "commit": commit}


def declaration_brackets(raw_block: str, name: str) -> str | None:
    """Verbatim ``[...]`` text of ``name``'s StateSpaceBlock declaration."""
    for line in raw_block.splitlines():
        stripped = line.strip()
        if stripped.startswith(name + "["):
            depth = 0
            for index, char in enumerate(stripped[len(name) :], start=len(name)):
                depth += char == "["
                depth -= char == "]"
                if depth == 0:
                    return stripped[len(name) + 1 : index]
    return None


def _plain(value: Any) -> Any:
    try:
        json.dumps(value, allow_nan=False)
        return value
    except (TypeError, ValueError):
        return repr(value)


def adapt_model_record(record: dict[str, Any]) -> dict[str, Any]:
    """Map a GNN ``gnn-model-record/v1`` record onto this probe's record schema."""
    model = record.get("model") or {"name": None, "variables": [], "connections": []}
    extraction = record.get("extraction")
    typecheck_part = record.get("typecheck") or {}
    gnn = dict(record.get("gnn") or {})
    gnn["extraction_schema_version"] = (extraction or {}).get("extraction_schema_version")
    gnn["reader"] = str(record.get("schema"))
    source = record.get("source") or {}
    return {
        "schema": RECORD_SCHEMA,
        "gnn": gnn,
        "source": {"name": source.get("name"), "sha256": source.get("sha256")},
        "parse": record.get("parse"),
        "model": model,
        "extraction": extraction,
        "extraction_errors": list(record.get("extraction_errors") or []),
        "model_kinds": record.get("model_kinds"),
        "model_kinds_error": record.get("model_kinds_error"),
        "compliance": record.get("compliance"),
        "typecheck": {
            "verdict": typecheck_part.get("valid") is True,
            "raw": str(typecheck_part.get("valid")),
            "errors": sorted(typecheck_part.get("errors") or []),
            "warnings": sorted(typecheck_part.get("warnings") or []),
        },
        "ontology_resolution": record.get("ontology_resolution"),
    }


def _canonical_transitions(record: dict[str, Any]) -> dict[str, Any]:
    """Put stored transition values in CIR axis order using GNN's lossless permutation."""
    from gnn.extract.pomdp_extractor import POMDPStateSpace, canonicalize_pomdp, declared_b_order

    ext = record.get("extraction") or {}
    if record.get("extraction_errors"):
        return record
    matrices = ext.get("matrices") or {}
    original_parameters = dict(ext.get("model_parameters") or {})
    provenance = ext.get("matrix_provenance") or {}
    for name, values in matrices.items():
        if name != "B" and not name.startswith("B_"):
            continue
        # Use the per-factor declaration for named tensors. Keep the original
        # parameters for all resolutions even while producing canonical output.
        try:
            order = declared_b_order(original_parameters, name=name)
            state = POMDPStateSpace(
                num_states=ext["num_states"],
                num_observations=ext["num_observations"],
                num_actions=ext["num_actions"],
                B_matrix=values,
                matrix_provenance={"B": provenance.get(name, {})},
                model_parameters={"b_tensor_order": order},
            )
            canonical = canonicalize_pomdp(state)
        except (IndexError, KeyError, TypeError, ValueError) as error:
            record["extraction_errors"].append(f"{name}: {error}")
            continue
        info = (canonical.matrix_provenance or {}).get("B") or {}
        if info.get("stored_order") != "next_state_previous_state_action":
            continue
        matrices[name] = canonical.B_matrix
        provenance[name] = info
        ext["matrix_provenance"] = provenance
        ext["model_parameters"] = {
            **(ext.get("model_parameters") or {}),
            "b_tensor_order" + name[1:]: info["stored_order"],
        }
        if name in (ext.get("initial_parameterization") or {}):
            ext["initial_parameterization"][name] = canonical.B_matrix
        if name == "B":
            ext["B_matrix"] = canonical.B_matrix
    return record


def read(path: Path, *, compose: bool = False) -> dict[str, Any]:
    if not compose:
        try:
            from gnn.model_record import read_model
        except ImportError:
            pass
        else:
            return _canonical_transitions(adapt_model_record(read_model(path)))
    return _canonical_transitions(read_composed(path))


def read_composed(path: Path) -> dict[str, Any]:
    data = path.read_bytes()
    record: dict[str, Any] = {
        "schema": RECORD_SCHEMA,
        "gnn": {**gnn_identity(), "reader": "composed"},
        "source": {"name": path.name, "sha256": "sha256:" + hashlib.sha256(data).hexdigest()},
    }
    from gnn.parsers.markdown_parser import MarkdownGNNParser

    parsed = MarkdownGNNParser().parse_file(path)
    record["parse"] = {
        "success": bool(parsed.success),
        "errors": [str(e) for e in parsed.errors],
        "warnings": [str(w) for w in parsed.warnings],
    }
    model: dict[str, Any] = {"name": None, "variables": [], "connections": []}
    if parsed.model is not None:
        rep = parsed.model.to_dict()
        raw = rep.get("raw_sections") or {}
        block = raw.get("StateSpaceBlock", "")
        model = {
            "name": rep.get("model_name"),
            "annotation": rep.get("annotation"),
            "gnn_section": raw.get("GNNSection"),
            "version_flags": raw.get("GNNVersionAndFlags"),
            "variables": [
                {
                    "name": v["name"],
                    "var_type": v.get("var_type"),
                    "dimensions": v.get("dimensions"),
                    "data_type": v.get("data_type"),
                    "description": v.get("description"),
                    "declaration": declaration_brackets(block, v["name"]),
                }
                for v in rep.get("variables", [])
            ],
            "connections": [
                {
                    "sources": list(c.get("source_variables", [])),
                    "targets": list(c.get("target_variables", [])),
                    "type": c.get("connection_type"),
                }
                for c in rep.get("connections", [])
            ],
            "ontology": {
                m["variable_name"]: m["ontology_term"] for m in rep.get("ontology_mappings", [])
            },
            "parameters": [
                {"name": p["name"], "value": _plain(p.get("value")), "section": p.get("section")}
                for p in rep.get("parameters", [])
            ],
            # Every section the structured fields above do not carry is kept
            # verbatim (Equations, Time, Footer, Signature, custom sections
            # such as BPLBinding), so the emitter can restore it.
            "sections": {key: raw[key] for key in raw if key not in STRUCTURED_SECTIONS},
            "section_order": list(raw),
        }
    record["model"] = model

    from gnn.extract.pomdp_extractor import extract_pomdp_from_file

    extraction = None
    errors: list[str] = []
    try:
        state, problems = extract_pomdp_from_file(path, strict_validation=True, on_error="collect")
        errors = [str(p) for p in problems or []]
        if state is not None:
            extraction = state.to_dict()
    except Exception as exc:  # the probe reports, the connector decides
        errors.append(f"{type(exc).__name__}: {exc}")
    record["extraction"] = extraction
    record["extraction_errors"] = errors
    record["gnn"]["extraction_schema_version"] = (extraction or {}).get("extraction_schema_version")

    kinds = None
    kinds_error = None
    if extraction is not None:
        try:
            from gnn.render.pomdp_contract import detect_model_kinds

            # The same typed view GNN's extraction classifier reads: the
            # extractor's own ``model_kind`` stamp is not part of it.
            spec = {
                "gnn_section": model.get("gnn_section"),
                "initialparameterization": extraction.get("initial_parameterization") or {},
                "model_parameters": extraction.get("model_parameters") or {},
                "structured_pomdp": {"matrices": extraction.get("matrices") or {}},
            }
            kinds = sorted(k.value for k in detect_model_kinds(spec))
        except Exception as exc:
            kinds_error = f"{type(exc).__name__}: {exc}"
    record["model_kinds"] = kinds
    record["model_kinds_error"] = kinds_error
    record["compliance"] = compliance(path)
    record["typecheck"] = typecheck_one(path)
    record["ontology_resolution"] = resolve_ontology(model.get("ontology") or {})
    return record


def resolve_ontology(mapping: dict[str, str]) -> dict[str, Any] | None:
    """Resolve annotation labels against GNN's pinned Active Inference Ontology bridge.

    Unresolved and undeclared labels are reported as such; nothing is invented.
    Returns None when the bridge is unavailable in this GNN build.
    """
    try:
        from gnn.ontology import bridge
    except ImportError:
        return None
    index, problem = bridge.pinned_declared_index()
    status = bridge.ontology_bridge_status()
    labels = {}
    for label in sorted(set(mapping.values())):
        resolved = bridge.resolve_declared_label(label, index)
        labels[label] = {
            "status": resolved.status,
            "identifier": resolved.identifier,
            "ontology_term": resolved.ontology_term,
        }
    return {
        "release": status.get("release"),
        "sha256": status.get("sha256"),
        "pin_commit": status.get("pin_commit"),
        "verified": bool(status.get("verified")),
        "problem": problem,
        "labels": labels,
    }


def compliance(path: Path) -> dict[str, Any]:
    """GNN's normative gate: every required section present with content (sorted errors)."""
    from gnn.parsers.basic import validate_gnn_syntax

    valid, errors = validate_gnn_syntax(path)
    return {"valid": valid is True, "errors": sorted(str(e) for e in errors)}


def typecheck_one(path: Path) -> dict[str, Any]:
    """Per-content type check; clean means ``valid is True``."""
    from gnn.type_checker import GNNTypeChecker

    result = GNNTypeChecker().validate_content(
        path.read_text(encoding="utf-8"), source_name=path.name
    )
    return {
        "verdict": result.get("valid") is True,
        "raw": str(result.get("valid")),
        "errors": sorted(str(e) for e in result.get("errors") or []),
        "warnings": sorted(str(w) for w in result.get("warnings") or []),
    }


def typecheck(paths: list[Path]) -> dict[str, Any]:
    """Both gates over several files; the verdict is clean only if every file passes both."""
    if not paths:
        return {"verdict": False, "raw": "no files", "files": {}}
    files = {p.name: {"compliance": compliance(p), "typecheck": typecheck_one(p)} for p in paths}
    verdict = all(f["compliance"]["valid"] and f["typecheck"]["verdict"] for f in files.values())
    return {"verdict": verdict, "raw": str(verdict), "files": files}


# GNN formats the format connector may drive. ``markdown`` is the native
# connector's; ``pickle`` is excluded because reading it deserializes objects.
FORMAT_EXCLUDED = frozenset({"markdown", "pickle", "pnml"})
# GNN stamps parsed models with wall-clock ``created_at``/``modified_at``. GNN
# 5.4.x serializers write that parse clock; GNN 6 writes only timestamps the
# source document authored (``model.authored_timestamps``). Exports replace the
# parse clock with this fixed instant (the Unix epoch), so the same model always
# serializes to the same text on either build; authored timestamps are model
# data and stay as they are.
FIXED_INSTANT = datetime(1970, 1, 1, tzinfo=UTC)


def _gnn_format(name: str) -> Any:
    from gnn.parsers.common import GNNFormat

    fmt = GNNFormat(name)
    if fmt.value in FORMAT_EXCLUDED:
        raise ValueError(f"format {name!r} is not offered by the format connector")
    return fmt


def _model_facts(model: Any) -> dict[str, Any]:
    """Comparable, order-insensitive facts of a parsed GNN model, by field."""

    def plain(value: Any) -> str:
        return json.dumps(_plain(value), sort_keys=True)

    time = model.time_specification
    return {
        "name": model.model_name,
        "version": getattr(model, "version", None),
        "annotation": (model.annotation or "").strip(),
        "variables": sorted(
            [
                v.name,
                [str(d) for d in v.dimensions],
                # A symbolic axis such as G[π] has the same numeric placeholder as G[1].
                plain(getattr(v, "constraints", None) or {}),
                getattr(v.data_type, "value", None),
            ]
            for v in model.variables
        ),
        "descriptions": sorted([v.name, (v.description or "").strip()] for v in model.variables),
        "connections": sorted(
            [sorted(c.source_variables), sorted(c.target_variables), c.connection_type.value]
            for c in model.connections
        ),
        "parameters": sorted([p.name, plain(p.value)] for p in model.parameters),
        "parameter_sections": sorted([p.name, p.section] for p in model.parameters),
        "ontology": sorted([m.variable_name, m.ontology_term] for m in model.ontology_mappings),
        "equations": sorted((e.content or "").strip() for e in model.equations),
        "time": None
        if time is None
        else [
            time.time_type,
            time.discretization,
            time.horizon,
            getattr(time, "step_size", None),
            plain(getattr(time, "metadata", None) or {}),
        ],
        "sections": sorted(
            [key, value.strip()]
            for key, value in (model.extensions or {}).items()
            if isinstance(value, str)
        ),
    }


def fix_timestamps(model: Any) -> None:
    """Replace the parse-time ``created_at``/``modified_at`` with :data:`FIXED_INSTANT`
    (naive when GNN's stamp is naive, so the text keeps GNN's own spelling).

    A timestamp the source document authored (GNN 6 lists it in
    ``model.authored_timestamps``) is model data and is left unchanged."""
    authored = getattr(model, "authored_timestamps", None) or ()
    for attr in ("created_at", "modified_at"):
        if attr in authored:
            continue
        current = getattr(model, attr, None)
        if isinstance(current, datetime):
            stamp = (
                FIXED_INSTANT if current.tzinfo is not None else FIXED_INSTANT.replace(tzinfo=None)
            )
            setattr(model, attr, stamp)


def export_format(name: str, path: Path) -> dict[str, Any]:
    """Serialize a GNN Markdown model with GNN's own serializer for ``name``.

    The model's timestamps are fixed first; the model is then serialized twice,
    and ``deterministic`` says whether both texts agree (a serializer that
    writes the current time does not). The text is parsed back with GNN's
    parser for the same format. Compare the parsed facts before serialization
    with those recovered from the first text, so the caller reports measured loss.
    """
    from gnn.parsers.markdown_parser import MarkdownGNNParser
    from gnn.parsers.system import GNNParsingSystem

    fmt = _gnn_format(name)
    parsed = MarkdownGNNParser().parse_file(str(path))
    if not parsed.success or parsed.model is None:
        return {
            "gnn": gnn_identity(),
            "format": fmt.value,
            "text": None,
            "errors": [str(e) for e in parsed.errors],
        }
    fix_timestamps(parsed.model)
    source = _model_facts(parsed.model)
    if name == "lean":
        # Lean writes declarations in name order. A subsequent CIR import uses
        # that order for the bindings too. Align the named entries up front,
        # leaving tensor axes, connection order and the serializer's text alone.
        parsed.model.ontology_mappings.sort(key=lambda binding: binding.variable_name)
        parsed.model.parameters.sort(key=lambda param: (param.section or "", param.name))
    system = GNNParsingSystem()
    text = system.serialize(parsed.model, fmt)
    deterministic = system.serialize(parsed.model, fmt) == text
    back = system.parse_string(text, fmt)
    restored = _model_facts(back.model) if back.success and back.model is not None else None
    return {
        "gnn": gnn_identity(),
        "format": fmt.value,
        "text": text,
        "errors": [],
        "deterministic": deterministic,
        "round_trip": {
            "parsed": restored is not None,
            "errors": [str(e) for e in back.errors],
            "fields": {
                key: restored is not None and restored[key] == value
                for key, value in source.items()
            },
        },
    }


def import_format(name: str, path: Path) -> dict[str, Any]:
    """Parse ``path`` with GNN's parser for ``name`` and re-emit GNN Markdown."""
    from gnn.parsers.common import GNNFormat
    from gnn.parsers.system import GNNParsingSystem

    fmt = _gnn_format(name)
    system = GNNParsingSystem()
    parsed = system.parse_file(path, fmt)
    markdown = None
    if parsed.success and parsed.model is not None:
        markdown = system.serialize(parsed.model, GNNFormat.MARKDOWN)
    return {
        "gnn": gnn_identity(),
        "format": fmt.value,
        "parse": {
            "success": bool(parsed.success),
            "errors": [str(e) for e in parsed.errors],
            "warnings": [str(w) for w in parsed.warnings],
        },
        "markdown": markdown,
    }


def gnn_capabilities() -> dict[str, Any] | None:
    """GNN's ``gnn-capabilities/v1`` document, or None on a build without ``gnn.capabilities``."""
    try:
        from gnn.capabilities import capabilities as document
    except ImportError:
        return None
    result: dict[str, Any] = document()
    return result


def capabilities(kinds: str | None = None) -> dict[str, Any]:
    """``--capabilities [KINDS]``: GNN's capability document, as ``gnn capabilities``
    prints it, with GNN's render admission for the comma-separated model-kind set
    ``KINDS`` (``gnn capabilities --kinds``) under ``admission``.

    ``available`` is false on a GNN build that has no ``gnn.capabilities``; the
    caller then has no declared answer and must not invent one."""
    document = gnn_capabilities()
    if document is None:
        return {
            "available": False,
            "reason": "this GNN build has no gnn.capabilities",
            "gnn": gnn_identity(),
        }
    if kinds is not None:
        from gnn.capabilities import admission_document

        document["admission"] = admission_document(kinds)
    return {"available": True, "document": document}


def formats() -> dict[str, Any]:
    """Formats GNN can both parse and serialize, minus the excluded ones.

    Read from GNN's capability document when the build has one, otherwise from
    the parser registry (``GNNParsingSystem.get_supported_formats``)."""
    document = gnn_capabilities()
    if document is not None:
        declared = document["formats"]
        supported = set(declared["parse"]) & set(declared["serialize"])
        source = "capabilities"
    else:
        from gnn.parsers.system import GNNParsingSystem

        supported = {f.value for f in GNNParsingSystem().get_supported_formats()}
        source = "parsers"
    return {"formats": sorted(supported - FORMAT_EXCLUDED), "source": source}


# Keys of GNN's render receipt that change from run to run without the model changing.
RENDER_VOLATILE_KEYS = frozenset({"timestamp", "run_id", "created_at"})


def _relative(value: Any, roots: dict[str, str]) -> Any:
    """``value`` with the render's scratch directories replaced by placeholders.

    A root is replaced only where it is a whole leading path (at the start of
    the text or after a separator, and followed by ``/`` or the end), so a
    relative root such as ``output`` never rewrites a key like ``output_files``
    or a word inside GNN's messages."""
    if isinstance(value, dict):
        return {
            _relative(k, roots): _relative(v, roots)
            for k, v in value.items()
            if k not in RENDER_VOLATILE_KEYS
        }
    if isinstance(value, list):
        return [_relative(v, roots) for v in value]
    if isinstance(value, str) and roots:
        alternatives = "|".join(re.escape(r) for r in sorted(roots, key=len, reverse=True))
        pattern = rf"(?<![\w.<>/-])(?:{alternatives})(?=/|$)"
        return re.sub(pattern, lambda m: roots[m.group(0)], value)  # one pass, longest first
    return value


def render_frameworks() -> dict[str, Any]:
    """GNN's render frameworks, in its render order, with their registry descriptions.

    Read from GNN's capability document (``framework_sets.render``, with each
    framework's admitted model kinds) when the build has one, otherwise from the
    render registry."""
    document = gnn_capabilities()
    if document is not None:
        declared = document["frameworks"]
        return {
            "source": "capabilities",
            "frameworks": [
                {
                    "name": name,
                    "description": declared[name].get("description"),
                    "language": declared[name].get("language"),
                    "experimental": bool(declared[name].get("experimental")),
                    "admitted_model_kinds": list(declared[name].get("admitted_model_kinds") or []),
                }
                for name in document["framework_sets"]["render"]
            ],
        }
    from gnn.render.framework_registry import get_available_renderers, get_supported_frameworks

    renderers = get_available_renderers()
    return {
        "source": "registry",
        "frameworks": [
            {
                "name": name,
                "description": (renderers.get(name) or {}).get("description"),
                "language": (renderers.get(name) or {}).get("language"),
                "experimental": bool((renderers.get(name) or {}).get("experimental")),
            }
            for name in get_supported_frameworks()
        ],
    }


def render(framework: str, path: Path) -> dict[str, Any]:
    """Render one GNN Markdown model with GNN's Step 11 for exactly ``framework``.

    Calls ``gnn.render.process_render`` as GNN's own single-framework MCP tool
    does (``strict_framework_success=True``), then returns GNN's verdict for
    the framework (``status``: success, unsupported or failed, with its
    message), the text of every artifact its receipt lists, and the receipt
    itself with scratch paths replaced by ``<input>``/``<output>`` and the
    run's timestamps and run id removed.
    """
    import shutil
    import tempfile

    from gnn.render import process_render

    with tempfile.TemporaryDirectory(prefix="gnn-render-") as tmp:
        work = Path(tmp).resolve()
        source_dir, out_dir = work / "input", work / "output"
        source_dir.mkdir()
        source = source_dir / path.name
        shutil.copyfile(path, source)
        returned = process_render(
            target_dir=source_dir,
            output_dir=out_dir,
            verbose=False,
            frameworks=[framework],
            strict_validation=True,
            strict_framework_success=True,
        )
        summary_path = out_dir / "render_processing_summary.json"
        receipt = (
            json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
        )
        results = (receipt.get("file_results") or {}).get(str(source), {})
        verdict = (results.get("framework_results") or {}).get(framework, {})
        artifacts = []
        for item in verdict.get("output_files") or []:
            candidate = Path(item)
            if not candidate.is_absolute():
                candidate = (Path.cwd() / candidate).resolve()
            if candidate.is_file() and candidate.resolve().is_relative_to(out_dir):
                data = candidate.read_bytes()
                artifacts.append(
                    {
                        "path": str(candidate.relative_to(out_dir)),
                        "sha256": hashlib.sha256(data).hexdigest(),
                        "text": data.decode("utf-8", "replace"),
                    }
                )
        roots = {
            str(source_dir): "<input>",
            str(out_dir): "<output>",
            str(out_dir.relative_to(work)): "<output>",
        }
        with contextlib.suppress(ValueError):  # the receipt may name it relative to the cwd
            roots[str(out_dir.relative_to(Path.cwd()))] = "<output>"
        status = verdict.get("status") or (
            "success" if verdict.get("success") is True else "failed"
        )
        if status == "rendered" and verdict.get("success") is True:
            status = "success"
        response = {
            "gnn": gnn_identity(),
            "framework": framework,
            "returned": returned if isinstance(returned, (bool, int)) else str(returned),
            "status": status,
            "unsupported": bool(verdict.get("unsupported")),
            "message": _relative(verdict.get("message"), roots),
            "warnings": [_relative(str(w), roots) for w in verdict.get("warnings") or []],
            "artifacts": artifacts,
            "receipt": _relative(receipt, roots),
        }
        if status == "success":
            response["schema"] = "gnn-connector/gnn-render/v1"
        return response


def replay_run(directory: Path, run_id: str, revision: str) -> dict[str, Any]:
    """Verify retained evidence in summary mode without executing the GNN pipeline."""
    from jsonschema import Draft202012Validator
    from referencing import Registry

    identity = gnn_identity()
    if identity["commit"] != revision:
        raise ValueError("GNN run replay requires the pinned reader")

    from gnn.pipeline.receipt_schemas import receipt_schema, summary_sha256
    from gnn.pipeline.run_manifest import replay_run_manifest

    root = directory.resolve(strict=True)
    schemas: dict[str, str] = {}

    def validate(name: str, record: dict[str, Any]) -> None:
        schema = receipt_schema(name)
        validator = Draft202012Validator(schema, registry=Registry())
        failure = next(validator.iter_errors(record), None)
        if failure is not None:
            raise ValueError(f"Invalid {name} at {failure.json_path}")
        schemas[name] = schema["$id"]

    def read(relative: str) -> bytes:
        path = (root / relative).resolve(strict=True)
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError("GNN evidence must be a regular file inside the run directory")
        return path.read_bytes()

    summary_path = "00_pipeline_summary/pipeline_execution_summary.json"
    index_path = "v3_run_manifest/index.json"
    summary_bytes = read(summary_path)
    index_bytes = read(index_path)
    summary = json.loads(summary_bytes)
    index = json.loads(index_bytes)
    validate("run_summary_identity", summary)
    validate("run_manifest_index", index)
    if summary["run_id"] != run_id or summary["overall_status"] == "RUNNING":
        raise ValueError("Expected a completed GNN run with the requested ID")
    if not index["trace_integrity_ok"] or index["provenance"].get("mode") != "summary":
        raise ValueError("GNN run manifest lacks verified summary evidence")
    receipt = replay_run_manifest(root, expected_run_id=run_id)
    validate("run_replay", receipt)
    if read(summary_path) != summary_bytes or read(index_path) != index_bytes:
        raise ValueError("GNN evidence changed during replay")
    return {
        "gnn": identity,
        "schemas": schemas,
        "summary_sha256": summary_sha256(summary),
        "index_sha256": hashlib.sha256(index_bytes).hexdigest(),
        "replay": receipt,
    }


def main(argv: list[str]) -> int:
    # stdout carries exactly one JSON document; anything GNN prints goes to stderr.
    out = sys.stdout
    try:
        with contextlib.redirect_stdout(sys.stderr):
            if argv and argv[0] == "--identity":
                payload: Any = gnn_identity()
            elif argv and argv[0] == "--typecheck":
                payload = typecheck([Path(p) for p in argv[1:]])
            elif len(argv) == 4 and argv[0] == "--replay":
                payload = replay_run(Path(argv[1]), argv[2], argv[3])
            elif argv == ["--formats"]:
                payload = formats()
            elif argv == ["--render-frameworks"]:
                payload = render_frameworks()
            elif argv[:1] == ["--capabilities"] and len(argv) <= 2:
                payload = capabilities(argv[1] if len(argv) == 2 else None)
            elif len(argv) == 1:
                payload = read(Path(argv[0]))
            elif len(argv) == 2 and argv[0] == "--compose":
                payload = read(Path(argv[1]), compose=True)
            elif len(argv) == 3 and argv[0] == "--export-format":
                payload = export_format(argv[1], Path(argv[2]))
            elif len(argv) == 3 and argv[0] == "--import-format":
                payload = import_format(argv[1], Path(argv[2]))
            elif len(argv) == 3 and argv[0] == "--render":
                payload = render(argv[1], Path(argv[2]))
            else:
                print(
                    "usage: probe.py [--compose] FILE | --typecheck FILE... | --identity"
                    " | --formats | --export-format FORMAT FILE | --import-format FORMAT FILE"
                    " | --render-frameworks | --render FRAMEWORK FILE"
                    " | --capabilities [KIND,...] | --replay DIRECTORY RUN_ID REVISION"
                )
                return 64
    except Exception:
        traceback.print_exc()
        return 1
    out.write(json.dumps(payload, sort_keys=True, ensure_ascii=False) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
