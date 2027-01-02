# SPDX-FileCopyrightText: 2026 Active Inference Institute
# SPDX-License-Identifier: Apache-2.0
"""Render the public gallery from the manifest declarations and measured cases."""

from __future__ import annotations

import json
import tomllib
from collections import Counter, defaultdict
from html import escape
from pathlib import Path
from typing import TYPE_CHECKING, Any

from gnn_connector.connectors import tapaal_queries
from gnn_connector.core.hashing import file_hash, sha256_bytes
from gnn_connector.core.reader_profile import (
    CALENDAR_PROFILE,
    FORMAT_COMMIT,
    FORMAT_PROFILE,
    FORMAT_VERSION,
    qualified_calendar_reader,
)
from gnn_connector.registry.manifest import ConnectorManifest, load_manifest
from gnn_connector.runtime.tools import RunStore

if TYPE_CHECKING or __package__:
    from . import gallery_optional
    from .gallery_examples import render_examples
else:
    import gallery_optional
    from gallery_examples import render_examples

BANDIT = "examples/models/two_armed_bandit.gnn.md"
TAPAAL_RUNS = "tests/fixtures/tapaal/runs.json"
LINEARIZATION = "examples/modelica/Tank.linearization.json"
REFERENCES = "docs/manuscript/reference-readers.json"


def retained_records(root: Path) -> dict[str, str]:
    """Identify the public records used for comparison, including distributed calendar runs."""
    project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    included = project["tool"]["hatch"]["build"]["targets"]["sdist"]["only-include"]
    records = {
        REFERENCES,
        LINEARIZATION,
        TAPAAL_RUNS,
        "docs/manuscript/evidence.json",
        gallery_optional.RECORD,
    }
    records.update(
        name
        for name in included
        if Path(name).parent == Path("docs/manuscript")
        and Path(name).match("calendar-reader*.json")
    )
    return {name: file_hash(root / name) for name in sorted(records)}


def _manifests(root: Path) -> list[ConnectorManifest]:
    paths = sorted((root / "src/gnn_connector/data/manifests").glob("*.yaml"))
    entries = [load_manifest(path) for path in paths]
    if not entries or [item.id for item in entries] != [path.stem for path in paths]:
        raise ValueError("Gallery needs one matching manifest filename per connector")
    return entries


def _references(
    root: Path, report: dict[str, Any], declared: set[str]
) -> tuple[list[str], set[str]]:
    """Bind reference links to their actual input and scope without running any engine."""
    refs = json.loads((root / REFERENCES).read_bytes())
    cases = report["roundtrips"]
    lines = [
        "## Reference readers",
        "",
        "These are retained [independent checks](reference-readers.md). The gallery matches "
        "input and export hashes to the [reference receipt](manuscript/reference-readers.json). "
        "It runs neither Java engine.",
        "",
    ]
    for key, source, outputs in (
        ("sysml", "sysml.v2.text", cases["sysml.v2.text"]["stages"][1]["artifacts"]),
        ("cypher", "graphml.graph", report["exports"]["neo4j.cypher"]["artifacts"]),
    ):
        ref = refs[key]
        if (
            ref["input"] != cases[source]["fixture"]
            or "sha256:" + ref["input_sha256"] != cases[source]["input"][0]["hash"]
            or "sha256:" + ref["export_sha256"] != outputs[0]["hash"]
        ):
            raise ValueError(f"{key} reference does not describe the gallery input and export")
        lines.append(f"- **{ref['reference']}** checked {ref['scope']}.")
    lines += [
        "",
        "The following calendar reader receipts record exports of the same bandit. Each link "
        "identifies a separately qualified revision. The [calendar check]"
        "(../scripts/check_calendar_reader.py) compares first exports and their losses. "
        "It checks the Markdown producer line separately because these records used "
        "Connector `2026.12.12`.",
        "",
    ]
    revisions = set()
    measured: set[str] = set()
    for path in sorted(map(Path, report["retained_records"])):
        if not path.match("docs/manuscript/calendar-reader*.json"):
            continue
        data = json.loads((root / path).read_bytes())
        reader = data["reader"]
        commit = reader["commit"]
        if (
            data["fixture"] != BANDIT
            or data["input_sha256"] != file_hash(root / BANDIT)
            or data["profile"] != CALENDAR_PROFILE
            or not qualified_calendar_reader(reader["version"], commit)
            or commit in revisions
            or not data["exports"]
            or not set(data["exports"]) <= declared
            or any(
                x["outcome"] not in {"ok", "ok_with_warnings"} or not x["artifacts"]
                for x in data["exports"].values()
            )
        ):
            raise ValueError(f"Unexpected calendar reader evidence in {path}")
        revisions.add(commit)
        measured.update(data["exports"])
        lines.append(f"- [{reader['version']} at `{commit}`](manuscript/{path.name})")
    if not revisions:
        raise ValueError("No distributed calendar reader receipts")
    exports = ", ".join(f"`{name}`" for name in sorted(measured))
    lines.extend(
        [
            "",
            f"Recorded exports include {exports}.",
            "",
            f"The separate [format check](../scripts/check_gnn_formats.py) requires "
            f"the `{FORMAT_PROFILE}` reader `{FORMAT_VERSION}` at `{FORMAT_COMMIT}`. "
            "It uses the bandit, [desk controls](../tests/corpus/gnn/desk_controls.gnn.md) "
            "and [instrument needles](../tests/corpus/gnn/instrument_needles.gnn.md). "
            "This gallery does not run that reader.",
        ]
    )
    return lines, measured


def _losses(stage: dict[str, Any]) -> str:
    return (
        ", ".join(
            f"`{code}`" + (f" × {count}" if count > 1 else "")
            for code, count in Counter(stage["loss_codes"]).items()
        )
        or "None recorded"
    )


def _optional(root: Path, evidence: dict[str, list[str]]) -> list[str]:
    """Report only validated records. A native check never probes these interpreters."""
    cases = gallery_optional.read_record(root)
    labels = {
        "spm.mdp": "L2 MAT round trip",
        "arviz.posterior": "Posterior ingest",
        "gymnasium.env": "Import and step",
        "pettingzoo.env": "Import and joint step",
    }
    lines = [
        "## Optional Python tools",
        "",
        f"The [separate record](../{gallery_optional.RECORD}) contains the results below. "
        "`./run.sh gallery --check` checks the record and its input descriptions without "
        "running these tools. "
        "The [example code](../scripts/gallery_optional.py) fixes all inputs and actions.",
        "",
        "The two-state coin can stay put or turn over. Its reading is correct 7/8 of the time. "
        "SciPy writes the decision model to MAT v5 and reads it back. The L2 comparison "
        "covers the projected tensors, labels, controls and horizon. No MATLAB or SPM code runs.",
        "",
        "The NetCDF example uses two chains of four hand-chosen probability pairs. "
        "Ingest maps `posterior/coin` to `D` and writes a summary. The copied CIR changes "
        "from the original prior `[0.5, 0.5]` to "
        f"`{cases['arviz.posterior']['mean']}`. This checks the update and leaves the input "
        "unchanged. It supplies no evidence of sampler convergence.",
        "",
        "Both simulations use seed 17 without rendering. In `FrozenLake-v1` with slipping "
        "disabled, action 2 moves from observation 0 to 1, as predicted by `B[1, 0, 2] = 1`. "
        "In `rps_v2`, each agent controls its own action. Actions 0 and 1 give rewards −1 "
        "and +1 in simulation. The imported graph omits the reward rule and dynamics. "
        "Each reset and step returns data and a trajectory hash without a file or loss report.",
        "",
        "| Connector | Tool version | Stage | Outcome | Loss codes |",
        "| --- | --- | --- | --- | --- |",
    ]
    packages = []
    for name, label in labels.items():
        case = cases[name]
        tool = case["tool"]
        packages.append(f"{tool['distribution']}=={tool['version']}")
        evidence[name].append(f"[{label}](#optional-python-tools)")
        for stage in case["stages"]:
            operation = "reset" if stage.get("request", {}).get("reset") else stage["operation"]
            losses = _losses(stage) if "loss_report" in stage else "No report"
            lines.append(
                f"| `{name}` | {tool['distribution']} `{tool['version']}` | {operation} | "
                f"`{stage['outcome']}` | {losses} |"
            )
    lines += [
        "",
        "### Replay an optional example",
        "",
        "After setup, point the matching variable below at the absolute `bin/python` of a "
        "separate trusted environment with the listed version. The gallery checks the package "
        "version reported by that interpreter. These optional tools have no project pin files. "
        "The replay installs no optional packages and needs no GNN reader.",
        "",
        "```sh",
        "export GNN_CONNECTOR_SPM=/path/to/spm/bin/python",
        "UV_OFFLINE=1 ./run.sh gallery --optional spm.mdp --check",
        "```",
        "",
        "Use `GNN_CONNECTOR_ARVIZ` for `arviz.posterior`, `GNN_CONNECTOR_GYMNASIUM` for "
        "`gymnasium.env` and `GNN_CONNECTOR_PETTINGZOO` for `pettingzoo.env`. "
        "A missing tool or different version fails the command. Omit `--check` for JSON or "
        "replace it with `--include-models` to inspect the actual input and output files, "
        "graphs and loss reports by digest in `models`.",
        "",
        "To replay all four together, start with a local Python 3.13.17 and set `WHEELS` "
        "to a trusted directory of compatible wheels for the packages below. This is the "
        "combination used on macOS arm64. PettingZoo imports pygame-ce even without rendering. "
        "Different binary builds can change file digests, which `--check` compares exactly.",
        "",
        "```sh",
        "work=$(mktemp -d)",
        'uv venv --offline --python 3.13.17 "$work/tools"',
        'py="$work/tools/bin/python"',
        'uv pip install --offline --no-index --find-links "${WHEELS:?}" --python "$py" \\',
        f"  --only-binary :all: {' '.join(packages)} \\",
        "  numpy==2.5.5 pygame-ce==2.5.8 cftime==1.6.7 certifi==2026.11.20 \\",
        "  cloudpickle==3.1.3 farama-notifications==0.0.6 \\",
        "  packaging==26.4 typing-extensions==4.16.0",
        'export GNN_CONNECTOR_SPM="$py" GNN_CONNECTOR_ARVIZ="$py"',
        'export GNN_CONNECTOR_GYMNASIUM="$py" GNN_CONNECTOR_PETTINGZOO="$py"',
        "UV_OFFLINE=1 ./run.sh gallery --optional all --check",
        "```",
    ]
    return lines


def _recorded_queries(root: Path, report: dict[str, Any]) -> list[str]:
    """Match each plain export to a recorded net and query pair, including the bound."""
    store = RunStore.load(root / TAPAAL_RUNS, "tapaal")
    pin = tapaal_queries.PIN
    platform = store.extra["platform"]
    version = f"{pin['engine']} {pin['version']}"
    bound = tapaal_queries.DEFAULT_BOUND

    def recorded(argv: tuple[str, ...], inputs: tuple[tuple[str, str], ...] = ()) -> str:
        runs = [run for run in store.runs if run.argv == argv and run.inputs == inputs]
        if len(runs) != 1 or runs[0].exit_code != 0 or runs[0].stderr or runs[0].stdin is not None:
            raise ValueError(f"Missing or ambiguous VerifyTAPN record for {inputs}")
        return runs[0].stdout

    digest = "sha256:" + pin["platforms"][platform]["sha256"]
    banner = recorded(("{tool}", "--version")).splitlines()
    if store.extra["executable_sha256"] != digest or banner != [version, "Licensed under GPLv2."]:
        raise ValueError("VerifyTAPN identity differs from its pin")
    parcel = report["parcel"]
    order = report["roundtrips"]["bpmn.process"]
    lines = [
        "## Recorded timed queries",
        "",
        f"Importing [parcel.pnml](../{parcel['fixture']}) with `pnml.petri` returned "
        f"`{parcel['import']}` with {parcel['cir']['nodes']} nodes and "
        f"{parcel['cir']['edges']} edges. The delivery takes exactly two time units.",
        "",
        f"The gallery matches each net and query to a [recorded {version} run](../{TAPAAL_RUNS}) "
        f"on `{platform}` with a bound of {bound} tokens. No solver runs during replay. "
        "A deadline miss means some run can remain busy strictly past the deadline.",
        "",
        "| Input | Deadline | Can complete | Can miss deadline | Export | Export losses |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for source, cases in ((parcel, parcel["exports"]), (order, [report["targets"]["tapaal.net"]])):
        item = source["input"][0]
        if store.extra["sources"][item["name"]] != item["hash"]:
            raise ValueError("VerifyTAPN record uses a different source")
        for case in cases:
            files = {a["name"]: a["hash"] for a in case["artifacts"]}
            answers = []
            for name in ("completion.q", "deadline.q"):
                inputs = (("model.xml", files["model.xml"]), (name, files[name]))
                argv = ("{tool}", "-k", str(bound), "{input0}", "{input1}")
                answer = tapaal_queries.parse_report(recorded(argv, inputs), name, bound)
                if answer is None:
                    raise ValueError("Inconclusive VerifyTAPN record")
                answers.append(str(answer[0]).lower())
            lines.append(
                f"| `{item['name']}` | {case['params']['deadline']} | {' | '.join(answers)} | "
                f"`{case['export']}` | {_losses(case)} |"
            )
    return lines


def _case(connector: str, case: dict[str, Any]) -> list[str]:
    cir = case["cir"]
    lines = [
        f"### `{connector}`",
        "",
        f"[{case['input'][0]['name']}](../{case['fixture']}) · "
        f"{cir['nodes']} nodes and {cir['edges']} edges · "
        f"{case['level']} with {len(case['differences'])} differences",
        "",
        f"Input CIR `{cir['graph_id']}`",
        "",
        "| Step | Outcome | Loss codes |",
        "| --- | --- | --- |",
    ]
    if case.get("gnn_validated"):
        lines.append(f"| Pinned GNN import | `{case['import']}` | {_losses(case)} |")
    for stage in case["stages"]:
        lines.append(f"| {stage['operation']} | `{stage['outcome']}` | {_losses(stage)} |")
    if "gnn_export" in case:
        emitted = case["gnn_export"]
        lines.append(f"| Separate GNN export | `{emitted['outcome']}` | {_losses(emitted)} |")
        if emitted["unspecified"]:
            names = ", ".join(f"`{name}`" for name in emitted["unspecified"])
            lines.extend(["", f"The GNN projection leaves {names} unspecified."])
        if emitted["completion_required"]:
            lines.extend(["", "To complete the model, supply the following information.", ""])
            for missing in emitted["completion_required"]:
                name, separator, description = missing.partition(": ")
                item = f"`{name}` — {description}" if separator else missing
                lines.append(f"- {item}")
    return lines


def _reader_cases(report: dict[str, Any]) -> list[str]:
    cases = report["reader_cases"]
    if cases["input"] != report["roundtrips"]["jani.model"]["input"]:
        raise ValueError("Pinned examples differ from the bandit input")
    lines = [
        "### Format and render checks",
        "",
        "The pinned reader imported the first file emitted for each format. Both serializers "
        "produced deterministic bytes. The Lean comparison failed on variable declarations.",
        "",
        "| Format | Comparison | Level | Export losses | Import losses |",
        "| --- | --- | --- | --- | --- |",
    ]
    for fmt, passed in (("json", True), ("lean", False)):
        case = cases["gnn.format"][fmt]
        first, restored = case["stages"]
        artifact = first["artifacts"][0]
        if (
            case["pass"] is not passed
            or case["outcome"] != ("ok" if passed else "failed")
            or [d["field"] for d in case["differences"]] != ([] if passed else ["variables"])
            or not case["gnn_validated"]
            or not case["deterministic"]
            or case["reimported"] != [{"name": artifact["name"], "hash": artifact["hash"]}]
        ):
            raise ValueError(f"Unexpected pinned {fmt} comparison")
        lines.append(
            f"| `{fmt}` | `{case['outcome']}` | `{case['level']}` | "
            f"{_losses(first)} | {_losses(restored)} |"
        )
    stan = cases["gnn.render"]
    if stan["framework"] != "stan" or not stan["receipt_matches_artifacts"]:
        raise ValueError("Unverified Stan receipt")
    lines.extend(
        [
            "",
            f"The Stan export returned `{stan['outcome']}`. Its receipt matches the emitted "
            "Markdown source and generated files. The gallery does not compile, run or assess "
            "the numerical accuracy of the generated code.",
        ]
    )
    return lines


def _evidence(
    report: dict[str, Any], native: list[str], calendar_exports: set[str]
) -> dict[str, list[str]]:
    """Link only the cases actually measured here or matched to a separate record."""
    cases = report["roundtrips"]
    evidence: dict[str, list[str]] = defaultdict(list)
    for name in native:
        evidence[name].append(f"[{cases[name]['level']} round trip](#native-round-trips)")
    for name in report["exports"]:
        evidence[name].append("[Export](#one-way-exports)")
    for name in calendar_exports:
        evidence[name].append("[Calendar record](#reference-readers)")
    for name in ("sysml.v2.text", "neo4j.cypher"):
        evidence[name].append("[Reference](#reference-readers)")
    evidence["gnn.model"] += ["[Projection](#native-round-trips)", "[Pinned input](#pinned-reader)"]
    evidence["gnn.format"].append("[JSON pass, Lean failure](#format-and-render-checks)")
    evidence["gnn.render"].append("[Stan receipt](#format-and-render-checks)")
    evidence["jani.model"].append(f"[{cases['jani.model']['level']} round trip](#pinned-reader)")
    evidence["eventb.machine"].append("[Structural check](#one-way-exports)")
    evidence["tapaal.net"] += [
        "[XML check, queries unavailable](#one-way-exports)",
        "[Query record](#recorded-timed-queries)",
    ]
    evidence["pnml.petri"].append("[Import](#recorded-timed-queries)")
    evidence["prism.export"].append("[Tool unavailable](#control-cases)")
    evidence["modelica.linearize"] += [
        "[Source only](#control-cases)",
        f"[Compiler record](../{LINEARIZATION})",
    ]
    evidence["dot.graph"].append("[Refusal](#control-cases)")
    evidence["storm.check"].append("[Admission only](#control-cases)")
    return evidence


def _one_way(report: dict[str, Any]) -> list[str]:
    targets = report["targets"]
    lines = [
        "## One-way exports",
        "",
        "Each export starts with the input CIR above. Check the export and target separately.",
        "",
        "| Source | Target | Export | Target check | Export losses |",
        "| --- | --- | --- | --- | --- |",
    ]
    for name, case in sorted(report["exports"].items()):
        check = case.get("validation", "No engine run")
        lines.append(
            f"| `{case['source']}` | `{name}` | `{case['outcome']}` | {check} | {_losses(case)} |"
        )
    for name in ("eventb.machine", "tapaal.net"):
        case = targets[name]
        lines.append(
            f"| `{case['source']}` | `{name}` | `{case['export']}` | "
            f"Structure valid, `{case['outcome']}` | {_losses(case)} |"
        )
    timed = targets["tapaal.net"]
    return [
        *lines,
        "",
        f"The Event-B check reads `{targets['eventb.machine']['input'][0]['name']}`. "
        "It checks project links and XML structure and discharges no proof obligations. "
        "The TAPAAL net has "
        f"{timed['structure']['timed_arcs']} timed arcs and a deadline query for "
        f"{timed['params']['deadline']} time units. A single XML check gives no query verdict.",
        "",
    ]


def _controls(root: Path, report: dict[str, Any]) -> list[str]:
    limit, storm = report["controls"]["dot.graph"], report["controls"]["storm.check"]
    model = report["modelica"]
    linearization = json.loads((root / LINEARIZATION).read_bytes())
    if linearization["source_hash"] != model["input"][0]["hash"]:
        raise ValueError("The retained linearization uses a different Modelica source")
    return [
        "## Control cases",
        "",
        f"- GraphML to DOT estimated {limit['estimate']} nodes against a "
        f"limit of {limit['max_nodes']}. The export returned `{limit['outcome']}` "
        f"with {len(limit['artifacts'])} artifacts.",
        f"- Scanning [{model['input'][0]['name']}](../{model['fixture']}) with "
        f"`structure_only=true` produced {model['cir']['nodes']} nodes and "
        f"reported {_losses(model)}. With OpenModelica disabled, linearization returned "
        f"`{model['linearization']}`. The source projection contains no dynamics. The "
        f"[separate {linearization['compiler']} measurement]"
        f"(../{LINEARIZATION}) uses the same input bytes.",
        "- The PRISM export includes a model and properties. With PRISM disabled, validation "
        f"returned `{report['exports']['prism.export']['validation']}`.",
        f"- With Storm disabled, admission returned `{storm['disabled']}`. "
        f"Requesting JANI for a POMDP returned `{storm['jani_pomdp']}`. No solver ran.",
        "",
        "## Separate checks",
        "",
        "These checks live in the source checkout. They do not run in the gallery.",
        "",
        "- The optional Storm controls in `tests/contract/test_storm.py` and the Rodin "
        "feasibility checks in `scripts/check_eventb.py` require separate installations. "
        "See `docs/connectors/README.md` for their commands and limits.",
        "- `tests/contract/test_local_inputs.py` covers local OPC UA NodeSet files. "
        "`tests/contract/test_opcua_observe.py` checks admission for a local simulation. "
        "Live observation requires separate S1 permission and a loopback allowlist entry.",
        "- `tests/contract/test_darwincore.py` compares a local occurrence archive with "
        "synthetic GBIF responses in memory. A live GBIF request requires separate permission. "
        "The gallery ingests a local archive of fictional occurrences and makes no requests.",
        "",
    ]


def _index(manifests: list[ConnectorManifest], evidence: dict[str, list[str]]) -> list[str]:
    lines = [
        "## Connector index",
        "",
        "IDs link to manifests. The descriptions, status, directions and `upstream.verified` "
        "flags come from those declarations. A true flag refers to the upstream source. "
        "Only the last column describes checks for this gallery. "
        "Unmeasured connectors can have tests elsewhere.",
        "",
        "| Connector | Family | Status | Directions | `upstream.verified` | Evidence |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for m in manifests:
        reference = m.data["upstream"].get("verified")
        flag = "—" if reference is None else str(reference).lower()
        links = " · ".join(evidence.get(m.id, [])) or "Unmeasured"
        if m.id in {
            "opcua.nodeset",
            "opcua.observe",
            "darwincore.occ",
            "gbif.occ",
            "eventb.machine",
            "storm.check",
        }:
            links += " · [Separate tests](#separate-checks)"
        name = escape(" ".join(m.data["display_name"].split()), quote=False).replace("|", "&#124;")
        lines.append(
            f"| [`{m.id}`](../src/gnn_connector/data/manifests/{m.id}.yaml) · {name} | "
            f"{m.family} | {m.status} | {', '.join(m.directions)} | {flag} | {links} |"
        )
    return lines


def render(root: Path, report: dict[str, Any], digest: str) -> str:
    manifests = _manifests(root)
    declared = {
        m.id for m in manifests if CALENDAR_PROFILE in m.data.get("gnn", {}).get("profiles", [])
    }
    references, calendar_exports = _references(root, report, declared)
    cases = report["roundtrips"]
    targets = report["targets"]
    reader = report["reader"]
    native = sorted(set(cases) - {"jani.model"})
    experimental = sum(m.status == "experimental" for m in manifests)
    evidence = _evidence(report, native, calendar_exports)
    examples, links = render_examples(root, report, _losses)
    for name, link in links.items():
        evidence[name].append(link)
    optional = _optional(root, evidence)
    if unknown := set(evidence) - {m.id for m in manifests}:
        raise ValueError(f"Missing gallery manifests for {sorted(unknown)}")

    # REUSE also scans Python string literals. Compose the page's tags only when rendering.
    spdx = "SPDX-"
    lines = [
        f"<!-- {spdx}FileCopyrightText: 2026 Active Inference Institute -->",
        f"<!-- {spdx}License-Identifier: CC-BY-4.0 -->",
        "<!-- Generated by ./run.sh gallery --gnn --write -->",
        "",
        "# Connector gallery index",
        "",
        f"Connector `{report['connector_version']}` has {len(manifests)} manifests. "
        f"{'All' if experimental == len(manifests) else experimental} are marked experimental. "
        f"The gallery compares {len(native)} native round trips and projects their inputs "
        f"to GNN. It measures {len(links)} more local examples and tests the bandit "
        "in JANI, JSON and Lean with a pinned GNN reader. "
        "Separate records cover optional Python tools. Other checks cover individual exports, "
        "declarations and admission decisions. "
        f"The [index](#connector-index) links {len(evidence)} entries to cases or controls "
        f"and marks **{len(manifests) - len(evidence)} unmeasured**. "
        "Each result applies only to the named operation and input.",
        "",
        "[Native round trips](#native-round-trips) · [Local examples](#local-examples) · "
        "[Optional Python tools](#optional-python-tools) · "
        "[One-way exports](#one-way-exports) · "
        "[Timed queries](#recorded-timed-queries) · [Controls](#control-cases) · "
        "[Pinned reader](#pinned-reader) · "
        "[Reference readers](#reference-readers)",
        "",
        "## Replay and inspect",
        "",
        "After `./run.sh setup` in a checkout, use `./run.sh gallery --check` for native "
        "replay and a comparison with the retained reader record. Run `./run.sh gnn-env` "
        "and `./run.sh gnn` before `./run.sh gallery --gnn --check` to repeat the bandit "
        "measurement too. Regenerate both files with `./run.sh gallery --gnn --write`.",
        "",
        "With the package installed, run the [replay script](../scripts/connector_gallery.py) "
        "and [index generator](../scripts/gallery_index.py) from the extracted source "
        "distribution with `python scripts/connector_gallery.py --check`. In a wheel installation, "
        "`gnn-connector describe ID` shows the installed declaration.",
        "",
        "The [JSON report](gallery-evidence.json) records input hashes, connector intermediate "
        "representation (CIR) identifiers, stage losses and artifact hashes. "
        "`retained_records` identifies the separate measurements by path and hash. "
        f"The report's digest is `{digest}`.",
        "",
        "Run `./run.sh gallery --include-models` to inspect the actual models. "
        "Add `--gnn` to include JANI, the format comparisons and Stan files.",
        "",
        "- Look up inputs, exports and sidecars in `models.files` by file hash. "
        "Each file gives its `encoding` (`utf-8` or `base64`) and `data`.",
        "- Look up `models.cir` by the input graph ID or a stage's `cir_graph_id`. "
        "For round trips the gallery reimports each primary export and checks the final graph ID. "
        "The CIR includes hashed content and omits run provenance.",
        "- Look up `models.loss_reports` by `loss_report` to see each loss's severity, "
        "detail and any recovery information.",
        "",
        "For example, print the GNN Markdown projected from the order process.",
        "",
        "```sh",
        "./run.sh gallery --include-models | uv run --frozen python -c '",
        "import json, sys",
        "report = json.load(sys.stdin)",
        'case = report["roundtrips"]["bpmn.process"]',
        'key = case["gnn_export"]["artifacts"][0]["hash"]',
        'print(report["models"]["files"][key]["data"], end="")',
        "'",
        "```",
        "",
        "## Native round trips",
        "",
        "L1 compares structure after the first import. Losses can occur before comparison. "
        "Each final row shows a separate GNN Markdown projection with the reader disabled "
        "(`GC-GNN-020`). These models may need completion before use. See the "
        "[DOT and GraphML excerpts](gallery.md).",
    ]
    for name in native:
        lines.extend(["", *_case(name, cases[name])])
    comparison = targets["jani.model"]["comparison"]
    lines += [
        "",
        *examples,
        "",
        *optional,
        "",
        *_one_way(report),
        *_recorded_queries(root, report),
        "",
        *_controls(root, report),
        "## Pinned reader",
        "",
        f"GNN `{reader['version']}` at `{reader['commit']}` read the original bandit. "
        f"The JANI check compared {comparison['rows']} transition rows across "
        f"{comparison['states']} states exactly. The comparison excludes properties and "
        "does not establish policy or behavioral equivalence.",
        "",
        *_case("jani.model", cases["jani.model"]),
        "",
        *_reader_cases(report),
        "",
        *references,
        "",
        *_index(manifests, evidence),
    ]
    return "\n".join([*lines, ""])


EVIDENCE_PRODUCER = "2026.12.16"
# The four native round-trip GNN exports are byte-identical to EVIDENCE_PRODUCER
# except for the two emitter version banners ("Emitted by gnn-connector <ver> "
# and "emitted by gnn-connector <ver>."). Map only the exact verified 2027.1.1
# digests back to their archived 2026.12.16 digests when replaying without --write.
RETAINED_GNN_EXPORT_HASHES = {
    "bpmn.process": (
        "sha256:b63ca51c94d803ceb14c6310b1bfcf430003d4d5e0d6a1fa187f8b8cfe407577",
        "sha256:e672a5e9ac901c7a2ca60abccd20cae940fd4b8064be777881d2f490cd890e25",
    ),
    "dot.graph": (
        "sha256:67f7d15a985e29a894b13d4714556b3db5cc0af009c565b4e35bd26ddbdad472",
        "sha256:be90d2b33a00912b0f6590e7994c78e1055fae05e208ed143a87522405592d13",
    ),
    "graphml.graph": (
        "sha256:27285bc1e29ddf1674724eb9bc712c8f63b5a245150c09a876e2c3c16297145c",
        "sha256:958d2fa8a64496224910359f710e20ab421100b681893bad645231928f74d007",
    ),
    "sysml.v2.text": (
        "sha256:a88f503e3af779f19cfc791d7803153276a12bfdb2feac9c7c2369f70fa97a1d",
        "sha256:2b40ee82024ecbeaee6555667efc33d2cfeae3331f11d8da50c9117001305fe3",
    ),
}


def update(root: Path, report: dict[str, Any], *, write: bool = False) -> None:
    evidence = root / "docs/gallery-evidence.json"
    page = root / "docs/gallery-index.md"
    if "reader" not in report:
        if write:
            raise ValueError("Cannot write the gallery without replaying the pinned reader")
        retained = json.loads(evidence.read_bytes())
        report = {**report, "reader": retained["reader"], "reader_cases": retained["reader_cases"]}
        if retained.get("connector_version") == EVIDENCE_PRODUCER:
            report["connector_version"] = EVIDENCE_PRODUCER
            roundtrips = dict(report["roundtrips"])
            for cid, (live_hash, archived_hash) in RETAINED_GNN_EXPORT_HASHES.items():
                case = roundtrips.get(cid)
                if case and case["gnn_export"]["artifacts"][0]["hash"] == live_hash:
                    case = {
                        **case,
                        "gnn_export": {
                            **case["gnn_export"],
                            "artifacts": [
                                {**case["gnn_export"]["artifacts"][0], "hash": archived_hash},
                                *case["gnn_export"]["artifacts"][1:],
                            ],
                        },
                    }
                    roundtrips[cid] = case
            report["roundtrips"] = roundtrips
        for key in ("roundtrips", "targets"):
            report[key] = {**report[key], "jani.model": retained[key]["jani.model"]}
    if report["retained_records"] != retained_records(root):
        raise ValueError("Gallery references differ from the distributed records")
    bandit = report["roundtrips"]["jani.model"]
    target = report["targets"]["jani.model"]
    if (
        bandit["fixture"] != BANDIT
        or bandit["input"][0]["hash"] != file_hash(root / BANDIT)
        or not bandit["gnn_validated"]
        or not bandit["pass"]
        or bandit["differences"]
        or target["outcome"] != "ok"
        or target["input"] != bandit["stages"][0]["artifacts"]
        or target["comparison"]["mismatches"]
        or not target["comparison"]["equal"]
        or not target["comparison"]["exact"]
    ):
        raise ValueError("Gallery bandit evidence does not match the input or JANI comparison")
    pin_path = root / ".github/gnn-pin.json"
    # Python sdists intentionally omit GitHub metadata. Source checkouts and Git archives
    # include run.sh and must retain the matching reader pin.
    if pin_path.is_file() or (root / "run.sh").is_file():
        pin = json.loads(pin_path.read_bytes())
        if report["reader"] != {"version": pin["tag"].removeprefix("v"), "commit": pin["commit"]}:
            raise ValueError("Gallery reader differs from the pinned revision")
    payload = (json.dumps(report, indent=2, sort_keys=True) + "\n").encode()
    markdown = render(root, report, sha256_bytes(payload)).encode()
    for path, data in ((evidence, payload), (page, markdown)):
        if write:
            path.write_bytes(data)
        elif not path.is_file() or path.read_bytes() != data:
            raise ValueError(f"Stale {path.name}. Reproduce with ./run.sh gallery --gnn --write")
