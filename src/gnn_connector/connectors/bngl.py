"""``bngl.model``: BioNetGen rule-based models through their generated reaction network (#124).

BNGL rules stand for a reaction network that BioNetGen generates. Import:

1. reads the BNGL text in this process only to keep the model blocks
   (``parameters``, ``compartments``, ``molecule types``, ``seed species``,
   ``observables``, ``functions``, ``reaction rules``); actions are dropped:
   BNG2.pl evaluates action lines as Perl, so the connector writes the only
   two actions itself, ``generate_network({overwrite=>1,max_iter=>N,
   max_agg=>M})`` and ``writeSBML()``. Lines with characters outside the BNGL
   alphabet (quotes, ``$``, backslashes, semicolons, backquotes) are refused;
2. runs the pinned BNG2.pl (BioNetGen 2.9.3, ``.tools/bngl``) in a lease,
   which writes the network (``model.net``) and its SBML Level 2 Version 3
   (``model_sbml.xml``);
3. imports that SBML through ``sbml.model`` (libSBML converts it to Level 3;
   the ODE is linearized by the shared service): generated species are the
   states, and by default the BNGL observables (SBML assignment rules over the
   species) are the observations.

The rules, molecule types and patterns are not part of the GNN model
(``LOSS-BNGL-RULES``); everything ``sbml.model`` reports is reported too.
"""

from __future__ import annotations

import re
from pathlib import Path

from gnn_connector.connectors.base import Connector, Options, Source
from gnn_connector.core.diagnostics import Span, error
from gnn_connector.core.loss import LossItem, LossReport, LossSeverity
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.results import Artifact, OperationResult
from gnn_connector.runtime import tools

TOOL = "bngl"
MODEL_FILE = "model.bngl"
NET_FILE = "model.net"
SBML_FILE = "model_sbml.xml"
MAX_BYTES = 1024 * 1024
MAX_LINES = 20_000
MAX_ITER = 1000
MAX_AGG = 1_000_000_000
DEFAULT_ITER = 100
MAX_SPECIES = 2000
# The order BNG2.pl expects (parameters before the blocks that use them).
BLOCKS = (
    "parameters",
    "compartments",
    "molecule types",
    "seed species",
    "observables",
    "functions",
    "reaction rules",
)
ALIASES = {"species": "seed species"}
UNSUPPORTED = ("energy patterns", "population types", "population maps")
DROPPED = ("actions",)
_BEGIN = re.compile(r"^begin\s+([a-z][a-z ]*?)\s*$")
_END = re.compile(r"^end\s+([a-z][a-z ]*?)\s*$")
_SAFE = re.compile(r"^[A-Za-z0-9_ \t.,:()\[\]!~?%+\-*/^<>=@&|]*$")
SBML_OPTIONS = (
    "dt",
    "operating_point",
    "x0",
    "inputs",
    "outputs",
    "process_noise",
    "process_noise_kind",
    "observation_noise",
    "prior_cov",
    "noise_basis",
    "validity_radius",
    "validity_horizon",
    "tool_checks",
)


class BnglError(ValueError):
    def __init__(self, message: str, line: int | None = None, outcome: Outcome = Outcome.FAILED):
        super().__init__(f"line {line}: {message}" if line else message)
        self.line = line
        self.outcome = outcome


def read_blocks(text: str) -> tuple[dict[str, list[str]], list[str]]:
    """The model blocks (in BNG2.pl's order) and what was dropped (actions, comments aside)."""
    lines = text.splitlines()
    if len(lines) > MAX_LINES:
        raise BnglError(f"more than {MAX_LINES} lines", outcome=Outcome.REFUSED)
    joined: list[tuple[int, str]] = []
    pending = ""
    start = 0
    for number, raw in enumerate(lines, start=1):
        line = raw.split("#", 1)[0].rstrip()
        if not pending:
            start = number
        if line.endswith("\\"):
            pending += line[:-1] + " "
            continue
        joined.append((start, (pending + line).strip()))
        pending = ""
    if pending:
        joined.append((start, pending.strip()))
    blocks: dict[str, list[str]] = {}
    dropped: list[str] = []
    current: str | None = None
    for number, line in joined:
        if not line:
            continue
        begin, end = _BEGIN.match(line), _END.match(line)
        if begin:
            name = ALIASES.get(begin[1], begin[1])
            if name == "model":
                continue
            if current is not None:
                raise BnglError(f"'begin {begin[1]}' inside '{current}'", number)
            if name in UNSUPPORTED:
                raise BnglError(f"{name} blocks", number, Outcome.UNSUPPORTED)
            if name not in BLOCKS and name not in DROPPED:
                raise BnglError(f"unknown block '{begin[1]}'", number)
            current = name
            if name in DROPPED:
                dropped.append(name)
            blocks.setdefault(name, [])
            continue
        if end:
            name = ALIASES.get(end[1], end[1])
            if name == "model":
                continue
            if name != current:
                raise BnglError(f"'end {end[1]}' closes no open block", number)
            current = None
            continue
        if current is None:
            dropped.append(line.split("(", 1)[0].strip() or line[:20])
            continue
        if current in DROPPED:
            continue
        if not _SAFE.match(line):
            raise BnglError(
                f"characters outside the BNGL alphabet in {current}: {line[:60]!r}", number
            )
        blocks[current].append(line)
    if current is not None:
        raise BnglError(f"block '{current}' is not closed")
    blocks.pop("actions", None)
    if not blocks.get("reaction rules"):
        raise BnglError("no reaction rules")
    if not blocks.get("seed species"):
        raise BnglError("no seed species")
    return blocks, dropped


def sanitized(blocks: dict[str, list[str]], max_iter: int, max_agg: int) -> str:
    """The BNGL file BNG2.pl reads: the model blocks and the connector's two actions."""
    out = ["begin model"]
    for name in BLOCKS:
        if name in blocks:
            out += [f"begin {name}", *(f"  {line}" for line in blocks[name]), f"end {name}"]
    out += [
        "end model",
        "",
        "begin actions",
        f"generate_network({{overwrite=>1,max_iter=>{max_iter},max_agg=>{max_agg}}})",
        "writeSBML()",
        "end actions",
    ]
    return "\n".join(out) + "\n"


def observable_names(blocks: dict[str, list[str]]) -> list[str]:
    """Names declared in the observables block (``Molecules Name Pattern``)."""
    names = []
    for line in blocks.get("observables", []):
        parts = line.split()
        if len(parts) >= 3 and parts[0] in ("Molecules", "Species"):
            names.append(parts[1])
    return names


def network_summary(text: str) -> dict[str, int]:
    """Species, reactions and groups of a ``.net`` file (counted by block)."""
    counts = {"species": 0, "reactions": 0, "groups": 0}
    current = None
    for raw in text.splitlines()[:2_000_000]:
        line = raw.strip()
        if line.startswith("begin "):
            current = line[6:].strip()
            continue
        if line.startswith("end "):
            current = None
            continue
        if current in counts and line and not line.startswith("#"):
            counts[current] += 1
    return counts


def bng_errors(*outputs: str) -> list[str]:
    """BNG2.pl's ``ERROR:`` and ``ABORT:`` lines (line numbers refer to the generated file)."""
    lines = [line.strip() for text in outputs for line in text.splitlines()]
    return [line for line in lines if line.startswith(("ERROR", "ABORT"))][:5]


class BnglModelConnector(Connector):
    """Import (``bngl.model.yaml``): BNG2.pl generates the network, ``sbml.model`` reads it."""

    def import_(self, src: Source, opts: Options | None = None) -> OperationResult:
        params = dict(opts.params) if opts else {}
        if len(src.data) > MAX_BYTES:
            return OperationResult.refused(
                "import", self.id, [f"{src.name} is larger than {MAX_BYTES} bytes"]
            )
        try:
            text = src.data.decode("utf-8")
            blocks, dropped = read_blocks(text)
        except UnicodeDecodeError:
            return OperationResult.failed("import", self.id, f"{src.name} is not UTF-8 text")
        except BnglError as exc:
            if exc.outcome is Outcome.UNSUPPORTED:
                return OperationResult.unsupported("import", self.id, f"{self.id}: {exc}")
            if exc.outcome is Outcome.REFUSED:
                return OperationResult.refused("import", self.id, [str(exc)])
            return OperationResult.failed(
                "import",
                self.id,
                str(exc),
                [error("GC-BNGL-001", str(exc), span=Span(src.name, line=exc.line))],
            )
        max_iter = min(int(params.get("max_iter", DEFAULT_ITER)), MAX_ITER)
        max_agg = min(int(params.get("max_agg", MAX_AGG)), MAX_AGG)
        model = sanitized(blocks, max_iter, max_agg)
        if tools.locate("sbml") is None:
            return OperationResult.unavailable(
                "import",
                self.id,
                "the generated SBML (Level 2) is read through libSBML: "
                + tools.get("sbml").missing_reason(),
            )
        run = tools.run(
            TOOL,
            [MODEL_FILE],
            inputs={MODEL_FILE: model.encode("utf-8")},
            outputs=[NET_FILE, SBML_FILE],
        )
        result = OperationResult("import", self.id, Outcome.OK, inputs=[src.ref()])
        if run.location is not None:
            result.tools.append(tools.tool_record(TOOL, run.location))
        if run.outcome is not Outcome.OK:
            return OperationResult(
                "import", self.id, run.outcome, reasons=[run.problem() or "BNG2.pl did not run"]
            )
        problems = bng_errors(run.stdout, run.stderr)
        if run.exit_code != 0 or problems or SBML_FILE not in run.files:
            reason = "; ".join(problems) or f"BNG2.pl exited {run.exit_code}"
            return OperationResult.failed(
                "import",
                self.id,
                f"BioNetGen did not generate the network: {reason}",
                [error("GC-BNGL-002", reason, span=Span(src.name))],
            )
        network = network_summary(run.files.get(NET_FILE, b"").decode("utf-8", "replace"))
        if network["species"] > MAX_SPECIES:
            return OperationResult.refused(
                "import",
                self.id,
                [f"the generated network has {network['species']} species (cap {MAX_SPECIES})"],
            )
        sbml = run.files[SBML_FILE]
        forwarded = {k: params[k] for k in SBML_OPTIONS if k in params}
        observables = observable_names(blocks)
        if "outputs" not in forwarded and observables:
            forwarded["outputs"] = observables
        from gnn_connector.interfaces import api  # the registry; imported late (it imports us)

        read = api.get("sbml.model").import_(
            Source(SBML_FILE, sbml, "application/xml"), Options(params=forwarded)
        )
        if not read.outcome.succeeded or read.cir is None:
            out = OperationResult(
                "import",
                self.id,
                read.outcome,
                diagnostics=read.diagnostics,
                reasons=[f"sbml.model on the generated network: {r}" for r in read.reasons],
            )
            out.tools = result.tools + read.tools
            return out
        graph = read.cir
        graph.metadata["model_name"] = Path(src.name).stem or "BNGL model"
        graph.metadata["bngl"] = {
            "source_hash": src.hash,
            "blocks": {name: len(lines) for name, lines in blocks.items()},
            "network": network,
            "observables": observables,
            "generate_network": {"max_iter": max_iter, "max_agg": max_agg},
        }
        loss = LossReport(self.id, "import", self.claimed_level("import"))
        loss.add(
            LossItem(
                "LOSS-BNGL-RULES",
                LossSeverity.INFO,
                f"{len(blocks['reaction rules'])} rule(s) expanded by BioNetGen into "
                f"{network['species']} species and {network['reactions']} reactions; molecule "
                "types, patterns and rules are not part of the GNN model",
                recoverable_via="the source document",
            )
        )
        if dropped:
            loss.add(
                LossItem(
                    "LOSS-BNGL-ACTIONS",
                    LossSeverity.INFO,
                    "actions are not run (BNG2.pl evaluates them as Perl): "
                    + ", ".join(sorted(set(dropped)))
                    + "; the network is generated with the connector's own actions",
                )
            )
        if read.loss is not None:
            loss.extend(read.loss.items)
        result.cir, result.loss = graph, loss
        result.tools.extend(t for t in read.tools if t not in result.tools)
        result.diagnostics.extend(read.diagnostics)
        result.artifacts = [
            Artifact(NET_FILE, "text/plain", run.files.get(NET_FILE, b"")),
            Artifact(SBML_FILE, "application/xml", sbml),
        ]
        result.data = {
            "network": network,
            "observables": observables,
            "sbml": read.data,
            "model_kinds": ["continuous"],
        }
        return result.settle()
