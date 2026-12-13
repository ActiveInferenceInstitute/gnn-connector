"""Draw the five opening pages from the checked native and independent reader receipts."""

import argparse
import hashlib
import json
from html import escape
from pathlib import Path
from typing import Any

import yaml
from defusedxml import ElementTree

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "docs/manuscript"
INK = "#142e42"
SEA = "#006b67"
MINT = "#7be3bd"
GOLD = "#ffc767"
RUST = "#a64221"
IVORY = "#f5f5ee"
LINE = "#cad6d3"
LABELS = ("cover", "graphml", "dot", "refusal", "readers")


class Page:
    """A single local SVG with selectable text and no external dependencies."""

    def __init__(self, alt: str, *, dark: bool = False) -> None:
        self.parts = [
            '<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="1040" '
            'viewBox="0 0 1000 1040" role="img" aria-labelledby="description" '
            'font-family="Arial, Liberation Sans, sans-serif">',
            f'<title id="description">{escape(alt)}</title>',
        ]
        self.box(0, 0, 1000, 1040, INK if dark else IVORY)

    def box(self, x: int, y: int, w: int, h: int, color: str) -> None:
        self.parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{color}"/>')

    def label(
        self,
        x: int,
        y: int,
        text: str,
        size: int = 24,
        color: str = INK,
        *,
        strong: bool = False,
        middle: bool = False,
    ) -> None:
        anchor = "middle" if middle else "start"
        weight = "bold" if strong else "normal"
        self.parts.append(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" '
            f'text-anchor="{anchor}" font-weight="{weight}">{escape(text)}</text>'
        )

    def dot(self, x: int, y: int, r: int, color: str) -> None:
        self.parts.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{color}"/>')

    def route(self, y: int, *, dark: bool = False) -> None:
        color = MINT if dark else SEA
        for x in (218, 548):
            self.box(x, y - 3, 207, 6, color)
            self.parts.append(f'<path d="M{x + 196} {y - 16}l24 16 -24 16Z" fill="{color}"/>')
        for i, (name, role) in enumerate(
            (("u", "Action"), ("s", "Hidden state"), ("o", "Observation"))
        ):
            x = 170 + 330 * i
            self.dot(x, y, 52, color)
            self.label(x, y + 14, name, 48, INK if dark else "white", middle=True, strong=True)
            self.label(x, y + 99, role, 27, "white" if dark else INK, middle=True, strong=True)

    def header(self, subject: str, title: str) -> None:
        self.label(52, 67, subject.upper(), 22, SEA, strong=True)
        self.label(50, 142, title, 46, strong=True)
        self.box(52, 182, 896, 2, LINE)

    def note(self, line: str, detail: str) -> None:
        self.box(52, 888, 896, 2, LINE)
        self.label(52, 948, line, 26, SEA, strong=True)
        self.label(52, 994, detail, 24)

    def svg(self) -> str:
        return "\n".join([*self.parts, "</svg>", ""])


def validate_inputs(receipt: dict[str, Any], readers: dict[str, Any]) -> None:
    """Reject a changed directed fixture, reader input or case outside the depicted scope."""
    if (
        receipt.get("schema") != "connector-manuscript-evidence/v1"
        or readers.get("schema") != "gnn-connector-reference-readers/v1"
    ):
        raise ValueError("unrecognized evidence schema")
    fixtures = {
        "graphml.graph": "tests/corpus/tools/networkx_style_lab.graphml",
        "dot.graph": "tests/corpus/tools/graphviz_appendix_e.dot",
    }
    for name, expected_path in fixtures.items():
        case = receipt["cases"][name]
        if case["fixture"] != expected_path or case["outcome"] != "ok":
            raise ValueError("fixture changed or unavailable")
        path = ROOT / expected_path
        if (
            case["input"][0]["hash"] != "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()
            or case["level"] != "L1"
            or case["differences"]
            or [s["operation"] for s in case["stages"]] != ["import", "export", "import"]
            or any(s["outcome"] != "ok" for s in case["stages"])
        ):
            raise ValueError("the structural comparison has changed")
    graph = receipt["cases"]["graphml.graph"]
    document = ElementTree.parse(ROOT / graph["fixture"])
    roles = {n.get("id"): n.findtext("{*}data[@key='d0']") for n in document.findall(".//{*}node")}
    edges = [(e.get("source"), e.get("target")) for e in document.findall(".//{*}edge")]
    if (
        roles != {"u": "action", "s": "hidden_state", "o": "observation"}
        or sorted(edges) != [("s", "o"), ("u", "s")]
        or any(s["loss"] for s in graph["stages"])
        or document.find("{*}graph").get("edgedefault") != "directed"
    ):
        raise ValueError("GraphML route or loss changed")
    dot = receipt["cases"]["dot.graph"]["stages"]
    if (
        [len(s["loss"]) for s in dot] != [1, 0, 1]
        or any(dot[i]["loss"][0]["code"] != "LOSS-DOT-ATTRIBUTES" for i in (0, 2))
        or dot[0]["loss"][0]["detail"].split(": ")[-1].split(", ")
        != ["bb", "height", "lheight", "lp", "lwidth", "pos", "rankdir", "width"]
        or dot[2]["loss"][0]["detail"].split(": ")[-1] != "rankdir"
    ):
        raise ValueError("DOT loss stages changed")
    refusal = receipt["refusal"]
    if (
        refusal["outcome"] != "refused"
        or refusal["artifacts"]
        or refusal["estimate"]["nodes"] != len(roles)
        or refusal["max_nodes"] != 1
        or refusal["operation"] != "export"
        or refusal["connector"] != "dot.graph"
    ):
        raise ValueError("the constrained export no longer matches the example")
    if (
        readers["cypher"]["input"] != graph["fixture"]
        or readers["sysml"]["input"] != "examples/sysml/vehicle.sysml"
    ):
        raise ValueError("reader fixtures changed")
    for name in ("cypher", "sysml"):
        reader = readers[name]
        if (
            hashlib.sha256((ROOT / reader["input"]).read_bytes()).hexdigest()
            != reader["input_sha256"]
        ):
            raise ValueError("independent reader input changed")
    cypher = readers["cypher"]
    if (
        cypher["readback"]["GRAPH"] != [refusal["model"]]
        or sorted(cypher["readback"]["EDGE"])
        != sorted(f"v:{left}|DEPENDS_ON|v:{right}" for left, right in edges)
        or sorted(cypher["readback"]["NODE"]) != sorted(f"v:{name}|Variable" for name in roles)
        or cypher["merge_runs"] != 2
        or cypher["readback"]["NEGATIVE"] != ["rejected"]
        or readers["sysml"]["negative"] != "missing closing brace rejected"
    ):
        raise ValueError("independent reader controls changed")


def draw(
    receipt: dict[str, Any], readers: dict[str, Any], pages: list[dict[str, str]]
) -> dict[str, str]:
    """Produce the opening sequence, preserving the declared order and text alternatives."""
    validate_inputs(receipt, readers)
    names = [f"figures/atlas-{name}.svg" for name in LABELS]
    if [page["image"] for page in pages] != names:
        raise ValueError("expected the cover, GraphML, DOT, refusal and independent reader pages")
    cover, graph, dot, stop, external = [Page(p["alt"], dark=i == 0) for i, p in enumerate(pages)]
    graphml = receipt["cases"]["graphml.graph"]
    stages = receipt["cases"]["dot.graph"]["stages"]
    refusal = receipt["refusal"]
    cover.label(54, 80, "GRAPHML   /   DIRECTED STRUCTURE", 23, MINT, strong=True)
    cover.label(52, 181, "What survives translation?", 59, "white", strong=True)
    for i in range(12):
        y = 282 + i * 33
        cover.parts.append(
            f'<path d="M0 {y}Q210 {y - 128} 500 473T1000 {y}" '
            'fill="none" stroke="#315469" stroke-width="2"/>'
        )
    cover.route(473, dark=True)
    cover.box(54, 751, 892, 2, "#476477")
    cover.label(54, 833, "u → s → o", 41, GOLD, strong=True)
    cover.label(54, 905, "The graph keeps its directed dependencies.", 31, "white", strong=True)
    cover.label(54, 964, "Its input and exported files have different digests.", 27, "white")

    graph.header("GraphML   /   native round trip", "Two files, one projection")
    graph.label(52, 246, "Input GraphML", 29, strong=True)
    graph.label(507, 246, "Exported GraphML", 29, strong=True)
    exported = graphml["stages"][1]["artifacts"][0]["hash"]
    original = graphml["input"][0]["hash"]
    if exported == original:
        raise ValueError("the distinct input and output digests now agree")
    for i, digest in enumerate((original, exported)):
        x = 52 + 455 * i
        graph.label(x, 300, "SHA-256   " + digest.split(":")[1][:12] + "…", 23, SEA)
    graph.route(468)
    graph.label(500, 644, "Both projections contain these directed edges.", 26, middle=True)
    for i, (value, text) in enumerate(
        (
            (len(graphml["differences"]), "L1 differences"),
            (sum(len(s["loss"]) for s in graphml["stages"]), "Recorded losses"),
        )
    ):
        graph.label(52 + 455 * i, 807, str(value), 74, SEA, strong=True)
        graph.label(130 + 455 * i, 798, text, 26, strong=True)
    graph.note(
        "The check compares the first graph with the reimported graph.",
        "Different serializations can describe the same directed structure.",
    )

    dot.header("Graphviz DOT   /   layout and style", "Where did the layout go?")
    attrs = stages[0]["loss"][0]["detail"].split(": ")[-1].split(", ")
    dot.label(52, 251, "Attributes reported by the first import", 27, strong=True)
    for i, attr in enumerate(attrs):
        x = 52 + 226 * (i % 4)
        y = 284 + 82 * (i // 4)
        dot.box(x, y, 211, 67, "#f4e3d6")
        dot.label(x + 105, y + 43, attr, 27, RUST, strong=True, middle=True)
    dot.label(52, 524, "Loss records at each stage", 27, strong=True)
    for i, name in enumerate(("First import", "Export", "Reimport")):
        x = 182 + i * 317
        count = len(stages[i]["loss"])
        dot.dot(x, 633, 54, RUST if count else SEA)
        dot.label(x, 648, str(count), 43, "white", middle=True, strong=True)
        dot.label(x, 747, name, 28, strong=True, middle=True)
        dot.label(
            x,
            796,
            (f"{len(attrs)} attributes", "No loss reported", "rankdir only")[i],
            24,
            middle=True,
        )
    dot.note(
        "The L1 comparison still reports no structural differences.",
        "Its reference graph already excludes the original layout attributes.",
    )

    stop.header("Admission   /   GraphML to DOT", "A limit stops the export")
    estimate = refusal["estimate"]["nodes"]
    limit = refusal["max_nodes"]
    for i, (name, value, color) in enumerate(
        (("Estimated nodes", estimate, RUST), ("Allowed nodes", limit, SEA))
    ):
        y = 282 + i * 202
        stop.label(52, y, name, 28, strong=True)
        stop.label(852, y, str(value), 42, color, strong=True)
        stop.box(52, y + 37, 896, 57, LINE)
        stop.box(52, y + 37, round(896 * value / estimate), 57, color)
    stop.box(52, 666, 896, 151, INK)
    stop.label(87, 759, refusal["outcome"].upper(), 39, GOLD, strong=True)
    stop.label(452, 759, f"{len(refusal['artifacts'])} artifacts emitted", 32, "white")
    stop.note(
        "The node estimate exceeds the configured maximum.",
        "No exported graph exists for a fidelity comparison.",
    )

    external.header("Independent readers   /   scope", "What did the tools recover?")
    sysml = readers["sysml"]
    external.label(52, 248, sysml["reference"], 28, strong=True)
    external.label(52, 308, "Source and exported machine", 23, SEA)
    for i, (name, key) in enumerate((("Named states", "STATES"), ("Transitions", "TRANSITIONS"))):
        row = 394 + i * 92
        external.label(52, row, name, 27)
        for j, origin in enumerate(("source_parse", "export_parse")):
            item = sysml[origin][key][0]
            external.label(
                578 + 256 * j,
                row,
                str(len(item.split(","))) if key == "STATES" else item,
                43,
                INK if j == 0 else SEA,
                middle=True,
                strong=True,
            )
        external.label(706, row, "→", 37, middle=True)
    external.label(52, 556, "The export expands transitions across actions.", 24)
    external.box(52, 606, 896, 2, LINE)
    cypher = readers["cypher"]
    external.label(52, 674, cypher["reference"], 28, strong=True)
    for i, (value, what) in enumerate(
        (
            (cypher["merge_runs"], "MERGE runs"),
            (len(cypher["readback"]["NODE"]), "Typed vertices"),
            (len(cypher["readback"]["EDGE"]), "Directed edges"),
        )
    ):
        x = 184 + i * 316
        external.label(x, 774, str(value), 56, SEA, middle=True, strong=True)
        external.label(x, 831, what, 25, middle=True)
    external.note(
        "Both readers rejected the malformed controls.",
        "These checks cover syntax and graph readback for the named fixtures.",
    )
    return dict(zip(names, (p.svg() for p in (cover, graph, dot, stop, external)), strict=True))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="refresh the five SVG files")
    args = parser.parse_args()
    files = draw(
        json.loads((PAPER / "evidence.json").read_bytes()),
        json.loads((PAPER / "reference-readers.json").read_bytes()),
        yaml.safe_load((PAPER / "config.yaml").read_bytes())["front_matter"],
    )
    for name, text in files.items():
        path = PAPER / name
        if args.write:
            path.write_bytes(text.encode())
        elif not path.is_file() or path.read_bytes() != text.encode():
            raise SystemExit(f"Stale graphical abstract: {name}")
    print("Cover and four graphical abstracts verified.")


if __name__ == "__main__":
    main()
