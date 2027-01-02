# SPDX-FileCopyrightText: 2026 Active Inference Institute
# SPDX-License-Identifier: Apache-2.0
# /// script
# requires-python = ">=3.12,<3.15"
# dependencies = ["markdown-it-py==4.4.0"]
# ///
"""Build and check a local HTML reader for the public Connector sources."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import posixpath
import re
import tomllib
from html import escape
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
MANIFESTS = "src/gnn_connector/data/manifests"
GALLERY = "docs/gallery-index.md"
CATALOG = "docs/connectors/README.md"
SCHEMA_GUIDE = "docs/schema-guide.md"
REPORT = "docs/gallery-evidence.json"
PROVENANCE = "src/gnn_connector/data/provenance.toml"
NAV = {
    "index.html": "Guides",
    "connectors/index.html": "Catalog",
    "gallery-index.html": "Gallery",
    "api.html": "Python API",
    "spec/index.html": "Schemas",
    "records.html": "Measurements",
    "manuscript/index.html": "Manuscript",
}
# These README links are deliberately outside Git source downloads.
CHECKOUT_ONLY = {"AGENTS.md#qualify-a-change-locally", "skills/README.md"}
RECORD_LABELS = {
    REPORT: "Connector gallery and stage losses",
    "tests/fixtures/gallery/optional.json": "Coin model, posterior and simulation steps",
    "docs/manuscript/evidence.json": "Native round trips and resource refusal",
    "docs/manuscript/reference-readers.json": "Independent SysML and Cypher checks",
    "examples/modelica/Tank.linearization.json": "Tank linearization with OpenModelica",
    "tests/fixtures/tapaal/runs.json": "Recorded VerifyTAPN deadline queries",
}


def digest(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()


class Sources:
    """Select public inputs without crawling the checkout or importing Connector."""

    def __init__(self, root: Path):
        self.root = root.resolve()
        # Only literal, explicitly admitted paths. Package trees have separate rules below.
        self.allowed = {".gitattributes"}
        self.cache: dict[str, bytes] = {}
        rules = self.read(".gitattributes").decode()
        self.allowed.update(re.findall(r"^/([^*\s]+) -export-ignore$", rules, re.MULTILINE))
        self.guides = {p for p in self.allowed if p.startswith("docs/") and p.endswith(".md")}
        self.guides.update({"README.md", "SECURITY.md", ".github/GNN.md"})
        self.manifests = self.names(MANIFESTS, "*.yaml")
        self.allowed.add("src/gnn_connector/core/schemas.py")
        self.schemas = self.schema_files()
        if not self.manifests:
            raise ValueError("Missing Connector manifests")
        self.allowed.update(self.manifests | self.schemas)
        self.allowed.update(
            {
                "src/gnn_connector/cir/annotations.py",
                "src/gnn_connector/connectors/gnn_render_receipt.py",
                "src/gnn_connector/connectors/jsonld/connector.py",
                "src/gnn_connector/connectors/jspsych.py",
                "src/gnn_connector/connectors/observation.py",
                "src/gnn_connector/connectors/rdf/turtle.py",
                "src/gnn_connector/core/loss.py",
                "src/gnn_connector/data/tools/rdf_tool.py",
                "src/gnn_connector/gnn_bridge/reader.py",
                "src/gnn_connector/interfaces/api.py",
                "src/gnn_connector/mapping/engine.py",
                "src/gnn_connector/prov/attestation.py",
                "src/gnn_connector/registry/catalog.py",
                "src/gnn_connector/registry/manifest.py",
                "src/gnn_connector/registry/roadmap.py",
                "src/gnn_connector/runtime/lease.py",
                "src/gnn_connector/safety/approvals.py",
                "src/gnn_connector/trust/tiers.py",
                "src/gnn_connector/data/tools/tapaal-pin.json",
                PROVENANCE,
            }
        )
        project = tomllib.loads(self.read("pyproject.toml").decode())
        self.version = project["project"]["version"]
        self.variables = json.loads(self.read("docs/manuscript/variables.json"))
        report = self.read(REPORT)
        data = json.loads(report)
        if (
            data["connector_version"] not in {self.version, "2026.12.16"}
            or digest(report) not in self.read(GALLERY).decode()
        ):
            raise ValueError(f"Stale gallery reference to {REPORT}")
        inventory = tomllib.loads(self.read(PROVENANCE).decode())
        self.origins = inventory["records"]
        self.records = {REPORT, *self.origins}
        if missing := self.origins.keys() ^ data["retained_records"].keys():
            raise ValueError(f"Gallery and file origins disagree: {sorted(missing)}")
        for name, expected in data["retained_records"].items():
            if digest(self.read(name)) != expected:
                raise ValueError(f"Changed gallery record: {name}")
        for group in inventory["examples"].values():
            for name, expected in group["sha256"].items():
                if digest(self.read(name)) != "sha256:" + expected:
                    raise ValueError(f"Changed example input: {name}")

    def names(self, directory: str, pattern: str) -> set[str]:
        return {f"{directory}/{p.name}" for p in (self.root / directory).glob(pattern)}

    def schema_files(self) -> set[str]:
        """Use the package's declaration without executing its imports in the docs environment."""
        module = ast.parse(self.read("src/gnn_connector/core/schemas.py"))
        for statement in module.body:
            match statement:
                case ast.Assign(targets=[ast.Name(id="SCHEMA_NAMES")], value=value):
                    names = {f"spec/{name}.schema.json" for name in ast.literal_eval(value)}
                    if missing := names ^ self.names("spec", "*.schema.json"):
                        raise ValueError(f"Schema index differs from spec/: {sorted(missing)}")
                    return names | {"spec/cir-shapes.ttl"}
        raise ValueError("Missing SCHEMA_NAMES in the schema loader")

    def read(self, name: str) -> bytes:
        if name in self.cache:
            return self.cache[name]
        path = self.root / name
        if (
            name not in self.allowed
            or not path.is_relative_to(self.root)
            or path.resolve() != path
            or not path.is_file()
        ):
            raise ValueError(f"Missing or unreviewed source: {name}")
        self.cache[name] = path.read_bytes()
        return self.cache[name]

    def label(self, name: str) -> str:
        if name in RECORD_LABELS:
            return RECORD_LABELS[name]
        if name.endswith(".ttl"):
            return "SHACL shapes for CIR graphs"
        record = json.loads(self.read(name))
        if name in self.schemas:
            return record["title"]
        if not name.startswith("docs/manuscript/calendar-reader"):
            return Path(name).name
        reader = record["reader"]
        return f"Calendar reader {reader['version']} · revision {reader['commit'][:12]}"


def resolve(page: str, href: str) -> tuple[str, str]:
    """Resolve a local file URL relative to a source or generated page."""
    url = urlsplit(href)
    path = unquote(url.path)
    if url.scheme or url.netloc or url.query or path.startswith("/") or "\\" in path:
        raise ValueError(f"{page}: invalid local link {href}")
    target = posixpath.normpath(posixpath.join(posixpath.dirname(page), path)) if path else page
    if target == ".." or target.startswith("../"):
        raise ValueError(f"{page}: link outside the reader {href}")
    return target, unquote(url.fragment)


def relative(page: str, target: str) -> str:
    return posixpath.relpath(target, posixpath.dirname(page) or ".")


def anchor(page: str, target: str, label: str) -> str:
    current = ' aria-current="page"' if target == page else ""
    return f'<a href="{escape(relative(page, target))}"{current}>{escape(label)}</a>'


class Links(HTMLParser):
    def __init__(self, page: str):
        super().__init__()
        self.page = page
        self.ids: set[str] = set()
        self.links: list[tuple[str, str]] = []

    def handle_starttag(self, tag, attrs):
        attributes = dict(attrs)
        if name := attributes.get("id"):
            if name in self.ids:
                raise ValueError(f"{self.page}: duplicate id {name}")
            self.ids.add(name)
        if tag == "img" and (not attributes.get("alt") or not attributes.get("src")):
            raise ValueError(f"{self.page}: missing image description or source")
        for key in ("href", "src"):
            if href := attributes.get(key):
                if tag == "a" and href.startswith(("https://", "http://")):
                    continue
                self.links.append(resolve(self.page, href))


def check_links(files: dict[str, bytes]) -> None:
    """Check actual rendered destinations, including fragments, assets and orphaned views."""
    pages = {}
    for name, data in files.items():
        if name.endswith(".html"):
            pages[name] = Links(name)
            pages[name].feed(data.decode())
            pages[name].close()
    if "index.html" not in pages:
        raise ValueError("Missing index.html")
    seen = set()
    pending = {"index.html"}
    while pending:
        page = pending.pop()
        seen.add(page)
        for target, fragment in pages[page].links:
            if target not in files or (
                fragment and (target not in pages or fragment not in pages[target].ids)
            ):
                raise ValueError(f"{page}: broken link to {target}#{fragment}")
            if target not in seen:
                if target in pages:
                    pending.add(target)
                else:
                    seen.add(target)
    if missing := files.keys() - seen:
        raise ValueError(f"Unreachable reader files: {sorted(missing)}")


def guide_page(name: str) -> str:
    if name == "README.md":
        return "project.html"
    if name == ".github/GNN.md":
        return "gnn-reader.html"
    return name.removeprefix("docs/").replace("README.md", "index.md").removesuffix(".md") + ".html"


class Reader:
    def __init__(self, sources: Sources):
        self.sources = sources
        self.pages = {name: guide_page(name) for name in sources.guides}
        self.pages.update(
            {"spec": "spec/index.html", MANIFESTS: "gallery-index.html#connector-index"}
        )
        self.files: dict[str, bytes] = {"reader.css": sources.read("scripts/connector_docs.css")}
        self.attachments = {"NOTICE", "LICENSE", "LICENSES/CC-BY-4.0.txt", "REUSE.toml", PROVENANCE}

    def page(self, name: str, title: str, body: str, sections: str = "") -> None:
        if name in self.files:
            raise ValueError(f"Duplicate reader page: {name}")
        nav = "".join(anchor(name, url, label) for url, label in NAV.items())
        terms = " · ".join(
            anchor(name, f"files/{path}.html", label)
            for path, label in (
                ("NOTICE", "Notices"),
                ("LICENSE", "Apache 2.0"),
                ("LICENSES/CC-BY-4.0.txt", "CC BY 4.0"),
                ("REUSE.toml", "License map"),
            )
        )
        self.files[name] = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{escape(title)} · GNN Connector</title>
<link rel="stylesheet" href="{relative(name, "reader.css")}">
</head>
<body>
<a class="skip" href="#content">Skip to content</a>
<header>
<strong>GNN Connector</strong> <span>{escape(self.sources.version)}</span>
<nav aria-label="Documentation">{nav}</nav>
</header>
<div class="layout">
{sections}
<main id="content" tabindex="-1">{body}</main>
</div>
<footer>Active Inference Institute · Local HTML edition · {terms}</footer>
</body>
</html>
""".encode()

    def link(self, source: str, token) -> None:
        image = token.type == "image"
        attr = "src" if image else "href"
        href = token.attrs[attr]
        if not image and href.startswith(("https://", "http://")):
            token.attrSet("title", "Online resource")
            return
        target, fragment = resolve(source, href)
        suffix = f"#{fragment}" if fragment else ""
        if not image and target + suffix in CHECKOUT_ONLY:
            token.attrSet(
                "href",
                "https://github.com/ActiveInferenceInstitute/gnn-connector/blob/main/"
                + target
                + suffix,
            )
            token.attrSet("title", "Checkout only · online")
            return
        if target.endswith((".png", ".svg")):
            dest = f"raw/{target}"
            self.files[dest] = self.sources.read(target)
        elif image:
            raise ValueError(f"{source}: unsupported image {href}")
        elif target in self.pages:
            dest = self.pages[target]
        else:
            self.attachments.add(target)
            dest = f"files/{target}.html"
            if source in (CATALOG, GALLERY) and target in self.sources.manifests:
                token.attrSet("id", f"connector-{Path(target).stem}")
            if source == SCHEMA_GUIDE and target in self.sources.schemas:
                token.attrSet("id", f"schema-{Path(target).name}")
        token.attrSet(attr, relative(self.pages[source], dest) + suffix)

    def guide(self, name: str, markdown) -> None:
        text = self.sources.read(name).decode()
        text = re.sub(r"^(?:<!--[^\n]*-->\s*)+", "", text)
        if name.startswith("docs/manuscript/"):
            text = re.sub(r"\{\{(\w+)}}", lambda m: str(self.sources.variables[m[1]]), text)
            text = re.sub(r"(?<=\.png\))\{width=\d+%}", "", text)
            text = re.sub(r"\[@(\w+)\]", r"[@\1](references.bib#\1)", text)
        tokens = markdown.parse(text)
        headings = {}
        for index, token in enumerate(tokens):
            if token.type == "heading_open":
                label = "".join(t.content for t in tokens[index + 1].children)
                slug = re.sub(r"[^\w -]", "", label.lower()).replace(" ", "-")
                key = slug
                counter = 0
                while key in headings:
                    counter += 1
                    key = f"{slug}-{counter}"
                token.attrSet("id", key)
                headings[key] = label
            if token.type == "th_open":
                token.attrSet("scope", "col")
            for child in token.children or ():
                if child.type in ("link_open", "image"):
                    self.link(name, child)
        if not tokens or tokens[0].tag != "h1" or not headings:
            raise ValueError(f"Missing page title in {name}")
        title = next(iter(headings.values()))
        toc = "".join(
            f'<li><a href="#{key}">{escape(label)}</a></li>'
            for key, label in list(headings.items())[1:]
        )
        if toc:
            toc = (
                '<nav class="toc" aria-label="On this page"><b>On this page</b>'
                f"<ul>{toc}</ul><details><summary>On this page</summary>"
                f"<ul>{toc}</ul></details></nav>"
            )
        body = markdown.renderer.render(tokens, markdown.options, {})
        body = (
            body.replace(
                "<table>",
                '<div class="table" tabindex="0" role="group" aria-label="Data table"><table>',
            )
            .replace("</table>", "</table></div>")
            .replace("<pre>", '<pre tabindex="0">')
        )
        self.page(self.pages[name], title, body, toc)

    def index(self, page: str, title: str, intro: str, names: set[str]) -> None:
        items = []
        for name in sorted(names, key=lambda n: ("calendar-reader" in n, n)):
            link = anchor(page, f"files/{name}.html", self.sources.label(name))
            items.append(f"<li>{link}<br><code>{escape(name)}</code></li>")
        self.attachments.update(names)
        body = f'<h1>{title}</h1><p>{intro}</p><ul class="files">{"".join(items)}</ul>'
        self.page(page, title, body)

    def attachment(self, name: str) -> None:
        page = f"files/{name}.html"
        data = self.sources.read(name)
        self.files[f"raw/{name}"] = data
        code = escape(data.decode())
        if name == "docs/manuscript/references.bib":
            code = re.sub(r"^(@\w+\{(\w+),)", r'<span id="\2">\1</span>', code, flags=re.MULTILINE)
        links = ""
        if name in self.sources.manifests:
            links = " · ".join(
                anchor(page, self.pages[source] + "#connector-" + Path(name).stem, label)
                for source, label in ((CATALOG, "Catalog entry"), (GALLERY, "Gallery entry"))
            )
        elif name in self.sources.schemas:
            target = self.pages[SCHEMA_GUIDE] + "#schema-" + Path(name).name
            links = anchor(page, target, "Where Connector uses this definition")
        elif name in self.sources.origins:
            origin = anchor(page, f"files/{PROVENANCE}.html", "File origins")
            links = f"<p>{escape(self.sources.origins[name])} {origin}</p>"
        body = f"""<h1>{escape(Path(name).name)}</h1>
<p>{escape(name)} · <a download href="{escape(relative(page, "raw/" + name))}">Original file</a></p>
<p><code>{digest(data)}</code></p>
{links}
<pre class="source" tabindex="0"><code>{code}</code></pre>"""
        self.page(page, Path(name).name, body)

    def build(self) -> dict[str, bytes]:
        from markdown_it import MarkdownIt

        markdown = MarkdownIt("commonmark", {"html": False}).enable("table")
        for name in sorted(self.sources.guides):
            self.guide(name, markdown)
        self.index(
            "spec/index.html",
            "Schemas and shapes",
            'See <a href="../schema-guide.html">where each definition is used</a>. '
            'The <a href="../decisions/0003-fidelity-projections.html">fidelity decision</a> '
            "explains which model properties a round trip compares.",
            self.sources.schemas,
        )
        self.index(
            "records.html",
            "Recorded measurements",
            'Inspect the <a href="gallery-index.html">gallery</a> or '
            '<a href="schema-guide.html#replay-the-checks">replay the checks</a>. '
            "The builder checks the recorded file hashes. It runs no conversions "
            "or external readers.",
            self.sources.records,
        )
        if missing := self.sources.manifests - self.attachments:
            raise ValueError(f"Missing connector links: {sorted(missing)}")
        for name in sorted(self.attachments):
            self.attachment(name)
        check_links(self.files)
        return self.files


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--check", action="store_true", help="build and check in memory")
    modes.add_argument("--output", type=Path, help="create a new directory outside the source tree")
    args = parser.parse_args()
    try:
        if args.output and args.output.resolve().is_relative_to(ROOT):
            parser.error("Choose an output directory outside the source tree")
        sources = Sources(ROOT)
        files = Reader(sources).build()
        if args.output:
            args.output.mkdir()
            for name, data in files.items():
                path = args.output / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
    except (ValueError, OSError, KeyError) as error:
        parser.error(str(error))
    print(
        f"Checked {len(sources.guides)} guides, {len(sources.schemas)} schemas and shapes, "
        f"{len(sources.manifests)} manifests and {len(sources.records)} records."
    )
    if args.output:
        print(args.output / "index.html")


if __name__ == "__main__":
    main()
