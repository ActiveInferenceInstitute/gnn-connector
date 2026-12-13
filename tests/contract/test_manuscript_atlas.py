# SPDX-FileCopyrightText: 2026 Active Inference Institute
# SPDX-License-Identifier: Apache-2.0
"""Compare all opening figures with the source inventory and exercise stale evidence."""

import json

import pytest
import yaml
from defusedxml import ElementTree
from scripts.manuscript_atlas import PAPER, draw


@pytest.fixture
def inputs():
    return (
        json.loads((PAPER / "evidence.json").read_bytes()),
        json.loads((PAPER / "reference-readers.json").read_bytes()),
        yaml.safe_load((PAPER / "config.yaml").read_bytes())["front_matter"],
    )


def test_opening_figures(inputs):
    _, _, pages = inputs
    images = draw(*inputs)
    assert list(images) == [page["image"] for page in pages]
    assert len(set(images.values())) == 5
    for page in pages:
        name = page["image"]
        assert (PAPER / name).read_bytes() == images[name].encode()
        svg = ElementTree.fromstring(images[name])
        assert svg.findtext("{*}title") == page["alt"]
        assert not svg.findall(".//{*}image")
        assert not svg.findall(".//{*}script")
        assert len(svg.findall(".//{*}text")) >= 8
    graphml = images["figures/atlas-graphml.svg"]
    assert "485d83abca9a" in graphml and "eebc3bc08405" in graphml
    dot = ElementTree.fromstring(images["figures/atlas-dot.svg"])
    labels = [t.text for t in dot.findall(".//{*}text")]
    assert labels.count("1") == 2 and labels.count("0") == 1
    assert "8 attributes" in labels and "rankdir only" in labels


@pytest.mark.parametrize(
    "change",
    [
        "swapped",
        "stale",
        "difference",
        "loss",
        "attributes",
        "policy",
        "artifact",
        "reader",
        "direction",
        "negative",
    ],
)
def test_changed_evidence_refuses_the_illustration(inputs, change):
    receipt, readers, pages = inputs
    graph = receipt["cases"]["graphml.graph"]
    if change == "swapped":
        pages[1], pages[2] = pages[2], pages[1]
    elif change == "stale":
        graph["input"][0]["hash"] = "sha256:" + "0" * 64
    elif change == "difference":
        graph["differences"].append("missing node")
    elif change == "loss":
        graph["stages"][2]["loss"].append({"code": "unexpected"})
    elif change == "attributes":
        receipt["cases"]["dot.graph"]["stages"][0]["loss"][0]["detail"] = "discarded: width"
    elif change == "policy":
        receipt["refusal"]["max_nodes"] = 2
    elif change == "artifact":
        receipt["refusal"]["artifacts"].append("unexpected.dot")
    elif change == "reader":
        readers["sysml"]["input_sha256"] = "0" * 64
    elif change == "direction":
        readers["cypher"]["readback"]["EDGE"][0] = "v:o|DEPENDS_ON|v:s"
    elif change == "negative":
        readers["cypher"]["readback"]["NEGATIVE"] = ["accepted"]
    with pytest.raises(ValueError):
        draw(receipt, readers, pages)
