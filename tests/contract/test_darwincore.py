# SPDX-FileCopyrightText: 2026 Active Inference Institute
# SPDX-License-Identifier: Apache-2.0
"""Original garden-flower records, an in-memory HTTP replay and a local Occurrence core."""

import csv
import io
import json
import socket
from hashlib import sha256
from http.client import HTTPSConnection
from zipfile import ZipFile

import pytest

from gnn_connector import admit, ingest
from gnn_connector.core.config import DEFAULTS
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.schemas import schema_errors
from gnn_connector.core.sources import Options, Source
from gnn_connector.interfaces import cli
from gnn_connector.interfaces.api import registry
from gnn_connector.runtime import lease

GRID = {"kind": "latlon_grid", "cell_deg": 0.5, "bbox": [0, 0, 1, 1]}
DATASET = "00000000-0000-4000-8000-000000000001"
HOST = "api.gbif.org"
OPT_IN = {"spatial": GRID, "allow_gbif": True}
ALLOWED = {**DEFAULTS, "network": {"default": "deny", "allow": [HOST]}}
FLOWER = {
    "occurrenceID": "garden-1",
    "scientificName": "Bellis perennis",
    "decimalLatitude": 0.25,
    "decimalLongitude": 0.5,
    "coordinateUncertaintyInMeters": 30,
    "coordinatePrecision": 0.001,
    "eventDate": "2025-05",
    "individualCount": 2,
    "occurrenceStatus": "DETECTED",
    "identificationVerificationStatus": "verified by expert",
}
MARIGOLD = {
    **FLOWER,
    "occurrenceID": "garden-2",
    "scientificName": "Calendula officinalis",
    "eventDate": "2025-06-14T12:15+02:00",
    "decimalLatitude": 0.75,
    "decimalLongitude": 0.25,
    "identificationVerificationStatus": "unverified",
}


def archive(tmp_path, rows, *, change=lambda meta: meta):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    text = io.StringIO()
    writer = csv.DictWriter(text, fieldnames=fields, delimiter="\t")
    writer.writeheader()
    writer.writerows(rows)
    terms = "".join(
        f'<field index="{i}" term="http://rs.tdwg.org/dwc/terms/{term}"/>'
        for i, term in enumerate(fields)
    )
    meta = f"""<archive xmlns="http://rs.tdwg.org/dwc/text/">
    <core rowType="http://rs.tdwg.org/dwc/terms/Occurrence" ignoreHeaderLines="1"
          fieldsTerminatedBy="\\t" linesTerminatedBy="\\r\\n" encoding="UTF-8">
      <files><location>garden.tsv</location></files>
      {terms}
    </core></archive>"""
    path = tmp_path / "garden.zip"
    with ZipFile(path, "w") as file:
        file.writestr("meta.xml", change(meta))
        file.writestr("garden.tsv", text.getvalue())
        file.writestr(
            "eml.xml",
            "<eml><dataset><title>Example garden</title>"
            "<intellectualRights>Original controls</intellectualRights></dataset></eml>",
        )
    return path


def observations(result):
    assert result.outcome.succeeded, result.reasons
    rows = [json.loads(line) for line in result.artifact("observations.jsonl").data.splitlines()]
    assert len(rows) == result.data["records"]
    assert all(not schema_errors("observation", row) for row in rows)
    return rows


def losses(result):
    return {item.code for item in result.loss.items}


def local(path, **params):
    return ingest("darwincore.occ", path, params={"spatial": GRID, **params}, config=DEFAULTS)


def test_archive_preserves_precision_trust_and_stream_identity(tmp_path):
    path = archive(tmp_path, [FLOWER, MARIGOLD])
    params = {"taxa": {"Bellis perennis": "daisy", "Calendula officinalis": "marigold"}}
    stream = tmp_path / "flowers.jsonl"
    result = local(path, stream=stream, **params)
    assert result.data["dataset"] == {
        "title": "Example garden",
        "intellectual_rights": "Original controls",
    }
    assert result.data["occurrences"] == result.data["written"] == 2
    first, second = observations(result)
    assert first["factor"] == "daisy" and first["time"] == "2025-05-01T00:00:00Z"
    assert first["raw"]["date_precision"] == "month"
    assert first["raw"]["coordinatePrecision"] == "0.001"
    assert first["value"]["probabilities"] == pytest.approx([0.5, 0.5, 0, 0])
    assert first["trust"] == {"tier": "T1", "signed": False, "capped_from": "T2", "basis": []}
    assert second["factor"] == "marigold" and second["time"] == "2025-06-14T10:15:00Z"
    assert second["value"]["index"] == 2 and second["trust"]["tier"] == "T0"
    assert losses(result) == {"LOSS-DWC-DATE-PRECISION", "LOSS-DWC-COORDINATE-PRECISION"}
    assert local(path, stream=stream, **params).data["written"] == 0
    assert stream.read_bytes() == result.artifact("observations.jsonl").data


def test_local_archive_keeps_its_own_signature_option_and_core_identity(tmp_path):
    def use_core_id(meta):
        return meta.replace("</files>", '</files><id index="0"/>').replace(
            "http://rs.tdwg.org/dwc/terms/occurrenceID", "urn:garden:occurrenceID"
        )

    path = archive(tmp_path, [FLOWER], change=use_core_id)
    result = local(path, signed=True)
    (record,) = observations(result)
    assert record["source"] == FLOWER["occurrenceID"] and "occurrenceID" not in record["raw"]
    assert record["trust"] == {"tier": "T2", "signed": True, "basis": []}
    assert "LOSS-DWC-TERM-UNMAPPED" in losses(result)


def test_non_detection_is_not_a_positive_observation(tmp_path):
    path = archive(tmp_path, [{**FLOWER, "occurrenceStatus": "NOT_DETECTED"}])
    result = local(path)
    assert observations(result) == []
    assert "LOSS-DWC-ABSENCE" in losses(result)


def test_duplicate_occurrence_id_fails_before_writing(tmp_path):
    path = archive(tmp_path, [FLOWER, {**MARIGOLD, "occurrenceID": FLOWER["occurrenceID"]}])
    stream = tmp_path / "stream.jsonl"
    result = local(path, stream=stream)
    assert result.outcome is Outcome.FAILED and not stream.exists() and not result.artifacts
    assert "duplicate occurrenceID" in result.reasons[0] and "garden.tsv:3" in result.reasons[0]


def test_repeated_term_cannot_overwrite_a_column(tmp_path):
    path = archive(tmp_path, [FLOWER], change=lambda m: m.replace("individualCount", "eventDate"))
    result = local(path)
    assert result.outcome is Outcome.FAILED and "eventDate" in result.reasons[0]


def test_local_defaults_extensions_and_soft_cell_clipping(tmp_path):
    def defaults(meta):
        return (
            meta.replace("garden.tsv", "./garden.tsv")
            .replace("</files>", '</files><id index="0"/>')
            .replace(
                "</core>",
                '<field term="http://rs.tdwg.org/dwc/terms/sex" default="unknown"/>'
                '</core><extension rowType="urn:example:notes"><files>'
                '<location>notes.tsv</location></files><coreid index="0"/></extension>',
            )
        )

    row = {**FLOWER, "decimalLatitude": 0, "informationWithheld": "garden notes"}
    path = archive(tmp_path, [row, MARIGOLD], change=defaults)
    result = local(path, taxa={"Bellis perennis": "daisy"})
    (observation,) = observations(result)
    assert observation["raw"]["sex"] == "unknown"
    assert sum(observation["value"]["probabilities"]) == pytest.approx(1.0)
    assert "garden notes" not in str(observation)
    assert {
        "LOSS-DWC-GENERALIZED",
        "LOSS-DWC-UNCERTAINTY-CLIPPED",
        "LOSS-DWC-EXTENSION",
        "LOSS-DWC-TAXON-UNMAPPED",
        "LOSS-DWC-TERM-UNMAPPED",
    } <= losses(result)


def test_large_grid_and_unsupported_spatial_or_time_hints_are_visible(tmp_path):
    row = {**FLOWER, "geodeticDatum": "unrecognized"}
    path = archive(
        tmp_path, [row], change=lambda m: m.replace("<core ", '<core dateFormat="DD-MM-YYYY" ')
    )
    result = local(path, spatial={**GRID, "cell_deg": 0.005})
    (record,) = observations(result)
    assert "probabilities" not in record["value"]
    assert record["raw"]["coordinateUncertaintyInMeters"] == "30"
    assert {"LOSS-DWC-DATE-FORMAT", "LOSS-DWC-DATUM", "LOSS-DWC-UNCERTAINTY-IGNORED"} <= losses(
        result
    )


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        (lambda m: m.replace("garden.tsv", "https://example.invalid/records"), "relative"),
        (lambda m: m.replace("garden.tsv", "other.tsv"), "not in the archive"),
        (lambda m: m.replace("</files>", '</files><id index="1"/>'), "duplicate core id"),
        (lambda m: m.replace("</files>", '</files><id index="-1"/>'), "nonnegative"),
        (lambda m: m.replace("</files>", "<location>more.tsv</location></files>"), "one file"),
        (lambda m: m.replace('index="0"', 'index="one"'), "integer"),
        (lambda m: m.replace('term="http://rs.tdwg.org/dwc/terms/eventDate"', ""), "term URI"),
        (lambda m: m.replace("UTF-8", "unknown-encoding"), "unsupported encoding"),
        (lambda m: "<archive/>", "exactly one"),
    ],
)
def test_local_core_location_and_identity_are_checked(tmp_path, replay, change, reason):
    path = archive(tmp_path, [FLOWER, {**FLOWER, "occurrenceID": "garden-3"}], change=change)
    result = local(path)
    assert result.outcome is Outcome.FAILED and reason in result.reasons[0]
    assert not result.artifacts and not replay.requests


@pytest.mark.parametrize(
    ("change", "code"),
    [
        ({"decimalLatitude": None}, "NO-COORDINATES"),
        ({"decimalLongitude": 1.1}, "OUTSIDE-GRID"),
        ({"decimalLatitude": "nan"}, "ROW-SKIPPED"),
        ({"decimalLatitude": 91}, "ROW-SKIPPED"),
        ({"eventDate": ""}, "ROW-SKIPPED"),
        ({"coordinateUncertaintyInMeters": 0}, "ROW-SKIPPED"),
        ({"coordinateUncertaintyInMeters": 1e-40}, "ROW-SKIPPED"),
        ({"coordinatePrecision": -1}, "ROW-SKIPPED"),
        ({"eventDate": "2025-02-29"}, "ROW-SKIPPED"),
        ({"eventDate": "2025-01/"}, "ROW-SKIPPED"),
        ({"eventDate": "2025-02/2025-01"}, "ROW-SKIPPED"),
    ],
)
def test_local_omissions_are_reported_without_dropping_a_good_neighbor(tmp_path, change, code):
    result = local(archive(tmp_path, [{**FLOWER, **change}, MARIGOLD]))
    (kept,) = observations(result)
    assert kept["source"] == "garden-2" and result.outcome is Outcome.OK_WITH_WARNINGS
    assert f"LOSS-DWC-{code}" in losses(result)
    if code == "ROW-SKIPPED":
        assert result.diagnostics[0].span.path == "garden.tsv:2"


def test_gbif_is_denied_by_default_before_input_access(tmp_path):
    params = {"spatial": GRID, "allow_gbif": True}
    prediction = admit("gbif.occ", "ingest", params=params, config=DEFAULTS)
    assert prediction.outcome is Outcome.REFUSED
    denied = ingest("gbif.occ", tmp_path / "absent", params=params, config=DEFAULTS)
    assert denied.data["admission"] == prediction.to_dict()
    assert "api.gbif.org" in denied.reasons[0]


def query(tmp_path, **kwargs):
    path = tmp_path / "query.json"
    path.write_text(json.dumps({"datasetKey": DATASET, **kwargs}))
    return path


def search(path, config=ALLOWED, **params):
    return ingest("gbif.occ", path, params={**OPT_IN, **params}, config=config)


def flower(key, terms=FLOWER, **updates):
    """An original, synthetic Occurrence. Include the required v1 envelope fields."""
    record = {
        "key": key,
        "datasetKey": DATASET,
        "publishingOrgKey": "00000000-0000-4000-8000-000000000002",
        "license": "CC0_1_0",
        "protocol": "DWC_ARCHIVE",
        "extensions": {},
        "facts": [],
        "gadm": {},
        "identifiedByIDs": [],
        "identifiers": [],
        "issues": [],
        "media": [],
        "recordedByIDs": [],
        "relations": [],
        **terms,
    }
    if "eventDate" in terms:
        record["eventDate"] = {"from": terms["eventDate"], "to": terms["eventDate"]}
    return {**record, **updates}


def page(*rows, total=None, end=True, **fields):
    return {
        "count": len(rows) if total is None else total,
        "endOfRecords": end,
        "results": list(rows),
        **fields,
    }


class Replay:
    """Feed recorded HTTP bytes through the real HTTP parser, without a socket."""

    def __init__(self):
        self.replies = []
        self.requests = []

    def queue(self, body, status=200, headers="Content-Type: application/json\r\n"):
        if not isinstance(body, bytes):
            body = json.dumps(body).encode()
        self.replies.append(f"HTTP/1.1 {status} Replay\r\n{headers}\r\n".encode() + body)
        return "sha256:" + sha256(body).hexdigest()

    def makefile(self, mode):
        assert mode == "rb"
        return io.BytesIO(self.replies.pop(0))

    def sendall(self, data):
        assert self.replies, "unexpected request without a recorded response"
        self.requests.append(data)

    def close(self):
        pass


@pytest.fixture(autouse=True)
def replay(monkeypatch):
    recorded = Replay()

    def connect(client):
        assert (client.host, client.port, client.timeout) == (HOST, 443, 10)
        client.sock = recorded

    def no_network(*args, **kwargs):
        pytest.fail("offline controls cannot open a connection")

    monkeypatch.setattr(socket, "create_connection", no_network)
    monkeypatch.setattr(HTTPSConnection, "connect", connect)
    monkeypatch.setattr(lease, "RATE_LIMITER", lease.RateLimiter(clock=lambda: 0.0))
    return recorded


def test_distinct_ingest_boundaries(tmp_path, replay):
    local_manifest = registry().resolve("darwincore.occ")
    remote = registry().get("gbif.occ")
    assert local_manifest.runtime["network"] == "none"
    assert remote.manifest.runtime["network"] == "read"
    assert remote.manifest.runtime["network_allow"] == [HOST]
    for manifest in (local_manifest, remote.manifest):
        assert manifest.safety_class.value == "S1" and manifest.status == "experimental"
        assert manifest.directions == ("ingest",)
        assert manifest.fidelity("ingest").value == "L1"
    absent = tmp_path / "missing.json"
    assert search(absent, allow_gbif=False).outcome is Outcome.REFUSED
    assert (
        search(absent, config={**DEFAULTS, "network": {"default": "allow"}}).outcome
        is Outcome.REFUSED
    )
    strict = {**ALLOWED, "safety": {**DEFAULTS["safety"], "max_class": "S0"}}
    assert search(absent, config=strict).outcome is Outcome.REFUSED
    assert search(absent, signed=True).outcome is Outcome.FAILED
    assert search(absent, leased_hosts=[HOST]).outcome is Outcome.FAILED
    assert search(absent, lease_next=True).outcome is Outcome.FAILED
    with pytest.raises(TypeError):
        Options(leased_hosts=(HOST,))
    with pytest.raises(TypeError):
        Options(lease_next=lambda: None)
    assert admit("gbif.occ", "ingest", config=ALLOWED).outcome is Outcome.REFUSED
    assert ingest("gbif.occ", absent, config=ALLOWED).outcome is Outcome.REFUSED
    missing_grid = {"allow_gbif": True}
    prediction = admit("gbif.occ", "ingest", params=missing_grid, config=ALLOWED)
    assert prediction.outcome is Outcome.REFUSED and "spatial" in prediction.reasons[0]
    refused = ingest("gbif.occ", absent, params=missing_grid, config=ALLOWED)
    assert refused.data["admission"] == prediction.to_dict()
    src = Source.from_path(query(tmp_path))
    assert remote.ingest(src, Options(params=OPT_IN)).outcome is Outcome.REFUSED
    assert local(query(tmp_path), allow_gbif=True).outcome is Outcome.FAILED
    assert local(query(tmp_path)).outcome is Outcome.FAILED
    path = archive(tmp_path, [FLOWER])
    assert search(path).outcome is Outcome.FAILED
    assert local(path).outcome.succeeded
    assert not replay.requests


def test_two_pages_match_local_records_and_charge_both_requests(tmp_path, replay):
    first = replay.queue(page(flower(1), total=2, end=False, offset=0, limit=1))
    second = replay.queue(page(flower(2, MARIGOLD), total=2, offset=1, limit=1))
    path = query(tmp_path, maxPages=3, limit=1)
    assert admit("gbif.occ", "ingest", params=OPT_IN, config=ALLOWED).outcome is Outcome.OK
    result = search(path)
    rows = observations(result)
    assert result.data["dataset"] == {
        "datasetKey": DATASET,
        "limit": 1,
        "count": 2,
        "complete": True,
        "pages": 2,
    }
    assert [i["hash"] for i in result.inputs] == [Source.from_path(path).hash, first, second]
    assert len(replay.requests) == 2
    for offset, request in enumerate(replay.requests):
        assert (
            request.split(b"\r\n")[0]
            == (
                f"GET /v1/occurrence/search?datasetKey={DATASET}&limit=1&offset={offset} HTTP/1.1"
            ).encode()
        )
        assert b"Host: api.gbif.org\r\n" in request and b"User-Agent: gnn-connector " in request
        assert b"Authorization" not in request and b"Cookie" not in request
    other = local(archive(tmp_path, [FLOWER, MARIGOLD]))
    assert result.data["spatial"] == other.data["spatial"]
    assert result.data["trust_profile_hash"] == other.data["trust_profile_hash"]
    assert losses(result) == losses(other) | {"LOSS-DWC-TERM-UNMAPPED"}
    for row, expected in zip(rows, observations(other), strict=True):
        assert row.pop("connector") == "gbif.occ" and expected.pop("connector") == "darwincore.occ"
        metadata = row["raw"].pop("gbif")
        assert metadata["datasetKey"] == DATASET and metadata["license"] == "CC0_1_0"
        assert row == expected
    replay.queue(page())
    assert observations(search(path)) == []
    assert search(path).outcome is Outcome.REFUSED
    assert len(replay.requests) == 3


def test_short_pages_advance_by_returned_rows_and_stop_at_end(tmp_path, replay):
    replay.queue(page(flower(1, occurrenceID="  "), total=2, end=False))
    replay.queue(page(flower(2, MARIGOLD, taxonKey=27), total=2))
    result = search(query(tmp_path, maxPages=3))
    first, second = observations(result)
    assert first["source"] == "gbif:1" and second["raw"]["gbif"]["taxonKey"] == 27
    assert len(replay.requests) == 2 and b"limit=20&offset=1 " in replay.requests[1]


@pytest.mark.parametrize(
    ("fields", "event", "precision", "utc"),
    [
        ({"year": 2025}, "2025", "year", "2024-12-31T23:00:00Z"),
        ({"year": 2025, "month": 5}, "2025-05", "month", "2025-04-30T23:00:00Z"),
        ({"year": 2025, "month": 5, "day": 2}, "2025-05-02", "day", "2025-05-01T23:00:00Z"),
        (
            {"eventDate": {"from": "2025-05", "to": "2025-06"}},
            "2025-05/2025-06",
            "interval",
            "2025-04-30T23:00:00Z",
        ),
        ({"eventDate": "2025-05-01/12"}, "2025-05-01/12", "interval", "2025-04-30T23:00:00Z"),
        ({"eventDate": "2025-05-07T08:00"}, "2025-05-07T08:00", "instant", "2025-05-07T07:00:00Z"),
    ],
)
def test_gbif_date_precision_and_stable_fallback_identity(
    tmp_path, replay, fields, event, precision, utc
):
    row = {k: v for k, v in FLOWER.items() if k not in ("eventDate", "occurrenceID")}
    replay.queue(page(flower(17, row, **fields)))
    result = search(query(tmp_path), clock={"zone": "+01:00"})
    (record,) = observations(result)
    assert record["source"] == "gbif:17" and record["time"] == utc
    assert record["raw"]["date_precision"] == precision and record["raw"]["eventDate"] == event
    assert ("LOSS-DWC-DATE-PRECISION" in losses(result)) == (
        precision in {"year", "month", "interval"}
    )
    assert ("LOSS-DWC-LOCAL-TIME" in losses(result)) == (precision == "instant")


def test_cli_uses_the_same_admission_and_transport(tmp_path, replay, capsys, monkeypatch):
    monkeypatch.delenv("GNN_CONNECTOR_SAFETY_MAX_CLASS", raising=False)
    monkeypatch.delenv("GNN_CONNECTOR_TRUST_PROFILE", raising=False)
    prefix = ["--config-dir", str(tmp_path)]
    args = ["--param", "allow_gbif=true", "--param", "spatial=" + json.dumps(GRID)]
    check = [*prefix, "admit", "gbif.occ", "--direction", "ingest", *args]
    assert cli.main(check) == 1 and json.loads(capsys.readouterr().out)["outcome"] == "refused"
    (tmp_path / "gnn-connector.yaml").write_text("network:\n  allow: [api.gbif.org]\n")
    assert cli.main(check) == 0 and not replay.requests
    predicted = json.loads(capsys.readouterr().out)
    replay.queue(page(flower(1)))
    output = tmp_path / "rows.jsonl"
    assert (
        cli.main([*prefix, "ingest", "gbif.occ", str(query(tmp_path)), *args, "-o", str(output)])
        == 0
    )
    assert json.loads(capsys.readouterr().out)["data"]["admission"] == predicted
    assert json.loads(output.read_bytes())["source"] == "garden-1" and len(replay.requests) == 1


@pytest.mark.parametrize("scope", ["rate_limit", "rate_limits"])
def test_stricter_operator_budget_refuses_the_next_page_before_contact(tmp_path, replay, scope):
    budget = {"requests": 1, "window_seconds": 300}
    limits = budget if scope == "rate_limit" else {"gbif.occ": budget}
    config = {**ALLOWED, "network": {**ALLOWED["network"], scope: limits}}
    stream = tmp_path / "garden.jsonl"
    stream.write_bytes(b"")
    replay.queue(page(flower(1), total=2, end=False))
    result = search(query(tmp_path, limit=1, maxPages=2), config=config, stream=stream)
    assert result.outcome is Outcome.REFUSED and not result.artifacts
    assert "rate limit exhausted" in result.reasons[0] and "operator" in result.reasons[0]
    assert result.data["admission"]["outcome"] == "refused"
    assert result.data["admission"]["checks"][-1]["passed"] is False
    assert len(replay.requests) == 1 and stream.read_bytes() == b""
    assert result.data["completed_pages"] == 1


def test_duplicate_publisher_id_ends_paging_immediately(tmp_path, replay):
    replay.queue(page(flower(1), flower(2), end=False, total=4))
    result = search(query(tmp_path, maxPages=2, limit=2))
    assert result.outcome is Outcome.FAILED and "duplicate occurrenceID" in result.reasons[0]
    assert "page 1" in result.reasons[0] and len(replay.requests) == 1
    assert not result.artifacts


def test_changing_count_does_not_commit_a_partial_batch(tmp_path, replay):
    first = replay.queue(page(flower(1), total=2, end=False))
    second = replay.queue(page(flower(2, MARIGOLD), total=3, end=False))
    result = search(query(tmp_path, maxPages=3, limit=1))
    assert result.outcome is Outcome.FAILED and not result.artifacts
    assert "page 2" in result.reasons[0] and "changed" in result.reasons[0]
    assert len(replay.requests) == 2
    assert result.data["completed_pages"] == 1
    assert [i["hash"] for i in result.inputs[1:]] == [first, second]


@pytest.mark.parametrize("option", ["trust_profile", "trust_mapping"])
def test_explicit_empty_trust_settings_do_not_select_defaults(tmp_path, replay, option):
    result = search(query(tmp_path), **{option: ""})
    assert result.outcome is Outcome.FAILED and not replay.requests
    assert "trust profile" in result.reasons[0]


def test_bad_mapping_never_contacts_gbif(tmp_path, replay):
    path = query(tmp_path)
    profile = tmp_path / "bad.yml"
    profile.write_text("profile: [")
    for params in ({"spatial": {}}, {"trust_mapping": "unknown"}, {"trust_profile": profile}):
        result = search(path, **params)
        assert result.outcome is Outcome.FAILED and not result.artifacts
        assert result.diagnostics[0].code == "GC-DWC-003"
    assert not replay.requests


def test_bad_clock_never_contacts_gbif(tmp_path, replay):
    result = search(query(tmp_path), clock={"zone": "unknown"})
    assert result.outcome is Outcome.FAILED and "zone" in result.reasons[0]
    assert not replay.requests


def test_withheld_location_is_reported_even_when_coordinates_are_missing(tmp_path, replay):
    replay.queue(page(flower(1, informationWithheld="garden details", decimalLatitude=None)))
    result = search(query(tmp_path))
    assert observations(result) == []
    assert {"LOSS-DWC-NO-COORDINATES", "LOSS-DWC-GENERALIZED"} <= losses(result)
    assert "garden details" not in str(result.to_dict())


def test_page_cap_is_explicit_and_offset_counts_input_rows(tmp_path, replay):
    replay.queue(page(flower(1, occurrenceStatus="NOT_DETECTED"), total=5, end=False))
    replay.queue(page(flower(2, MARIGOLD), total=5, end=False))
    result = search(query(tmp_path, limit=1, maxPages=2))
    assert result.outcome is Outcome.OK_WITH_WARNINGS
    assert result.data["dataset"]["complete"] is False
    assert result.data["occurrences"] == 2 and result.data["dataset"]["count"] == 5
    assert len(replay.requests) == 2 and b"offset=1 " in replay.requests[1]
    assert {"LOSS-GBIF-PAGE-LIMIT", "LOSS-DWC-ABSENCE"} <= losses(result)
    (row,) = observations(result)
    assert row["source"] == "garden-2"


@pytest.mark.parametrize(
    "bad",
    [
        {},
        {"datasetKey": "*"},
        {"datasetKey": [DATASET]},
        {"datasetKey": DATASET + "&limit=1"},
        {"datasetKey": DATASET, "url": "https://example.invalid/"},
        {"datasetKey": DATASET, "offset": 1},
        {"datasetKey": DATASET, "limit": 0},
        {"datasetKey": DATASET, "limit": 51},
        {"datasetKey": DATASET, "maxPages": 4},
        {"datasetKey": DATASET, "maxPages": True},
        {"datasetKey": DATASET, "limit": 1.5},
        b'{"datasetKey":1,"datasetKey":2}',
        b" " * 4097,
        b"\xff",
        b"[]",
    ],
)
def test_invalid_scope_or_bounds_never_request_a_page(tmp_path, replay, bad):
    path = tmp_path / "garden.json"
    path.write_bytes(bad if isinstance(bad, bytes) else json.dumps(bad).encode())
    result = search(path)
    assert result.outcome is Outcome.FAILED and not result.artifacts and not replay.requests
    assert result.diagnostics[0].code == "GC-GBIF-001"


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"key": 1}, "duplicate GBIF"),
        ({"key": True}, "integer key"),
        ({"occurrenceID": "garden-1"}, "duplicate occurrenceID"),
        ({"datasetKey": DATASET[:-1] + "9"}, "datasetKey"),
        ({"license": None}, "license"),
        ({"license": "not-declared"}, "license"),
        ({"issues": None}, "issues"),
        ({"publishingOrgKey": "not-a-uuid"}, "publishingOrgKey"),
        ({"taxonKey": {}}, "taxonKey"),
        ({"scientificName": ["Calendula officinalis"]}, "scientificName"),
        ({"decimalLongitude": True}, "decimalLongitude"),
        ({"decimalLatitude": "0.25"}, "decimalLatitude"),
        ({"year": 2025, "day": 20, "eventDate": None}, "year/month/day"),
        ({"eventDate": {"to": "2025-01-01"}}, "eventDate"),
        ({"occurrenceStatus": "UNCERTAIN"}, "occurrenceStatus"),
    ],
)
def test_invalid_second_page_discards_every_record(tmp_path, replay, change, reason):
    replay.queue(page(flower(1), total=2, end=False))
    replay.queue(page({**flower(2, MARIGOLD), **change}, total=2))
    stream = tmp_path / "garden.jsonl"
    result = search(query(tmp_path, limit=1, maxPages=2), stream=stream)
    assert result.outcome is Outcome.FAILED and reason in result.reasons[0]
    assert len(replay.requests) == 2 and not result.artifacts and not stream.exists()


@pytest.mark.parametrize(
    ("body", "reason"),
    [
        (b"\xff", "UTF-8"),
        (b"{", "JSON"),
        (b'{"count":0,"count":1}', "distinct"),
        (b'{"count":NaN}', "JSON"),
        ([], "object"),
        ({}, "results"),
        (page(end=False, total=2), "endOfRecords"),
        (page(flower(1), total=2), "endOfRecords"),
        (page(flower(1), end=1), "endOfRecords"),
        (page(flower(1), offset=2), "offset"),
        (page(flower(1), limit=5), "limit"),
        (page(flower(1), total=True), "count"),
        (page(flower(1), total=2**63, end=False), "count"),
        (page(flower(1), flower(2, MARIGOLD)), "limit"),
    ],
)
def test_bad_paging_cannot_silently_advance(tmp_path, replay, body, reason):
    replay.queue(body)
    result = search(query(tmp_path, limit=1, maxPages=3))
    assert result.outcome is Outcome.FAILED and not result.artifacts
    assert result.diagnostics[0].code == "GC-GBIF-003"
    assert reason in result.reasons[0] and len(replay.requests) == 1


@pytest.mark.parametrize(
    ("status", "extra", "body", "reason"),
    [
        (302, "Location: https://example.invalid/\r\n", b"discard", "HTTP 302"),
        (429, "Retry-After: 100\r\n", b"discard", "rate limited"),
        (500, "", b"discard", "HTTP 500"),
        (200, "Content-Encoding: gzip\r\n", b"discard", "uncompressed"),
        (200, "Content-Length: 1048577\r\n", b"", "byte limit"),
        (200, "", b" " * 1048577, "byte limit"),
        (200, "Content-Length: 200\r\n", b"{}", "incomplete"),
    ],
)
def test_http_failure_stops_without_retry_or_redirect(
    tmp_path, replay, status, extra, body, reason
):
    replay.queue(body, status, "Content-Type: application/json\r\n" + extra)
    result = search(query(tmp_path, maxPages=3))
    assert result.outcome is Outcome.FAILED and not result.artifacts
    assert result.diagnostics[0].code == "GC-GBIF-002"
    assert reason in result.reasons[0] and "discard" not in str(result.to_dict())
    assert len(replay.requests) == 1


def test_wrong_media_type_does_not_reach_the_parser(tmp_path, replay):
    replay.queue(page(), headers="Content-Type: text/html\r\n")
    result = search(query(tmp_path))
    assert result.outcome is Outcome.FAILED and "application/json" in result.reasons[0]
    assert result.diagnostics[0].code == "GC-GBIF-002" and len(replay.requests) == 1


def test_timeout_does_not_retry_or_expose_transport_details(tmp_path, replay, monkeypatch):
    def timeout(client):
        raise TimeoutError("local details")

    replay.queue(page())
    monkeypatch.setattr(HTTPSConnection, "getresponse", timeout)
    result = search(query(tmp_path, maxPages=3))
    assert result.outcome is Outcome.FAILED and "TimeoutError" in result.reasons[0]
    assert "local details" not in str(result.to_dict()) and len(replay.requests) == 1
