"""Opt-in GBIF v1 occurrence search. Only a dataset UUID and bounded paging go on the wire."""

from __future__ import annotations

import json
from http.client import HTTPException, HTTPSConnection
from typing import Any, TypeGuard
from urllib.parse import urlencode
from uuid import UUID

from gnn_connector.connectors.base import Options, Source
from gnn_connector.connectors.darwincore import (
    KEPT,
    DwcError,
    Occurrence,
    OccurrenceBatch,
    OccurrenceConnector,
)
from gnn_connector.core.admission import AdmissionRequest, AdmissionResult
from gnn_connector.core.hashing import sha256_bytes
from gnn_connector.core.loss import LossItem, LossSeverity
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.results import OperationResult

HOST = "api.gbif.org"
SEARCH = "/v1/occurrence/search"
MAX_PAGE_BYTES = 1024 * 1024
MAX_LIMIT = 50
MAX_PAGES = 3
TIMEOUT = 10
QUERY = "GC-GBIF-001"
TRANSPORT = "GC-GBIF-002"
RESPONSE = "GC-GBIF-003"
NUMERIC = {
    "decimalLatitude",
    "decimalLongitude",
    "coordinatePrecision",
    "coordinateUncertaintyInMeters",
    "individualCount",
}
METADATA = {"key", "datasetKey", "license", "issues", "publishingOrgKey", "taxonKey"}
LICENSES = {"CC0_1_0", "CC_BY_4_0", "CC_BY_NC_4_0", "UNSPECIFIED", "UNSUPPORTED"}


def _distinct(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate JSON property")
    return result


def _object(raw: bytes, what: str, code: str) -> dict[str, Any]:
    try:
        obj = json.loads(raw.decode("utf-8"), object_pairs_hook=_distinct)
        # Reject non-finite numbers and unpaired surrogates before forming any records.
        json.dumps(obj, allow_nan=False, ensure_ascii=False).encode("utf-8")
    except (ValueError, RecursionError) as exc:
        raise DwcError(f"{what}: expected valid UTF-8 JSON with distinct properties", code) from exc
    if not isinstance(obj, dict):
        raise DwcError(f"{what}: expected a JSON object", code)
    return obj


def _is_uuid(value: object) -> TypeGuard[str]:
    try:
        return isinstance(value, str) and str(UUID(value)) == value.lower()
    except ValueError:
        return False


def _query(src: Source) -> tuple[str, int, int]:
    if len(src.data) > 4096:
        raise DwcError("GBIF query exceeds 4096 bytes", QUERY)
    query = _object(src.data, "GBIF query", QUERY)
    if set(query) - {"datasetKey", "limit", "maxPages"}:
        raise DwcError("GBIF query accepts only datasetKey, limit and maxPages", QUERY)
    dataset = query.get("datasetKey")
    if not _is_uuid(dataset):
        raise DwcError("GBIF query requires one hyphenated datasetKey UUID", QUERY)
    limit = query.get("limit", 20)
    pages = query.get("maxPages", 1)
    if type(limit) is not int or not 1 <= limit <= MAX_LIMIT:
        raise DwcError(f"limit must be an integer from 1 to {MAX_LIMIT}", QUERY)
    if type(pages) is not int or not 1 <= pages <= MAX_PAGES:
        raise DwcError(f"maxPages must be an integer from 1 to {MAX_PAGES}", QUERY)
    return dataset.lower(), limit, pages


def _get(dataset: str, limit: int, offset: int) -> bytes:
    """One direct TLS request. No proxies, credentials, redirects, retries or decompression."""
    query = urlencode({"datasetKey": dataset, "limit": limit, "offset": offset})
    client = HTTPSConnection(HOST, timeout=TIMEOUT)
    try:
        client.request(
            "GET",
            f"{SEARCH}?{query}",
            headers={
                "Accept": "application/json",
                "User-Agent": "gnn-connector (+https://github.com/ActiveInferenceInstitute/gnn-connector)",
            },
        )
        with client.getresponse() as response:
            if response.status != 200:
                hint = " (rate limited, reduce the query rate)" if response.status == 429 else ""
                raise DwcError(f"GBIF HTTP {response.status}{hint}", TRANSPORT)
            if response.headers.get_content_type() != "application/json":
                raise DwcError("GBIF response must have type application/json", TRANSPORT)
            if response.getheader("Content-Encoding", "identity").lower() != "identity":
                raise DwcError("GBIF response must be uncompressed", TRANSPORT)
            size = response.length
            if size is not None and size > MAX_PAGE_BYTES:
                raise DwcError("GBIF response exceeds the page byte limit", TRANSPORT)
            raw = response.read(MAX_PAGE_BYTES + 1)
            if len(raw) > MAX_PAGE_BYTES:
                raise DwcError("GBIF response exceeds the page byte limit", TRANSPORT)
            if size is not None and len(raw) != size:
                raise DwcError("incomplete GBIF response", TRANSPORT)
            return raw
    except (OSError, HTTPException) as exc:
        raise DwcError(f"GBIF request failed ({type(exc).__name__})", TRANSPORT) from exc
    finally:
        client.close()


def _page(raw: bytes, offset: int, limit: int, total: int | None) -> tuple[list[Any], int, bool]:
    page = _object(raw, "GBIF page", RESPONSE)
    for key, expected in (("limit", limit), ("offset", offset)):
        if key in page and (type(page[key]) is not int or page[key] != expected):
            raise DwcError(f"GBIF returned a different {key}", RESPONSE)
    rows, count, end = page.get("results"), page.get("count"), page.get("endOfRecords")
    if not isinstance(rows, list) or len(rows) > limit:
        raise DwcError("GBIF results must be an array within the requested limit", RESPONSE)
    if type(count) is not int or not 0 <= count < 2**63 or (total is not None and total != count):
        raise DwcError("GBIF count missing, invalid or changed during paging", RESPONSE)
    next_offset = offset + len(rows)
    if (
        type(end) is not bool
        or next_offset > count
        or end != (next_offset == count)
        or (not end and not rows)
    ):
        raise DwcError("GBIF endOfRecords, count and page size disagree", RESPONSE)
    return rows, count, end


def _date(item: dict[str, Any]) -> str | None:
    """Preserve the precision of an ISO string, interval or contiguous date components."""
    date = item.get("eventDate")
    if isinstance(date, str):
        return date.strip()
    if isinstance(date, dict):
        start, stop = date.get("from"), date.get("to")
        if isinstance(start, str) and isinstance(stop, str) and start and stop:
            return f"{start}/{stop}" if start != stop else start
    if date is not None:
        raise DwcError("invalid GBIF eventDate, expected ISO text or from/to bounds", RESPONSE)
    parts: list[str] = []
    for i, name in enumerate(("year", "month", "day")):
        component = item.get(name)
        if component is not None:
            if type(component) is not int or len(parts) != i:
                raise DwcError("invalid or incomplete GBIF year/month/day fields", RESPONSE)
            parts.append(f"{component:04d}" if name == "year" else f"{component:02d}")
    return "-".join(parts) or None


def _occurrence(item: Any, dataset: str, seen: set[int]) -> Occurrence:
    scope = item.get("datasetKey") if isinstance(item, dict) else None
    if not _is_uuid(scope) or scope.lower() != dataset:
        raise DwcError("GBIF occurrence outside the requested datasetKey", RESPONSE)
    key = item.get("key")
    if type(key) is not int or not 0 < key < 2**63:
        raise DwcError("GBIF occurrence requires a positive integer key", RESPONSE)
    if key in seen:
        raise DwcError("duplicate GBIF occurrence key", RESPONSE)
    seen.add(key)
    if not _is_uuid(item.get("publishingOrgKey")):
        raise DwcError("GBIF publishingOrgKey must be a UUID", RESPONSE)
    taxon = item.get("taxonKey")
    if "taxonKey" in item and (type(taxon) is not int or not -(2**31) <= taxon < 2**31):
        raise DwcError("GBIF taxonKey must be a 32-bit integer", RESPONSE)
    license_id = item.get("license")
    if not isinstance(license_id, str) or license_id not in LICENSES:
        raise DwcError("missing or unrecognized GBIF license declaration", RESPONSE)
    issues = item.get("issues")
    if not isinstance(issues, list) or not all(isinstance(issue, str) for issue in issues):
        raise DwcError("GBIF issues must be a list of strings", RESPONSE)
    terms = {}
    for name in (*KEPT, "dataGeneralizations", "informationWithheld"):
        value = _date(item) if name == "eventDate" else item.get(name)
        if value is None:
            continue
        if name in NUMERIC:
            if type(value) not in (int, float) or (
                name == "individualCount" and (type(value) is not int or not 0 <= value < 2**31)
            ):
                raise DwcError(f"invalid GBIF number for {name}", RESPONSE)
        elif not isinstance(value, str):
            raise DwcError(f"invalid GBIF text for {name}", RESPONSE)
        if str(value).strip():
            terms[name] = str(value).strip()
    if "occurrenceStatus" in terms and terms["occurrenceStatus"] not in {
        "PRESENT",
        "ABSENT",
        "DETECTED",
        "NOT_DETECTED",
    }:
        raise DwcError("unrecognized GBIF occurrenceStatus", RESPONSE)
    metadata = {name: item[name] for name in METADATA if name in item}
    return Occurrence(f"gbif:{key}", terms, metadata={"gbif": metadata})


class GbifOccConnector(OccurrenceConnector):
    """Read a bounded search after admission, without supplying a signature claim."""

    def network_hosts(self, direction: str, opts: Options | None = None) -> tuple[str, ...]:
        return (HOST,) if direction == "ingest" else ()

    def admit(self, request: AdmissionRequest) -> AdmissionResult:
        result = super().admit(request)
        if result.outcome is not Outcome.OK:
            return result
        reason = ""
        if request.params.get("allow_gbif") is not True:
            reason = "GBIF search requires explicit allow_gbif=true"
        elif HOST not in request.policy.network_allow or request.network_hosts != (HOST,):
            reason = f"explicitly allow {HOST} in network.allow"
        elif "spatial" not in request.params:
            reason = "GBIF search requires a spatial grid declaration"
        if reason:
            result.outcome = Outcome.REFUSED
            result.reasons.append(reason)
        result.checks.append({"check": "gbif_opt_in", "passed": not reason, "detail": reason})
        return result

    def _read(self, src: Source, opts: Options) -> OccurrenceBatch | OperationResult:
        if (
            opts.params.get("allow_gbif") is not True
            or opts.leased_hosts != (HOST,)
            or opts.lease_next is None
        ):
            return OperationResult.refused("ingest", self.id, ["GBIF requires an admitted lease"])
        dataset, limit, pages = _query(src)
        batch = OccurrenceBatch(dataset={"datasetKey": dataset, "limit": limit})
        seen: set[int] = set()
        total = None
        for page in range(pages):
            if page:
                refused = opts.lease_next()
                if refused is not None:
                    refused.data["completed_pages"] = page
                    refused.inputs = [src.ref(), *batch.inputs]
                    return refused
            offset = len(batch.rows)
            try:
                raw = _get(dataset, limit, offset)
                batch.inputs.append(
                    {"name": f"gbif-offset-{offset}.json", "hash": sha256_bytes(raw)}
                )
                results, total, end = _page(raw, offset, limit, total)
                for item in results:
                    batch.append(_occurrence(item, dataset, seen))
                    batch.terms.update(set(item) - METADATA)
            except DwcError as exc:
                failure = self._fail(src, f"page {page + 1} (offset {offset}): {exc}", exc.code)
                failure.data["completed_pages"] = page
                failure.inputs = [src.ref(), *batch.inputs]
                return failure
            batch.dataset.update(count=total, complete=end, pages=page + 1)
            if end:
                break
        else:
            batch.losses.append(
                LossItem(
                    "LOSS-GBIF-PAGE-LIMIT",
                    LossSeverity.WARN,
                    f"maxPages reached after {len(batch.rows)} of {total} occurrences",
                )
            )
        return batch
