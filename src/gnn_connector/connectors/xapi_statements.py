"""``xapi.statements``: xAPI 1.0.3 learning records as pseudonymous observation streams (W8).

Statements from a file (a JSON array, a ``StatementResult`` with
``statements``, one statement, or JSON Lines) are grouped into one stream per
actor and ordered by ``timestamp`` (then file order). The stream key is a
pseudonym of the actor's inverse functional identifier
(:mod:`gnn_connector.connectors.pseudonym`, salted by ``pseudonym_salt``):
email addresses, account names, OpenIDs and display names are never copied.

* The verb is the observed activity: ``verb.id``, or its ``verb_map`` label,
  indexed among the model's observation labels (or ``observation_labels``).
  With a model (``model_cir``), every actor's stream is filtered exactly as
  ``xes.log`` filters a trace (:mod:`gnn_connector.connectors.eventstream`).
* ``result.success`` and ``result.completion`` are further categorical
  observations (``success_factor``, ``completion_factor``: 0 false, 1 true);
  ``result.score`` (``scaled`` or ``raw``) is binned by a declared
  :mod:`core.discretize` strategy (``score``).
* Voiding statements (verb ``http://adlnet.gov/expapi/verbs/voided``) remove
  the statement they void, and themselves.

Statements are checked against the xAPI 1.0.3 data rules the connector
relies on (actor with exactly one identifier, verb IRI, object, score
ranges, version ``1.0.x``); a violation is an error.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from gnn_connector.connectors.base import Connector, Options, Source
from gnn_connector.connectors.eventstream import (
    Event,
    Settings,
    Stream,
    Track,
    build_record,
    filter_streams,
    ingest_result,
    model_track,
    settings_or_failure,
)
from gnn_connector.connectors.pseudonym import Pseudonyms
from gnn_connector.core.diagnostics import Diagnostic, Span, error, warning
from gnn_connector.core.discretize import DiscretizationError, Strategy, from_declaration
from gnn_connector.core.hashing import canonical_json
from gnn_connector.core.loss import LossItem, LossReport, LossSeverity
from gnn_connector.core.results import OperationResult
from gnn_connector.core.schemas import schema_errors
from gnn_connector.core.time import TimeError, normalize

MAX_STATEMENTS = 1_000_000  # GC-PRF-001
VOIDED = "http://adlnet.gov/expapi/verbs/voided"
IFIS = ("mbox", "mbox_sha1sum", "openid", "account")


class XapiError(ValueError):
    pass


def _obj(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def statements_of(data: bytes) -> list[Any]:
    text = data.decode("utf-8")
    try:
        documents: list[Any] = [json.loads(text)]
    except RecursionError:
        raise XapiError("JSON nested too deeply") from None
    except ValueError:
        documents = []
        for number, line in enumerate(text.splitlines(), start=1):
            if not line.strip():
                continue
            try:
                documents.append(json.loads(line))
            except RecursionError:
                raise XapiError(f"line {number}: JSON nested too deeply") from None
            except ValueError as exc:
                raise XapiError(f"line {number}: malformed JSON: {str(exc)[:120]}") from None
    out: list[Any] = []
    for document in documents:
        if isinstance(document, list):
            out.extend(document)
        elif isinstance(document, dict) and isinstance(document.get("statements"), list):
            out.extend(document["statements"])
        elif isinstance(document, dict) and "verb" in document:
            out.append(document)
        else:
            raise XapiError("not xAPI statements (a list, a StatementResult or a statement)")
        if len(out) > MAX_STATEMENTS:
            raise XapiError(f"more than {MAX_STATEMENTS} statements (GC-PRF-001)")
    return out


def identifier(agent: Any) -> str | None:
    """The canonical inverse functional identifier of an Agent or Identified Group."""
    if not isinstance(agent, dict):
        return None
    present = [k for k in IFIS if k in agent]
    if len(present) != 1:
        return None
    key = present[0]
    value = agent[key]
    if key == "account":
        if not (
            isinstance(value, dict)
            and isinstance(value.get("homePage"), str)
            and isinstance(value.get("name"), str)
        ):
            return None
        value = {"homePage": value["homePage"], "name": value["name"]}
    elif not isinstance(value, str) or (key == "mbox" and not value.startswith("mailto:")):
        return None
    return canonical_json({key: value}).decode("utf-8")


def problems(statement: Any) -> list[str]:
    """Violations of the xAPI 1.0.3 rules this connector relies on."""
    if not isinstance(statement, dict):
        return ["a statement is not an object"]
    out = []
    actor = statement.get("actor")
    kind = actor.get("objectType", "Agent") if isinstance(actor, dict) else None
    if not isinstance(actor, dict):
        out.append("actor is missing")
    elif kind not in ("Agent", "Group"):
        out.append(f"actor objectType {kind!r} is not Agent or Group")
    elif kind == "Agent" and identifier(actor) is None:
        out.append("an Agent actor needs exactly one inverse functional identifier")
    elif (
        kind == "Group" and identifier(actor) is None and not isinstance(actor.get("member"), list)
    ):
        out.append("an anonymous Group actor needs a member list")
    verb = statement.get("verb")
    if not isinstance(verb, dict) or not isinstance(verb.get("id"), str) or ":" not in verb["id"]:
        out.append("verb.id is not an IRI")
    if not isinstance(statement.get("object"), dict):
        out.append("object is missing")
    version = statement.get("version")
    if version is not None and not str(version).startswith("1.0."):
        out.append(f"version {version!r} is not 1.0.x")
    score = _obj(statement.get("result")).get("score")
    if score is not None:
        out.extend(_score_problems(score))
    return out


def _score_problems(score: Any) -> list[str]:
    if not isinstance(score, dict):
        return ["result.score is not an object"]
    numbers: dict[str, float] = {k: score[k] for k in ("scaled", "raw", "min", "max") if k in score}
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in numbers.values()):
        return ["result.score values are not numbers"]
    out = []
    if "scaled" in numbers and not -1 <= numbers["scaled"] <= 1:
        out.append("result.score.scaled is outside [-1, 1]")
    low, high = numbers.get("min"), numbers.get("max")
    if low is not None and high is not None and not low < high:
        out.append("result.score.min is not below max")
    raw = numbers.get("raw")
    if raw is not None and ((low is not None and raw < low) or (high is not None and raw > high)):
        out.append("result.score.raw is outside [min, max]")
    return out


@dataclass
class _Score:
    factor: str
    strategy: Strategy
    field: str


@dataclass
class _Item:
    position: int
    statement: dict[str, Any]
    stream: str
    order: tuple[int, str, int]


class XapiStatementsConnector(Connector):
    """Implements the directions declared in ``xapi.statements.yaml``."""

    def ingest(self, src: Source, opts: Options | None = None) -> OperationResult:
        params = dict(opts.params) if opts else {}
        settings = settings_or_failure(self.id, "GC-XAPI", params)
        if isinstance(settings, OperationResult):
            return settings
        try:
            statements = statements_of(src.data)
            score = self._score(params.get("score"))
        except (XapiError, UnicodeDecodeError, DiscretizationError, KeyError, TypeError) as exc:
            return OperationResult.failed("ingest", self.id, str(exc))
        chosen = model_track(self.id, params, "verb")
        if isinstance(chosen, OperationResult):
            return chosen
        diagnostics: list[Diagnostic] = []
        counts = {"voided": 0, "context_agents": 0, "responses": 0, "extensions": 0}
        valid: list[tuple[int, dict[str, Any]]] = []
        for position, statement in enumerate(statements):
            found = problems(statement)
            if found:
                diagnostics.append(
                    error(
                        "GC-XAPI-001",
                        f"statement {position}: {'; '.join(found)}",
                        span=Span(file=src.name, path=f"statements/{position}"),
                    )
                )
                continue
            valid.append((position, statement))
        voided = {
            str(s["object"].get("id"))
            for _, s in valid
            if s["verb"]["id"] == VOIDED and s["object"].get("objectType") == "StatementRef"
        }
        kept = [
            (p, s) for p, s in valid if s["verb"]["id"] != VOIDED and str(s.get("id")) not in voided
        ]
        counts["voided"] = len(valid) - len(kept)
        pseudonyms = Pseudonyms(params.get("pseudonym_salt"))
        verb_map = {str(k): str(v) for k, v in (params.get("verb_map") or {}).items()}
        items = [self._item(p, s, pseudonyms, settings, counts) for p, s in kept]
        streams = self._streams(items, chosen, verb_map)
        filtered = filter_streams(settings, streams, src.name)
        filtered.diagnostics[:0] = diagnostics
        extra = self._result_records(items, filtered.records, settings, params, score, filtered)
        if settings.stream is not None:
            filtered.written += sum(1 for r in extra if settings.stream.append(r))
        filtered.records.extend(extra)
        return ingest_result(
            settings,
            filtered,
            [src.ref()],
            {
                "statements": len(statements),
                "voided": counts["voided"],
                "pseudonyms": pseudonyms.attest(),
                **({"discretization": {score.factor: score.strategy.record()}} if score else {}),
            },
            self._loss(pseudonyms, counts),
            summaries_name="actors.json",
        )

    @staticmethod
    def _score(raw: Any) -> _Score | None:
        if raw is None:
            return None
        if not isinstance(raw, dict) or not isinstance(raw.get("factor"), str):
            raise XapiError("score needs {factor, discretize, field?}")
        field = str(raw.get("field", "scaled"))
        if field not in ("scaled", "raw"):
            raise XapiError(f"score.field {field!r} is not scaled or raw")
        return _Score(raw["factor"], from_declaration(raw["discretize"]), field)

    @staticmethod
    def _item(
        position: int,
        statement: dict[str, Any],
        pseudonyms: Pseudonyms,
        settings: Settings,
        counts: dict[str, int],
    ) -> _Item:
        actor = statement["actor"]
        ifi = identifier(actor)
        if ifi is not None:
            prefix = "group" if actor.get("objectType") == "Group" else "actor"
            stream = pseudonyms.key(prefix, ifi)
        else:  # each anonymous group is distinct (xAPI 1.0.3, 2.4.2.2)
            stream = pseudonyms.key("anonymous-group", f"{statement.get('id')}:{position}")
        context = _obj(statement.get("context"))
        if context.get("instructor") or context.get("team"):
            counts["context_agents"] += 1
        result = _obj(statement.get("result"))
        if "response" in result:
            counts["responses"] += 1
        if result.get("extensions") or context.get("extensions"):
            counts["extensions"] += 1
        stamp = statement.get("timestamp") or statement.get("stored")
        try:
            moment = normalize(str(stamp), settings.clock).seconds if stamp else None
        except TimeError:
            moment = None
        order = (0, f"{moment:020.6f}", position) if moment is not None else (1, "", position)
        return _Item(position, statement, stream, order)

    @staticmethod
    def _object(statement: dict[str, Any]) -> str:
        target = statement["object"]
        kind = target.get("objectType", "Activity")
        if kind == "Activity" and isinstance(target.get("id"), str):
            return str(target["id"])
        return str(kind)  # an Agent, Group or (Sub)Statement object is not copied

    def _streams(self, items: list[_Item], track: Track, verb_map: dict[str, str]) -> list[Stream]:
        grouped: dict[str, list[_Item]] = {}
        for item in items:
            grouped.setdefault(item.stream, []).append(item)
        streams = []
        for key in sorted(grouped):
            members = sorted(grouped[key], key=lambda i: i.order)
            events = []
            for item in members:
                statement = item.statement
                verb = str(statement["verb"]["id"])
                result = _obj(statement.get("result"))
                content = {
                    "id": statement.get("id"),
                    "actor": key,
                    "verb": verb,
                    "object": self._object(statement),
                    "timestamp": statement.get("timestamp") or statement.get("stored"),
                    "result": {
                        k: result[k] for k in ("score", "success", "completion", "duration")
                        if k in result
                    },
                }  # fmt: skip
                events.append(
                    Event(
                        verb_map.get(verb, verb),
                        statement.get("timestamp") or statement.get("stored"),
                        content,
                        {"verb": verb, "object": content["object"], "position": item.position},
                    )
                )
            streams.append(Stream(key, events, track, f"xapi:{key}", {"statements": len(members)}))
        return streams

    def _result_records(
        self,
        items: list[_Item],
        records: list[dict[str, Any]],
        settings: Settings,
        params: dict[str, Any],
        score: _Score | None,
        filtered: Any,
    ) -> list[dict[str, Any]]:
        steps = {r["raw"].get("position"): r.get("time_step") for r in records}
        flags = [
            (str(params[name]), key)
            for name, key in (("success_factor", "success"), ("completion_factor", "completion"))
            if params.get(name)
        ]
        if not flags and score is None:
            return []
        out = []
        for item in sorted(items, key=lambda i: (i.stream, i.order)):
            statement = item.statement
            result = _obj(statement.get("result"))
            values: list[tuple[str, dict[str, Any], dict[str, Any]]] = []
            for factor, key in flags:
                if isinstance(result.get(key), bool):
                    values.append(
                        (
                            factor,
                            {"type": "categorical", "index": int(result[key])},
                            {key: result[key]},
                        )
                    )
            reading = (result.get("score") or {}).get(score.field) if score else None
            if score is not None and reading is not None:
                try:
                    binned = score.strategy.apply(float(reading))
                except DiscretizationError as exc:
                    filtered.diagnostics.append(
                        warning("GC-XAPI-005", f"statement {item.position}: {exc}")
                    )
                else:
                    value: dict[str, Any] = {"type": "categorical", "index": binned.index}
                    if binned.probabilities is not None:
                        value["probabilities"] = list(binned.probabilities)
                    values.append((score.factor, value, {f"score_{score.field}": reading}))
            if not values:
                continue
            stamp = statement.get("timestamp") or statement.get("stored")
            try:
                instant = normalize(str(stamp), settings.clock)
            except TimeError as exc:
                filtered.diagnostics.append(error("GC-XAPI-002", str(exc)))
                continue
            for factor, value, raw in values:
                record = build_record(
                    settings,
                    factor=factor,
                    value=value,
                    instant=instant,
                    content={
                        "id": statement.get("id"),
                        "actor": item.stream,
                        "factor": factor,
                        **raw,
                    },
                    raw={"position": item.position, **raw},
                    source=item.stream,
                    identity=f"xapi:{item.stream}",
                )
                step = steps.get(item.position)
                if step is not None:
                    record["time_step"] = step
                found = schema_errors("observation", record)
                if found:
                    filtered.diagnostics.append(error("GC-OBS-002", "; ".join(found)))
                    continue
                out.append(record)
        return out

    def _loss(self, pseudonyms: Pseudonyms, counts: dict[str, int]) -> LossReport:
        loss = LossReport(self.id, "ingest", self.claimed_level("ingest"))

        def add(code: str, severity: LossSeverity, detail: str) -> None:
            loss.add(LossItem(f"LOSS-XAPI-{code}", severity, detail))

        add(
            "IDENTIFIERS",
            LossSeverity.INFO,
            "actor identifiers and names, authority, agent objects and context agents are never "
            "copied; actors are pseudonymous stream keys",
        )
        add(
            "CONTEXT",
            LossSeverity.INFO,
            "context (registration, parent activities, platform, language) and attachments are "
            "not modeled",
        )
        if not pseudonyms.salted and pseudonyms.count:
            add(
                "UNSALTED-PSEUDONYMS",
                LossSeverity.WARN,
                "actor pseudonyms are unsalted hashes (an email address can be guessed back); "
                "declare pseudonym_salt",
            )
        if counts["context_agents"]:
            add(
                "CONTEXT-AGENTS",
                LossSeverity.INFO,
                f"{counts['context_agents']} statement(s) naming an instructor or team",
            )
        if counts["voided"]:
            add("VOIDED", LossSeverity.INFO, f"{counts['voided']} voided or voiding statement(s)")
        if counts["responses"]:
            add(
                "RESPONSES",
                LossSeverity.INFO,
                f"{counts['responses']} free-text or formatted response(s) not copied",
            )
        if counts["extensions"]:
            add(
                "EXTENSIONS",
                LossSeverity.INFO,
                f"{counts['extensions']} statement(s) with extensions",
            )
        return loss
