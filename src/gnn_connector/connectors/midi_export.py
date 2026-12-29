"""``midi.export``: belief trajectories as Standard MIDI Files (W8, export, L0).

An auditory display of how beliefs move and when the model is surprised:

* each categorical factor is a MIDI channel (0..15, skipping channel 9,
  General MIDI's percussion channel) on a track of its own, and each of its
  values a pitch: ``base_note`` plus the declared ``scale`` (semitone offsets,
  repeated an octave higher for further values);
* each time step lasts ``ticks_per_step`` ticks; every value whose
  probability is at least ``min_probability`` sounds for the step with
  velocity ``max(1, round(127 p))``;
* surprise (nats) at or above ``accent_threshold`` is a percussion accent on
  channel 9 (``accent_note``), velocity ``min(127, round(127 s /
  accent_ceiling))``.

The trajectory is either given (``beliefs``: factor -> one distribution per
step, optional ``surprise``) or computed from a session trace: the
``observations`` (and optional ``actions``) of one step each, filtered
exactly through the model's single-factor categorical filter
(:mod:`gnn_connector.trust.filter`), which yields the posterior and the
surprise of every step.

The file is format 1: a conductor track (track name, tempo) and one track per
voice, each ending with End of Track; note-offs precede note-ons at the same
tick, so output is byte-for-byte deterministic. The mapping is declared and
attested (``mapping.json`` and its hash). :func:`read_smf` is a minimal
reader for the structure this module writes and for validation.

GNN's own sonification step renders audio in process with its libraries; this
connector writes a standard file from CIR sessions and does not duplicate it
(ADR 0005).
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field
from typing import Any

from gnn_connector.cir.graph import CIRGraph
from gnn_connector.cir.views import select_factor
from gnn_connector.connectors.base import Connector, Options
from gnn_connector.core.hashing import content_hash, pretty_json
from gnn_connector.core.loss import LossItem, LossReport, LossSeverity
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.results import Artifact, OperationResult
from gnn_connector.trust.filter import CategoricalFilter, FilterError, SingleFactorModel

MEDIA_TYPE = "audio/midi"
PERCUSSION = 9  # General MIDI percussion channel (channel 10 counted from 1)
CHANNELS = tuple(c for c in range(16) if c != PERCUSSION)
DEFAULTS: dict[str, Any] = {
    "base_note": 60,
    "scale": [0, 2, 4, 7, 9],
    "ticks_per_step": 480,
    "division": 480,
    "tempo_bpm": 120,
    "min_probability": 0.05,
    "accent_note": 42,
    "accent_threshold": 3.0,
    "accent_ceiling": 10.0,
}
MAX_STEPS = 100_000
MAX_FILE_BYTES = 16 * 1024 * 1024
MAX_EVENTS = 2_000_000
PROBABILITY_TOLERANCE = 1e-6


class MidiError(ValueError):
    pass


# ----------------------------------------------------------------- writing
def varlen(value: int) -> bytes:
    """A variable-length quantity: 7 bits per byte, high bit set on all but the last."""
    if value < 0:
        raise MidiError("variable-length quantities are non-negative")
    out = [value & 0x7F]
    value >>= 7
    while value:
        out.append(0x80 | (value & 0x7F))
        value >>= 7
    return bytes(reversed(out))


def chunk(kind: bytes, body: bytes) -> bytes:
    return kind + struct.pack(">L", len(body)) + body


def meta(kind: int, data: bytes) -> bytes:
    return bytes([0xFF, kind]) + varlen(len(data)) + data


def track(events: list[tuple[int, int, bytes]], name: str | None = None) -> bytes:
    """``(tick, order, message)`` events (sorted by tick then order) as an MTrk chunk."""
    body = bytearray()
    if name is not None:
        body += varlen(0) + meta(0x03, name.encode("utf-8"))
    last = 0
    for tick, _, message in sorted(events, key=lambda e: (e[0], e[1], e[2])):
        body += varlen(tick - last) + message
        last = tick
    body += varlen(0) + meta(0x2F, b"")
    return chunk(b"MTrk", bytes(body))


# ----------------------------------------------------------------- reading
@dataclass
class SmfTrack:
    name: str | None = None
    notes: list[tuple[int, int, int, int, int]] = field(default_factory=list)  # tick ch key vel dur
    tempo: int | None = None
    events: int = 0
    ended: bool = False


@dataclass
class Smf:
    format: int
    division: int
    tracks: list[SmfTrack]


def read_smf(data: bytes) -> Smf:
    """Parse a Standard MIDI File (header, tracks, running status, meta, sysex)."""
    if len(data) > MAX_FILE_BYTES:
        raise MidiError(f"file larger than {MAX_FILE_BYTES} bytes (GC-PRF-001)")
    if len(data) < 14 or data[:4] != b"MThd":
        raise MidiError("no MThd header chunk")
    (length,) = struct.unpack(">L", data[4:8])
    if length < 6 or 8 + length > len(data):
        raise MidiError("truncated header chunk")
    fmt, ntracks, division = struct.unpack(">HHH", data[8:14])
    if fmt not in (0, 1, 2) or division & 0x8000:
        raise MidiError(f"format {fmt} or SMPTE division is not supported")
    position = 8 + length
    tracks: list[SmfTrack] = []
    total = 0
    while position < len(data):
        if position + 8 > len(data):
            raise MidiError("truncated chunk header")
        kind = data[position : position + 4]
        (size,) = struct.unpack(">L", data[position + 4 : position + 8])
        start, end = position + 8, position + 8 + size
        if end > len(data):
            raise MidiError("truncated chunk")
        if kind == b"MTrk":
            parsed, count = _read_track(data[start:end])
            total += count
            if total > MAX_EVENTS:
                raise MidiError(f"more than {MAX_EVENTS} events (GC-PRF-001)")
            tracks.append(parsed)
        position = end  # chunks of other kinds are skipped, as the format requires
    if len(tracks) != ntracks:
        raise MidiError(f"header declares {ntracks} tracks, file has {len(tracks)}")
    return Smf(fmt, division, tracks)


def _varlen_at(body: bytes, i: int) -> tuple[int, int]:
    value = 0
    for count in range(4):
        if i >= len(body):
            raise MidiError("truncated variable-length quantity")
        byte = body[i]
        i += 1
        value = (value << 7) | (byte & 0x7F)
        if byte < 0x80:
            return value, i
        if count == 3:
            break
    raise MidiError("variable-length quantity longer than four bytes")


def _read_track(body: bytes) -> tuple[SmfTrack, int]:
    out = SmfTrack()
    i, tick, status, count = 0, 0, 0, 0
    sounding: dict[tuple[int, int], tuple[int, int]] = {}
    while i < len(body):
        if out.ended:
            raise MidiError("events after End of Track")
        delta, i = _varlen_at(body, i)
        tick += delta
        count += 1
        if i >= len(body):
            raise MidiError("truncated event")
        byte = body[i]
        if byte == 0xFF:
            if i + 1 >= len(body):
                raise MidiError("truncated meta event")
            kind = body[i + 1]
            length, j = _varlen_at(body, i + 2)
            payload = body[j : j + length]
            if len(payload) != length:
                raise MidiError("truncated meta event")
            i = j + length
            if kind == 0x2F:
                out.ended = True
            elif kind == 0x03:
                out.name = payload.decode("utf-8", errors="replace")
            elif kind == 0x51 and length == 3:
                out.tempo = int.from_bytes(payload, "big")
            continue
        if byte in (0xF0, 0xF7):
            length, j = _varlen_at(body, i + 1)
            i = j + length
            if i > len(body):
                raise MidiError("truncated sysex event")
            continue
        if byte & 0x80:
            status = byte
            i += 1
        elif not status:
            raise MidiError("running status without a status byte")
        size = 1 if status & 0xF0 in (0xC0, 0xD0) else 2
        data = body[i : i + size]
        if len(data) != size or any(b & 0x80 for b in data):
            raise MidiError("bad channel message data")
        i += size
        channel, kind = status & 0x0F, status & 0xF0
        if kind == 0x90 and data[1] > 0:
            sounding[(channel, data[0])] = (tick, data[1])
        elif kind in (0x80, 0x90):
            begun = sounding.pop((channel, data[0]), None)
            if begun is not None:
                out.notes.append((begun[0], channel, data[0], begun[1], tick - begun[0]))
    if not out.ended:
        raise MidiError("track without End of Track")
    if sounding:
        raise MidiError(f"{len(sounding)} note(s) never released")
    out.events = count
    return out, count


# ----------------------------------------------------------------- mapping
@dataclass
class Voice:
    factor: str
    labels: list[str]
    beliefs: list[list[float]]


def _settings(params: dict[str, Any]) -> dict[str, Any]:
    out = {k: params.get(k, v) for k, v in DEFAULTS.items()}
    scale = out["scale"]
    if (
        not isinstance(scale, list)
        or not scale
        or any(not isinstance(s, int) or isinstance(s, bool) or not 0 <= s < 12 for s in scale)
    ):
        raise MidiError("scale is a non-empty list of semitone offsets 0..11")
    if sorted(set(scale)) != scale:
        raise MidiError("scale offsets must be increasing")
    for key, low, high in (
        ("base_note", 0, 127),
        ("accent_note", 0, 127),
        ("ticks_per_step", 1, 1 << 20),
        ("division", 1, 0x7FFF),
        ("tempo_bpm", 1, 1000),
    ):
        value = out[key]
        if not isinstance(value, int) or isinstance(value, bool) or not low <= value <= high:
            raise MidiError(f"{key} must be an integer in [{low}, {high}]")
    for key in ("min_probability", "accent_threshold", "accent_ceiling"):
        if not isinstance(out[key], (int, float)) or out[key] < 0:
            raise MidiError(f"{key} must be a non-negative number")
    if out["accent_ceiling"] <= 0:
        raise MidiError("accent_ceiling must be positive")
    return out


def pitch(settings: dict[str, Any], index: int) -> int:
    scale = settings["scale"]
    return int(settings["base_note"]) + 12 * (index // len(scale)) + int(scale[index % len(scale)])


def _labels_of(cir: CIRGraph, factor: str, size: int) -> list[str]:
    for node in cir.variables():
        if node.get("name") == factor:
            labels = (node.get("domain") or {}).get("labels")
            if labels and len(labels) == size:
                return [str(x) for x in labels]
    return [str(i) for i in range(size)]


def _index(value: Any, labels: list[str], what: str) -> int:
    if isinstance(value, int) and not isinstance(value, bool) and 0 <= value < len(labels):
        return value
    if isinstance(value, str) and value in labels:
        return labels.index(value)
    raise MidiError(f"{what} {value!r} is not an index or label of the model")


def trajectory(
    cir: CIRGraph, params: dict[str, Any], threshold: float
) -> tuple[list[Voice], list[float] | None, str]:
    """(voices, surprise per step or None, source) from ``beliefs`` or a session trace."""
    beliefs = params.get("beliefs")
    if beliefs is not None:
        if not isinstance(beliefs, dict) or not beliefs:
            raise MidiError("beliefs maps factor names to one distribution per step")
        voices = []
        for factor in sorted(beliefs):
            steps = beliefs[factor]
            if not isinstance(steps, list) or not steps:
                raise MidiError(f"beliefs[{factor!r}] is not a list of distributions")
            size = len(steps[0]) if isinstance(steps[0], list) else 0
            for step in steps:
                if (
                    not isinstance(step, list)
                    or len(step) != size
                    or any(
                        isinstance(p, bool) or not isinstance(p, (int, float)) or not 0 <= p <= 1
                        for p in step
                    )
                    or abs(sum(step) - 1.0) > PROBABILITY_TOLERANCE
                ):
                    raise MidiError(f"beliefs[{factor!r}] has a step that is not a distribution")
            voices.append(
                Voice(str(factor), _labels_of(cir, str(factor), size), [list(s) for s in steps])
            )
        surprise = params.get("surprise")
        if surprise is not None and (
            not isinstance(surprise, list)
            or any(isinstance(s, bool) or not isinstance(s, (int, float)) for s in surprise)
        ):
            raise MidiError("surprise is a list of numbers (nats), one per step")
        return voices, [float(s) for s in surprise] if surprise is not None else None, "given"
    observations = params.get("observations")
    if observations is None:
        raise MidiError("needs beliefs, or observations to filter through the model")
    if not isinstance(observations, list) or not observations:
        raise MidiError("observations is a non-empty list, one per step")
    try:
        model = SingleFactorModel.from_cir(cir, params.get("factor"))
    except FilterError as exc:
        raise MidiError(f"model: {exc}") from None
    actions = params.get("actions") or [None] * len(observations)
    if not isinstance(actions, list) or len(actions) != len(observations):
        raise MidiError("actions has one entry per observation (null for none)")
    action_labels = [str(i) for i in range(model.n_actions)]
    filt = CategoricalFilter(model, threshold)
    posteriors, surprise = [], []
    for step, (observation, action) in enumerate(zip(observations, actions, strict=True)):
        o = _index(observation, model.observation_labels, f"observation {step}")
        a = None if action is None else _index(action, action_labels, f"action {step}")
        try:
            result = filt.step(o, action=a)
        except FilterError as exc:
            raise MidiError(str(exc)) from None
        posteriors.append(result.posterior)
        surprise.append(min(result.surprise_nats, 1e308))
    factor = str(select_factor(cir, params.get("factor"))[0].get("name"))
    return [Voice(factor, list(model.state_labels), posteriors)], surprise, "filtered"


class MidiExportConnector(Connector):
    """Implements the directions declared in ``midi.export.yaml``."""

    def export(self, cir: CIRGraph, opts: Options | None = None) -> OperationResult:
        params = dict(opts.params) if opts else {}
        try:
            settings = _settings(params)
            voices, surprise, source = trajectory(cir, params, float(settings["accent_threshold"]))
        except MidiError as exc:
            reason = str(exc)
            if reason.startswith(("model:", "needs beliefs")):
                return OperationResult.unsupported("export", self.id, reason)
            return OperationResult.failed("export", self.id, reason)
        steps = max(len(v.beliefs) for v in voices)
        if steps > MAX_STEPS:
            return OperationResult.refused(
                "export", self.id, [f"more than {MAX_STEPS} time steps (GC-PRF-001)"]
            )
        loss = LossReport(self.id, "export", self.claimed_level("export"))
        tracks, mapping, quiet = self._voices(voices, settings, loss)
        if surprise is not None:
            tracks.append(self._accents(surprise, settings, mapping))
        tempo = round(60_000_000 / settings["tempo_bpm"])
        conductor = track(
            [(0, 0, meta(0x51, tempo.to_bytes(3, "big")))],
            str(cir.metadata.get("model_name") or "GNN beliefs"),
        )
        body = [conductor, *tracks]
        header = chunk(b"MThd", struct.pack(">HHH", 1, len(body), settings["division"]))
        data = header + b"".join(body)
        mapping.update(
            {
                "mapping": "gnn-connector/midi-sonification/v1",
                "source": source,
                "steps": steps,
                "ticks_per_step": settings["ticks_per_step"],
                "division": settings["division"],
                "tempo_us_per_quarter": tempo,
                "velocity": "max(1, round(127 * probability)) when probability >= min_probability",
                "min_probability": settings["min_probability"],
            }
        )
        loss.add(
            LossItem(
                "LOSS-MIDI-MODEL",
                LossSeverity.INFO,
                "the generative model (A, B, C, D) is not encoded; only the belief trajectory",
            )
        )
        loss.add(
            LossItem(
                "LOSS-MIDI-PRECISION",
                LossSeverity.INFO,
                "probabilities are quantized to 127 velocity levels",
            )
        )
        if quiet:
            loss.add(
                LossItem(
                    "LOSS-MIDI-THRESHOLD",
                    LossSeverity.INFO,
                    f"{quiet} value-step(s) below min_probability are silent",
                )
            )
        if surprise is None:
            loss.add(LossItem("LOSS-MIDI-NO-SURPRISE", LossSeverity.INFO, "no surprise given"))
        result = OperationResult(
            "export",
            self.id,
            Outcome.OK,
            loss=loss,
            artifacts=[
                Artifact("beliefs.mid", MEDIA_TYPE, data),
                Artifact("mapping.json", "application/json", pretty_json(mapping)),
            ],
            data={
                "mapping_profile": {
                    "name": "midi-sonification",
                    "version": "1",
                    "hash": content_hash(mapping),
                },
                "steps": steps,
                "source": source,
            },
        )
        return result.settle()

    @staticmethod
    def _voices(
        voices: list[Voice], settings: dict[str, Any], loss: LossReport
    ) -> tuple[list[bytes], dict[str, Any], int]:
        tracks: list[bytes] = []
        mapping: dict[str, Any] = {"factors": []}
        quiet = 0
        ticks = int(settings["ticks_per_step"])
        for number, voice in enumerate(voices):
            if number >= len(CHANNELS):
                loss.add(
                    LossItem(
                        "LOSS-MIDI-CHANNELS",
                        LossSeverity.WARN,
                        f"more than {len(CHANNELS)} factors; {voice.factor} is not voiced",
                        scope=voice.factor,
                    )
                )
                continue
            if pitch(settings, len(voice.labels) - 1) > 127:
                loss.add(
                    LossItem(
                        "LOSS-MIDI-PITCH-RANGE",
                        LossSeverity.WARN,
                        f"{len(voice.labels)} values exceed the MIDI pitch range from base_note",
                        scope=voice.factor,
                    )
                )
                continue
            channel = CHANNELS[number]
            events: list[tuple[int, int, bytes]] = []
            for step, belief in enumerate(voice.beliefs):
                for index, p in enumerate(belief):
                    if p < settings["min_probability"]:
                        quiet += 1
                        continue
                    key = pitch(settings, index)
                    velocity = max(1, min(127, round(127 * float(p))))
                    events.append((step * ticks, 1, bytes([0x90 | channel, key, velocity])))
                    events.append(((step + 1) * ticks, 0, bytes([0x80 | channel, key, 0])))
            tracks.append(track(events, voice.factor))
            mapping["factors"].append(
                {
                    "factor": voice.factor,
                    "channel": channel,
                    "pitches": [
                        {"value": label, "note": pitch(settings, i)}
                        for i, label in enumerate(voice.labels)
                    ],
                }
            )
        return tracks, mapping, quiet

    @staticmethod
    def _accents(surprise: list[float], settings: dict[str, Any], mapping: dict[str, Any]) -> bytes:
        ticks = int(settings["ticks_per_step"])
        duration = max(1, ticks // 2)  # A release sorts before a new onset at the same tick.
        note = int(settings["accent_note"])
        events: list[tuple[int, int, bytes]] = []
        for step, nats in enumerate(surprise):
            if nats < settings["accent_threshold"]:
                continue
            velocity = max(1, min(127, round(127 * nats / settings["accent_ceiling"])))
            events.append((step * ticks, 1, bytes([0x90 | PERCUSSION, note, velocity])))
            events.append((step * ticks + duration, 0, bytes([0x80 | PERCUSSION, note, 0])))
        mapping["surprise"] = {
            "channel": PERCUSSION,
            "note": note,
            "threshold_nats": settings["accent_threshold"],
            "velocity": "min(127, round(127 * surprise / accent_ceiling))",
            "accent_ceiling": settings["accent_ceiling"],
            "accents": len(events) // 2,
        }
        return track(events, "surprise")

    def validate_target(self, artifact: Artifact) -> OperationResult:
        """Structure check with the in-repo reader (no external tool is needed)."""
        try:
            smf = read_smf(artifact.data)
        except MidiError as exc:
            return OperationResult.failed("validate_target", self.id, str(exc))
        return OperationResult(
            "validate_target",
            self.id,
            Outcome.OK,
            inputs=[artifact.ref()],
            data={
                "format": smf.format,
                "division": smf.division,
                "tracks": [
                    {"name": t.name, "notes": len(t.notes), "events": t.events} for t in smf.tracks
                ],
                "validator": "gnn_connector.connectors.midi_export.read_smf",
            },
        )
