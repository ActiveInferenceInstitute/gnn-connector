"""What a formal exporter prints: the exact model itself or its flat form.

The ``flat`` layout is :func:`cir.factor.flatten` over the exact tensors, seen
as a one-factor :class:`ExactModel` (factor ``state``, one joint control group
``action``, one joint modality ``obs``); :meth:`View.decode` maps a flat state
back to the original factor digits (``cir.factor.unravel``), so tool results
still refer to the original CIR nodes.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from gnn_connector.cir.factor import FlatModel, unravel
from gnn_connector.connectors.formal.exact import (
    ExactControl,
    ExactFactor,
    ExactModality,
    ExactModel,
    State,
)

LAYOUTS = ("factored", "flat")


@dataclass
class View:
    """The model a target sees: the exact model itself, or its flat (Kronecker) form."""

    model: ExactModel
    original: ExactModel
    layout: str
    action_names: list[str]

    def decode(self, state: State) -> State:
        """Original factor digits of a view state."""
        if self.layout == "flat":
            return unravel(state[0], self.original.state_radices)
        return state

    def action_digits(self, label: str) -> tuple[int, ...]:
        return self.original.actions()[self.action_names.index(label)]

    def action_map(self) -> dict[str, list[int]]:
        """Map labels to joint control digits independently of JSON key order."""
        return {
            name: list(digits)
            for name, digits in zip(self.action_names, self.original.actions(), strict=True)
        }

    def check_action_map(self, actions: object) -> None:
        # Python would otherwise let true or 1.0 stand in for an integer index.
        if (
            not isinstance(actions, dict)
            or actions != self.action_map()
            or any(type(digit) is not int for digits in actions.values() for digit in digits)
        ):
            raise ValueError("the action labels or control digits do not match the model")


def flat_view(model: ExactModel, max_states: int) -> ExactModel:
    """The flat model of :func:`cir.factor.flatten` as a one-factor exact model."""
    flat: FlatModel = model.flat(max_states)
    k = len(flat.b[0][0])
    controls: tuple[ExactControl, ...] = ()
    if model.controlled:
        controls = (ExactControl("action", "", k, None),)
    factor = ExactFactor(
        "state",
        "",
        len(flat.b),
        flat.states,
        flat.b,
        "B",
        "",
        tuple(flat.d) if flat.d is not None else None,
        "D" if flat.d is not None else None,
        None,
        "action" if model.controlled else None,
    )
    modalities: tuple[ExactModality, ...] = ()
    if flat.a is not None and flat.observations is not None:
        modalities = (
            ExactModality(
                "obs",
                None,
                len(flat.a),
                flat.observations,
                flat.a,
                "A",
                "",
                ("state",),
                tuple(flat.c) if flat.c is not None else None,
                "C" if flat.c is not None else None,
                None,
            ),
        )
    return ExactModel(
        model.graph_id,
        model.name,
        (factor,),
        controls,
        modalities,
        model.horizon,
        model.rational,
        model.structure,
        list(flat.loss),
    )


def make_view(
    model: ExactModel,
    layout: str,
    max_states: int,
    name: Callable[[str, set[str]], str],
) -> View:
    """The view for ``layout``; ``name`` makes a target-safe, unique action label."""
    if layout not in LAYOUTS:
        raise ValueError(f"layout must be one of {', '.join(LAYOUTS)}")
    taken: set[str] = set()
    action_names = [name(model.action_name(a), taken) for a in model.actions()]
    if not model.controlled:
        action_names = ["step"]
    if layout == "flat":
        return View(flat_view(model, max_states), model, layout, action_names)
    return View(model, model, layout, action_names)
