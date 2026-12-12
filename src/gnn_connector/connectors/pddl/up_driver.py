"""Driver run by the pinned ``pddl`` tool's interpreter, never by GNN-Connector itself.

``python -I up_driver.py check DOMAIN PROBLEM``: parse with unified-planning's
PDDL/HDDL reader and print the problem's size and kind.
``python -I up_driver.py plan DOMAIN PROBLEM``: plan with the pyperplan engine
and validate the plan with unified-planning's sequential plan validator.
The last line of output is one JSON object.
"""

from __future__ import annotations

import json
import sys
from typing import Any


def main(argv: list[str]) -> int:  # pragma: no cover - runs inside the tool environment
    from unified_planning.engines import PlanGenerationResultStatus, ValidationResultStatus
    from unified_planning.io import PDDLReader
    from unified_planning.shortcuts import OneshotPlanner, PlanValidator, get_environment

    get_environment().credits_stream = None
    command, domain, problem_file = argv[0], argv[1], argv[2]
    out: dict[str, Any] = {"command": command}
    try:
        problem = PDDLReader().parse_problem(domain, problem_file)
    except Exception as exc:  # the reader's own errors, reported as data
        out.update(ok=False, error=f"{type(exc).__name__}: {exc}"[:2000])
        print(json.dumps(out, sort_keys=True))
        return 1
    out.update(
        ok=True,
        actions=len(problem.actions),
        fluents=len(problem.fluents),
        kind=sorted(str(f) for f in problem.kind.features),
    )
    if hasattr(problem, "tasks"):  # HDDL
        out.update(tasks=len(problem.tasks), methods=len(problem.methods))
    if command == "plan":
        with OneshotPlanner(name="pyperplan") as planner:
            result = planner.solve(problem)
        out["status"] = result.status.name
        if result.status in (
            PlanGenerationResultStatus.SOLVED_SATISFICING,
            PlanGenerationResultStatus.SOLVED_OPTIMALLY,
        ):
            plan = result.plan
            out["plan"] = [
                " ".join([str(a.action.name), *(str(x) for x in a.actual_parameters)])
                for a in plan.actions
            ]
            with PlanValidator(problem_kind=problem.kind, plan_kind=plan.kind) as validator:
                checked = validator.validate(problem, plan)
            out["valid"] = checked.status == ValidationResultStatus.VALID
            out["validator"] = validator.name
    print(json.dumps(out, sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main(sys.argv[1:]))
