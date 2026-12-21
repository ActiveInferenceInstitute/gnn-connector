"""Exercise the exact installed GNN reader in a separate interpreter."""

import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]


def typecheck() -> None:
    from gnn.type_checker import GNNTypeChecker

    models = ROOT / "examples/models"
    if not any(models.glob("*.gnn.md")):
        raise SystemExit("No specifications to verify")
    with TemporaryDirectory() as temporary:
        result = GNNTypeChecker().validate_gnn_files(models, Path(temporary))
    if result is not True:
        raise SystemExit(f"Type checker returned {result!r}")
    print("GNN model type check passed.")


def check() -> None:
    from gnn_connector.core.reader_profile import (
        CALENDAR_PROFILE,
        FORMAT_PROFILE,
        RENDER_PROFILE,
        calendar_profile,
        is_calendar_version,
    )
    from gnn_connector.gnn_bridge.reader import gnn_identity, locate_interpreter

    interpreter = locate_interpreter(ROOT)
    if not interpreter:
        raise SystemExit("Run ./run.sh gnn-env or set GNN_CONNECTOR_GNN_PYTHON")
    reader = str(Path(interpreter.python).absolute())
    actual = gnn_identity(reader)
    if not actual or not actual.get("version"):
        raise SystemExit("Cannot identify the selected GNN interpreter")
    profile = calendar_profile(actual["version"], actual.get("commit"))
    if profile == FORMAT_PROFILE:
        from check_gnn_formats import check_formats

        check_formats()
        return
    if profile == RENDER_PROFILE:
        from check_gnn_render import check_renders

        check_renders()
        return
    if profile == CALENDAR_PROFILE:
        os.environ["GNN_CONNECTOR_GNN_PYTHON"] = reader
        subprocess.run([sys.executable, "scripts/check_calendar_reader.py"], cwd=ROOT, check=True)
        return
    if is_calendar_version(actual["version"]):
        origin = actual.get("commit") or "no verified upstream Git commit"
        raise SystemExit(f"No qualified calendar profile for GNN {actual['version']} ({origin})")

    expected = json.loads((ROOT / ".github/gnn-pin.json").read_text())
    if actual["commit"] != expected["commit"] or actual["version"] != expected["tag"].lstrip("v"):
        raise SystemExit("The installed GNN reader differs from the recorded pin")
    subprocess.run(
        [reader, "-I", "-m", "gnn.importers", "check", "--repo", ".", "--require-pointer"],
        cwd=ROOT,
        check=True,
    )
    subprocess.run([reader, "-I", __file__, "--typecheck"], cwd=ROOT, check=True)

    from bandit_check import check_example

    check_example(ROOT)


if __name__ == "__main__":
    if sys.argv[1:] == ["--typecheck"]:
        typecheck()
    else:
        check()
