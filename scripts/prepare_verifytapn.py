# SPDX-FileCopyrightText: 2026 Active Inference Institute
# SPDX-License-Identifier: Apache-2.0
"""Prepare the pinned Linux x86-64 VerifyTAPN executable without running it."""

import argparse
import hashlib
import io
import os
import platform
import subprocess
import tempfile
from pathlib import Path
from zipfile import BadZipFile, ZipFile

from gnn_connector.connectors.tapaal_queries import PIN

RELEASE = PIN["platforms"]["Linux-x86_64"]
MAX_ARCHIVE = 32 * 1024 * 1024
MAX_ENGINE = 8 * 1024 * 1024


def extract(archive: Path, target: Path) -> None:
    """Check the ZIP before parsing it and the one selected member before writing it."""
    with archive.open("rb") as stream:
        data = stream.read(MAX_ARCHIVE + 1)
    if len(data) > MAX_ARCHIVE or hashlib.sha256(data).hexdigest() != RELEASE["archive_sha256"]:
        raise ValueError("unexpected archive SHA-256 or size")
    with ZipFile(io.BytesIO(data)) as bundle, bundle.open(RELEASE["member"]) as member:
        engine = member.read(MAX_ENGINE + 1)
    if len(engine) > MAX_ENGINE or hashlib.sha256(engine).hexdigest() != RELEASE["sha256"]:
        raise ValueError("unexpected executable SHA-256 or size")
    with target.open("xb") as output:
        output.write(engine)
        output.flush()
        os.fchmod(output.fileno(), 0o700)
    print(f"Archive SHA-256: {RELEASE['archive_sha256']}")
    print(f"VerifyTAPN {PIN['version']} SHA-256: {RELEASE['sha256']}")


def download(archive: Path) -> None:
    subprocess.run(
        [
            "curl",
            "--disable",
            "--fail",
            "--silent",
            "--show-error",
            "--location",
            "--proto",
            "=https",
            "--proto-redir",
            "=https",
            "--connect-timeout",
            "15",
            "--max-time",
            "120",
            "--max-filesize",
            str(MAX_ARCHIVE),
            "--output",
            str(archive),
            "--",
            RELEASE["url"],
        ],
        check=True,
        timeout=130,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--archive", type=Path, help="use a local TAPAAL ZIP offline")
    source.add_argument("--download", action="store_true", help="fetch the pinned ZIP with curl")
    parser.add_argument("target", type=Path, help="new file in a private directory")
    args = parser.parse_args()
    if (platform.system(), platform.machine()) != ("Linux", "x86_64"):
        parser.error("expected Linux x86-64")
    try:
        if args.download:
            with tempfile.TemporaryDirectory() as tmp:
                archive = Path(tmp) / "tapaal.zip"
                download(archive)
                extract(archive, args.target)
        else:
            extract(args.archive, args.target)
    except (OSError, subprocess.SubprocessError, BadZipFile, KeyError, ValueError) as exc:
        parser.exit(1, f"VerifyTAPN preparation failed: {exc}\n")
