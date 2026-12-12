"""Safe reading of ZIP containers shared by the package connectors (SSP, AASX, FMU).

Packages are read in memory and never extracted: every member name is checked
before anything is read (no absolute paths, drive letters, backslashes,
``..`` segments, empty segments or symbolic links), and the archive is refused
when it declares more members, more uncompressed bytes or a higher
compression ratio than the caps allow (zip bombs), or when a member is
encrypted. A member is read with its declared size enforced, so a forged
header cannot inflate past the cap. Callers turn :class:`ZipError` into a
``failed`` (or ``refused``) result with their own diagnostic code.
"""

from __future__ import annotations

import io
import stat
import zipfile
from dataclasses import dataclass

MAX_MEMBERS = 10_000
MAX_TOTAL = 256 * 1024 * 1024  # uncompressed bytes in the whole archive
MAX_MEMBER = 64 * 1024 * 1024  # uncompressed bytes in one member read
MAX_RATIO = 200  # uncompressed / compressed, per member over 1 MiB


class ZipError(ValueError):
    """Unreadable, unsafe or oversized ZIP data."""


def safe_name(name: str) -> bool:
    """Whether a member name stays inside the package."""
    if not name or name.startswith("/") or "\\" in name or "\x00" in name:
        return False
    if len(name) > 1 and name[1] == ":":  # drive letter
        return False
    parts = name.rstrip("/").split("/")
    return all(part not in ("", ".", "..") for part in parts)


@dataclass
class Package:
    """An opened, checked archive: names, and reading with caps."""

    archive: zipfile.ZipFile
    max_member: int

    @property
    def names(self) -> list[str]:
        return [i.filename for i in self.archive.infolist() if not i.is_dir()]

    def has(self, name: str) -> bool:
        return name in set(self.names)

    def read(self, name: str) -> bytes:
        try:
            info = self.archive.getinfo(name)
        except KeyError:
            raise ZipError(f"no member {name!r} in the package") from None
        if info.file_size > self.max_member:
            raise ZipError(f"member {name!r} is {info.file_size} bytes; cap {self.max_member}")
        try:
            with self.archive.open(info) as handle:
                data = handle.read(self.max_member + 1)
        except (zipfile.BadZipFile, OSError, RuntimeError, NotImplementedError) as exc:
            raise ZipError(f"cannot read {name!r}: {exc}") from None
        if len(data) > self.max_member or len(data) != info.file_size:
            raise ZipError(f"member {name!r} does not match its declared size")
        return data


def open_package(
    data: bytes,
    *,
    max_members: int = MAX_MEMBERS,
    max_total: int = MAX_TOTAL,
    max_member: int = MAX_MEMBER,
    max_ratio: int = MAX_RATIO,
) -> Package:
    """Open ``data`` as a ZIP archive after checking every member name and size."""
    try:
        archive = zipfile.ZipFile(io.BytesIO(data))
        infos = archive.infolist()
    except (zipfile.BadZipFile, OSError, ValueError, EOFError) as exc:
        raise ZipError(f"not a ZIP archive: {exc}") from None
    if len(infos) > max_members:
        raise ZipError(f"{len(infos)} members; cap {max_members}")
    total = 0
    seen: set[str] = set()
    for info in infos:
        if not safe_name(info.filename):
            raise ZipError(f"unsafe member path {info.filename!r} refused (path traversal)")
        if info.filename in seen:
            raise ZipError(f"member {info.filename!r} appears twice")
        seen.add(info.filename)
        if stat.S_ISLNK(info.external_attr >> 16):
            raise ZipError(f"member {info.filename!r} is a symbolic link")
        if info.flag_bits & 0x1:
            raise ZipError(f"member {info.filename!r} is encrypted")
        total += info.file_size
        if total > max_total:
            raise ZipError(f"more than {max_total} uncompressed bytes (zip bomb?)")
        if info.file_size > 1 << 20 and info.file_size > max_ratio * max(info.compress_size, 1):
            raise ZipError(f"member {info.filename!r} compresses more than {max_ratio}:1")
    return Package(archive, max_member)


def is_zip(data: bytes) -> bool:
    return data[:4] == b"PK\x03\x04" or data[:4] == b"PK\x05\x06"
