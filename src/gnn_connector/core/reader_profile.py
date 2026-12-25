"""Map exact GNN version and source revision pairs to their measured profiles."""

CALENDAR_VERSION = "2026.12.12"
CALENDAR_COMMIT = "52872d0d083730a2497264a4e739cd2d80c783ee"
ACCEPTED_CALENDAR_COMMIT = "2bb42d5b8acc5ccb20709aa83c9f7832933bbfd5"
# The v2026.12.12 tag since the history rewrite of 24 December 2026, with the same
# tree as ACCEPTED_CALENDAR_COMMIT.
REWRITTEN_CALENDAR_COMMIT = "20989d4af4b57e8afcce95bf1106c8ccf980c253"
DEC15_CALENDAR_COMMIT = "65363ceda82a1ee5e048e307bef96078de625829"
SENSING_CALENDAR_COMMIT = "7a50479c0f899f95022b224432092f01a789c354"
MATRIX_CALENDAR_COMMIT = "736e74491ccecaa41101e4b117582be36122f09c"
CALENDAR_PROFILE = "core-2026-12-12"
FORMAT_VERSION = "2026.12.16"
FORMAT_COMMIT = "6a271c7e7c0554b77aea8deba30a9a62c203170e"
FORMAT_PROFILE = "core-2026-12-16-formats"
RENDER_VERSION = "2026.12.16"
RENDER_COMMIT = "ae1b3f5279896616e54c1963496c3c57d9bdee7e"
RENDER_PROFILE = "core-2026-12-16-render"
EXPLICIT_PROFILES = frozenset({FORMAT_PROFILE, RENDER_PROFILE})


def is_calendar_version(version: str) -> bool:
    major = version.partition(".")[0]
    return len(major) == 4 and major.isascii() and major.isdigit()


def qualified_calendar_reader(version: str, commit: str | None) -> bool:
    """The five trees with six retained calendar export receipts each."""
    return version == CALENDAR_VERSION and commit in (
        CALENDAR_COMMIT,
        ACCEPTED_CALENDAR_COMMIT,
        REWRITTEN_CALENDAR_COMMIT,
        DEC15_CALENDAR_COMMIT,
        SENSING_CALENDAR_COMMIT,
        MATRIX_CALENDAR_COMMIT,
    )


def calendar_profile(version: str, commit: str | None) -> str | None:
    if qualified_calendar_reader(version, commit):
        return CALENDAR_PROFILE
    if version == FORMAT_VERSION and commit == FORMAT_COMMIT:
        return FORMAT_PROFILE
    if version == RENDER_VERSION and commit == RENDER_COMMIT:
        return RENDER_PROFILE
    return None
