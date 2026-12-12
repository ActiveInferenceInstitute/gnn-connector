"""Identity of the additional, commit-qualified GNN calendar-version reader."""

CALENDAR_VERSION = "2026.12.12"
CALENDAR_COMMIT = "52872d0d083730a2497264a4e739cd2d80c783ee"
ACCEPTED_CALENDAR_COMMIT = "2bb42d5b8acc5ccb20709aa83c9f7832933bbfd5"
CALENDAR_PROFILE = "core-2026-12-12"


def is_calendar_version(version: str) -> bool:
    major = version.partition(".")[0]
    return len(major) == 4 and major.isascii() and major.isdigit()


def qualified_calendar_reader(version: str, commit: str | None) -> bool:
    return version == CALENDAR_VERSION and commit in (CALENDAR_COMMIT, ACCEPTED_CALENDAR_COMMIT)
