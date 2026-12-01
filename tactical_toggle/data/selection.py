"""Which team-matches the pipeline uses. Exclusions are listed here, each with its reason."""

from __future__ import annotations

# (match_id, team_id) -> reason. Only that team's defending is excluded; the opponent's stays.
EXCLUDED_TEAM_MATCHES: dict[tuple[int, int], str] = {
    (1899585, 867): (
        "Wellington P FC v Auckland FC: labelled 3-4-3 but defended as a back four. "
        "Tim Payne (RWB) played as a right midfielder/winger, averaging +10 m ahead of the "
        "team centre. Excluded 2026-12-01 instead of relabelled, until slots can be "
        "assigned from positions."
    ),
}


def is_excluded(match_id: int, team_id: int) -> bool:
    return (match_id, team_id) in EXCLUDED_TEAM_MATCHES
