"""Which team-matches the pipeline uses, and where the team sheet's formation is overridden. Each entry has its reason."""

from __future__ import annotations

# (match_id, team_id) -> reason. Only that team's defending is excluded; the opponent's stays.
EXCLUDED_TEAM_MATCHES: dict[tuple[int, int], str] = {}


def is_excluded(match_id: int, team_id: int) -> bool:
    return (match_id, team_id) in EXCLUDED_TEAM_MATCHES


# (match_id, team_id) -> [(match minute from which it holds, named formation, reason)]; minute 0 = the whole match.
# Read by data/formations.py; the system (back four / back three) follows the named formation.
FORMATION_CHANGES: dict[tuple[int, int], list[tuple[float, str, str]]] = {
    (1899585, 867): [(
        0.0, "4-4-2",
        "Wellington P FC v Auckland FC: the sheet says 3-4-3, but the team defended as a back four "
        "(Tim Payne, RWB, played as a right midfielder / winger, about +10 m ahead of the team centre). "
        "Excluded 2026-12-01, relabelled as a back four 2026-12-13.",
    )],
    (1927964, 867): [(
        47 + 17 / 60, "4-4-2",
        "Wellington P FC 3-5-2: at 47:17 the left wing-back and the left midfielder go off for two wingers; "
        "from then on the team defends as a back four (tracking: the settled defending shape is 3-3-2-2 before 47:17 "
        "and 4-4-2 / 4-1-3-2 after).",
    )],
}
