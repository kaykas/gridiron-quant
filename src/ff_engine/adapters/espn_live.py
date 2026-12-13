"""Read-only ESPN Fantasy Football v3 league adapter (Python stdlib only).

Fetches public ESPN Fantasy Football leagues via the v3 ``lm-api-reads`` API
(no API key required for public leagues). Private leagues can optionally pass
a caller-supplied ``cookie_header`` string at runtime; credentials are never
stored, logged, or persisted by this module.

All parsing logic lives in pure offline functions (``parse_espn_league_payload``,
``extract_espn_slot_rules``) so unit tests run 100% offline.
"""
from __future__ import annotations

import json
import math
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from ..monte_carlo import SimPlayer

ESPN_LM_API_BASE = "https://lm-api-reads.fantasy.espn.com/apis/v3/games/ffl/seasons"

# ESPN defaultPositionId -> canonical scored position
DEFAULT_POS_MAP: Dict[int, str] = {
    1: "QB",
    2: "RB",
    3: "WR",
    4: "TE",
    5: "K",
    16: "DEF",
}

# ESPN lineupSlotId -> starter category
STARTER_SLOT_LABELS: Dict[int, str] = {
    0: "QB",
    2: "RB",
    4: "WR",
    6: "TE",
    7: "OP",
    16: "DEF",
    17: "K",
    23: "FLEX",
}

BENCH_SLOT_IDS = frozenset({20, 21, 24})

PRO_TEAM_ABBR: Dict[int, str] = {
    0: "FA", 1: "ATL", 2: "BUF", 3: "CHI", 4: "CIN", 5: "CLE", 6: "DAL",
    7: "DEN", 8: "DET", 9: "GB", 10: "TEN", 11: "IND", 12: "KC", 13: "LV",
    14: "LAR", 15: "MIA", 16: "MIN", 17: "NE", 18: "NO", 19: "NYG",
    20: "NYJ", 21: "PHI", 22: "ARI", 23: "PIT", 24: "LAC", 25: "SF",
    26: "SEA", 27: "TB", 28: "WAS", 29: "CAR", 30: "JAX", 33: "BAL", 34: "HOU",
}

INJURY_STATUS_MAP: Dict[str, str] = {
    "ACTIVE": "available",
    "NORMAL": "available",
    "PROBABLE": "available",
    "QUESTIONABLE": "questionable",
    "DOUBTFUL": "doubtful",
    "OUT": "out",
    "INJURY_RESERVE": "injured_reserve",
    "IR": "injured_reserve",
    "SUSPENSION": "suspended",
    "BEREAVEMENT": "out",
}


@dataclass(frozen=True)
class EspnTeamStanding:
    team_id: str
    team_name: str
    owner_name: str
    wins: int
    losses: int
    ties: int
    points_for: float
    points_against: float
    expected_wins: float
    luck_delta: float
    avg_points: float
    latest_week_points: float
    starter_count: int
    faab_remaining: Optional[float] = None


@dataclass(frozen=True)
class EspnLeagueAnalysis:
    league_id: str
    league_name: str
    season: str
    week: int
    scoring_label: str
    n_teams: int
    slot_rules: Dict[str, Any]
    standings: Tuple[EspnTeamStanding, ...]
    sim_rosters: Dict[str, List[SimPlayer]]
    team_labels: Dict[str, str]


def _http_get_json(
    url: str,
    *,
    cookie_header: Optional[str] = None,
    timeout_s: int = 20,
) -> Any:
    headers = {
        "User-Agent": "gridiron-quant/0.3",
        "Accept": "application/json",
    }
    if cookie_header:
        headers["Cookie"] = cookie_header
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        if exc.code in (401, 403):
            raise PermissionError(
                f"ESPN league requires authentication (HTTP {exc.code}). "
                "Supply a valid cookie_header for private leagues."
            ) from exc
        raise


def _infer_espn_scoring_label(settings: Mapping[str, Any]) -> str:
    scoring_items = (settings.get("scoringSettings") or {}).get("scoringItems") or []
    rec_pts = 0.0
    for item in scoring_items:
        if int(item.get("statId", -1)) == 53:
            rec_pts = float(item.get("points", 0.0) or 0.0)
            break
    if rec_pts >= 0.99:
        return "Full PPR"
    if rec_pts >= 0.49:
        return "Half PPR"
    return "Standard (Non-PPR)"


def extract_espn_slot_rules(settings: Mapping[str, Any]) -> Dict[str, Any]:
    """Translate ESPN ``rosterSettings.lineupSlotCounts`` into engine slot rules."""
    counts = (settings.get("rosterSettings") or {}).get("lineupSlotCounts") or {}
    qb = int(counts.get("0", 1) or 0)
    rb = int(counts.get("2", 2) or 0)
    wr = int(counts.get("4", 2) or 0)
    te = int(counts.get("6", 1) or 0)
    k = int(counts.get("17", 1) or 0)
    dst = int(counts.get("16", 1) or 0)
    flex = int(counts.get("23", 1) or 0)
    op = int(counts.get("7", 0) or 0)

    wildcard_count = flex + op
    if op > 0 and flex == 0:
        wc_elig: Optional[List[str]] = ["QB", "RB", "WR", "TE"]
    elif op > 0:
        wc_elig = ["QB", "RB", "WR", "TE"]
    elif flex > 0:
        wc_elig = ["RB", "WR", "TE"]
    else:
        wc_elig = None

    return {
        "base": {
            "QB": qb,
            "RB": rb,
            "WR": wr,
            "TE": te,
            "K": k,
            "DEF": dst,
        },
        "wildcard": wildcard_count,
        "wildcardEligible": wc_elig,
        "mondaySlot": False,
    }


def _extract_projected_points(player_obj: Mapping[str, Any], week: int) -> float:
    for stat in player_obj.get("stats") or []:
        if (
            int(stat.get("statSourceId", -1)) == 1
            and int(stat.get("scoringPeriodId", -1)) == int(week)
        ):
            val = stat.get("appliedTotal")
            if val is not None:
                return float(val)
    return 0.0


def _extract_actual_points(player_obj: Mapping[str, Any], week: int) -> float:
    for stat in player_obj.get("stats") or []:
        if (
            int(stat.get("statSourceId", -1)) == 0
            and int(stat.get("scoringPeriodId", -1)) == int(week)
        ):
            val = stat.get("appliedTotal")
            if val is not None:
                return float(val)
    return 0.0


def parse_espn_league_payload(
    payload: Mapping[str, Any],
    *,
    focus_week: Optional[int] = None,
) -> EspnLeagueAnalysis:
    """Pure offline parser converting ESPN v3 league JSON into standings + SimPlayers."""
    league_id = str(payload.get("id") or "unknown")
    season = str(payload.get("seasonId") or "2026")
    settings = payload.get("settings") or {}
    status = payload.get("status") or {}
    league_name = str(settings.get("name") or f"ESPN League {league_id}")
    scoring_label = _infer_espn_scoring_label(settings)
    slot_rules = extract_espn_slot_rules(settings)

    week = int(
        focus_week
        or payload.get("scoringPeriodId")
        or status.get("currentMatchupPeriod")
        or 1
    )

    acq_settings = settings.get("acquisitionSettings") or {}
    total_faab = acq_settings.get("acquisitionBudget")

    member_names: Dict[str, str] = {}
    for m in payload.get("members") or []:
        mid = str(m.get("id") or "")
        if mid:
            display = str(
                m.get("displayName")
                or f"{m.get('firstName', '')} {m.get('lastName', '')}".strip()
                or mid
            )
            member_names[mid] = display

    # Compute weekly all-play expected wins from schedule matchups
    weekly_scores: Dict[int, Dict[str, float]] = {}
    for match in payload.get("schedule") or []:
        mp = int(match.get("matchupPeriodId", 0) or 0)
        if mp <= 0:
            continue
        for side in ("home", "away"):
            blk = match.get(side)
            if not isinstance(blk, dict) or blk.get("teamId") is None:
                continue
            pts = float(blk.get("totalPoints", 0.0) or 0.0)
            if pts > 0.0:
                weekly_scores.setdefault(mp, {})[str(blk["teamId"])] = pts

    exp_wins_by_team: Dict[str, float] = {}
    latest_pts_by_team: Dict[str, float] = {}
    latest_completed_wk = max(weekly_scores.keys()) if weekly_scores else 0

    for wk, sc_map in sorted(weekly_scores.items()):
        tids = list(sc_map.keys())
        n = len(tids)
        if n < 2:
            continue
        for tid in tids:
            my_pts = sc_map[tid]
            beats = sum(1.0 for o in tids if o != tid and my_pts > sc_map[o])
            ties = sum(0.5 for o in tids if o != tid and my_pts == sc_map[o])
            exp_wins_by_team[tid] = exp_wins_by_team.get(tid, 0.0) + (beats + ties) / (n - 1)
            if wk == latest_completed_wk:
                latest_pts_by_team[tid] = my_pts

    standings_list: List[EspnTeamStanding] = []
    sim_rosters: Dict[str, List[SimPlayer]] = {}
    team_labels: Dict[str, str] = {}

    for team in payload.get("teams") or []:
        tid = str(team.get("id"))
        tname = str(
            team.get("name")
            or f"{team.get('location', '')} {team.get('nickname', '')}".strip()
            or f"Team {tid}"
        )
        owners = team.get("owners") or []
        owner_name = member_names.get(str(owners[0]), tname) if owners else tname
        team_labels[tid] = tname

        overall = ((team.get("record") or {}).get("overall")) or {}
        wins = int(overall.get("wins", 0) or 0)
        losses = int(overall.get("losses", 0) or 0)
        ties = int(overall.get("ties", 0) or 0)
        pf = float(overall.get("pointsFor", 0.0) or 0.0)
        pa = float(overall.get("pointsAgainst", 0.0) or 0.0)
        gp = max(1, wins + losses + ties)
        avg_pts = pf / gp

        exp_w = exp_wins_by_team.get(tid, float(wins) + 0.5 * ties)
        actual_w = float(wins) + 0.5 * ties
        luck = actual_w - exp_w

        faab_rem: Optional[float] = None
        if total_faab is not None:
            spent = float(
                ((team.get("transactionCounter") or {}).get("acquisitionBudgetSpent")) or 0.0
            )
            faab_rem = max(0.0, float(total_faab) - spent)

        entries = (team.get("roster") or {}).get("entries") or []
        sim_players: List[SimPlayer] = []
        for idx, entry in enumerate(entries):
            slot_id = int(entry.get("lineupSlotId", 20))
            if slot_id in BENCH_SLOT_IDS:
                continue
            p_entry = entry.get("playerPoolEntry") or {}
            p_obj = p_entry.get("player") or {}
            pid = str(entry.get("playerId") or p_obj.get("id") or f"{tid}_{idx}")
            pos = DEFAULT_POS_MAP.get(int(p_obj.get("defaultPositionId", 0)), "WR")
            nfl_team = PRO_TEAM_ABBR.get(int(p_obj.get("proTeamId", 0)), "FA")
            proj = _extract_projected_points(p_obj, week)
            if proj <= 0.0:
                proj = max(4.0, avg_pts / max(1, sum(1 for e in entries if int(e.get("lineupSlotId", 20)) not in BENCH_SLOT_IDS)))
            sim_players.append(
                SimPlayer(
                    player_id=pid,
                    position=pos,
                    team=nfl_team,
                    opponent=f"OPP_{nfl_team}",
                    game_id=f"G_{nfl_team}",
                    current_points=0.0,
                    rem_mean=round(proj, 2),
                    full_base_mean=round(proj, 2),
                    rem_fraction=1.0,
                )
            )

        if not sim_players:
            base_positions = ["QB", "RB", "RB", "WR", "WR", "TE", "WR", "K", "DEF"]
            per_slot = max(8.0, avg_pts / len(base_positions)) if avg_pts > 0 else 12.0
            for idx, pos in enumerate(base_positions, 1):
                sim_players.append(
                    SimPlayer(
                        player_id=f"{tid}_slot_{idx}",
                        position=pos,
                        team=f"T{tid}",
                        opponent=f"OPP_{tid}",
                        game_id=f"G_{tid}_{idx}",
                        current_points=0.0,
                        rem_mean=round(per_slot, 2),
                        full_base_mean=round(per_slot, 2),
                        rem_fraction=1.0,
                    )
                )

        sim_rosters[tid] = sim_players
        standings_list.append(
            EspnTeamStanding(
                team_id=tid,
                team_name=tname,
                owner_name=owner_name,
                wins=wins,
                losses=losses,
                ties=ties,
                points_for=round(pf, 2),
                points_against=round(pa, 2),
                expected_wins=round(exp_w, 2),
                luck_delta=round(luck, 2),
                avg_points=round(avg_pts, 2),
                latest_week_points=round(latest_pts_by_team.get(tid, avg_pts), 2),
                starter_count=len(sim_players),
                faab_remaining=round(faab_rem, 2) if faab_rem is not None else None,
            )
        )

    standings_list.sort(key=lambda s: (-s.wins, -s.points_for, s.team_id))

    return EspnLeagueAnalysis(
        league_id=league_id,
        league_name=league_name,
        season=season,
        week=week,
        scoring_label=scoring_label,
        n_teams=len(standings_list),
        slot_rules=slot_rules,
        standings=tuple(standings_list),
        sim_rosters=sim_rosters,
        team_labels=team_labels,
    )


def fetch_espn_league(
    league_id: str | int,
    *,
    season: int = 2026,
    week: Optional[int] = None,
    cookie_header: Optional[str] = None,
    timeout_s: int = 20,
) -> EspnLeagueAnalysis:
    """Fetch and parse a public (or cookie-authenticated) ESPN Fantasy Football league."""
    views = ("mTeam", "mRoster", "mSettings", "mMatchup", "mStatus")
    query = "&".join(f"view={v}" for v in views)
    if week is not None:
        query += f"&scoringPeriodId={int(week)}"
    url = f"{ESPN_LM_API_BASE}/{int(season)}/segments/0/leagues/{league_id}?{query}"
    payload = _http_get_json(url, cookie_header=cookie_header, timeout_s=timeout_s)
    return parse_espn_league_payload(payload, focus_week=week)
