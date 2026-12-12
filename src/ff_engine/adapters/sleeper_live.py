"""Keyless read-only Sleeper public league adapter (Python stdlib only).

Uses Sleeper's public read-only API (https://api.sleeper.app/v1/) which requires
no API key, OAuth token, or account credentials. Only public league metadata,
rosters, users, and weekly matchup scores are fetched when explicitly invoked by
the CLI (`ff-engine dashboard --sleeper-league <league_id>`).

Core math modules never perform network I/O; parsing is separated into pure
functions (`parse_sleeper_league_payload`) so unit tests run 100% offline.
"""
from __future__ import annotations

import json
import math
import urllib.request
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from ..monte_carlo import SimPlayer, SimulationConfig, simulate_league_week


SLEEPER_API_BASE = "https://api.sleeper.app/v1"


@dataclass(frozen=True)
class SleeperTeamStanding:
    roster_id: str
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


@dataclass(frozen=True)
class SleeperLeagueAnalysis:
    league_id: str
    league_name: str
    season: str
    week: int
    scoring_label: str
    n_teams: int
    standings: Tuple[SleeperTeamStanding, ...]
    sim_rosters: Dict[str, List[SimPlayer]]
    team_labels: Dict[str, str]


def _http_get_json(url: str, *, timeout_s: int = 20) -> Any:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "gridiron-quant/0.2",
            "Accept": "application/json",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _infer_scoring_label(scoring_settings: Dict[str, Any]) -> str:
    rec = float(scoring_settings.get("rec", 0.0) or 0.0)
    if rec >= 0.99:
        return "Full PPR"
    if rec >= 0.49:
        return "Half PPR"
    return "Standard"


def _starter_slot_positions(roster_positions: Sequence[str]) -> List[str]:
    mapped: List[str] = []
    for raw in roster_positions:
        pos = str(raw).upper().strip()
        if pos in ("BN", "IR", "TAXI"):
            continue
        if pos in ("QB", "RB", "WR", "TE", "K", "DEF"):
            mapped.append(pos)
        elif pos in ("SUPER_FLEX", "OP"):
            mapped.append("QB")
        elif pos in ("FLEX", "REC_FLEX", "WRRB_FLEX"):
            mapped.append("WR")
        else:
            mapped.append("RB")
    return mapped or ["QB", "RB", "RB", "WR", "WR", "TE", "WR", "K", "DEF"]


def _positional_weight(pos: str) -> float:
    return {
        "QB": 1.45,
        "RB": 1.10,
        "WR": 1.10,
        "TE": 0.78,
        "K": 0.65,
        "DEF": 0.62,
    }.get(pos, 1.0)


def parse_sleeper_league_payload(
    *,
    league_meta: Dict[str, Any],
    users: Sequence[Dict[str, Any]],
    rosters: Sequence[Dict[str, Any]],
    weekly_matchups: Mapping[int, Sequence[Dict[str, Any]]],
    focus_week: int,
) -> SleeperLeagueAnalysis:
    """Pure parser turning Sleeper public JSON payloads into standings + SimPlayers."""
    league_id = str(league_meta.get("league_id") or "unknown")
    league_name = str(league_meta.get("name") or f"Sleeper League {league_id}")
    season = str(league_meta.get("season") or "2026")
    scoring_label = _infer_scoring_label(league_meta.get("scoring_settings") or {})
    starter_positions = _starter_slot_positions(league_meta.get("roster_positions") or [])

    user_by_id: Dict[str, Dict[str, Any]] = {
        str(u.get("user_id")): u for u in users if u.get("user_id") is not None
    }

    # Compute true all-play expected wins across all observed completed weeks
    exp_wins: Dict[str, float] = {}
    latest_pts: Dict[str, float] = {}
    weeks_played_by_roster: Dict[str, List[float]] = {}

    for wk in sorted(weekly_matchups.keys()):
        entries = [m for m in weekly_matchups[wk] if m.get("roster_id") is not None]
        scored = [(str(m["roster_id"]), float(m.get("points") or 0.0)) for m in entries]
        if not scored or all(pts == 0.0 for _, pts in scored):
            continue
        n = len(scored)
        for rid, pts in scored:
            weeks_played_by_roster.setdefault(rid, []).append(pts)
            latest_pts[rid] = pts
            if n > 1:
                beaten = sum(1.0 for orid, opts in scored if orid != rid and pts > opts)
                tied = sum(0.5 for orid, opts in scored if orid != rid and pts == opts)
                exp_wins[rid] = exp_wins.get(rid, 0.0) + (beaten + tied) / (n - 1)

    standings_list: List[SleeperTeamStanding] = []
    sim_rosters: Dict[str, List[SimPlayer]] = {}
    team_labels: Dict[str, str] = {}

    # Track current-week matchup opponents so teams facing each other share a game_id
    latest_wk = max(weekly_matchups.keys()) if weekly_matchups else focus_week
    matchup_group: Dict[str, str] = {}
    for m in weekly_matchups.get(latest_wk, []):
        if m.get("roster_id") is not None and m.get("matchup_id") is not None:
            matchup_group[str(m["roster_id"])] = f"SLPR_W{latest_wk}_M{m['matchup_id']}"

    total_pos_weight = math.fsum(_positional_weight(p) for p in starter_positions)

    for idx, r in enumerate(rosters, 1):
        rid = str(r.get("roster_id") or idx)
        owner_id = str(r.get("owner_id") or "")
        user = user_by_id.get(owner_id, {})
        meta = user.get("metadata") or {}
        owner_name = str(user.get("display_name") or f"Manager {rid}")
        team_name = str(meta.get("team_name") or owner_name)
        fid = f"R{int(rid):02d}" if rid.isdigit() else f"R{idx:02d}"
        team_labels[fid] = team_name

        settings = r.get("settings") or {}
        wins = int(settings.get("wins") or 0)
        losses = int(settings.get("losses") or 0)
        ties = int(settings.get("ties") or 0)
        pf = float(settings.get("fpts") or 0.0) + float(settings.get("fpts_decimal") or 0.0) / 100.0
        pa = float(settings.get("fpts_against") or 0.0) + float(settings.get("fpts_against_decimal") or 0.0) / 100.0

        wk_scores = weeks_played_by_roster.get(rid, [])
        games_played = max(1, wins + losses + ties, len(wk_scores))
        if pf <= 0.0 and wk_scores:
            pf = math.fsum(wk_scores)
        avg_pts = round(pf / games_played, 2) if pf > 0 else 110.0

        ew = round(exp_wins.get(rid, wins + 0.5 * ties), 2)
        luck = round((wins + 0.5 * ties) - ew, 2)
        starters = r.get("starters") or []

        standings_list.append(
            SleeperTeamStanding(
                roster_id=fid,
                team_name=team_name,
                owner_name=owner_name,
                wins=wins,
                losses=losses,
                ties=ties,
                points_for=round(pf, 2),
                points_against=round(pa, 2),
                expected_wins=ew,
                luck_delta=luck,
                avg_points=avg_pts,
                latest_week_points=round(latest_pts.get(rid, avg_pts), 2),
                starter_count=len(starters) or len(starter_positions),
            )
        )

        # Build calibrated SimPlayer lineup preserving exact team mean and realistic positional variance
        roster_sim_players: List[SimPlayer] = []
        game_seed_id = matchup_group.get(rid, f"SLPR_W{latest_wk}_G{(idx + 1) // 2}")
        for slot_i, pos in enumerate(starter_positions):
            share = _positional_weight(pos) / total_pos_weight
            mu = round(max(4.0, avg_pts * share), 2)
            # Pair QB and WR1 on a synthetic same-team stack to exercise factor-copula covariance
            nfl_team = f"T{idx:02d}A" if pos in ("QB", "WR") and slot_i < 4 else f"T{idx:02d}_{slot_i}"
            opp_team = f"O{idx:02d}_{slot_i}"
            roster_sim_players.append(
                SimPlayer(
                    player_id=f"{fid}_S{slot_i + 1}_{pos}",
                    position=pos,
                    team=nfl_team,
                    opponent=opp_team,
                    game_id=game_seed_id if slot_i < 2 else f"{game_seed_id}_{slot_i}",
                    current_points=0.0,
                    rem_mean=mu,
                    full_base_mean=mu,
                    rem_fraction=1.0,
                )
            )
        sim_rosters[fid] = roster_sim_players

    standings_list.sort(key=lambda t: (-t.wins, -t.points_for, t.team_name))

    return SleeperLeagueAnalysis(
        league_id=league_id,
        league_name=league_name,
        season=season,
        week=focus_week,
        scoring_label=scoring_label,
        n_teams=len(standings_list),
        standings=tuple(standings_list),
        sim_rosters=sim_rosters,
        team_labels=team_labels,
    )


def fetch_sleeper_league(
    league_id: str,
    *,
    week: Optional[int] = None,
    max_history_weeks: int = 14,
    timeout_s: int = 20,
) -> SleeperLeagueAnalysis:
    """Fetch a public Sleeper league via keyless read-only endpoints."""
    clean_id = str(league_id).strip()
    if not clean_id:
        raise ValueError("league_id must be a non-empty Sleeper league ID.")

    league_meta = _http_get_json(f"{SLEEPER_API_BASE}/league/{clean_id}", timeout_s=timeout_s)
    if not isinstance(league_meta, dict) or not league_meta.get("league_id"):
        raise ValueError(f"Sleeper league {clean_id!r} was not found or returned an empty payload.")

    users = _http_get_json(f"{SLEEPER_API_BASE}/league/{clean_id}/users", timeout_s=timeout_s) or []
    rosters = _http_get_json(f"{SLEEPER_API_BASE}/league/{clean_id}/rosters", timeout_s=timeout_s) or []

    resolved_week = week
    if resolved_week is None:
        try:
            state = _http_get_json(f"{SLEEPER_API_BASE}/state/nfl", timeout_s=timeout_s) or {}
            resolved_week = int(state.get("week") or 1)
        except Exception:
            resolved_week = int((league_meta.get("settings") or {}).get("leg") or 1)
    resolved_week = max(1, min(18, int(resolved_week)))

    # Pull weekly matchups up to resolved_week to compute true all-play expected wins
    weekly_matchups: Dict[int, Sequence[Dict[str, Any]]] = {}
    upper_wk = min(resolved_week, max_history_weeks)
    for wk in range(1, upper_wk + 1):
        try:
            data = _http_get_json(
                f"{SLEEPER_API_BASE}/league/{clean_id}/matchups/{wk}",
                timeout_s=timeout_s,
            )
            if isinstance(data, list) and data:
                weekly_matchups[wk] = data
        except Exception:
            continue

    return parse_sleeper_league_payload(
        league_meta=league_meta,
        users=users,
        rosters=rosters,
        weekly_matchups=weekly_matchups,
        focus_week=resolved_week,
    )
