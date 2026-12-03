"""Deterministic offline synthetic league and season generator.

Generates completely fictional pro teams, fantasy franchises, players, Vegas
game lines, Monday-night slates, multi-source projections (with known source
biases, low-SNR kicker/defense feeds, and missing-source rows), and correlated
realized game outcomes. Runs 100% offline with zero API keys.
"""
from __future__ import annotations

import hashlib
import math
import random
from dataclasses import dataclass
from statistics import NormalDist
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ..calibration import CalibrationInput
from ..interfaces import LeagueSnapshot, SnapshotMetadata
from ..lineup_decision import DEFAULT_SLOT_RULES, DecisionPlayer
from ..monte_carlo import FACTOR_LOADINGS, POS_CV, POS_FLOOR, POS_SD_FLOOR, SimPlayer, sample_shifted_lognormal_from_z
from ..vegas_adapter import VegasGameLine, VegasOddsAdapter

_NORMAL = NormalDist()

# 24 completely fictional 3-letter pro team codes (12 weekly matchups).
FICTIONAL_TEAMS: Tuple[str, ...] = (
    "ALP", "BRV", "CRV", "DRK", "ELK", "FLC",
    "GRF", "HWK", "IRN", "JAG", "KST", "LYX",
    "MNT", "NVY", "ORX", "PNX", "QRT", "RVN",
    "STG", "TRN", "URS", "VPR", "WLF", "ZPH",
)

_POS_DIST: Dict[str, Tuple[float, float]] = {
    # (mean true expectation, spread across roster depth)
    "QB": (17.5, 4.0),
    "RB": (11.5, 4.2),
    "WR": (11.0, 4.0),
    "TE": (8.5, 3.0),
    "K": (8.5, 1.0),
    "DEF": (7.5, 2.2),
}

_ROSTER_TEMPLATE: Tuple[Tuple[str, int], ...] = (
    ("QB", 2),
    ("RB", 4),
    ("WR", 4),
    ("TE", 2),
    ("K", 2),
    ("DEF", 2),
)


def _derive_rng(seed: int | str, tag: str) -> random.Random:
    digest = hashlib.sha256(f"ff-synth-v1|{seed}|{tag}".encode("utf-8")).digest()
    return random.Random(int.from_bytes(digest[:16], "big"))


def _std_norm(rng: random.Random) -> float:
    u = min(1.0 - 1e-12, max(1e-12, rng.random()))
    return _NORMAL.inv_cdf(u)


@dataclass(frozen=True)
class SyntheticWeekData:
    """Complete deterministic synthetic league week with ground-truth outcomes."""

    season: int
    week: int
    seed: int | str
    games: Tuple[VegasGameLine, ...]
    monday_teams: Tuple[str, ...]
    rosters_calibration: Dict[str, Tuple[CalibrationInput, ...]]
    rosters_decision: Dict[str, Tuple[DecisionPlayer, ...]]
    rosters_sim: Dict[str, Tuple[SimPlayer, ...]]
    actual_player_scores: Dict[str, float]
    player_meta: Dict[str, Dict[str, Any]]


@dataclass(frozen=True)
class SyntheticSeasonData:
    """Multi-week synthetic season for walk-forward calibration and MC backtesting."""

    season: int
    seed: int | str
    weeks: Dict[int, SyntheticWeekData]


def generate_synthetic_week(
    *,
    week: int = 1,
    season: int = 2026,
    n_franchises: int = 12,
    seed: int | str = 42,
    live_in_progress: bool = False,
) -> SyntheticWeekData:
    """Generate a single deterministic 12-team (configurable) synthetic league week."""
    rng = _derive_rng(seed, f"week-{season}-{week}")
    teams = list(FICTIONAL_TEAMS)
    rng.shuffle(teams)

    # 12 games; last 2 teams form the Monday-night game.
    games: List[VegasGameLine] = []
    team_to_game: Dict[str, Tuple[str, str]] = {}  # team -> (game_id, opp)
    va = VegasOddsAdapter()
    for g_idx in range(0, len(teams), 2):
        away, home = teams[g_idx], teams[g_idx + 1]
        ou = round(rng.uniform(39.5, 52.5) * 2.0) / 2.0
        spread = round(rng.uniform(-9.5, 9.5) * 2.0) / 2.0
        gl = VegasGameLine(week=week, away_team=away, home_team=home, over_under=ou, spread=spread)
        games.append(gl)
        va.register_game(gl)
        gid = f"W{week:02d}-G{(g_idx // 2) + 1:02d}"
        team_to_game[home] = (gid, away)
        team_to_game[away] = (gid, home)

    monday_teams = (games[-1].away_team, games[-1].home_team)
    monday_set = set(monday_teams)

    # Latent game & team shocks for generating correlated realized actuals.
    rng_act = _derive_rng(seed, f"actuals-{season}-{week}")
    z_game = {f"W{week:02d}-G{i+1:02d}": _std_norm(rng_act) for i in range(len(games))}
    z_off = {tm: _std_norm(rng_act) for tm in teams}

    # Optional in-progress remaining game fractions per game.
    game_rem_frac: Dict[str, float] = {}
    for idx in range(len(games)):
        gid = f"W{week:02d}-G{idx+1:02d}"
        if not live_in_progress:
            game_rem_frac[gid] = 1.0
        elif idx < 4:
            game_rem_frac[gid] = 0.0  # finished early slate
        elif idx < 8:
            game_rem_frac[gid] = 0.45  # late-window in progress
        elif idx < 11:
            game_rem_frac[gid] = 0.85  # prime-time just started
        else:
            game_rem_frac[gid] = 1.0  # Monday night not yet kicked

    rosters_cal: Dict[str, Tuple[CalibrationInput, ...]] = {}
    rosters_dec: Dict[str, Tuple[DecisionPlayer, ...]] = {}
    rosters_sim: Dict[str, Tuple[SimPlayer, ...]] = {}
    actuals: Dict[str, float] = {}
    player_meta: Dict[str, Dict[str, Any]] = {}

    pid_counter = 1000
    for f_idx in range(1, n_franchises + 1):
        fid = f"F{f_idx:02d}"
        cal_list: List[CalibrationInput] = []
        dec_list: List[DecisionPlayer] = []
        sim_list: List[SimPlayer] = []

        # Franchise skill tilt so teams have realistic separation in standings.
        team_talent_bias = rng.gauss(0.0, 1.4)

        for pos, count in _ROSTER_TEMPLATE:
            base_mu, base_sd = _POS_DIST[pos]
            for depth in range(count):
                pid_counter += 1
                pid = f"P{pid_counter}"
                tm = teams[(pid_counter * 7 + f_idx * 3 + depth) % len(teams)]
                gid, opp = team_to_game[tm]
                opp_itt = va.get_opponent_implied_team_total(week, tm)
                is_mnf = tm in monday_set

                # True underlying weekly expectation (with DEF Opp-ITT signal).
                depth_penalty = -depth * (2.6 if pos in ("QB", "RB", "WR") else 1.3)
                true_mean = base_mu + depth_penalty + team_talent_bias * 0.4 + rng.gauss(0.0, base_sd * 0.55)
                if pos == "DEF":
                    true_mean = 7.5 + (22.0 - opp_itt) * 0.35 + rng.gauss(0.0, 1.2)
                elif pos == "K":
                    true_mean = 8.5 + rng.gauss(0.0, 0.4)
                else:
                    true_mean = max(2.5, true_mean)

                # Simulated correlated realized actual outcome from factor copula.
                a, b, c = FACTOR_LOADINGS[pos]
                eps_w = math.sqrt(max(0.0, 1.0 - a * a - b * b - c * c))
                z_i = a * z_game[gid] + b * z_off[tm] + c * z_off[opp] + eps_w * _std_norm(rng_act)
                sd_full = math.hypot(POS_SD_FLOOR[pos], POS_CV[pos] * max(0.0, true_mean))
                actual = round(
                    sample_shifted_lognormal_from_z(true_mean, sd_full, POS_FLOOR[pos], z_i),
                    2,
                )
                actuals[pid] = actual

                # Multi-source noisy projections mimicking observed W2-W12 properties:
                # - MFL: +5.0 QB inflation (INT omission), noisy K/DEF
                # - Sleeper: cleaner skill projections, occasionally missing for K/DEF
                if pos == "QB":
                    qb_scale = min(1.0, max(0.0, true_mean / 15.0))
                    mfl_proj: Optional[float] = round(true_mean + 5.0 * qb_scale + rng.gauss(0.0, 2.0), 2)
                    slp_proj: Optional[float] = round(true_mean + rng.gauss(0.0, 1.3), 2)
                elif pos == "K":
                    mfl_proj = round(max(3.0, true_mean + rng.gauss(0.0, 3.2)), 2)
                    slp_proj = None
                elif pos == "DEF":
                    # Raw MFL DEF ignores half of the opp_itt signal and is noisy
                    mfl_proj = round(7.5 + rng.gauss(0.0, 2.8), 2)
                    slp_proj = None
                else:
                    mfl_proj = round(max(1.0, true_mean + rng.gauss(0.0, 2.0)), 2)
                    slp_proj = (
                        None
                        if rng.random() < 0.05
                        else round(max(1.0, true_mean + rng.gauss(0.0, 1.3)), 2)
                    )

                raw_vegas_delta = round(
                    (va.get_game_script_multiplier(week, tm, pos) - 1.0) * (mfl_proj or true_mean),
                    2,
                )
                raw_mom_delta = round(rng.gauss(0.0, 0.4), 2)

                cal_inp = CalibrationInput(
                    player_id=pid,
                    position=pos,
                    mfl_projection=mfl_proj,
                    sleeper_projection=slp_proj,
                    opp_itt=opp_itt,
                    has_vegas_line=True,
                    raw_vegas_delta=raw_vegas_delta,
                    raw_momentum_delta=raw_mom_delta,
                    actual_points=actual,
                    week=week,
                )
                cal_list.append(cal_inp)

                # DecisionPlayer uses clean true-expectation proxy (CLI overrides with calibrated output).
                pname = f"{tm}-{pos}{depth + 1}-{f_idx:02d}"
                dec_list.append(
                    DecisionPlayer(
                        player_id=pid,
                        name=pname,
                        position=pos,
                        team=tm,
                        points=round(true_mean, 2),
                        score_status="complete",
                        score_basis="synthetic benchmark projection",
                        monday_eligible=is_mnf,
                    )
                )

                rem_f = game_rem_frac[gid]
                banked = round(actual * (1.0 - rem_f), 2) if rem_f < 1.0 else 0.0
                rem_mean = round(true_mean * rem_f, 2)
                sim_list.append(
                    SimPlayer(
                        player_id=pid,
                        position=pos,
                        team=tm,
                        opponent=opp,
                        game_id=gid,
                        current_points=banked,
                        rem_mean=rem_mean,
                        full_base_mean=round(true_mean, 2),
                        rem_fraction=rem_f,
                    )
                )

                player_meta[pid] = {
                    "player_id": pid,
                    "name": pname,
                    "position": pos,
                    "team": tm,
                    "opponent": opp,
                    "game_id": gid,
                    "franchise_id": fid,
                    "monday_eligible": is_mnf,
                    "opp_itt": opp_itt,
                    "rem_fraction": rem_f,
                    "true_mean": round(true_mean, 2),
                }

        rosters_cal[fid] = tuple(cal_list)
        rosters_dec[fid] = tuple(dec_list)
        rosters_sim[fid] = tuple(sim_list)

    return SyntheticWeekData(
        season=season,
        week=week,
        seed=seed,
        games=tuple(games),
        monday_teams=monday_teams,
        rosters_calibration=rosters_cal,
        rosters_decision=rosters_dec,
        rosters_sim=rosters_sim,
        actual_player_scores=actuals,
        player_meta=player_meta,
    )


def generate_synthetic_season(
    *,
    n_weeks: int = 10,
    season: int = 2026,
    n_franchises: int = 12,
    seed: int | str = 42,
) -> SyntheticSeasonData:
    """Generate a deterministic multi-week synthetic season for backtesting."""
    weeks = {
        w: generate_synthetic_week(
            week=w,
            season=season,
            n_franchises=n_franchises,
            seed=f"{seed}-w{w}",
            live_in_progress=False,
        )
        for w in range(1, n_weeks + 1)
    }
    return SyntheticSeasonData(season=season, seed=seed, weeks=weeks)


class SyntheticLeagueProvider:
    """Offline ``ProjectionProvider`` backed by ``generate_synthetic_week``."""

    provider_name = "synthetic"

    def __init__(self, *, seed: int | str = 42, n_franchises: int = 12):
        self.seed = seed
        self.n_franchises = n_franchises

    def fetch_snapshot(
        self,
        *,
        season: int,
        week: int,
        league_id: Optional[str] = None,
    ) -> LeagueSnapshot:
        data = generate_synthetic_week(
            week=week,
            season=season,
            n_franchises=self.n_franchises,
            seed=f"{self.seed}-{league_id or 'default'}",
        )
        rosters_dict: Dict[str, List[Dict[str, Any]]] = {}
        for fid, cal_rows in data.rosters_calibration.items():
            rosters_dict[fid] = [
                {
                    **data.player_meta[row.player_id],
                    "mfl_projection": row.mfl_projection,
                    "sleeper_projection": row.sleeper_projection,
                    "actual_points": row.actual_points,
                }
                for row in cal_rows
            ]
        lines = [
            {
                "week": g.week,
                "away_team": g.away_team,
                "home_team": g.home_team,
                "over_under": g.over_under,
                "spread": g.spread,
            }
            for g in data.games
        ]
        meta = SnapshotMetadata(
            provider=self.provider_name,
            season=season,
            week=week,
            captured_at_utc=f"{season}-10-{min(28, week * 2):02d}T16:00:00+00:00",
            content_hash=hashlib.sha256(f"{self.seed}:{season}:{week}".encode()).hexdigest()[:16],
        )
        return LeagueSnapshot(
            metadata=meta,
            rosters=rosters_dict,
            vegas_lines=lines,
            monday_teams=data.monday_teams,
            slot_rules=DEFAULT_SLOT_RULES,
        )
