"""Factor-Copula + Mean-Preserving Shifted-Lognormal / Shifted-Gamma Monte Carlo.

100% Python standard library (zero numpy/scipy).

Replaces zero-clamped independent Gaussians (``max(0.0, gauss(rem, std))``)
which suffer from positive mean truncation inflation (especially late in games)
and ignore intra-game / team-stack / opposing-defense correlations.
"""
from __future__ import annotations

import hashlib
import math
import random
from dataclasses import dataclass
from statistics import NormalDist
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

from .scoring_rules import (
    binary_log_loss,
    brier_score,
    crps_from_samples,
    interval_coverage,
    mc_se,
    pit_value,
    ranked_probability_score,
)

__all__ = [
    "POS_FLOOR",
    "POS_CV",
    "POS_SD_FLOOR",
    "FACTOR_LOADINGS",
    "SimPlayer",
    "SimulationConfig",
    "TeamSimSummary",
    "SimulationResult",
    "simulate_league_week",
    "sample_shifted_lognormal_from_z",
    "sample_shifted_gamma_from_z",
    "crps_from_samples",
    "brier_score",
    "binary_log_loss",
    "ranked_probability_score",
    "pit_value",
    "interval_coverage",
    "mc_se",
]

_NORMAL = NormalDist()

POS_FLOOR: Dict[str, float] = {
    "QB": -2.0,
    "RB": -1.5,
    "WR": -1.5,
    "TE": -1.5,
    "K": -1.0,
    "DEF": -6.0,
}

# 12-week empirical 68.3%-coverage positional CV defaults (Weeks 2-13, n = 1,378 starter-weeks).
POS_CV: Dict[str, float] = {
    "QB": 0.57,
    "RB": 0.58,
    "WR": 0.66,
    "TE": 0.70,
    "K": 0.56,
    "DEF": 0.92,
}

POS_SD_FLOOR: Dict[str, float] = {
    "QB": 2.0,
    "RB": 1.5,
    "WR": 1.5,
    "TE": 1.2,
    "K": 1.5,
    "DEF": 2.5,
}

# (alpha_game, beta_own_off, gamma_opp_off)
FACTOR_LOADINGS: Dict[str, Tuple[float, float, float]] = {
    "QB": (0.25, 0.60, 0.10),
    "RB": (0.10, 0.25, -0.15),
    "WR": (0.22, 0.45, 0.08),
    "TE": (0.20, 0.40, 0.08),
    "K": (0.15, 0.30, 0.00),
    "DEF": (-0.20, 0.10, -0.55),
}


def _norm_pos(position: str) -> str:
    p = (position or "").strip().upper()
    if p == "PK":
        return "K"
    if p in ("DST", "D/ST", "DEFENSE"):
        return "DEF"
    return p


def _derive_seed(root_seed: int | str, label: str) -> int:
    payload = f"ff-mc-v1|{root_seed}|{label}".encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:16], "big")


def _std_normal(rng: random.Random) -> float:
    u = rng.random()
    if u < 1e-12:
        u = 1e-12
    elif u > 1.0 - 1e-12:
        u = 1.0 - 1e-12
    return _NORMAL.inv_cdf(u)


@dataclass(frozen=True)
class SimPlayer:
    """One active starter in a simulated league week."""

    player_id: str
    position: str
    team: str
    opponent: str
    game_id: str
    current_points: float = 0.0
    rem_mean: float = 0.0
    full_base_mean: float = 0.0
    rem_fraction: float = 1.0
    cv: Optional[float] = None
    sd_full: Optional[float] = None
    floor: Optional[float] = None
    sd_floor: Optional[float] = None

    def normalized_position(self) -> str:
        return _norm_pos(self.position)

    def effective_floor(self) -> float:
        if self.floor is not None:
            return float(self.floor)
        return POS_FLOOR.get(self.normalized_position(), -1.5)

    def effective_sd_full(self) -> float:
        if self.sd_full is not None:
            return max(0.0, float(self.sd_full))
        pos = self.normalized_position()
        cv = float(self.cv) if self.cv is not None else POS_CV.get(pos, 0.60)
        a = float(self.sd_floor) if self.sd_floor is not None else POS_SD_FLOOR.get(pos, 1.5)
        return math.hypot(a, cv * max(0.0, float(self.full_base_mean)))

    def effective_rem_std(self) -> float:
        if self.rem_fraction <= 0.0:
            return 0.0
        return self.effective_sd_full() * math.sqrt(self.rem_fraction)


@dataclass(frozen=True)
class SimulationConfig:
    """Configuration for a deterministic league-week Monte Carlo simulation."""

    n_sims: int = 5000
    seed: int | str = 42
    correlated: bool = True
    distribution: str = "shifted_lognormal"
    score_precision: int = 2
    include_independent_baseline: bool = False
    store_team_samples: bool = False
    store_player_samples: bool = False
    top_k_cutoffs: Tuple[int, ...] = (1, 3, 5)

    def validate(self) -> None:
        if isinstance(self.n_sims, bool) or not isinstance(self.n_sims, int) or self.n_sims < 1:
            raise ValueError(f"n_sims must be a positive int, got {self.n_sims!r}")
        if self.distribution not in ("shifted_lognormal", "shifted_gamma"):
            raise ValueError(
                f"distribution must be 'shifted_lognormal' or 'shifted_gamma', got {self.distribution!r}"
            )
        if isinstance(self.score_precision, bool) or not isinstance(self.score_precision, int) or self.score_precision < 0:
            raise ValueError(f"score_precision must be >= 0 int, got {self.score_precision!r}")


@dataclass(frozen=True)
class TeamSimSummary:
    """Per-franchise simulation output with separate point summaries and MC SE."""

    team_id: str
    current_points: float
    projected_mean: float
    simulated_mean: float
    simulated_median: float
    simulated_std: float
    p10: float
    p90: float
    rank_probs: Dict[int, float]
    rank_se: Dict[int, float]
    top_k_probs: Dict[int, float]
    top_k_se: Dict[int, float]
    expected_rank: float
    samples: Optional[Tuple[float, ...]] = None


@dataclass(frozen=True)
class SimulationResult:
    """Complete output of ``simulate_league_week``."""

    n_sims: int
    n_teams: int
    seed: int | str
    correlated: bool
    distribution: str
    teams: Dict[str, TeamSimSummary]
    independent_baseline: Optional["SimulationResult"] = None
    player_samples: Optional[Dict[str, Tuple[float, ...]]] = None


def sample_shifted_lognormal_from_z(
    mean: float,
    std: float,
    floor: float,
    z: float,
) -> float:
    """Map standard normal z -> shifted lognormal with EXACT mean and variance."""
    if std <= 1e-12:
        return mean
    eff_floor = min(float(floor), mean - max(0.5, 0.25 * std))
    m = mean - eff_floor
    s2 = math.log1p((std * std) / (m * m))
    s = math.sqrt(s2)
    return eff_floor + m * math.exp(s * z - 0.5 * s2)


def sample_shifted_gamma_from_z(
    mean: float,
    std: float,
    floor: float,
    z: float,
) -> float:
    """Map standard normal z -> mean-preserving shifted Gamma via Wilson-Hilferty."""
    if std <= 1e-12:
        return mean
    eff_floor = min(float(floor), mean - max(0.5, 0.25 * std))
    m = mean - eff_floor
    var = std * std
    k = (m * m) / var
    if k < 1.0:
        return sample_shifted_lognormal_from_z(mean, std, floor, z)
    c = 1.0 / (9.0 * k)
    u = 1.0 - c + z * math.sqrt(c)
    w3 = 0.0 if u <= 0.0 else u * u * u
    # Exact analytical mean of (1 - c + sqrt(c)*Z)^3 is (1 - c)^3 + 3*(1 - c)*c = 1 - c^3.
    wh_mean = 1.0 - c * c * c
    return eff_floor + m * (w3 / wh_mean)


def _quantile_sorted(xs: Sequence[float], q: float) -> float:
    m = len(xs)
    if m == 0:
        return float("nan")
    if m == 1:
        return xs[0]
    pos = q * (m - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return xs[lo]
    frac = pos - lo
    return xs[lo] * (1.0 - frac) + xs[hi] * frac


def _validate_player(p: SimPlayer) -> None:
    if not p.player_id or not str(p.player_id).strip():
        raise ValueError("SimPlayer.player_id must be non-empty")
    for name, val in (
        ("current_points", p.current_points),
        ("rem_mean", p.rem_mean),
        ("full_base_mean", p.full_base_mean),
        ("rem_fraction", p.rem_fraction),
    ):
        if not math.isfinite(val):
            raise ValueError(f"SimPlayer({p.player_id}).{name} must be finite, got {val!r}")
    if not (0.0 <= p.rem_fraction <= 1.0):
        raise ValueError(
            f"SimPlayer({p.player_id}).rem_fraction must be in [0, 1], got {p.rem_fraction!r}"
        )


def _run_simulation_core(
    rosters: Mapping[str, Sequence[SimPlayer]],
    config: SimulationConfig,
    *,
    correlated: bool,
) -> SimulationResult:
    team_ids = sorted(rosters.keys())
    n_teams = len(team_ids)
    if n_teams == 0:
        raise ValueError("rosters must contain at least one franchise")

    unique_players: Dict[str, SimPlayer] = {}
    team_player_ids: Dict[str, List[str]] = {}
    for tid in team_ids:
        seen_in_team: set[str] = set()
        pids: List[str] = []
        for p in sorted(rosters[tid], key=lambda x: x.player_id):
            _validate_player(p)
            if p.player_id in seen_in_team:
                raise ValueError(f"duplicate player_id {p.player_id!r} on team {tid!r}")
            seen_in_team.add(p.player_id)
            if p.player_id not in unique_players:
                unique_players[p.player_id] = p
            pids.append(p.player_id)
        team_player_ids[tid] = pids

    sorted_pids = sorted(unique_players.keys())
    pid_to_idx = {pid: idx for idx, pid in enumerate(sorted_pids)}

    game_ids = sorted({p.game_id for p in unique_players.values() if p.game_id})
    team_codes = sorted(
        {c for p in unique_players.values() for c in (p.team, p.opponent) if c}
    )
    game_to_idx = {g: i for i, g in enumerate(game_ids)}
    off_to_idx = {t: i for i, t in enumerate(team_codes)}

    compiled: List[Tuple[float, float, float, float, float, int, int, int, float, float, float, float]] = []
    for pid in sorted_pids:
        p = unique_players[pid]
        pos = p.normalized_position()
        rem_std = p.effective_rem_std()
        floor = p.effective_floor()
        g_idx = game_to_idx.get(p.game_id, -1)
        t_idx = off_to_idx.get(p.team, -1)
        o_idx = off_to_idx.get(p.opponent, -1)
        if correlated and rem_std > 1e-12:
            a, b, c = FACTOR_LOADINGS.get(pos, (0.15, 0.30, 0.0))
            if g_idx < 0:
                a = 0.0
            if t_idx < 0:
                b = 0.0
            if o_idx < 0:
                c = 0.0
            sq = a * a + b * b + c * c
            eps_w = math.sqrt(max(0.0, 1.0 - sq))
        else:
            a = b = c = 0.0
            eps_w = 1.0
        compiled.append((
            float(p.current_points),
            float(p.rem_mean),
            float(rem_std),
            float(floor),
            float(p.rem_fraction),
            g_idx,
            t_idx,
            o_idx,
            a,
            b,
            c,
            eps_w,
        ))

    team_roster_indices: List[List[int]] = [
        [pid_to_idx[pid] for pid in team_player_ids[tid]] for tid in team_ids
    ]

    mode_tag = "corr" if correlated else "indep"
    rng_factors = random.Random(_derive_seed(config.seed, f"factors|{mode_tag}"))
    rng_idio = random.Random(_derive_seed(config.seed, f"idio|{mode_tag}"))

    sampler = (
        sample_shifted_lognormal_from_z
        if config.distribution == "shifted_lognormal"
        else sample_shifted_gamma_from_z
    )

    n_sims = config.n_sims
    n_games = len(game_ids)
    n_off = len(team_codes)
    n_players = len(compiled)
    prec = config.score_precision

    rank_counts: List[List[float]] = [[0.0] * n_teams for _ in range(n_teams)]
    team_totals_all: List[List[float]] = [[] for _ in range(n_teams)]
    player_samples_all: Optional[List[List[float]]] = (
        [[] for _ in range(n_players)] if config.store_player_samples else None
    )

    std_norm = _std_normal
    player_scores = [0.0] * n_players

    for _ in range(n_sims):
        if correlated:
            z_games = [std_norm(rng_factors) for _ in range(n_games)]
            z_offs = [std_norm(rng_factors) for _ in range(n_off)]
        else:
            z_games = []
            z_offs = []

        for idx in range(n_players):
            cur, rem_mean, rem_std, floor, rem_frac, g_i, t_i, o_i, a, b, c, eps_w = compiled[idx]
            if rem_frac <= 0.0 or rem_std <= 1e-12:
                val = cur + (0.0 if rem_frac <= 0.0 else rem_mean)
            else:
                z_eps = std_norm(rng_idio)
                if correlated:
                    z = eps_w * z_eps
                    if a != 0.0:
                        z += a * z_games[g_i]
                    if b != 0.0:
                        z += b * z_offs[t_i]
                    if c != 0.0:
                        z += c * z_offs[o_i]
                else:
                    z = z_eps
                val = cur + sampler(rem_mean, rem_std, floor, z)
            player_scores[idx] = val
            if player_samples_all is not None:
                player_samples_all[idx].append(val)

        world_scores: List[Tuple[float, int]] = []
        for t_idx in range(n_teams):
            tot = math.fsum(player_scores[pi] for pi in team_roster_indices[t_idx])
            team_totals_all[t_idx].append(tot)
            world_scores.append((round(tot, prec), t_idx))

        world_scores.sort(key=lambda x: -x[0])
        i = 0
        while i < n_teams:
            j = i + 1
            score_i = world_scores[i][0]
            while j < n_teams and world_scores[j][0] == score_i:
                j += 1
            tie_size = j - i
            weight = 1.0 / tie_size
            for k in range(i, j):
                t_idx = world_scores[k][1]
                for r in range(i, j):
                    rank_counts[t_idx][r] += weight
            i = j

    summaries: Dict[str, TeamSimSummary] = {}
    cutoffs = sorted({k for k in config.top_k_cutoffs if 1 <= k <= n_teams})
    if n_teams >= 2 and (n_teams // 2) not in cutoffs:
        cutoffs = sorted(set(cutoffs) | {n_teams // 2})

    for t_idx, tid in enumerate(team_ids):
        pids = team_player_ids[tid]
        cur_pts = math.fsum(unique_players[pid].current_points for pid in pids)
        proj_mean = math.fsum(
            unique_players[pid].current_points
            + (0.0 if unique_players[pid].rem_fraction <= 0.0 else unique_players[pid].rem_mean)
            for pid in pids
        )
        samples = sorted(team_totals_all[t_idx])
        sim_mean = math.fsum(samples) / n_sims
        sim_var = (
            math.fsum((x - sim_mean) ** 2 for x in samples) / n_sims
            if n_sims > 1
            else 0.0
        )
        sim_std = math.sqrt(max(0.0, sim_var))
        sim_med = _quantile_sorted(samples, 0.50)
        p10 = _quantile_sorted(samples, 0.10)
        p90 = _quantile_sorted(samples, 0.90)

        rank_probs = {r + 1: rank_counts[t_idx][r] / n_sims for r in range(n_teams)}
        rank_se = {r: mc_se(p, n_sims) for r, p in rank_probs.items()}
        expected_rank = math.fsum(r * p for r, p in rank_probs.items())

        top_k_probs: Dict[int, float] = {}
        top_k_se: Dict[int, float] = {}
        for k in cutoffs:
            pk = min(1.0, max(0.0, math.fsum(rank_probs[r] for r in range(1, k + 1))))
            top_k_probs[k] = pk
            top_k_se[k] = mc_se(pk, n_sims)

        summaries[tid] = TeamSimSummary(
            team_id=tid,
            current_points=round(cur_pts, prec),
            projected_mean=round(proj_mean, prec),
            simulated_mean=round(sim_mean, prec),
            simulated_median=round(sim_med, prec),
            simulated_std=round(sim_std, prec),
            p10=round(p10, prec),
            p90=round(p90, prec),
            rank_probs=rank_probs,
            rank_se=rank_se,
            top_k_probs=top_k_probs,
            top_k_se=top_k_se,
            expected_rank=round(expected_rank, 4),
            samples=tuple(team_totals_all[t_idx]) if config.store_team_samples else None,
        )

    player_sample_map: Optional[Dict[str, Tuple[float, ...]]] = None
    if player_samples_all is not None:
        player_sample_map = {
            sorted_pids[i]: tuple(player_samples_all[i]) for i in range(n_players)
        }

    return SimulationResult(
        n_sims=n_sims,
        n_teams=n_teams,
        seed=config.seed,
        correlated=correlated,
        distribution=config.distribution,
        teams=summaries,
        independent_baseline=None,
        player_samples=player_sample_map,
    )


def simulate_league_week(
    rosters: Mapping[str, Sequence[SimPlayer]],
    config: Optional[SimulationConfig] = None,
) -> SimulationResult:
    """Simulate a full or in-progress league week for any N >= 1 franchises."""
    cfg = config or SimulationConfig()
    cfg.validate()
    primary = _run_simulation_core(rosters, cfg, correlated=cfg.correlated)
    if cfg.include_independent_baseline and cfg.correlated:
        baseline = _run_simulation_core(rosters, cfg, correlated=False)
        return SimulationResult(
            n_sims=primary.n_sims,
            n_teams=primary.n_teams,
            seed=primary.seed,
            correlated=primary.correlated,
            distribution=primary.distribution,
            teams=primary.teams,
            independent_baseline=baseline,
            player_samples=primary.player_samples,
        )
    return primary
