"""Zero-dependency self-contained HTML league performance dashboard generator.

Renders a single offline-openable HTML file interpreting a league's quantitative
performance:
  - League standings and Monte Carlo finish-rank distribution (10th-90th range
    bars + correlated factor-copula vs. independent probability delta)
  - Exact slot-mask DP optimal lineup vs. bench delta (with interactive team
    selector across every franchise in the league)
  - Walk-forward calibration and proper scoring-rule scorecard (MAE, RMSE,
    mean truncation bias, CRPS, Top-3 Brier, RPS)
  - Optional Sleeper public league standings, all-play expected wins, and luck
    delta when invoked with ``--sleeper-league <league_id>``

Uses Python standard library only. Output HTML has zero external CDN scripts,
stylesheets, or fonts so any manager can open it locally or share it directly.
"""
from __future__ import annotations

import html
import json
import math
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .adapters.sleeper_live import SleeperLeagueAnalysis, SleeperTeamStanding
from .adapters.synthetic import generate_synthetic_season, generate_synthetic_week
from .calibration import (
    PRESET_EMPIRICAL_BLEND_75_25,
    PRESET_MFL_QB_SHIFTED,
    PRESET_RAW_MFL,
    PRESET_SLEEPER_ONLY,
    CalibrationPipeline,
    get_preset,
    walk_forward_evaluate,
)
from .lineup_decision import DEFAULT_SLOT_RULES, DecisionPlayer, monday_opportunity_report, solve_fast
from .monte_carlo import SimPlayer, SimulationConfig, SimulationResult, simulate_league_week
from .scoring_rules import brier_score, crps_from_samples, ranked_probability_score


@dataclass(frozen=True)
class DashboardTeamRow:
    team_id: str
    team_name: str
    projected_mean: float
    simulated_mean: float
    p10: float
    p50: float
    p90: float
    first_place_prob: float
    first_place_se: float
    top3_prob: float
    top3_se: float
    top3_indep_prob: float
    copula_top3_delta: float
    expected_rank: float
    record: Optional[str] = None
    points_for: Optional[float] = None
    expected_wins: Optional[float] = None
    luck_delta: Optional[float] = None


@dataclass(frozen=True)
class DashboardLineupSlot:
    slot: str
    player_name: str
    position: str
    team: str
    projected_points: float
    score_status: str
    monday_eligible: bool = False


@dataclass(frozen=True)
class DashboardTeamLineup:
    team_id: str
    team_name: str
    optimal_total: float
    solve_ms: float
    starters: Tuple[DashboardLineupSlot, ...]
    bench: Tuple[DashboardLineupSlot, ...]
    monday_note: str = ""


@dataclass(frozen=True)
class DashboardData:
    league_name: str
    subtitle: str
    source_mode: str  # "synthetic" or "sleeper"
    season: str
    week: int
    n_teams: int
    n_sims: int
    distribution: str
    profile_name: str
    seed: int
    teams: Tuple[DashboardTeamRow, ...]
    lineups: Dict[str, DashboardTeamLineup]
    calibration_rows: Tuple[Dict[str, Any], ...] = ()
    simulator_rows: Tuple[Dict[str, Any], ...] = ()
    focus_team_id: str = ""


def _esc(val: Any) -> str:
    return html.escape(str(val), quote=True)


def _calibrate_week_rosters(week_data: Any, profile_name: str) -> Dict[str, List[DecisionPlayer]]:
    pipeline = CalibrationPipeline(get_preset(profile_name))
    out: Dict[str, List[DecisionPlayer]] = {}
    for fid, cal_rows in week_data.rosters_calibration.items():
        players: List[DecisionPlayer] = []
        for row in cal_rows:
            pred = pipeline.predict(row)
            meta = week_data.player_meta[row.player_id]
            players.append(
                DecisionPlayer(
                    player_id=row.player_id,
                    name=meta["name"],
                    position=pred.position,
                    team=meta["team"],
                    points=pred.calibrated_points,
                    score_status=("unscorable" if pred.calibrated_points is None else "complete"),
                    score_basis=f"calibrated:{pred.profile_name} ({pred.source_used})",
                    monday_eligible=bool(meta["monday_eligible"]),
                )
            )
        out[fid] = players
    return out


def _sim_result_to_team_rows(
    sim_res: SimulationResult,
    *,
    team_labels: Optional[Dict[str, str]] = None,
    sleeper_standings: Optional[Dict[str, SleeperTeamStanding]] = None,
) -> List[DashboardTeamRow]:
    assert sim_res.independent_baseline is not None
    rows: List[DashboardTeamRow] = []
    for tid, t in sim_res.teams.items():
        indep = sim_res.independent_baseline.teams[tid]
        top_k = min(3, sim_res.n_teams)
        p1 = t.rank_probs.get(1, t.top_k_probs.get(1, 0.0))
        p1_se = t.rank_se.get(1, t.top_k_se.get(1, 0.0))
        p_top = t.top_k_probs.get(top_k, p1)
        p_top_se = t.top_k_se.get(top_k, p1_se)
        p_ind = indep.top_k_probs.get(top_k, indep.rank_probs.get(1, 0.0))
        st = sleeper_standings.get(tid) if sleeper_standings else None
        rec = None
        if st is not None:
            rec = f"{st.wins}-{st.losses}" + (f"-{st.ties}" if st.ties else "")
        rows.append(
            DashboardTeamRow(
                team_id=tid,
                team_name=(team_labels.get(tid, tid) if team_labels else f"Franchise {tid}"),
                projected_mean=t.projected_mean,
                simulated_mean=t.simulated_mean,
                p10=t.p10,
                p50=t.simulated_median,
                p90=t.p90,
                first_place_prob=p1,
                first_place_se=p1_se,
                top3_prob=p_top,
                top3_se=p_top_se,
                top3_indep_prob=p_ind,
                copula_top3_delta=round(p_top - p_ind, 4),
                expected_rank=t.expected_rank,
                record=rec,
                points_for=(st.points_for if st is not None else None),
                expected_wins=(st.expected_wins if st is not None else None),
                luck_delta=(st.luck_delta if st is not None else None),
            )
        )
    rows.sort(key=lambda r: (-r.top3_prob, -r.projected_mean, r.team_id))
    return rows


def build_demo_dashboard_data(
    *,
    seed: int = 42,
    sims: int = 5000,
    profile_name: str = "sleeper_only",
    distribution: str = "shifted_lognormal",
    backtest_weeks: int = 8,
) -> DashboardData:
    """Build a complete offline 12-team dashboard dataset with zero network calls."""
    week_data = generate_synthetic_week(
        week=7, season=2026, n_franchises=12, seed=seed, live_in_progress=True
    )
    dec_rosters = _calibrate_week_rosters(week_data, profile_name)

    sim_rosters: Dict[str, List[SimPlayer]] = {}
    lineups: Dict[str, DashboardTeamLineup] = {}

    for fid, dec_players in sorted(dec_rosters.items()):
        t0 = time.perf_counter()
        solved = solve_fast(dec_players, DEFAULT_SLOT_RULES)
        solve_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if not solved["ok"]:
            continue
        opt = solved["optimal"]
        starter_ids = {p.player_id for p in opt.slots.values()}
        starters = tuple(
            DashboardLineupSlot(
                slot=slot_name,
                player_name=p.name,
                position=p.position,
                team=p.team or "FA",
                projected_points=round(float(p.points or 0.0), 2),
                score_status=p.score_status,
                monday_eligible=bool(p.monday_eligible),
            )
            for slot_name, p in opt.slots.items()
        )
        bench_players = sorted(
            [p for p in dec_players if p.player_id not in starter_ids],
            key=lambda p: -(p.points if p.points is not None else -999.0),
        )
        bench = tuple(
            DashboardLineupSlot(
                slot="BN",
                player_name=p.name,
                position=p.position,
                team=p.team or "FA",
                projected_points=round(float(p.points or 0.0), 2),
                score_status=p.score_status,
                monday_eligible=bool(p.monday_eligible),
            )
            for p in bench_players[:6]
        )
        mnf = monday_opportunity_report(dec_players, DEFAULT_SLOT_RULES)
        mnf_candidates = mnf.get("candidates") or []
        mnf_note = (
            f"Best Monday flex swap: {mnf_candidates[0]['player']} ({mnf_candidates[0]['marginal_cost']:+.2f} pts vs optimal)"
            if mnf_candidates
            else "Optimal lineup already locks highest-EV slots."
        )
        lineups[fid] = DashboardTeamLineup(
            team_id=fid,
            team_name=f"Franchise {fid}",
            optimal_total=round(float(opt.total), 2),
            solve_ms=solve_ms,
            starters=starters,
            bench=bench,
            monday_note=mnf_note,
        )

        roster_sim: List[SimPlayer] = []
        for p in opt.slots.values():
            meta = week_data.player_meta[p.player_id]
            rem_f = float(meta["rem_fraction"])
            act = week_data.actual_player_scores[p.player_id]
            banked = round(act * (1.0 - rem_f), 2) if rem_f < 1.0 else 0.0
            full_mu = float(p.points or 0.0)
            roster_sim.append(
                SimPlayer(
                    player_id=p.player_id,
                    position=p.position,
                    team=meta["team"],
                    opponent=meta["opponent"],
                    game_id=meta["game_id"],
                    current_points=banked,
                    rem_mean=round(full_mu * rem_f, 2),
                    full_base_mean=full_mu,
                    rem_fraction=rem_f,
                )
            )
        sim_rosters[fid] = roster_sim

    sim_res = simulate_league_week(
        sim_rosters,
        SimulationConfig(
            n_sims=sims,
            seed=seed,
            correlated=True,
            distribution=distribution,
            include_independent_baseline=True,
            store_team_samples=True,
        ),
    )

    team_rows = _sim_result_to_team_rows(sim_res)
    focus_id = team_rows[0].team_id if team_rows else "F01"

    # Walk-forward calibration scorecard across synthetic season
    season = generate_synthetic_season(
        n_weeks=max(4, backtest_weeks),
        season=2026,
        n_franchises=12,
        seed=seed,
    )
    records_by_week: Dict[int, List[Any]] = {}
    for w, wdata in season.weeks.items():
        wrecs: List[Any] = []
        for cal_tuple in wdata.rosters_calibration.values():
            wrecs.extend(cal_tuple)
        records_by_week[w] = wrecs

    cal_rows: List[Dict[str, Any]] = []
    for label, preset in (
        ("Raw Platform Feed", PRESET_RAW_MFL),
        ("Platform + QB Bias Shift", PRESET_MFL_QB_SHIFTED),
        ("75/25 Multi-Source Blend", PRESET_EMPIRICAL_BLEND_75_25),
        ("Rescored Component Feed", PRESET_SLEEPER_ONLY),
    ):
        ev = walk_forward_evaluate(records_by_week, preset, min_train_weeks=2)
        by_pos = ev.get("by_position") or {}
        cal_rows.append(
            {
                "model": label,
                "n_scored": int(ev["n_scored"]),
                "mae": round(float(ev["mae"]), 3),
                "rmse": round(float(ev["rmse"]), 3),
                "bias": round(float(ev["bias"]), 3),
                "qb_mae": round(float((by_pos.get("QB") or {}).get("mae") or 0.0), 3),
                "k_mae": round(float((by_pos.get("K") or {}).get("mae") or 0.0), 3),
                "def_mae": round(float((by_pos.get("DEF") or {}).get("mae") or 0.0), 3),
            }
        )

    # Proper scoring rules comparison on the active week
    actual_totals = {
        fid: round(
            math.fsum(week_data.actual_player_scores[p.player_id] for p in roster),
            2,
        )
        for fid, roster in sim_rosters.items()
    }
    actual_order = sorted(actual_totals.keys(), key=lambda f: -actual_totals[f])
    actual_rank = {fid: idx + 1 for idx, fid in enumerate(actual_order)}
    assert sim_res.independent_baseline is not None
    sim_rows: List[Dict[str, Any]] = []
    for label, res_obj in (
        ("Correlated Factor-Copula", sim_res),
        ("Independent Baseline", sim_res.independent_baseline),
    ):
        crps_v = math.fsum(
            crps_from_samples(res_obj.teams[f].samples or (), actual_totals[f])
            for f in res_obj.teams
        ) / res_obj.n_teams
        brier_v = brier_score(
            [res_obj.teams[f].top_k_probs[3] for f in res_obj.teams],
            [1.0 if actual_rank[f] <= 3 else 0.0 for f in res_obj.teams],
        )
        rps_v = math.fsum(
            ranked_probability_score(res_obj.teams[f].rank_probs, actual_rank[f])
            for f in res_obj.teams
        ) / res_obj.n_teams
        bias_v = math.fsum(
            res_obj.teams[f].simulated_mean - res_obj.teams[f].projected_mean
            for f in res_obj.teams
        ) / res_obj.n_teams
        sim_rows.append(
            {
                "simulator": label,
                "mean_bias": round(bias_v, 3),
                "crps": round(crps_v, 4),
                "top3_brier": round(brier_v, 4),
                "rps": round(rps_v, 4),
            }
        )

    return DashboardData(
        league_name="Gridiron Quant 12-Team Reference League",
        subtitle="Offline deterministic DP solve, correlated factor-copula Monte Carlo, and walk-forward calibration ledger",
        source_mode="synthetic",
        season="2026",
        week=7,
        n_teams=len(team_rows),
        n_sims=sims,
        distribution=distribution,
        profile_name=profile_name,
        seed=seed,
        teams=tuple(team_rows),
        lineups=lineups,
        calibration_rows=tuple(cal_rows),
        simulator_rows=tuple(sim_rows),
        focus_team_id=focus_id,
    )


def build_sleeper_dashboard_data(
    analysis: SleeperLeagueAnalysis,
    *,
    seed: int = 42,
    sims: int = 5000,
    distribution: str = "shifted_lognormal",
) -> DashboardData:
    """Turn a parsed public Sleeper league into a DashboardData snapshot."""
    sim_res = simulate_league_week(
        analysis.sim_rosters,
        SimulationConfig(
            n_sims=sims,
            seed=seed,
            correlated=True,
            distribution=distribution,
            include_independent_baseline=True,
            store_team_samples=False,
        ),
    )
    standings_map = {s.roster_id: s for s in analysis.standings}
    team_rows = _sim_result_to_team_rows(
        sim_res,
        team_labels=analysis.team_labels,
        sleeper_standings=standings_map,
    )

    lineups: Dict[str, DashboardTeamLineup] = {}
    for fid, sim_players in analysis.sim_rosters.items():
        starters = tuple(
            DashboardLineupSlot(
                slot=p.position,
                player_name=f"Slot {idx} ({p.position} projection share)",
                position=p.position,
                team=p.team or "FA",
                projected_points=round(p.full_base_mean, 2),
                score_status="complete",
                monday_eligible=False,
            )
            for idx, p in enumerate(sim_players, 1)
        )
        st = standings_map.get(fid)
        note = (
            f"Season scoring pace: {st.avg_points:.2f} pts/wk | All-play expected wins: {st.expected_wins:.2f} ({st.luck_delta:+.2f} luck delta)."
            if st is not None
            else ""
        )
        lineups[fid] = DashboardTeamLineup(
            team_id=fid,
            team_name=analysis.team_labels.get(fid, fid),
            optimal_total=round(math.fsum(p.full_base_mean for p in sim_players), 2),
            solve_ms=0.0,
            starters=starters,
            bench=(),
            monday_note=note,
        )

    return DashboardData(
        league_name=analysis.league_name,
        subtitle=f"Live Sleeper Public League ({analysis.scoring_label}) | Factor-Copula Finish Probabilities & All-Play Luck Ledger",
        source_mode="sleeper",
        season=analysis.season,
        week=analysis.week,
        n_teams=analysis.n_teams,
        n_sims=sims,
        distribution=distribution,
        profile_name="sleeper_public_league",
        seed=seed,
        teams=tuple(team_rows),
        lineups=lineups,
        calibration_rows=(),
        simulator_rows=(),
        focus_team_id=(team_rows[0].team_id if team_rows else ""),
    )


def _render_range_svg(teams: Sequence[DashboardTeamRow]) -> str:
    """Render a crisp inline SVG showing P10-P90 simulated score ranges per team."""
    if not teams:
        return ""
    lo = min(t.p10 for t in teams) - 8.0
    hi = max(t.p90 for t in teams) + 8.0
    span = max(1.0, hi - lo)
    row_h = 34
    pad_l = 165
    pad_r = 70
    pad_t = 28
    pad_b = 26
    w = 760
    plot_w = w - pad_l - pad_r
    h = pad_t + pad_b + row_h * len(teams)

    def x_pos(val: float) -> float:
        return pad_l + ((val - lo) / span) * plot_w

    lines: List[str] = [
        f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" aria-label="Simulated 10th to 90th percentile score intervals by team" style="display:block;font-family:ui-monospace,SFMono-Regular,Menlo,monospace;">'
    ]
    # Vertical grid ticks
    step = 20
    first_tick = int(math.ceil(lo / step) * step)
    for tick in range(first_tick, int(hi) + 1, step):
        tx = x_pos(float(tick))
        lines.append(f'<line x1="{tx:.1f}" y1="{pad_t - 6}" x2="{tx:.1f}" y2="{h - pad_b}" stroke="#E3DED4" stroke-width="1"/>')
        lines.append(f'<text x="{tx:.1f}" y="{pad_t - 11}" text-anchor="middle" font-size="10" fill="#64707D">{tick}</text>')

    for idx, t in enumerate(teams):
        cy = pad_t + idx * row_h + row_h / 2
        x10 = x_pos(t.p10)
        x50 = x_pos(t.p50)
        x90 = x_pos(t.p90)
        xmu = x_pos(t.simulated_mean)
        bar_color = "#0D6E4F" if idx < 3 else "#3B5B78"
        label = _esc(t.team_name[:20])
        if idx % 2 == 1:
            lines.append(f'<rect x="0" y="{pad_t + idx * row_h}" width="{w}" height="{row_h}" fill="#F5F2EB"/>')
        lines.append(f'<text x="{pad_l - 12}" y="{cy + 4:.1f}" text-anchor="end" font-size="11.5" font-weight="600" fill="#17202A">{label}</text>')
        lines.append(f'<line x1="{x10:.1f}" y1="{cy:.1f}" x2="{x90:.1f}" y2="{cy:.1f}" stroke="{bar_color}" stroke-width="4" stroke-linecap="round" opacity="0.32"/>')
        lines.append(f'<circle cx="{x10:.1f}" cy="{cy:.1f}" r="3" fill="{bar_color}" opacity="0.65"/>')
        lines.append(f'<circle cx="{x90:.1f}" cy="{cy:.1f}" r="3" fill="{bar_color}" opacity="0.65"/>')
        lines.append(f'<circle cx="{xmu:.1f}" cy="{cy:.1f}" r="5.5" fill="{bar_color}"/>')
        lines.append(f'<line x1="{x50:.1f}" y1="{cy - 6:.1f}" x2="{x50:.1f}" y2="{cy + 6:.1f}" stroke="#11161D" stroke-width="1.5"/>')
        lines.append(f'<text x="{w - 8}" y="{cy + 4:.1f}" text-anchor="end" font-size="11" font-weight="700" fill="#17202A">{t.simulated_mean:.1f}</text>')

    lines.append(f'<text x="{pad_l}" y="{h - 6}" font-size="10" fill="#64707D">Dot = simulated mean | Vertical tick = median (P50) | Bar = P10 to P90 range</text>')
    lines.append("</svg>")
    return "\n".join(lines)


def render_dashboard_html(data: DashboardData) -> str:
    """Render a standalone, zero-dependency HTML league dashboard."""
    has_records = any(t.record is not None for t in data.teams)
    leader = data.teams[0] if data.teams else None
    focus_lineup = data.lineups.get(data.focus_team_id) or (
        next(iter(data.lineups.values())) if data.lineups else None
    )

    # KPI values
    kpi_leader_name = leader.team_name if leader else "N/A"
    kpi_leader_pts = f"{leader.simulated_mean:.1f}" if leader else "0.0"
    kpi_top1 = f"{leader.first_place_prob * 100:.1f}%" if leader else "0.0%"
    kpi_top1_se = f"+/- {leader.first_place_se * 100:.1f}%" if leader else ""
    kpi_top3 = f"{leader.top3_prob * 100:.1f}%" if leader else "0.0%"
    kpi_copula_shift = f"{leader.copula_top3_delta * 100:+.1f} pts vs independent" if leader else ""

    if data.calibration_rows:
        raw_mae = data.calibration_rows[0]["mae"]
        best_mae = min(r["mae"] for r in data.calibration_rows)
        mae_gain = raw_mae - best_mae
        kpi4_label = "Calibration MAE Gain"
        kpi4_val = f"-{mae_gain:.3f} pts"
        kpi4_sub = f"Raw {raw_mae:.3f} to rescored {best_mae:.3f}"
    elif has_records:
        unluckiest = min(data.teams, key=lambda t: t.luck_delta if t.luck_delta is not None else 0.0)
        kpi4_label = "Toughest Schedule Luck"
        kpi4_val = f"{(unluckiest.luck_delta or 0.0):+.2f} W"
        kpi4_sub = f"{unluckiest.team_name[:22]} ({unluckiest.record})"
    else:
        kpi4_label = "Simulation Worlds"
        kpi4_val = f"{data.n_sims:,}"
        kpi4_sub = f"{data.distribution.replace('_', ' ')} copula"

    # Build standings table rows
    team_rows_html: List[str] = []
    for rank_idx, t in enumerate(data.teams, 1):
        delta_pct = t.copula_top3_delta * 100.0
        delta_cls = "pos" if delta_pct > 0.05 else ("neg" if delta_pct < -0.05 else "flat")
        rec_cells = ""
        if has_records:
            ld = t.luck_delta if t.luck_delta is not None else 0.0
            luck_cls = "pos" if ld > 0.25 else ("neg" if ld < -0.25 else "flat")
            rec_cells = (
                f'<td class="num">{_esc(t.record or "-")}</td>'
                f'<td class="num">{t.expected_wins:.2f}</td>'
                f'<td class="num {luck_cls}">{ld:+.2f}</td>'
            )
        team_rows_html.append(
            f"""<tr data-team-id="{_esc(t.team_id)}">
              <td class="rank">{rank_idx}</td>
              <td class="team-cell"><strong>{_esc(t.team_name)}</strong></td>
              {rec_cells}
              <td class="num">{t.projected_mean:.1f}</td>
              <td class="num">{t.p10:.1f}-{t.p90:.1f}</td>
              <td class="num"><strong>{t.first_place_prob * 100:.1f}%</strong></td>
              <td class="num"><strong>{t.top3_prob * 100:.1f}%</strong></td>
              <td class="num {delta_cls}">{delta_pct:+.1f}%</td>
              <td class="num">{t.expected_rank:.2f}</td>
            </tr>"""
        )

    # Serialize lineups for interactive focus-team dropdown in browser
    lineups_json = json.dumps(
        {
            tid: {
                "team_name": lu.team_name,
                "optimal_total": lu.optimal_total,
                "solve_ms": lu.solve_ms,
                "monday_note": lu.monday_note,
                "starters": [
                    {
                        "slot": s.slot,
                        "player_name": s.player_name,
                        "position": s.position,
                        "team": s.team,
                        "projected_points": s.projected_points,
                        "score_status": s.score_status,
                        "monday_eligible": s.monday_eligible,
                    }
                    for s in lu.starters
                ],
                "bench": [
                    {
                        "slot": s.slot,
                        "player_name": s.player_name,
                        "position": s.position,
                        "team": s.team,
                        "projected_points": s.projected_points,
                        "score_status": s.score_status,
                    }
                    for s in lu.bench
                ],
            }
            for tid, lu in data.lineups.items()
        }
    ).replace("</", "<\\/")

    team_options = "\n".join(
        f'<option value="{_esc(t.team_id)}"{" selected" if t.team_id == (focus_lineup.team_id if focus_lineup else "") else ""}>{_esc(t.team_name)} ({t.simulated_mean:.1f} proj)</option>'
        for t in data.teams
        if t.team_id in data.lineups
    )

    starter_rows_html = ""
    bench_rows_html = ""
    if focus_lineup:
        starter_rows_html = "\n".join(
            f"""<tr>
              <td><span class="slot-tag">{_esc(s.slot)}</span></td>
              <td><strong>{_esc(s.player_name)}</strong>{' <span class="mnf-tag">MNF</span>' if s.monday_eligible else ''}</td>
              <td>{_esc(s.position)}</td>
              <td>{_esc(s.team)}</td>
              <td class="num"><strong>{s.projected_points:.2f}</strong></td>
            </tr>"""
            for s in focus_lineup.starters
        )
        bench_rows_html = "\n".join(
            f"""<tr>
              <td><span class="slot-tag bench">BN</span></td>
              <td>{_esc(s.player_name)}</td>
              <td>{_esc(s.position)}</td>
              <td>{_esc(s.team)}</td>
              <td class="num">{s.projected_points:.2f}</td>
            </tr>"""
            for s in focus_lineup.bench
        )

    calibration_section = ""
    if data.calibration_rows:
        cal_tr = "\n".join(
            f"""<tr>
              <td><strong>{_esc(r['model'])}</strong></td>
              <td class="num">{r['n_scored']:,}</td>
              <td class="num"><strong>{r['mae']:.3f}</strong></td>
              <td class="num">{r['rmse']:.3f}</td>
              <td class="num">{r['bias']:+.3f}</td>
              <td class="num">{r['qb_mae']:.3f}</td>
              <td class="num">{r['k_mae']:.3f}</td>
              <td class="num">{r['def_mae']:.3f}</td>
            </tr>"""
            for r in data.calibration_rows
        )
        sim_tr = "\n".join(
            f"""<tr>
              <td><strong>{_esc(r['simulator'])}</strong></td>
              <td class="num">{r['mean_bias']:+.3f}</td>
              <td class="num"><strong>{r['crps']:.4f}</strong></td>
              <td class="num">{r['top3_brier']:.4f}</td>
              <td class="num">{r['rps']:.4f}</td>
            </tr>"""
            for r in data.simulator_rows
        )
        calibration_section = f"""
        <section class="panel">
          <div class="panel-head">
            <h2>Walk-Forward Calibration &amp; Proper Scoring Rules</h2>
            <span class="meta-note">Expanding-window fit on weeks &lt; t (zero look-ahead leakage)</span>
          </div>
          <div class="split-grid">
            <div class="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Calibration Model</th>
                    <th class="num">N</th>
                    <th class="num">MAE</th>
                    <th class="num">RMSE</th>
                    <th class="num">Bias</th>
                    <th class="num">QB</th>
                    <th class="num">K</th>
                    <th class="num">DEF</th>
                  </tr>
                </thead>
                <tbody>{cal_tr}</tbody>
              </table>
            </div>
            <div class="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Probabilistic Simulator</th>
                    <th class="num">Mean Bias</th>
                    <th class="num">CRPS</th>
                    <th class="num">Top-3 Brier</th>
                    <th class="num">RPS</th>
                  </tr>
                </thead>
                <tbody>{sim_tr}</tbody>
              </table>
            </div>
          </div>
        </section>"""

    record_headers = (
        '<th class="num">Record</th><th class="num">All-Play W</th><th class="num">Luck</th>'
        if has_records
        else ""
    )
    svg_chart = _render_range_svg(data.teams)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>{_esc(data.league_name)} | Gridiron Quant League Dashboard</title>
<style>
  :root {{
    --paper: #FAF8F4;
    --surface: #FFFFFF;
    --surface-alt: #F4F1EA;
    --ink: #141A21;
    --muted: #5A6572;
    --rule: #E2DDD3;
    --accent: #0D6E4F;
    --accent-soft: #E6F3EE;
    --slate: #2D4E6E;
    --crimson: #B4382A;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    background: var(--paper);
    color: var(--ink);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    line-height: 1.48;
  }}
  .wrap {{
    max-width: 1220px;
    margin: 0 auto;
    padding: 28px 24px 48px;
  }}
  header {{
    border-bottom: 2px solid var(--ink);
    padding-bottom: 18px;
    margin-bottom: 22px;
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: flex-end;
    gap: 16px;
  }}
  .brand {{
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 12px;
    font-weight: 700;
    color: var(--accent);
    margin-bottom: 6px;
  }}
  h1 {{
    margin: 0;
    font-size: 28px;
    line-height: 1.15;
    letter-spacing: -0.02em;
  }}
  .subtitle {{
    margin: 6px 0 0;
    font-size: 14px;
    color: var(--muted);
  }}
  .meta-bar {{
    display: flex;
    flex-wrap: wrap;
    gap: 16px;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 12px;
    color: var(--muted);
  }}
  .meta-bar strong {{ color: var(--ink); }}
  .kpi-grid {{
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 14px;
    margin-bottom: 22px;
  }}
  .kpi {{
    background: var(--surface);
    border: 1px solid var(--rule);
    border-radius: 6px;
    padding: 16px 18px;
  }}
  .kpi-label {{
    font-size: 12px;
    font-weight: 600;
    color: var(--muted);
    margin-bottom: 6px;
  }}
  .kpi-value {{
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 26px;
    font-weight: 700;
    color: var(--ink);
    line-height: 1.1;
  }}
  .kpi-sub {{
    margin-top: 6px;
    font-size: 12px;
    color: var(--muted);
  }}
  .panel {{
    background: var(--surface);
    border: 1px solid var(--rule);
    border-radius: 6px;
    padding: 20px 22px;
    margin-bottom: 20px;
  }}
  .panel-head {{
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: baseline;
    gap: 12px;
    margin-bottom: 14px;
    padding-bottom: 10px;
    border-bottom: 1px solid var(--rule);
  }}
  h2 {{
    margin: 0;
    font-size: 17px;
    font-weight: 700;
    letter-spacing: -0.01em;
  }}
  .meta-note {{
    font-size: 12px;
    color: var(--muted);
  }}
  .two-col {{
    display: grid;
    grid-template-columns: 0.94fr 1.06fr;
    gap: 18px;
    align-items: start;
  }}
  .split-grid {{
    display: grid;
    grid-template-columns: 1.05fr 0.95fr;
    gap: 18px;
    align-items: start;
  }}
  .table-wrap {{
    overflow-x: auto;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 12.5px;
  }}
  th, td {{
    padding: 7px 7px;
    border-bottom: 1px solid var(--rule);
    text-align: left;
    white-space: nowrap;
  }}
  th {{
    font-size: 11.5px;
    font-weight: 700;
    color: var(--muted);
    background: var(--surface-alt);
  }}
  td.num, th.num {{
    text-align: right;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  }}
  td.rank {{
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    color: var(--muted);
    width: 28px;
  }}
  .pos {{ color: var(--accent); font-weight: 600; }}
  .neg {{ color: var(--crimson); font-weight: 600; }}
  .flat {{ color: var(--muted); }}
  .slot-tag {{
    display: inline-block;
    min-width: 44px;
    text-align: center;
    padding: 2px 6px;
    border-radius: 4px;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 11px;
    font-weight: 700;
    background: var(--accent-soft);
    color: var(--accent);
  }}
  .slot-tag.bench {{
    background: var(--surface-alt);
    color: var(--muted);
  }}
  .mnf-tag {{
    display: inline-block;
    margin-left: 6px;
    padding: 1px 5px;
    border-radius: 3px;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 10px;
    font-weight: 700;
    background: #E8EFF6;
    color: var(--slate);
  }}
  .controls {{
    display: flex;
    align-items: center;
    gap: 10px;
  }}
  select {{
    font-family: inherit;
    font-size: 13px;
    padding: 5px 10px;
    border-radius: 5px;
    border: 1px solid #C9C3B8;
    background: var(--surface);
    color: var(--ink);
  }}
  .lineup-note {{
    margin-top: 12px;
    padding: 10px 12px;
    background: var(--surface-alt);
    border-radius: 5px;
    font-size: 12.5px;
    color: var(--muted);
  }}
  footer {{
    margin-top: 24px;
    padding-top: 14px;
    border-top: 1px solid var(--rule);
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    gap: 10px;
    font-size: 12px;
    color: var(--muted);
  }}
  @media (max-width: 960px) {{
    .kpi-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
    .two-col, .split-grid {{ grid-template-columns: 1fr; }}
  }}
</style>
</head>
<body>
  <div class="wrap">
    <header>
      <div>
        <div class="brand">Gridiron Quant | League Analytics Report</div>
        <h1>{_esc(data.league_name)}</h1>
        <p class="subtitle">{_esc(data.subtitle)}</p>
      </div>
      <div class="meta-bar">
        <span>Season <strong>{_esc(data.season)}</strong></span>
        <span>Week <strong>{data.week}</strong></span>
        <span>Teams <strong>{data.n_teams}</strong></span>
        <span>Worlds <strong>{data.n_sims:,}</strong></span>
        <span>Seed <strong>{data.seed}</strong></span>
      </div>
    </header>

    <section class="kpi-grid" aria-label="League Headline Metrics">
      <div class="kpi">
        <div class="kpi-label">Projected Weekly Leader</div>
        <div class="kpi-value">{kpi_leader_pts} pts</div>
        <div class="kpi-sub">{_esc(kpi_leader_name)}</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">#1 Finish Probability</div>
        <div class="kpi-value">{kpi_top1}</div>
        <div class="kpi-sub">Monte Carlo SE {kpi_top1_se}</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Top-3 Finish Odds</div>
        <div class="kpi-value">{kpi_top3}</div>
        <div class="kpi-sub">{_esc(kpi_copula_shift)}</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">{_esc(kpi4_label)}</div>
        <div class="kpi-value">{_esc(kpi4_val)}</div>
        <div class="kpi-sub">{_esc(kpi4_sub)}</div>
      </div>
    </section>

    <section class="panel">
      <div class="panel-head">
        <h2>League Finish Probabilities &amp; Score Intervals</h2>
        <span class="meta-note">Correlated factor-copula ({_esc(data.distribution)}) vs. independent baseline</span>
      </div>
      <div class="two-col">
        <div>
          {svg_chart}
        </div>
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th>#</th>
                <th>Team</th>
                {record_headers}
                <th class="num">Proj</th>
                <th class="num">P10-P90</th>
                <th class="num">#1</th>
                <th class="num">Top-3</th>
                <th class="num">Copula</th>
                <th class="num">E[Rank]</th>
              </tr>
            </thead>
            <tbody>
              {''.join(team_rows_html)}
            </tbody>
          </table>
        </div>
      </div>
    </section>

    <section class="panel">
      <div class="panel-head">
        <h2>Exact Slot-Mask DP Optimal Lineup</h2>
        <div class="controls">
          <label for="team-select" class="meta-note">Focus team:</label>
          <select id="team-select">{team_options}</select>
        </div>
      </div>
      <div class="split-grid">
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Slot</th>
                <th>Starter</th>
                <th>Pos</th>
                <th>Team</th>
                <th class="num">Proj Pts</th>
              </tr>
            </thead>
            <tbody id="starters-body">
              {starter_rows_html}
            </tbody>
          </table>
        </div>
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Role</th>
                <th>Bench Player</th>
                <th>Pos</th>
                <th>Team</th>
                <th class="num">Proj Pts</th>
              </tr>
            </thead>
            <tbody id="bench-body">
              {bench_rows_html}
            </tbody>
          </table>
          <div id="lineup-note" class="lineup-note">
            Optimal Total: <strong>{focus_lineup.optimal_total if focus_lineup else 0.0:.2f} pts</strong>
            {' | DP solve: ' + f'{focus_lineup.solve_ms:.2f} ms' if focus_lineup and focus_lineup.solve_ms > 0 else ''}
            {' | ' + _esc(focus_lineup.monday_note) if focus_lineup and focus_lineup.monday_note else ''}
          </div>
        </div>
      </div>
    </section>

    {calibration_section}

    <footer>
      <span>Generated offline by Gridiron Quant</span>
      <span>Zero external dependencies | Pure Python standard library</span>
    </footer>
  </div>

<script>
(function() {{
  var LINEUPS = {lineups_json};
  var sel = document.getElementById("team-select");
  var startersBody = document.getElementById("starters-body");
  var benchBody = document.getElementById("bench-body");
  var noteEl = document.getElementById("lineup-note");
  if (!sel || !startersBody || !benchBody) return;

  function esc(s) {{
    return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
  }}

  sel.addEventListener("change", function() {{
    var lu = LINEUPS[sel.value];
    if (!lu) return;
    startersBody.innerHTML = lu.starters.map(function(s) {{
      var mnf = s.monday_eligible ? ' <span class="mnf-tag">MNF</span>' : '';
      return '<tr><td><span class="slot-tag">' + esc(s.slot) + '</span></td><td><strong>' + esc(s.player_name) + '</strong>' + mnf + '</td><td>' + esc(s.position) + '</td><td>' + esc(s.team) + '</td><td class="num"><strong>' + Number(s.projected_points).toFixed(2) + '</strong></td></tr>';
    }}).join("");
    benchBody.innerHTML = lu.bench.length
      ? lu.bench.map(function(s) {{
          return '<tr><td><span class="slot-tag bench">BN</span></td><td>' + esc(s.player_name) + '</td><td>' + esc(s.position) + '</td><td>' + esc(s.team) + '</td><td class="num">' + Number(s.projected_points).toFixed(2) + '</td></tr>';
        }}).join("")
      : '<tr><td colspan="5" class="flat">Bench breakdown available in full roster solve mode.</td></tr>';
    if (noteEl) {{
      var msPart = lu.solve_ms > 0 ? ' | DP solve: ' + Number(lu.solve_ms).toFixed(2) + ' ms' : '';
      var extra = lu.monday_note ? ' | ' + esc(lu.monday_note) : '';
      noteEl.innerHTML = 'Optimal Total: <strong>' + Number(lu.optimal_total).toFixed(2) + ' pts</strong>' + msPart + extra;
    }}
  }});
}})();
</script>
</body>
</html>
"""
