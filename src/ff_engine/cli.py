"""Command-line interface for Fantasy Football Engine (100% offline capable).

Subcommands:
  - ``demo``: End-to-end offline demonstration (calibration + slot-mask DP solve
    + correlated vs independent Monte Carlo rank simulation + scoring rules).
  - ``solve``: Solve optimal lineup from a JSON fixture or synthetic roster.
  - ``simulate``: Run league-week Monte Carlo rank simulation.
  - ``backtest``: Multi-week expanding-window walk-forward calibration and
    probabilistic scoring-rule benchmark on a seeded synthetic season.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from .adapters.espn_live import fetch_espn_league
from .adapters.sleeper_live import fetch_sleeper_league
from .adapters.synthetic import generate_synthetic_season, generate_synthetic_week
from .dashboard import (
    build_demo_dashboard_data,
    build_espn_dashboard_data,
    build_sleeper_dashboard_data,
    render_dashboard_html,
)
from .snapshot_audit import (
    audit_fair_snapshots,
    fit_coverage_volatilities,
)
from .calibration import (
    PRESET_EMPIRICAL_BLEND_75_25,
    PRESET_MFL_QB_SHIFTED,
    PRESET_RAW_MFL,
    PRESET_SLEEPER_ONLY,
    CalibrationInput,
    CalibrationPipeline,
    fit_empirical_profile,
    get_preset,
    walk_forward_evaluate,
)
from .lineup_decision import (
    DEFAULT_SLOT_RULES,
    DecisionPlayer,
    monday_opportunity_report,
    solve_fast,
)
from .monte_carlo import (
    SimPlayer,
    SimulationConfig,
    simulate_league_week,
)
from .scoring_rules import (
    brier_score,
    crps_from_samples,
    ranked_probability_score,
)


def _calibrate_week_to_decision_players(
    week_data: Any,
    profile_name: str,
) -> Dict[str, List[DecisionPlayer]]:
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


def _build_optimal_sim_rosters(
    week_data: Any,
    decision_rosters: Dict[str, List[DecisionPlayer]],
    rules: Dict[str, Any],
) -> Dict[str, List[SimPlayer]]:
    sim_rosters: Dict[str, List[SimPlayer]] = {}
    for fid, dec_players in decision_rosters.items():
        solved = solve_fast(dec_players, rules)
        if not solved["ok"]:
            continue
        starters = solved["optimal"].slots.values()
        sim_players: List[SimPlayer] = []
        for p in starters:
            meta = week_data.player_meta[p.player_id]
            rem_f = float(meta["rem_fraction"])
            act = week_data.actual_player_scores[p.player_id]
            banked = round(act * (1.0 - rem_f), 2) if rem_f < 1.0 else 0.0
            full_mu = float(p.points or 0.0)
            sim_players.append(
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
        sim_rosters[fid] = sim_players
    return sim_rosters


def _zero_clamped_gaussian_crps_and_ranks(
    sim_rosters: Dict[str, List[SimPlayer]],
    actual_team_totals: Dict[str, float],
    *,
    n_sims: int,
    seed: int,
) -> Dict[str, float]:
    """Legacy baseline: independent zero-clamped Gaussians max(0, gauss(rem, std))."""
    rng = random.Random(seed)
    team_ids = sorted(sim_rosters.keys())
    n_teams = len(team_ids)
    totals: Dict[str, List[float]] = {tid: [] for tid in team_ids}
    rank_counts: Dict[str, List[float]] = {tid: [0.0] * n_teams for tid in team_ids}

    for _ in range(n_sims):
        world = []
        for tid in team_ids:
            s = 0.0
            for p in sim_rosters[tid]:
                std = p.effective_rem_std()
                draw = max(0.0, rng.gauss(p.rem_mean, std)) if std > 0 else p.rem_mean
                s += p.current_points + draw
            totals[tid].append(s)
            world.append((round(s, 2), tid))
        world.sort(key=lambda x: -x[0])
        i = 0
        while i < n_teams:
            j = i + 1
            while j < n_teams and world[j][0] == world[i][0]:
                j += 1
            w = 1.0 / (j - i)
            for k in range(i, j):
                for r in range(i, j):
                    rank_counts[world[k][1]][r] += w
            i = j

    actual_order = sorted(team_ids, key=lambda t: -actual_team_totals[t])
    actual_rank = {tid: idx + 1 for idx, tid in enumerate(actual_order)}

    crps_vals = [crps_from_samples(totals[tid], actual_team_totals[tid]) for tid in team_ids]
    top3_probs = [sum(rank_counts[tid][:3]) / n_sims for tid in team_ids]
    top3_outs = [1.0 if actual_rank[tid] <= 3 else 0.0 for tid in team_ids]
    rps_vals = [
        ranked_probability_score([c / n_sims for c in rank_counts[tid]], actual_rank[tid])
        for tid in team_ids
    ]
    mean_bias = math.fsum(
        (math.fsum(totals[tid]) / n_sims) - math.fsum(p.current_points + p.rem_mean for p in sim_rosters[tid])
        for tid in team_ids
    ) / n_teams
    return {
        "mean_truncation_bias": round(mean_bias, 3),
        "crps": round(math.fsum(crps_vals) / len(crps_vals), 4),
        "top3_brier": round(brier_score(top3_probs, top3_outs), 4),
        "rps": round(math.fsum(rps_vals) / len(rps_vals), 4),
    }


def cmd_demo(args: argparse.Namespace) -> int:
    t0 = time.perf_counter()
    week_data = generate_synthetic_week(
        week=7, season=2026, n_franchises=12, seed=args.seed, live_in_progress=True
    )
    dec_rosters = _calibrate_week_to_decision_players(week_data, args.profile)

    # 1. Exact slot-mask DP solve + Monday marginal report for focus team F01
    focus_fid = "F01"
    t_solve = time.perf_counter()
    solved = solve_fast(dec_rosters[focus_fid], DEFAULT_SLOT_RULES)
    solve_ms = (time.perf_counter() - t_solve) * 1000.0
    mnf_report = monday_opportunity_report(dec_rosters[focus_fid], DEFAULT_SLOT_RULES)

    # 2. League-wide correlated vs independent Monte Carlo simulation
    sim_rosters = _build_optimal_sim_rosters(week_data, dec_rosters, DEFAULT_SLOT_RULES)
    sim_res = simulate_league_week(
        sim_rosters,
        SimulationConfig(
            n_sims=args.sims,
            seed=args.seed,
            correlated=True,
            distribution=args.distribution,
            include_independent_baseline=True,
            store_team_samples=True,
        ),
    )
    assert sim_res.independent_baseline is not None

    # Score against synthetic realized outcomes
    actual_totals = {
        fid: round(math.fsum(week_data.actual_player_scores[p.player_id] for p in plist), 2)
        for fid, plist in sim_rosters.items()
    }
    actual_order = sorted(actual_totals.keys(), key=lambda f: -actual_totals[f])
    actual_rank = {fid: idx + 1 for idx, fid in enumerate(actual_order)}

    corr_crps = math.fsum(
        crps_from_samples(sim_res.teams[f].samples or (), actual_totals[f])
        for f in sim_res.teams
    ) / sim_res.n_teams
    ind_crps = math.fsum(
        crps_from_samples(sim_res.independent_baseline.teams[f].samples or (), actual_totals[f])
        for f in sim_res.teams
    ) / sim_res.n_teams

    corr_brier = brier_score(
        [sim_res.teams[f].top_k_probs[3] for f in sim_res.teams],
        [1.0 if actual_rank[f] <= 3 else 0.0 for f in sim_res.teams],
    )
    corr_rps = math.fsum(
        ranked_probability_score(sim_res.teams[f].rank_probs, actual_rank[f])
        for f in sim_res.teams
    ) / sim_res.n_teams
    elapsed = time.perf_counter() - t0

    payload = {
        "command": "demo",
        "seed": args.seed,
        "sims": args.sims,
        "profile": args.profile,
        "distribution": args.distribution,
        "elapsed_s": round(elapsed, 3),
        "focus_team": {
            "franchise": focus_fid,
            "solver": solved["solver"],
            "solve_ms": round(solve_ms, 3),
            "states_evaluated": solved["statesEvaluated"],
            "starter_count": solved["starterCount"],
            "total_projected": solved["totalPoints"],
            "monday_filled": solved["mondayFilled"],
            "monday_net_gain": (mnf_report.get("foregoneValue") or {}).get("netGainVsNoMondayOptimum"),
            "starters": {
                slot: {
                    "player_id": p.player_id,
                    "name": p.name,
                    "position": p.position,
                    "points": p.points,
                }
                for slot, p in solved["optimal"].slots.items()
            },
        },
        "simulation": {
            "correlated_crps": round(corr_crps, 4),
            "independent_crps": round(ind_crps, 4),
            "correlated_top3_brier": round(corr_brier, 4),
            "correlated_rps": round(corr_rps, 4),
            "teams": [
                {
                    "team_id": tid,
                    "current": t.current_points,
                    "proj_mean": t.projected_mean,
                    "sim_mean": t.simulated_mean,
                    "sim_median": t.simulated_median,
                    "sim_std": t.simulated_std,
                    "p10": t.p10,
                    "p90": t.p90,
                    "p_top1": round(t.top_k_probs[1], 4),
                    "p_top3": round(t.top_k_probs[3], 4),
                    "p_top3_se": round(t.top_k_se[3], 4),
                    "indep_p_top3": round(sim_res.independent_baseline.teams[tid].top_k_probs[3], 4),
                    "exp_rank": t.expected_rank,
                }
                for tid, t in sorted(sim_res.teams.items(), key=lambda kv: kv[1].expected_rank)
            ],
        },
    }

    if args.export_csv:
        with args.export_csv.open("w", encoding="utf-8", newline="") as output:
            writer = csv.writer(output)
            writer.writerow(("team_id", "rank", "probability"))
            for team_id, team in sorted(sim_res.teams.items()):
                for rank, probability in sorted(team.rank_probs.items()):
                    writer.writerow((team_id, rank, probability))

    if args.format == "json":
        print(json.dumps(payload, indent=2))
        return 0

    print(f"=== Fantasy Football Engine Demo (offline, seed={args.seed}, sims={args.sims}) ===")
    print(f"Calibration profile: {args.profile} | Distribution: {args.distribution} | Elapsed: {elapsed:.2f}s")
    print(
        f"\n[1] Focus Team {focus_fid} Optimal Lineup (slot-mask DP: {solve_ms:.2f}ms, "
        f"{solved['statesEvaluated']} states, {solved['starterCount']} starters, "
        f"projected={solved['totalPoints']:.2f} pts)"
    )
    for slot, p in solved["optimal"].slots.items():
        mnf_tag = " [MNF]" if p.monday_eligible else ""
        print(f"  {slot:10s} {p.name:16s} {p.position:4s} {p.points:6.2f} pts{mnf_tag}")
    if mnf_report.get("foregoneValue"):
        fv = mnf_report["foregoneValue"]
        print(
            f"  Monday slot net gain vs 9-starter optimum: +{fv['netGainVsNoMondayOptimum']:.2f} pts "
            f"(redistribution cost: {fv['redistributionCost']:.2f} pts)"
        )

    print("\n[2] 12-Team Live Monte Carlo Rank Probabilities (Correlated Factor-Copula vs Independent)")
    print(
        f"  {'Team':5s} {'Cur':>6s} {'ProjMn':>7s} {'SimMn':>7s} {'Med':>7s} {'SD':>6s} "
        f"{'P10..P90':>13s} {'P(Top3) +- SE':>16s} {'Indep':>7s} {'ExpRk':>6s}"
    )
    for row in payload["simulation"]["teams"]:
        band = f"{row['p10']:5.1f}..{row['p90']:5.1f}"
        top3_s = f"{row['p_top3']*100:5.1f}% +- {row['p_top3_se']*100:4.2f}%"
        print(
            f"  {row['team_id']:5s} {row['current']:6.1f} {row['proj_mean']:7.2f} "
            f"{row['sim_mean']:7.2f} {row['sim_median']:7.2f} {row['sim_std']:6.2f} "
            f"{band:>13s} {top3_s:>16s} {row['indep_p_top3']*100:6.1f}% {row['exp_rank']:6.2f}"
        )

    print(
        f"\n[3] Proper Probabilistic Scoring Rules (against synthetic week outcomes):\n"
        f"  Correlated CRPS: {corr_crps:.4f} pts | Independent CRPS: {ind_crps:.4f} pts\n"
        f"  Top-3 Brier:     {corr_brier:.4f}     | Normalized RPS:   {corr_rps:.4f}"
    )
    return 0


def cmd_solve(args: argparse.Namespace) -> int:
    rules = DEFAULT_SLOT_RULES
    if args.rules:
        rules = json.loads(Path(args.rules).read_text(encoding="utf-8"))

    if args.input:
        raw = json.loads(Path(args.input).read_text(encoding="utf-8"))
        rows = raw["players"] if isinstance(raw, dict) else raw
        players = [
            DecisionPlayer(
                player_id=str(r["player_id"]),
                name=str(r.get("name", r["player_id"])),
                position=str(r["position"]),
                team=r.get("team"),
                points=(None if r.get("points") is None else float(r["points"])),
                score_status=str(r.get("score_status", "unscorable" if r.get("points") is None else "complete")),
                score_basis=str(r.get("score_basis", "user_input")),
                monday_eligible=bool(r.get("monday_eligible", False)),
            )
            for r in rows
        ]
    else:
        week_data = generate_synthetic_week(week=1, season=2026, n_franchises=4, seed=args.seed)
        dec_rosters = _calibrate_week_to_decision_players(week_data, args.profile)
        players = dec_rosters["F01"]

    res = solve_fast(players, rules)
    out = {
        "ok": res["ok"],
        "solver": res.get("solver"),
        "states_evaluated": res.get("statesEvaluated"),
        "total_points": res.get("totalPoints"),
        "starter_count": res.get("starterCount"),
        "monday_filled": res.get("mondayFilled"),
        "slots": (
            {
                slot: {
                    "player_id": p.player_id,
                    "name": p.name,
                    "position": p.position,
                    "points": p.points,
                    "monday_eligible": p.monday_eligible,
                }
                for slot, p in res["optimal"].slots.items()
            }
            if res["ok"]
            else None
        ),
        "ineligible": res.get("ineligible", []),
    }
    if args.format == "json":
        print(json.dumps(out, indent=2))
        return 0 if res["ok"] else 1

    if not res["ok"]:
        print(f"INFEASIBLE: {res.get('reason')}")
        return 1
    print(f"Optimal Lineup ({out['starter_count']} starters, total={out['total_points']:.2f} pts):")
    for slot, p in res["optimal"].slots.items():
        print(f"  {slot:10s} {p.name:16s} {p.position:4s} {p.points:6.2f}")
    return 0


def cmd_simulate(args: argparse.Namespace) -> int:
    week_data = generate_synthetic_week(
        week=5, season=2026, n_franchises=args.teams, seed=args.seed, live_in_progress=args.live
    )
    dec_rosters = _calibrate_week_to_decision_players(week_data, args.profile)
    sim_rosters = _build_optimal_sim_rosters(week_data, dec_rosters, DEFAULT_SLOT_RULES)
    cfg = SimulationConfig(
        n_sims=args.sims,
        seed=args.seed,
        correlated=not args.independent,
        distribution=args.distribution,
        include_independent_baseline=args.compare_baseline and not args.independent,
    )
    res = simulate_league_week(sim_rosters, cfg)
    out = {
        "n_sims": res.n_sims,
        "n_teams": res.n_teams,
        "seed": res.seed,
        "correlated": res.correlated,
        "distribution": res.distribution,
        "teams": {
            tid: {
                "current_points": t.current_points,
                "projected_mean": t.projected_mean,
                "simulated_mean": t.simulated_mean,
                "simulated_median": t.simulated_median,
                "simulated_std": t.simulated_std,
                "p10": t.p10,
                "p90": t.p90,
                "expected_rank": t.expected_rank,
                "top_k_probs": t.top_k_probs,
                "top_k_se": t.top_k_se,
            }
            for tid, t in res.teams.items()
        },
    }
    if args.format == "json":
        print(json.dumps(out, indent=2))
        return 0
    print(f"Simulated {res.n_teams} teams x {res.n_sims} worlds (correlated={res.correlated}, dist={res.distribution}):")
    for tid, t in sorted(res.teams.items(), key=lambda kv: kv[1].expected_rank):
        p3 = t.top_k_probs.get(3, t.top_k_probs[1])
        se3 = t.top_k_se.get(3, t.top_k_se[1])
        print(
            f"  {tid:5s} proj={t.projected_mean:6.2f} sim={t.simulated_mean:6.2f} "
            f"med={t.simulated_median:6.2f} sd={t.simulated_std:5.2f} "
            f"P(Top3)={p3*100:5.1f}%+-{se3*100:4.2f}% expRk={t.expected_rank:5.2f}"
        )
    return 0


def cmd_backtest(args: argparse.Namespace) -> int:
    t0 = time.perf_counter()
    season = generate_synthetic_season(
        n_weeks=args.weeks, season=2026, n_franchises=12, seed=args.seed
    )
    records_by_week: Dict[int, List[CalibrationInput]] = {}
    for w, wdata in season.weeks.items():
        rows: List[CalibrationInput] = []
        for cal_tuple in wdata.rosters_calibration.values():
            rows.extend(cal_tuple)
        records_by_week[w] = rows

    min_train = min(2, max(1, args.weeks - 1))
    models = [
        ("raw_mfl", PRESET_RAW_MFL),
        ("mfl_qb_shifted", PRESET_MFL_QB_SHIFTED),
        ("empirical_blend_75_25", PRESET_EMPIRICAL_BLEND_75_25),
        ("sleeper_only", PRESET_SLEEPER_ONLY),
        ("walk_forward_fitted", fit_empirical_profile),
    ]
    cal_results: Dict[str, Any] = {}
    for label, prof in models:
        ev = walk_forward_evaluate(records_by_week, prof, min_train_weeks=min_train)
        cal_results[label] = {
            "n_scored": ev["n_scored"],
            "mae": ev["mae"],
            "rmse": ev["rmse"],
            "bias": ev["bias"],
            "qb_mae": (ev["by_position"].get("QB") or {}).get("mae"),
            "k_mae": (ev["by_position"].get("K") or {}).get("mae"),
            "def_mae": (ev["by_position"].get("DEF") or {}).get("mae"),
        }

    # Probabilistic Monte Carlo comparison across evaluation weeks
    eval_weeks = sorted(season.weeks.keys())[min_train:]
    mc_agg: Dict[str, Dict[str, List[float]]] = {
        "zero_clamped_gaussian": {"crps": [], "brier": [], "rps": [], "bias": []},
        "independent_lognormal": {"crps": [], "brier": [], "rps": [], "bias": []},
        "correlated_copula_lognormal": {"crps": [], "brier": [], "rps": [], "bias": []},
    }
    for w in eval_weeks:
        wdata = season.weeks[w]
        # Set late-game fraction 0.25 to highlight zero-clamping bias vs mean-preserving draws
        dec_rosters = _calibrate_week_to_decision_players(wdata, "sleeper_only")
        sim_rosters = _build_optimal_sim_rosters(wdata, dec_rosters, DEFAULT_SLOT_RULES)
        late_rosters: Dict[str, List[SimPlayer]] = {}
        actual_totals: Dict[str, float] = {}
        for fid, plist in sim_rosters.items():
            actual_totals[fid] = round(
                math.fsum(wdata.actual_player_scores[p.player_id] for p in plist), 2
            )
            late_list = []
            for p in plist:
                act_p = wdata.actual_player_scores[p.player_id]
                # 75% elapsed, 25% remaining
                rem_f = 0.25
                banked = round(act_p * (1.0 - rem_f), 2)
                late_list.append(
                    SimPlayer(
                        player_id=p.player_id,
                        position=p.position,
                        team=p.team,
                        opponent=p.opponent,
                        game_id=p.game_id,
                        current_points=banked,
                        rem_mean=round(p.full_base_mean * rem_f, 2),
                        full_base_mean=p.full_base_mean,
                        rem_fraction=rem_f,
                    )
                )
            late_rosters[fid] = late_list

        # 1. Zero-clamped Gaussian baseline
        zc = _zero_clamped_gaussian_crps_and_ranks(
            late_rosters, actual_totals, n_sims=args.sims, seed=args.seed + w
        )
        mc_agg["zero_clamped_gaussian"]["crps"].append(zc["crps"])
        mc_agg["zero_clamped_gaussian"]["brier"].append(zc["top3_brier"])
        mc_agg["zero_clamped_gaussian"]["rps"].append(zc["rps"])
        mc_agg["zero_clamped_gaussian"]["bias"].append(zc["mean_truncation_bias"])

        # 2 & 3. Correlated + Independent Shifted-Lognormal
        mc_res = simulate_league_week(
            late_rosters,
            SimulationConfig(
                n_sims=args.sims,
                seed=args.seed + w,
                correlated=True,
                include_independent_baseline=True,
                store_team_samples=True,
            ),
        )
        assert mc_res.independent_baseline is not None
        actual_order = sorted(actual_totals.keys(), key=lambda f: -actual_totals[f])
        actual_rank = {fid: idx + 1 for idx, fid in enumerate(actual_order)}
        for key, res_obj in (
            ("correlated_copula_lognormal", mc_res),
            ("independent_lognormal", mc_res.independent_baseline),
        ):
            crps_w = math.fsum(
                crps_from_samples(res_obj.teams[f].samples or (), actual_totals[f])
                for f in res_obj.teams
            ) / res_obj.n_teams
            brier_w = brier_score(
                [res_obj.teams[f].top_k_probs[3] for f in res_obj.teams],
                [1.0 if actual_rank[f] <= 3 else 0.0 for f in res_obj.teams],
            )
            rps_w = math.fsum(
                ranked_probability_score(res_obj.teams[f].rank_probs, actual_rank[f])
                for f in res_obj.teams
            ) / res_obj.n_teams
            bias_w = math.fsum(
                res_obj.teams[f].simulated_mean - res_obj.teams[f].projected_mean
                for f in res_obj.teams
            ) / res_obj.n_teams
            mc_agg[key]["crps"].append(crps_w)
            mc_agg[key]["brier"].append(brier_w)
            mc_agg[key]["rps"].append(rps_w)
            mc_agg[key]["bias"].append(bias_w)

    mc_summary = {
        k: {
            "mean_truncation_bias": round(math.fsum(v["bias"]) / len(v["bias"]), 3),
            "crps": round(math.fsum(v["crps"]) / len(v["crps"]), 4),
            "top3_brier": round(math.fsum(v["brier"]) / len(v["brier"]), 4),
            "rps": round(math.fsum(v["rps"]) / len(v["rps"]), 4),
        }
        for k, v in mc_agg.items()
    }
    elapsed = time.perf_counter() - t0

    payload = {
        "command": "backtest",
        "weeks": args.weeks,
        "eval_weeks": eval_weeks,
        "seed": args.seed,
        "sims": args.sims,
        "elapsed_s": round(elapsed, 3),
        "calibration_walk_forward": cal_results,
        "probabilistic_simulators_late_game": mc_summary,
    }
    if args.export_csv:
        with args.export_csv.open("w", encoding="utf-8", newline="") as output:
            writer = csv.writer(output)
            writer.writerow(("week", "model", "crps"))
            for model, scores in mc_agg.items():
                writer.writerows((week, model, score) for week, score in zip(eval_weeks, scores["crps"]))

    if args.format == "json":
        print(json.dumps(payload, indent=2))
        return 0

    print(
        f"=== Walk-Forward Synthetic Season Backtest "
        f"(weeks={args.weeks}, eval={len(eval_weeks)} wks, seed={args.seed}, elapsed={elapsed:.2f}s) ==="
    )
    print("\n[1] Expanding-Window Walk-Forward Calibration (strictly fit on weeks < t):")
    print(f"  {'Model':24s} {'N':>5s} {'MAE':>7s} {'RMSE':>7s} {'Bias':>7s} {'QB MAE':>8s} {'K MAE':>7s} {'DEF MAE':>8s}")
    for name, m in cal_results.items():
        print(
            f"  {name:24s} {m['n_scored']:5d} {m['mae']:7.4f} {m['rmse']:7.4f} "
            f"{m['bias']:+7.4f} {m['qb_mae']:8.4f} {m['k_mae']:7.4f} {m['def_mae']:8.4f}"
        )

    print("\n[2] Probabilistic Simulator Benchmark at f=0.25 Remaining (Late-Game Regime):")
    print(f"  {'Simulator':30s} {'MeanBias':>9s} {'CRPS':>8s} {'Top3 Brier':>11s} {'RPS':>8s}")
    for name, s in mc_summary.items():
        print(
            f"  {name:30s} {s['mean_truncation_bias']:+9.3f} {s['crps']:8.4f} "
            f"{s['top3_brier']:11.4f} {s['rps']:8.4f}"
        )
    return 0


def cmd_dashboard(args: argparse.Namespace) -> int:
    """Generate a self-contained HTML league performance dashboard."""
    t0 = time.perf_counter()
    if args.espn_league:
        analysis = fetch_espn_league(
            args.espn_league,
            season=args.espn_season,
            week=args.week,
            timeout_s=args.timeout,
        )
        data = build_espn_dashboard_data(
            analysis,
            seed=args.seed,
            sims=args.sims,
            distribution=args.distribution,
        )
    elif args.sleeper_league:
        analysis = fetch_sleeper_league(
            args.sleeper_league,
            week=args.week,
            timeout_s=args.timeout,
        )
        data = build_sleeper_dashboard_data(
            analysis,
            seed=args.seed,
            sims=args.sims,
            distribution=args.distribution,
        )
    else:
        data = build_demo_dashboard_data(
            seed=args.seed,
            sims=args.sims,
            profile_name=args.profile,
            distribution=args.distribution,
            backtest_weeks=args.weeks,
        )

    html_doc = render_dashboard_html(data)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html_doc, encoding="utf-8")
    elapsed = time.perf_counter() - t0

    payload = {
        "command": "dashboard",
        "source_mode": data.source_mode,
        "league_name": data.league_name,
        "season": data.season,
        "week": data.week,
        "n_teams": data.n_teams,
        "n_sims": data.n_sims,
        "output_path": str(out_path),
        "bytes": len(html_doc.encode("utf-8")),
        "elapsed_s": round(elapsed, 3),
    }
    if args.format == "json":
        print(json.dumps(payload, indent=2))
    else:
        print(
            f"Generated Gridiron Quant HTML dashboard: {out_path} "
            f"({data.league_name}, {data.n_teams} teams, {data.n_sims:,} sims, {elapsed:.2f}s)"
        )
    return 0


def cmd_audit(args: argparse.Namespace) -> int:
    """Audit pre-kickoff projection snapshots and/or calibrate coverage volatilities."""
    raw = json.loads(Path(args.input).read_text(encoding="utf-8"))
    out: Dict[str, Any] = {"command": "audit"}
    if isinstance(raw, dict) and "weekly_bundles" in raw:
        out["snapshot_audit"] = audit_fair_snapshots(
            raw["weekly_bundles"],
            baseline_source=args.baseline,
            candidate_source=args.candidate,
        )
    if isinstance(raw, dict) and "observations" in raw:
        out["volatility_fit"] = fit_coverage_volatilities(raw["observations"])
    elif isinstance(raw, list):
        out["snapshot_audit"] = audit_fair_snapshots(
            raw,
            baseline_source=args.baseline,
            candidate_source=args.candidate,
        )

    if args.format == "json":
        print(json.dumps(out, indent=2))
        return 0

    sa = out.get("snapshot_audit")
    if sa:
        print(
            f"Fair Pre-Kickoff Audit ({sa['baseline_source']} vs {sa['candidate_source']}): "
            f"{sa['fair_week_count']} fair weeks, n={sa['total_matched_player_weeks']}"
        )
        print(
            f"  Baseline MAE: {sa['aggregate_baseline_mae']} | "
            f"Candidate MAE: {sa['aggregate_candidate_mae']} | "
            f"Wins: {sa['candidate_week_wins']}/{sa['fair_week_count']} | "
            f"Adoption met: {sa['adoption_rule_met']}"
        )
    vf = out.get("volatility_fit")
    if vf:
        print("Coverage Volatility Fit (target 68.3%):")
        for pos, row in vf.items():
            print(f"  {pos:3s} n={row['n']:4d} fitted_cv={row['fitted_cv']:.2f} coverage={row['achieved_coverage']*100:.1f}%")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="ff-engine",
        description="Deterministic lineup optimizer, factor-copula Monte Carlo simulator, and walk-forward calibrator.",
    )
    sub = ap.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="Run full offline demo (calibration + DP solve + Monte Carlo).")
    p_demo.add_argument("--seed", type=int, default=42)
    p_demo.add_argument("--sims", type=int, default=5000)
    p_demo.add_argument("--profile", default="sleeper_only", choices=["sleeper_only", "empirical_blend_75_25", "mfl_qb_shifted", "raw_mfl"])
    p_demo.add_argument("--distribution", default="shifted_lognormal", choices=["shifted_lognormal", "shifted_gamma"])
    p_demo.add_argument("--format", default="text", choices=["text", "json"])
    p_demo.add_argument("--export-csv", type=Path, metavar="PATH", help="Write a CSV of team finish-rank probabilities.")
    p_demo.set_defaults(func=cmd_demo)

    p_solve = sub.add_parser("solve", help="Solve optimal lineup via exact slot-mask DP.")
    p_solve.add_argument("--seed", type=int, default=42)
    p_solve.add_argument("--input", default=None, help="Optional JSON file with player list.")
    p_solve.add_argument("--rules", default=None, help="Optional JSON file with slot rules.")
    p_solve.add_argument("--profile", default="sleeper_only")
    p_solve.add_argument("--format", default="text", choices=["text", "json"])
    p_solve.set_defaults(func=cmd_solve)

    p_sim = sub.add_parser("simulate", help="Simulate league-week finish rank probabilities.")
    p_sim.add_argument("--seed", type=int, default=42)
    p_sim.add_argument("--sims", type=int, default=5000)
    p_sim.add_argument("--teams", type=int, default=12)
    p_sim.add_argument("--profile", default="sleeper_only")
    p_sim.add_argument("--distribution", default="shifted_lognormal", choices=["shifted_lognormal", "shifted_gamma"])
    p_sim.add_argument("--independent", action="store_true", help="Disable factor-copula correlations.")
    p_sim.add_argument("--compare-baseline", action="store_true")
    p_sim.add_argument("--live", action="store_true", help="Simulate a mid-Sunday in-progress slate.")
    p_sim.add_argument("--format", default="text", choices=["text", "json"])
    p_sim.set_defaults(func=cmd_simulate)

    p_bt = sub.add_parser("backtest", help="Run walk-forward calibration and probabilistic MC benchmark.")
    p_bt.add_argument("--weeks", type=int, default=10)
    p_bt.add_argument("--seed", type=int, default=42)
    p_bt.add_argument("--sims", type=int, default=1000)
    p_bt.add_argument("--format", default="text", choices=["text", "json"])
    p_bt.add_argument("--export-csv", type=Path, metavar="PATH", help="Write a CSV of weekly CRPS by model.")
    p_bt.set_defaults(func=cmd_backtest)

    p_dash = sub.add_parser(
        "dashboard",
        help="Generate a self-contained offline HTML league performance dashboard.",
    )
    p_dash.add_argument("--out", default="gridiron-dashboard.html", help="Output HTML file path.")
    p_dash.add_argument("--sleeper-league", default=None, help="Optional public Sleeper league ID (no API key needed).")
    p_dash.add_argument("--espn-league", default=None, help="Optional public ESPN league ID (no API key needed).")
    p_dash.add_argument("--espn-season", type=int, default=2026, help="NFL season year when using --espn-league.")
    p_dash.add_argument("--week", type=int, default=None, help="Optional NFL week override for Sleeper or ESPN leagues.")
    p_dash.add_argument("--weeks", type=int, default=8, help="Synthetic season weeks for offline demo calibration.")
    p_dash.add_argument("--seed", type=int, default=42)
    p_dash.add_argument("--sims", type=int, default=5000)
    p_dash.add_argument("--profile", default="sleeper_only", choices=["sleeper_only", "empirical_blend_75_25", "mfl_qb_shifted", "raw_mfl"])
    p_dash.add_argument("--distribution", default="shifted_lognormal", choices=["shifted_lognormal", "shifted_gamma"])
    p_dash.add_argument("--timeout", type=int, default=20, help="HTTP timeout seconds when fetching Sleeper or ESPN.")
    p_dash.add_argument("--format", default="text", choices=["text", "json"])
    p_dash.set_defaults(func=cmd_dashboard)

    p_aud = sub.add_parser(
        "audit",
        help="Audit SHA-256 pre-kickoff projection snapshots and fit 1-sigma coverage volatilities.",
    )
    p_aud.add_argument("--input", required=True, help="JSON bundle containing weekly_bundles and/or observations.")
    p_aud.add_argument("--baseline", default="baseline", help="Baseline source key.")
    p_aud.add_argument("--candidate", default="candidate", help="Candidate source key.")
    p_aud.add_argument("--format", default="text", choices=["text", "json"])
    p_aud.set_defaults(func=cmd_audit)

    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
