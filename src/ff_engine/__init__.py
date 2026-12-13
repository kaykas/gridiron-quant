"""Fantasy Football Engine: deterministic optimization and probabilistic simulation.

Zero-dependency Python standard library package providing:
  - Exact slot-mask dynamic programming lineup optimization + exhaustive oracle
  - Factor-copula mean-preserving shifted-lognormal / shifted-gamma Monte Carlo
  - Proper probabilistic scoring rules (CRPS, Brier, log-loss, RPS, PIT)
  - Declarative multi-source projection calibration and walk-forward evaluation
  - Honest missingness accounting (missing is unknown, never zero)
"""
from __future__ import annotations

__version__ = "0.1.0"

from .calibration import (
    PRESET_EMPIRICAL_BLEND_75_25,
    PRESET_MFL_QB_SHIFTED,
    PRESET_RAW_MFL,
    PRESET_SLEEPER_ONLY,
    CalibrationInput,
    CalibrationOutput,
    CalibrationPipeline,
    CalibrationProfile,
    fit_empirical_profile,
    get_preset,
    walk_forward_evaluate,
)
from .lineup_decision import (
    DEFAULT_SLOT_RULES,
    Assignment,
    DecisionPlayer,
    enumerate_legal_assignments,
    enumerate_unique_assignments,
    monday_opportunity_report,
    solve,
    solve_fast,
    validate_rules,
)
from .monte_carlo import (
    FACTOR_LOADINGS,
    POS_CV,
    POS_FLOOR,
    SimPlayer,
    SimulationConfig,
    SimulationResult,
    TeamSimSummary,
    simulate_league_week,
)
from .scoring_rules import (
    binary_log_loss,
    brier_score,
    crps_from_samples,
    interval_coverage,
    mc_se,
    pit_value,
    ranked_probability_score,
)
from .dashboard import (
    DashboardData,
    build_demo_dashboard_data,
    build_espn_dashboard_data,
    build_sleeper_dashboard_data,
    render_dashboard_html,
)
from .season_strategy import (
    RosterAsset,
    classify_playoff_stream_hold,
    detect_superflex_qb_deficit,
    evaluate_multiweek_lookahead,
    evaluate_trade_proposal,
)
from .snapshot_audit import (
    audit_fair_snapshots,
    fit_coverage_volatilities,
    verify_snapshot_integrity,
    write_projection_snapshot,
)
from .vegas_adapter import VegasGameLine, VegasOddsAdapter, normalize_team_code
from .waiver_contingency import (
    LeagueWaiverRules,
    build_faab_waiver_plan,
    build_waiver_contingency_chain,
)

__all__ = [
    "__version__",
    "Assignment",
    "CalibrationInput",
    "CalibrationOutput",
    "CalibrationPipeline",
    "CalibrationProfile",
    "DashboardData",
    "DEFAULT_SLOT_RULES",
    "DecisionPlayer",
    "FACTOR_LOADINGS",
    "LeagueWaiverRules",
    "POS_CV",
    "POS_FLOOR",
    "PRESET_EMPIRICAL_BLEND_75_25",
    "PRESET_MFL_QB_SHIFTED",
    "PRESET_RAW_MFL",
    "PRESET_SLEEPER_ONLY",
    "SimPlayer",
    "SimulationConfig",
    "SimulationResult",
    "TeamSimSummary",
    "VegasGameLine",
    "VegasOddsAdapter",
    "binary_log_loss",
    "brier_score",
    "build_demo_dashboard_data",
    "build_sleeper_dashboard_data",
    "build_waiver_contingency_chain",
    "crps_from_samples",
    "enumerate_legal_assignments",
    "enumerate_unique_assignments",
    "fit_empirical_profile",
    "get_preset",
    "interval_coverage",
    "mc_se",
    "monday_opportunity_report",
    "normalize_team_code",
    "pit_value",
    "ranked_probability_score",
    "render_dashboard_html",
    "simulate_league_week",
    "solve",
    "solve_fast",
    "validate_rules",
    "walk_forward_evaluate",
]
