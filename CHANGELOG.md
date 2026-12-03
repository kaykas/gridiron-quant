# Changelog

All notable changes to this project will be documented in this file.

## [0.1.0] - 2026-12-02

### Added
- Exact `O(n * s * 2^s)` slot-mask dynamic programming lineup solver (`solve_fast`) with locked-slot support, lossless dominance pruning (`prune_dominated_players`), symmetry-reduced combinations (`enumerate_unique_assignments`), and differential verification against the exhaustive oracle (`solve`).
- Factor-copula mean-preserving Shifted-Lognormal and Shifted-Gamma Monte Carlo simulator (`monte_carlo.py`) with negative positional floors, isolated SHA-256 seeded RNG streams, dynamic field sizes, exact fair tie-splitting, Monte Carlo standard errors, and toggleable independent baseline mode.
- Proper probabilistic scoring rules (`scoring_rules.py`): exact `O(M log M)` CRPS, Brier score, binary log-loss, discrete Ranked Probability Score (RPS), Probability Integral Transform (PIT), and interval coverage.
- Unified declarative calibration pipeline (`calibration.py`) with named presets (`sleeper_only`, `empirical_blend_75_25`, `mfl_qb_shifted`, `raw_mfl`), playing-time-scaled QB shift, Empirical Bayes shrinkage for low-SNR positions (`K`, `DEF`), gated DEF opponent implied-total residuals, and zero-leakage expanding-window `walk_forward_evaluate()`.
- Deterministic offline synthetic league and season generator (`adapters/synthetic.py`), read-only provider protocol stubs (`mfl_stub.py`, `espn_stub.py`, `sleeper_stub.py`), offline CLI (`demo`, `solve`, `simulate`, `backtest`), and fail-closed repository hygiene scanner (`scripts/hygiene_check.py`).

### Fixed
- Eliminated zero-clamped Gaussian truncation mean inflation in Monte Carlo simulation.
- Fixed `VegasOddsAdapter.get_game_script_multiplier` to normalize team aliases across both ITT and spread lookups and return neutral `1.0` when no line exists.
- Fixed `decision_scoring._flatten_components` so later non-null values override earlier `None` values, and normalized `uncovered` event keys to stop double-reporting null fields.
- Hardened `validate_rules` to reject boolean slot counts and ambiguous empty `wildcardEligible=[]` lists, and switched optimizer comparisons to exact `math.fsum` before display rounding.
