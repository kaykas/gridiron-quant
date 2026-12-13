# Fantasy Football Engine

Zero-dependency Python library for **deterministic optimization and non-deterministic probabilistic forecasting** in high-variance multivariate sports environments.

Fantasy football is a clean laboratory for decision-making under uncertainty:
- **Deterministic problem:** given point forecasts and combinatorial roster rules (positional minimums, multi-flex eligibility, optional temporal slots, locked starters), find the exact global optimum.
- **Non-deterministic problem:** player outcomes are right-skewed, occasionally negative, and correlated within games and teams (QB-WR stacks, offense vs. opposing defense). Estimating weekly rank probabilities and tail outcomes requires multivariate simulation scored with proper scoring rules.

The entire core library runs on Python 3.10+ standard library only (zero `numpy`, zero `scipy`, zero API keys required).

![Gridiron Quant HTML League Dashboard](docs/dashboard-preview.png)

## 30-Second Offline Quickstart

Clone and run completely offline without installing dependencies or configuring credentials:

```bash
git clone <repo-url> && cd gridiron-quant
PYTHONPATH=src python3 -m ff_engine dashboard --seed 42 --sims 5000 --out report.html
```

Open `report.html` in any browser to inspect correlated vs. independent win probabilities, 10th-90th percentile score intervals, the exact slot-mask DP optimal lineup for every franchise, and the walk-forward calibration scorecard.

### Run on Your Real Public Sleeper League (Zero API Key)

Point the dashboard directly at any public Sleeper league ID to compute live factor-copula finish probabilities, all-play expected wins, and schedule luck deltas:

```bash
PYTHONPATH=src python3 -m ff_engine dashboard --sleeper-league <YOUR_SLEEPER_LEAGUE_ID> --out my-league.html
```

Run the remaining CLI commands offline:

```bash
# Full offline terminal demonstration
PYTHONPATH=src python3 -m ff_engine demo --seed 42 --sims 5000

# Exact slot-mask dynamic programming lineup solve
PYTHONPATH=src python3 -m ff_engine solve --seed 42

# League-week correlated Monte Carlo simulation (12 teams, 5,000 worlds)
PYTHONPATH=src python3 -m ff_engine simulate --seed 42 --sims 5000 --live --compare-baseline

# Expanding-window walk-forward calibration and late-game simulator benchmark
PYTHONPATH=src python3 -m ff_engine backtest --weeks 10 --seed 42

# Export team rank probabilities and weekly CRPS for plotting
PYTHONPATH=src python3 -m ff_engine demo --seed 42 --export-csv ranks.csv
PYTHONPATH=src python3 -m ff_engine backtest --seed 42 --export-csv crps.csv

# Full unit test suite + public hygiene gate
PYTHONPATH=src python3 -m unittest discover -s tests -v
python3 scripts/hygiene_check.py
```

Or install locally to expose the `ff-engine` console script:

```bash
pip install .
ff-engine demo --seed 42 --sims 5000
```

## Architecture

```text
src/ff_engine/
  interfaces.py         # typing.Protocol contracts decoupling I/O from math
  scoring.py            # Configurable weekly stat scorer (linear offense, distance K, tiered DEF)
  decision_scoring.py   # Explicit missingness scorer ("missing is unknown, never zero")
  lineup_decision.py    # Exact O(n * s * 2^s) slot-mask DP solver + exhaustive oracle
  calibration.py        # Declarative multi-source calibration + walk-forward evaluation
  vegas_adapter.py      # Normalized implied team totals, spreads, and neutral missing-line handling
  monte_carlo.py        # Factor-copula mean-preserving Shifted-Lognormal / Shifted-Gamma simulator
  scoring_rules.py      # Exact O(M log M) CRPS, Brier, binary log-loss, RPS, PIT, coverage
  waiver_contingency.py # Multi-tier conditional waiver priority chain builder
  dashboard.py          # Zero-dependency self-contained HTML league performance dashboard
  adapters/
    synthetic.py        # Seeded offline 12-team league and multi-week season generator
    sleeper_live.py     # Keyless public Sleeper league standings & matchup importer (stdlib only)
    mfl_stub.py         # Read-only MFL ProjectionProvider contract stub
    espn_stub.py        # Read-only ESPN ProjectionProvider contract stub
    sleeper_stub.py     # Read-only Sleeper ProjectionProvider contract stub
  cli.py                # Offline CLI (demo, solve, simulate, backtest, dashboard)
```

### Key Modeling Decisions

1. **Exact Slot-Mask Dynamic Programming (`lineup_decision.py`)**
   - Replaces exponential `itertools.permutations` enumeration with an exact `O(n * s * 2^s)` slot-mask DP (`solve_fast`) plus lossless dominance pruning (`prune_dominated_players`) and symmetry-reduced `itertools.combinations`.
   - Compares unrounded `math.fsum` totals before display rounding, supports locked in-progress slots, and verifies exact equivalence against the exhaustive enumeration oracle via differential property tests.

2. **Factor-Copula Mean-Preserving Monte Carlo (`monte_carlo.py`)**
   - Replaces zero-clamped independent Gaussians (`max(0.0, gauss(rem, std))`), which introduce +8% to +61% positive mean truncation bias late in games and ignore team/game covariance.
   - Uses a latent Gaussian factor model (game pace, own-team offense, opponent-team offense) mapped monotonically to exact-mean Shifted-Lognormal or Shifted-Gamma marginals with negative positional floors (`DEF -6.0`, `QB -2.0`, `RB/WR/TE -1.5`, `K -1.0`).
   - Implied copula correlations capture same-team QB-WR stacks (~+0.33) and QB vs. opposing defense negative correlation (~-0.37; WR -0.28, TE -0.25, RB -0.17), with a toggleable `correlated=False` independent baseline.
   - Uses isolated `random.Random` streams seeded via `hashlib.sha256` and `statistics.NormalDist().inv_cdf()` (never mutates global `random.seed()`), dynamic field sizes (any `N >= 1`), exact fair tie-splitting across tied ranks, and explicit binomial Monte Carlo standard errors `sqrt(p*(1-p)/N)`.

3. **Unified Declarative Calibration (`calibration.py`)**
   - Consolidates source blending, playing-time-scaled QB bias adjustment, Empirical Bayes shrinkage toward positional means for low-SNR positions (`K`, `DEF`), and validated defense opponent implied-total residuals into a single pure pipeline.
   - Offensive Vegas multipliers and unvalidated market momentum default to `0.0` (tracked as shadow metadata only).
   - Includes `walk_forward_evaluate()` enforcing strictly expanding-window evaluation (parameters fit only on weeks `< t` before predicting week `t`).

4. **Honest Missingness Contract (`decision_scoring.py`)**
   - Missing component data is never zero-filled. Unscorable players are excluded with explicit reasons; partial forecasts enumerate missing fields without double-reporting null values as structurally absent; kicker floors separate known FG/XP volume from user-selected distance scenarios.

## Empirical Benchmark Summary (Anonymized 12-Week Live Study)

The model design reflects an anonymized 12-week evaluation (Weeks 2 through 13, 2,164 rostered starter-weeks) comparing raw platform projections against component-rescored external forecasts and market overlays:

| Forecast Variant (Weeks 5-13 Pre-Kickoff Matched Offense, n = 1,230) | Aggregate MAE | Weeks Beating Raw Platform |
|---|---:|---:|
| Raw platform feed | 6.122 | baseline |
| Platform feed + QB bias shift | 5.845 | 9 / 9 |
| 50/50 multi-source blend | 5.812 | 9 / 9 |
| Re-scored component feed (100%) | **5.695** | **9 / 9** (beats 50/50 in 8 / 9) |

### 12-Week Positional Volatility Calibration (Weeks 2-13, n = 1,378 starter-weeks)

Monte Carlo `POS_CV` defaults are calibrated by empirical 68.3% coverage (`|actual - adjusted_proj| / adjusted_proj`) across 12 completed weeks rather than early small-sample estimates:

| Position | Starter-Weeks | Early 4-Week CV | Empirical Coverage on Old CV | Calibrated 12-Week CV |
|---|---:|---:|---:|---:|
| QB | 275 | 0.45 | 57.5% (under-dispersed) | **0.57** |
| RB | 321 | 0.54 | 64.8% | **0.58** |
| WR | 320 | 0.68 | 70.6% | **0.66** |
| TE | 164 | 0.82 | 79.9% (over-dispersed) | **0.70** |
| K | 156 | 0.64 | 73.1% | **0.56** |
| DEF | 142 | 0.82 | 60.6% (under-dispersed) | **0.92** |

Additional empirical findings encoded into the defaults (12-week pooled bias plus an early 4-week Weeks 1-4 feature-screening study):
- **Provider x ruleset bias dominates clever overlays (12-week pooled):** Raw QB projections ran `-5.23` pts/week high across all 12 logged weeks (`12 / 12` weeks improved by a `-5.0` shift, cutting all-player MAE from `5.910` to `5.677`) due to an omitted interception penalty.
- **Commercial projections already price in Vegas for offense (early 4-week study):** Applying offensive Vegas game-script multipliers degraded MAE (`5.880 -> 5.933`, SE `0.031`). Default weight is `0.0`.
- **Low-SNR positions need shrinkage (12-week check):** Across 12 weeks, raw DEF MAE (`5.889`) still trailed a flat league mean (`5.630`), and K raw MAE (`4.361`) barely edged a flat mean (`4.411`), confirming heavy shrinkage for K/DEF.
- **Defense opponent implied total showed signal (early 4-week study):** Opponent implied team total correlated `-0.33` with realized DEF points (`n = 64`), improving leave-one-out DEF MAE from `5.32` to `4.71` when combined with team totals.
- **Lineup variance optimization was within noise at small N (early 4-week study):** Over 48 team-weeks, risk-seeking vs. risk-averse adjustments changed lineups in 15/48 cases and shifted average rank within sampling noise; max expected points remains the default objective.

## New Season-Management Modules

- **Live ESPN v3 Importer (`adapters/espn_live.py`) & FAAB Planner (`waiver_contingency.build_faab_waiver_plan`):** Run `ff-engine dashboard --espn-league <league_id> --out report.html` on public ESPN leagues (or pass a runtime `cookie_header` programmatically for private leagues), translate Dual-Flex and OP roster rules into `wildcardEligible`, and compute budget-paced FAAB contingency ladders.
- **Multi-Week Season Strategy (`season_strategy.py`):** Adds 2-week rolling Monday Night and 4-week bye-horizon lookahead (`evaluate_multiweek_lookahead`), Superflex / multi-QB Wildcard deficit detection (`detect_superflex_qb_deficit`), playoff-window DEF/K hold vs. 1-week rental classification (`classify_playoff_stream_hold`), and a four-factor DP trade evaluator (`evaluate_trade_proposal`).
- **Pre-Kickoff Snapshot & Audit CLI (`snapshot_audit.py`, `ff-engine audit`):** Writes SHA-256 provenanced pre-kickoff snapshots, rejects post-kickoff overwrite contamination (`captured_at >= first_kickoff`), checks multi-week adoption rules, and calibrates league-specific 68.3%-coverage volatility tables (`fit_coverage_volatilities`).

## Honest Limitations

- **Experimental decision-support library, not a guaranteed edge:** Real-world football outcomes carry extreme weekly variance (`CV = 0.56` to `0.92`). Twelve weeks is enough to detect large structural scoring biases and calibrate first-order positional spread, not to prove subtle second-order feature weights.
- **Synthetic benchmarks verify engineering, not NFL accuracy:** The offline `synthetic` adapter tests solver exactness, zero-leakage walk-forward plumbing, mean preservation, and correlation mechanics. It does not substitute for prospective out-of-sample NFL tracking.
- **One-factor team copula approximation:** Modeling a single own-team offensive factor induces mild positive correlation between same-team WRs, whereas target competition in real games pushes WR-WR teammate correlation closer to zero.
- **Plug-in DEF tier scenario:** Scoring nonlinear defense points-allowed and yards-allowed tiers at projected mean inputs is labeled as a scenario rather than an expected band value.
- **Read-only by design:** This library computes forecasts, optimal lineups, waiver priority chains, and rank distributions. It does not submit transactions or mutate external fantasy platforms.

## License

MIT. See [LICENSE](LICENSE).
