# Contributing

Contributions that strengthen mathematical rigor, test coverage, or provider adapter ergonomics are welcome.

## Design Rules

1. **Zero runtime dependencies:** The core package under `src/ff_engine/` must remain 100% Python 3.10+ standard library.
2. **Pure math core:** Modules outside `src/ff_engine/adapters/` must not perform network I/O, mutate global `random` state, or read environment variables.
3. **Honest missingness:** Never silently coerce missing forecasts or null stat components to `0.0`. Preserve `None` and report missing fields explicitly.
4. **Evidence over heuristics:** Any new calibration feature should default to `0.0` weight (shadow mode) until validated out-of-sample via expanding-window walk-forward evaluation.
5. **Public hygiene:** Never commit personal league IDs, private credentials, local machine paths, or copyrighted third-party projection dumps.

## Running Checks Locally

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
python3 scripts/hygiene_check.py
PYTHONPATH=src python3 -m ff_engine demo --seed 42 --sims 2000
PYTHONPATH=src python3 -m ff_engine backtest --weeks 8 --seed 42 --sims 500
```
