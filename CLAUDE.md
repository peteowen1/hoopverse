# CLAUDE.md — `hoopverse` (NBA Player-Level, Ratings & Match Modeling)

`hoopverse` is Pete's strictly causal, 100% market-free NBA ratings, match-level, and player-level prop modeling repository built on free `sportsdataverse-data` NBA boxscores, schedules, rest/B2B/travel, 30-arena altitude, and live ESPN injury reports.

## Core Rules
- **Branch discipline:** Always commit on `dev` — never commit directly to `main`; merge via PR (never `--delete-branch`).
- **Data stays out of git:** All downloaded parquets and exported JSON slates live under `C:\dev\local_odds_cache\nba\` (gitignored; never commit `.parquet`, `.pkl`, or model caches).
- **Zero leakage & market-free:** Every team rating, player impact rating, minutes/usage/per-minute rate, position-aware teammate-absence redistribution, opponent positional defense, rest/travel/altitude feature, and OOF game-script feed MUST be computed strictly from games with `game_date < as_of_date`, with zero bookmaker/Betfair inputs.
- **Train/serve parity:** Match model uses zero post-hoc starter flags; Player Props explicitly separate `mode="confirmed"` (T-30m) and `mode="pre_lineup"` (T-24h, strictly invariant to post-hoc `is_starter`).
- **Honest OOS benchmarking:** Fit hyperparameters strictly on `2024–2025` expanding walk-forward CV (`Train <= 2025`), verify on locked `2026` + untouched `2027` confirmation holdout, and keep `oos_proven: false` on live exports until benchmarked against closing market odds.

## Package Layout
- `src/hoop_py/constants.py` — Canonical `NBA_30` filter (excludes All-Star exhibitions), 30-arena lat/lon/elevation/tz registry, Haversine travel helper, Dean Oliver possessions & 48-min OT pace normalizer, position buckets (`G`/`F`/`C`).
- `src/hoop_py/ingest.py` — Atomic `sportsdataverse-data` NBA parquet downloader & local cache loader (`C:\dev\local_odds_cache\nba\`).
- `src/hoop_py/ratings.py` — Multi-RHS Cholesky two-horizon (`28d`/`150d`) opponent-adjusted Team Ridge solver (ORtg, DRtg, Pace, Four Factors, 3P-luck, posterior SE) + causal Bayesian Player Impact (`hoop_impact`) & pre-tipoff active/missing roster aggregator.
- `src/hoop_py/match_model.py` — Antisymmetric zero-intercept Margin Ridge + physics-offset Total Ridge + heteroscedastic margin SD + calibrated Moneyline/Spread/Total probabilities & expanding OOF game-script generator.
- `src/hoop_py/player_props.py` — Vectorized two-stage `Minutes × Rate` + Shot-Volume/Efficiency physics + position-aware injury redistribution + Hybrid Physics Ridge / `0.50x` LightGBM Residual + coherent PRA blend + calibrated Negative Binomial / Heteroscedastic Normal heads.
- `src/hoop_py/live.py` — Live ESPN NBA injury fetcher and train/serve-parity upcoming slate scorer.
- `scripts/benchmark_oos.py` — Multi-cut OOS scorecard (`2026` locked, `2027` confirmation, T-30m & T-24h, calibration buckets, outlier audit).
- `scripts/export_upcoming_nba.py` — Daily upcoming slate JSON exporter (`upcoming_nba_slate.json`).
- `tests/` — Pytest suite (`PYTHONPATH=src python -m pytest -v`).
- `model-card.json` & `docs/` — Ecosystem model card, `ARCHITECTURE.md`, `DATA_DICTIONARY.md`, `research-experiments-log.md`, `DECISIONS.md`, `NEXT-STEPS.md`.
