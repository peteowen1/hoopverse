# CLAUDE.md — `hoopverse` (NBA Player-Level & Injury Redistribution Modeling)

`hoopverse` is Pete's strictly causal NBA player-level and match-level modeling repository built on free NBA player/team boxscore, schedule, rest/back-to-back, arena altitude, and official injury report data.

## Core Rules
- **Branch discipline:** Always commit on `dev` — never commit directly to `main`; merge via PR (never `--delete-branch`).
- **Data stays out of git:** All downloaded parquets live under `C:\dev\local_odds_cache\nba\` (gitignored; never commit `.parquet`, `.pkl`, or model caches).
- **Zero leakage:** Every player minutes/usage/per-minute-rate, teammate-absence redistribution, team pace/ORtg/DRtg, rest/B2B, and altitude feature MUST be computed strictly from games with `game_date < as_of_date`.
- **Honest OOS benchmarking:** Fit hyperparameters strictly on pre-holdout seasons (`<= 2024–25`), evaluate strictly out-of-sample on locked `2025–26` / `2026–27` seasons for Player Props (Points, Rebounds, Assists, 3PM, PRA at 0% Sportsbet / AU bookie pricing) and Team Totals / Spreads (at real 6% Betfair AU commission once Basketball Betfair Historic is added).

## Package Layout
- `src/hoop_py/ingest.py` — Free NBA player boxscore, team boxscore, and schedule downloader (`C:\dev\local_odds_cache\nba\`).
- `src/hoop_py/player_props.py` — Strictly causal NBA player projection engine (Minutes × Per-Minute Rate for Points, Rebounds, Assists, 3PM, PRA) with teammate-out usage/minutes redistribution, pace, opponent positional defense, rest/back-to-back fatigue, and Denver/Utah altitude.
- `src/hoop_py/match_model.py` — Strictly causal player-aggregated NBA Spread & Total Points model.
- `tests/` — Fast offline pytest suite (`PYTHONPATH=src python -m pytest -q`).
