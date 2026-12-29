# CLAUDE.md — `hoopverse` (Men's NBA & Women's WNBA Ratings, EPV, WPA, Match & Player Props)

`hoopverse` is Pete's strictly causal, 100% market-free basketball modeling repository supporting **both Men's NBA (`2002–2027`, 48 min) and Women's WNBA (`2002–2026`, 40 min)** on free `sportsdataverse-data` (`hoopR` + `wehoop`) boxscores, schedules, play-by-play, 30+19 historical/active arena registries, and live ESPN injury reports.

## Core Rules
- **Branch discipline:** Always commit on `dev` — never commit directly to `main`; merge via PR (never `--delete-branch`).
- **Data stays out of git:** All downloaded parquets and exported JSON slates live under `C:\dev\local_odds_cache\{nba,wnba}\` (gitignored; never commit `.parquet`, `.pkl`, or model caches).
- **Zero leakage & market-free:** Every team rating, player impact, player-prop feature, causal shooter skill, and OOF match-strength feed MUST use strictly `game_date < as_of_date`, with zero market prices as inputs. ESPN `home_team_spread` in PBP is used **strictly offline** for closing-market benchmarking only.
- **Pre-event PBP & Dual-Track convention (Playbook §11):** Derive pre-event scoreboard strictly via within-game `shift(1)` (never raw post-event `home_score`/`away_score`). Keep `is_assisted`, `is_blocked`, and `is_and_one` strictly out of `xpts_geo`. Use `epv_geo` as the sole canonical EPV rating ledger and `wp_neutral` for fair clutch WPA attribution.
- **Train/serve parity:** Match model uses zero post-hoc starter flags; Player Props explicitly separate `mode="confirmed"` (T-30m) and `mode="pre_lineup"` (T-24h).

## Package Layout
- `src/hoop_py/constants.py` — `NBA_30` (48m) & `WNBA_TEAMS` (40m) registries, arena geo/elevation/tz tables, Dean Oliver possessions, OT-normalized pace & minutes.
- `src/hoop_py/ingest.py` — Atomic `sportsdataverse-data` downloader & schema-safe loaders for NBA/WNBA boxscores, schedules, PBP, `player_core` bio/age/draft, official `game_hustle`, and hourly timestamped `injury_report` parquets.
- `src/hoop_py/bio_aging.py` — Exact zero-leakage biological age & draft-pick bio table (`99.9%` NBA / `99.2%` WNBA DOB coverage), DARKO delta-method aging curves & centered rookie draft priors, and strictly causal per-game official NBA hustle ratings (`hustle_def_pm`, `hustle_screen_pm`, `hustle_boxout_pm`).
- `src/hoop_py/injuries.py` — Strict pre-tipoff (`report_datetime <= tipoff_et - lead_minutes`) official NBA injury report parser (`2019–2027`, `1.44M` rows), empirically calibrated status play probabilities, and zero-lookahead pre-tipoff team roster strength aggregator.
- `src/hoop_py/ratings.py` — Multi-RHS Cholesky two-horizon (`28d`/`150d`) opponent-adjusted Team Ridge + causal Bayesian Player Impact (`hoop_impact`) & roster aggregator.
- `src/hoop_py/rapm.py` — 5-on-5 PBP stint reconstruction (`r = 0.999` vs boxscore minutes), causal per-game PBP EPV ratings, bi-weekly warm-started sparse-CG Bayesian Offensive/Defensive xRAPM (`xrapm_off`, `xrapm_def`, `xrapm_net`), and pre-tipoff team xRAPM roster aggregator.
- `src/hoop_py/match_model.py` — Antisymmetric Margin Ridge (wired with causal team xRAPM) + recency-weighted physics-offset Total Ridge + heteroscedastic margin SD + calibrated Moneyline/Spread/Total probabilities.
- `src/hoop_py/player_props.py` — Vectorized two-stage `Minutes × Rate` with Hierarchical EB shrinkage (`fast -> slow -> career -> prior`), **Rotation-Only / T-60m Conservation-of-Possessions Team Shares** (`min/usg/pts/ast/reb/fg3a` shares), Bio/Age + Hustle (`boxout`, `opp_hustle_def`), PBP EPV + xRAPM, position-aware injury redistribution, Hybrid Ridge/`0.50x` LGBM, and player-specific heteroscedastic Negative Binomial (`nbinom_het`) / `HetNorm` heads.
- `src/hoop_py/pbp.py` — Pre-event PBP parser, possession remaining-points target, spatial shot geometry, and offline closing-spread loader.
- `src/hoop_py/epv.py` — Dual-Track Shot Expected Points (`xpts_geo` + `xpts_full`), canonical `epv_geo`, and 5-pillar Player EPV Credit Ledger.
- `src/hoop_py/wpa.py` — Dual-Track Structural Win Probability (`wp_neutral` + `wp_full` with `0.5 * EPV` alternating-possession physics, exact mirror symmetry & monotonicity) and Fair Clutch WPA Ledger.
- `src/hoop_py/live.py` & `scripts/export_upcoming_nba.py` — Live ESPN injury fetcher and upcoming slate exporter (`upcoming_nba_slate.json`).
- `scripts/benchmark_oos.py`, `scripts/benchmark_pbp_epv_wpa.py`, `scripts/benchmark_v4_full.py` & `scripts/benchmark_v5_full.py` — Full multi-cut OOS benchmarks across NBA & WNBA.
- `tests/` — Pytest suite (`PYTHONPATH=src python -m pytest -v`).
