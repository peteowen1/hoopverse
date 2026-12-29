# `hoopverse` — Next Steps

1. **Re-benchmark `v5.0` Player Props against Locked `2025` Betfair Historic Closing Prices (in `C:\dev\betting`):** Score `v5.0` (Rotation-Only & `T-60m` Conservation-of-Possessions Shares + Bio/Age + Official Per-Game Hustle + `nbinom_het` — `-0.056` pts MAE / `-0.088` PRA MAE over `v4.0`!) against locked `2025` `betfair_nba_props_2024_2026.parquet` (`v4.0` already flipped `0% SB` to `+1.99%`).
2. **Wire Live T-30m Confirmed Starting-5 Feed (`live.py`):** Because `T-30m` confirmed active/inactive rosters drove the real tight-overround edge on Betfair `MATCH_ODDS` (`+2.45%` 2024 / `+3.40%` 0% SB 2025–26) while `T-60m` pre-warmup reports still miss `QUESTIONABLE` rulings, wiring an official T-30m confirmed starting-5 feed is the single highest-leverage live betting bridge.
3. **Add Official `nba_stats_shooting` Closest-Defender Distance & `nba_stats_game_matchups` into Shot `xpts_geo` v2:** Use the free `sportsdataverse-data` `nba_stats_shooting` and `nba_stats_game_matchups` releases to enrich Shot xPts and defensive matchup adjustments.
4. **Merge `v5.0` PR (`dev -> main`)** once reviewed (never pass `--delete-branch`).
