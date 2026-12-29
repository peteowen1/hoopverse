# `hoopverse` — Next Steps

1. **Re-benchmark `v6.0` Player Props & Match against Locked `2025` Betfair Historic Closing Prices (in `C:\dev\betting`):** Score `v6.0` (Luck-Adjusted xRAPM + DARKO Per-Stat Optimal Decay Half-Lives) against locked `2025` `betfair_nba_props_2024_2026.parquet` and `MATCH_ODDS` (`v5.0` hit `6.623` MAE confirmed / `6.636` honest `pre_lineup`, `+2.45%` / `+2.46%` exB `+1.31%` @ 0% SB proxy).
2. **Wire Live `T-30m` Confirmed Starting-5 Feed (`live.py`):** Because `T-30m` confirmed active/inactive rosters drive the real tight-overround edge on Betfair `MATCH_ODDS` while `T-60m` pre-warmup reports still miss `QUESTIONABLE` rulings, wiring an official T-30m confirmed starting-5 feed is the single highest-leverage live betting bridge.
3. **Archive Real Daily AU Bookmaker / Sportsbet Player Prop Lines (in `C:\dev\betting`):** Replace the 0%-commission Betfair proxy with true archived Sportsbet lines for `Points`, `Rebounds`, `Assists`, `3PM`, `PRA` to unlock `oos_proven = true` promotion.
4. **Closest-Defender Distance (`nba_stats_shooting`) into Shot `xpts_geo` v2:** Optional spatial upgrade to Track A Shot Expected Points.
