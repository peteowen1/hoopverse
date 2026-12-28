# `hoopverse` — Next Steps

1. **Pull deeper historical seasons (`2018–2022`):** Run `python -c "from hoop_py import sync_nba_data; sync_nba_data(seasons=range(2018, 2028))"` outside the sandbox so `hoopverse` has 10 full NBA seasons for multi-season expanding walk-forward refits and reduced Total era-drift bias.
2. **Wire `upcoming_nba_slate.json` into `C:\dev\betting`:** Add a shadow-logged NBA player-prop & match pricer in `betting` reading `C:\dev\local_odds_cache\nba\upcoming_nba_slate.json` against Sportsbet / AU bookie NBA lines (`oos_proven: false` until live CLV / historical closing odds verify edge).
3. **Enable free Basketball (Basic Plan) on Betfair Historical Data:** Once enabled at `historicdata.betfair.com`, pull `2024–2026` NBA `MATCH_ODDS` / `HANDICAP` / `COMBINED_TOTAL` via `oddsdata::bf_historic_*` and run full Market-Residual Regression + 6.0% AU Betfair commission ROI benchmark.
4. **Upgrade Player Impact to Stint-Level PBP xRAPM:** Ingest `espn_nba_pbp` parquets for true stint-level regularized adjusted plus-minus and exact teammate-specific on/off usage elasticity.
5. **Merge `dev -> main` via PR** once Pete reviews `v2.0` (never pass `--delete-branch`).
