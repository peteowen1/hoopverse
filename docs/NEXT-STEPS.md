# `hoopverse` — Next Steps

1. **Feed causal PBP EPV & `pts_oe` player ratings into `match_model.py` & `player_props.py`:** Offline closing-spread market-residual X-ray showed `roster_imp_diff` (`r = +0.259` NBA, `+0.351` WNBA) and `phys_margin_fast` (`r = +0.212` NBA, `+0.379` WNBA) are the #1 remaining gaps vs closing Vegas spreads — replacing pure box-score impact with causal PBP EPV/shooting-quality ratings should close a large share of NBA's `+0.0076` LL gap!
2. **Pull deeper historical seasons (`2018–2022`):** Run `sync_league_data("nba", seasons=range(2018, 2028), include_pbp=True)` outside the sandbox for 10 full seasons of NBA data and reduced Total era-drift bias.
3. **Wire `upcoming_nba_slate.json` into `C:\dev\betting`:** Add a shadow-logged NBA/WNBA match & player-prop pricer in `betting` against Sportsbet / AU bookie lines (`oos_proven: false` until live CLV or Betfair Basketball closing lines verify edge).
4. **Add stint-level lineup on/off RAPM** from `sub_in_player_id` / `sub_out_player_id` already present in our local NBA & WNBA PBP parquets!
5. **Merge `dev -> main` via PR** once Pete reviews `v3.0` (never pass `--delete-branch`).
