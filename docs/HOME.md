# `hoopverse` — Home

Strictly causal, 100% market-free NBA ratings, match prediction, and player-prop modeling engine built on free `sportsdataverse-data` parquets (`2023–2027`).

- **Primary target markets:** NBA Player Props on Sportsbet / AU bookies at 0% commission (`Points`, `Rebounds`, `Assists`, `3-Pointers Made`, `PRA`), plus Team Moneyline / Spreads / Totals once Basketball Betfair Historic is enabled.
- **Data cache (out of git):** `C:\dev\local_odds_cache\nba\` (`nba_player_box_all.parquet`, `nba_team_box_all.parquet`, `nba_schedule_all.parquet`, `upcoming_nba_slate.json`).
- **Key Docs:** [`ARCHITECTURE.md`](ARCHITECTURE.md) | [`DATA_DICTIONARY.md`](DATA_DICTIONARY.md) | [`research-experiments-log.md`](research-experiments-log.md) | [`DECISIONS.md`](DECISIONS.md) | [`NEXT-STEPS.md`](NEXT-STEPS.md) | [`../model-card.json`](../model-card.json)
- **Quick commands:**
  - Tests: `PYTHONPATH=src python -m pytest -v`
  - Full OOS multi-cut benchmark: `python scripts/benchmark_oos.py`
  - Live slate export: `python scripts/export_upcoming_nba.py --sync` (or `--offline`)
