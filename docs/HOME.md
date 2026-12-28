# `hoopverse` — Home

NBA player-level prop, injury-redistribution, and rest/altitude match modeling built on free `sportsdataverse` NBA data (`2023–2027`).

- **Primary target markets:** NBA Player Props on Sportsbet / AU bookies at 0% commission (`Points`, `Rebounds`, `Assists`, `3-Pointers Made`, `PRA`), plus Team Spreads/Totals once Basketball Betfair Historic is enabled.
- **Data cache (out of git):** `C:\dev\local_odds_cache\nba\` (`nba_player_box_all.parquet`, `nba_team_box_all.parquet`, `nba_schedule_all.parquet`).
- **Quick run:** `PYTHONPATH=src python -m pytest -q`
