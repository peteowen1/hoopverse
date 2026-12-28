# `hoopverse` — Home

Strictly causal, 100% market-free **Men's NBA & Women's WNBA** ratings, Dual-Track Shot xPts, EPV, Structural WP/WPA, match prediction, and player-prop modeling engine built on free `sportsdataverse-data` (`hoopR` + `wehoop`) parquets.

- **Data caches (out of git):** `C:\dev\local_odds_cache\nba\` (`2023–2027`, `2.74M` PBP plays) & `C:\dev\local_odds_cache\wnba\` (`2022–2026`, `561k` PBP plays).
- **Key Docs:** [`ARCHITECTURE.md`](ARCHITECTURE.md) | [`DATA_DICTIONARY.md`](DATA_DICTIONARY.md) | [`research-experiments-log.md`](research-experiments-log.md) | [`DECISIONS.md`](DECISIONS.md) | [`NEXT-STEPS.md`](NEXT-STEPS.md) | [`../model-card.json`](../model-card.json)
- **Quick commands:**
  - Tests: `PYTHONPATH=src python -m pytest -v`
  - NBA match & player-prop multi-cut benchmark: `python scripts/benchmark_oos.py`
  - NBA + WNBA EPV, Shot xPts, Dual-Track WPA & offline closing-spread benchmark: `python scripts/benchmark_pbp_epv_wpa.py --league both`
  - Live NBA slate export: `python scripts/export_upcoming_nba.py --sync` (or `--offline`)
