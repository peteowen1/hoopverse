# `hoopverse` — Home

Strictly causal, 100% market-free **Men's NBA & Women's WNBA** ratings, Dual-Track Shot xPts, EPV, Structural WP/WPA, match prediction, and player-prop modeling engine built on free `sportsdataverse-data` (`hoopR` + `wehoop`) parquets.

- **Data caches (out of git):** `C:\dev\local_odds_cache\nba\` (**26 seasons `2002–2027`**, `860k` player-box rows + `487k` cached `2015–2027` 5-on-5 stints) & `C:\dev\local_odds_cache\wnba\` (**25 seasons `2002–2026`**, `135k` player-box rows + `75k` cached `2016–2026` 5-on-5 stints).
- **Key Docs:** [`ARCHITECTURE.md`](ARCHITECTURE.md) | [`DATA_DICTIONARY.md`](DATA_DICTIONARY.md) | [`research-experiments-log.md`](research-experiments-log.md) | [`DECISIONS.md`](DECISIONS.md) | [`NEXT-STEPS.md`](NEXT-STEPS.md) | [`../model-card.json`](../model-card.json)
- **Quick commands:**
  - Tests: `PYTHONPATH=src python -m pytest -v`
  - NBA match & player-prop multi-cut benchmark: `python scripts/benchmark_oos.py`
  - Full `v4.0` NBA + WNBA xRAPM Match & Props locked OOS benchmark: `python scripts/benchmark_v4_full.py`
  - NBA + WNBA EPV, Shot xPts, Dual-Track WPA & offline closing-spread benchmark: `python scripts/benchmark_pbp_epv_wpa.py --league both`
  - Live NBA slate export: `python scripts/export_upcoming_nba.py --sync` (or `--offline`)
