# `hoopverse` — Home

Strictly causal, 100% market-free **Men's NBA & Women's WNBA** ratings, Dual-Track Shot xPts, EPV, Structural WP/WPA, match prediction, and player-prop modeling engine built on free `sportsdataverse-data` (`hoopR` + `wehoop`) parquets.

- **Data caches (out of git):** `C:\dev\local_odds_cache\nba\` (**26 seasons `2002–2027`**, `860k` player-box, `488k` 5v5 xPts stints, `13k` bio/age/draft, `273k` official per-game hustle logs `2016–2027`, `254k` Second Spectrum off/def game matchups `2018–2027`, `1.44M` hourly official NBA injury reports `2019–2027`, `44k` official NBA referee crew assignments `2016–2027`, `1,013` official coach timeout habit rows `2016–2026`) & `C:\dev\local_odds_cache\wnba\` (**25 seasons `2002–2026`**, `135k` player-box, `75k` 5v5 xPts stints, `4.2k` bio/age/draft).
- **Key Docs:** [`ARCHITECTURE.md`](ARCHITECTURE.md) | [`DATA_DICTIONARY.md`](DATA_DICTIONARY.md) | [`research-experiments-log.md`](research-experiments-log.md) | [`DECISIONS.md`](DECISIONS.md) | [`NEXT-STEPS.md`](NEXT-STEPS.md) | [`../model-card.json`](../model-card.json)
- **Quick commands:**
  - Tests: `PYTHONPATH=src python -m pytest -v`
  - Full `v9.0` Ecosystem Builder (10k-trial Season/Playoff/Lottery Sim, Referees, Coaches/ATO, Half-Court/Transition & xReb, 2-Man Synergy): `python scripts/build_v9_ecosystem.py`
  - Publish all 9 Basketball Parquets to Cloudflare R2 (`inthegame-data/basketball/`): `python scripts/publish_r2_basketball.py`
  - Live `v9.0` NBA T-30m/T-18m slate export + shadow CLV log: `python scripts/export_upcoming_nba.py` (add `--sync` to refresh 2027 parquets, or `--offline`)
  - NBA match & player-prop multi-cut benchmark: `python scripts/benchmark_oos.py`
  - Full `v8.0` 3-Family Props (`Ridge+LGBM+CatBoost`), `Normal-Gamma`/`NegBinHet` & OOS Logit-Blend Alpha Benchmark: `python scripts/benchmark_v8_full.py`
  - NBA & WNBA `v8.0` DerSimonian–Laird `xShot`, Joint Passer Shot-Quality & 5v5 Gravity/Deterrence Skill Models: `python scripts/build_skill_ratings.py`
  - Full `v7.0` Zero-Hand-Picked-Weights Empirical Overhaul Locked OOS Benchmark + Calibration Audit: `python scripts/benchmark_v7_full.py`
  - Full `v6.0` NBA + WNBA Luck-Adjusted xRAPM, DARKO Opt-HL Props & Per-Cut Calibration Audit: `python scripts/benchmark_v6_full.py`
  - Full `v5.0` NBA + WNBA xRAPM, Bio/Hustle, T-60m Injury Parity & Conservation Props locked OOS benchmark: `python scripts/benchmark_v5_full.py`
  - Full `v4.0` NBA + WNBA xRAPM Match & Props locked OOS benchmark: `python scripts/benchmark_v4_full.py`
  - NBA + WNBA EPV, Shot xPts, Dual-Track WPA & offline closing-spread benchmark: `python scripts/benchmark_pbp_epv_wpa.py --league both`
  - Live `v7.0` NBA T-30m slate export + shadow CLV log: `python scripts/export_upcoming_nba.py` (add `--sync` to refresh 2027 parquets, or `--offline`)
  - NBA & WNBA `v7.0` leaderboards export (`.json`/`.csv` out of git): `python scripts/export_v7_leaderboards.py`
