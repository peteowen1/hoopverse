# `hoopverse` — Data Dictionary (`v3.0`, NBA & WNBA)

All cached datasets live strictly outside git at `C:\dev\local_odds_cache\nba\` (Men's NBA) and `C:\dev\local_odds_cache\wnba\` (Women's WNBA).

## 1. Raw Ingested Parquets (`src/hoop_py/ingest.py`)

| File Pattern | Grain | Notes |
|---|---|---|
| `{nba,wnba}_player_box_all.parquet` | `(game_id, athlete_id)` | Full ESPN player boxscores (`2023–2027` NBA; `2022–2026` WNBA). |
| `{nba,wnba}_team_box_all.parquet` | `(game_id, team_abbreviation)` | Team boxscores & Four Factors inputs. `sc_poss` is second-chance possessions (median ~12); `clean_team_box()` computes symmetric Dean Oliver possessions instead. |
| `{nba,wnba}_schedule_all.parquet` | `game_id` | Schedules, OT `status_period`, `neutral_site`, `venue_address_city`, `notes_headline`. |
| `play_by_play_{year}.parquet` | `(game_id, order_index)` | 170-column ESPN PBP (`2.74M` NBA plays `2023–27`; `561k` WNBA plays `2022–26`), with spatial coordinates, shot family/modifiers, possession IDs, and actor IDs. Contains `home_team_spread` used **strictly offline** for closing-market X-ray benchmarks (never as model inputs). |

## 2. Derived Causal Ratings (`src/hoop_py/ratings.py`)

- **Team Ratings:** Two-horizon (`28d`/`150d`) opponent-adjusted Ridge `ortg`, `drtg`, `net`, `pace_48` (48m NBA / 40m WNBA), Four Factors (`efg`, `tov`, `orb`, `ftr` off & def), `fg3_luck_{off,def}`, and `rating_se_slow`.
- **Player Impact & Roster:** Causal `hoop_impact` (`0.72 * box_impact_p48 + 0.28 * pm_impact_p48`), `active_roster_impact`, `missing_team_impact`, `missing_star_impact`, `roster_continuity`.

## 3. Derived Play-by-Play, EPV & WPA Tables (`pbp.py`, `epv.py`, `wpa.py`)

| Column / Table | Definition |
|---|---|
| `pre_home_score`, `pre_away_score`, `pre_margin_home` | Strictly pre-event scoreboard via within-game `shift(1)` (row 0 = `0-0`). |
| `t_rem_eff`, `is_ot`, `home_poss_sign` | Effective remaining clock (`2880..0` NBA / `2400..0` WNBA; `300..0` OT) and possessing-team sign (`+1/-1/0`). |
| `poss_pts_remaining` | Exact remaining offensive points scored in `(game_id, possession_number)` from play `i` onward. |
| `p_make_geo_oof`, `xpts_geo_oof` | Track A player-blind shot make probability & expected points (zero `is_assisted`/`is_blocked`/`is_and_one`). |
| `p_make_full`, `xpts_full` | Track B causal pre-match shooter-aware shot make probability & expected points. |
| `epv_geo` | Track A player-blind Expected Possession Value from pre-event possession state. |
| `player_epv_ledger` | Season player decomposition: `epv_shooting`, `epv_shot_creation`, `epv_playmaking`, `epv_rebounding`, `epv_defense`, `epv_total`, `epv_per_game`. |
| `wp_neutral`, `wp_full` | Dual-Track structural Win Probability (`0.5 * home_poss_sign * epv_geo` alternating-possession shift; mirrored & monotone-constrained). |
| `player_wpa_ledger` | Season player clutch ledger: `wpa_neutral`, `wpa_full`, `wpa_clutch` (`LI >= 2.0`), `wpa_per_game`, `avg_li`. |
