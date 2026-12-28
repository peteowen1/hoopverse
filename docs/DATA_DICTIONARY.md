# `hoopverse` — Data Dictionary

All cached datasets live outside git at `C:\dev\local_odds_cache\nba\`.

## 1. Raw Ingested Parquets (`src/hoop_py/ingest.py`)

| File | Grain | Key Columns |
|---|---|---|
| `nba_player_box_all.parquet` | `(game_id, athlete_id)` | `season`, `season_type` (`2`=Reg, `3`=Playoffs, `5`=Play-In), `game_date`, `athlete_id`, `athlete_display_name`, `athlete_position_abbreviation`, `team_abbreviation`, `opponent_team_abbreviation`, `home_away`, `starter`, `did_not_play`, `reason`, `minutes`, `points`, `rebounds`, `offensive_rebounds`, `defensive_rebounds`, `assists`, `steals`, `blocks`, `turnovers`, `fouls`, `plus_minus`, `field_goals_{made,attempted}`, `three_point_field_goals_{made,attempted}`, `free_throws_{made,attempted}` |
| `nba_team_box_all.parquet` | `(game_id, team_abbreviation)` | Team scoring, Four Factors inputs (`field_goals_*`, `three_point_*`, `free_throws_*`, `offensive_rebounds`, `defensive_rebounds`, `total_turnovers`). Note: ESPN's `sc_poss` is **second-chance possessions** (median ~12), NEVER game possessions — `clean_team_box()` computes symmetric Dean Oliver possessions instead. |
| `nba_schedule_all.parquet` | `game_id` | `game_date`, `game_date_time`, `home_abbreviation`, `away_abbreviation`, `status_type_completed`, `status_period` (`4`=48m, `5`=1OT 53m, `6`=2OT 58m), `neutral_site`, `venue_address_city`, `notes_headline` |

## 2. Derived Causal Ratings (`src/hoop_py/ratings.py`)

| Column | Table | Definition (strictly `< game_date`) |
|---|---|---|
| `ortg_{fast,slow}`, `drtg_{fast,slow}`, `net_{fast,slow}` | `team_ratings` | Two-horizon (`28d` / `150d`) opponent-adjusted Ridge Offensive/Defensive/Net Rating (pts per 100 Dean Oliver possessions) with season-boundary carryover |
| `pace_{fast,slow}` | `team_ratings` | Opponent-adjusted symmetric possessions per 48 minutes |
| `efg_{off,def}`, `tov_{off,def}`, `orb_{off,def}`, `ftr_{off,def}` | `team_ratings` | Opponent-adjusted slow-horizon Dean Oliver Four Factors |
| `fg3_luck_{off,def}` | `team_ratings` | 30-day team 3P% and opponent 3P% allowed minus league mean (`0.363`) for shooting-luck reversion |
| `rating_se_slow` | `team_ratings` | Posterior epistemic SE from inverse normal-equation diagonal |
| `hoop_impact` | `player_impact` | Causal Bayesian player impact per 48 min (`0.72 * box_impact_p48 + 0.28 * pm_impact_p48`, shrunk toward replacement `-2.2`) |
| `active_roster_impact` | `team_roster` | Expected-minutes-weighted `hoop_impact` of active players |
| `missing_team_impact`, `missing_star_impact` | `team_roster` | Total and single-player max VORP-above-replacement lost from absent/injured rotation players |
| `roster_continuity` | `team_roster` | Share (`0..1`) of team's recent 8-game rotation minutes active today |

## 3. Derived Match & Player Prop Features (`match_model.py`, `player_props.py`)

- **Match Features (`NBA_MARGIN_FEATS`, `NBA_TOTAL_FEATS`):** Antisymmetric home-minus-away differentials (`phys_margin_{slow,fast}`, Four Factors net diffs, `fg3_luck_*_diff`, `b2b_diff`, `g3in4_diff`, `rest_diff`, `travel_log_diff`, `away_at_altitude`, `roster_imp_diff`, `miss_imp_diff`, `miss_star_diff`, `cont_diff`, `hca_flag`) and symmetric sums anchored on exact `phys_total_slow`.
- **Player Prop Features:** OT-normalized `minutes_48` EWMAs (`fast/slow/career`), `min_sd_slow`, `days_since_player_last`, `returning_from_absence`, minutes-weighted per-minute stat/volume rates (`fga_pm`, `fg3a_pm`, `fta_pm`, `oreb_pm`, `dreb_pm`, `usg_pm`, `foul_pm`), shrunk shooting efficiencies (`fg2/fg3/ft_pct_shrunk`), physics rates (`phys_pts_pm`, `phys_fg3m_pm`, `pts_luck_resid`), position-aware (`G`/`F`/`C`) teammate-out redistribution (`missing_same_pos_{min,usg,reb,ast,fg3a,starters}`), opponent positional defense (`{prop}_opp_pos_allow`), and market-free match-model game script (`pred_team_pts`, `pred_abs_margin`, `st_x_blowout`).
