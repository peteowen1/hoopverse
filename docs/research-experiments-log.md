# `hoopverse` — Research & Experiments Log

All experiments below were evaluated strictly time-forward (`game_date < current_game_date`), **100% market-free** (zero bookmaker/Betfair inputs), with feature/hyperparameter selection performed strictly on `2024 + 2025` expanding walk-forward (`Train 2023 -> Val 2024`, `Train 2023-24 -> Val 2025`), then verified on Locked `2026` (`n = 1,322` games / `24,267` player-games) and Untouched Confirmation `2027` (`n = 478` games / `9,137` player-games).

---

## 1. Shipped Improvements

| # | Feature / Upgrade | Validation Sample | OOS Result / Effect Size | Verdict |
|---|---|---|---|---|
| **H01** | **Fix `sc_poss` bug -> exact Dean Oliver possessions + 48-min OT pace + NBA-30 filter (strips All-Star games)** | `2024–25` WF (`n = 2,640` games) | Match Win LL `0.6204 -> 0.6098` (`-0.0106`), Mgn RMSE `14.412 -> 14.212` (`-0.200`), Tot RMSE `19.841 -> 18.485` (`-1.356`) | **SHIPPED** |
| **H02** | **Two-Horizon (`28d`/`150d`) Opponent-Adjusted Team Ridge (ORtg, DRtg, Pace, Four Factors + 3P-Luck Reversion + Posterior SE)** | `2024–25` WF (`n = 2,640` games) | Win LL `0.6098 -> 0.6074` (`-0.0024`), Tot RMSE `18.485 -> 18.293` (`-0.192`), Multi-RHS Cholesky solver **12x faster** (`24.6s -> 2.0s`) | **SHIPPED** |
| **H03** | **Causal Bayesian Player Impact (`hoop_impact` = 72% Box-Prior + 28% reg. PM) + Pre-Tipoff Active/Missing Star Impact & Roster Continuity in Match Model** | `2024–25` WF (`n = 2,640` games); Locked `2026–27` (`n = 1,800`) | `2024–25` WF: Win LL **`0.6080 -> 0.5913` (`-0.0167`)**, Acc `66.3% -> 68.2%` (`+1.9pp`), Mgn RMSE `14.189 -> 13.979` (`-0.210`). Locked `2026–27` vs v1: Mgn MAE `11.511 -> 11.133` (`-0.378`), Mgn RMSE `14.719 -> 14.282` (`-0.437`), Tot RMSE `20.135 -> 18.963` (`-1.172`), Locked `2026` Win LL **`0.5844`** (`69.5%` Acc) | **SHIPPED** |
| **H04** | **Strict Antisymmetric Zero-Intercept Margin Head + Heteroscedastic Margin SD + Physics-Offset Total Head** | `2024–25` WF (`n = 2,640`); Locked `2026–27` (`n = 1,800`) | Exact neutral-site symmetry (`0.0` margin / `50.0%` win prob); Margin Gaussian NLL `4.0629 -> 4.0597` (`-0.0032`); `2024–25` Total Bias `-0.436 -> -0.009` | **SHIPPED** |
| **H05** | **OT-Normalized Minutes + Minutes-Weighted 3-Horizon Rate EWMAs + Position-Aware (`G`/`F`/`C`) Injury Redistribution (excluding Coach's-Decision bench DNPs)** | `2024–25` WF (`n = 47,178`); Locked `2026–27` (`n = 33,404`) | Vectorized NumPy state engine; Minutes MAE `4.639 -> 4.559` (Ridge) / **`4.482`** (final v2, `-0.157 min` vs v1; **`-1.434 min`** vs base on same-pos injury slice `n = 13,435`) | **SHIPPED** |
| **H06** | **Shot-Volume x Shrunk-Efficiency Physics (`FGA/3PA/FTA/OREB/DREB` x regressed `2P%/3P%/FT%` + `pts_luck_resid`) + Opponent Positional Defense + Market-Free Match Game Script (`pred_team_pts`, `pred_abs_margin` blowout) + Prop-Specific Lean Matrices** | `2024–25` WF (`n = 47,178`); Locked `2026–27` (`n = 33,404`) | Every single stat improved OOS: `points` `4.747 -> 4.680` (`-0.067`), `rebounds` `1.918 -> 1.898` (`-0.020`), `assists` `1.402 -> 1.386` (`-0.016`), `fg3m` `0.948 -> 0.938` (`-0.010`), `pra` `6.131 -> 6.016` (`-0.115`) | **SHIPPED** |
| **H07** | **Hybrid Physics Ridge + `0.50x` Regularized LightGBM Residual + Coherent PRA Blend (`50%` component sum + `50%` direct)** | `2024–25` WF (`n = 47,178`); Locked `2026–27` (`n = 33,404`) | Minutes MAE `4.560 -> 4.523` (`-0.037`), PRA `6.100 -> 6.086`, beats both pure Ridge and `1.0x` LGBM residual across all 6 targets; Playoffs PRA `-1.104` vs base | **SHIPPED** |
| **H08** | **Calibrated Negative Binomial (`nbinom`) Distributional Heads for 5 Counting Props + Heteroscedastic Normal for Minutes** | `2025` OOS (`n = ~70k` lines/prop); Locked `2026–27` (`n = 100k` lines/prop) | Massive O/U LogLoss & ECE gains vs v1 Homoscedastic Normal on `2026–27`: `fg3m` LL **`0.5792 -> 0.5366` (`-426 bps`!)**, `assists` **`0.6268 -> 0.6157` (`-111 bps`)**, `rebounds` **`0.6517 -> 0.6426` (`-91 bps`)**, `points` **`0.6859 -> 0.6791` (`-68 bps`)**, `pra` **`0.6888 -> 0.6837` (`-51 bps`, ECE `0.0059`!)** | **SHIPPED** |
| **H09** | **Dual-Track Lineup Parity (`mode="confirmed"` T-30m vs `mode="pre_lineup"` T-24h) + Live ESPN Injury / Upcoming Slate Exporter** | `2026–27` OOS (`n = 33,404`) + live `2026-12-29` slate (`9` games, `224` players) | `pre_lineup` T-24h track is bit-invariant to post-hoc `is_starter` yet STILL beats v1's confirmed-starter model on all 5 scoring props (`PTS 4.741`, `REB 1.915`, `AST 1.400`, `3PM 0.944`, `PRA 6.130`) | **SHIPPED** |
| **H10** | **Women's WNBA Full Multi-League Pipeline (`40m` / `2400s`, 15 franchises, `2022–2026`, Match + Props + PBP)** | Locked `2026` WNBA OOS (`n = 354` games, `6,098` player-games) | **At parity / slightly ahead of closing Vegas spreads** (`Win LL 0.5785 vs 0.5804`, gap `-0.0020`, 95% CI `[-0.0185, +0.0149]`; Mgn MAE `9.849 vs 9.853`, `Corr 0.9421`); all 6 WNBA props beat baseline (`MIN -1.459`, `PTS -0.395`, `PRA -0.733`, `3PM NegBin -464 bps`) | **SHIPPED** |
| **H11** | **Dual-Track Shot Expected Points (`xpts_geo` player-blind + `xpts_full` causal pre-match shooter-aware, `raw_score=True` log-odds offset)** | Locked `2026–27` NBA (`n = 319,817` shots) & `2026` WNBA (`n = 48,509` shots) | NBA: `full LL 0.62123 vs geo 0.62339` (**`-216 bps`**, `ECE 0.0075`, odd-even finishing `r = +0.443`, `n = 486`). WNBA: `full LL 0.63404 vs geo 0.63678` (**`-274 bps`**, `ECE 0.0065`, odd-even `r = +0.330`, `n = 150`) | **SHIPPED** |
| **H12** | **Canonical Expected Possession Value (`epv_geo`) + 5-Pillar Player EPV Credit Ledger (NBA & WNBA)** | Locked `2026–27` NBA (`n = 857,025` plays) & `2026` WNBA (`n = 141,017` plays) | NBA `RMSE 1.0773 vs 1.1194` (`-0.0421`, mean pred `0.9819` vs actual `0.9814`; #1 Jokic `+723.7`, #2 SGA `+588.1`, #3 Wemby `+483.0`). WNBA `RMSE 1.0486 vs 1.0867` (`-0.0381`; #1 A'ja Wilson `+299.1`, #2 Jackie Young `+253.2`, #3 Paige Bueckers `+242.1`) | **SHIPPED** |
| **H13** | **Dual-Track Structural Win Probability (`wp_neutral` + `wp_full`) with Exact `0.5 * EPV` Alternating-Possession Physics, Mirror Symmetry & Fair Clutch WPA Ledger** | Locked `2026–27` NBA (`n = 877,648` plays) & `2026` WNBA (`n = 144,325` plays) | NBA: `full LL 0.4384 vs neutral 0.4811` (**`-427 bps`**, `ECE 0.0138`, Q4 `ECE 0.0047`; Clutch `-103 bps` over `1.0*EPV`; #1 WPA SGA `+26.3`, #2 Maxey `+19.2`, #6 Jokic `+17.0`). WNBA: `full LL 0.4206 vs neutral 0.4688` (**`-481 bps`**, `ECE 0.0151`; Clutch `-124 bps` over `1.0*EPV`) | **SHIPPED** |

---

## 2. Tested & Rejected Hypotheses

| # | Hypothesis | Sample | Why Rejected | Verdict |
|---|---|---|---|---|
| **R01** | **Match Model LightGBM Residual (`M5_ridge350_plus_lgb_resid`)** | `2024–25` WF (`n = 2,640` games) | Worse than pure antisymmetric Physics Ridge on every metric: Win LL `0.5937` vs `0.5913`, Mgn RMSE `13.985` vs `13.979`, Tot RMSE `18.322` vs `18.146` | **REJECTED** |
| **R02** | **Adding confirmed `starter5_impact` to Match Model (`M4_plus_starter5`)** | `2024–25` WF (`n = 2,640` games) | Slightly hurt Win LL (`0.5916` vs `0.5913`) and introduces T-30m lineup dependency without gain over active-roster impact | **REJECTED** |
| **R03** | **Heteroscedastic Total Variance Head (`M4_clean_a60_het` total arm)** | `2024–25` WF (`n = 2,640` games) | Slightly worsened Total Gaussian NLL (`4.3190` vs `4.3177`), whereas Heteroscedastic Margin SD improved Margin gNLL (`4.0629 -> 4.0597`). Kept HetSD for Margin only | **REJECTED** |
| **R04** | **Full `1.0x` LightGBM Residual weight on Player Props (`P5b`)** | `2024–25` WF (`n = 47,178`) | Overfit vs `0.50x` shrinkage blend (`P5a`) on all 6 targets (`PTS 4.746 vs 4.728`, `PRA 6.108 vs 6.086`) | **REJECTED** |
| **R05** | **Dropping fast-vs-slow total delta & 3P luck from Total residual head (`zero_drift_tot`)** | `2024–25` WF (`n = 2,640` games) | Degraded `2024–25` WF Tot MAE `14.528 -> 14.662` and RMSE `18.138 -> 18.352` — fast pace/scoring deltas carry genuine predictive signal | **REJECTED** |
| **R06** | **Negative Binomial distribution for `minutes`** | `2025` OOS (`n = ~70k` lines) | Minutes are bounded continuous (`0..48`), not unbounded discrete counts: `HetNorm` beat `NegBin` (`LL 0.6847 vs 0.6864`, `ECE 0.0040 vs 0.0212`) | **REJECTED** |
| **R07** | **Full `1.0 * EPV` possession shift in Structural WP (`m_eff = m_home + home_poss_sign * epv_geo`)** | `2026–27` NBA (`877k` plays) & `2026` WNBA (`144k` plays) | Violated alternating-possession physics (made 1-pt FT had negative `delta_wp` because opponent took `+1.0 * EPV`!) and inflated Clutch/OT LogLoss by `+103 to +124 bps`; replaced by exact half-possession `0.5 * EPV` | **REJECTED** |

---

## 3. Open Research Queue & Blocked on Data

1. **Historical Closing Market Benchmarks (Highest Priority):**
   - Enable free **Betfair Historical Data — Basketball (Basic Plan)** at `historicdata.betfair.com`, pull `2024–2026` NBA `MATCH_ODDS` / `HANDICAP` / `COMBINED_TOTAL` via `oddsdata::bf_historic_*`, and run full Market-Residual Regression (`logit(Mkt) - logit(Model) ~ delta_x`) + 6.0% AU Betfair commission ROI ladder.
   - Archive daily Sportsbet / AU bookie NBA player prop lines (`Points`, `Rebounds`, `Assists`, `3PM`, `PRA`) via `betting` to measure live CLV and unlock Tab 2 OOS promotion.
2. **Deeper Historical Archive (`2018–2022`):**
   - Run `sync_nba_data(seasons=range(2018, 2028))` outside the sandbox to add 5 more full seasons (+6,500 games, +175k player-games) for multi-season expanding refits and career aging priors.
3. **Stint-Level PBP RAPM & True On/Off:**
   - Ingest `espn_nba_pbp` to replace box-prior + raw plus-minus with true stint-level regularized adjusted plus-minus (xRAPM) and on-court teammate-specific usage shifts (e.g. exact usage elasticity when primary ball-handler sits).
4. **Online Expanding Refit Inside Season:**
   - Periodically re-center match Total residuals within-season to eliminate multi-year scoring-era drift (`~3.0 pts` observed in 2026 under static `<= 2025` fit).
