# `hoopverse` — Architecture (`v6.0`, Men's NBA + Women's WNBA)

`hoopverse` is Pete's strictly causal, 100% market-free basketball modeling engine covering **both Men's NBA (`2002–2027`, 48 min) and Women's WNBA (`2002–2026`, 40 min)** across ratings, luck-adjusted 5-on-5 stint Bayesian xRAPM, DARKO bio/aging/per-stat decay, empirical Hustle & Second Spectrum Matchup defense, `T-60m` official NBA injury parity, match outcomes, player props, Dual-Track Shot Expected Points (`xpts_geo` + `xpts_full`), canonical Expected Possession Value (`epv_geo`), and Dual-Track Structural Win Probability (`wp_neutral` + `wp_full`) & Fair Clutch WPA.

## 1. Unified Multi-League Data Flow

```
sportsdataverse-data (hoopR NBA + wehoop WNBA GitHub Releases)
  • player_box, team_box, schedule, play_by_play (170 identical cols across NBA & WNBA)
  • espn_{nba,wnba}_player_core (DOB/height/draft), nba_stats_game_hustle (2016-2027),
    nba_stats_game_matchups (2018-2027), nba_stats_injury_report (2019-2027 hourly ET)
        │  src/hoop_py/ingest.py  -> C:\dev\local_odds_cache\{nba,wnba}\
        ▼
Clean League Layer (src/hoop_py/constants.py & src/hoop_py/pbp.py)
  • NBA_30 (48m, 2880s, incl. NJ->BKN, SEA->OKC) & WNBA_TEAMS 19 active/historical franchises (40m, 2400s, incl. TUL/DET->DAL, SA/SAS->LV, CT->CON, LOS->LA); All-Star/Team USA excluded
  • Canonical athlete_id string normalization (strips float '.0' suffix across multi-decade merges)
  • Exact Dean Oliver possessions + 48m/40m OT-normalized pace & minutes
  • Strict pre-event PBP scoreboard (within-game shift(1); row 0 guaranteed 0-0)
  • Pre-release shot geometry (ZERO is_assisted, is_blocked, is_and_one leakage!)
        │
        ├───────────────────────────────┬───────────────────────────────┐
        ▼                               ▼                               ▼
Causal Ratings & xRAPM v6       Match & Player Props v6         Dual-Track In-Game Engine v3
(ratings.py, rapm.py,           (match_model.py,                (epv.py & wpa.py —
 bio_aging.py, matchups.py,      player_props.py, live.py)       Playbook Section 11)
 injuries.py)                     • Antisymmetric Margin +        • Layer 1: xpts_geo (blind)
  • 2H (28d/150d) opp-adj           Luck-Adjusted Team xRAPM        + xpts_full (causal shooter)
    Multi-RHS Cholesky Ridge        + Recency-Weighted Physics    • Layer 2: epv_geo (sole
    (ORtg/DRtg/Pace/4-Factors)      Total + Het Margin SD + WP      canonical rating ledger ->
  • 5v5 xPts Stint Extraction     • Hierarchical EB Shrinkage       5-pillar Player EPV Ledger)
    (r=0.998 vs box minutes;        + DARKO Per-Stat Optimal HLs  • Layer 3: wp_neutral (0-0
     home_xpts/home_pts=0.9997)     (10g min/vol/ast, 18g box,      exact 0.50, 0.5*EPV half-
  • Bi-weekly Sparse-CG             250g/60g/60g 3P%/2P%/FT%)       poss threat) + wp_full
    Luck-Adjusted Off/Def xRAPM   • Rotation-Only / T-60m           (+ OOF pre-match strength)
    (w=0.25 default; opt-in         Conservation-of-Possessions     -> Fair Clutch WPA Ledger
     Hustle + Matchup def prior)    Team Shares + Bio + Hustle
  • Empirical DRAPM Ridge           + Hybrid Ridge/0.5x LGBM
    Hustle (r=+0.388) + Matchup     + Heteroscedastic NegBin
    (r=+0.462; 50/50 r=+0.504)      (nbinom_het) & HetNorm
  • Strict T-60m Injury Parity    • Live ESPN injury & slate
                                    exporter (oos_proven=false)
```

## 2. Dual-Track In-Game Modeling Rules (Playbook Section 11)

1. **Terminal Shot Conversion (`epv.py`):** Track A (`xpts_geo`) is 100% blind to shooter/team identity and excludes all post-release tags (`is_assisted`, `is_blocked`, `is_and_one`), powering fair finishing attribution (`pts_oe = actual_pts - xpts_geo`, preserving odd-even finishing skill `r = +0.443` NBA / `+0.330` WNBA). Track B (`xpts_full`) anchors on strictly OOF `logit(p_make_geo)` + causal pre-match shooter zone skill.
2. **Mid-Chain EPV (`epv.py`):** Sole canonical rating ledger is player/team-agnostic `epv_geo`. Player EPV decomposes into `epv_shooting`, `epv_shot_creation`, `epv_playmaking`, `epv_rebounding`, and `epv_defense`.
3. **Structural Win Probability (`wpa.py`):** Uses exact alternating-possession half-possession threat (`0.5 * home_poss_sign * epv_geo`) with mirror augmentation and strict monotonicity constraints. Track A (`wp_neutral`) powers fair clutch `wpa_neutral` and Leverage Index (`LI`); Track B (`wp_full`) adds strictly causal market-free `pred_margin` decaying smoothly over remaining clock.
