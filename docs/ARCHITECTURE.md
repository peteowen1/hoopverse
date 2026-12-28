# `hoopverse` — Architecture (`v3.0`, Men's NBA + Women's WNBA)

`hoopverse` is Pete's strictly causal, 100% market-free basketball modeling engine covering **both Men's NBA (48 min) and Women's WNBA (40 min)** across ratings, match outcomes, player props, Dual-Track Shot Expected Points (`xpts_geo` + `xpts_full`), canonical Expected Possession Value (`epv_geo`), and Dual-Track Structural Win Probability (`wp_neutral` + `wp_full`) & Fair Clutch WPA.

## 1. Unified Multi-League Data Flow

```
sportsdataverse-data (hoopR NBA + wehoop WNBA GitHub Releases)
  • player_box, team_box, schedule, play_by_play (170 identical cols across NBA & WNBA)
        │  src/hoop_py/ingest.py  -> C:\dev\local_odds_cache\{nba,wnba}\
        ▼
Clean League Layer (src/hoop_py/constants.py & src/hoop_py/pbp.py)
  • NBA_30 (48m, 2880s) & WNBA_TEAMS 15 franchises (40m, 2400s); All-Star/Team USA excluded
  • Exact Dean Oliver possessions + 48m/40m OT-normalized pace & minutes
  • Strict pre-event PBP scoreboard (within-game shift(1); row 0 guaranteed 0-0)
  • Pre-release shot geometry (ZERO is_assisted, is_blocked, is_and_one leakage!)
        │
        ├───────────────────────────────┬───────────────────────────────┐
        ▼                               ▼                               ▼
Causal Ratings Engine           Match & Player Props v2         Dual-Track In-Game Engine v3
(src/hoop_py/ratings.py)        (match_model.py,                (epv.py & wpa.py —
  • 2H (28d/150d) opp-adj        player_props.py, live.py)       Playbook Section 11)
    Multi-RHS Cholesky Ridge      • Antisymmetric Margin +        • Layer 1: xpts_geo (blind)
    (ORtg/DRtg/Pace/4-Factors)      Physics-Offset Total +          + xpts_full (causal shooter)
  • Causal Player Impact            Het Margin SD + WP            • Layer 2: epv_geo (sole
    (72% Box + 28% reg. PM)       • Minutes x Shot-Vol/Eff          canonical rating ledger ->
    + active/missing roster         Props + Pos-Aware Injury        5-pillar Player EPV Ledger)
    strength & continuity           + Hybrid Ridge/0.5x LGBM      • Layer 3: wp_neutral (0-0
                                    + Calibrated NegBin/HetNorm     exact 0.50, 0.5*EPV half-
                                  • Live ESPN injury & slate        poss threat) + wp_full
                                    exporter (oos_proven=false)     (+ OOF pre-match strength)
                                                                    -> Fair Clutch WPA Ledger
```

## 2. Dual-Track In-Game Modeling Rules (Playbook Section 11)

1. **Terminal Shot Conversion (`epv.py`):** Track A (`xpts_geo`) is 100% blind to shooter/team identity and excludes all post-release tags (`is_assisted`, `is_blocked`, `is_and_one`), powering fair finishing attribution (`pts_oe = actual_pts - xpts_geo`, preserving odd-even finishing skill `r = +0.443` NBA / `+0.330` WNBA). Track B (`xpts_full`) anchors on strictly OOF `logit(p_make_geo)` + causal pre-match shooter zone skill.
2. **Mid-Chain EPV (`epv.py`):** Sole canonical rating ledger is player/team-agnostic `epv_geo`. Player EPV decomposes into `epv_shooting`, `epv_shot_creation`, `epv_playmaking`, `epv_rebounding`, and `epv_defense`.
3. **Structural Win Probability (`wpa.py`):** Uses exact alternating-possession half-possession threat (`0.5 * home_poss_sign * epv_geo`) with mirror augmentation and strict monotonicity constraints. Track A (`wp_neutral`) powers fair clutch `wpa_neutral` and Leverage Index (`LI`); Track B (`wp_full`) adds strictly causal market-free `pred_margin` decaying smoothly over remaining clock.
