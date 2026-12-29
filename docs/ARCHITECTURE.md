# `hoopverse` — Architecture (`v4.0`, Men's NBA + Women's WNBA)

`hoopverse` is Pete's strictly causal, 100% market-free basketball modeling engine covering **both Men's NBA (`2002–2027`, 48 min) and Women's WNBA (`2002–2026`, 40 min)** across ratings, 5-on-5 stint Bayesian xRAPM, match outcomes, player props, Dual-Track Shot Expected Points (`xpts_geo` + `xpts_full`), canonical Expected Possession Value (`epv_geo`), and Dual-Track Structural Win Probability (`wp_neutral` + `wp_full`) & Fair Clutch WPA.

## 1. Unified Multi-League Data Flow

```
sportsdataverse-data (hoopR NBA + wehoop WNBA GitHub Releases)
  • player_box, team_box, schedule, play_by_play (170 identical cols across NBA & WNBA)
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
Causal Ratings & xRAPM v4       Match & Player Props v4         Dual-Track In-Game Engine v3
(ratings.py & rapm.py)          (match_model.py,                (epv.py & wpa.py —
  • 2H (28d/150d) opp-adj        player_props.py, live.py)       Playbook Section 11)
    Multi-RHS Cholesky Ridge      • Antisymmetric Margin +        • Layer 1: xpts_geo (blind)
    (ORtg/DRtg/Pace/4-Factors)      Team xRAPM (Off/Def/Net) +      + xpts_full (causal shooter)
  • 5v5 Stint Extraction            Recency-Weighted Physics      • Layer 2: epv_geo (sole
    (r=0.999 vs box minutes)        Total + Het Margin SD + WP      canonical rating ledger ->
  • Bi-weekly Sparse-CG           • Hierarchical EB Shrinkage       5-pillar Player EPV Ledger)
    Bayesian Off/Def xRAPM          (fast->slow->career->prior)   • Layer 3: wp_neutral (0-0
    regularized to causal           + Shot-Vol/Eff + PBP EPV +      exact 0.50, 0.5*EPV half-
    Box + PBP EPV prior             xRAPM + Opp xRAPM Def           poss threat) + wp_full
  • Pre-tipoff Active/Missing       + Hybrid Ridge/0.5x LGBM        (+ OOF pre-match strength)
    Roster xRAPM & Impact           + Heteroscedastic NegBin        -> Fair Clutch WPA Ledger
                                    (nbinom_het) & HetNorm
                                  • Live ESPN injury & slate
                                    exporter (oos_proven=false)
```

## 2. Dual-Track In-Game Modeling Rules (Playbook Section 11)

1. **Terminal Shot Conversion (`epv.py`):** Track A (`xpts_geo`) is 100% blind to shooter/team identity and excludes all post-release tags (`is_assisted`, `is_blocked`, `is_and_one`), powering fair finishing attribution (`pts_oe = actual_pts - xpts_geo`, preserving odd-even finishing skill `r = +0.443` NBA / `+0.330` WNBA). Track B (`xpts_full`) anchors on strictly OOF `logit(p_make_geo)` + causal pre-match shooter zone skill.
2. **Mid-Chain EPV (`epv.py`):** Sole canonical rating ledger is player/team-agnostic `epv_geo`. Player EPV decomposes into `epv_shooting`, `epv_shot_creation`, `epv_playmaking`, `epv_rebounding`, and `epv_defense`.
3. **Structural Win Probability (`wpa.py`):** Uses exact alternating-possession half-possession threat (`0.5 * home_poss_sign * epv_geo`) with mirror augmentation and strict monotonicity constraints. Track A (`wp_neutral`) powers fair clutch `wpa_neutral` and Leverage Index (`LI`); Track B (`wp_full`) adds strictly causal market-free `pred_margin` decaying smoothly over remaining clock.
