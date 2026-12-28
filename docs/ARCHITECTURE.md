# `hoopverse` — Architecture

`hoopverse` is Pete's strictly causal, 100% market-free NBA predictive modeling engine covering team/player ratings, match outcomes (Moneyline, Spread, Total), and player props (Minutes, Points, Rebounds, Assists, 3PM, PRA).

## 1. Data Flow

```
sportsdataverse-data (GitHub Releases: espn_nba_{player_boxscores,team_boxscores,schedules})
        │  src/hoop_py/ingest.py  (atomic parquet cache -> C:\dev\local_odds_cache\nba\)
        ▼
Clean NBA-30 Data Layer (src/hoop_py/constants.py)
  • Excludes All-Star / Rising Stars / non-NBA-30 exhibitions
  • Computes symmetric Dean Oliver possessions (FGA + 0.44*FTA - OREB + TOV)
  • Normalizes team pace & player minutes to 48-minute regulation using OT periods
  • Maps all 30 franchises to arena lat/lon/elevation/timezone + canonical G/F/C buckets
        │
        ├──────────────────────────────┐
        ▼                              ▼
Causal Ratings Engine           Live Injury & Schedule Layer
(src/hoop_py/ratings.py)        (src/hoop_py/live.py)
  • Two-horizon (28d/150d)        • ESPN public NBA injuries API
    opponent-adjusted Ridge       • Upcoming uncompleted schedule
    for ORtg, DRtg, Pace,         • Exact train/serve parity by
    Four Factors + 3P luck          appending unplayed rows after
  • Season-boundary carryover       completed history
    & exact posterior SE
  • Causal Player Impact
    (72% Box-Prior + 28% reg. PM)
    + pre-tipoff active/missing
    roster strength & continuity
        │
        ├──────────────────────────────┐
        ▼                              ▼
Match Model v2                  Player Props Engine v2
(src/hoop_py/match_model.py)    (src/hoop_py/player_props.py)
  • Antisymmetric zero-intercept  • Stage 1: Causal Minutes (OT-norm,
    Margin Ridge (exact neutral     position-aware injury redist.,
    symmetry: 0.0 margin / 50%)     game-script blowout risk, playoffs)
  • Physics-offset Total Ridge    • Stage 2: Prop-specific Shot-Volume
    anchored on live causal         x Shrunk-Efficiency physics +
    phys_total_slow                 opponent positional defense (G/F/C)
  • Heteroscedastic Margin SD     • Hybrid Physics Ridge + 0.50x
    + calibrated Win Probability    Regularized LightGBM Residual
  • Strictly causal expanding     • Coherent PRA blend (50/50 sum + direct)
    OOF game-script feed ───────► • Dual-track parity: Confirmed (T-30m)
                                    vs Pre-Lineup (T-24h, zero starter leak)
                                  • Calibrated Negative Binomial (5 counts)
                                    & Heteroscedastic Normal (minutes)
        │                              │
        └──────────────┬───────────────┘
                       ▼
    scripts/export_upcoming_nba.py -> upcoming_nba_slate.json
    (ready for C:\dev\betting / hub.inthegame.blog with oos_proven=False)
```

## 2. Core Modeling Guardrails

1. **Zero Future Leakage (`game_date < as_of_date`):** All team Ridge solvers, player impact EWMAs, minutes-weighted rate EWMAs, opponent positional defense, and rest/travel trackers emit pre-game state for an entire game date BEFORE updating on any outcome from that date.
2. **100% Market-Free Inputs:** Zero bookmaker, Pinnacle, or Betfair prices enter features or training. Market odds are strictly offline benchmarks.
3. **Train/Serve Parity:**
   - Match model uses zero post-hoc starter flags (works identically at T-24h and T-30m).
   - Player props explicitly separate `mode="confirmed"` (T-30m) from `mode="pre_lineup"` (T-24h, invariant to post-hoc `is_starter`).
   - Coach's-decision healthy bench DNPs are excluded from injury-absence pools.
4. **Frozen Confirmation Holdout:** All feature/hyperparameter selection occurs strictly via `2024 + 2025` expanding walk-forward CV. `2026` is the locked OOS benchmark; `2027` (`2026-10` to `2026-12-27`) is the confirmation holdout; post-`2026-12-29` `2027` is the live frozen holdout.
