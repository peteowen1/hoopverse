"""Strictly Causal Second Spectrum Matchup Tracking Engine (2018-2027 NBA).

Uses pre-aggregated per-game official NBA Second Spectrum matchup logs
(``nba_game_matchups_off_2018_2027.parquet`` & ``nba_game_matchups_def_2018_2027.parquet``)
to compute strictly causal (``< game_date``) offensive & defensive optical tracking ratings:
  - Offensive (populated NBA boxscorematchupsv3 fields):
      - ``sfouls_drawn_pm``: Shooting fouls drawn per minute (sticky foul-drawing skill -> FTA/PTS)
      - ``matchup_ast_pm``: Matchup assists per minute
  - Defensive (with empirically fitted Train 2018-2024 DRAPM Ridge weights in exact pts prevented / 100 poss):
      - ``matchup_dfg2_pct``: Shrunk defended 2P% delta vs league mean (0.5268; Val 2025 r = -0.404 vs pure DRAPM)
      - ``matchup_dfg3_pct``: Shrunk defended 3P% delta vs league mean (0.3577)
      - ``matchup_tov_forced_100``: Turnovers forced per 100 matchup poss delta vs 2.6821 (Val 2025 r = +0.312)
      - ``matchup_blk_48``: Matchup blocks per 48 min delta vs 0.6562
      - ``matchup_def_dpts100``: Empirical Ridge defensive points prevented per 100 poss
        (Train 2018-2024 n=660 -> Val 2025 n=366: r = +0.462, R2 = 21.4% vs pure DRAPM;
         50/50 blend with Hustle DRAPM reaches r = +0.504, R2 = 25.4% OOS!)

Note: NBA's ``boxscorematchupsv3`` leaves ``matchup_potential_assists``, ``help_blocks``,
and ``switches_on`` zero-filled across all seasons, so those dead columns are intentionally omitted.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .bio_aging import _norm_player_name
from .constants import clean_player_box, get_league_config, normalize_team_abbr

# Empirically fitted Ridge weights on Train 2018-2024 (n=660, >=1000m) predicting PURE
# zero-prior stint Defensive RAPM (exact units: defensive pts prevented / 100 poss).
# Val 2025 OOS (n=366, >=500m): r = +0.462 (R2 = 21.4%, RMSE = 1.319).
MATCHUP_DEF_DRAPM_WEIGHTS: dict[str, float] = {
    "dfg2_pct_delta": -24.4376,
    "tov_forced_100_delta": 0.7732,
    "m_blk_48_delta": -0.5517,
}

MATCHUP_LG_MEANS: dict[str, float] = {
    "sfouls_drawn_pm": 0.0325,
    "matchup_ast_pm": 0.1450,
    "dfg2_pct": 0.5268,
    "dfg3_pct": 0.3577,
    "tov_forced_100": 2.6821,
    "m_blk_48": 0.6562,
}


def build_causal_matchup_tracking_ratings(
    player_box: pd.DataFrame,
    matchups_off: pd.DataFrame,
    matchups_def: pd.DataFrame,
    schedule: pd.DataFrame | None = None,
    *,
    league: str = "nba",
    half_life_off: float = 15.0,
    half_life_def: float = 100.0,
    def_weights: dict[str, float] | None = None,
) -> pd.DataFrame:
    """Join per-game Second Spectrum off/def matchup logs onto ESPN player_box and emit strictly < gdate features."""
    lcfg = get_league_config(league)
    reg_min = float(lcfg["reg_minutes"])
    dw = def_weights or MATCHUP_DEF_DRAPM_WEIGHTS

    # Index offensive matchup tracking by (day_int, team, norm_name)
    mo = matchups_off.copy()
    mo["gdate"] = pd.to_datetime(mo["gdate"], errors="coerce").dt.normalize()
    mo = mo[mo["gdate"].notna()].copy()
    mo["team"] = mo["off_team_tricode"].map(lambda x: normalize_team_abbr(x, league=league))
    mo["pn"] = mo["off_name"].map(_norm_player_name)
    mo_days = mo["gdate"].to_numpy().astype("datetime64[D]").astype(np.int64)
    off_map: dict[tuple[int, str, str], tuple[float, float]] = {}
    for d_i, tm, pn, ma, sf in zip(
        mo_days, mo["team"], mo["pn"], mo["m_assists"], mo["sfouls_drawn"],
    ):
        off_map[(int(d_i), str(tm), str(pn))] = (float(ma), float(sf))

    # Index defensive matchup tracking by (day_int, team, norm_name)
    md = matchups_def.copy()
    md["gdate"] = pd.to_datetime(md["gdate"], errors="coerce").dt.normalize()
    md = md[md["gdate"].notna()].copy()
    md["team"] = md["def_team_tricode"].map(lambda x: normalize_team_abbr(x, league=league))
    md["pn"] = md["def_name"].map(_norm_player_name)
    md_days = md["gdate"].to_numpy().astype("datetime64[D]").astype(np.int64)
    def_map: dict[tuple[int, str, str], tuple[float, float, float, float, float, float, float]] = {}
    for d_i, tm, pn, dp, fm, fa, f3m, f3a, mb, tf in zip(
        md_days, md["team"], md["pn"],
        md["def_poss"], md["dfgm"], md["dfga"], md["dfg3m"], md["dfg3a"],
        md["m_blocks"], md["tov_forced"],
    ):
        f2m = max(0.0, float(fm) - float(f3m))
        f2a = max(0.0, float(fa) - float(f3a))
        def_map[(int(d_i), str(tm), str(pn))] = (float(dp), f2m, f2a, float(f3m), float(f3a), float(mb), float(tf))

    pb = clean_player_box(player_box, schedule=schedule, league=league)
    pb_act = pb[~pb["dnp"]].sort_values(["gdate", "game_id", "athlete_id"]).reset_index(drop=True)
    pb_days = pb_act["gdate"].to_numpy().astype("datetime64[D]").astype(np.int64)
    pb_teams = pb_act["team"].to_numpy()
    pb_pns = pb_act["athlete_display_name"].map(_norm_player_name).to_numpy()
    mins = pb_act["minutes"].to_numpy(dtype=np.float64)

    uniq_a, aid_idx = np.unique(pb_act["athlete_id"].to_numpy(), return_inverse=True)
    n_p = len(uniq_a)
    d_o = 0.5 ** (1.0 / half_life_off)
    d_d = 0.5 ** (1.0 / half_life_def)

    # Offensive accumulators
    o_min = np.zeros(n_p)
    o_mast = np.zeros(n_p)
    o_sf = np.zeros(n_p)

    # Defensive accumulators
    d_min = np.zeros(n_p)
    d_poss = np.zeros(n_p)
    d_fg2m = np.zeros(n_p)
    d_fg2a = np.zeros(n_p)
    d_fg3m = np.zeros(n_p)
    d_fg3a = np.zeros(n_p)
    d_blk = np.zeros(n_p)
    d_tov = np.zeros(n_p)

    p_sf = MATCHUP_LG_MEANS["sfouls_drawn_pm"]
    p_mast = MATCHUP_LG_MEANS["matchup_ast_pm"]
    p_dfg2 = MATCHUP_LG_MEANS["dfg2_pct"]
    p_dfg3 = MATCHUP_LG_MEANS["dfg3_pct"]
    p_tov100 = MATCHUP_LG_MEANS["tov_forced_100"]
    p_blk48 = MATCHUP_LG_MEANS["m_blk_48"]

    n = len(pb_act)
    out_sf = np.empty(n)
    out_mast = np.empty(n)
    out_dfg2 = np.empty(n)
    out_dfg3 = np.empty(n)
    out_tov100 = np.empty(n)
    out_blk48 = np.empty(n)
    out_dpts100 = np.empty(n)
    matched_o = 0
    matched_d = 0

    chg = np.flatnonzero(np.concatenate(([True], pb_days[1:] != pb_days[:-1], [True])))
    for bi in range(len(chg) - 1):
        lo, hi = int(chg[bi]), int(chg[bi + 1])
        sl = aid_idx[lo:hi]

        sf_pm = (o_sf[sl] + 120.0 * p_sf) / (o_min[sl] + 120.0)
        mast_pm = (o_mast[sl] + 120.0 * p_mast) / (o_min[sl] + 120.0)

        dfg2 = (d_fg2m[sl] + 160.0 * p_dfg2) / (d_fg2a[sl] + 160.0)
        dfg3 = (d_fg3m[sl] + 200.0 * p_dfg3) / (d_fg3a[sl] + 200.0)
        tov100 = 100.0 * (d_tov[sl] + 800.0 * (p_tov100 / 100.0)) / (d_poss[sl] + 800.0)
        blk48 = reg_min * (d_blk[sl] + 400.0 * (p_blk48 / reg_min)) / (d_min[sl] + 400.0)

        dfg2_d = dfg2 - p_dfg2
        dfg3_d = dfg3 - p_dfg3
        tov_d = tov100 - p_tov100
        blk_d = blk48 - p_blk48

        out_sf[lo:hi] = sf_pm
        out_mast[lo:hi] = mast_pm
        out_dfg2[lo:hi] = dfg2_d
        out_dfg3[lo:hi] = dfg3_d
        out_tov100[lo:hi] = tov_d
        out_blk48[lo:hi] = blk_d
        out_dpts100[lo:hi] = (
            dw["dfg2_pct_delta"] * dfg2_d
            + dw["tov_forced_100_delta"] * tov_d
            + dw["m_blk_48_delta"] * blk_d
        )

        # Strictly post-date updates ONLY AFTER gdate completes
        for idx in range(lo, hi):
            m = mins[idx]
            if m <= 0.0:
                continue
            day_i = int(pb_days[idx])
            tm = str(pb_teams[idx])
            pn = str(pb_pns[idx])
            pi = int(aid_idx[idx])

            ov = off_map.get((day_i, tm, pn)) or off_map.get((day_i - 1, tm, pn)) or off_map.get((day_i + 1, tm, pn))
            if ov is not None:
                matched_o += 1
                o_min[pi] = d_o * o_min[pi] + m
                o_mast[pi] = d_o * o_mast[pi] + ov[0]
                o_sf[pi] = d_o * o_sf[pi] + ov[1]

            dv = def_map.get((day_i, tm, pn)) or def_map.get((day_i - 1, tm, pn)) or def_map.get((day_i + 1, tm, pn))
            if dv is not None:
                matched_d += 1
                d_min[pi] = d_d * d_min[pi] + m
                d_poss[pi] = d_d * d_poss[pi] + dv[0]
                d_fg2m[pi] = d_d * d_fg2m[pi] + dv[1]
                d_fg2a[pi] = d_d * d_fg2a[pi] + dv[2]
                d_fg3m[pi] = d_d * d_fg3m[pi] + dv[3]
                d_fg3a[pi] = d_d * d_fg3a[pi] + dv[4]
                d_blk[pi] = d_d * d_blk[pi] + dv[5]
                d_tov[pi] = d_d * d_tov[pi] + dv[6]

    df_out = pd.DataFrame({
        "game_id": pb_act["game_id"].to_numpy(),
        "season": pb_act["season"].to_numpy(dtype=np.int32),
        "gdate": pb_act["gdate"].to_numpy(),
        "team": pb_teams,
        "athlete_id": pb_act["athlete_id"].to_numpy(),
        "sfouls_drawn_pm": out_sf,
        "matchup_ast_pm": out_mast,
        "matchup_dfg2_pct": out_dfg2,
        "matchup_dfg3_pct": out_dfg3,
        "matchup_tov_forced_100": out_tov100,
        "matchup_blk_48": out_blk48,
        "matchup_def_dpts100": out_dpts100,
    })
    df_out.attrs["off_match_rate"] = round(matched_o / max(1, n), 4)
    df_out.attrs["def_match_rate"] = round(matched_d / max(1, n), 4)
    return df_out
