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

from .bio_aging import _norm_player_name, build_player_bio_table
from .constants import clean_player_box, get_league_config, normalize_team_abbr

# Empirically fitted Ridge weights on Train 2018-2024 (n=660, >=1000m) predicting PURE
# zero-prior stint Defensive RAPM (exact units: defensive pts prevented / 100 poss).
# Val 2025 OOS (n=366, >=500m): r = +0.462 (R2 = 21.4%, RMSE = 1.319).
# Note: kept for backwards compatibility; prefer ``build_causal_unified_def_prior`` which fits
# Box + Bio + Hustle + Matchups jointly without collinear sign-flips (Val 2025 r = +0.5315).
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

# Frozen Train 2018-2024 league baseline rates for EB shrinkage in the Unified Defensive Prior.
UNIFIED_DEF_PRIOR_LG_RATES: dict[str, float] = {
    "stl_48": 1.49427,
    "blk_48": 0.96326,
    "dreb_48": 6.73979,
    "pf_48": 3.95961,
    "height_in": 79.0,
    "weight_lb": 215.0,
    "defl_48": 2.81402,
    "chg_48": 0.10288,
    "dloose_48": 0.68859,
    "cont2_48": 6.55409,
    "cont3_48": 4.18026,
    "dbox_48": 2.42660,
    "m_dfg2": 0.52379,
    "m_dfg3": 0.35771,
    "m_tov_100": 2.69320,
    "m_sf_100": 1.60276,
    "m_fg2a_100": 13.01007,
}

# Frozen Train 2018-2024 (n=673, >=1000m) unconstrained Joint RidgeCV (alpha=39.8) predicting
# pure zero-prior stint Defensive RAPM (exact units: defensive pts prevented / 100 poss).
# Val 2025 OOS (n=379, >=500m): r = +0.5315, R2 = 28.2%, RMSE = 1.2770 (beats legacy 50/50
# hustle+matchup blend r = +0.5166, RMSE = 1.3098; resolves collinear block sign-flip naturally).
UNIFIED_DEF_PRIOR_MEANS: dict[str, float] = {
    "stl_48": 1.48088,
    "blk_48": 0.97674,
    "dreb_48": 6.61180,
    "pf_48": 4.15116,
    "height_in": 78.41308,
    "weight_lb": 217.12184,
    "defl_48": 2.80022,
    "chg_48": 0.10882,
    "dloose_48": 0.69310,
    "cont2_48": 6.75748,
    "cont3_48": 4.25270,
    "dbox_48": 2.61203,
    "m_dfg2": 0.52707,
    "m_dfg3": 0.35788,
    "m_tov_100": 2.72381,
    "m_sf_100": 1.71120,
    "m_fg2a_100": 13.11280,
}

UNIFIED_DEF_PRIOR_WEIGHTS: dict[str, float] = {
    "stl_48": 0.33919,
    "blk_48": 0.16243,
    "dreb_48": 0.03584,
    "pf_48": 0.00830,
    "height_in": -0.00725,
    "weight_lb": -0.00401,
    "defl_48": 0.22793,
    "chg_48": 0.92386,
    "dloose_48": 0.44459,
    "cont2_48": -0.02665,
    "cont3_48": 0.01086,
    "dbox_48": 0.05553,
    "m_dfg2": -24.98071,
    "m_dfg3": -20.49252,
    "m_tov_100": 0.45337,
    "m_sf_100": -0.23309,
    "m_fg2a_100": -0.06288,
}

# Frozen Train 2018-2024 (n=673, >=1000m) unconstrained Joint RidgeCV (alpha=3.16) predicting
# pure zero-prior stint Offensive RAPM (exact units: offensive pts added / 100 poss).
# Uses 12 non-redundant Box + Bio features (dropping collinear matchup/screen duplicates);
# Val 2025 OOS: r = +0.6311 (R2 = 39.8%); strict future xRAPM Offense OOS improves
# 2025 r: 0.4193 -> 0.4824 (RMSE 1.833 -> 1.651) and 2026 r: 0.4410 -> 0.4912 (RMSE 1.761 -> 1.609).
UNIFIED_OFF_PRIOR_LG_RATES: dict[str, float] = {
    "pts_48": 22.10789,
    "ast_48": 4.90335,
    "tov_48": 2.64507,
    "oreb_48": 2.01842,
    "fga_48": 17.29080,
    "fg3a_48": 6.64451,
    "fta_48": 4.45109,
    "fg2_pct": 0.52934,
    "fg3_pct": 0.35970,
    "ft_pct": 0.77547,
    "fg3a_rate": 0.38428,
    "height_in": 79.0,
    "age": 26.0,
}

UNIFIED_OFF_PRIOR_MEANS: dict[str, float] = {
    "pts_48": 20.51282,
    "ast_48": 4.53753,
    "tov_48": 2.53123,
    "oreb_48": 2.10236,
    "fg3a_48": 6.32927,
    "fta_48": 4.02231,
    "fg2_pct": 0.52501,
    "fg3_pct": 0.35200,
    "ft_pct": 0.76469,
    "fg3a_rate": 0.38428,
    "height_in": 78.41308,
    "age": 28.41019,
}

UNIFIED_OFF_PRIOR_WEIGHTS: dict[str, float] = {
    "pts_48": 0.17684,
    "ast_48": 0.44291,
    "tov_48": -0.71980,
    "oreb_48": 0.39764,
    "fg3a_48": 0.00669,
    "fta_48": 0.05590,
    "fg2_pct": 9.59726,
    "fg3_pct": 13.63892,
    "ft_pct": 2.38295,
    "fg3a_rate": 2.54039,
    "height_in": 0.03430,
    "age": -0.02257,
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


def build_causal_unified_def_prior(
    player_box: pd.DataFrame,
    game_hustle: pd.DataFrame | None = None,
    team_game_logs: pd.DataFrame | None = None,
    matchups_def: pd.DataFrame | None = None,
    player_core: pd.DataFrame | None = None,
    schedule: pd.DataFrame | None = None,
    *,
    league: str = "nba",
    half_life_games: float = 120.0,
    weights: dict[str, float] | None = None,
    means: dict[str, float] | None = None,
    lg_rates: dict[str, float] | None = None,
) -> pd.DataFrame:
    """Build strictly causal (``< gdate``) Unified 17-Feature Defensive Prior (Box + Bio + Hustle + Matchups).

    Jointly combines all 17 individual defensive signals in exact **defensive points prevented per 100
    possessions** (0-centered, higher = better defender) using frozen Train 2018-2024 unconstrained
    RidgeCV weights (``UNIFIED_DEF_PRIOR_WEIGHTS``; Val 2025 OOS ``r = +0.5315``, ``R2 = 28.2%``,
    ``RMSE = 1.2770`` vs pure zero-prior stint Defensive RAPM).

    Fitting all 17 features jointly eliminates the collinear negative block weight from legacy 3-feature
    matchup-only Ridge while keeping 5v5 stint deterrence cleanly outside ``theta_0`` so xRAPM never
    double-counts lineup data.
    """
    lcfg = get_league_config(league)
    reg_min = float(lcfg["reg_minutes"])
    w = weights or UNIFIED_DEF_PRIOR_WEIGHTS
    m_ctr = means or UNIFIED_DEF_PRIOR_MEANS
    lg = lg_rates or UNIFIED_DEF_PRIOR_LG_RATES

    # 1. Index official per-game hustle logs by (day_int, team, norm_name)
    h_map: dict[tuple[int, str, str], tuple[float, float, float, float, float, float]] = {}
    if game_hustle is not None and not game_hustle.empty:
        h = game_hustle.copy()
        if "gdate" in h.columns:
            h["gdate"] = pd.to_datetime(h["gdate"], errors="coerce").dt.normalize()
        elif team_game_logs is not None and not team_game_logs.empty:
            gl = team_game_logs[["game_id", "game_date"]].drop_duplicates("game_id").copy()
            gl["game_id"] = gl["game_id"].astype(str)
            gl["gdate"] = pd.to_datetime(gl["game_date"], errors="coerce").dt.normalize()
            h["game_id"] = h["game_id"].astype(str)
            h["gdate"] = h["game_id"].map(dict(zip(gl["game_id"], gl["gdate"])))
        else:
            h["gdate"] = pd.NaT
        h = h[h["gdate"].notna()].copy()
        if not h.empty:
            h["team"] = h["team_abbreviation"].map(lambda x: normalize_team_abbr(x, league=league))
            h["pn"] = h["player_name"].map(_norm_player_name)
            for c in (
                "deflections", "charges_drawn", "def_loose_balls_recovered",
                "contested_shots_2_pt", "contested_shots_3_pt", "def_boxouts",
            ):
                h[c] = pd.to_numeric(h[c], errors="coerce").fillna(0.0) if c in h.columns else 0.0
            h_days = h["gdate"].to_numpy().astype("datetime64[D]").astype(np.int64)
            for d_i, tm, pn, df_v, ch_v, dl_v, c2_v, c3_v, db_v in zip(
                h_days, h["team"], h["pn"],
                h["deflections"], h["charges_drawn"], h["def_loose_balls_recovered"],
                h["contested_shots_2_pt"], h["contested_shots_3_pt"], h["def_boxouts"],
            ):
                h_map[(int(d_i), str(tm), str(pn))] = (
                    float(df_v), float(ch_v), float(dl_v), float(c2_v), float(c3_v), float(db_v),
                )

    # 2. Index defensive Second Spectrum matchup logs by (day_int, team, norm_name)
    md_map: dict[tuple[int, str, str], tuple[float, float, float, float, float, float, float]] = {}
    if matchups_def is not None and not matchups_def.empty:
        md = matchups_def.copy()
        md["gdate"] = pd.to_datetime(md["gdate"], errors="coerce").dt.normalize()
        md = md[md["gdate"].notna()].copy()
        if not md.empty:
            md["team"] = md["def_team_tricode"].map(lambda x: normalize_team_abbr(x, league=league))
            md["pn"] = md["def_name"].map(_norm_player_name)
            for c in ("def_poss", "dfgm", "dfga", "dfg3m", "dfg3a", "tov_forced", "sfouls_comm"):
                md[c] = pd.to_numeric(md[c], errors="coerce").fillna(0.0) if c in md.columns else 0.0
            md_days = md["gdate"].to_numpy().astype("datetime64[D]").astype(np.int64)
            for d_i, tm, pn, dp, fm, fa, f3m, f3a, tf, sf in zip(
                md_days, md["team"], md["pn"],
                md["def_poss"], md["dfgm"], md["dfga"], md["dfg3m"], md["dfg3a"],
                md["tov_forced"], md["sfouls_comm"],
            ):
                f2m = max(0.0, float(fm) - float(f3m))
                f2a = max(0.0, float(fa) - float(f3a))
                md_map[(int(d_i), str(tm), str(pn))] = (
                    float(dp), f2m, f2a, float(f3m), float(f3a), float(tf), float(sf),
                )

    # 3. Clean player boxscore & static bio lookup
    pb = clean_player_box(player_box, schedule=schedule, league=league)
    pb_act = pb[~pb["dnp"]].sort_values(["gdate", "game_id", "athlete_id"]).reset_index(drop=True)
    pb_days = pb_act["gdate"].to_numpy().astype("datetime64[D]").astype(np.int64)
    pb_teams = pb_act["team"].to_numpy()
    pb_aids = pb_act["athlete_id"].to_numpy()
    pb_pns = pb_act["athlete_display_name"].map(_norm_player_name).to_numpy()

    mins = pb_act["minutes"].to_numpy(dtype=np.float64)
    stls = pb_act["steals"].to_numpy(dtype=np.float64)
    blks = pb_act["blocks"].to_numpy(dtype=np.float64)
    drebs = pb_act["defensive_rebounds"].to_numpy(dtype=np.float64)
    pfs = pb_act["fouls"].to_numpy(dtype=np.float64)

    uniq_a, aid_idx = np.unique(pb_aids, return_inverse=True)
    n_p = len(uniq_a)

    # Static player height & weight vectors indexed by aid_idx
    p_ht = np.full(n_p, float(lg["height_in"]), dtype=np.float64)
    p_wt = np.full(n_p, float(lg["weight_lb"]), dtype=np.float64)
    if player_core is not None and not player_core.empty:
        bio = build_player_bio_table(player_core, league=league)
        ht_map = dict(zip(bio["athlete_id"].astype(str), bio["height_in"]))
        wt_map = dict(zip(bio["athlete_id"].astype(str), bio["weight_lb"]))
        for i_p, aid in enumerate(uniq_a):
            hv = ht_map.get(str(aid), np.nan)
            wv = wt_map.get(str(aid), np.nan)
            if pd.notna(hv) and np.isfinite(float(hv)):
                p_ht[i_p] = float(hv)
            if pd.notna(wv) and np.isfinite(float(wv)):
                p_wt[i_p] = float(wv)

    # Decayed accumulators (strictly < gdate)
    d_g = 0.5 ** (1.0 / max(1.0, float(half_life_games)))
    b_min = np.zeros(n_p, dtype=np.float64)
    b_stl = np.zeros(n_p, dtype=np.float64)
    b_blk = np.zeros(n_p, dtype=np.float64)
    b_dreb = np.zeros(n_p, dtype=np.float64)
    b_pf = np.zeros(n_p, dtype=np.float64)

    h_min = np.zeros(n_p, dtype=np.float64)
    h_defl = np.zeros(n_p, dtype=np.float64)
    h_chg = np.zeros(n_p, dtype=np.float64)
    h_dloose = np.zeros(n_p, dtype=np.float64)
    h_cont2 = np.zeros(n_p, dtype=np.float64)
    h_cont3 = np.zeros(n_p, dtype=np.float64)
    h_dbox = np.zeros(n_p, dtype=np.float64)

    m_poss = np.zeros(n_p, dtype=np.float64)
    m_fg2m = np.zeros(n_p, dtype=np.float64)
    m_fg2a = np.zeros(n_p, dtype=np.float64)
    m_fg3m = np.zeros(n_p, dtype=np.float64)
    m_fg3a = np.zeros(n_p, dtype=np.float64)
    m_tov = np.zeros(n_p, dtype=np.float64)
    m_sf = np.zeros(n_p, dtype=np.float64)

    # Frozen shrinkage prior rates (per minute / per shot / per poss)
    k_min = 400.0
    k_fg2 = 160.0
    k_fg3 = 200.0
    k_pos = 800.0

    r_stl = float(lg["stl_48"]) / reg_min
    r_blk = float(lg["blk_48"]) / reg_min
    r_dreb = float(lg["dreb_48"]) / reg_min
    r_pf = float(lg["pf_48"]) / reg_min
    r_defl = float(lg["defl_48"]) / reg_min
    r_chg = float(lg["chg_48"]) / reg_min
    r_dloose = float(lg["dloose_48"]) / reg_min
    r_cont2 = float(lg["cont2_48"]) / reg_min
    r_cont3 = float(lg["cont3_48"]) / reg_min
    r_dbox = float(lg["dbox_48"]) / reg_min
    r_fg2 = float(lg["m_dfg2"])
    r_fg3 = float(lg["m_dfg3"])
    r_tov = float(lg["m_tov_100"]) / 100.0
    r_sf = float(lg["m_sf_100"]) / 100.0
    r_fg2a = float(lg["m_fg2a_100"]) / 100.0

    n = len(pb_act)
    out_prior = np.empty(n, dtype=np.float64)
    out_blk48 = np.empty(n, dtype=np.float64)
    out_dfg2 = np.empty(n, dtype=np.float64)
    out_fg2a100 = np.empty(n, dtype=np.float64)
    matched_h = 0
    matched_m = 0

    chg = np.flatnonzero(np.concatenate(([True], pb_days[1:] != pb_days[:-1], [True])))
    for bi in range(len(chg) - 1):
        lo, hi = int(chg[bi]), int(chg[bi + 1])
        sl = aid_idx[lo:hi]

        # Strictly pre-date shrunk raw-unit features
        bm_den = b_min[sl] + k_min
        f_stl = reg_min * (b_stl[sl] + k_min * r_stl) / bm_den
        f_blk = reg_min * (b_blk[sl] + k_min * r_blk) / bm_den
        f_dreb = reg_min * (b_dreb[sl] + k_min * r_dreb) / bm_den
        f_pf = reg_min * (b_pf[sl] + k_min * r_pf) / bm_den

        hm_den = h_min[sl] + k_min
        f_defl = reg_min * (h_defl[sl] + k_min * r_defl) / hm_den
        f_chg = reg_min * (h_chg[sl] + k_min * r_chg) / hm_den
        f_dloose = reg_min * (h_dloose[sl] + k_min * r_dloose) / hm_den
        f_cont2 = reg_min * (h_cont2[sl] + k_min * r_cont2) / hm_den
        f_cont3 = reg_min * (h_cont3[sl] + k_min * r_cont3) / hm_den
        f_dbox = reg_min * (h_dbox[sl] + k_min * r_dbox) / hm_den

        mp_den = m_poss[sl] + k_pos
        f_dfg2 = (m_fg2m[sl] + k_fg2 * r_fg2) / (m_fg2a[sl] + k_fg2)
        f_dfg3 = (m_fg3m[sl] + k_fg3 * r_fg3) / (m_fg3a[sl] + k_fg3)
        f_tov100 = 100.0 * (m_tov[sl] + k_pos * r_tov) / mp_den
        f_sf100 = 100.0 * (m_sf[sl] + k_pos * r_sf) / mp_den
        f_fg2a100 = 100.0 * (m_fg2a[sl] + k_pos * r_fg2a) / mp_den

        pred = (
            w["stl_48"] * (f_stl - m_ctr["stl_48"])
            + w["blk_48"] * (f_blk - m_ctr["blk_48"])
            + w["dreb_48"] * (f_dreb - m_ctr["dreb_48"])
            + w["pf_48"] * (f_pf - m_ctr["pf_48"])
            + w["height_in"] * (p_ht[sl] - m_ctr["height_in"])
            + w["weight_lb"] * (p_wt[sl] - m_ctr["weight_lb"])
            + w["defl_48"] * (f_defl - m_ctr["defl_48"])
            + w["chg_48"] * (f_chg - m_ctr["chg_48"])
            + w["dloose_48"] * (f_dloose - m_ctr["dloose_48"])
            + w["cont2_48"] * (f_cont2 - m_ctr["cont2_48"])
            + w["cont3_48"] * (f_cont3 - m_ctr["cont3_48"])
            + w["dbox_48"] * (f_dbox - m_ctr["dbox_48"])
            + w["m_dfg2"] * (f_dfg2 - m_ctr["m_dfg2"])
            + w["m_dfg3"] * (f_dfg3 - m_ctr["m_dfg3"])
            + w["m_tov_100"] * (f_tov100 - m_ctr["m_tov_100"])
            + w["m_sf_100"] * (f_sf100 - m_ctr["m_sf_100"])
            + w["m_fg2a_100"] * (f_fg2a100 - m_ctr["m_fg2a_100"])
        )
        out_prior[lo:hi] = np.clip(pred, -6.0, 6.0)
        out_blk48[lo:hi] = f_blk
        out_dfg2[lo:hi] = f_dfg2
        out_fg2a100[lo:hi] = f_fg2a100

        # Strictly post-date updates ONLY AFTER gdate completes
        for idx in range(lo, hi):
            m = mins[idx]
            if m <= 0.0:
                continue
            pi = int(aid_idx[idx])
            b_min[pi] = d_g * b_min[pi] + m
            b_stl[pi] = d_g * b_stl[pi] + stls[idx]
            b_blk[pi] = d_g * b_blk[pi] + blks[idx]
            b_dreb[pi] = d_g * b_dreb[pi] + drebs[idx]
            b_pf[pi] = d_g * b_pf[pi] + pfs[idx]

            day_i = int(pb_days[idx])
            tm = str(pb_teams[idx])
            pn = str(pb_pns[idx])

            hv = h_map.get((day_i, tm, pn)) or h_map.get((day_i - 1, tm, pn)) or h_map.get((day_i + 1, tm, pn))
            if hv is not None:
                matched_h += 1
                h_min[pi] = d_g * h_min[pi] + m
                h_defl[pi] = d_g * h_defl[pi] + hv[0]
                h_chg[pi] = d_g * h_chg[pi] + hv[1]
                h_dloose[pi] = d_g * h_dloose[pi] + hv[2]
                h_cont2[pi] = d_g * h_cont2[pi] + hv[3]
                h_cont3[pi] = d_g * h_cont3[pi] + hv[4]
                h_dbox[pi] = d_g * h_dbox[pi] + hv[5]

            mv = md_map.get((day_i, tm, pn)) or md_map.get((day_i - 1, tm, pn)) or md_map.get((day_i + 1, tm, pn))
            if mv is not None:
                matched_m += 1
                m_poss[pi] = d_g * m_poss[pi] + mv[0]
                m_fg2m[pi] = d_g * m_fg2m[pi] + mv[1]
                m_fg2a[pi] = d_g * m_fg2a[pi] + mv[2]
                m_fg3m[pi] = d_g * m_fg3m[pi] + mv[3]
                m_fg3a[pi] = d_g * m_fg3a[pi] + mv[4]
                m_tov[pi] = d_g * m_tov[pi] + mv[5]
                m_sf[pi] = d_g * m_sf[pi] + mv[6]

    df_out = pd.DataFrame({
        "game_id": pb_act["game_id"].to_numpy(),
        "season": pb_act["season"].to_numpy(dtype=np.int32),
        "gdate": pb_act["gdate"].to_numpy(),
        "team": pb_teams,
        "athlete_id": pb_aids,
        "unified_def_prior": out_prior,
        "u_blk_48": out_blk48,
        "u_m_dfg2": out_dfg2,
        "u_m_fg2a_100": out_fg2a100,
    })
    df_out.attrs["hustle_match_rate"] = round(matched_h / max(1, n), 4)
    df_out.attrs["matchup_match_rate"] = round(matched_m / max(1, n), 4)
    return df_out


def build_causal_unified_off_prior(
    player_box: pd.DataFrame,
    player_core: pd.DataFrame | None = None,
    schedule: pd.DataFrame | None = None,
    *,
    league: str = "nba",
    half_life_games: float = 120.0,
    weights: dict[str, float] | None = None,
    means: dict[str, float] | None = None,
    lg_rates: dict[str, float] | None = None,
) -> pd.DataFrame:
    """Build strictly causal (``< gdate``) Unified 12-Feature Offensive Prior (Box + Shot Diet + Bio).

    Combines 12 non-redundant individual offensive signals (PTS/AST/TOV/OREB/3PA/FTA per 48,
    2P%/3P%/FT%, 3PA spacing rate, height, age) in exact **offensive points added per 100
    possessions** (0-centered, higher = better) using frozen Train 2018-2024 unconstrained RidgeCV
    weights (``UNIFIED_OFF_PRIOR_WEIGHTS``; Val 2025 ``r = +0.6311``; lifts future xRAPM Offense
    OOS from ``0.4193 -> 0.4824`` in 2025 and ``0.4410 -> 0.4912`` in 2026).
    """
    lcfg = get_league_config(league)
    reg_min = float(lcfg["reg_minutes"])
    w = weights or UNIFIED_OFF_PRIOR_WEIGHTS
    m_ctr = means or UNIFIED_OFF_PRIOR_MEANS
    lg = lg_rates or UNIFIED_OFF_PRIOR_LG_RATES

    pb = clean_player_box(player_box, schedule=schedule, league=league)
    pb_act = pb[~pb["dnp"]].sort_values(["gdate", "game_id", "athlete_id"]).reset_index(drop=True)
    pb_gdates = pb_act["gdate"].to_numpy()
    pb_days = pb_gdates.astype("datetime64[D]").astype(np.int64)
    pb_aids = pb_act["athlete_id"].to_numpy()
    pb_teams = pb_act["team"].to_numpy()

    mins = pb_act["minutes"].to_numpy(dtype=np.float64)
    pts = pb_act["points"].to_numpy(dtype=np.float64)
    asts = pb_act["assists"].to_numpy(dtype=np.float64)
    tovs = pb_act["turnovers"].to_numpy(dtype=np.float64)
    orebs = pb_act["offensive_rebounds"].to_numpy(dtype=np.float64)
    fgas = pb_act["field_goals_attempted"].to_numpy(dtype=np.float64)
    fgms = pb_act["field_goals_made"].to_numpy(dtype=np.float64)
    fg3as = pb_act["fg3a"].to_numpy(dtype=np.float64)
    fg3ms = pb_act["fg3m"].to_numpy(dtype=np.float64)
    ftas = pb_act["free_throws_attempted"].to_numpy(dtype=np.float64)
    ftms = pb_act["free_throws_made"].to_numpy(dtype=np.float64)
    fg2as = np.maximum(0.0, fgas - fg3as)
    fg2ms = np.maximum(0.0, fgms - fg3ms)

    uniq_a, aid_idx = np.unique(pb_aids, return_inverse=True)
    n_p = len(uniq_a)

    # Static player height & DOB lookup
    p_ht = np.full(n_p, float(lg["height_in"]), dtype=np.float64)
    p_dob_days = np.full(n_p, np.nan, dtype=np.float64)
    if player_core is not None and not player_core.empty:
        bio = build_player_bio_table(player_core, league=league)
        ht_map = dict(zip(bio["athlete_id"].astype(str), bio["height_in"]))
        dob_map = dict(zip(bio["athlete_id"].astype(str), bio["dob"]))
        for i_p, aid in enumerate(uniq_a):
            hv = ht_map.get(str(aid), np.nan)
            if pd.notna(hv) and np.isfinite(float(hv)):
                p_ht[i_p] = float(hv)
            dv = dob_map.get(str(aid), pd.NaT)
            if pd.notna(dv):
                p_dob_days[i_p] = float(np.datetime64(pd.Timestamp(dv), "D").astype(np.int64))

    d_g = 0.5 ** (1.0 / max(1.0, float(half_life_games)))
    b_min = np.zeros(n_p, dtype=np.float64)
    b_pts = np.zeros(n_p, dtype=np.float64)
    b_ast = np.zeros(n_p, dtype=np.float64)
    b_tov = np.zeros(n_p, dtype=np.float64)
    b_oreb = np.zeros(n_p, dtype=np.float64)
    b_fga = np.zeros(n_p, dtype=np.float64)
    b_fg3a = np.zeros(n_p, dtype=np.float64)
    b_fg3m = np.zeros(n_p, dtype=np.float64)
    b_fg2a = np.zeros(n_p, dtype=np.float64)
    b_fg2m = np.zeros(n_p, dtype=np.float64)
    b_fta = np.zeros(n_p, dtype=np.float64)
    b_ftm = np.zeros(n_p, dtype=np.float64)

    k_m = 400.0
    k_fg2 = 150.0
    k_fg3 = 200.0
    k_ft = 80.0

    r_pts = float(lg["pts_48"]) / reg_min
    r_ast = float(lg["ast_48"]) / reg_min
    r_tov = float(lg["tov_48"]) / reg_min
    r_oreb = float(lg["oreb_48"]) / reg_min
    r_fga = float(lg["fga_48"]) / reg_min
    r_fg3a = float(lg["fg3a_48"]) / reg_min
    r_fta = float(lg["fta_48"]) / reg_min
    r_fg2p = float(lg["fg2_pct"])
    r_fg3p = float(lg["fg3_pct"])
    r_ftp = float(lg["ft_pct"])
    def_age = float(lg["age"])

    n = len(pb_act)
    out_prior = np.empty(n, dtype=np.float64)
    out_pts48 = np.empty(n, dtype=np.float64)
    out_ast48 = np.empty(n, dtype=np.float64)
    out_fg3rate = np.empty(n, dtype=np.float64)

    chg = np.flatnonzero(np.concatenate(([True], pb_days[1:] != pb_days[:-1], [True])))
    for bi in range(len(chg) - 1):
        lo, hi = int(chg[bi]), int(chg[bi + 1])
        sl = aid_idx[lo:hi]
        day_f = float(pb_days[lo])

        den = b_min[sl] + k_m
        f_pts = reg_min * (b_pts[sl] + k_m * r_pts) / den
        f_ast = reg_min * (b_ast[sl] + k_m * r_ast) / den
        f_tov = reg_min * (b_tov[sl] + k_m * r_tov) / den
        f_oreb = reg_min * (b_oreb[sl] + k_m * r_oreb) / den
        f_fga = reg_min * (b_fga[sl] + k_m * r_fga) / den
        f_fg3a = reg_min * (b_fg3a[sl] + k_m * r_fg3a) / den
        f_fta = reg_min * (b_fta[sl] + k_m * r_fta) / den
        f_fg2p = (b_fg2m[sl] + k_fg2 * r_fg2p) / (b_fg2a[sl] + k_fg2)
        f_fg3p = (b_fg3m[sl] + k_fg3 * r_fg3p) / (b_fg3a[sl] + k_fg3)
        f_ftp = (b_ftm[sl] + k_ft * r_ftp) / (b_fta[sl] + k_ft)
        f_3rate = f_fg3a / np.maximum(1.0, f_fga)

        dob_sl = p_dob_days[sl]
        f_age = np.where(np.isfinite(dob_sl), np.clip((day_f - dob_sl) / 365.25, 18.5, 42.5), def_age)

        pred = (
            w["pts_48"] * (f_pts - m_ctr["pts_48"])
            + w["ast_48"] * (f_ast - m_ctr["ast_48"])
            + w["tov_48"] * (f_tov - m_ctr["tov_48"])
            + w["oreb_48"] * (f_oreb - m_ctr["oreb_48"])
            + w["fg3a_48"] * (f_fg3a - m_ctr["fg3a_48"])
            + w["fta_48"] * (f_fta - m_ctr["fta_48"])
            + w["fg2_pct"] * (f_fg2p - m_ctr["fg2_pct"])
            + w["fg3_pct"] * (f_fg3p - m_ctr["fg3_pct"])
            + w["ft_pct"] * (f_ftp - m_ctr["ft_pct"])
            + w["fg3a_rate"] * (f_3rate - m_ctr["fg3a_rate"])
            + w["height_in"] * (p_ht[sl] - m_ctr["height_in"])
            + w["age"] * (f_age - m_ctr["age"])
        )
        out_prior[lo:hi] = np.clip(pred, -6.0, 8.0)
        out_pts48[lo:hi] = f_pts
        out_ast48[lo:hi] = f_ast
        out_fg3rate[lo:hi] = f_3rate

        # Strictly post-date updates ONLY AFTER gdate completes
        for idx in range(lo, hi):
            m = mins[idx]
            if m <= 0.0:
                continue
            pi = int(aid_idx[idx])
            b_min[pi] = d_g * b_min[pi] + m
            b_pts[pi] = d_g * b_pts[pi] + pts[idx]
            b_ast[pi] = d_g * b_ast[pi] + asts[idx]
            b_tov[pi] = d_g * b_tov[pi] + tovs[idx]
            b_oreb[pi] = d_g * b_oreb[pi] + orebs[idx]
            b_fga[pi] = d_g * b_fga[pi] + fgas[idx]
            b_fg3a[pi] = d_g * b_fg3a[pi] + fg3as[idx]
            b_fg3m[pi] = d_g * b_fg3m[pi] + fg3ms[idx]
            b_fg2a[pi] = d_g * b_fg2a[pi] + fg2as[idx]
            b_fg2m[pi] = d_g * b_fg2m[pi] + fg2ms[idx]
            b_fta[pi] = d_g * b_fta[pi] + ftas[idx]
            b_ftm[pi] = d_g * b_ftm[pi] + ftms[idx]

    return pd.DataFrame({
        "game_id": pb_act["game_id"].to_numpy(),
        "season": pb_act["season"].to_numpy(dtype=np.int32),
        "gdate": pb_gdates,
        "team": pb_teams,
        "athlete_id": pb_aids,
        "unified_off_prior": out_prior,
        "u_pts_48": out_pts48,
        "u_ast_48": out_ast48,
        "u_fg3a_rate": out_fg3rate,
    })
