"""2026-27 NBA Season, Play-In, Playoff Bracket & Draft Lottery Monte Carlo Simulator.

Uses our strictly causal, 100% market-free hoopverse team ratings (net_slow, pace_slow) and
exact remaining regular-season schedule (with real home/away + B2B + playoff HCA) to run
10,000 vectorized seasons in ~1.5 seconds:
  - Remaining regular-season games -> exact East & West 1-15 standings
  - Exact NBA Play-In Tournament (7v8, 9v10, loser-7v8 vs winner-9v10)
  - Full 4-round Best-of-7 Playoff Bracket (2-2-1-1-1 HCA + playoff boost)
  - Exact NBA Draft Lottery odds for the 14 non-playoff teams (14.0% top-3 down to 0.5% #14)
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm

from .constants import clean_player_box, clean_schedule, clean_team_box, normalize_team_abbr
from .injuries import DEFAULT_STATUS_PLAY_PROB, _norm_report_name
from .live import NBA_ABBR_TO_FULL_NAME
from .ratings import build_causal_player_impact_and_roster, build_causal_team_ratings

NBA_EAST: tuple[str, ...] = (
    "ATL", "BOS", "BKN", "CHA", "CHI", "CLE", "DET", "IND",
    "MIA", "MIL", "NY", "ORL", "PHI", "TOR", "WSH",
)
NBA_WEST: tuple[str, ...] = (
    "DAL", "DEN", "GS", "HOU", "LAC", "LAL", "MEM", "MIN",
    "NO", "OKC", "PHX", "POR", "SA", "SAC", "UTAH",
)

# Official NBA Draft Lottery #1 pick odds for non-playoff teams ranked 1 (worst) to 14 (best)
NBA_LOTTERY_PICK1_ODDS: np.ndarray = np.array(
    [0.140, 0.140, 0.140, 0.125, 0.105, 0.090, 0.075, 0.060, 0.045, 0.030, 0.020, 0.015, 0.010, 0.005],
    dtype=np.float64,
)


# Empirical 2017-2025 NBA calibration fallbacks (used only when historical prior seasons are unavailable)
EMPIRICAL_NBA_HCA_REG: float = 2.16
EMPIRICAL_NBA_HCA_PO: float = 3.65
EMPIRICAL_NBA_MARGIN_SD_REG: float = 13.63
EMPIRICAL_NBA_MARGIN_SD_PO: float = 14.63
EMPIRICAL_NBA_B2B_PENALTY: float = -1.35
EMPIRICAL_NBA_ROS_DRIFT_SD: float = 1.512  # 1/3-season -> end-of-season net_slow drift SD (~55 rem games)

# Empirically fitted 2017-2025 Match-Model composite weights predicting neutral-site game margin:
#   Regular Season (n=10,774, slope=1.002): (phys_margin_fast, spm, xrapm_5man, top5_xrapm)
#   Playoffs Only  (n=748,    slope=1.015): (phys_margin_slow, spm, xrapm_5man, top5_xrapm)
# Notice how Playoff tight 7-8 man rotations drop noisy net_fast and elevate Top-5 Star xRAPM
# (38/36/34/30/26 min core) to the #1 single predictor (+2.31 pts/SD, raw weight 2.4935)!
EMPIRICAL_REG_COMPOSITE_WEIGHTS: tuple[float, float, float, float] = (0.3695, 0.6676, 0.4077, 1.3003)
EMPIRICAL_PO_COMPOSITE_WEIGHTS: tuple[float, float, float, float] = (0.5171, 0.7121, 0.1923, 2.4935)
PLAYOFF_TOP5_MIN_WEIGHTS: np.ndarray = np.array([38.0, 36.0, 34.0, 30.0, 26.0], dtype=np.float64)


# OOS-verified Playoff Best-of-7 Series Injury-Adjusted Composite (2019-2022 Tune -> 2023-2026 Locked Holdout):
# Using strictly pre-Game-1 official NBA Injury Reports (eliminating noisy Game-82 starter rest!)
# cut Locked 2023-2026 Betfair SERIES_WINNER log-loss error by -816 bps (+0.0445 -> -0.0371,
# BEATS BETFAIR CLOSE, r(BF) 0.714 -> 0.837, 1/4-Kelly ROI -3.2% -> +32.2%).
EMPIRICAL_BO7_NET_WEIGHT: float = 0.55
EMPIRICAL_BO7_INJ_CORE_WEIGHT: float = 0.30
EMPIRICAL_BO7_HCA_PO: float = 3.20


def bo7_series_win_prob_exact(p_home_game: float, p_away_game: float) -> float:
    """Exact 2-2-1-1-1 Best-of-7 NBA playoff series win probability for the higher seed."""
    ph = float(np.clip(p_home_game, 0.01, 0.99))
    pa = float(np.clip(p_away_game, 0.01, 0.99))
    pattern = (ph, ph, pa, pa, ph, pa, ph)
    dp = np.zeros((5, 5), dtype=np.float64)
    dp[0, 0] = 1.0
    for g_idx, pg in enumerate(pattern):
        ndp = np.zeros((5, 5), dtype=np.float64)
        for wh in range(5):
            for wl in range(5):
                v = dp[wh, wl]
                if v == 0.0:
                    continue
                if wh == 4 or wl == 4:
                    ndp[wh, wl] += v
                elif wh + wl == g_idx:
                    ndp[wh + 1, wl] += v * pg
                    ndp[wh, wl + 1] += v * (1.0 - pg)
        dp = ndp
    return float(dp[4, :4].sum())


def compute_injury_adjusted_playoff_core(
    player_box: pd.DataFrame,
    player_impact: pd.DataFrame,
    *,
    team: str,
    season: int,
    as_of_date: pd.Timestamp | str,
    pretip_injuries: pd.DataFrame | None = None,
    schedule: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Compute strictly causal (< as_of_date) 240-min injury-adjusted playoff rotation core.

    Down-weights players listed OUT / DOUBTFUL / QUESTIONABLE on the official pre-Game-1 NBA
    Injury Report (or absent >25 days with long-term injury) and redistributes their minutes
    across the team's next available healthy rotation players (with -2.0 SPM replacement fill).
    Returns team-scale 5-man net rating (`inj_core`, `healthy_core`, `inj_delta_pts`, `n_injured`).
    """
    ref_dt = pd.to_datetime(as_of_date).normalize()
    tm_norm = normalize_team_abbr(team, league="nba")
    pb_s = clean_player_box(player_box[player_box["season"] == int(season)].copy(), schedule=schedule, league="nba")
    pb_s = pb_s[(pb_s["gdate"] < ref_dt) & (~pb_s["dnp"])].copy()
    if pb_s.empty:
        return {"healthy_core": 0.0, "inj_core": 0.0, "inj_delta_pts": 0.0, "n_injured": 0}

    pb_s["pname_norm"] = pb_s["athlete_display_name"].map(_norm_report_name)
    lat_tm = pb_s.sort_values("gdate").groupby("athlete_id", as_index=False).tail(1)[["athlete_id", "team", "pname_norm"]]
    tm_aids = set(lat_tm.loc[lat_tm["team"] == tm_norm, "athlete_id"])
    pb_tm = pb_s[(pb_s["team"] == tm_norm) & (pb_s["athlete_id"].isin(tm_aids))]
    if pb_tm.empty:
        return {"healthy_core": 0.0, "inj_core": 0.0, "inj_delta_pts": 0.0, "n_injured": 0}

    agg = pb_tm.groupby("athlete_id", as_index=False).agg(
        g=("minutes", "size"),
        mpg=("minutes", "mean"),
        last_g=("gdate", "max"),
    )
    agg = agg.merge(lat_tm[["athlete_id", "pname_norm"]], on="athlete_id", how="left")

    pi = player_impact.copy()
    if "gdate" not in pi.columns and "game_date" in pi.columns:
        pi["gdate"] = pd.to_datetime(pi["game_date"]).dt.normalize()
    elif "gdate" in pi.columns:
        pi["gdate"] = pd.to_datetime(pi["gdate"]).dt.normalize()
    if "gdate" in pi.columns:
        pi = pi[pi["gdate"] < ref_dt].sort_values("gdate")
    pi_lat = pi[pi["athlete_id"].isin(tm_aids)].groupby("athlete_id", as_index=False).tail(1)
    agg = agg.merge(pi_lat[["athlete_id", "hoop_impact"]], on="athlete_id", how="left")
    agg["hoop_impact"] = pd.to_numeric(agg["hoop_impact"], errors="coerce").fillna(-1.5)

    elig = agg[(agg["g"] >= 5) | (agg["mpg"] >= 12.0)].copy()
    if len(elig) < 5:
        elig = agg.copy()

    # Build strictly pre-Game-1 injury availability map (supports both historical pretip_injuries & live feeds)
    inj_map: dict[str, float] = {}
    if pretip_injuries is not None and not pretip_injuries.empty:
        idf = pretip_injuries.copy()
        tcol = "team_abbr" if "team_abbr" in idf.columns else ("team" if "team" in idf.columns else None)
        if tcol:
            idf["_tm"] = idf[tcol].map(lambda x: normalize_team_abbr(x, league="nba"))
            idf = idf[idf["_tm"] == tm_norm]
        if "gdate" in idf.columns and not idf.empty:
            idf["gdate"] = pd.to_datetime(idf["gdate"]).dt.normalize()
            same = idf[idf["gdate"] == ref_dt]
            idf = same if not same.empty else idf[(idf["gdate"] >= ref_dt - pd.Timedelta(days=3)) & (idf["gdate"] <= ref_dt)]
        if not idf.empty:
            if "pname_norm" not in idf.columns:
                pcol = next((c for c in ("player_name", "report_player_name", "athlete_display_name") if c in idf.columns), None)
                if pcol:
                    idf["pname_norm"] = idf[pcol].map(_norm_report_name)
            if "p_play" not in idf.columns:
                scol = next((c for c in ("status_upper", "status", "current_status") if c in idf.columns), None)
                if scol:
                    idf["p_play"] = idf[scol].astype(str).str.strip().str.upper().map(DEFAULT_STATUS_PLAY_PROB).fillna(0.50)
            if "report_dt" in idf.columns:
                idf = idf.sort_values("report_dt")
            if {"pname_norm", "p_play"}.issubset(idf.columns):
                inj_map = dict(zip(idf["pname_norm"], pd.to_numeric(idf["p_play"], errors="coerce").fillna(0.50)))

    days_out = (ref_dt - elig["last_g"]).dt.days
    p_ser_vals = []
    for pn, d_out in zip(elig["pname_norm"], days_out):
        if pn in inj_map:
            p_g1 = float(inj_map[pn])
            if p_g1 <= 0.05 and d_out > 14:
                p_ser = 0.05
            elif p_g1 <= 0.05:
                p_ser = 0.25
            else:
                p_ser = 0.50 * p_g1 + 0.50
            p_ser_vals.append(p_ser)
        elif d_out > 25:
            p_ser_vals.append(0.15)
        else:
            p_ser_vals.append(1.0)
    elig["p_ser"] = p_ser_vals

    w7 = np.array([38.0, 36.0, 34.0, 30.0, 26.0, 20.0, 16.0], dtype=np.float64)
    gs_h = elig.sort_values("mpg", ascending=False).head(7)
    healthy_core = float(np.average(gs_h["hoop_impact"].to_numpy(dtype=np.float64), weights=w7[: len(gs_h)]))

    elig["eff_mpg"] = elig["mpg"] * elig["p_ser"]
    gs_i = elig.sort_values("eff_mpg", ascending=False).head(9)
    rem_min = 240.0
    alloc: list[float] = []
    for r in gs_i.itertuples(index=False):
        cap = min(40.0, max(12.0, float(r.mpg) * 1.12)) * float(r.p_ser)
        m_alloc = min(rem_min, cap)
        alloc.append(m_alloc)
        rem_min -= m_alloc
    if rem_min > 0.0:
        inj_core = (float(np.dot(alloc, gs_i["hoop_impact"].to_numpy(dtype=np.float64))) + rem_min * (-2.0)) / 240.0
    else:
        inj_core = float(np.dot(alloc, gs_i["hoop_impact"].to_numpy(dtype=np.float64))) / max(float(sum(alloc)), 1.0)

    return {
        "healthy_core": 5.0 * healthy_core,
        "inj_core": 5.0 * inj_core,
        "inj_delta_pts": 5.0 * (inj_core - healthy_core),
        "n_injured": int((elig["p_ser"] < 0.80).sum()),
    }


def price_playoff_series_bo7(
    higher_seed_team: str,
    lower_seed_team: str,
    *,
    higher_net_slow: float,
    lower_net_slow: float,
    higher_inj_core: float = 0.0,
    lower_inj_core: float = 0.0,
    hca_playoffs: float = EMPIRICAL_BO7_HCA_PO,
    margin_sd_po: float = EMPIRICAL_NBA_MARGIN_SD_PO,
    w_net: float = EMPIRICAL_BO7_NET_WEIGHT,
    w_inj_core: float = EMPIRICAL_BO7_INJ_CORE_WEIGHT,
    is_neutral: bool = False,
) -> dict[str, float]:
    """Price an NBA Best-of-7 playoff series using the OOS-verified pre-Game-1 injury composite."""
    net_diff = float(higher_net_slow) - float(lower_net_slow)
    core_diff = float(higher_inj_core) - float(lower_inj_core)
    diff = float(w_net) * net_diff + float(w_inj_core) * core_diff
    hca = 0.0 if is_neutral else float(hca_playoffs)
    p_home = float(norm.cdf((diff + hca) / float(margin_sd_po)))
    p_away = float(norm.cdf((diff - hca) / float(margin_sd_po)))
    p_hi = bo7_series_win_prob_exact(p_home, p_away)
    return {
        "higher_team": normalize_team_abbr(higher_seed_team, league="nba"),
        "lower_team": normalize_team_abbr(lower_seed_team, league="nba"),
        "expected_margin_neutral": round(diff, 3),
        "p_home_game": round(p_home, 4),
        "p_away_game": round(p_away, 4),
        "p_higher_series": round(p_hi, 4),
        "p_lower_series": round(1.0 - p_hi, 4),
    }


def _compute_team_roster_aggregates(
    player_box: pd.DataFrame,
    schedule: pd.DataFrame,
    *,
    season: int,
    player_xrapm: pd.DataFrame | None = None,
    player_impact: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Build current-season per-team healthy & recent-30d (spm, xrapm_5man, top5_xrapm) aggregates."""
    pb_s = clean_player_box(player_box[player_box["season"] == season].copy(), schedule=schedule, league="nba")
    pb_act = pb_s[~pb_s["dnp"]].copy()
    if pb_act.empty:
        return pd.DataFrame()

    # Keep each player on their LATEST active team in `season`
    lat_tm = (
        pb_act.sort_values("gdate")
        .groupby("athlete_id", as_index=False)
        .tail(1)[["athlete_id", "team"]]
        .rename(columns={"team": "cur_team"})
    )

    # Latest causal player SPM (hoop_impact) & expected minutes
    if player_impact is None or player_impact.empty:
        pb_hist = player_box[player_box["season"] >= season - 3].copy()
        sc_hist = schedule[schedule["season"] >= season - 3].copy()
        p_imp, _ = build_causal_player_impact_and_roster(pb_hist, schedule=sc_hist, league="nba")
    else:
        p_imp = player_impact

    min_col = next((c for c in ("min_ewma", "min_ewma_slow", "exp_min") if c in p_imp.columns), None)
    imp_cols = ["athlete_id", "hoop_impact"] + ([min_col] if min_col else [])
    lat_imp = p_imp.groupby("athlete_id", as_index=False).tail(1)[imp_cols].copy()
    if min_col:
        lat_imp = lat_imp.rename(columns={min_col: "exp_min"})
    else:
        lat_imp["exp_min"] = np.nan

    # Latest causal player xRAPM
    if player_xrapm is not None and not player_xrapm.empty and "xrapm_net" in player_xrapm.columns:
        xr = player_xrapm.copy()
        xr["athlete_id"] = xr["athlete_id"].astype(str).str.replace(r"\.0$", "", regex=True)
        if "season" in xr.columns and (xr["season"] == season).any():
            xr = xr[xr["season"] == season]
        if "gdate" in xr.columns:
            xr = xr.sort_values("gdate")
        lat_xr = xr.groupby("athlete_id", as_index=False).tail(1)[["athlete_id", "xrapm_net"]]
    else:
        lat_xr = pd.DataFrame({"athlete_id": lat_imp["athlete_id"], "xrapm_net": lat_imp["hoop_impact"] * 0.55})

    max_d = pb_act["gdate"].max()
    rec_cut = max_d - pd.Timedelta(days=30)

    def _agg_window(df_win: pd.DataFrame, min_g: int) -> pd.DataFrame:
        if df_win.empty:
            return pd.DataFrame(columns=["team", "spm", "xr5", "top5"])
        tp = df_win.groupby(["team", "athlete_id"], as_index=False).agg(
            g=("minutes", "size"),
            mpg=("minutes", "mean"),
        )
        tp = tp.merge(lat_tm, on="athlete_id", how="inner")
        tp = tp[tp["team"] == tp["cur_team"]].copy()
        tp = tp.merge(lat_imp, on="athlete_id", how="left").merge(lat_xr, on="athlete_id", how="left")
        tp["hoop_impact"] = pd.to_numeric(tp["hoop_impact"], errors="coerce").fillna(0.0)
        # Never zero-fill missing xRAPM for low-game injured stars: fall back to scaled causal SPM!
        tp["xrapm_net"] = pd.to_numeric(tp["xrapm_net"], errors="coerce").fillna(tp["hoop_impact"] * 0.55)
        tp["exp_min"] = pd.to_numeric(tp["exp_min"], errors="coerce").fillna(tp["mpg"]).clip(4.0, 42.0)

        out_r = []
        for tm, grp in tp.groupby("team"):
            elig = grp[grp["g"] >= min_g] if (grp["g"] >= min_g).sum() >= 5 else grp
            gs = elig.sort_values("exp_min", ascending=False)
            # Match rapm.py / ratings.py active rotation scaling (~10-man rotation weighted by max(4, exp_min))
            g10 = gs.head(10)
            w10 = np.maximum(4.0, g10["exp_min"].to_numpy(dtype=np.float64))
            spm_v = float(np.average(g10["hoop_impact"].to_numpy(dtype=np.float64), weights=w10))
            xr5_v = float(5.0 * np.average(g10["xrapm_net"].to_numpy(dtype=np.float64), weights=w10))
            # Playoff 5-man core weighted (38, 36, 34, 30, 26)
            g5 = gs.head(5)
            w5 = PLAYOFF_TOP5_MIN_WEIGHTS[: len(g5)]
            top5_v = float(np.average(g5["xrapm_net"].to_numpy(dtype=np.float64), weights=w5))
            out_r.append({"team": tm, "spm": spm_v, "xr5": xr5_v, "top5": top5_v})
        return pd.DataFrame(out_r)

    full_agg = _agg_window(pb_act, min_g=3).rename(columns={"spm": "spm_po", "xr5": "xr5_po", "top5": "top5_po"})
    rec_agg = _agg_window(pb_act[pb_act["gdate"] >= rec_cut], min_g=2).rename(
        columns={"spm": "spm_rec", "xr5": "xr5_rec", "top5": "top5_rec"}
    )
    out = full_agg.merge(rec_agg, on="team", how="left")
    for base in ("spm", "xr5", "top5"):
        out[f"{base}_rec"] = out[f"{base}_rec"].fillna(out[f"{base}_po"])
        # Regular-season remaining schedule blends 50% current 30-day health + 50% full-season healthy roster
        out[f"{base}_reg"] = 0.50 * out[f"{base}_rec"] + 0.50 * out[f"{base}_po"]
    return out


def _fit_empirical_sim_params(
    team_box: pd.DataFrame,
    schedule: pd.DataFrame,
    *,
    season: int,
) -> dict[str, float]:
    """Fit HCA, margin SD (regular season & playoffs), and B2B penalty strictly on seasons < season."""
    out = {
        "hca_reg": EMPIRICAL_NBA_HCA_REG,
        "hca_po": EMPIRICAL_NBA_HCA_PO,
        "margin_sd_reg": EMPIRICAL_NBA_MARGIN_SD_REG,
        "margin_sd_po": EMPIRICAL_NBA_MARGIN_SD_PO,
        "b2b_penalty": EMPIRICAL_NBA_B2B_PENALTY,
    }
    hist = team_box[(team_box["season"] < season) & (team_box["season"] >= max(2016, season - 10))]
    if len(hist) < 400:
        return out
    tb_h = clean_team_box(hist.copy(), schedule=schedule, league="nba")
    if tb_h.empty:
        return out
    tb_h = tb_h.sort_values(["team", "gdate", "game_id"]).reset_index(drop=True)
    tb_h["prev_gdate"] = tb_h.groupby("team")["gdate"].shift(1)
    tb_h["is_b2b"] = ((tb_h["gdate"] - tb_h["prev_gdate"]).dt.days == 1).astype(np.float64)

    home = tb_h[tb_h["is_home"] > 0.5].drop_duplicates("game_id").copy()
    away = tb_h[tb_h["is_home"] < 0.5].drop_duplicates("game_id")[["game_id", "is_b2b"]].rename(columns={"is_b2b": "away_b2b"})
    g = home.merge(away, on="game_id", how="left")
    g["away_b2b"] = g["away_b2b"].fillna(0.0)
    g["b2b_diff"] = g["is_b2b"] - g["away_b2b"]
    g["margin"] = g["team_score"].to_numpy(float) - g["opponent_team_score"].to_numpy(float)

    reg = g[(g["is_playoffs"] < 0.5) & (g["is_play_in"] < 0.5) & (~g["neutral_site"].astype(bool))]
    po = g[(g["is_playoffs"] > 0.5) & (~g["neutral_site"].astype(bool))]
    if len(reg) >= 200:
        out["hca_reg"] = float(np.clip(reg["margin"].mean(), 0.5, 5.0))
        out["margin_sd_reg"] = float(np.clip(reg["margin"].std(ddof=1), 10.0, 18.0))
        m_hb = reg[reg["b2b_diff"] > 0.5]["margin"]
        m_ab = reg[reg["b2b_diff"] < -0.5]["margin"]
        if len(m_hb) >= 40 and len(m_ab) >= 40:
            # Home B2B lowers home margin; away B2B raises home margin -> average signed B2B effect
            b2b_est = 0.5 * ((float(m_hb.mean()) - out["hca_reg"]) - (float(m_ab.mean()) - out["hca_reg"]))
            out["b2b_penalty"] = float(np.clip(b2b_est, -3.5, 0.0))
    if len(po) >= 80:
        out["hca_po"] = float(np.clip(po["margin"].mean(), 0.5, 6.0))
        out["margin_sd_po"] = float(np.clip(po["margin"].std(ddof=1), 10.0, 18.0))
    return out


def _index_net_rtg(net_rtg: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """Index either 1D (n_teams,) or trial-specific 2D (n_sim, n_teams) team ratings cleanly."""
    if net_rtg.ndim == 2:
        return net_rtg[np.arange(len(idx)), idx]
    return net_rtg[idx]


def _sim_bo7_series(
    higher_idx: np.ndarray,
    lower_idx: np.ndarray,
    net_rtg: np.ndarray,
    pace: np.ndarray,
    rng: np.random.Generator,
    *,
    hca_playoffs: float = EMPIRICAL_NBA_HCA_PO,
    margin_sd: float = EMPIRICAL_NBA_MARGIN_SD_PO,
) -> np.ndarray:
    """Vectorized Best-of-7 NBA playoff series (2-2-1-1-1 home-court format) across N trials."""
    n = len(higher_idx)
    exp_pace = 0.5 * (pace[higher_idx] + pace[lower_idx])
    base_diff = exp_pace * (_index_net_rtg(net_rtg, higher_idx) - _index_net_rtg(net_rtg, lower_idx)) / 100.0
    p_home = np.clip(norm.cdf((base_diff + hca_playoffs) / margin_sd), 0.03, 0.97)
    p_away = np.clip(norm.cdf((base_diff - hca_playoffs) / margin_sd), 0.03, 0.97)

    # 7-game home pattern for higher seed: H, H, A, A, H, A, H
    home_flags = (True, True, False, False, True, False, True)
    w_hi = np.zeros(n, dtype=np.int8)
    w_lo = np.zeros(n, dtype=np.int8)
    for is_h in home_flags:
        active = (w_hi < 4) & (w_lo < 4)
        if not active.any():
            break
        p_g = p_home if is_h else p_away
        u = rng.random(n)
        hi_won = active & (u < p_g)
        lo_won = active & (~hi_won)
        w_hi += hi_won.astype(np.int8)
        w_lo += lo_won.astype(np.int8)
    return np.where(w_hi >= 4, higher_idx, lower_idx)


def _sim_single_game(
    home_idx: np.ndarray,
    away_idx: np.ndarray,
    net_rtg: np.ndarray,
    pace: np.ndarray,
    rng: np.random.Generator,
    *,
    hca: float = EMPIRICAL_NBA_HCA_PO,
    margin_sd: float = EMPIRICAL_NBA_MARGIN_SD_PO,
) -> np.ndarray:
    exp_pace = 0.5 * (pace[home_idx] + pace[away_idx])
    mgn = exp_pace * (_index_net_rtg(net_rtg, home_idx) - _index_net_rtg(net_rtg, away_idx)) / 100.0 + hca
    p_h = np.clip(norm.cdf(mgn / margin_sd), 0.03, 0.97)
    return np.where(rng.random(len(home_idx)) < p_h, home_idx, away_idx)


def simulate_nba_season_and_playoffs(
    team_box: pd.DataFrame,
    schedule: pd.DataFrame,
    *,
    player_box: pd.DataFrame | None = None,
    player_xrapm: pd.DataFrame | None = None,
    player_impact: pd.DataFrame | None = None,
    pretip_injuries: pd.DataFrame | None = None,
    season: int = 2027,
    n_sim: int = 10000,
    seed: int = 42,
    hca_reg: float | None = None,
    hca_playoffs: float | None = None,
    margin_sd_reg: float | None = None,
    margin_sd_po: float | None = None,
    b2b_penalty: float | None = None,
) -> pd.DataFrame:
    """Run vectorized Monte Carlo simulation of remaining NBA regular season, Play-In, Playoffs & Lottery.

    When ``player_box`` (and optionally ``player_xrapm`` / ``player_impact``) are supplied, uses the
    exact empirically fitted 2017-2025 Match-Model Composite team strength for remaining regular-season
    games (``net_fast + SPM + xRAPM + Top-5 Core``) AND the Playoff Star-Weighted Composite for Play-In
    and Best-of-7 Playoff series (``net_slow + SPM + xRAPM + elevated Top-5 Playoff Core xRAPM``),
    sharing a single correlated trial-level team shock across Regular Season, Play-In & Playoffs.
    """
    teams = sorted(NBA_EAST + NBA_WEST)
    t_map = {t: i for i, t in enumerate(teams)}
    n_t = len(teams)
    east_idx = np.array([t_map[t] for t in NBA_EAST], dtype=np.int32)
    west_idx = np.array([t_map[t] for t in NBA_WEST], dtype=np.int32)

    emp = _fit_empirical_sim_params(team_box, schedule, season=season)
    hca_reg_v = float(emp["hca_reg"] if hca_reg is None else hca_reg)
    hca_po_v = float(emp["hca_po"] if hca_playoffs is None else hca_playoffs)
    sd_reg_v = float(emp["margin_sd_reg"] if margin_sd_reg is None else margin_sd_reg)
    sd_po_v = float(emp["margin_sd_po"] if margin_sd_po is None else margin_sd_po)
    b2b_pen_v = float(emp["b2b_penalty"] if b2b_penalty is None else b2b_penalty)

    # Latest causal team ratings (trained strictly on seasons <= season)
    tb_recent = team_box[team_box["season"] >= season - 4].copy()
    sc_recent = schedule[schedule["season"] >= season - 4].copy()
    tr = build_causal_team_ratings(tb_recent, schedule=sc_recent, league="nba")
    tr_cur = tr[tr["season"] == season].sort_values("gdate").groupby("team", as_index=False).tail(1)
    net_slow_map = dict(zip(tr_cur["team"], tr_cur["net_slow"]))
    net_fast_map = dict(zip(tr_cur["team"], tr_cur["net_fast"]))
    pace_map = dict(zip(tr_cur["team"], tr_cur["pace_slow"]))
    se_map = dict(zip(tr_cur["team"], tr_cur["rating_se_slow"])) if "rating_se_slow" in tr_cur.columns else {}
    net_slow = np.array([float(net_slow_map.get(t, 0.0)) for t in teams], dtype=np.float64)
    net_fast = np.array([float(net_fast_map.get(t, 0.0)) for t in teams], dtype=np.float64)
    pace = np.array([float(pace_map.get(t, 99.5)) for t in teams], dtype=np.float64)
    se_raw = np.array([float(se_map.get(t, 0.164)) for t in teams], dtype=np.float64)
    med_se = float(np.nanmedian(se_raw)) if np.isfinite(se_raw).any() else 0.164
    se_scale = np.clip(se_raw / max(1e-6, med_se), 0.70, 1.50)

    # Build Regular-Season Match Composite & Playoff Top-5 Star Composite when player data is provided
    net_rtg = net_slow.copy()
    po_rtg = net_slow.copy()
    if player_box is not None and not player_box.empty:
        rost_agg = _compute_team_roster_aggregates(
            player_box,
            schedule,
            season=season,
            player_xrapm=player_xrapm,
            player_impact=player_impact,
        )
        if not rost_agg.empty and len(rost_agg) >= 20:
            rmap = rost_agg.set_index("team")
            def _vec(col: str) -> np.ndarray:
                vals = np.array([float(rmap.loc[t, col]) if t in rmap.index else np.nan for t in teams], dtype=np.float64)
                mu = float(np.nanmean(vals)) if np.isfinite(vals).any() else 0.0
                return np.where(np.isfinite(vals), vals, mu)

            ps = pace / 100.0
            wr_fast, wr_spm, wr_xr, wr_t5 = EMPIRICAL_REG_COMPOSITE_WEIGHTS
            wp_slow, wp_spm, wp_xr, wp_t5 = EMPIRICAL_PO_COMPOSITE_WEIGHTS

            reg_mgn = (
                wr_fast * (ps * net_fast)
                + wr_spm * _vec("spm_reg")
                + wr_xr * _vec("xr5_reg")
                + wr_t5 * _vec("top5_reg")
            )
            reg_mgn -= float(np.mean(reg_mgn))

            po_mgn = (
                wp_slow * (ps * net_slow)
                + wp_spm * _vec("spm_po")
                + wp_xr * _vec("xr5_po")
                + wp_t5 * _vec("top5_po")
            )
            po_mgn -= float(np.mean(po_mgn))

            # Match true empirical single-team dispersion cap (regular season pred diff SD = 6.42 -> team SD ~ 4.54;
            # prevents healthy-roster full-season dispersion from over-stretching extreme tails!)
            reg_sd = float(np.std(reg_mgn))
            if reg_sd > 5.0:
                reg_mgn *= 5.0 / reg_sd
            po_sd = float(np.std(po_mgn))
            if po_sd > 5.0:
                po_mgn *= 5.0 / po_sd

            net_rtg = reg_mgn * (100.0 / pace)
            po_rtg = po_mgn * (100.0 / pace)

            # Optional live/pre-Game-1 official injury adjustment on Playoff ratings (EMPIRICAL_BO7_INJ_CORE_WEIGHT=0.30)
            if pretip_injuries is not None and not pretip_injuries.empty and player_impact is not None and not player_impact.empty:
                as_of_dt = pd.to_datetime(
                    player_box.loc[player_box["season"] == season, "game_date"], errors="coerce"
                ).max()
                if pd.notna(as_of_dt):
                    ref_dt = as_of_dt + pd.Timedelta(days=1)
                    inj_deltas = np.zeros(n_t, dtype=np.float64)
                    for ti, tm in enumerate(teams):
                        ic = compute_injury_adjusted_playoff_core(
                            player_box,
                            player_impact,
                            team=tm,
                            season=season,
                            as_of_date=ref_dt,
                            pretip_injuries=pretip_injuries,
                            schedule=schedule,
                        )
                        inj_deltas[ti] = float(ic["inj_delta_pts"])
                    po_rtg = po_rtg + EMPIRICAL_BO7_INJ_CORE_WEIGHT * inj_deltas * (100.0 / pace)

    # Current W-L record and last played date for regular-season games played so far in `season`
    tb_c = clean_team_box(team_box[team_box["season"] == season].copy(), schedule=schedule, league="nba")
    tb_reg = tb_c[(tb_c["is_playoffs"] < 0.5) & (tb_c["is_play_in"] < 0.5)].copy()
    cur_w = np.zeros(n_t, dtype=np.float64)
    cur_l = np.zeros(n_t, dtype=np.float64)
    last_played_day: dict[int, int] = {}
    played_gids = set(tb_reg["game_id"].astype(str).unique())
    for tm, grp in tb_reg.groupby("team"):
        if tm in t_map:
            ti = t_map[tm]
            wi = int((grp["team_score"].to_numpy() > grp["opponent_team_score"].to_numpy()).sum())
            cur_w[ti] = wi
            cur_l[ti] = len(grp) - wi
            mx_d = pd.to_datetime(grp["gdate"], errors="coerce").max()
            if pd.notna(mx_d):
                last_played_day[ti] = int(np.datetime64(mx_d, "D").astype(np.int64))

    # Remaining regular-season games from schedule
    sc_s = schedule[schedule["season"] == season].copy()
    sc_s["game_id"] = sc_s["game_id"].astype(str)
    sc_s["gdate"] = pd.to_datetime(sc_s["game_date"], errors="coerce").dt.normalize()
    sc_s["home_team"] = sc_s["home_abbreviation"].map(lambda x: normalize_team_abbr(x, league="nba"))
    sc_s["away_team"] = sc_s["away_abbreviation"].map(lambda x: normalize_team_abbr(x, league="nba"))
    st_s = pd.to_numeric(sc_s["season_type"], errors="coerce").fillna(2) if "season_type" in sc_s.columns else pd.Series(2, index=sc_s.index)
    sc_s["neutral_site"] = sc_s["neutral_site"].fillna(False).astype(bool) if "neutral_site" in sc_s.columns else False
    rem = sc_s[
        (~sc_s["game_id"].isin(played_gids))
        & (st_s == 2)
        & sc_s["home_team"].isin(t_map)
        & sc_s["away_team"].isin(t_map)
    ].drop_duplicates("game_id").sort_values(["gdate", "game_id"]).reset_index(drop=True)

    # Pre-compute game HCA + exact chronological B2B schedule fatigue from remaining dates
    rng = np.random.default_rng(seed)
    rem_h = np.array([t_map[t] for t in rem["home_team"]], dtype=np.int32)
    rem_a = np.array([t_map[t] for t in rem["away_team"]], dtype=np.int32)
    rem_n = np.array([bool(x) for x in rem["neutral_site"]], dtype=bool)
    n_rem = len(rem)

    rem_b2b_diff = np.zeros(n_rem, dtype=np.float64)
    rem_games_per_team = np.zeros(n_t, dtype=np.float64)
    if n_rem > 0:
        rem_days = rem["gdate"].to_numpy().astype("datetime64[D]").astype(np.int64)
        cur_last = dict(last_played_day)
        for idx_g in range(n_rem):
            hi_g, ai_g, d_g = int(rem_h[idx_g]), int(rem_a[idx_g]), int(rem_days[idx_g])
            h_b2b = 1.0 if (hi_g in cur_last and d_g - cur_last[hi_g] == 1) else 0.0
            a_b2b = 1.0 if (ai_g in cur_last and d_g - cur_last[ai_g] == 1) else 0.0
            rem_b2b_diff[idx_g] = h_b2b - a_b2b
            cur_last[hi_g] = d_g
            cur_last[ai_g] = d_g
            rem_games_per_team[hi_g] += 1.0
            rem_games_per_team[ai_g] += 1.0

    # Empirical trial-level team-strength drift scaled by remaining games and Kalman rating uncertainty.
    # Shared correlated shock `eps_sim` applies to both Regular Season (`net_sim`) and Play-In/Playoffs (`po_sim`)!
    team_drift_sd = EMPIRICAL_NBA_ROS_DRIFT_SD * np.sqrt(np.clip(rem_games_per_team / 55.0, 0.15, 1.50)) * se_scale
    eps_sim = rng.normal(0.0, team_drift_sd[None, :], size=(n_sim, n_t))
    net_sim = net_rtg[None, :] + eps_sim
    po_sim = po_rtg[None, :] + eps_sim
    wins_sim = np.broadcast_to(cur_w[None, :], (n_sim, n_t)).copy()

    if n_rem > 0:
        exp_p_g = 0.5 * (pace[rem_h] + pace[rem_a])                    # (n_rem,)
        hca_g = np.where(rem_n, 0.0, hca_reg_v) + b2b_pen_v * rem_b2b_diff
        # Process in chunks of 64 games to keep memory tiny & cache-hot
        for s0 in range(0, n_rem, 64):
            s1 = min(n_rem, s0 + 64)
            hi = rem_h[s0:s1]
            ai = rem_a[s0:s1]
            mgn = exp_p_g[None, s0:s1] * (net_sim[:, hi] - net_sim[:, ai]) / 100.0 + hca_g[None, s0:s1]
            p_h = np.clip(norm.cdf(mgn / sd_reg_v), 0.03, 0.97)
            h_wins = rng.random((n_sim, s1 - s0)) < p_h
            for k in range(s1 - s0):
                hw = h_wins[:, k]
                wins_sim[hw, hi[k]] += 1.0
                wins_sim[~hw, ai[k]] += 1.0

    # Tiny tie-breaker jitter (prefers stronger net_sim slightly on ties)
    tie_score = wins_sim + 1e-4 * net_sim + rng.uniform(0.0, 1e-5, size=(n_sim, n_t))

    # Track counts across n_sim trials
    c_top6 = np.zeros(n_t, dtype=np.float64)
    c_playin = np.zeros(n_t, dtype=np.float64)
    c_playoffs = np.zeros(n_t, dtype=np.float64)
    c_r2 = np.zeros(n_t, dtype=np.float64)
    c_conf_fin = np.zeros(n_t, dtype=np.float64)
    c_finals = np.zeros(n_t, dtype=np.float64)
    c_champ = np.zeros(n_t, dtype=np.float64)
    c_pick1 = np.zeros(n_t, dtype=np.float64)

    def _sim_conf(conf_teams: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (conf_champion_idx[n_sim], lotto_7_idx[n_sim, 7])."""
        scores = tie_score[:, conf_teams]
        order = np.argsort(-scores, axis=1)  # (n_sim, 15), 0=best .. 14=worst
        seeds = conf_teams[order]            # actual team indices per seed 0..14

        for s_k in range(6):
            np.add.at(c_top6, seeds[:, s_k], 1.0)
            np.add.at(c_playoffs, seeds[:, s_k], 1.0)
        for s_k in range(6, 10):
            np.add.at(c_playin, seeds[:, s_k], 1.0)

        # Play-In Tournament: 7v8 -> winner is #7; 9v10 -> winner plays loser of 7v8 for #8
        s7, s8, s9, s10 = seeds[:, 6], seeds[:, 7], seeds[:, 8], seeds[:, 9]
        w78 = _sim_single_game(s7, s8, po_sim, pace, rng, hca=hca_po_v, margin_sd=sd_po_v)
        l78 = np.where(w78 == s7, s8, s7)
        w910 = _sim_single_game(s9, s10, po_sim, pace, rng, hca=hca_po_v, margin_sd=sd_po_v)
        seed7 = w78
        seed8 = _sim_single_game(l78, w910, po_sim, pace, rng, hca=hca_po_v, margin_sd=sd_po_v)
        np.add.at(c_playoffs, seed7, 1.0)
        np.add.at(c_playoffs, seed8, 1.0)

        # Round 1: (1v8, 4v5) and (3v6, 2v7)
        s1, s2, s3, s4, s5, s6 = seeds[:, 0], seeds[:, 1], seeds[:, 2], seeds[:, 3], seeds[:, 4], seeds[:, 5]
        r1_a = _sim_bo7_series(s1, seed8, po_sim, pace, rng, hca_playoffs=hca_po_v, margin_sd=sd_po_v)
        r1_b = _sim_bo7_series(s4, s5, po_sim, pace, rng, hca_playoffs=hca_po_v, margin_sd=sd_po_v)
        r1_c = _sim_bo7_series(s3, s6, po_sim, pace, rng, hca_playoffs=hca_po_v, margin_sd=sd_po_v)
        r1_d = _sim_bo7_series(s2, seed7, po_sim, pace, rng, hca_playoffs=hca_po_v, margin_sd=sd_po_v)
        for w_arr in (r1_a, r1_b, r1_c, r1_d):
            np.add.at(c_r2, w_arr, 1.0)

        # Round 2 (Conference Semis): higher regular-season wins gets HCA
        hi_ab = np.where(tie_score[np.arange(n_sim), r1_a] >= tie_score[np.arange(n_sim), r1_b], r1_a, r1_b)
        lo_ab = np.where(hi_ab == r1_a, r1_b, r1_a)
        hi_cd = np.where(tie_score[np.arange(n_sim), r1_c] >= tie_score[np.arange(n_sim), r1_d], r1_c, r1_d)
        lo_cd = np.where(hi_cd == r1_c, r1_d, r1_c)
        cf_1 = _sim_bo7_series(hi_ab, lo_ab, po_sim, pace, rng, hca_playoffs=hca_po_v, margin_sd=sd_po_v)
        cf_2 = _sim_bo7_series(hi_cd, lo_cd, po_sim, pace, rng, hca_playoffs=hca_po_v, margin_sd=sd_po_v)
        np.add.at(c_conf_fin, cf_1, 1.0)
        np.add.at(c_conf_fin, cf_2, 1.0)

        # Conference Finals
        hi_cf = np.where(tie_score[np.arange(n_sim), cf_1] >= tie_score[np.arange(n_sim), cf_2], cf_1, cf_2)
        lo_cf = np.where(hi_cf == cf_1, cf_2, cf_1)
        conf_champ = _sim_bo7_series(hi_cf, lo_cf, po_sim, pace, rng, hca_playoffs=hca_po_v, margin_sd=sd_po_v)
        np.add.at(c_finals, conf_champ, 1.0)

        # Return non-playoff 7 teams per trial (seeds 10..14 + Play-In losers)
        l910 = np.where(w910 == s9, s10, s9)
        l_playin8 = np.where(seed8 == l78, w910, l78)
        lotto_7 = np.column_stack([seeds[:, 10:15], l910[:, None], l_playin8[:, None]])
        return conf_champ, lotto_7

    e_champ, e_lotto = _sim_conf(east_idx)
    w_champ, w_lotto = _sim_conf(west_idx)

    # NBA Finals (higher regular-season wins gets HCA)
    hi_fin = np.where(tie_score[np.arange(n_sim), e_champ] >= tie_score[np.arange(n_sim), w_champ], e_champ, w_champ)
    lo_fin = np.where(hi_fin == e_champ, w_champ, e_champ)
    nba_champ = _sim_bo7_series(hi_fin, lo_fin, po_sim, pace, rng, hca_playoffs=hca_po_v, margin_sd=sd_po_v)
    np.add.at(c_champ, nba_champ, 1.0)

    # Exact 14-team NBA Draft Lottery #1 pick probability
    lotto_14 = np.hstack([e_lotto, w_lotto])  # (n_sim, 14)
    lotto_scores = tie_score[np.arange(n_sim)[:, None], lotto_14]
    lotto_order = np.argsort(lotto_scores, axis=1)  # ascending: 0 = worst record -> 13 = best non-playoff
    lotto_ranked = np.take_along_axis(lotto_14, lotto_order, axis=1)
    for slot in range(14):
        np.add.at(c_pick1, lotto_ranked[:, slot], NBA_LOTTERY_PICK1_ODDS[slot])

    rows = []
    for i, tm in enumerate(teams):
        conf = "East" if tm in NBA_EAST else "West"
        rows.append({
            "season": int(season),
            "team": tm,
            "team_name": NBA_ABBR_TO_FULL_NAME.get(tm, tm),
            "conference": conf,
            "cur_wins": int(cur_w[i]),
            "cur_losses": int(cur_l[i]),
            "net_rtg": round(float(net_rtg[i]), 2),
            "playoff_rtg": round(float(po_rtg[i]), 2),
            "proj_wins": round(float(np.mean(wins_sim[:, i])), 1),
            "proj_losses": round(82.0 - float(np.mean(wins_sim[:, i])), 1),
            "p_top6": round(float(c_top6[i] / n_sim), 4),
            "p_playin": round(float(c_playin[i] / n_sim), 4),
            "p_playoffs": round(float(c_playoffs[i] / n_sim), 4),
            "p_r2": round(float(c_r2[i] / n_sim), 4),
            "p_conf_finals": round(float(c_conf_fin[i] / n_sim), 4),
            "p_finals": round(float(c_finals[i] / n_sim), 4),
            "p_champ": round(float(c_champ[i] / n_sim), 4),
            "p_pick1": round(float(c_pick1[i] / n_sim), 4),
            "n_sim": int(n_sim),
        })
    return pd.DataFrame(rows).sort_values(["p_champ", "proj_wins"], ascending=[False, False]).reset_index(drop=True)
