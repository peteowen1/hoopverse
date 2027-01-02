"""Stint-level 5-on-5 PBP Reconstruction, Causal PBP EPV Player Ratings & Bayesian xRAPM.

Provides:
  1. ``extract_pbp_stints``: Reconstructs exact 5-on-5 on-court stints per ``(game_id, period)``
     from ``player_box`` starters + PBP ``sub_in_player_id`` / ``sub_out_player_id`` +
     within-period actor evidence correction, returning stint-level possessions, points,
     duration, and all 10 on-court ``athlete_id``s for both Men's NBA and Women's WNBA.
  2. ``build_causal_pbp_epv_player_ratings``: Strictly causal (``< game_date``) exponentially-
     decayed player PBP EPV skill ratings per regulation game (``pbp_epv_pm``,
     ``pbp_shoot_oe_pm``, ``pbp_create_pm``, ``pbp_play_pm``, ``pbp_reb_pm``, ``pbp_def_pm``).
  3. ``build_causal_xrapm_ratings``: Strictly causal (``< cutoff_date``) bi-weekly warm-started
     sparse-CG Bayesian **Offensive & Defensive xRAPM** (``xrapm_off``, ``xrapm_def``,
     ``xrapm_net`` in pts/100 possessions) regularized toward a strictly causal Box + PBP EPV
     prior (``theta_0``) with 365-day exponential decay.
  4. ``build_causal_team_xrapm_roster``: Pre-tipoff team roster aggregator computing
     expected-minute-weighted ``active_xrapm_off``, ``active_xrapm_def``, ``active_xrapm_net``,
     ``missing_xrapm_net``, ``missing_xrapm_star``, ``active_pbp_epv``, and ``missing_pbp_epv``.

Zero leakage: every emitted player and team rating on ``gdate`` uses strictly games & stints
with ``game_date < gdate``. 100% market-free.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.linalg import cg

from .constants import clean_player_box, get_league_config, normalize_team_abbr
from .epv import EPV_CREDIT_SHARES, EPVModel, ShotDualTrackModel
from .pbp import PBP_REQUIRED_COLS

# Empirically fitted player-blind zone expected points strictly <= 2025 PBP
# (NBA 2015-2025 n=2.46M shots; WNBA 2016-2025 n=315k shots).
EMPIRICAL_ZONE_XPTS: dict[str, dict[str, float]] = {
    "nba": {
        "rim": 1.2501,
        "paint": 0.8273,
        "mid": 0.8556,
        "c3": 1.1574,
        "ab3": 1.0408,
        "ft": 0.7711,
    },
    "wnba": {
        "rim": 1.2119,
        "paint": 0.7807,
        "mid": 0.7780,
        "c3": 1.0995,
        "ab3": 1.0001,
        "ft": 0.7963,
    },
}


def fit_empirical_zone_xpts(
    pbp: pd.DataFrame,
    *,
    train_max_season: int = 2025,
) -> dict[str, float]:
    """Fit player-blind spatial zone expected points strictly on seasons <= train_max_season."""
    df = pbp[pd.to_numeric(pbp["season"], errors="coerce").fillna(9999) <= train_max_season]
    is_fg = df["is_field_goal"].fillna(False).astype(bool).to_numpy()
    is_ft = df["is_free_throw"].fillna(False).astype(bool).to_numpy()
    pts = np.where(
        df["scoring_play"].fillna(False).astype(bool),
        pd.to_numeric(df["score_value"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64),
        0.0,
    )
    xr = pd.to_numeric(df["coordinate_x_raw"], errors="coerce").fillna(25.0).to_numpy(dtype=np.float64)
    yr = pd.to_numeric(df["coordinate_y_raw"], errors="coerce").fillna(12.0).to_numpy(dtype=np.float64)
    dx = np.abs(xr - 25.0)
    dy = np.clip(yr, -5.0, 90.0)
    gdist = np.sqrt(dx * dx + np.maximum(0.0, dy) ** 2)
    sdist = pd.to_numeric(df["shot_distance"], errors="coerce").fillna(pd.Series(gdist, index=df.index)).to_numpy(dtype=np.float64) if "shot_distance" in df.columns else gdist
    pts_a = pd.to_numeric(df["points_attempted"], errors="coerce") if "points_attempted" in df.columns else pd.Series(np.nan, index=df.index)
    txt_3 = df["text"].fillna("").astype(str).str.contains("three point|3-pt|3pt", case=False, regex=True) if "text" in df.columns else pd.Series(False, index=df.index)
    is_3 = np.where(pts_a.notna(), (pts_a >= 3.0), txt_3)

    z_c3 = is_fg & is_3 & (dy <= 10.5)
    z_ab3 = is_fg & is_3 & (dy > 10.5)
    z_rim = is_fg & (~is_3) & (sdist <= 4.5)
    z_pnt = is_fg & (~is_3) & (sdist > 4.5) & (sdist <= 11.0) & (dx <= 8.5)
    z_mid = is_fg & (~is_3) & (~z_rim) & (~z_pnt)
    return {
        "rim": round(float(pts[z_rim].mean()), 4) if z_rim.any() else 1.25,
        "paint": round(float(pts[z_pnt].mean()), 4) if z_pnt.any() else 0.82,
        "mid": round(float(pts[z_mid].mean()), 4) if z_mid.any() else 0.85,
        "c3": round(float(pts[z_c3].mean()), 4) if z_c3.any() else 1.15,
        "ab3": round(float(pts[z_ab3].mean()), 4) if z_ab3.any() else 1.04,
        "ft": round(float(pts[is_ft].mean()), 4) if is_ft.any() else 0.77,
    }

STINT_PBP_COLS: list[str] = list(dict.fromkeys([
    *PBP_REQUIRED_COLS,
    "is_substitution",
    "sub_in_player_id",
    "sub_out_player_id",
    "jump_ball_winner_player_id",
    "jump_ball_loser_player_id",
]))


BLOWOUT_WEIGHT_MODES: tuple[str, ...] = ("tanh_margin", "tanh_clock", "none")


def compute_blowout_stint_weights(
    pre_margin: np.ndarray | pd.Series | None,
    t_rem_eff: np.ndarray | pd.Series | None = None,
    *,
    mode: str = "tanh_margin",
    reg_sec: float = 2880.0,
    margin_scale: float = 20.0,
    margin_alpha: float = 0.60,
    clock_scale: float = 18.0,
    clock_alpha: float = 0.80,
    clock_gamma: float = 1.5,
    n_fallback: int | None = None,
) -> np.ndarray:
    """Compute smooth continuous blowout stint multipliers in ``(0, 1]`` (zero hard cliffs!).

    Supported modes:
      - ``"tanh_margin"`` (default): ``1 - alpha * tanh(|pre_margin| / s)^2``
        (default ``alpha=0.60, s=20.0``; strictly OOS-validated on NBA 2019-2025 RAPM).
      - ``"tanh_clock"``: ``1 - alpha_c * tanh(|pre_margin| / s_c)^2 * (1 - t_frac)^gamma``
        (default ``alpha_c=0.80, s_c=18.0, gamma=1.5``).
      - ``"none"``: uniform ``1.0`` weights.

    Falls back cleanly to ``1.0`` when ``pre_margin`` is ``None`` (or ``t_rem_eff`` is ``None``
    in ``"tanh_clock"`` mode) for 100% backwards compatibility with existing callers & caches.
    """
    m_mode = str(mode).strip().lower()
    if m_mode not in BLOWOUT_WEIGHT_MODES:
        raise ValueError(f"Unsupported blowout_weight_mode {mode!r}; expected one of {BLOWOUT_WEIGHT_MODES}")

    if pre_margin is None:
        return np.ones(int(n_fallback or 0), dtype=np.float64)

    m_raw = np.asarray(pre_margin, dtype=np.float64)
    m_abs = np.where(np.isfinite(m_raw), np.abs(m_raw), 0.0)
    if m_mode == "none":
        return np.ones(len(m_abs), dtype=np.float64)

    if m_mode == "tanh_margin":
        scale = max(1e-6, float(margin_scale))
        alpha = float(np.clip(margin_alpha, 0.0, 0.999))
        w = 1.0 - alpha * (np.tanh(m_abs / scale) ** 2)
        return np.clip(w, 1e-3, 1.0)

    # m_mode == "tanh_clock"
    if t_rem_eff is None:
        return np.ones(len(m_abs), dtype=np.float64)
    t_raw = np.asarray(t_rem_eff, dtype=np.float64)
    t_clean = np.where(np.isfinite(t_raw), t_raw, float(reg_sec))
    t_frac = np.clip(t_clean / max(1.0, float(reg_sec)), 0.0, 1.0)
    scale_c = max(1e-6, float(clock_scale))
    alpha_c = float(np.clip(clock_alpha, 0.0, 0.999))
    gamma_c = max(0.0, float(clock_gamma))
    w = 1.0 - alpha_c * (np.tanh(m_abs / scale_c) ** 2) * ((1.0 - t_frac) ** gamma_c)
    return np.clip(w, 1e-3, 1.0)


@dataclass(frozen=True)
class XRAPMConfig:
    half_life_days: float = 450.0
    solve_interval_days: int = 14
    ridge_lambda_off: float = 3000.0
    ridge_lambda_def: float = 3500.0
    prior_box_weight: float = 0.55
    prior_epv_weight: float = 0.45
    prior_def_hustle_weight: float = 0.0
    prior_def_matchup_weight: float = 0.0
    prior_def_unified_weight: float = 0.0
    prior_off_unified_weight: float = 0.0
    luck_adj_off_w: float = 0.25
    luck_adj_def_w: float = 0.25
    blowout_weight_mode: str = "tanh_margin"
    blowout_margin_scale: float = 20.0
    blowout_margin_alpha: float = 0.60
    blowout_clock_scale: float = 18.0
    blowout_clock_alpha: float = 0.80
    blowout_clock_gamma: float = 1.5
    min_stints_to_solve: int = 1500
    cg_tol: float = 1e-4
    cg_maxiter: int = 120


def _clean_id_arr(s: pd.Series) -> np.ndarray:
    if s is None:
        return np.array([], dtype=object)
    arr = np.where(s.notna(), s.astype(str).str.replace(r"\.0$", "", regex=True), "")
    return np.where((arr == "nan") | (arr == "None") | (arr == "<NA>"), "", arr)


def extract_pbp_stints(
    pbp: pd.DataFrame,
    player_box: pd.DataFrame,
    schedule: pd.DataFrame | None = None,
    *,
    league: str = "nba",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Reconstruct exact 5-on-5 stints from PBP substitutions + boxscore starters.

    Returns ``(stints_df, diagnostics_dict)`` where ``diagnostics_dict`` includes the
    exact fraction of 5-on-5 stints and correlation between reconstructed stint minutes
    and actual ``player_box.minutes``.
    """
    lcfg = get_league_config(league)
    valid_teams = lcfg["teams"]
    reg_sec = float(lcfg["reg_sec"])
    per_sec_reg = float(lcfg["period_sec"])
    ot_sec = float(lcfg["ot_sec"])

    # Clean boxscore to get exact per-game active players, team side, and Q1 starters
    pb = clean_player_box(player_box, schedule=schedule, league=league)
    pb_act = pb[~pb["dnp"]].copy()

    # Map (game_id, athlete_id) -> team_abbr, starter_flag, actual_minutes
    game_starters: dict[tuple[str, str], list[str]] = defaultdict(list)
    game_player_team: dict[tuple[str, str], str] = {}
    actual_min_map: dict[tuple[str, str], float] = {}
    for r in pb_act[["game_id", "team", "athlete_id", "is_starter", "minutes"]].itertuples(index=False):
        gid = str(r.game_id)
        tm = str(r.team)
        aid = str(r.athlete_id)
        game_player_team[(gid, aid)] = tm
        actual_min_map[(gid, aid)] = float(r.minutes)
        if float(r.is_starter) > 0.5:
            game_starters[(gid, tm)].append(aid)

    # Filter & sort PBP
    df = pbp.copy()
    if "season_type" in df.columns:
        df = df[pd.to_numeric(df["season_type"], errors="coerce").isin([2, 3, 5])].copy()
    df["home_team"] = df["home_team_abbrev"].map(lambda x: normalize_team_abbr(x, league=league))
    df["away_team"] = df["away_team_abbrev"].map(lambda x: normalize_team_abbr(x, league=league))
    df = df[df["home_team"].isin(valid_teams) & df["away_team"].isin(valid_teams)].copy()
    df["game_id"] = df["game_id"].astype(str)
    df["gdate"] = pd.to_datetime(df["game_date"], errors="coerce").dt.normalize()
    df["order_index"] = pd.to_numeric(df["order_index"], errors="coerce").fillna(0).astype(np.int64)
    df = df.sort_values(["gdate", "game_id", "order_index"]).reset_index(drop=True)

    # Optional neutral_site / playoffs lookup from schedule
    sc_neut: dict[str, bool] = {}
    sc_po: dict[str, float] = {}
    if schedule is not None and not schedule.empty:
        sc = schedule.drop_duplicates("game_id")
        g_s = sc["game_id"].astype(str).to_numpy()
        n_s = sc["neutral_site"].fillna(False).astype(bool).to_numpy() if "neutral_site" in sc.columns else np.zeros(len(sc), dtype=bool)
        st_s = pd.to_numeric(sc["season_type"], errors="coerce").fillna(2).to_numpy() if "season_type" in sc.columns else np.full(len(sc), 2.0)
        sc_neut = dict(zip(g_s, n_s))
        sc_po = dict(zip(g_s, (st_s == 3).astype(float)))

    # Pre-extract NumPy arrays for high-speed Python loop (~1-2s per season!)
    n = len(df)
    gids = df["game_id"].to_numpy()
    seasons = pd.to_numeric(df["season"], errors="coerce").fillna(0).to_numpy(dtype=np.int32)
    gdates = df["gdate"].to_numpy()
    h_teams = df["home_team"].to_numpy()
    a_teams = df["away_team"].to_numpy()
    periods = pd.to_numeric(df["period"], errors="coerce").fillna(1).to_numpy(dtype=np.int32)
    q_rem = pd.to_numeric(df["start_quarter_seconds_remaining"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)

    ht_id = pd.to_numeric(df["home_team_id"], errors="coerce").fillna(-1).to_numpy(dtype=np.int64)
    at_id = pd.to_numeric(df["away_team_id"], errors="coerce").fillna(-2).to_numpy(dtype=np.int64)
    tm_id = pd.to_numeric(df["team_id"], errors="coerce").fillna(-9).to_numpy(dtype=np.int64)
    off_id = pd.to_numeric(df["offense_team_id"], errors="coerce").fillna(-9).to_numpy(dtype=np.int64)
    pnum = pd.to_numeric(df["possession_number"], errors="coerce").fillna(-1).to_numpy(dtype=np.int64)

    sc_play = df["scoring_play"].fillna(False).astype(bool).to_numpy()
    sc_val = pd.to_numeric(df["score_value"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    play_pts = np.where(sc_play, np.maximum(0.0, sc_val), 0.0)

    # Strictly pre-release player-blind expected points per play (FG xpts_geo + FT league avg)
    # Used for luck-adjusted stint RAPM (scrubbing opponent 3P%/FT% hot-shooting variance!)
    if "play_xpts" in df.columns:
        play_xpts = pd.to_numeric(df["play_xpts"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    else:
        lg_ft = float(lcfg["prior_ft"])
        is_fg = df["is_field_goal"].fillna(False).astype(bool).to_numpy() if "is_field_goal" in df.columns else np.zeros(n, dtype=bool)
        is_ft = df["is_free_throw"].fillna(False).astype(bool).to_numpy() if "is_free_throw" in df.columns else np.zeros(n, dtype=bool)
        xr_c = pd.to_numeric(df["coordinate_x_raw"], errors="coerce").fillna(25.0).to_numpy(dtype=np.float64) if "coordinate_x_raw" in df.columns else np.full(n, 25.0)
        yr_c = pd.to_numeric(df["coordinate_y_raw"], errors="coerce").fillna(12.0).to_numpy(dtype=np.float64) if "coordinate_y_raw" in df.columns else np.full(n, 12.0)
        dx_c = np.abs(xr_c - 25.0)
        dy_c = np.clip(yr_c, -5.0, 90.0)
        gdist = np.sqrt(dx_c * dx_c + np.maximum(0.0, dy_c) ** 2)
        sdist = pd.to_numeric(df["shot_distance"], errors="coerce").fillna(pd.Series(gdist, index=df.index)).to_numpy(dtype=np.float64) if "shot_distance" in df.columns else gdist
        pts_a = pd.to_numeric(df["points_attempted"], errors="coerce") if "points_attempted" in df.columns else pd.Series(np.nan, index=df.index)
        txt_3 = df["text"].fillna("").astype(str).str.contains("three point|3-pt|3pt", case=False, regex=True) if "text" in df.columns else pd.Series(False, index=df.index)
        is_3 = np.where(pts_a.notna(), (pts_a >= 3.0), txt_3)
        # Empirically fitted <= 2025 zone expected points (NBA vs WNBA, zero hand-typed guesses)
        zx = EMPIRICAL_ZONE_XPTS.get(str(league).lower(), EMPIRICAL_ZONE_XPTS["nba"])
        fg_x = np.where(
            is_3,
            np.where(dy_c <= 10.5, zx["c3"], zx["ab3"]),
            np.where(sdist <= 4.5, zx["rim"], np.where((sdist <= 11.0) & (dx_c <= 8.5), zx["paint"], zx["mid"])),
        )
        play_xpts = np.where(is_fg, fg_x, np.where(is_ft, zx["ft"], 0.0))

    is_sub = (
        df["is_substitution"].fillna(False).astype(bool).to_numpy()
        if "is_substitution" in df.columns
        else df["type_text"].fillna("").astype(str).str.contains("Substitution", case=False).to_numpy()
    )
    sub_in = _clean_id_arr(df["sub_in_player_id"]) if "sub_in_player_id" in df.columns else np.full(n, "", dtype=object)
    sub_out = _clean_id_arr(df["sub_out_player_id"]) if "sub_out_player_id" in df.columns else np.full(n, "", dtype=object)

    # Active participant IDs for period-start actor inference
    actor_cols = [
        c for c in (
            "shooter_player_id", "assist_player_id", "rebound_player_id",
            "steal_player_id", "block_player_id", "turnover_player_id",
            "foul_player_id", "jump_ball_winner_player_id", "jump_ball_loser_player_id",
        )
        if c in df.columns
    ]
    actor_arrs = [_clean_id_arr(df[c]) for c in actor_cols]

    # Identify game boundaries
    g_breaks = np.flatnonzero(np.concatenate(([True], gids[1:] != gids[:-1], [True])))

    rows: list[tuple[Any, ...]] = []
    recon_sec: dict[tuple[str, str], float] = defaultdict(float)
    n_total_stints = 0
    n_valid_5v5 = 0
    sec_total = 0.0
    sec_valid_5v5 = 0.0

    for g_i in range(len(g_breaks) - 1):
        g_lo, g_hi = int(g_breaks[g_i]), int(g_breaks[g_i + 1])
        gid = str(gids[g_lo])
        szn = int(seasons[g_lo])
        gd = gdates[g_lo]
        ht = str(h_teams[g_lo])
        at = str(a_teams[g_lo])
        hid = int(ht_id[g_lo])
        aid_tm = int(at_id[g_lo])
        neut = bool(sc_neut.get(gid, False))
        po_f = float(sc_po.get(gid, 0.0))

        q1_h = game_starters.get((gid, ht), [])[:5]
        q1_a = game_starters.get((gid, at), [])[:5]
        if len(q1_h) != 5 or len(q1_a) != 5:
            continue

        # Split game into periods
        p_slice = periods[g_lo:g_hi]
        p_breaks = np.flatnonzero(np.concatenate(([True], p_slice[1:] != p_slice[:-1], [True])))
        prev_end = [list(q1_h), list(q1_a)]
        cum_h_pts = 0.0
        cum_a_pts = 0.0

        for p_i in range(len(p_breaks) - 1):
            lo = g_lo + int(p_breaks[p_i])
            hi = g_lo + int(p_breaks[p_i + 1])
            per = int(periods[lo])
            p_len = per_sec_reg if per <= 4 else ot_sec

            # Pass 1: infer exact 5-man starting lineup for this period
            if per == 1:
                cur_lineup = [set(q1_h), set(q1_a)]
                start_idx = lo
            else:
                # Apply explicit period-start subs logged at clock >= p_len - 1.0
                cand = [set(prev_end[0]), set(prev_end[1])]
                start_idx = lo
                while start_idx < hi and is_sub[start_idx] and q_rem[start_idx] >= (p_len - 1.0):
                    si = sub_in[start_idx]
                    so = sub_out[start_idx]
                    t_si = game_player_team.get((gid, si), "")
                    t_so = game_player_team.get((gid, so), "")
                    side = 0 if (t_si == ht or t_so == ht or tm_id[start_idx] == hid) else (
                        1 if (t_si == at or t_so == at or tm_id[start_idx] == aid_tm) else -1
                    )
                    if side in (0, 1):
                        if so:
                            cand[side].discard(so)
                        if si and game_player_team.get((gid, si), "") in (ht, at):
                            cand[side].add(si)
                    start_idx += 1

                # Forward evidence scan for players who acted or subbed OUT before subbing IN
                subbed_in: list[set[str]] = [set(), set()]
                must_start: list[list[str]] = [[], []]
                must_start_set: list[set[str]] = [set(), set()]
                cant_start: list[set[str]] = [set(), set()]

                for idx in range(start_idx, hi):
                    if is_sub[idx]:
                        si = sub_in[idx]
                        so = sub_out[idx]
                        t_si = game_player_team.get((gid, si), "")
                        t_so = game_player_team.get((gid, so), "")
                        side = 0 if (t_si == ht or t_so == ht or tm_id[idx] == hid) else (
                            1 if (t_si == at or t_so == at or tm_id[idx] == aid_tm) else -1
                        )
                        if side in (0, 1):
                            if so and (so not in subbed_in[side]) and (so not in cant_start[side]) and (so not in must_start_set[side]):
                                if game_player_team.get((gid, so), "") == (ht if side == 0 else at):
                                    must_start[side].append(so)
                                    must_start_set[side].add(so)
                            if si:
                                if (si not in must_start_set[side]) and (si not in subbed_in[side]):
                                    cant_start[side].add(si)
                                subbed_in[side].add(si)
                    else:
                        for arr in actor_arrs:
                            pid = arr[idx]
                            if not pid:
                                continue
                            ptm = game_player_team.get((gid, pid), "")
                            side = 0 if ptm == ht else (1 if ptm == at else -1)
                            if side in (0, 1):
                                if (pid not in subbed_in[side]) and (pid not in cant_start[side]) and (pid not in must_start_set[side]):
                                    must_start[side].append(pid)
                                    must_start_set[side].add(pid)

                cur_lineup = [set(), set()]
                for side, q1_def in ((0, q1_h), (1, q1_a)):
                    chosen = list(must_start[side][:5])
                    chosen_set = set(chosen)
                    if len(chosen) < 5:
                        for p in cand[side]:
                            if p not in chosen_set and p not in cant_start[side]:
                                chosen.append(p)
                                chosen_set.add(p)
                                if len(chosen) == 5:
                                    break
                    if len(chosen) < 5:
                        for p in prev_end[side]:
                            if p not in chosen_set and p not in cant_start[side]:
                                chosen.append(p)
                                chosen_set.add(p)
                                if len(chosen) == 5:
                                    break
                    if len(chosen) < 5:
                        for p in q1_def:
                            if p not in chosen_set and p not in cant_start[side]:
                                chosen.append(p)
                                chosen_set.add(p)
                                if len(chosen) == 5:
                                    break
                    cur_lineup[side] = set(chosen[:5])

            # Pass 2: walk through period, batching simultaneous subs and emitting stints
            stint_start = p_len
            h_pts = 0.0
            a_pts = 0.0
            h_xpts = 0.0
            a_xpts = 0.0
            h_poss_set: set[int] = set()
            a_poss_set: set[int] = set()

            def _flush(end_sec: float) -> None:
                nonlocal n_total_stints, n_valid_5v5, sec_total, sec_valid_5v5
                nonlocal h_pts, a_pts, h_xpts, a_xpts, h_poss_set, a_poss_set
                nonlocal cum_h_pts, cum_a_pts
                dur = max(0.0, stint_start - end_sec)
                if dur <= 0.0 and h_pts <= 0.0 and a_pts <= 0.0 and h_xpts <= 0.0 and a_xpts <= 0.0:
                    return
                stint_pre_margin = cum_h_pts - cum_a_pts
                cum_h_pts += h_pts
                cum_a_pts += a_pts
                stint_t_rem = float(
                    np.clip(
                        (4.0 - per) * per_sec_reg + stint_start if per <= 4 else stint_start,
                        0.0,
                        reg_sec,
                    )
                )
                n_total_stints += 1
                sec_total += dur
                if len(cur_lineup[0]) == 5 and len(cur_lineup[1]) == 5:
                    n_valid_5v5 += 1
                    sec_valid_5v5 += dur
                    h5 = sorted(cur_lineup[0])
                    a5 = sorted(cur_lineup[1])
                    for p in h5:
                        recon_sec[(gid, p)] += dur
                    for p in a5:
                        recon_sec[(gid, p)] += dur
                    hp = float(len(h_poss_set))
                    ap = float(len(a_poss_set))
                    # Fallback possession estimate if possession_number missing in older PBP
                    if hp == 0.0 and ap == 0.0 and dur > 0.0:
                        est_p = dur / (14.4 if league == "nba" else 15.0)
                        hp = 0.5 * est_p
                        ap = 0.5 * est_p
                    rows.append((
                        gid, szn, gd, per, ht, at, neut, po_f,
                        dur, hp, ap, h_pts, a_pts, h_xpts, a_xpts,
                        stint_pre_margin, stint_t_rem,
                        h5[0], h5[1], h5[2], h5[3], h5[4],
                        a5[0], a5[1], a5[2], a5[3], a5[4],
                    ))
                h_pts = 0.0
                a_pts = 0.0
                h_xpts = 0.0
                a_xpts = 0.0
                h_poss_set = set()
                a_poss_set = set()

            idx = start_idx
            while idx < hi:
                if is_sub[idx]:
                    c_sec = float(np.clip(q_rem[idx], 0.0, p_len))
                    if c_sec < stint_start or h_pts > 0.0 or a_pts > 0.0 or h_xpts > 0.0 or a_xpts > 0.0:
                        _flush(c_sec)
                        stint_start = c_sec
                    # Apply all simultaneous substitutions at the exact same clock timestamp
                    while idx < hi and is_sub[idx] and abs(float(np.clip(q_rem[idx], 0.0, p_len)) - c_sec) <= 1e-6:
                        si = sub_in[idx]
                        so = sub_out[idx]
                        t_si = game_player_team.get((gid, si), "")
                        t_so = game_player_team.get((gid, so), "")
                        side = 0 if (t_si == ht or t_so == ht or tm_id[idx] == hid) else (
                            1 if (t_si == at or t_so == at or tm_id[idx] == aid_tm) else -1
                        )
                        if side in (0, 1):
                            if so:
                                cur_lineup[side].discard(so)
                            if si and game_player_team.get((gid, si), "") == (ht if side == 0 else at):
                                cur_lineup[side].add(si)
                        idx += 1
                    continue

                # Accumulate points, expected points & unique possessions
                pts_i = play_pts[idx]
                if pts_i > 0.0:
                    if tm_id[idx] == hid:
                        h_pts += pts_i
                    elif tm_id[idx] == aid_tm:
                        a_pts += pts_i
                xpts_i = play_xpts[idx]
                if xpts_i > 0.0:
                    if tm_id[idx] == hid:
                        h_xpts += xpts_i
                    elif tm_id[idx] == aid_tm:
                        a_xpts += xpts_i
                pn = int(pnum[idx])
                if pn > 0:
                    eo = off_id[idx] if off_id[idx] > 0 else tm_id[idx]
                    if eo == hid:
                        h_poss_set.add(pn)
                    elif eo == aid_tm:
                        a_poss_set.add(pn)
                idx += 1

            _flush(0.0)
            prev_end = [sorted(cur_lineup[0]), sorted(cur_lineup[1])]

    cols = [
        "game_id", "season", "gdate", "period", "home_team", "away_team",
        "neutral_site", "is_playoffs",
        "duration_sec", "home_poss", "away_poss", "home_pts", "away_pts", "home_xpts", "away_xpts",
        "pre_margin", "t_rem_eff",
        "h1", "h2", "h3", "h4", "h5", "a1", "a2", "a3", "a4", "a5",
    ]
    stints_df = pd.DataFrame(rows, columns=cols)

    # Diagnostic check: compare reconstructed stint minutes vs actual player_box.minutes
    act_list: list[float] = []
    rec_list: list[float] = []
    for k, r_sec in recon_sec.items():
        if k in actual_min_map:
            act_list.append(actual_min_map[k])
            rec_list.append(r_sec / 60.0)
    if len(act_list) >= 50:
        act_arr = np.asarray(act_list, dtype=np.float64)
        rec_arr = np.asarray(rec_list, dtype=np.float64)
        min_corr = float(np.corrcoef(act_arr, rec_arr)[0, 1])
        min_mae = float(np.mean(np.abs(act_arr - rec_arr)))
    else:
        min_corr, min_mae = np.nan, np.nan

    diag = {
        "league": league,
        "n_stints_total": int(n_total_stints),
        "n_stints_5v5": int(n_valid_5v5),
        "pct_stints_5v5": round(100.0 * n_valid_5v5 / max(1, n_total_stints), 2),
        "pct_seconds_5v5": round(100.0 * sec_valid_5v5 / max(1.0, sec_total), 2),
        "n_player_games_checked": int(len(act_list)),
        "minutes_corr": round(min_corr, 4) if np.isfinite(min_corr) else None,
        "minutes_mae": round(min_mae, 3) if np.isfinite(min_mae) else None,
    }
    return stints_df, diag


def load_or_extract_pbp_stints(
    league: str = "nba",
    seasons: list[int] | tuple[int, ...] | None = None,
    *,
    force_rebuild: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load cached 5-on-5 stints parquet for ``league`` + ``seasons``, or extract & cache on disk."""
    from .ingest import get_league_cache_dir, load_league_cache, load_league_pbp

    lg = str(league).strip().lower()
    cdir = get_league_cache_dir(lg)
    pb, _, sc = load_league_cache(lg, cache_dir=cdir)
    if seasons is None:
        szns = sorted(int(s) for s in pb["season"].dropna().unique())
        # Default to modern PBP stint window (2015+ NBA, 2016+ WNBA) for fast xRAPM solves
        min_def = 2015 if lg == "nba" else 2016
        szns = [s for s in szns if s >= min_def]
    else:
        szns = sorted({int(s) for s in seasons})

    cache_path = cdir / f"stints_{lg}_{min(szns)}_{max(szns)}.parquet"
    if cache_path.exists() and not force_rebuild and cache_path.stat().st_size > 1024:
        stints_df = pd.read_parquet(cache_path)
        return stints_df, {
            "league": lg,
            "cached": True,
            "path": str(cache_path),
            "n_stints_5v5": int(len(stints_df)),
            "seasons": [int(min(szns)), int(max(szns))],
        }

    pb_sub = pb[pb["season"].isin(szns)].copy()
    sc_sub = sc[sc["season"].isin(szns)].copy() if not sc.empty else sc
    raw_pbp = load_league_pbp(lg, seasons=szns, columns=STINT_PBP_COLS, cache_dir=cdir)
    stints_df, diag = extract_pbp_stints(raw_pbp, pb_sub, sc_sub, league=lg)
    tmp = cache_path.with_suffix(".parquet.tmp")
    stints_df.to_parquet(tmp, index=False)
    tmp.replace(cache_path)
    diag["cached"] = False
    diag["path"] = str(cache_path)
    return stints_df, diag


def compute_per_game_pbp_epv(
    pbp_df: pd.DataFrame,
    shot_model: ShotDualTrackModel,
    epv_model: EPVModel,
    *,
    league: str = "nba",
) -> pd.DataFrame:
    """Compute per-(game_id, athlete_id) Track A PBP EPV credits (strictly player-agnostic xpts_geo/epv_geo)."""
    lcfg = get_league_config(league)
    lg_ft = float(lcfg["prior_ft"])
    oreb_rate = float(lcfg["prior_orb"])

    epv_before = epv_model.predict_epv(pbp_df)
    is_fg = pbp_df["is_field_goal"].to_numpy() > 0.5
    xpts_geo = np.zeros(len(pbp_df), dtype=np.float64)
    if is_fg.any():
        _, xpts_fg = shot_model.predict_geo(pbp_df.loc[is_fg])
        xpts_geo[is_fg] = xpts_fg

    gids = pbp_df["game_id"].to_numpy()
    seasons = pbp_df["season"].to_numpy(dtype=np.int32)
    gdates = pbp_df["gdate"].to_numpy()
    is_ft = pbp_df["is_free_throw"].to_numpy() > 0.5
    is_reb = pbp_df["is_rebound"].to_numpy() > 0.5
    is_oreb = pbp_df["is_offensive_rebound"].to_numpy() > 0.5
    is_tov = pbp_df["is_turnover"].to_numpy() > 0.5
    is_ltov = pbp_df["is_live_ball_turnover"].to_numpy() > 0.5
    is_stl = pbp_df["is_steal"].to_numpy() > 0.5
    is_blk = pbp_df["is_block"].to_numpy() > 0.5
    is_sfoul = pbp_df["is_shooting_foul"].to_numpy() > 0.5
    play_pts = pbp_df["play_pts"].to_numpy(dtype=np.float64)

    sh_id = pbp_df["shooter_player_id"].to_numpy()
    as_id = pbp_df["assist_player_id"].to_numpy()
    rb_id = pbp_df["rebound_player_id"].to_numpy()
    tv_id = pbp_df["turnover_player_id"].to_numpy()
    st_id = pbp_df["steal_player_id"].to_numpy()
    bl_id = pbp_df["block_player_id"].to_numpy()
    fl_id = pbp_df["foul_player_id"].to_numpy()

    base_epv = epv_model.base_poss_epv
    sc_epv = epv_model.second_chance_epv
    trans_b = epv_model.live_tov_trans_bonus

    # Map (gid, pid) -> [shooting, creation, playmaking, rebounding, defense]
    acc: dict[tuple[str, str], list[float]] = {}
    meta_szn: dict[str, int] = {}
    meta_gd: dict[str, Any] = {}

    def _add(gid: str, pid: str, slot: int, val: float) -> None:
        if not pid or pid == "nan":
            return
        k = (gid, pid)
        arr = acc.get(k)
        if arr is None:
            arr = [0.0, 0.0, 0.0, 0.0, 0.0]
            acc[k] = arr
        arr[slot] += val

    w_ast = float(EPV_CREDIT_SHARES["assist"])
    w_blk = float(EPV_CREDIT_SHARES["block"])
    w_oreb = float(EPV_CREDIT_SHARES["oreb"])
    w_dreb = float(EPV_CREDIT_SHARES["dreb"])

    for i in range(len(pbp_df)):
        gid = gids[i]
        if gid not in meta_szn:
            meta_szn[gid] = int(seasons[i])
            meta_gd[gid] = gdates[i]

        if is_fg[i]:
            xg = float(xpts_geo[i])
            pts = float(play_pts[i])
            eb = float(epv_before[i])
            _add(gid, sh_id[i], 0, pts - xg)
            ap = as_id[i]
            if ap:
                a_lift = w_ast * xg
                _add(gid, ap, 2, a_lift)
                _add(gid, sh_id[i], 1, (xg - eb) - 0.50 * a_lift)
            else:
                _add(gid, sh_id[i], 1, xg - eb)
            bp = bl_id[i]
            if is_blk[i] and bp:
                _add(gid, bp, 4, w_blk * xg)
        elif is_ft[i]:
            _add(gid, sh_id[i], 0, float(play_pts[i]) - lg_ft)
        elif is_reb[i]:
            rp = rb_id[i]
            if rp:
                if is_oreb[i]:
                    _add(gid, rp, 3, w_oreb * sc_epv)
                else:
                    _add(gid, rp, 3, w_dreb * oreb_rate * sc_epv)
        elif is_tov[i]:
            tov_cost = float(epv_before[i]) + (trans_b if is_ltov[i] else 0.0)
            _add(gid, tv_id[i], 2, -tov_cost)
            sp = st_id[i]
            if is_stl[i] and sp:
                _add(gid, sp, 4, tov_cost)
        elif is_sfoul[i]:
            fp = fl_id[i]
            if fp:
                _add(gid, fp, 4, -(2.0 * lg_ft - base_epv))

    rows = [
        (
            gid, meta_szn[gid], meta_gd[gid], pid,
            v[0], v[1], v[2], v[3], v[4], v[0] + v[1] + v[2] + v[3] + v[4],
        )
        for (gid, pid), v in acc.items()
    ]
    return pd.DataFrame(
        rows,
        columns=[
            "game_id", "season", "gdate", "athlete_id",
            "epv_shooting_g", "epv_creation_g", "epv_playmaking_g",
            "epv_rebounding_g", "epv_defense_g", "epv_total_g",
        ],
    )


def build_causal_pbp_epv_player_ratings(
    per_game_epv: pd.DataFrame,
    player_box: pd.DataFrame,
    schedule: pd.DataFrame | None = None,
    *,
    league: str = "nba",
    half_life_games: float = 35.0,
    prior_minutes: float = 450.0,
) -> pd.DataFrame:
    """Build strictly causal (< gdate) per-reg-game PBP EPV ratings aligned to every active boxscore row."""
    lcfg = get_league_config(league)
    reg_min = float(lcfg["reg_minutes"])

    pb = clean_player_box(player_box, schedule=schedule, league=league)
    pb_act = pb[~pb["dnp"]].sort_values(["gdate", "game_id", "athlete_id"]).reset_index(drop=True)

    epv_map: dict[tuple[str, str], tuple[float, float, float, float, float, float]] = {}
    if per_game_epv is not None and not per_game_epv.empty:
        for r in per_game_epv[
            [
                "game_id", "athlete_id",
                "epv_shooting_g", "epv_creation_g", "epv_playmaking_g",
                "epv_rebounding_g", "epv_defense_g", "epv_total_g",
            ]
        ].itertuples(index=False):
            epv_map[(str(r.game_id), str(r.athlete_id))] = (
                float(r.epv_shooting_g), float(r.epv_creation_g), float(r.epv_playmaking_g),
                float(r.epv_rebounding_g), float(r.epv_defense_g), float(r.epv_total_g),
            )

    uniq_aids, aid_idx = np.unique(pb_act["athlete_id"].to_numpy(), return_inverse=True)
    n_p = len(uniq_aids)
    gids = pb_act["game_id"].to_numpy()
    aids = pb_act["athlete_id"].to_numpy()
    gdates = pb_act["gdate"].to_numpy()
    gdays = gdates.astype("datetime64[D]").astype(np.int64)
    mins = pb_act["minutes"].to_numpy(dtype=np.float64)

    d_g = 0.5 ** (1.0 / half_life_games)
    epv_num = np.zeros((n_p, 6), dtype=np.float64)
    min_den = np.zeros(n_p, dtype=np.float64)

    n = len(pb_act)
    out_mat = np.empty((n, 6), dtype=np.float64)
    out_neff = np.empty(n, dtype=np.float64)
    change_idx = np.flatnonzero(np.concatenate(([True], gdays[1:] != gdays[:-1], [True])))

    for b_i in range(len(change_idx) - 1):
        lo, hi = int(change_idx[b_i]), int(change_idx[b_i + 1])
        sl = aid_idx[lo:hi]
        denom = min_den[sl] + prior_minutes
        # Strictly pre-date shrunk EPV per regulation game (48m NBA / 40m WNBA)
        out_mat[lo:hi] = (epv_num[sl] / denom[:, None]) * reg_min
        out_neff[lo:hi] = min_den[sl]

        # Post-date updates ONLY AFTER gdate completes
        for idx in range(lo, hi):
            vals = epv_map.get((gids[idx], aids[idx]))
            if vals is None:
                continue
            pi = int(aid_idx[idx])
            m = mins[idx]
            if m <= 0.0:
                continue
            epv_num[pi] = d_g * epv_num[pi] + np.asarray(vals, dtype=np.float64)
            min_den[pi] = d_g * min_den[pi] + m

    return pd.DataFrame({
        "game_id": gids,
        "season": pb_act["season"].to_numpy(dtype=np.int32),
        "gdate": gdates,
        "team": pb_act["team"].to_numpy(),
        "athlete_id": aids,
        "player_name": pb_act["athlete_display_name"].astype(str).to_numpy(),
        "pbp_shoot_oe_pm": out_mat[:, 0],
        "pbp_create_pm": out_mat[:, 1],
        "pbp_play_pm": out_mat[:, 2],
        "pbp_reb_pm": out_mat[:, 3],
        "pbp_def_pm": out_mat[:, 4],
        "pbp_epv_pm": out_mat[:, 5],
        "pbp_epv_off_pm": out_mat[:, 0] + out_mat[:, 1] + out_mat[:, 2] + 0.5 * out_mat[:, 3],
        "pbp_epv_min_eff": out_neff,
    })


def build_causal_xrapm_ratings(
    stints_df: pd.DataFrame,
    player_box: pd.DataFrame,
    *,
    player_impact: pd.DataFrame | None = None,
    pbp_epv_ratings: pd.DataFrame | None = None,
    hustle_ratings: pd.DataFrame | None = None,
    matchup_ratings: pd.DataFrame | None = None,
    unified_def_prior: pd.DataFrame | None = None,
    unified_off_prior: pd.DataFrame | None = None,
    schedule: pd.DataFrame | None = None,
    league: str = "nba",
    config: XRAPMConfig | None = None,
) -> pd.DataFrame:
    """Solve strictly causal bi-weekly Bayesian Offensive & Defensive xRAPM (pts/100 poss).

    Every game on ``gdate`` receives the latest xRAPM snapshot solved strictly on stints
    with ``stint_gdate < cutoff_date <= gdate`` and regularized toward the strictly causal
    Box + PBP EPV prior ``theta_0`` at ``cutoff_date``.

    Sign convention (higher = better for ALL three columns):
      - ``xrapm_off``: offensive points added per 100 possessions
      - ``xrapm_def``: defensive points prevented per 100 possessions (sign-flipped from allowed!)
      - ``xrapm_net``: ``xrapm_off + xrapm_def``
    """
    cfg = config or XRAPMConfig()
    lcfg = get_league_config(league)
    mu_lg = float(lcfg["prior_ortg"])
    hca_prior = float(lcfg["hca_prior"])
    reg_sec = float(lcfg["reg_sec"])

    st = stints_df.sort_values(["gdate", "game_id", "period"]).reset_index(drop=True)
    pb = clean_player_box(player_box, schedule=schedule, league=league)
    pb_act = pb[~pb["dnp"]].sort_values(["gdate", "game_id", "athlete_id"]).reset_index(drop=True)

    # Universe of players across stints + active boxscores
    st_pids = np.unique(st[["h1", "h2", "h3", "h4", "h5", "a1", "a2", "a3", "a4", "a5"]].to_numpy().ravel())
    pb_pids = pb_act["athlete_id"].unique()
    all_pids = np.unique(np.concatenate([st_pids, pb_pids]))
    pid_to_idx = {str(p): i for i, p in enumerate(all_pids)}
    n_p = len(all_pids)

    # Build strictly causal per-day prior lookup (Box impact + PBP EPV split into off/def pts/100)
    # Note: box impact is per-reg-game; scale to ~pts/100 poss and split ~60% off / 40% def
    prior_events_days: list[int] = []
    prior_events_pid: list[int] = []
    prior_events_off: list[float] = []
    prior_events_def: list[float] = []

    box_map: dict[tuple[str, str], float] = {}
    if player_impact is not None and not player_impact.empty:
        for r in player_impact[["game_id", "athlete_id", "hoop_impact"]].itertuples(index=False):
            box_map[(str(r.game_id), str(r.athlete_id))] = float(r.hoop_impact)

    epv_map: dict[tuple[str, str], tuple[float, float]] = {}
    if pbp_epv_ratings is not None and not pbp_epv_ratings.empty:
        for r in pbp_epv_ratings[["game_id", "athlete_id", "pbp_epv_off_pm", "pbp_def_pm", "pbp_reb_pm"]].itertuples(index=False):
            epv_map[(str(r.game_id), str(r.athlete_id))] = (
                float(r.pbp_epv_off_pm),
                float(r.pbp_def_pm) + 0.5 * float(r.pbp_reb_pm),
            )

    hustle_def_map: dict[tuple[str, str], float] = {}
    if hustle_ratings is not None and not hustle_ratings.empty and "hustle_def_pm" in hustle_ratings.columns:
        for r in hustle_ratings[["game_id", "athlete_id", "hustle_def_pm"]].itertuples(index=False):
            hustle_def_map[(str(r.game_id), str(r.athlete_id))] = float(r.hustle_def_pm)

    matchup_def_map: dict[tuple[str, str], float] = {}
    if matchup_ratings is not None and not matchup_ratings.empty and "matchup_def_dpts100" in matchup_ratings.columns:
        for r in matchup_ratings[["game_id", "athlete_id", "matchup_def_dpts100"]].itertuples(index=False):
            matchup_def_map[(str(r.game_id), str(r.athlete_id))] = float(r.matchup_def_dpts100)

    unified_def_map: dict[tuple[str, str], float] = {}
    if unified_def_prior is not None and not unified_def_prior.empty and "unified_def_prior" in unified_def_prior.columns:
        for r in unified_def_prior[["game_id", "athlete_id", "unified_def_prior"]].itertuples(index=False):
            unified_def_map[(str(r.game_id), str(r.athlete_id))] = float(r.unified_def_prior)

    unified_off_map: dict[tuple[str, str], float] = {}
    if unified_off_prior is not None and not unified_off_prior.empty and "unified_off_prior" in unified_off_prior.columns:
        for r in unified_off_prior[["game_id", "athlete_id", "unified_off_prior"]].itertuples(index=False):
            unified_off_map[(str(r.game_id), str(r.athlete_id))] = float(r.unified_off_prior)

    pb_gdays = pb_act["gdate"].to_numpy().astype("datetime64[D]").astype(np.int64)
    pb_gids = pb_act["game_id"].to_numpy()
    pb_aids = pb_act["athlete_id"].to_numpy()

    # Pre-index stint player integer indices & targets
    n_st = len(st)
    st_gdays = st["gdate"].to_numpy().astype("datetime64[D]").astype(np.int64)
    h_cols = np.column_stack([[pid_to_idx[str(x)] for x in st[c].to_numpy()] for c in ("h1", "h2", "h3", "h4", "h5")])
    a_cols = np.column_stack([[pid_to_idx[str(x)] for x in st[c].to_numpy()] for c in ("a1", "a2", "a3", "a4", "a5")])
    h_poss = np.maximum(0.0, st["home_poss"].to_numpy(dtype=np.float64))
    a_poss = np.maximum(0.0, st["away_poss"].to_numpy(dtype=np.float64))
    h_pts = st["home_pts"].to_numpy(dtype=np.float64)
    a_pts = st["away_pts"].to_numpy(dtype=np.float64)
    has_xpts = ("home_xpts" in st.columns) and ("away_xpts" in st.columns)
    h_xpts = st["home_xpts"].to_numpy(dtype=np.float64) if has_xpts else h_pts
    a_xpts = st["away_xpts"].to_numpy(dtype=np.float64) if has_xpts else a_pts
    w_la_off = float(cfg.luck_adj_off_w) if has_xpts else 0.0
    w_la_def = float(cfg.luck_adj_def_w) if has_xpts else 0.0
    h_pts_off = (1.0 - w_la_off) * h_pts + w_la_off * h_xpts
    a_pts_off = (1.0 - w_la_off) * a_pts + w_la_off * a_xpts
    h_pts_def = (1.0 - w_la_def) * h_pts + w_la_def * h_xpts
    a_pts_def = (1.0 - w_la_def) * a_pts + w_la_def * a_xpts
    is_neut = st["neutral_site"].to_numpy(dtype=bool)
    if "pre_margin" in st.columns:
        st_blow_w = compute_blowout_stint_weights(
            st["pre_margin"].to_numpy(dtype=np.float64),
            st["t_rem_eff"].to_numpy(dtype=np.float64) if "t_rem_eff" in st.columns else None,
            mode=cfg.blowout_weight_mode,
            reg_sec=reg_sec,
            margin_scale=cfg.blowout_margin_scale,
            margin_alpha=cfg.blowout_margin_alpha,
            clock_scale=cfg.blowout_clock_scale,
            clock_alpha=cfg.blowout_clock_alpha,
            clock_gamma=cfg.blowout_clock_gamma,
        )
    else:
        st_blow_w = np.ones(n_st, dtype=np.float64)

    dim = 2 * n_p + 2
    idx_mu = 2 * n_p
    idx_hca = 2 * n_p + 1

    obs_days_list: list[np.ndarray] = []
    obs_y_off_list: list[np.ndarray] = []
    obs_y_def_list: list[np.ndarray] = []
    obs_poss_list: list[np.ndarray] = []
    obs_blow_list: list[np.ndarray] = []
    obs_rows_off: list[np.ndarray] = []
    obs_rows_def: list[np.ndarray] = []
    obs_hca_list: list[np.ndarray] = []

    m_h = h_poss > 0.25
    if m_h.any():
        obs_days_list.append(st_gdays[m_h])
        obs_y_off_list.append(np.clip(100.0 * (h_pts_off[m_h] / h_poss[m_h]) - mu_lg, -180.0, 220.0))
        obs_y_def_list.append(np.clip(100.0 * (h_pts_def[m_h] / h_poss[m_h]) - mu_lg, -180.0, 220.0))
        obs_poss_list.append(h_poss[m_h])
        obs_blow_list.append(st_blow_w[m_h])
        obs_rows_off.append(h_cols[m_h])
        obs_rows_def.append(a_cols[m_h])
        obs_hca_list.append(np.where(is_neut[m_h], 0.0, 0.5))

    m_a = a_poss > 0.25
    if m_a.any():
        obs_days_list.append(st_gdays[m_a])
        obs_y_off_list.append(np.clip(100.0 * (a_pts_off[m_a] / a_poss[m_a]) - mu_lg, -180.0, 220.0))
        obs_y_def_list.append(np.clip(100.0 * (a_pts_def[m_a] / a_poss[m_a]) - mu_lg, -180.0, 220.0))
        obs_poss_list.append(a_poss[m_a])
        obs_blow_list.append(st_blow_w[m_a])
        obs_rows_off.append(a_cols[m_a])
        obs_rows_def.append(h_cols[m_a])
        obs_hca_list.append(np.where(is_neut[m_a], 0.0, -0.5))

    obs_days = np.concatenate(obs_days_list)
    obs_y_off = np.concatenate(obs_y_off_list)
    obs_y_def = np.concatenate(obs_y_def_list)
    obs_poss = np.concatenate(obs_poss_list)
    obs_blow = np.concatenate(obs_blow_list)
    obs_off = np.vstack(obs_rows_off)
    obs_def = np.vstack(obs_rows_def)
    obs_hca = np.concatenate(obs_hca_list)

    # Sort all stint observations chronologically by day
    order = np.argsort(obs_days, kind="mergesort")
    obs_days = obs_days[order]
    obs_y_off = obs_y_off[order]
    obs_y_def = obs_y_def[order]
    obs_poss = obs_poss[order]
    obs_blow = obs_blow[order]
    obs_off = obs_off[order]
    obs_def = obs_def[order]
    obs_hca = obs_hca[order]
    n_obs = len(obs_days)
    asymmetric_la = abs(w_la_off - w_la_def) > 1e-6

    # Pre-build sparse design matrix X_all once (shape [n_obs, dim], 12 non-zeros per row!)
    row_ids = np.repeat(np.arange(n_obs, dtype=np.int32), 12)
    col_ids = np.empty((n_obs, 12), dtype=np.int32)
    col_ids[:, 0:5] = obs_off
    col_ids[:, 5:10] = n_p + obs_def
    col_ids[:, 10] = idx_mu
    col_ids[:, 11] = idx_hca
    vals = np.ones((n_obs, 12), dtype=np.float64)
    vals[:, 11] = obs_hca
    X_all = sparse.csr_matrix((vals.ravel(), (row_ids, col_ids.ravel())), shape=(n_obs, dim))

    # Diagonal regularization vector
    lam_vec = np.empty(dim, dtype=np.float64)
    lam_vec[:n_p] = cfg.ridge_lambda_off
    lam_vec[n_p:2 * n_p] = cfg.ridge_lambda_def
    lam_vec[idx_mu] = 5.0
    lam_vec[idx_hca] = 50.0

    # Walk chronologically through pb_act game days; solve xRAPM every solve_interval_days
    n_pb = len(pb_act)
    out_off = np.zeros(n_pb, dtype=np.float64)
    out_def = np.zeros(n_pb, dtype=np.float64)
    out_net = np.zeros(n_pb, dtype=np.float64)
    out_poss = np.zeros(n_pb, dtype=np.float64)

    # Running strictly causal prior vector theta_0 (updated as games pass, strictly < current day)
    prior_off = np.zeros(n_p, dtype=np.float64)
    prior_def_allow = np.zeros(n_p, dtype=np.float64)  # negative = good defender!
    player_poss_eff = np.zeros(n_p, dtype=np.float64)

    theta_cur = np.zeros(dim, dtype=np.float64)
    theta_cur[idx_hca] = hca_prior
    theta_def_cur = theta_cur.copy()
    last_solve_day: int | None = None
    obs_cursor = 0
    decay_rate = np.log(2.0) / cfg.half_life_days

    pb_breaks = np.flatnonzero(np.concatenate(([True], pb_gdays[1:] != pb_gdays[:-1], [True])))
    pb_aidx = np.array([pid_to_idx[str(a)] for a in pb_aids], dtype=np.int32)

    for b_i in range(len(pb_breaks) - 1):
        lo, hi = int(pb_breaks[b_i]), int(pb_breaks[b_i + 1])
        day_int = int(pb_gdays[lo])

        # Advance stint observation cursor strictly BEFORE day_int (stint_day < day_int)
        prev_cursor = obs_cursor
        while obs_cursor < n_obs and obs_days[obs_cursor] < day_int:
            obs_cursor += 1

        # Update running player effective possessions from newly completed stints
        if obs_cursor > prev_cursor:
            for k_o in range(prev_cursor, obs_cursor):
                p_w = obs_poss[k_o]
                for c_j in range(5):
                    player_poss_eff[obs_off[k_o, c_j]] += p_w
                    player_poss_eff[obs_def[k_o, c_j]] += p_w

        # Re-solve sparse-CG Bayesian xRAPM every solve_interval_days once enough stints exist
        need_solve = (
            obs_cursor >= cfg.min_stints_to_solve
            and (last_solve_day is None or (day_int - last_solve_day) >= cfg.solve_interval_days)
        )
        if need_solve:
            # Build strictly causal prior theta_0
            theta_0 = np.zeros(dim, dtype=np.float64)
            theta_0[:n_p] = prior_off
            theta_0[n_p:2 * n_p] = prior_def_allow
            theta_0[idx_hca] = hca_prior

            # Time-decay + smooth blowout weights relative to day_int (sliding 4-year window for fast CG!)
            min_day_win = day_int - int(4.0 * 365)
            start_o = int(np.searchsorted(obs_days[:obs_cursor], min_day_win, side="left"))
            dt = (day_int - obs_days[start_o:obs_cursor]).astype(np.float64)
            w_base = obs_poss[start_o:obs_cursor] * np.exp(-decay_rate * dt)
            w_raw = w_base * obs_blow[start_o:obs_cursor]
            w_raw_sum = float(np.sum(w_raw))
            # Preserve total effective weight so Ridge lambda scale stays invariant across blowout modes
            w = w_raw * (float(np.sum(w_base)) / w_raw_sum) if w_raw_sum > 1e-9 else w_base

            X_sub = X_all[start_o:obs_cursor]
            y_off_sub = obs_y_off[start_o:obs_cursor]
            # Residualize target against prior theta_0 so CG solves for delta = theta - theta_0!
            base_pred_0 = X_sub.dot(theta_0)
            rhs_off = X_sub.T.dot(w * (y_off_sub - base_pred_0))

            # Symmetric positive definite LinearOperator: A(v) = X^T (w * (X v)) + lam * v
            def _matvec(v: np.ndarray) -> np.ndarray:
                return X_sub.T.dot(w * X_sub.dot(v)) + lam_vec * v

            A_op = sparse.linalg.LinearOperator((dim, dim), matvec=_matvec, dtype=np.float64)
            # Jacobi diagonal preconditioner for rapid convergence
            diag_A = np.asarray(X_sub.power(2).T.dot(w)).ravel() + lam_vec
            M_op = sparse.linalg.LinearOperator((dim, dim), matvec=lambda v: v / diag_A, dtype=np.float64)

            delta_o, _ = cg(A_op, rhs_off, x0=(theta_cur - theta_0), rtol=cfg.cg_tol, maxiter=cfg.cg_maxiter, M=M_op)
            theta_cur = theta_0 + delta_o
            theta_cur[:n_p] -= float(np.mean(theta_cur[:n_p]))
            theta_cur[n_p:2 * n_p] -= float(np.mean(theta_cur[n_p:2 * n_p]))

            if asymmetric_la:
                y_def_sub = obs_y_def[start_o:obs_cursor]
                rhs_def = X_sub.T.dot(w * (y_def_sub - base_pred_0))
                delta_d, _ = cg(A_op, rhs_def, x0=(theta_def_cur - theta_0), rtol=cfg.cg_tol, maxiter=cfg.cg_maxiter, M=M_op)
                theta_def_cur = theta_0 + delta_d
                theta_def_cur[:n_p] -= float(np.mean(theta_def_cur[:n_p]))
                theta_def_cur[n_p:2 * n_p] -= float(np.mean(theta_def_cur[n_p:2 * n_p]))
            else:
                theta_def_cur = theta_cur
            last_solve_day = day_int
        elif last_solve_day is None:
            # Before min_stints_to_solve, emit pure causal prior
            theta_cur[:n_p] = prior_off
            theta_cur[n_p:2 * n_p] = prior_def_allow
            theta_def_cur = theta_cur

        # Emit strictly causal pre-game xRAPM for every player on day_int
        sl = pb_aidx[lo:hi]
        x_off = theta_cur[sl]
        x_def = -theta_def_cur[n_p + sl]  # Flip sign: +xrapm_def = BETTER defender!
        out_off[lo:hi] = np.clip(x_off, -10.0, 12.0)
        out_def[lo:hi] = np.clip(x_def, -8.0, 10.0)
        out_net[lo:hi] = np.clip(x_off + x_def, -14.0, 16.0)
        out_poss[lo:hi] = player_poss_eff[sl]

        # Update causal Box + PBP EPV (+ optional unified or legacy) prior vector ONLY AFTER emitting day_int
        use_unified_def = (unified_def_prior is not None) and (cfg.prior_def_unified_weight > 0.0)
        use_unified_off = (unified_off_prior is not None) and (cfg.prior_off_unified_weight > 0.0)
        for idx in range(lo, hi):
            pi = int(pb_aidx[idx])
            k = (pb_gids[idx], pb_aids[idx])
            b_val = box_map.get(k, 0.0)
            e_off, e_def = epv_map.get(k, (0.0, 0.0))
            if use_unified_off:
                p_o = cfg.prior_off_unified_weight * unified_off_map.get(k, 0.0)
            else:
                p_o = cfg.prior_box_weight * (0.28 * b_val) + cfg.prior_epv_weight * (0.55 * e_off)
            if use_unified_def:
                # Joint 17-feature Box + Bio + Hustle + Matchups prior already incorporates defensive box stats
                p_d = cfg.prior_def_unified_weight * unified_def_map.get(k, 0.0)
            else:
                h_def = hustle_def_map.get(k, 0.0)
                m_def = matchup_def_map.get(k, 0.0)
                p_d = (
                    cfg.prior_box_weight * (0.17 * b_val)
                    + cfg.prior_epv_weight * (0.45 * e_def)
                    + cfg.prior_def_hustle_weight * h_def
                    + cfg.prior_def_matchup_weight * m_def
                )
            prior_off[pi] = float(np.clip(p_o, -6.0, 8.0))
            prior_def_allow[pi] = float(np.clip(-p_d, -6.0, 6.0))

    return pd.DataFrame({
        "game_id": pb_gids,
        "season": pb_act["season"].to_numpy(dtype=np.int32),
        "gdate": pb_act["gdate"].to_numpy(),
        "team": pb_act["team"].to_numpy(),
        "athlete_id": pb_aids,
        "player_name": pb_act["athlete_display_name"].astype(str).to_numpy(),
        "xrapm_off": out_off,
        "xrapm_def": out_def,
        "xrapm_net": out_net,
        "xrapm_poss_eff": out_poss,
    })


def build_causal_team_xrapm_roster(
    player_box: pd.DataFrame,
    xrapm_df: pd.DataFrame,
    pbp_epv_df: pd.DataFrame | None = None,
    schedule: pd.DataFrame | None = None,
    *,
    league: str = "nba",
) -> pd.DataFrame:
    """Aggregate strictly causal pre-tipoff team active & missing xRAPM + PBP EPV strength."""
    lcfg = get_league_config(league)
    reg_min = float(lcfg["reg_minutes"])
    absent_cut = float(lcfg["min_absent_cut"])

    pb = clean_player_box(player_box, schedule=schedule, league=league)
    uniq_aids, aid_idx = np.unique(pb["athlete_id"].to_numpy(), return_inverse=True)
    n_p = len(uniq_aids)

    # Lookup maps by (game_id, athlete_id)
    xr_map: dict[tuple[str, str], tuple[float, float, float]] = {}
    for r in xrapm_df[["game_id", "athlete_id", "xrapm_off", "xrapm_def", "xrapm_net"]].itertuples(index=False):
        xr_map[(str(r.game_id), str(r.athlete_id))] = (float(r.xrapm_off), float(r.xrapm_def), float(r.xrapm_net))

    epv_map: dict[tuple[str, str], float] = {}
    if pbp_epv_df is not None and not pbp_epv_df.empty:
        for r in pbp_epv_df[["game_id", "athlete_id", "pbp_epv_pm"]].itertuples(index=False):
            epv_map[(str(r.game_id), str(r.athlete_id))] = float(r.pbp_epv_pm)

    gdates = pb["gdate"].to_numpy()
    gdays = gdates.astype("datetime64[D]").astype(np.int64)
    gids = pb["game_id"].to_numpy()
    teams_str = pb["team"].to_numpy()
    aids_str = pb["athlete_id"].to_numpy()
    dnps = pb["dnp"].to_numpy(dtype=bool)
    inj_dnps = pb["is_injury_dnp"].to_numpy(dtype=bool)
    mins48 = pb["minutes_48"].to_numpy(dtype=np.float64)

    # Track per-player latest causal xRAPM, PBP EPV, and fast expected minutes (for absent players!)
    d_m = 0.5 ** (1.0 / 6.0)
    min_num = np.zeros(n_p, dtype=np.float64)
    min_den = np.zeros(n_p, dtype=np.float64)
    last_xr = np.zeros((n_p, 3), dtype=np.float64)
    last_epv = np.zeros(n_p, dtype=np.float64)
    tm_recent_roster: dict[str, list[set[int]]] = defaultdict(list)

    team_rows: list[tuple[Any, ...]] = []
    change_idx = np.flatnonzero(np.concatenate(([True], gdays[1:] != gdays[:-1], [True])))

    for b_i in range(len(change_idx) - 1):
        lo, hi = int(change_idx[b_i]), int(change_idx[b_i + 1])
        active_by_gt: dict[tuple[str, str], list[tuple[int, str]]] = defaultdict(list)
        inj_by_gt: dict[tuple[str, str], set[int]] = defaultdict(set)

        for idx in range(lo, hi):
            gt = (gids[idx], teams_str[idx])
            pi = int(aid_idx[idx])
            if dnps[idx]:
                if inj_dnps[idx]:
                    inj_by_gt[gt].add(pi)
            else:
                active_by_gt[gt].append((pi, aids_str[idx]))

        for (gid, tm), act_list in active_by_gt.items():
            act_set = {pi for pi, _ in act_list}
            # Active roster expected-minute-weighted xRAPM & PBP EPV
            w_sum = 0.0
            xo_sum = 0.0
            xd_sum = 0.0
            xn_sum = 0.0
            ep_sum = 0.0
            for pi, aid in act_list:
                em = (min_num[pi] + 2.0 * 14.0) / (min_den[pi] + 2.0)
                w = max(4.0, em)
                xo, xd, xn = xr_map.get((gid, aid), (last_xr[pi, 0], last_xr[pi, 1], last_xr[pi, 2]))
                ep = epv_map.get((gid, aid), last_epv[pi])
                w_sum += w
                xo_sum += w * xo
                xd_sum += w * xd
                xn_sum += w * xn
                ep_sum += w * ep
            # Multiply by 5.0 (5 players on court -> team pts/100 impact!)
            scale = 5.0 / max(1.0, w_sum)
            act_xo = xo_sum * scale
            act_xd = xd_sum * scale
            act_xn = xn_sum * scale
            act_ep = ep_sum * scale

            # Missing recent rotation / injured players
            recent_pool: set[int] = set()
            for rs in tm_recent_roster[tm][-6:]:
                recent_pool |= rs
            absent = (recent_pool | inj_by_gt[(gid, tm)]) - act_set
            miss_xn = 0.0
            miss_star = 0.0
            miss_ep = 0.0
            for pi in absent:
                if min_den[pi] <= 0.0:
                    continue
                em = min_num[pi] / (min_den[pi] + 0.5)
                if em < absent_cut:
                    continue
                ms = em / reg_min
                imp_n = max(0.0, float(last_xr[pi, 2]))
                imp_e = max(0.0, float(last_epv[pi]))
                miss_xn += ms * imp_n
                miss_star = max(miss_star, ms * imp_n)
                miss_ep += ms * imp_e

            team_rows.append((gid, tm, act_xo, act_xd, act_xn, miss_xn, miss_star, act_ep, miss_ep))

        # Post-date updates ONLY AFTER gdate completes
        for idx in range(lo, hi):
            if dnps[idx]:
                continue
            pi = int(aid_idx[idx])
            min_num[pi] = d_m * min_num[pi] + mins48[idx]
            min_den[pi] = d_m * min_den[pi] + 1.0
            k = (gids[idx], aids_str[idx])
            if k in xr_map:
                last_xr[pi] = xr_map[k]
            if k in epv_map:
                last_epv[pi] = epv_map[k]
        for (_, tm), act_list in active_by_gt.items():
            tm_recent_roster[tm].append({pi for pi, _ in act_list})

    return pd.DataFrame(
        team_rows,
        columns=[
            "game_id", "team",
            "active_xrapm_off", "active_xrapm_def", "active_xrapm_net",
            "missing_xrapm_net", "missing_xrapm_star",
            "active_pbp_epv", "missing_pbp_epv",
        ],
    )
