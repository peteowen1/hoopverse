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

from .constants import clean_schedule, clean_team_box, normalize_team_abbr
from .live import NBA_ABBR_TO_FULL_NAME
from .ratings import build_causal_team_ratings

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

    Fits HCA, regular-season/playoff margin SDs, and B2B fatigue strictly on historical prior seasons
    (< season), scales trial-level strength drift by remaining games and team Kalman rating uncertainty,
    and preserves consistent per-trial team strength (`net_sim`) across Regular Season, Play-In & Playoffs.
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
    net_map = dict(zip(tr_cur["team"], tr_cur["net_slow"]))
    pace_map = dict(zip(tr_cur["team"], tr_cur["pace_slow"]))
    se_map = dict(zip(tr_cur["team"], tr_cur["rating_se_slow"])) if "rating_se_slow" in tr_cur.columns else {}
    net_rtg = np.array([float(net_map.get(t, 0.0)) for t in teams], dtype=np.float64)
    pace = np.array([float(pace_map.get(t, 99.5)) for t in teams], dtype=np.float64)
    se_raw = np.array([float(se_map.get(t, 0.164)) for t in teams], dtype=np.float64)
    med_se = float(np.nanmedian(se_raw)) if np.isfinite(se_raw).any() else 0.164
    se_scale = np.clip(se_raw / max(1e-6, med_se), 0.70, 1.50)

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

    # Empirical trial-level team-strength drift scaled by remaining games and Kalman rating uncertainty
    # Preserved consistently across Regular Season, Play-In, AND Playoffs!
    team_drift_sd = EMPIRICAL_NBA_ROS_DRIFT_SD * np.sqrt(np.clip(rem_games_per_team / 55.0, 0.15, 1.50)) * se_scale
    net_sim = net_rtg[None, :] + rng.normal(0.0, team_drift_sd[None, :], size=(n_sim, n_t))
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
        w78 = _sim_single_game(s7, s8, net_sim, pace, rng, hca=hca_po_v, margin_sd=sd_po_v)
        l78 = np.where(w78 == s7, s8, s7)
        w910 = _sim_single_game(s9, s10, net_sim, pace, rng, hca=hca_po_v, margin_sd=sd_po_v)
        seed7 = w78
        seed8 = _sim_single_game(l78, w910, net_sim, pace, rng, hca=hca_po_v, margin_sd=sd_po_v)
        np.add.at(c_playoffs, seed7, 1.0)
        np.add.at(c_playoffs, seed8, 1.0)

        # Round 1: (1v8, 4v5) and (3v6, 2v7)
        s1, s2, s3, s4, s5, s6 = seeds[:, 0], seeds[:, 1], seeds[:, 2], seeds[:, 3], seeds[:, 4], seeds[:, 5]
        r1_a = _sim_bo7_series(s1, seed8, net_sim, pace, rng, hca_playoffs=hca_po_v, margin_sd=sd_po_v)
        r1_b = _sim_bo7_series(s4, s5, net_sim, pace, rng, hca_playoffs=hca_po_v, margin_sd=sd_po_v)
        r1_c = _sim_bo7_series(s3, s6, net_sim, pace, rng, hca_playoffs=hca_po_v, margin_sd=sd_po_v)
        r1_d = _sim_bo7_series(s2, seed7, net_sim, pace, rng, hca_playoffs=hca_po_v, margin_sd=sd_po_v)
        for w_arr in (r1_a, r1_b, r1_c, r1_d):
            np.add.at(c_r2, w_arr, 1.0)

        # Round 2 (Conference Semis): higher regular-season wins gets HCA
        hi_ab = np.where(tie_score[np.arange(n_sim), r1_a] >= tie_score[np.arange(n_sim), r1_b], r1_a, r1_b)
        lo_ab = np.where(hi_ab == r1_a, r1_b, r1_a)
        hi_cd = np.where(tie_score[np.arange(n_sim), r1_c] >= tie_score[np.arange(n_sim), r1_d], r1_c, r1_d)
        lo_cd = np.where(hi_cd == r1_c, r1_d, r1_c)
        cf_1 = _sim_bo7_series(hi_ab, lo_ab, net_sim, pace, rng, hca_playoffs=hca_po_v, margin_sd=sd_po_v)
        cf_2 = _sim_bo7_series(hi_cd, lo_cd, net_sim, pace, rng, hca_playoffs=hca_po_v, margin_sd=sd_po_v)
        np.add.at(c_conf_fin, cf_1, 1.0)
        np.add.at(c_conf_fin, cf_2, 1.0)

        # Conference Finals
        hi_cf = np.where(tie_score[np.arange(n_sim), cf_1] >= tie_score[np.arange(n_sim), cf_2], cf_1, cf_2)
        lo_cf = np.where(hi_cf == cf_1, cf_2, cf_1)
        conf_champ = _sim_bo7_series(hi_cf, lo_cf, net_sim, pace, rng, hca_playoffs=hca_po_v, margin_sd=sd_po_v)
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
    nba_champ = _sim_bo7_series(hi_fin, lo_fin, net_sim, pace, rng, hca_playoffs=hca_po_v, margin_sd=sd_po_v)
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
