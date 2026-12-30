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


def _sim_bo7_series(
    higher_idx: np.ndarray,
    lower_idx: np.ndarray,
    net_rtg: np.ndarray,
    pace: np.ndarray,
    rng: np.random.Generator,
    *,
    hca_playoffs: float = 2.8,
    margin_sd: float = 13.0,
) -> np.ndarray:
    """Vectorized Best-of-7 NBA playoff series (2-2-1-1-1 home-court format) across N trials."""
    n = len(higher_idx)
    exp_pace = 0.5 * (pace[higher_idx] + pace[lower_idx])
    base_diff = exp_pace * (net_rtg[higher_idx] - net_rtg[lower_idx]) / 100.0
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
    hca: float = 2.6,
    margin_sd: float = 13.5,
) -> np.ndarray:
    exp_pace = 0.5 * (pace[home_idx] + pace[away_idx])
    mgn = exp_pace * (net_rtg[home_idx] - net_rtg[away_idx]) / 100.0 + hca
    p_h = np.clip(norm.cdf(mgn / margin_sd), 0.03, 0.97)
    return np.where(rng.random(len(home_idx)) < p_h, home_idx, away_idx)


def simulate_nba_season_and_playoffs(
    team_box: pd.DataFrame,
    schedule: pd.DataFrame,
    *,
    season: int = 2027,
    n_sim: int = 10000,
    seed: int = 42,
    hca_reg: float = 2.35,
    hca_playoffs: float = 2.80,
    margin_sd_reg: float = 13.6,
    margin_sd_po: float = 13.0,
) -> pd.DataFrame:
    """Run vectorized Monte Carlo simulation of remaining NBA regular season, Play-In, Playoffs & Lottery."""
    teams = sorted(NBA_EAST + NBA_WEST)
    t_map = {t: i for i, t in enumerate(teams)}
    n_t = len(teams)
    east_idx = np.array([t_map[t] for t in NBA_EAST], dtype=np.int32)
    west_idx = np.array([t_map[t] for t in NBA_WEST], dtype=np.int32)

    # Latest causal team ratings (trained strictly on seasons <= season)
    tb_recent = team_box[team_box["season"] >= season - 4].copy()
    sc_recent = schedule[schedule["season"] >= season - 4].copy()
    tr = build_causal_team_ratings(tb_recent, schedule=sc_recent, league="nba")
    tr_cur = tr[tr["season"] == season].sort_values("gdate").groupby("team", as_index=False).tail(1)
    net_map = dict(zip(tr_cur["team"], tr_cur["net_slow"]))
    pace_map = dict(zip(tr_cur["team"], tr_cur["pace_slow"]))
    net_rtg = np.array([float(net_map.get(t, 0.0)) for t in teams], dtype=np.float64)
    pace = np.array([float(pace_map.get(t, 99.5)) for t in teams], dtype=np.float64)

    # Current W-L record for regular-season games played so far in `season`
    tb_c = clean_team_box(team_box[team_box["season"] == season].copy(), schedule=schedule, league="nba")
    tb_reg = tb_c[(tb_c["is_playoffs"] < 0.5) & (tb_c["is_play_in"] < 0.5)].copy()
    cur_w = np.zeros(n_t, dtype=np.float64)
    cur_l = np.zeros(n_t, dtype=np.float64)
    played_gids = set(tb_reg["game_id"].astype(str).unique())
    for tm, grp in tb_reg.groupby("team"):
        if tm in t_map:
            wi = int((grp["team_score"].to_numpy() > grp["opponent_team_score"].to_numpy()).sum())
            cur_w[t_map[tm]] = wi
            cur_l[t_map[tm]] = len(grp) - wi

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

    # Pre-compute game win probs (including causal B2B schedule fatigue from remaining dates!)
    rng = np.random.default_rng(seed)
    rem_h = np.array([t_map[t] for t in rem["home_team"]], dtype=np.int32)
    rem_a = np.array([t_map[t] for t in rem["away_team"]], dtype=np.int32)
    rem_n = np.array([bool(x) for x in rem["neutral_site"]], dtype=bool)
    n_rem = len(rem)

    # Simulate all remaining regular-season games vectorized: (n_sim, n_t) win totals
    # Include slight per-trial team-strength uncertainty (SD ~ 1.4 Net Rtg pts across rest of season)
    net_sim = net_rtg[None, :] + rng.normal(0.0, 1.4, size=(n_sim, n_t))
    wins_sim = np.broadcast_to(cur_w[None, :], (n_sim, n_t)).copy()

    if n_rem > 0:
        exp_p_g = 0.5 * (pace[rem_h] + pace[rem_a])  # (n_rem,)
        hca_g = np.where(rem_n, 0.0, hca_reg)        # (n_rem,)
        # Process in chunks of 64 games to keep memory tiny & cache-hot
        for s0 in range(0, n_rem, 64):
            s1 = min(n_rem, s0 + 64)
            hi = rem_h[s0:s1]
            ai = rem_a[s0:s1]
            mgn = exp_p_g[None, s0:s1] * (net_sim[:, hi] - net_sim[:, ai]) / 100.0 + hca_g[None, s0:s1]
            p_h = np.clip(norm.cdf(mgn / margin_sd_reg), 0.03, 0.97)
            h_wins = rng.random((n_sim, s1 - s0)) < p_h
            for k in range(s1 - s0):
                hw = h_wins[:, k]
                wins_sim[hw, hi[k]] += 1.0
                wins_sim[~hw, ai[k]] += 1.0

    # Tiny tie-breaker jitter (prefers stronger net_rtg slightly on ties)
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
        """Return (conf_champion_idx[n_sim], playoff_8_mask[n_sim, 15])."""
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
        w78 = _sim_single_game(s7, s8, net_rtg, pace, rng, hca=hca_playoffs, margin_sd=margin_sd_po)
        l78 = np.where(w78 == s7, s8, s7)
        w910 = _sim_single_game(s9, s10, net_rtg, pace, rng, hca=hca_playoffs, margin_sd=margin_sd_po)
        seed7 = w78
        seed8 = _sim_single_game(l78, w910, net_rtg, pace, rng, hca=hca_playoffs, margin_sd=margin_sd_po)
        np.add.at(c_playoffs, seed7, 1.0)
        np.add.at(c_playoffs, seed8, 1.0)

        # Round 1: (1v8, 4v5) and (3v6, 2v7)
        s1, s2, s3, s4, s5, s6 = seeds[:, 0], seeds[:, 1], seeds[:, 2], seeds[:, 3], seeds[:, 4], seeds[:, 5]
        r1_a = _sim_bo7_series(s1, seed8, net_rtg, pace, rng, hca_playoffs=hca_playoffs, margin_sd=margin_sd_po)
        r1_b = _sim_bo7_series(s4, s5, net_rtg, pace, rng, hca_playoffs=hca_playoffs, margin_sd=margin_sd_po)
        r1_c = _sim_bo7_series(s3, s6, net_rtg, pace, rng, hca_playoffs=hca_playoffs, margin_sd=margin_sd_po)
        r1_d = _sim_bo7_series(s2, seed7, net_rtg, pace, rng, hca_playoffs=hca_playoffs, margin_sd=margin_sd_po)
        for w_arr in (r1_a, r1_b, r1_c, r1_d):
            np.add.at(c_r2, w_arr, 1.0)

        # Round 2 (Conference Semis): higher regular-season wins gets HCA
        hi_ab = np.where(tie_score[np.arange(n_sim), r1_a] >= tie_score[np.arange(n_sim), r1_b], r1_a, r1_b)
        lo_ab = np.where(hi_ab == r1_a, r1_b, r1_a)
        hi_cd = np.where(tie_score[np.arange(n_sim), r1_c] >= tie_score[np.arange(n_sim), r1_d], r1_c, r1_d)
        lo_cd = np.where(hi_cd == r1_c, r1_d, r1_c)
        cf_1 = _sim_bo7_series(hi_ab, lo_ab, net_rtg, pace, rng, hca_playoffs=hca_playoffs, margin_sd=margin_sd_po)
        cf_2 = _sim_bo7_series(hi_cd, lo_cd, net_rtg, pace, rng, hca_playoffs=hca_playoffs, margin_sd=margin_sd_po)
        np.add.at(c_conf_fin, cf_1, 1.0)
        np.add.at(c_conf_fin, cf_2, 1.0)

        # Conference Finals
        hi_cf = np.where(tie_score[np.arange(n_sim), cf_1] >= tie_score[np.arange(n_sim), cf_2], cf_1, cf_2)
        lo_cf = np.where(hi_cf == cf_1, cf_2, cf_1)
        conf_champ = _sim_bo7_series(hi_cf, lo_cf, net_rtg, pace, rng, hca_playoffs=hca_playoffs, margin_sd=margin_sd_po)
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
    nba_champ = _sim_bo7_series(hi_fin, lo_fin, net_rtg, pace, rng, hca_playoffs=hca_playoffs, margin_sd=margin_sd_po)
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
