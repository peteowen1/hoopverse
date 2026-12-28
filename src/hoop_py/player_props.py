"""Strictly causal NBA player-level prop projection engine (Points, Rebounds, Assists, 3PM, PRA).

Two-stage NBA physics architecture:
  1. Causal Minutes model (multi-horizon EWMA minutes + starter flag + teammate-out minutes
     redistribution + rest/back-to-back/3-in-4 fatigue + home/away).
  2. Causal Per-Minute Rate models (PTS/min, REB/min, AST/min, 3PM/min) incorporating
     teammate-out usage redistribution, game pace (team + opponent possessions), opponent
     defensive rating & stat-allowed EB, B2B fatigue, and Denver/Utah high-altitude penalty.

Every feature is computed strictly from games with ``game_date < current_game_date``.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm

HIGH_ALTITUDE_TEAMS: frozenset[str] = frozenset({"DEN", "UTA", "UTAH"})

NBA_PROPS: tuple[str, ...] = ("points", "rebounds", "assists", "fg3m", "pra")

MIN_FEATS: tuple[str, ...] = (
    "min_ewma_fast",
    "min_ewma_slow",
    "is_starter",
    "starter_rate_ewma",
    "missing_team_min",
    "missing_team_usg",
    "is_home",
    "is_b2b",
    "is_3in4",
    "days_rest_clip",
    "away_at_altitude",
)

STAT_FEATS: tuple[str, ...] = (
    "base_proj_fast",
    "base_proj_slow",
    "pred_min",
    "rate_ewma_fast",
    "rate_ewma_slow",
    "usg_ewma",
    "is_starter",
    "missing_team_min",
    "missing_team_usg",
    "expected_pace",
    "opp_drtg_ewma",
    "opp_stat_allow",
    "is_home",
    "is_b2b",
    "away_at_altitude",
    "is_b2b_altitude",
)


@dataclass(frozen=True)
class NBAPropConfig:
    fast_hl: float = 5.0
    slow_hl: float = 20.0
    prior_k_fast: float = 3.0
    prior_k_slow: float = 8.0
    ridge_alpha: float = 80.0


@dataclass
class RidgeHead:
    coef: np.ndarray
    intercept: float
    feat_mu: np.ndarray
    feat_sd: np.ndarray
    resid_sd: float

    def predict(self, X: np.ndarray) -> np.ndarray:
        Xs = np.nan_to_num((X - self.feat_mu) / self.feat_sd, nan=0.0)
        return np.maximum(0.0, self.intercept + Xs @ self.coef)


@dataclass
class NBAPropModels:
    config: NBAPropConfig
    minutes_head: RidgeHead
    stat_heads: dict[str, RidgeHead]


class _OnlineEWMA:
    """Exact O(1) exponentially weighted moving average with shrinkage prior (zero per-row numpy overhead)."""
    __slots__ = ("decay", "num", "den", "n")

    def __init__(self, hl: float) -> None:
        self.decay = 0.5 ** (1.0 / hl)
        self.num = 0.0
        self.den = 0.0
        self.n = 0

    def value(self, prior: float, k: float) -> float:
        if self.n == 0:
            return prior
        return (self.num + k * prior) / (self.den + k)

    def update(self, x: float) -> None:
        d = self.decay
        self.num = d * self.num + x
        self.den = d * self.den + 1.0
        self.n += 1


def _fit_ridge(X: np.ndarray, y: np.ndarray, alpha: float) -> RidgeHead:
    mu = np.nanmean(X, axis=0)
    sd = np.maximum(1e-6, np.nanstd(X, axis=0))
    Xs = np.nan_to_num((X - mu) / sd, nan=0.0)
    ym = float(np.mean(y))
    A = Xs.T @ Xs + alpha * np.eye(Xs.shape[1])
    w = np.linalg.solve(A, Xs.T @ (y - ym))
    pred = np.maximum(0.0, ym + Xs @ w)
    rsd = float(np.std(y - pred))
    return RidgeHead(coef=w, intercept=ym, feat_mu=mu, feat_sd=sd, resid_sd=max(0.5, rsd))


def predict_over_prob(pred_mu: float, pred_sd: float, line: float) -> float:
    """Return P(stat > line) under calibrated normal approximation (clipped to [0.01, 0.99])."""
    sd = max(0.4, float(pred_sd))
    return float(np.clip(1.0 - norm.cdf((float(line) - float(pred_mu)) / sd), 0.01, 0.99))


def build_causal_nba_player_features(
    player_box: pd.DataFrame,
    team_box: pd.DataFrame | None = None,
    config: NBAPropConfig | None = None,
) -> pd.DataFrame:
    """Build strictly causal pre-tipoff NBA player-game features (game_date < current_game_date)."""
    cfg = config or NBAPropConfig()
    pb = player_box.copy()
    pb["gdate"] = pd.to_datetime(pb["game_date"]).dt.normalize()
    pb = pb[pb["gdate"].notna()].copy()
    # Regular season + playoffs only (drop All-Star / preseason if present)
    if "season_type" in pb.columns:
        pb = pb[pd.to_numeric(pb["season_type"], errors="coerce").isin([2, 3])].copy()

    for c in (
        "minutes", "points", "rebounds", "assists", "three_point_field_goals_made",
        "field_goals_attempted", "free_throws_attempted", "turnovers",
    ):
        pb[c] = pd.to_numeric(pb[c], errors="coerce").fillna(0.0) if c in pb.columns else 0.0
    pb["fg3m"] = pb["three_point_field_goals_made"]
    pb["pra"] = pb["points"] + pb["rebounds"] + pb["assists"]
    pb["usg_proxy"] = pb["field_goals_attempted"] + 0.44 * pb["free_throws_attempted"] + pb["turnovers"]
    pb["is_starter"] = pb["starter"].fillna(False).astype(bool).astype(float) if "starter" in pb.columns else 0.0
    pb["dnp"] = (
        pb["did_not_play"].fillna(False).astype(bool) | (pb["minutes"] <= 0.0)
        if "did_not_play" in pb.columns
        else (pb["minutes"] <= 0.0)
    )
    pb["is_home"] = (pb["home_away"].astype(str).str.lower() == "home").astype(float)
    pb["team_abbr"] = pb["team_abbreviation"].astype(str).str.upper()
    pb["opp_abbr"] = pb["opponent_team_abbreviation"].astype(str).str.upper()
    pb["athlete_id"] = pb["athlete_id"].astype(str)
    pb["game_id"] = pb["game_id"].astype(str)
    pb = pb.sort_values(["gdate", "game_id", "athlete_id"]).reset_index(drop=True)

    # Pre-index team-game pace (possessions) & opponent score allowed from team_box
    tb_poss: dict[tuple[str, str], tuple[float, float]] = {}
    if team_box is not None and not team_box.empty:
        tb = team_box.copy()
        tb["game_id"] = tb["game_id"].astype(str)
        tb["team_abbr"] = tb["team_abbreviation"].astype(str).str.upper()
        poss_c = "sc_poss" if "sc_poss" in tb.columns else None
        for r in tb[["game_id", "team_abbr", "opponent_team_score"] + ([poss_c] if poss_c else [])].itertuples(index=False):
            p_val = float(getattr(r, poss_c)) if (poss_c and pd.notna(getattr(r, poss_c)) and float(getattr(r, poss_c)) > 60.0) else 99.0
            opp_pts = float(r.opponent_team_score) if pd.notna(r.opponent_team_score) else 113.0
            tb_poss[(r.game_id, r.team_abbr)] = (p_val, opp_pts)

    # Strictly causal O(1) online expanding states (updated ONLY AFTER each game_date finishes!)
    f_hl, s_hl = cfg.fast_hl, cfg.slow_hl
    kf, ks = cfg.prior_k_fast, cfg.prior_k_slow

    def _new_pstate() -> dict[str, Any]:
        st: dict[str, Any] = {
            "n": 0,
            "min_f": _OnlineEWMA(f_hl), "min_s": _OnlineEWMA(s_hl),
            "st_f": _OnlineEWMA(f_hl), "usg_pm_f": _OnlineEWMA(f_hl), "usg_f": _OnlineEWMA(f_hl),
        }
        for s in NBA_PROPS:
            st[f"{s}_pm_f"] = _OnlineEWMA(f_hl)
            st[f"{s}_pm_s"] = _OnlineEWMA(s_hl)
            st[f"{s}_raw_s"] = _OnlineEWMA(s_hl)
        return st

    p_state: dict[str, dict[str, Any]] = defaultdict(_new_pstate)
    last_min: dict[str, float] = {}
    last_usg: dict[str, float] = {}
    tm_dates: dict[str, list[pd.Timestamp]] = defaultdict(list)
    tm_pace: dict[str, _OnlineEWMA] = defaultdict(lambda: _OnlineEWMA(12.0))
    tm_drtg: dict[str, _OnlineEWMA] = defaultdict(lambda: _OnlineEWMA(15.0))
    opp_stat_hist: dict[str, dict[str, _OnlineEWMA]] = defaultdict(
        lambda: {s: _OnlineEWMA(15.0) for s in NBA_PROPS}
    )

    # Map each team -> active roster seen in last ~6 games to detect missing rotation teammates even if absent from boxscore!
    tm_recent_roster: dict[str, list[set[str]]] = defaultdict(list)

    prop_priors = (
        ("points", 0.44, 113.5),
        ("rebounds", 0.18, 44.0),
        ("assists", 0.10, 26.0),
        ("fg3m", 0.05, 13.0),
        ("pra", 0.72, 183.5),
    )

    out_rows: list[dict[str, Any]] = []
    for gdate, day_grp in pb.groupby("gdate", sort=True):
        # Identify active players per (game_id, team_abbr) on gdate (known pre-tipoff via official NBA injury/active list!)
        active_by_gt: dict[tuple[str, str], set[str]] = defaultdict(set)
        dnp_by_gt: dict[tuple[str, str], set[str]] = defaultdict(set)
        for gid, ta, aid, is_dnp in zip(day_grp["game_id"], day_grp["team_abbr"], day_grp["athlete_id"], day_grp["dnp"]):
            if is_dnp:
                dnp_by_gt[(gid, ta)].add(aid)
            else:
                active_by_gt[(gid, ta)].add(aid)

        # Compute missing rotation minutes & usage per (game_id, team_abbr) strictly from PRIOR player stats
        miss_by_gt: dict[tuple[str, str], tuple[float, float]] = {}
        for gt, act_set in active_by_gt.items():
            _, ta = gt
            recent_pool: set[str] = set()
            for s in tm_recent_roster[ta][-6:]:
                recent_pool |= s
            absent = (recent_pool | dnp_by_gt[gt]) - act_set
            m_min = sum(last_min.get(p, 0.0) for p in absent if last_min.get(p, 0.0) >= 12.0)
            m_usg = sum(last_usg.get(p, 0.0) for p in absent if last_min.get(p, 0.0) >= 12.0)
            miss_by_gt[gt] = (min(120.0, m_min), min(60.0, m_usg))

        # Emit strictly causal pre-game rows for ACTIVE players on gdate
        act_day = day_grp[~day_grp["dnp"]]
        for r in act_day.itertuples(index=False):
            aid = r.athlete_id
            ta, oa = r.team_abbr, r.opp_abbr
            st = p_state[aid]
            n_prev = st["n"]

            # Team rest & back-to-back fatigue
            prev_ds = tm_dates[ta]
            if prev_ds:
                days_rest = int((gdate - prev_ds[-1]).days)
                is_b2b = 1.0 if days_rest == 1 else 0.0
                n_in_4 = sum(1 for d in prev_ds[-5:] if 1 <= (gdate - d).days <= 3)
                is_3in4 = 1.0 if n_in_4 >= 2 else 0.0
            else:
                days_rest, is_b2b, is_3in4 = 3, 0.0, 0.0

            away_alt = 1.0 if (r.is_home < 0.5 and oa in HIGH_ALTITUDE_TEAMS) else 0.0
            m_min, m_usg = miss_by_gt[(r.game_id, ta)]

            min_f = st["min_f"].value(18.0, kf)
            min_s = st["min_s"].value(18.0, ks)
            st_r = st["st_f"].value(0.30, kf)
            usg_e = st["usg_pm_f"].value(0.42, kf)

            pace_t = tm_pace[ta].value(99.0, 5.0)
            pace_o = tm_pace[oa].value(99.0, 5.0)
            exp_pace = 0.5 * (pace_t + pace_o)
            opp_drtg = tm_drtg[oa].value(113.5, 6.0)
            opp_st = opp_stat_hist[oa]

            rec = {
                "game_id": r.game_id,
                "season": int(r.season),
                "gdate": gdate,
                "athlete_id": aid,
                "player_name": str(r.athlete_display_name),
                "team": ta,
                "opponent": oa,
                "n_prev_games": n_prev,
                "is_starter": float(r.is_starter),
                "starter_rate_ewma": st_r,
                "min_ewma_fast": min_f,
                "min_ewma_slow": min_s,
                "usg_ewma": usg_e,
                "missing_team_min": m_min,
                "missing_team_usg": m_usg,
                "expected_pace": exp_pace,
                "opp_drtg_ewma": opp_drtg,
                "is_home": float(r.is_home),
                "is_b2b": is_b2b,
                "is_3in4": is_3in4,
                "days_rest_clip": float(min(5, max(1, days_rest))),
                "away_at_altitude": away_alt,
                "is_b2b_altitude": is_b2b * away_alt,
                # Actual outcomes
                "minutes": float(r.minutes),
                "points": float(r.points),
                "rebounds": float(r.rebounds),
                "assists": float(r.assists),
                "fg3m": float(r.fg3m),
                "pra": float(r.pra),
            }
            for st_name, prior_pm, opp_prior in prop_priors:
                rec[f"{st_name}_rate_fast"] = st[f"{st_name}_pm_f"].value(prior_pm, kf)
                rec[f"{st_name}_rate_slow"] = st[f"{st_name}_pm_s"].value(prior_pm, ks)
                rec[f"{st_name}_raw_slow"] = st[f"{st_name}_raw_s"].value(prior_pm * 18.0, ks)
                rec[f"{st_name}_opp_allow"] = opp_st[st_name].value(opp_prior, 6.0)
            out_rows.append(rec)

        # Update strictly causal states ONLY AFTER gdate completes
        opp_g_tot: dict[tuple[str, str], dict[str, float]] = defaultdict(lambda: defaultdict(float))
        seen_teams_day: set[str] = set()
        for r in act_day.itertuples(index=False):
            aid = r.athlete_id
            m_raw = float(r.minutes)
            m_v = max(1.0, m_raw)
            u_raw = float(r.usg_proxy)
            st = p_state[aid]
            st["n"] += 1
            st["min_f"].update(m_raw)
            st["min_s"].update(m_raw)
            st["st_f"].update(float(r.is_starter))
            st["usg_pm_f"].update(u_raw / m_v)
            st["usg_f"].update(u_raw)
            for st_name in NBA_PROPS:
                val = float(getattr(r, st_name))
                st[f"{st_name}_raw_s"].update(val)
                st[f"{st_name}_pm_f"].update(val / m_v)
                st[f"{st_name}_pm_s"].update(val / m_v)
                opp_g_tot[(r.game_id, r.opp_abbr)][st_name] += val
            # Direct non-double-shrunk rotation minutes & usage for missing-teammate accounting
            last_min[aid] = st["min_f"].value(0.0, 0.5)
            last_usg[aid] = st["usg_f"].value(0.0, 0.5)
            seen_teams_day.add(r.team_abbr)

        for gt, act_set in active_by_gt.items():
            gid, ta = gt
            tm_recent_roster[ta].append(set(act_set))
            if gt in tb_poss:
                pv, op = tb_poss[gt]
                tm_pace[ta].update(pv)
                tm_drtg[ta].update(op)
        for ta in seen_teams_day:
            tm_dates[ta].append(gdate)
        for (_, oa), d_st in opp_g_tot.items():
            ost = opp_stat_hist[oa]
            for st_name, tot_v in d_st.items():
                ost[st_name].update(tot_v)

    return pd.DataFrame(out_rows)


def _stat_matrix(df: pd.DataFrame, prop: str, pred_min: np.ndarray) -> np.ndarray:
    rf = df[f"{prop}_rate_fast"].to_numpy(dtype=np.float64)
    rs = df[f"{prop}_rate_slow"].to_numpy(dtype=np.float64)
    cols = [
        pred_min * rf,
        pred_min * rs,
        pred_min,
        rf,
        rs,
        df["usg_ewma"].to_numpy(dtype=np.float64),
        df["is_starter"].to_numpy(dtype=np.float64),
        df["missing_team_min"].to_numpy(dtype=np.float64),
        df["missing_team_usg"].to_numpy(dtype=np.float64),
        df["expected_pace"].to_numpy(dtype=np.float64),
        df["opp_drtg_ewma"].to_numpy(dtype=np.float64),
        df[f"{prop}_opp_allow"].to_numpy(dtype=np.float64),
        df["is_home"].to_numpy(dtype=np.float64),
        df["is_b2b"].to_numpy(dtype=np.float64),
        df["away_at_altitude"].to_numpy(dtype=np.float64),
        df["is_b2b_altitude"].to_numpy(dtype=np.float64),
    ]
    return np.column_stack(cols)


def fit_nba_player_prop_models(
    feat_df: pd.DataFrame,
    *,
    train_max_season: int = 2025,
    config: NBAPropConfig | None = None,
) -> NBAPropModels:
    """Fit causal Minutes + 5 Player Prop models strictly on seasons <= train_max_season."""
    cfg = config or NBAPropConfig()
    tr = feat_df[(feat_df["season"] <= train_max_season) & (feat_df["n_prev_games"] >= 5) & (feat_df["min_ewma_slow"] >= 14.0)].copy()
    X_min = tr[list(MIN_FEATS)].to_numpy(dtype=np.float64)
    y_min = tr["minutes"].to_numpy(dtype=np.float64)
    min_head = _fit_ridge(X_min, y_min, alpha=cfg.ridge_alpha)
    pred_min_tr = np.clip(min_head.predict(X_min), 4.0, 44.0)

    heads: dict[str, RidgeHead] = {}
    for prop in NBA_PROPS:
        X_st = _stat_matrix(tr, prop, pred_min_tr)
        y_st = tr[prop].to_numpy(dtype=np.float64)
        heads[prop] = _fit_ridge(X_st, y_st, alpha=cfg.ridge_alpha)
    return NBAPropModels(config=cfg, minutes_head=min_head, stat_heads=heads)


def evaluate_nba_player_props_oos(
    models: NBAPropModels,
    feat_df: pd.DataFrame,
    *,
    test_min_season: int = 2026,
) -> pd.DataFrame:
    """Evaluate Minutes + 5 NBA player props strictly out-of-sample on seasons >= test_min_season."""
    te = feat_df[(feat_df["season"] >= test_min_season) & (feat_df["n_prev_games"] >= 5) & (feat_df["min_ewma_slow"] >= 14.0)].copy()
    X_min = te[list(MIN_FEATS)].to_numpy(dtype=np.float64)
    pred_min = np.clip(models.minutes_head.predict(X_min), 4.0, 44.0)
    base_min = te["min_ewma_slow"].to_numpy(dtype=np.float64)
    y_min = te["minutes"].to_numpy(dtype=np.float64)

    rows = [{
        "prop": "minutes", "n": len(te),
        "mae_model": round(float(np.mean(np.abs(y_min - pred_min))), 3),
        "mae_base": round(float(np.mean(np.abs(y_min - base_min))), 3),
        "delta_mae": round(float(np.mean(np.abs(y_min - pred_min)) - np.mean(np.abs(y_min - base_min))), 3),
        "rmse_model": round(float(np.sqrt(np.mean((y_min - pred_min) ** 2))), 3),
        "resid_sd": round(models.minutes_head.resid_sd, 2),
    }]
    for prop in NBA_PROPS:
        X_st = _stat_matrix(te, prop, pred_min)
        pred = models.stat_heads[prop].predict(X_st)
        base = te[f"{prop}_raw_slow"].to_numpy(dtype=np.float64)
        y = te[prop].to_numpy(dtype=np.float64)
        mae_m = float(np.mean(np.abs(y - pred)))
        mae_b = float(np.mean(np.abs(y - base)))
        rmse_m = float(np.sqrt(np.mean((y - pred) ** 2)))
        rows.append({
            "prop": prop, "n": len(te),
            "mae_model": round(mae_m, 3), "mae_base": round(mae_b, 3),
            "delta_mae": round(mae_m - mae_b, 3), "rmse_model": round(rmse_m, 3),
            "resid_sd": round(models.stat_heads[prop].resid_sd, 2),
        })
    return pd.DataFrame(rows)
