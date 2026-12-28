"""Strictly causal NBA Team Pace, Net Rating, Rest/B2B, & Altitude Match Spread/Total Model."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

HIGH_ALTITUDE_TEAMS: frozenset[str] = frozenset({"DEN", "UTA", "UTAH"})

NBA_MATCH_FEATS: tuple[str, ...] = (
    "h_ortg_ewma",
    "a_ortg_ewma",
    "h_drtg_ewma",
    "a_drtg_ewma",
    "h_pace_ewma",
    "a_pace_ewma",
    "h_is_b2b",
    "a_is_b2b",
    "rest_diff",
    "away_at_altitude",
    "away_b2b_altitude",
)


@dataclass
class NBAMatchModel:
    tot_coef: np.ndarray
    tot_int: float
    tot_mu: np.ndarray
    tot_sd: np.ndarray
    tot_resid_sd: float
    mgn_coef: np.ndarray
    mgn_int: float
    mgn_mu: np.ndarray
    mgn_sd: np.ndarray
    mgn_resid_sd: float

    def predict(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        X = df[list(NBA_MATCH_FEATS)].to_numpy(dtype=np.float64)
        Xt = np.nan_to_num((X - self.tot_mu) / self.tot_sd, nan=0.0)
        Xm = np.nan_to_num((X - self.mgn_mu) / self.mgn_sd, nan=0.0)
        return self.tot_int + Xt @ self.tot_coef, self.mgn_int + Xm @ self.mgn_coef


def _ewma(vals: list[float], hl: float, prior: float, k: float) -> float:
    if not vals:
        return prior
    arr = np.asarray(vals[-45:], dtype=np.float64)
    w = np.power(0.5, np.arange(len(arr) - 1, -1, -1, dtype=np.float64) / hl)
    return float((np.sum(w * arr) + k * prior) / (np.sum(w) + k))


def build_nba_match_features(team_box: pd.DataFrame) -> pd.DataFrame:
    """Construct strictly causal pre-game NBA match features from team boxscores."""
    tb = team_box.copy()
    tb["gdate"] = pd.to_datetime(tb["game_date"]).dt.normalize()
    if "season_type" in tb.columns:
        tb = tb[pd.to_numeric(tb["season_type"], errors="coerce").isin([2, 3])].copy()
    tb["is_home"] = tb["team_home_away"].astype(str).str.lower() == "home"
    home = tb[tb["is_home"]].copy()
    home["h_team"] = home["team_abbreviation"].astype(str).str.upper()
    home["a_team"] = home["opponent_team_abbreviation"].astype(str).str.upper()
    home["h_pts"] = pd.to_numeric(home["team_score"], errors="coerce")
    home["a_pts"] = pd.to_numeric(home["opponent_team_score"], errors="coerce")
    home["poss"] = pd.to_numeric(home["sc_poss"], errors="coerce").fillna(99.0) if "sc_poss" in home.columns else 99.0
    home = home.dropna(subset=["gdate", "h_pts", "a_pts"]).drop_duplicates("game_id")
    home = home.sort_values(["gdate", "game_id"]).reset_index(drop=True)

    ortg_h: dict[str, list[float]] = defaultdict(list)
    drtg_h: dict[str, list[float]] = defaultdict(list)
    pace_h: dict[str, list[float]] = defaultdict(list)
    dates_h: dict[str, list[pd.Timestamp]] = defaultdict(list)

    rows: list[dict[str, Any]] = []
    for gdate, grp in home.groupby("gdate", sort=True):
        for r in grp.itertuples(index=False):
            ht, at = r.h_team, r.a_team
            hr = int((gdate - dates_h[ht][-1]).days) if dates_h[ht] else 3
            ar = int((gdate - dates_h[at][-1]).days) if dates_h[at] else 3
            hb2b = 1.0 if hr == 1 else 0.0
            ab2b = 1.0 if ar == 1 else 0.0
            alt = 1.0 if ht in HIGH_ALTITUDE_TEAMS else 0.0
            rows.append({
                "game_id": str(r.game_id),
                "season": int(r.season),
                "gdate": gdate,
                "home_team": ht,
                "away_team": at,
                "actual_total": float(r.h_pts + r.a_pts),
                "actual_margin": float(r.h_pts - r.a_pts),
                "h_ortg_ewma": _ewma(ortg_h[ht], 14.0, 114.0, 6.0),
                "a_ortg_ewma": _ewma(ortg_h[at], 14.0, 114.0, 6.0),
                "h_drtg_ewma": _ewma(drtg_h[ht], 14.0, 114.0, 6.0),
                "a_drtg_ewma": _ewma(drtg_h[at], 14.0, 114.0, 6.0),
                "h_pace_ewma": _ewma(pace_h[ht], 14.0, 99.0, 5.0),
                "a_pace_ewma": _ewma(pace_h[at], 14.0, 99.0, 5.0),
                "h_is_b2b": hb2b,
                "a_is_b2b": ab2b,
                "rest_diff": float(min(4, hr) - min(4, ar)),
                "away_at_altitude": alt,
                "away_b2b_altitude": ab2b * alt,
            })
        for r in grp.itertuples(index=False):
            ht, at = r.h_team, r.a_team
            p = max(75.0, float(r.poss))
            ortg_h[ht].append(100.0 * float(r.h_pts) / p)
            drtg_h[ht].append(100.0 * float(r.a_pts) / p)
            ortg_h[at].append(100.0 * float(r.a_pts) / p)
            drtg_h[at].append(100.0 * float(r.h_pts) / p)
            pace_h[ht].append(p)
            pace_h[at].append(p)
            dates_h[ht].append(gdate)
            dates_h[at].append(gdate)
    return pd.DataFrame(rows)


def fit_nba_match_model(mdf: pd.DataFrame, *, train_max_season: int = 2025, alpha: float = 100.0) -> NBAMatchModel:
    tr = mdf[mdf["season"] <= train_max_season].copy()
    X = tr[list(NBA_MATCH_FEATS)].to_numpy(dtype=np.float64)
    mu = np.nanmean(X, axis=0)
    sd = np.maximum(1e-6, np.nanstd(X, axis=0))
    Xs = np.nan_to_num((X - mu) / sd, nan=0.0)
    A = Xs.T @ Xs + alpha * np.eye(Xs.shape[1])

    yt = tr["actual_total"].to_numpy(dtype=np.float64)
    ym_t = float(np.mean(yt))
    wt = np.linalg.solve(A, Xs.T @ (yt - ym_t))
    tot_sd = float(np.std(yt - (ym_t + Xs @ wt)))

    ymg = tr["actual_margin"].to_numpy(dtype=np.float64)
    ym_m = float(np.mean(ymg))
    wm = np.linalg.solve(A, Xs.T @ (ymg - ym_m))
    mgn_sd = float(np.std(ymg - (ym_m + Xs @ wm)))

    return NBAMatchModel(
        tot_coef=wt, tot_int=ym_t, tot_mu=mu, tot_sd=sd, tot_resid_sd=max(8.0, tot_sd),
        mgn_coef=wm, mgn_int=ym_m, mgn_mu=mu, mgn_sd=sd, mgn_resid_sd=max(8.0, mgn_sd),
    )


def evaluate_nba_match_oos(model: NBAMatchModel, mdf: pd.DataFrame, *, test_min_season: int = 2026) -> dict[str, Any]:
    te = mdf[mdf["season"] >= test_min_season].copy()
    ptot, pmgn = model.predict(te)
    return {
        "n_games": int(len(te)),
        "total_mae": round(float(np.mean(np.abs(te["actual_total"] - ptot))), 3),
        "total_rmse": round(float(np.sqrt(np.mean((te["actual_total"] - ptot) ** 2))), 3),
        "margin_mae": round(float(np.mean(np.abs(te["actual_margin"] - pmgn))), 3),
        "margin_rmse": round(float(np.sqrt(np.mean((te["actual_margin"] - pmgn) ** 2))), 3),
        "away_b2b_margin_boost": round(float(model.mgn_coef[NBA_MATCH_FEATS.index("a_is_b2b")]), 3),
        "altitude_margin_boost": round(float(model.mgn_coef[NBA_MATCH_FEATS.index("away_at_altitude")]), 3),
    }
