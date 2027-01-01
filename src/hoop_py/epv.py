"""Dual-Track Basketball Shot Expected Points (xPts) & Expected Possession Value (EPV) Engine.

Follows MODELING-PLAYBOOK.md Section 11 (Dual-Track In-Game Modeling Convention) for BOTH
Men's NBA and Women's WNBA:
  1. Layer 1 — Terminal Field-Goal Conversion:
     - Track A (``xpts_geo``, 100% player/team-agnostic): opportunity quality from strictly
       pre-release spatial coordinates, shot family, modifiers, transition/putback/ATO, clock,
       and score margin (ZERO ``is_assisted``, ``is_blocked``, ``is_and_one`` leakage!).
       Powers fair Finishing Credit (``pts_oe = actual_shot_pts - xpts_geo``).
     - Track B (``xpts_full``, strictly causal pre-match shooter-aware): anchors on OOF
       ``logit(p_make_geo)`` + strictly causal pre-match shooter zone finishing skill
       (rim / non-rim 2PT / 3PT) shrunk with empirical Bayes & rookie cold-start prior.
  2. Layer 2 — Mid-Chain Expected Possession Value (``epv_geo``, Sole Canonical Rating Ledger):
     - 100% player/team-agnostic expected points remaining in the current possession from
       pre-event possession state.
     - Powers the Player EPV Credit Ledger (``epv_shooting``, ``epv_shot_creation``,
       ``epv_playmaking``, ``epv_rebounding``, ``epv_defense``, ``epv_total``).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import pearsonr

import lightgbm as lgb

from .constants import get_league_config

# 100% strictly pre-release, player/team-agnostic shot geometry & context features
# (ZERO is_assisted, ZERO is_blocked, ZERO is_and_one!)
XPTS_GEO_FEATS: tuple[str, ...] = (
    "shot_dist_clean",
    "shot_abs_x",
    "shot_y",
    "shot_angle",
    "is_three",
    "is_corner_3",
    "is_rim",
    "is_paint_non_rim",
    "shot_zone",
    "shot_family_code",
    "is_driving",
    "is_pullup",
    "is_step_back",
    "is_floater",
    "is_turnaround",
    "is_fadeaway",
    "is_running",
    "is_cutting",
    "is_alley_oop",
    "is_putback",
    "is_tip",
    "is_bank",
    "is_reverse",
    "is_finger_roll",
    "is_transition",
    "is_second_chance_play",
    "is_ato",
    "sec_into_poss",
    "is_end_period_heave",
    "period_num",
    "sec_rem_period",
    "pre_margin_off",
    "is_home_off",
)

# 100% strictly pre-event, player/team-agnostic possession state features for epv_geo
# (Replaces broken 91.9%-NaN/post-event raw ``in_penalty`` / ``team_fouls_q`` with strictly
# pre-event bonus & smooth Poisson reach-bonus features; Track A excludes noisy on-court foul load.)
EPV_GEO_FEATS: tuple[str, ...] = (
    "poss_start_code",
    "is_second_chance_possession",
    "chance_num",
    "sec_into_poss",
    "def_in_bonus_pre",
    "off_in_bonus_pre",
    "def_tf_pre",
    "def_ftb_pre",
    "def_p_reach_bonus",
    "def_bonus_time_rem",
    "def_exp_bonus_time",
    "period_num",
    "sec_rem_period",
    "is_ot",
    "pre_margin_off",
    "is_home_off",
    "is_ato",
)

# Optional Track B causal pre-game team strength controls (never used in canonical Track A epv_geo)
EPV_TRACK_B_TEAM_FEATS: tuple[str, ...] = (
    "off_ortg",
    "def_drtg",
)


# Empirically fitted PBP EPV event credit attribution shares relative to shoot_oe (0.4405),
# derived strictly on Train 2021-2024 NBA (n=527 >=800m -> Val 2025 n=379) predicting pure ORAPM/DRAPM.
EPV_CREDIT_SHARES: dict[str, float] = {
    "assist": 0.42,  # ast_pass_xg / shoot_oe = 0.1878 / 0.4405
    "block": 0.46,   # blk_xg / shoot_oe = 0.2023 / 0.4405
    "oreb": 0.40,    # oreb_sc / shoot_oe = 0.1731 / 0.4405
    "dreb": 0.12,    # dreb_sc / shoot_oe = 0.0518 / 0.4405
}


@dataclass
class ShotDualTrackModel:
    league: str
    geo_model: Any
    full_model: Any
    rookie_prior: float = -0.044
    uses_opp_defense: bool = False

    def predict_geo(self, shots_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        X = shots_df[list(XPTS_GEO_FEATS)].to_numpy(dtype=np.float64)
        p = np.clip(self.geo_model.predict_proba(X)[:, 1], 0.01, 0.99)
        pts_att = np.where(shots_df["is_three"].to_numpy() > 0.5, 3.0, 2.0)
        return p, p * pts_att

    def predict_full(self, shots_df: pd.DataFrame, p_geo: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        X_f = _shot_full_matrix(shots_df, p_geo, include_opp_defense=self.uses_opp_defense)
        raw_margin = logit(np.clip(p_geo, 0.01, 0.99))
        delta = self.full_model.predict(X_f, raw_score=True)
        p_full = np.clip(expit(raw_margin + delta), 0.01, 0.99)
        pts_att = np.where(shots_df["is_three"].to_numpy() > 0.5, 3.0, 2.0)
        return p_full, p_full * pts_att


def _attach_epv_team_strength(
    pbp_df: pd.DataFrame,
    team_ratings: pd.DataFrame | None,
    *,
    league: str = "nba",
) -> pd.DataFrame:
    """Attach strictly causal pre-game ``off_ortg`` / ``def_drtg`` for optional Track B EPV."""
    prior_ortg = float(get_league_config(league)["prior_ortg"])
    out = pbp_df
    if "off_ortg" in out.columns and "def_drtg" in out.columns and team_ratings is None:
        return out
    out = pbp_df.copy()
    if team_ratings is None or team_ratings.empty:
        if "off_ortg" not in out.columns:
            out["off_ortg"] = prior_ortg
        if "def_drtg" not in out.columns:
            out["def_drtg"] = prior_ortg
        return out

    tr = team_ratings[["game_id", "team", "ortg_slow", "drtg_slow"]].drop_duplicates(["game_id", "team"])
    g_tr = tr["game_id"].astype(str)
    t_tr = tr["team"].astype(str)
    ortg_map = dict(zip(zip(g_tr, t_tr), pd.to_numeric(tr["ortg_slow"], errors="coerce")))
    drtg_map = dict(zip(zip(g_tr, t_tr), pd.to_numeric(tr["drtg_slow"], errors="coerce")))

    is_ho = out["is_home_off"].to_numpy() > 0.5
    off_tm = np.where(is_ho, out["home_team"].astype(str).to_numpy(), out["away_team"].astype(str).to_numpy())
    def_tm = np.where(is_ho, out["away_team"].astype(str).to_numpy(), out["home_team"].astype(str).to_numpy())
    gids = out["game_id"].astype(str).to_numpy()
    o_vals = np.array([ortg_map.get((g, t), np.nan) for g, t in zip(gids, off_tm)], dtype=np.float64)
    d_vals = np.array([drtg_map.get((g, t), np.nan) for g, t in zip(gids, def_tm)], dtype=np.float64)
    out["off_ortg"] = np.where(np.isfinite(o_vals), o_vals, prior_ortg)
    out["def_drtg"] = np.where(np.isfinite(d_vals), d_vals, prior_ortg)
    return out


@dataclass
class EPVModel:
    league: str
    model: Any
    base_poss_epv: float
    second_chance_epv: float
    live_tov_trans_bonus: float
    feature_cols: tuple[str, ...] = EPV_GEO_FEATS
    uses_team_strength: bool = False

    def predict_epv(
        self,
        pbp_df: pd.DataFrame,
        *,
        team_ratings: pd.DataFrame | None = None,
    ) -> np.ndarray:
        df_use = (
            _attach_epv_team_strength(pbp_df, team_ratings, league=self.league)
            if self.uses_team_strength
            else pbp_df
        )
        X = df_use[list(self.feature_cols)].to_numpy(dtype=np.float64)
        return np.clip(self.model.predict(X), 0.10, 2.20)


def _shot_full_matrix(shots_df: pd.DataFrame, p_geo: np.ndarray, *, include_opp_defense: bool = False) -> np.ndarray:
    cols = [
        logit(np.clip(p_geo, 0.01, 0.99)),
        shots_df["is_three"].to_numpy(dtype=np.float64),
        shots_df["is_rim"].to_numpy(dtype=np.float64),
        shots_df["shooter_zone_oe"].to_numpy(dtype=np.float64),
        shots_df["shooter_overall_oe"].to_numpy(dtype=np.float64),
        shots_df["shooter_3p_oe"].to_numpy(dtype=np.float64),
        shots_df["shooter_rim_oe"].to_numpy(dtype=np.float64),
        np.log1p(shots_df["shooter_n_shots"].to_numpy(dtype=np.float64)),
        shots_df["shooter_is_cold"].to_numpy(dtype=np.float64),
    ]
    if include_opp_defense:
        is_2 = 1.0 - shots_df["is_three"].to_numpy(dtype=np.float64)
        is_r = shots_df["is_rim"].to_numpy(dtype=np.float64)
        ox = shots_df["opp_xrapm_def"].to_numpy(dtype=np.float64) if "opp_xrapm_def" in shots_df.columns else np.zeros(len(shots_df))
        od2 = shots_df["opp_dfg2"].to_numpy(dtype=np.float64) if "opp_dfg2" in shots_df.columns else np.zeros(len(shots_df))
        om = shots_df["opp_mdef"].to_numpy(dtype=np.float64) if "opp_mdef" in shots_df.columns else np.zeros(len(shots_df))
        oh = shots_df["opp_hustle_def"].to_numpy(dtype=np.float64) if "opp_hustle_def" in shots_df.columns else np.zeros(len(shots_df))
        cols.extend([ox, od2, om, oh, is_r * od2, is_2 * ox])
    return np.column_stack(cols)


def add_causal_shooter_finishing_features(
    shots_df: pd.DataFrame,
    p_geo_oof: np.ndarray,
    *,
    rookie_prior: float = -0.044,
    hl_shots: float = 1200.0,
    k_all: float = 150.0,
    k_zone: tuple[float, float, float] = (100.0, 120.0, 300.0),
) -> pd.DataFrame:
    """Build strictly causal pre-match (< game_date) shooter zone finishing skill from OOF p_make_geo.

    Zero leakage: updates shooter accumulators ONLY AFTER each game_date finishes.
    Default decay/shrinkage (``hl=1200``, ``k_all=150``, ``k_zone=(100,120,300)``) was selected on
    strictly pre-2026 Train 2021-2024 -> Val 2025 shot LogLoss.
    """
    df = shots_df.sort_values(["gdate", "game_id", "order_index"]).reset_index(drop=True)
    # Re-align p_geo_oof if shots_df was already sorted; caller passes aligned array
    p_geo = np.asarray(p_geo_oof, dtype=np.float64)
    y_made = df["is_made_shot"].to_numpy(dtype=np.float64)
    oe_obs = y_made - p_geo

    aids = df["shooter_player_id"].to_numpy()
    uniq_a, a_idx = np.unique(aids, return_inverse=True)
    n_p = len(uniq_a)
    gdays = df["gdate"].to_numpy().astype("datetime64[D]").astype(np.int64)
    is_three = df["is_three"].to_numpy(dtype=np.float64)
    is_rim = df["is_rim"].to_numpy(dtype=np.float64)
    # 3 macro zones: 0=rim, 1=mid/paint2, 2=3PT
    z3 = np.where(is_three > 0.5, 2, np.where(is_rim > 0.5, 0, 1))

    # Exponentially decayed shot-level accumulators (empirically selected on Train 2021-24 -> Val 2025)
    d_sh = 0.5 ** (1.0 / float(hl_shots))
    k_all = float(k_all)
    k_zone_arr = np.asarray(k_zone, dtype=np.float64)

    all_num = np.zeros(n_p, dtype=np.float64)
    all_den = np.zeros(n_p, dtype=np.float64)
    z_num = np.zeros((n_p, 3), dtype=np.float64)
    z_den = np.zeros((n_p, 3), dtype=np.float64)
    raw_n = np.zeros(n_p, dtype=np.float64)

    n = len(df)
    out_all = np.empty(n, dtype=np.float64)
    out_z = np.empty(n, dtype=np.float64)
    out_3p = np.empty(n, dtype=np.float64)
    out_rim = np.empty(n, dtype=np.float64)
    out_n = np.empty(n, dtype=np.float64)
    out_cold = np.empty(n, dtype=np.float64)

    change_idx = np.flatnonzero(np.concatenate(([True], gdays[1:] != gdays[:-1], [True])))
    for b_i in range(len(change_idx) - 1):
        lo, hi = int(change_idx[b_i]), int(change_idx[b_i + 1])
        # Emit strictly pre-date shooter skill
        sl_a = a_idx[lo:hi]
        sl_z = z3[lo:hi]
        ov = (all_num[sl_a] + k_all * rookie_prior) / (all_den[sl_a] + k_all)
        r_oe = (z_num[sl_a, 0] + k_zone_arr[0] * ov) / (z_den[sl_a, 0] + k_zone_arr[0])
        m_oe = (z_num[sl_a, 1] + k_zone_arr[1] * ov) / (z_den[sl_a, 1] + k_zone_arr[1])
        t_oe = (z_num[sl_a, 2] + k_zone_arr[2] * ov) / (z_den[sl_a, 2] + k_zone_arr[2])

        out_all[lo:hi] = ov
        out_rim[lo:hi] = r_oe
        out_3p[lo:hi] = t_oe
        out_z[lo:hi] = np.where(sl_z == 2, t_oe, np.where(sl_z == 0, r_oe, m_oe))
        out_n[lo:hi] = raw_n[sl_a]
        out_cold[lo:hi] = (raw_n[sl_a] < 40.0).astype(np.float64)

        # Post-date updates ONLY AFTER gdate completes
        for idx in range(lo, hi):
            pi = int(a_idx[idx])
            zi = int(z3[idx])
            oe = oe_obs[idx]
            all_num[pi] = d_sh * all_num[pi] + oe
            all_den[pi] = d_sh * all_den[pi] + 1.0
            z_num[pi, zi] = d_sh * z_num[pi, zi] + oe
            z_den[pi, zi] = d_sh * z_den[pi, zi] + 1.0
            raw_n[pi] += 1.0

    df["p_make_geo_oof"] = p_geo
    df["xpts_geo_oof"] = p_geo * np.where(is_three > 0.5, 3.0, 2.0)
    df["shooter_overall_oe"] = out_all
    df["shooter_zone_oe"] = out_z
    df["shooter_3p_oe"] = out_3p
    df["shooter_rim_oe"] = out_rim
    df["shooter_n_shots"] = out_n
    df["shooter_is_cold"] = out_cold
    return df


def fit_shot_dual_track_model(
    pbp_df: pd.DataFrame,
    *,
    league: str = "nba",
    train_max_season: int = 2025,
    opp_defense_df: pd.DataFrame | None = None,
) -> tuple[ShotDualTrackModel, pd.DataFrame]:
    """Fit Track A (``xpts_geo``) and Track B (``xpts_full`` anchored on OOF Track A) strictly <= train_max_season.

    Returns ``(model, shots_with_causal_features)`` where ``p_make_geo_oof`` is strictly
    out-of-fold across training seasons and out-of-sample on seasons > train_max_season.
    """
    shots = pbp_df[pbp_df["is_field_goal"] > 0.5].sort_values(["gdate", "game_id", "order_index"]).reset_index(drop=True)
    tr_mask = shots["season"].to_numpy() <= train_max_season
    tr_shots = shots[tr_mask]

    # 1. Produce strictly season-out-of-fold p_make_geo on training seasons (prevents Track A overfitting!)
    p_geo_oof = np.zeros(len(shots), dtype=np.float64)
    tr_seasons = sorted(int(s) for s in tr_shots["season"].unique())

    def _make_geo_clf() -> lgb.LGBMClassifier:
        return lgb.LGBMClassifier(
            n_estimators=260,
            learning_rate=0.04,
            num_leaves=31,
            min_child_samples=120,
            subsample=0.8,
            colsample_bytree=0.85,
            reg_alpha=2.0,
            reg_lambda=15.0,
            n_jobs=4,
            random_state=42,
            verbose=-1,
        )

    X_all = shots[list(XPTS_GEO_FEATS)].to_numpy(dtype=np.float64)
    y_all = shots["is_made_shot"].to_numpy(dtype=np.float64)

    if len(tr_seasons) >= 2:
        for szn in tr_seasons:
            val_m = (shots["season"].to_numpy() == szn)
            fit_m = tr_mask & (~val_m)
            clf_cv = _make_geo_clf()
            clf_cv.fit(X_all[fit_m], y_all[fit_m])
            p_geo_oof[val_m] = np.clip(clf_cv.predict_proba(X_all[val_m])[:, 1], 0.01, 0.99)
    else:
        clf_cv = _make_geo_clf()
        clf_cv.fit(X_all[tr_mask], y_all[tr_mask])
        p_geo_oof[tr_mask] = np.clip(clf_cv.predict_proba(X_all[tr_mask])[:, 1], 0.01, 0.99)

    # Fit final Track A geo model on all <= train_max_season and score OOS seasons
    geo_model = _make_geo_clf()
    geo_model.fit(X_all[tr_mask], y_all[tr_mask])
    if (~tr_mask).any():
        p_geo_oof[~tr_mask] = np.clip(geo_model.predict_proba(X_all[~tr_mask])[:, 1], 0.01, 0.99)

    # 2. Estimate empirical cold-start rookie_prior strictly from <= train_max_season OOF residuals (< 40 prior shots)
    shots_tmp = add_causal_shooter_finishing_features(shots, p_geo_oof, rookie_prior=0.0)
    cold_tr = (shots_tmp["season"].to_numpy() <= train_max_season) & (shots_tmp["shooter_n_shots"].to_numpy() < 40.0)
    if len(tr_seasons) >= 2:
        cold_tr &= shots_tmp["season"].to_numpy() > min(tr_seasons)
    if cold_tr.sum() >= 200:
        emp_rookie_prior = float(np.clip(np.mean(y_all[cold_tr] - p_geo_oof[cold_tr]), -0.08, 0.0))
    else:
        emp_rookie_prior = -0.044
    shots_c = add_causal_shooter_finishing_features(shots, p_geo_oof, rookie_prior=emp_rookie_prior)
    use_opp = opp_defense_df is not None and not opp_defense_df.empty
    if use_opp:
        shots_c["def_team"] = np.where(shots_c["is_home_off"] > 0.5, shots_c["away_team"], shots_c["home_team"])
        keep_od = ["game_id", "team"] + [c for c in ("opp_xrapm_def", "opp_dfg2", "opp_mdef", "opp_hustle_def") if c in opp_defense_df.columns]
        shots_c = shots_c.merge(opp_defense_df[keep_od], left_on=["game_id", "def_team"], right_on=["game_id", "team"], how="left").drop(columns=["team"])
        for c in ("opp_xrapm_def", "opp_dfg2", "opp_mdef", "opp_hustle_def"):
            shots_c[c] = shots_c[c].fillna(0.0) if c in shots_c.columns else 0.0

    # 3. Fit Track B residual head in log-odds space on training seasons (after 1st season warmup if available)
    tr_full_mask = shots_c["season"].to_numpy() <= train_max_season
    if len(tr_seasons) >= 2:
        tr_full_mask = tr_full_mask & (shots_c["shooter_n_shots"].to_numpy() >= 1.0)
    X_full_tr = _shot_full_matrix(shots_c[tr_full_mask], shots_c.loc[tr_full_mask, "p_make_geo_oof"].to_numpy(), include_opp_defense=use_opp)
    y_full_tr = shots_c.loc[tr_full_mask, "is_made_shot"].to_numpy(dtype=np.float64)
    init_margin_tr = logit(np.clip(shots_c.loc[tr_full_mask, "p_make_geo_oof"].to_numpy(), 0.01, 0.99))

    full_model = lgb.LGBMRegressor(
        objective="xentropy",
        n_estimators=120,
        learning_rate=0.03,
        num_leaves=15,
        min_child_samples=200,
        subsample=0.8,
        colsample_bytree=0.9,
        reg_alpha=5.0,
        reg_lambda=30.0,
        n_jobs=4,
        random_state=42,
        verbose=-1,
    )
    # LightGBM binary logloss with explicit init_score = logit(p_make_geo_oof) -> outputs exact log-odds delta!
    dtrain = lgb.Dataset(X_full_tr, label=y_full_tr, init_score=init_margin_tr)
    params = {
        "objective": "binary",
        "learning_rate": 0.03,
        "num_leaves": 15,
        "min_data_in_leaf": 200,
        "feature_fraction": 0.9,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "lambda_l1": 5.0,
        "lambda_l2": 30.0,
        "num_threads": 4,
        "seed": 42,
        "verbose": -1,
    }
    full_booster = lgb.train(params, dtrain, num_boost_round=120)

    mdl = ShotDualTrackModel(league=league, geo_model=geo_model, full_model=full_booster, rookie_prior=round(emp_rookie_prior, 4), uses_opp_defense=use_opp)
    p_full_all, xpts_full_all = mdl.predict_full(shots_c, shots_c["p_make_geo_oof"].to_numpy())
    shots_c["p_make_full"] = p_full_all
    shots_c["xpts_full"] = xpts_full_all
    return mdl, shots_c


def evaluate_shot_dual_track_oos(
    shots_df: pd.DataFrame,
    *,
    test_min_season: int = 2026,
    test_max_season: int | None = None,
) -> dict[str, Any]:
    """Evaluate Track A (xpts_geo) vs Track B (xpts_full) OOS + odd-even finishing skill preservation."""
    msk = shots_df["season"] >= test_min_season
    if test_max_season is not None:
        msk &= shots_df["season"] <= test_max_season
    te = shots_df[msk].copy()
    y = te["is_made_shot"].to_numpy(dtype=np.float64)
    pg = np.clip(te["p_make_geo_oof"].to_numpy(dtype=np.float64), 1e-4, 1.0 - 1e-4)
    pf = np.clip(te["p_make_full"].to_numpy(dtype=np.float64), 1e-4, 1.0 - 1e-4)

    ll_g = -float(np.mean(y * np.log(pg) + (1.0 - y) * np.log(1.0 - pg)))
    ll_f = -float(np.mean(y * np.log(pf) + (1.0 - y) * np.log(1.0 - pf)))
    br_g = float(np.mean((y - pg) ** 2))
    br_f = float(np.mean((y - pf) ** 2))

    # 10-bin calibration ECE
    def _ece(p: np.ndarray) -> float:
        bins = np.linspace(0.0, 1.0, 11)
        e = 0.0
        for i in range(10):
            m = (p >= bins[i]) & (p < bins[i + 1])
            if m.sum() >= 30:
                e += (m.sum() / len(p)) * abs(float(np.mean(y[m])) - float(np.mean(p[m])))
        return e

    # Odd-even game finishing skill check (proves Track A preserves real shooter skill without absorption!)
    te["pts_oe_geo"] = te["play_pts"] - te["xpts_geo_oof"]
    g_rank = te.groupby("shooter_player_id")["game_id"].transform(lambda s: pd.factorize(s)[0])
    te["parity"] = g_rank % 2
    agg = te.groupby(["shooter_player_id", "parity"]).agg(n=("pts_oe_geo", "size"), oe=("pts_oe_geo", "mean")).unstack()
    valid = (agg[("n", 0)] >= 40) & (agg[("n", 1)] >= 40)
    odd_even_r = float(pearsonr(agg.loc[valid, ("oe", 0)], agg.loc[valid, ("oe", 1)])[0]) if valid.sum() >= 25 else np.nan

    return {
        "n_shots": int(len(te)),
        "geo_logloss": round(ll_g, 5),
        "full_logloss": round(ll_f, 5),
        "delta_logloss": round(ll_f - ll_g, 5),
        "geo_brier": round(br_g, 5),
        "full_brier": round(br_f, 5),
        "geo_ece": round(_ece(pg), 4),
        "full_ece": round(_ece(pf), 4),
        "odd_even_finishing_r": round(odd_even_r, 3) if np.isfinite(odd_even_r) else None,
        "odd_even_n_players": int(valid.sum()),
    }


def fit_epv_model(
    pbp_df: pd.DataFrame,
    *,
    league: str = "nba",
    train_max_season: int = 2025,
    team_ratings: pd.DataFrame | None = None,
) -> EPVModel:
    """Fit Expected Possession Value model <= train_max_season.

    Defaults to canonical Track A (``epv_geo``, strictly player/team-agnostic using clean
    pre-event bonus & smooth Poisson reach-bonus features, free of noisy on-court foul load).
    Pass causal ``team_ratings`` to fit optional Track B EPV controlling for pre-game
    ``off_ortg`` / ``def_drtg``.
    """
    use_team = team_ratings is not None and not team_ratings.empty
    df_fit = _attach_epv_team_strength(pbp_df, team_ratings, league=league) if use_team else pbp_df
    feat_cols: tuple[str, ...] = (EPV_GEO_FEATS + EPV_TRACK_B_TEAM_FEATS) if use_team else EPV_GEO_FEATS

    # Train on valid active possession plays (exclude neutral jumpballs/subs with missing possession_number)
    pnum = pd.to_numeric(df_fit["possession_number"], errors="coerce").fillna(-1).to_numpy()
    valid_m = (pnum > 0) & (df_fit["home_poss_sign"].to_numpy() != 0.0) & (df_fit["season"].to_numpy() <= train_max_season)
    tr = df_fit[valid_m]

    X_tr = tr[list(feat_cols)].to_numpy(dtype=np.float64)
    y_tr = tr["poss_pts_remaining"].to_numpy(dtype=np.float64)

    mdl = lgb.LGBMRegressor(
        n_estimators=220,
        learning_rate=0.04,
        num_leaves=31,
        min_child_samples=250,
        subsample=0.8,
        colsample_bytree=0.85,
        reg_alpha=3.0,
        reg_lambda=25.0,
        n_jobs=4,
        random_state=42,
        verbose=-1,
    )
    mdl.fit(X_tr, y_tr)

    # Empirical possession baselines for exact zero-sum rebound/turnover EPV accounting
    start_m = tr["sec_into_poss"] <= 1.0
    base_epv = float(tr.loc[start_m, "poss_pts_remaining"].mean()) if start_m.any() else 1.08
    sc_m = tr["is_second_chance_possession"] > 0.5
    sc_epv = float(tr.loc[sc_m, "poss_pts_remaining"].mean()) if sc_m.any() else 1.12
    ltov_m = tr["poss_start_code"] == 2  # after_live_ball_turnover
    fg_m = tr["poss_start_code"] == 1    # after_made_fg
    ltov_epv = float(tr.loc[ltov_m, "poss_pts_remaining"].mean()) if ltov_m.any() else base_epv + 0.18
    fg_epv = float(tr.loc[fg_m, "poss_pts_remaining"].mean()) if fg_m.any() else base_epv
    trans_bonus = float(np.clip(ltov_epv - fg_epv, 0.05, 0.40))

    return EPVModel(
        league=league,
        model=mdl,
        base_poss_epv=base_epv,
        second_chance_epv=sc_epv,
        live_tov_trans_bonus=trans_bonus,
        feature_cols=feat_cols,
        uses_team_strength=use_team,
    )


def evaluate_epv_oos(
    epv_model: EPVModel,
    pbp_df: pd.DataFrame,
    *,
    test_min_season: int = 2026,
    test_max_season: int | None = None,
    team_ratings: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Evaluate ``epv_geo`` (or Track B EPV) strictly out-of-sample (RMSE, MAE, and calibration)."""
    pnum = pd.to_numeric(pbp_df["possession_number"], errors="coerce").fillna(-1).to_numpy()
    msk = (pnum > 0) & (pbp_df["home_poss_sign"].to_numpy() != 0.0) & (pbp_df["season"].to_numpy() >= test_min_season)
    if test_max_season is not None:
        msk &= pbp_df["season"].to_numpy() <= test_max_season
    te = pbp_df[msk]
    y = te["poss_pts_remaining"].to_numpy(dtype=np.float64)
    pred = epv_model.predict_epv(te, team_ratings=team_ratings)
    base_pred = np.full_like(y, epv_model.base_poss_epv)
    rmse_m = float(np.sqrt(np.mean((y - pred) ** 2)))
    rmse_b = float(np.sqrt(np.mean((y - base_pred) ** 2)))
    return {
        "n_plays": int(len(te)),
        "epv_rmse": round(rmse_m, 4),
        "base_rmse": round(rmse_b, 4),
        "delta_rmse": round(rmse_m - rmse_b, 4),
        "epv_mae": round(float(np.mean(np.abs(y - pred))), 4),
        "mean_pred_epv": round(float(np.mean(pred)), 4),
        "mean_actual_pts": round(float(np.mean(y)), 4),
        "base_poss_epv": round(epv_model.base_poss_epv, 3),
        "second_chance_epv": round(epv_model.second_chance_epv, 3),
        "live_tov_trans_bonus": round(epv_model.live_tov_trans_bonus, 3),
    }


def compute_player_epv_ledger(
    pbp_df: pd.DataFrame,
    shot_model: ShotDualTrackModel,
    epv_model: EPVModel,
    *,
    league: str = "nba",
) -> pd.DataFrame:
    """Compute canonical player EPV credit ledger strictly from Track A ``epv_geo`` and ``xpts_geo``.

    Decomposes every player's play-by-play contribution into:
      - ``epv_shooting`` (finishing above shot quality + FT above league average)
      - ``epv_shot_creation`` (creating high-xPts looks vs possession baseline)
      - ``epv_playmaking`` (assist credit share minus turnover EPV cost)
      - ``epv_rebounding`` (offensive & defensive rebound possession-value swings)
      - ``epv_defense`` (steals, blocks, and shooting fouls committed)
      - ``epv_total`` (sum of all components)
    """
    lcfg = get_league_config(league)
    lg_ft = float(lcfg["prior_ft"])
    oreb_rate = float(lcfg["prior_orb"])

    df = pbp_df.copy()
    epv_before = epv_model.predict_epv(df)

    # Track A xpts_geo on all field goals
    is_fg = df["is_field_goal"].to_numpy() > 0.5
    xpts_geo = np.zeros(len(df), dtype=np.float64)
    if is_fg.any():
        _, xpts_fg = shot_model.predict_geo(df.loc[is_fg])
        xpts_geo[is_fg] = xpts_fg

    # Accumulate credits per (season, player_id)
    # Tuple slots: [shooting, shot_creation, playmaking, rebounding, defense, n_games_set, name]
    credits: dict[tuple[int, str], list[float]] = {}
    games_seen: dict[tuple[int, str], set[str]] = {}
    names: dict[str, str] = {}

    def _add(szn: int, pid: str, pname: str, gid: str, slot: int, val: float) -> None:
        if not pid or pid == "nan":
            return
        k = (szn, pid)
        arr = credits.get(k)
        if arr is None:
            arr = [0.0, 0.0, 0.0, 0.0, 0.0]
            credits[k] = arr
            games_seen[k] = set()
        arr[slot] += val
        games_seen[k].add(gid)
        if pname and pid not in names:
            names[pid] = pname

    seasons = df["season"].to_numpy(dtype=np.int32)
    gids = df["game_id"].to_numpy()
    play_pts = df["play_pts"].to_numpy(dtype=np.float64)
    is_ft = df["is_free_throw"].to_numpy() > 0.5
    is_tov = df["is_turnover"].to_numpy() > 0.5
    is_ltov = df["is_live_ball_turnover"].to_numpy() > 0.5
    is_reb = df["is_rebound"].to_numpy() > 0.5
    is_oreb = df["is_offensive_rebound"].to_numpy() > 0.5
    is_ast = df["is_assisted"].to_numpy() > 0.5
    is_blk = df["is_blocked"].to_numpy() > 0.5
    is_sfoul = df["is_shooting_foul"].to_numpy() > 0.5

    sh_id = df["shooter_player_id"].to_numpy(); sh_nm = df["shooter_player_name"].fillna("").astype(str).to_numpy()
    as_id = df["assist_player_id"].to_numpy();  as_nm = df["assist_player_name"].fillna("").astype(str).to_numpy()
    bk_id = df["block_player_id"].to_numpy();   bk_nm = df["block_player_name"].fillna("").astype(str).to_numpy()
    st_id = df["steal_player_id"].to_numpy();   st_nm = df["steal_player_name"].fillna("").astype(str).to_numpy()
    tv_id = df["turnover_player_id"].to_numpy(); tv_nm = df["turnover_player_name"].fillna("").astype(str).to_numpy()
    rb_id = df["rebound_player_id"].to_numpy(); rb_nm = df["rebound_player_name"].fillna("").astype(str).to_numpy()
    fl_id = df["foul_player_id"].to_numpy();    fl_nm = df["foul_player_name"].fillna("").astype(str).to_numpy()

    sc_epv = epv_model.second_chance_epv
    trans_b = epv_model.live_tov_trans_bonus
    w_ast = float(EPV_CREDIT_SHARES["assist"])
    w_blk = float(EPV_CREDIT_SHARES["block"])
    oreb_val = float(EPV_CREDIT_SHARES["oreb"]) * sc_epv
    dreb_val = float(EPV_CREDIT_SHARES["dreb"]) * oreb_rate * sc_epv

    for i in range(len(df)):
        szn = int(seasons[i])
        gid = str(gids[i])
        eb = float(epv_before[i])

        if is_fg[i]:
            xg = float(xpts_geo[i])
            act = float(play_pts[i])
            shoot_v = act - xg
            create_v = xg - eb
            if is_ast[i] and as_id[i]:
                # Shooter gets 100% finishing + 60% shot creation; assister gets 40% creation + empirical playmaking lift
                _add(szn, sh_id[i], sh_nm[i], gid, 0, shoot_v)
                _add(szn, sh_id[i], sh_nm[i], gid, 1, 0.60 * create_v)
                _add(szn, as_id[i], as_nm[i], gid, 2, 0.40 * create_v + w_ast * xg)
            else:
                _add(szn, sh_id[i], sh_nm[i], gid, 0, shoot_v)
                _add(szn, sh_id[i], sh_nm[i], gid, 1, create_v)
            if is_blk[i] and bk_id[i]:
                _add(szn, bk_id[i], bk_nm[i], gid, 4, w_blk * xg)
        elif is_ft[i]:
            _add(szn, sh_id[i], sh_nm[i], gid, 0, float(play_pts[i]) - lg_ft)
        elif is_tov[i]:
            cost = eb + (trans_b if is_ltov[i] else 0.0)
            _add(szn, tv_id[i], tv_nm[i], gid, 2, -cost)
            if st_id[i]:
                _add(szn, st_id[i], st_nm[i], gid, 4, cost)
        elif is_reb[i]:
            if is_oreb[i]:
                _add(szn, rb_id[i], rb_nm[i], gid, 3, oreb_val)
            else:
                _add(szn, rb_id[i], rb_nm[i], gid, 3, dreb_val)
        elif is_sfoul[i]:
            # Shooting foul costs defender ~0.45 EPV above baseline possession (2 FTs * ~0.79 - 1.10)
            _add(szn, fl_id[i], fl_nm[i], gid, 4, -(2.0 * lg_ft - eb))

    rows: list[dict[str, Any]] = []
    for (szn, pid), arr in credits.items():
        ng = max(1, len(games_seen[(szn, pid)]))
        tot = sum(arr)
        rows.append({
            "season": szn,
            "athlete_id": pid,
            "player_name": names.get(pid, pid),
            "games": ng,
            "epv_shooting": round(arr[0], 2),
            "epv_shot_creation": round(arr[1], 2),
            "epv_playmaking": round(arr[2], 2),
            "epv_rebounding": round(arr[3], 2),
            "epv_defense": round(arr[4], 2),
            "epv_total": round(tot, 2),
            "epv_per_game": round(tot / ng, 3),
        })
    return pd.DataFrame(rows).sort_values(["season", "epv_total"], ascending=[True, False]).reset_index(drop=True)
