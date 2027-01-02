"""Strictly causal NBA player-level prop projection engine v2 (Points, Rebounds, Assists, 3PM, PRA).

Two-stage NBA domain-physics architecture:
  1. Causal Minutes model: OT-normalized multi-horizon minutes EWMA (fast/slow/career) +
     minutes volatility + return-from-injury ramp + position-aware teammate-out minutes
     redistribution (excluding healthy coach's-decision bench DNPs) + rest/B2B/3-in-4 +
     Denver/Utah altitude + market-free match-model blowout risk (`|pred_margin|`) +
     playoffs rotation tightening.
  2. Causal Per-Minute Rate & Shot-Volume x Efficiency models: minutes-weighted per-minute
     rates + sticky volume decomposition (`FGA/3PA/FTA/OREB/DREB/USG`) x shrunk shooting
     efficiency (`2P%/3P%/FT%`) + shooting-luck reversion + true Dean Oliver team/opponent
     pace + opponent positional defense (`G`/`F`/`C`) + Four Factors + coherent PRA blend
     (`0.50 * (PTS + REB + AST) + 0.50 * PRA_direct`).
  3. Hybrid Physics Ridge + 0.50x Regularized LightGBM Residual (strictly OOS-validated).
  4. Dual-track lineup parity (`mode="confirmed"` T-30m vs `mode="pre_lineup"` T-24h).
  5. Calibrated distributional heads: Negative Binomial (`nbinom`) for discrete/right-skewed
     counting props (`points`, `rebounds`, `assists`, `fg3m`, `pra`) and Heteroscedastic
     Normal for continuous `minutes`.

Every feature is computed strictly from games with ``game_date < current_game_date``.
100% market-free: zero bookmaker or Betfair prices enter features or training.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.stats import gamma as _gamma_dist, nbinom, norm

try:
    import lightgbm as _lgb
except Exception:  # pragma: no cover
    _lgb = None

try:
    from catboost import CatBoostRegressor as _CatBoostRegressor
except Exception:  # pragma: no cover
    _CatBoostRegressor = None

from .constants import (
    HIGH_ALTITUDE_TEAMS,
    clean_player_box,
    extract_schedule_day_events,
    get_league_config,
)
from .ratings import (
    N_TEAMS,
    TEAM_IDX,
    build_causal_team_ratings,
)

NBA_PROPS: tuple[str, ...] = ("points", "rebounds", "assists", "fg3m", "pra")
POS_IDX: dict[str, int] = {"G": 0, "F": 1, "C": 2}

# Wave 4 pre-holdout-verified (H1 2024 -> H2 2024) Power-Law SD calibration defaults for points
DEFAULT_POINTS_PL_SD_A: float = 0.0240
DEFAULT_POINTS_PL_SD_B: float = 0.0963
DEFAULT_POINTS_PL_SD_REF_MU: float = 15.0
DEFAULT_POINTS_PL_SD_MIN_MU: float = 3.0

MIN_FEATS_CONFIRMED: tuple[str, ...] = (
    "min_ewma_fast",
    "min_ewma_opt",
    "min_ewma_slow",
    "min_ewma_career",
    "min_sd_slow",
    "is_starter",
    "starter_rate_fast",
    "starter_rate_slow",
    "days_since_player_last",
    "returning_from_absence",
    "missing_team_min",
    "missing_team_usg",
    "missing_same_pos_min",
    "missing_same_pos_usg",
    "missing_same_pos_starters",
    "missing_other_pos_min",
    "st_x_miss_sp_min",
    "pred_abs_margin",
    "pred_margin_signed",
    "pred_total",
    "st_x_blowout",
    "st_x_playoffs",
    "foul_pm_slow",
    "is_home",
    "is_b2b",
    "is_3in4",
    "days_rest_clip",
    "away_at_altitude",
    "is_playoffs",
    "xrapm_net",
    "pbp_epv_pm",
    "age_at_game",
    "min_share_active",
    "cons_min_anchor",
    "usg_share_active",
    "pair_out_min_boost",
)

MIN_FEATS_PRE_LINEUP: tuple[str, ...] = (
    "min_ewma_fast",
    "min_ewma_opt",
    "min_ewma_slow",
    "min_ewma_career",
    "min_sd_slow",
    "starter_rate_fast",
    "starter_rate_slow",
    "days_since_player_last",
    "returning_from_absence",
    "missing_team_min",
    "missing_team_usg",
    "missing_same_pos_min",
    "missing_same_pos_usg",
    "missing_same_pos_starters",
    "missing_other_pos_min",
    "pl_x_miss_sp_min",
    "pred_abs_margin",
    "pred_margin_signed",
    "pred_total",
    "pl_x_blowout",
    "pl_x_playoffs",
    "foul_pm_slow",
    "is_home",
    "is_b2b",
    "is_3in4",
    "days_rest_clip",
    "away_at_altitude",
    "is_playoffs",
    "xrapm_net",
    "pbp_epv_pm",
    "age_at_game",
    "min_share_active",
    "cons_min_anchor",
    "usg_share_active",
    "pair_out_min_boost",
)

# Backward-compatible export alias
MIN_FEATS: tuple[str, ...] = MIN_FEATS_CONFIRMED


@dataclass(frozen=True)
class NBAPropConfig:
    fast_hl: float = 3.0       # log-spaced fast role-shift HL (WF-tuned 2024-25: 3 -> 10/18 -> 25 -> 80)
    slow_hl: float = 25.0      # log-spaced slow HL
    career_hl: float = 80.0    # log-spaced career HL
    opt_fast_hl: float = 10.0  # DARKO optimal HL for minutes, FGA, 3PA, USG, AST (fitted 2019-24 -> Val25)
    opt_med_hl: float = 18.0   # DARKO optimal HL for PTS, REB, 3PM, PRA, FTA
    fg2_eff_hl: float = 60.0   # DARKO optimal 2P% shooting efficiency HL (k=75 shots)
    fg3_eff_hl: float = 250.0  # DARKO optimal 3P% shooting efficiency HL (k=300 shots — 25x slower than 3PA!)
    ft_eff_hl: float = 60.0    # DARKO optimal FT% shooting efficiency HL (k=30 shots)
    prior_k_fast: float = 3.0
    prior_k_slow: float = 8.0
    ridge_alpha: float = 150.0
    use_lgbm: bool = True
    lgb_weight: float = 0.35   # 3-family v8 ensemble (Ridge + 0.35 LGBM + 0.35 CatBoost)
    use_catboost: bool = True
    cb_weight: float = 0.35
    pra_sum_weight: float = 0.50


@dataclass
class RidgeHead:
    coef: np.ndarray
    intercept: float
    feat_mu: np.ndarray
    feat_sd: np.ndarray
    resid_sd: float
    lgb_model: Any = None
    lgb_weight: float = 0.0
    cb_model: Any = None
    cb_weight: float = 0.0
    dist_type: str = "normal"  # "normal", "normal_gamma", "nbinom", or "nbinom_het"
    nb_r: float | None = None
    het_sd_coef: np.ndarray | None = None
    het_sd_int: float = 0.0
    het_sd_mu: np.ndarray | None = None
    het_sd_scale: np.ndarray | None = None
    het_sd_mult: float = 1.0
    pl_sd_a: float = 0.0
    pl_sd_b: float = 0.0
    pl_sd_ref_mu: float = DEFAULT_POINTS_PL_SD_REF_MU
    pl_sd_min_mu: float = DEFAULT_POINTS_PL_SD_MIN_MU

    def predict(self, X: np.ndarray) -> np.ndarray:
        Xs = np.nan_to_num((X - self.feat_mu) / self.feat_sd, nan=0.0)
        pred = np.maximum(0.0, self.intercept + Xs @ self.coef)
        if self.lgb_model is not None and self.lgb_weight > 0.0:
            pred = pred + self.lgb_weight * self.lgb_model.predict(X)
        if self.cb_model is not None and self.cb_weight > 0.0:
            pred = pred + self.cb_weight * self.cb_model.predict(X)
        return np.maximum(0.0, pred)

    def power_law_sd_multiplier(self, pred_mu: np.ndarray) -> np.ndarray:
        """Return Power-Law heteroscedastic SD multiplier ``exp(clip(a + b * log(max(min_mu, mu) / ref_mu), -0.35, 0.35))``."""
        mu_arr = np.asarray(pred_mu, dtype=np.float64)
        if self.pl_sd_a == 0.0 and self.pl_sd_b == 0.0:
            return np.ones_like(mu_arr, dtype=np.float64)
        lm = np.log(np.maximum(self.pl_sd_min_mu, mu_arr) / self.pl_sd_ref_mu)
        return np.exp(np.clip(self.pl_sd_a + self.pl_sd_b * lm, -0.35, 0.35))

    def predict_sd(self, pred_mu: np.ndarray, pred_min: np.ndarray, hist_sd: np.ndarray) -> np.ndarray:
        if self.het_sd_coef is None or self.het_sd_mu is None or self.het_sd_scale is None:
            base_sd = np.full_like(pred_mu, self.resid_sd, dtype=np.float64)
        else:
            Xsd = _het_sd_matrix(pred_mu, pred_min, hist_sd)
            Xs = np.nan_to_num((Xsd - self.het_sd_mu) / self.het_sd_scale, nan=0.0)
            raw = np.exp(np.clip(self.het_sd_int + Xs @ self.het_sd_coef, -2.0, 3.5))
            base_sd = np.clip(self.het_sd_mult * raw, 0.45, 22.0)
        if self.pl_sd_a != 0.0 or self.pl_sd_b != 0.0:
            base_sd = np.clip(base_sd * self.power_law_sd_multiplier(pred_mu), 0.45, 24.0)
        return base_sd


@dataclass
class NBAPropModels:
    config: NBAPropConfig
    minutes_head: RidgeHead
    stat_heads: dict[str, RidgeHead]
    mode: str = "confirmed"  # "confirmed" (T-30m) or "pre_lineup" (T-24h)

    def predict_frame(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return DataFrame of point predictions & distributional scales for every row in ``df``."""
        m_cols = MIN_FEATS_CONFIRMED if self.mode == "confirmed" else MIN_FEATS_PRE_LINEUP
        X_min = np.column_stack([
            df[c].to_numpy(dtype=np.float64) if c in df.columns else np.zeros(len(df), dtype=np.float64)
            for c in m_cols
        ])
        pred_min = np.clip(self.minutes_head.predict(X_min), 4.0, 44.0)
        min_sd = self.minutes_head.predict_sd(pred_min, pred_min, df["min_sd_slow"].to_numpy(dtype=np.float64))

        out: dict[str, np.ndarray] = {
            "pred_minutes": pred_min,
            "pred_minutes_sd": min_sd,
        }
        raw_preds: dict[str, np.ndarray] = {}
        for prop in NBA_PROPS:
            X_st = _stat_matrix(df, prop, pred_min, mode=self.mode)
            raw_preds[prop] = self.stat_heads[prop].predict(X_st)

        # Coherent PRA blend (strictly OOS-validated on 2024-2025 WF)
        w_sum = self.config.pra_sum_weight
        comp_sum = raw_preds["points"] + raw_preds["rebounds"] + raw_preds["assists"]
        raw_preds["pra"] = w_sum * comp_sum + (1.0 - w_sum) * raw_preds["pra"]

        for prop in NBA_PROPS:
            mu = raw_preds[prop]
            head = self.stat_heads[prop]
            hsd = df[f"{prop}_hist_sd"].to_numpy(dtype=np.float64)
            out[f"pred_{prop}"] = mu
            out[f"pred_{prop}_sd"] = head.predict_sd(mu, pred_min, hsd)
        return pd.DataFrame(out, index=df.index)


def _het_sd_matrix(pred_mu: np.ndarray, pred_min: np.ndarray, hist_sd: np.ndarray) -> np.ndarray:
    return np.column_stack([
        np.log1p(np.maximum(0.0, pred_mu)),
        np.log1p(np.maximum(1.0, pred_min)),
        np.log(np.maximum(0.4, hist_sd)),
    ])


def _fit_ridge_core(X: np.ndarray, y: np.ndarray, alpha: float) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    mu = np.nanmean(X, axis=0)
    sd = np.maximum(1e-6, np.nanstd(X, axis=0))
    Xs = np.nan_to_num((X - mu) / sd, nan=0.0)
    ym = float(np.mean(y))
    A = Xs.T @ Xs + alpha * np.eye(X.shape[1])
    w = np.linalg.solve(A, Xs.T @ (y - ym))
    return w, ym, mu, sd


def _fit_prop_head(
    X: np.ndarray,
    y: np.ndarray,
    pred_min: np.ndarray,
    hist_sd: np.ndarray,
    *,
    alpha: float,
    use_lgbm: bool,
    lgb_weight: float,
    use_catboost: bool = False,
    cb_weight: float = 0.0,
    dist_type: str,
) -> RidgeHead:
    w, ym, mu, sd = _fit_ridge_core(X, y, alpha=alpha)
    Xs = np.nan_to_num((X - mu) / sd, nan=0.0)
    base_pred = np.maximum(0.0, ym + Xs @ w)

    lgb_model = None
    eff_w = 0.0
    if use_lgbm and lgb_weight > 0.0 and _lgb is not None and len(y) >= 400:
        lgb_model = _lgb.LGBMRegressor(
            n_estimators=220,
            learning_rate=0.035,
            num_leaves=23,
            min_child_samples=80,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=2.0,
            reg_lambda=15.0,
            n_jobs=4,
            random_state=42,
            verbose=-1,
        )
        lgb_model.fit(X, y - base_pred)
        eff_w = float(lgb_weight)

    cb_model = None
    eff_cb_w = 0.0
    if use_catboost and cb_weight > 0.0 and _CatBoostRegressor is not None and len(y) >= 400:
        cb_model = _CatBoostRegressor(
            iterations=350,
            learning_rate=0.04,
            depth=5,
            l2_leaf_reg=10.0,
            random_seed=42,
            thread_count=4,
            verbose=0,
        )
        cb_model.fit(X, y - base_pred)
        eff_cb_w = float(cb_weight)

    # Use Ridge residuals (uninflated by tree in-sample fit) to calibrate variance & NegBin dispersion
    resid = y - base_pred
    rsd = max(0.5, float(np.std(resid)))

    # Fit heteroscedastic scale head on Ridge residuals
    Xsd = _het_sd_matrix(base_pred, pred_min, hist_sd)
    y_log_e = np.log(np.abs(resid) + 0.5)
    w_sd, ym_sd, mu_sd, s_sd = _fit_ridge_core(Xsd, y_log_e, alpha=120.0)
    Xsd_s = np.nan_to_num((Xsd - mu_sd) / s_sd, nan=0.0)
    raw_sd = np.exp(np.clip(ym_sd + Xsd_s @ w_sd, -2.0, 3.5))
    sd_mult = float(np.sqrt(np.mean((resid / np.maximum(0.25, raw_sd)) ** 2)))

    nb_r: float | None = None
    if dist_type in ("nbinom", "nbinom_het"):
        # Fast MLE for NegBin dispersion r on integer counts y given mean base_pred
        y_int = np.round(np.maximum(0.0, y))
        m_clip = np.maximum(0.08, base_pred)
        # Subsample up to 25k rows deterministically for millisecond MLE speed
        if len(y_int) > 25000:
            step = max(1, len(y_int) // 25000)
            y_sub, m_sub = y_int[::step], m_clip[::step]
        else:
            y_sub, m_sub = y_int, m_clip

        def _nb_nll(r_val: float) -> float:
            p_nb = r_val / (r_val + m_sub)
            return -float(np.mean(nbinom.logpmf(y_sub, r_val, p_nb)))

        nb_r = float(minimize_scalar(_nb_nll, bounds=(1.2, 80.0), method="bounded").x)

    return RidgeHead(
        coef=w,
        intercept=ym,
        feat_mu=mu,
        feat_sd=sd,
        resid_sd=rsd,
        lgb_model=lgb_model,
        lgb_weight=eff_w,
        cb_model=cb_model,
        cb_weight=eff_cb_w,
        dist_type=dist_type,
        nb_r=nb_r,
        het_sd_coef=w_sd,
        het_sd_int=ym_sd,
        het_sd_mu=mu_sd,
        het_sd_scale=s_sd,
        het_sd_mult=sd_mult,
    )


def predict_over_prob(
    pred_mu: float,
    pred_sd: float,
    line: float,
    *,
    dist: str = "normal",
    nb_r: float | None = None,
    clip_bounds: tuple[float, float] = (0.01, 0.99),
) -> float:
    """Return P(stat > line) clipped to ``clip_bounds``.

    Supports:
      - ``"normal_gamma"``: 50/50 Heteroscedastic Normal + Gamma mixture (optimal for quasi-continuous
        right-skewed scoring totals: ``points`` and ``pra``).
      - ``"nbinom_het"``: Player-specific heteroscedastic Negative Binomial where dispersion
        ``r_i = clip(mu^2 / max(0.35, sd^2 - mu), 1.2, 80.0)`` adapts to star vs bench variance.
      - ``"nbinom"``: Global-dispersion Negative Binomial using ``nb_r``.
      - ``"normal"``: Heteroscedastic Normal CDF.
    """
    lo_c, hi_c = clip_bounds
    if dist == "normal_gamma":
        m = max(0.05, float(pred_mu))
        sd = max(0.4, float(pred_sd))
        shape = float(np.clip((m / sd) ** 2, 0.25, 200.0))
        scale = (sd * sd) / m
        p_norm = 1.0 - float(norm.cdf((float(line) - m) / sd))
        p_gam = 1.0 - float(_gamma_dist.cdf(max(0.0, float(line)), a=shape, scale=scale))
        return float(np.clip(0.5 * p_norm + 0.5 * p_gam, lo_c, hi_c))
    if dist == "nbinom_het":
        m = max(0.05, float(pred_mu))
        sd = max(0.4, float(pred_sd))
        var_h = max(m + 0.35, sd * sd)
        r = float(np.clip((m * m) / (var_h - m), 1.2, 80.0))
        p_nb = r / (r + m)
        k_int = float(np.floor(float(line)))
        return float(np.clip(nbinom.sf(k_int, r, p_nb), lo_c, hi_c))
    if dist == "nbinom" and nb_r is not None and nb_r > 0.0:
        m = max(0.05, float(pred_mu))
        r = float(nb_r)
        p_nb = r / (r + m)
        k_int = float(np.floor(float(line)))
        return float(np.clip(nbinom.sf(k_int, r, p_nb), lo_c, hi_c))
    sd = max(0.4, float(pred_sd))
    return float(np.clip(1.0 - norm.cdf((float(line) - float(pred_mu)) / sd), lo_c, hi_c))


def predict_over_prob_vec(
    pred_mu: np.ndarray,
    pred_sd: np.ndarray,
    line: np.ndarray,
    *,
    dist: str = "normal",
    nb_r: float | None = None,
    clip_bounds: tuple[float, float] = (0.01, 0.99),
) -> np.ndarray:
    """Vectorized P(stat > line) clipped to ``clip_bounds``."""
    lo_c, hi_c = clip_bounds
    if dist == "normal_gamma":
        m = np.maximum(0.05, pred_mu)
        sd = np.maximum(0.4, pred_sd)
        shape = np.clip((m / sd) ** 2, 0.25, 200.0)
        scale = (sd * sd) / m
        p_norm = 1.0 - norm.cdf((line - m) / sd)
        p_gam = 1.0 - _gamma_dist.cdf(np.maximum(0.0, line), a=shape, scale=scale)
        return np.clip(0.5 * p_norm + 0.5 * p_gam, lo_c, hi_c)
    if dist == "nbinom_het":
        m = np.maximum(0.05, pred_mu)
        sd = np.maximum(0.4, pred_sd)
        var_h = np.maximum(m + 0.35, sd * sd)
        r = np.clip((m * m) / (var_h - m), 1.2, 80.0)
        p_nb = r / (r + m)
        k_int = np.floor(line)
        return np.clip(nbinom.sf(k_int, r, p_nb), lo_c, hi_c)
    if dist == "nbinom" and nb_r is not None and nb_r > 0.0:
        m = np.maximum(0.05, pred_mu)
        r = float(nb_r)
        p_nb = r / (r + m)
        k_int = np.floor(line)
        return np.clip(nbinom.sf(k_int, r, p_nb), lo_c, hi_c)
    sd = np.maximum(0.4, pred_sd)
    return np.clip(1.0 - norm.cdf((line - pred_mu) / sd), lo_c, hi_c)


def build_causal_nba_player_features(
    player_box: pd.DataFrame,
    team_box: pd.DataFrame | None = None,
    schedule: pd.DataFrame | None = None,
    config: NBAPropConfig | None = None,
    *,
    league: str = "nba",
    team_ratings: pd.DataFrame | None = None,
    match_preds: pd.DataFrame | None = None,
    player_xrapm: pd.DataFrame | None = None,
    pbp_epv_ratings: pd.DataFrame | None = None,
    team_xrapm: pd.DataFrame | None = None,
    bio_df: pd.DataFrame | None = None,
    hustle_df: pd.DataFrame | None = None,
    referee_games: pd.DataFrame | None = None,
    pretip_injuries: pd.DataFrame | None = None,
    include_pair_elasticity: bool = True,
) -> pd.DataFrame:
    """Build strictly causal pre-tipoff NBA or WNBA player-game features (game_date < current_game_date)."""
    cfg = config or NBAPropConfig()
    lcfg = get_league_config(league)
    teams_sorted = tuple(sorted(lcfg["teams"]))
    team_idx_map = {t: i for i, t in enumerate(teams_sorted)}
    n_teams = len(teams_sorted)
    alt_teams = lcfg["high_altitude_teams"]
    min_prior = float(lcfg["min_prior"])
    absent_cut = float(lcfg["min_absent_cut"])
    p_ortg = float(lcfg["prior_ortg"])
    p_pace = float(lcfg["prior_pace"])

    pb = clean_player_box(player_box, schedule=schedule, league=league)

    # Team causal opponent-adjusted pace, ORtg/DRtg, and Four Factors
    tr_map: dict[tuple[str, str], tuple[float, ...]] = {}
    if team_ratings is not None and not team_ratings.empty:
        tr = team_ratings
    elif team_box is not None and not team_box.empty:
        tr = build_causal_team_ratings(team_box, schedule=schedule, league=league)
    else:
        tr = pd.DataFrame()

    if not tr.empty:
        for r in tr[
            [
                "game_id", "team", "pace_slow", "pace_fast", "ortg_slow", "drtg_slow",
                "net_slow", "efg_def", "orb_def", "ftr_def", "tov_def",
            ]
        ].itertuples(index=False):
            tr_map[(str(r.game_id), str(r.team))] = (
                float(r.pace_slow), float(r.pace_fast), float(r.ortg_slow), float(r.drtg_slow),
                float(r.net_slow), float(r.efg_def), float(r.orb_def), float(r.ftr_def), float(r.tov_def),
            )

    # Optional strictly-causal match-model game script lookup by (game_id, team)
    mp_map: dict[tuple[str, str], tuple[float, float, float, float]] = {}
    if match_preds is not None and not match_preds.empty:
        for r in match_preds[["game_id", "home_team", "away_team", "pred_total", "pred_margin"]].itertuples(index=False):
            pt = float(r.pred_total)
            pm = float(r.pred_margin)
            hp = 0.5 * (pt + pm)
            ap = 0.5 * (pt - pm)
            mp_map[(str(r.game_id), str(r.home_team))] = (hp, ap, pt, pm)
            mp_map[(str(r.game_id), str(r.away_team))] = (ap, hp, pt, -pm)

    uniq_aids, aid_idx = np.unique(pb["athlete_id"].to_numpy(), return_inverse=True)
    n_pl = len(uniq_aids)
    pos_arr = pb["pos_bucket"].map(POS_IDX).to_numpy(dtype=np.int32)
    tm_arr = pb["team"].map(team_idx_map).to_numpy(dtype=np.int32)
    opp_arr = pb["opponent"].map(team_idx_map).to_numpy(dtype=np.int32)

    gdates = pb["gdate"].to_numpy()
    gdays = gdates.astype("datetime64[D]").astype(np.int64)
    gids = pb["game_id"].to_numpy()
    seasons = pb["season"].to_numpy(dtype=np.int32)
    teams_str = pb["team"].to_numpy()
    opps_str = pb["opponent"].to_numpy()
    aids_str = pb["athlete_id"].to_numpy()
    pnames = pb["athlete_display_name"].astype(str).to_numpy()

    dnps = pb["dnp"].to_numpy(dtype=bool)
    inj_dnps = pb["is_injury_dnp"].to_numpy(dtype=bool)
    is_starter = pb["is_starter"].to_numpy(dtype=np.float64)
    is_home = pb["is_home"].to_numpy(dtype=np.float64)
    is_po = pb["is_playoffs"].to_numpy(dtype=np.float64)
    is_pi = pb["is_play_in"].to_numpy(dtype=np.float64)
    mins_raw = pb["minutes"].to_numpy(dtype=np.float64)
    mins_48 = pb["minutes_48"].to_numpy(dtype=np.float64)

    pts = pb["points"].to_numpy(dtype=np.float64)
    reb = pb["rebounds"].to_numpy(dtype=np.float64)
    oreb = pb["offensive_rebounds"].to_numpy(dtype=np.float64)
    dreb = pb["defensive_rebounds"].to_numpy(dtype=np.float64)
    ast = pb["assists"].to_numpy(dtype=np.float64)
    fg3m = pb["fg3m"].to_numpy(dtype=np.float64)
    fg3a = pb["fg3a"].to_numpy(dtype=np.float64)
    fg2m = pb["fg2m"].to_numpy(dtype=np.float64)
    fg2a = pb["fg2a"].to_numpy(dtype=np.float64)
    fga = pb["field_goals_attempted"].to_numpy(dtype=np.float64)
    ftm = pb["free_throws_made"].to_numpy(dtype=np.float64)
    fta = pb["free_throws_attempted"].to_numpy(dtype=np.float64)
    usg = pb["usg_proxy"].to_numpy(dtype=np.float64)
    fouls = pb["fouls"].to_numpy(dtype=np.float64)
    pra = pb["pra"].to_numpy(dtype=np.float64)

    df = 0.5 ** (1.0 / cfg.fast_hl)
    ds = 0.5 ** (1.0 / cfg.slow_hl)
    dc = 0.5 ** (1.0 / cfg.career_hl)
    d_opt_f = 0.5 ** (1.0 / cfg.opt_fast_hl)
    d_opt_m = 0.5 ** (1.0 / cfg.opt_med_hl)
    d_fg2 = 0.5 ** (1.0 / cfg.fg2_eff_hl)
    d_fg3 = 0.5 ** (1.0 / cfg.fg3_eff_hl)
    d_ft = 0.5 ** (1.0 / cfg.ft_eff_hl)
    d_opp = 0.5 ** (1.0 / 15.0)
    kf = cfg.prior_k_fast
    ks = cfg.prior_k_slow

    n_games = np.zeros(n_pl, dtype=np.int32)
    last_played_day = np.full(n_pl, -1, dtype=np.int64)
    last_pos = np.full(n_pl, 1, dtype=np.int32)

    min_f_n = np.zeros(n_pl); min_f_d = np.zeros(n_pl)
    min_o_n = np.zeros(n_pl); min_o_d = np.zeros(n_pl)
    min_s_n = np.zeros(n_pl); min_s_d = np.zeros(n_pl); min_sq_s_n = np.zeros(n_pl)
    min_c_n = np.zeros(n_pl); min_c_d = np.zeros(n_pl)
    st_f_n = np.zeros(n_pl); st_f_d = np.zeros(n_pl)
    st_s_n = np.zeros(n_pl); st_s_d = np.zeros(n_pl)

    wmin_f = np.zeros(n_pl); wmin_s = np.zeros(n_pl); wmin_c = np.zeros(n_pl)
    wmin_of = np.zeros(n_pl); wmin_om = np.zeros(n_pl)
    stat_f = np.zeros((n_pl, 5)); stat_s = np.zeros((n_pl, 5)); stat_c = np.zeros((n_pl, 5))
    stat_o = np.zeros((n_pl, 5))  # per-stat DARKO optimal HL (ast=10g, pts/reb/3pm/pra=18g)
    stat_raw_s = np.zeros((n_pl, 5)); stat_raw_sq_s = np.zeros((n_pl, 5))
    vol_f = np.zeros((n_pl, 8)); vol_s = np.zeros((n_pl, 8)); vol_o = np.zeros((n_pl, 5)); vol_c = np.zeros((n_pl, 5))
    fg2_m_e = np.zeros(n_pl); fg2_a_e = np.zeros(n_pl)
    fg3_m_e = np.zeros(n_pl); fg3_a_e = np.zeros(n_pl)
    ft_m_e = np.zeros(n_pl); ft_a_e = np.zeros(n_pl)

    opp_pos_stat = np.zeros((n_teams, 3, 5), dtype=np.float64)
    opp_pos_min = np.zeros((n_teams, 3), dtype=np.float64)
    opp_tot_stat = np.zeros((n_teams, 5), dtype=np.float64)
    opp_tot_den = np.zeros(n_teams, dtype=np.float64)

    tm_dates: list[list[int]] = [[] for _ in range(n_teams)]
    tm_recent_roster: list[list[set[int]]] = [[] for _ in range(n_teams)]

    prop_priors_pm = np.array(lcfg["prop_priors_pm"], dtype=np.float64)
    opp_tot_priors = np.array(lcfg["opp_tot_priors"], dtype=np.float64)
    pos_priors_pm = np.array([
        [0.46, 0.13, 0.15, 0.07, 0.74],
        [0.43, 0.19, 0.08, 0.05, 0.70],
        [0.43, 0.28, 0.07, 0.02, 0.78],
    ])

    n_act = int((~dnps).sum())
    # Pre-allocated flat arrays (zero inner-loop string formatting!)
    out_gid = np.empty(n_act, dtype=object)
    out_szn = np.empty(n_act, dtype=np.int32)
    out_gdate = np.empty(n_act, dtype="datetime64[ns]")
    out_aid = np.empty(n_act, dtype=object)
    out_pname = np.empty(n_act, dtype=object)
    out_team = np.empty(n_act, dtype=object)
    out_opp = np.empty(n_act, dtype=object)
    out_pos = np.empty(n_act, dtype=np.int32)
    out_nprev = np.empty(n_act, dtype=np.int32)

    # Scalar float features stored in a single 2D matrix for ultra-fast writes
    SCALAR_NAMES: tuple[str, ...] = (
        "is_starter", "starter_rate_fast", "starter_rate_slow",
        "min_ewma_fast", "min_ewma_opt", "min_ewma_slow", "min_ewma_career", "min_sd_slow",
        "days_since_player_last", "returning_from_absence",
        "usg_pm_fast", "usg_pm_opt", "usg_pm_slow",
        "fga_pm_fast", "fga_pm_opt", "fga_pm_slow", "fg3a_pm_fast", "fg3a_pm_opt", "fg3a_pm_slow", "fta_pm_fast", "fta_pm_slow",
        "oreb_pm_slow", "dreb_pm_slow", "foul_pm_slow",
        "fg2_pct_shrunk", "fg3_pct_shrunk", "ft_pct_shrunk",
        "phys_pts_pm_fast", "phys_pts_pm_opt", "phys_pts_pm_slow", "phys_fg3m_pm_fast", "phys_fg3m_pm_opt", "phys_fg3m_pm_slow", "pts_luck_resid",
        "missing_team_min", "missing_team_usg",
        "missing_same_pos_min", "missing_same_pos_usg", "missing_same_pos_reb",
        "missing_same_pos_ast", "missing_same_pos_fg3a", "missing_same_pos_starters", "missing_other_pos_min",
        "expected_pace_slow", "expected_pace_fast",
        "team_ortg_slow", "opp_drtg_slow", "opp_efg_def", "opp_orb_def", "opp_ftr_def", "opp_tov_def",
        "pred_team_pts", "pred_opp_pts", "pred_total", "pred_margin_signed", "pred_abs_margin",
        "is_home", "is_playoffs", "is_play_in", "is_b2b", "is_3in4", "days_rest_clip",
        "away_at_altitude", "is_b2b_altitude",
        "minutes", "points", "rebounds", "assists", "fg3m", "pra",
    )
    S_mat = np.empty((n_act, len(SCALAR_NAMES)), dtype=np.float64)
    # 5-prop 2D output matrices (zero per-row f-string dict lookups!)
    P_rf = np.empty((n_act, 5), dtype=np.float64)
    P_ro = np.empty((n_act, 5), dtype=np.float64)
    P_rs = np.empty((n_act, 5), dtype=np.float64)
    P_rc = np.empty((n_act, 5), dtype=np.float64)
    P_raws = np.empty((n_act, 5), dtype=np.float64)
    P_hsd = np.empty((n_act, 5), dtype=np.float64)
    P_oa = np.empty((n_act, 5), dtype=np.float64)
    P_opa = np.empty((n_act, 5), dtype=np.float64)

    change_idx = np.flatnonzero(np.concatenate(([True], gdays[1:] != gdays[:-1], [True])))
    cursor = 0
    kf_m, ks_m, kc_m = 75.0, 220.0, 500.0
    sc_events = extract_schedule_day_events(schedule, league=league)
    sc_ptr = 0
    n_sc = len(sc_events)

    for b_i in range(len(change_idx) - 1):
        lo, hi = int(change_idx[b_i]), int(change_idx[b_i + 1])
        day_int = int(gdays[lo])

        # Incorporate any strictly prior (< day_int) scheduled games whose boxscores have not yet synced
        while sc_ptr < n_sc and sc_events[sc_ptr][0] < day_int:
            sc_day, sc_ht, sc_at, _sc_neut, _sc_city = sc_events[sc_ptr]
            sc_ptr += 1
            for sc_tm in (sc_ht, sc_at):
                ti_sc = team_idx_map.get(sc_tm)
                if ti_sc is not None and ((not tm_dates[ti_sc]) or tm_dates[ti_sc][-1] < sc_day):
                    tm_dates[ti_sc].append(sc_day)

        active_by_gt: dict[tuple[str, int], set[int]] = defaultdict(set)
        inj_by_gt: dict[tuple[str, int], set[int]] = defaultdict(set)
        for idx in range(lo, hi):
            gt = (gids[idx], int(tm_arr[idx]))
            p_i = int(aid_idx[idx])
            if dnps[idx]:
                if inj_dnps[idx]:
                    inj_by_gt[gt].add(p_i)
            else:
                active_by_gt[gt].add(p_i)

        miss_pos_by_gt: dict[tuple[str, int], np.ndarray] = {}
        for gt, act_set in active_by_gt.items():
            _, ti = gt
            recent_pool: set[int] = set()
            for rs in tm_recent_roster[ti][-6:]:
                recent_pool |= rs
            absent = (recent_pool | inj_by_gt[gt]) - act_set
            arr = np.zeros((3, 6), dtype=np.float64)
            for p_i in absent:
                if min_f_d[p_i] <= 0.0:
                    continue
                em = min_f_n[p_i] / (min_f_d[p_i] + 0.5)
                if em < absent_cut:
                    continue
                pb_i = int(last_pos[p_i])
                wf = max(1.0, wmin_f[p_i])
                eu = (vol_f[p_i, 6] / wf) * em if wmin_f[p_i] > 0.0 else 0.0
                er = (stat_f[p_i, 1] / wf) * em if wmin_f[p_i] > 0.0 else 0.0
                ea = (stat_f[p_i, 2] / wf) * em if wmin_f[p_i] > 0.0 else 0.0
                e3 = (vol_f[p_i, 2] / wf) * em if wmin_f[p_i] > 0.0 else 0.0
                est = 1.0 if (st_f_d[p_i] > 0.0 and (st_f_n[p_i] / st_f_d[p_i]) >= 0.55) else 0.0
                arr[pb_i, 0] += em
                arr[pb_i, 1] += eu
                arr[pb_i, 2] += er
                arr[pb_i, 3] += ea
                arr[pb_i, 4] += e3
                arr[pb_i, 5] += est
            miss_pos_by_gt[gt] = arr

        for idx in range(lo, hi):
            if dnps[idx]:
                continue
            p_i = int(aid_idx[idx])
            ti = int(tm_arr[idx])
            oi = int(opp_arr[idx])
            pb_i = int(pos_arr[idx])
            gid = gids[idx]
            ta_s = teams_str[idx]
            oa_s = opps_str[idx]

            pds = tm_dates[ti]
            if pds:
                d_rest = day_int - pds[-1]
                b2b = 1.0 if d_rest == 1 else 0.0
                g34 = 1.0 if sum(1 for d in pds[-5:] if 1 <= (day_int - d) <= 3) >= 2 else 0.0
            else:
                d_rest, b2b, g34 = 3, 0.0, 0.0

            away_alt = 1.0 if (is_home[idx] < 0.5 and oa_s in alt_teams) else 0.0

            # Hierarchical Empirical Bayes shrinkage (career -> prior, slow -> career, fast -> slow, opt -> career)
            # Eliminates permanent downward shrinkage bias on 30+ min stars while smoothing rookies!
            mc = (min_c_n[p_i] + 6.0 * min_prior) / (min_c_d[p_i] + 6.0)
            mo_m = (min_o_n[p_i] + 2.0 * mc) / (min_o_d[p_i] + 2.0)
            ms = (min_s_n[p_i] + ks * mc) / (min_s_d[p_i] + ks)
            mf = (min_f_n[p_i] + kf * ms) / (min_f_d[p_i] + kf)
            if min_s_d[p_i] > 1.5:
                m_mean = min_s_n[p_i] / min_s_d[p_i]
                msd = float(np.sqrt(max(4.0, (min_sq_s_n[p_i] / min_s_d[p_i]) - m_mean * m_mean)))
            else:
                msd = 6.5

            sts = (st_s_n[p_i] + 4.0 * 0.30) / (st_s_d[p_i] + 4.0)
            stf = (st_f_n[p_i] + 2.5 * sts) / (st_f_d[p_i] + 2.5)
            lp = last_played_day[p_i]
            dsl = float(min(30, max(1, day_int - lp))) if lp >= 0 else 4.0
            ret_abs = 1.0 if (lp >= 0 and 10 <= (day_int - lp) <= 90) else 0.0

            wf, ws, wc = wmin_f[p_i], wmin_s[p_i], wmin_c[p_i]
            wof, wom = wmin_of[p_i], wmin_om[p_i]
            kv_s = 120.0
            fga_s = (vol_s[p_i, 0] + kv_s * 0.36) / (ws + kv_s)
            fga_f = (vol_f[p_i, 0] + kf_m * fga_s) / (wf + kf_m)
            fg2a_s = (vol_s[p_i, 1] + kv_s * 0.22) / (ws + kv_s)
            fg2a_f = (vol_f[p_i, 1] + kf_m * fg2a_s) / (wf + kf_m)
            fg3a_s = (vol_s[p_i, 2] + kv_s * 0.14) / (ws + kv_s)
            fg3a_f = (vol_f[p_i, 2] + kf_m * fg3a_s) / (wf + kf_m)
            fta_s = (vol_s[p_i, 3] + kv_s * 0.09) / (ws + kv_s)
            fta_f = (vol_f[p_i, 3] + kf_m * fta_s) / (wf + kf_m)
            oreb_s = (vol_s[p_i, 4] + kv_s * 0.045) / (ws + kv_s)
            dreb_s = (vol_s[p_i, 5] + kv_s * 0.135) / (ws + kv_s)
            usg_s = (vol_s[p_i, 6] + kv_s * 0.44) / (ws + kv_s)
            usg_f = (vol_f[p_i, 6] + kf_m * usg_s) / (wf + kf_m)
            foul_s = (vol_s[p_i, 7] + kv_s * 0.085) / (ws + kv_s)

            # DARKO optimal-HL volume features (fga, fg2a, fg3a, usg at 10g; fta at 18g, shrunk k=40m -> career)
            fga_c = (vol_c[p_i, 0] + 180.0 * 0.36) / (wc + 180.0)
            fg2a_c = (vol_c[p_i, 1] + 180.0 * 0.22) / (wc + 180.0)
            fg3a_c = (vol_c[p_i, 2] + 180.0 * 0.14) / (wc + 180.0)
            fta_c = (vol_c[p_i, 3] + 180.0 * 0.09) / (wc + 180.0)
            usg_c = (vol_c[p_i, 4] + 180.0 * 0.44) / (wc + 180.0)
            fga_o = (vol_o[p_i, 0] + 40.0 * fga_c) / (wof + 40.0)
            fg2a_o = (vol_o[p_i, 1] + 40.0 * fg2a_c) / (wof + 40.0)
            fg3a_o = (vol_o[p_i, 2] + 40.0 * fg3a_c) / (wof + 40.0)
            fta_o = (vol_o[p_i, 3] + 40.0 * fta_c) / (wom + 40.0)
            usg_o = (vol_o[p_i, 4] + 40.0 * usg_c) / (wof + 40.0)

            # DARKO per-stat optimal shooting efficiency decay & shrinkage (2P k=75/60g, 3P k=300/250g, FT k=30/60g)
            fg2_p = (fg2_m_e[p_i] + 75.0 * 0.545) / (fg2_a_e[p_i] + 75.0)
            fg3_p = (fg3_m_e[p_i] + 300.0 * 0.363) / (fg3_a_e[p_i] + 300.0)
            ft_p = (ft_m_e[p_i] + 30.0 * float(lcfg["prior_ft"])) / (ft_a_e[p_i] + 30.0)

            phys_pts_f = 2.0 * fg2a_f * fg2_p + 3.0 * fg3a_f * fg3_p + fta_f * ft_p
            phys_pts_o = 2.0 * fg2a_o * fg2_p + 3.0 * fg3a_o * fg3_p + fta_o * ft_p
            phys_pts_s = 2.0 * fg2a_s * fg2_p + 3.0 * fg3a_s * fg3_p + fta_s * ft_p
            phys_fg3_f = fg3a_f * fg3_p
            phys_fg3_o = fg3a_o * fg3_p
            phys_fg3_s = fg3a_s * fg3_p

            marr = miss_pos_by_gt[(gid, ti)]
            m_tot_min = min(120.0, float(marr[:, 0].sum()))
            m_tot_usg = min(60.0, float(marr[:, 1].sum()))
            m_sp_min = min(90.0, float(marr[pb_i, 0]))
            m_sp_usg = min(45.0, float(marr[pb_i, 1]))
            m_sp_reb = min(25.0, float(marr[pb_i, 2]))
            m_sp_ast = min(18.0, float(marr[pb_i, 3]))
            m_sp_fg3a = min(18.0, float(marr[pb_i, 4]))
            m_sp_st = min(3.0, float(marr[pb_i, 5]))
            m_op_min = max(0.0, m_tot_min - m_sp_min)

            tm_r = tr_map.get((gid, ta_s), (p_pace, p_pace, p_ortg, p_ortg, 0.0, 0.0, 0.0, 0.0, 0.0))
            op_r = tr_map.get((gid, oa_s), (p_pace, p_pace, p_ortg, p_ortg, 0.0, 0.0, 0.0, 0.0, 0.0))
            ep_s = 0.5 * (tm_r[0] + op_r[0])
            ep_f = 0.5 * (tm_r[1] + op_r[1])

            if (gid, ta_s) in mp_map:
                pt_pts, po_pts, ptot, pm_s = mp_map[(gid, ta_s)]
            else:
                pt_pts = ep_s * (tm_r[2] + op_r[3] - p_ortg) / 100.0 + (1.3 if is_home[idx] > 0.5 else -1.3)
                po_pts = ep_s * (op_r[2] + tm_r[3] - p_ortg) / 100.0 + (-1.3 if is_home[idx] > 0.5 else 1.3)
                ptot = pt_pts + po_pts
                pm_s = pt_pts - po_pts

            # Vectorized 5-prop rates for player p_i (Hierarchical EB shrinkage: career -> prior, slow/opt -> career, fast -> slow)
            rc_v = (stat_c[p_i] + 180.0 * prop_priors_pm) / (wc + 180.0)
            w_opt_v = np.array([wom, wom, wof, wom, wom], dtype=np.float64)
            ro_v = (stat_o[p_i] + 40.0 * rc_v) / (w_opt_v + 40.0)
            rs_v = (stat_s[p_i] + ks_m * rc_v) / (ws + ks_m)
            rf_v = (stat_f[p_i] + kf_m * rs_v) / (wf + kf_m)
            raw_s_v = (stat_raw_s[p_i] + 3.0 * rc_v * mc) / (min_s_d[p_i] + 3.0)
            if min_s_d[p_i] > 1.5:
                rm_v = stat_raw_s[p_i] / min_s_d[p_i]
                hsd_v = np.sqrt(np.maximum(0.5, (stat_raw_sq_s[p_i] / min_s_d[p_i]) - rm_v * rm_v))
            else:
                hsd_v = np.array([5.5, 2.5, 1.8, 1.2, 7.0])
            oa_v = (opp_tot_stat[oi] + 6.0 * opp_tot_priors) / (opp_tot_den[oi] + 6.0)
            opa_v = (opp_pos_stat[oi, pb_i] + 600.0 * pos_priors_pm[pb_i]) / (opp_pos_min[oi, pb_i] + 600.0)

            c = cursor
            out_gid[c] = gid
            out_szn[c] = seasons[idx]
            out_gdate[c] = gdates[idx]
            out_aid[c] = aids_str[idx]
            out_pname[c] = pnames[idx]
            out_team[c] = ta_s
            out_opp[c] = oa_s
            out_pos[c] = pb_i
            out_nprev[c] = n_games[p_i]

            S_mat[c] = (
                is_starter[idx], stf, sts,
                mf, mo_m, ms, mc, msd,
                dsl, ret_abs,
                usg_f, usg_o, usg_s,
                fga_f, fga_o, fga_s, fg3a_f, fg3a_o, fg3a_s, fta_f, fta_s,
                oreb_s, dreb_s, foul_s,
                fg2_p, fg3_p, ft_p,
                phys_pts_f, phys_pts_o, phys_pts_s, phys_fg3_f, phys_fg3_o, phys_fg3_s, float(rf_v[0]) - phys_pts_f,
                m_tot_min, m_tot_usg,
                m_sp_min, m_sp_usg, m_sp_reb, m_sp_ast, m_sp_fg3a, m_sp_st, m_op_min,
                ep_s, ep_f,
                tm_r[2], op_r[3], op_r[5], op_r[6], op_r[7], op_r[8],
                pt_pts, po_pts, ptot, pm_s, abs(pm_s),
                is_home[idx], is_po[idx], is_pi[idx], b2b, g34, float(min(5, max(1, d_rest))),
                away_alt, b2b * away_alt,
                mins_raw[idx], pts[idx], reb[idx], ast[idx], fg3m[idx], pra[idx],
            )
            P_rf[c] = rf_v
            P_ro[c] = ro_v
            P_rs[c] = rs_v
            P_rc[c] = rc_v
            P_raws[c] = raw_s_v
            P_hsd[c] = hsd_v
            P_oa[c] = oa_v
            P_opa[c] = opa_v
            cursor += 1

        # Strictly post-game state updates ONLY AFTER gdate completes
        opp_g_tot: dict[tuple[str, int], np.ndarray] = {}
        opp_g_pos_stat: dict[tuple[str, int, int], np.ndarray] = {}
        opp_g_pos_min: dict[tuple[str, int, int], float] = defaultdict(float)
        seen_teams: set[int] = set()

        for idx in range(lo, hi):
            if dnps[idx]:
                continue
            p_i = int(aid_idx[idx])
            ti = int(tm_arr[idx])
            oi = int(opp_arr[idx])
            pb_i = int(pos_arr[idx])
            m = mins_raw[idx]
            m48 = mins_48[idx]

            n_games[p_i] += 1
            last_played_day[p_i] = day_int
            last_pos[p_i] = pb_i

            min_f_n[p_i] = df * min_f_n[p_i] + m48
            min_f_d[p_i] = df * min_f_d[p_i] + 1.0
            min_o_n[p_i] = d_opt_f * min_o_n[p_i] + m48
            min_o_d[p_i] = d_opt_f * min_o_d[p_i] + 1.0
            min_s_n[p_i] = ds * min_s_n[p_i] + m48
            min_s_d[p_i] = ds * min_s_d[p_i] + 1.0
            min_sq_s_n[p_i] = ds * min_sq_s_n[p_i] + m48 * m48
            min_c_n[p_i] = dc * min_c_n[p_i] + m48
            min_c_d[p_i] = dc * min_c_d[p_i] + 1.0

            st_f_n[p_i] = df * st_f_n[p_i] + is_starter[idx]
            st_f_d[p_i] = df * st_f_d[p_i] + 1.0
            st_s_n[p_i] = ds * st_s_n[p_i] + is_starter[idx]
            st_s_d[p_i] = ds * st_s_d[p_i] + 1.0

            wmin_f[p_i] = df * wmin_f[p_i] + m
            wmin_s[p_i] = ds * wmin_s[p_i] + m
            wmin_c[p_i] = dc * wmin_c[p_i] + m
            wmin_of[p_i] = d_opt_f * wmin_of[p_i] + m
            wmin_om[p_i] = d_opt_m * wmin_om[p_i] + m

            svals = np.array([pts[idx], reb[idx], ast[idx], fg3m[idx], pra[idx]], dtype=np.float64)
            stat_f[p_i] = df * stat_f[p_i] + svals
            stat_s[p_i] = ds * stat_s[p_i] + svals
            stat_c[p_i] = dc * stat_c[p_i] + svals
            d_s_opt = np.array([d_opt_m, d_opt_m, d_opt_f, d_opt_m, d_opt_m], dtype=np.float64)
            stat_o[p_i] = d_s_opt * stat_o[p_i] + svals
            stat_raw_s[p_i] = ds * stat_raw_s[p_i] + svals
            stat_raw_sq_s[p_i] = ds * stat_raw_sq_s[p_i] + svals * svals

            vvals = np.array([fga[idx], fg2a[idx], fg3a[idx], fta[idx], oreb[idx], dreb[idx], usg[idx], fouls[idx]], dtype=np.float64)
            vol_f[p_i] = df * vol_f[p_i] + vvals
            vol_s[p_i] = ds * vol_s[p_i] + vvals
            vo_vals = np.array([fga[idx], fg2a[idx], fg3a[idx], fta[idx], usg[idx]], dtype=np.float64)
            d_v_opt = np.array([d_opt_f, d_opt_f, d_opt_f, d_opt_m, d_opt_f], dtype=np.float64)
            vol_o[p_i] = d_v_opt * vol_o[p_i] + vo_vals
            vol_c[p_i] = dc * vol_c[p_i] + vo_vals

            fg2_m_e[p_i] = d_fg2 * fg2_m_e[p_i] + fg2m[idx]
            fg2_a_e[p_i] = d_fg2 * fg2_a_e[p_i] + fg2a[idx]
            fg3_m_e[p_i] = d_fg3 * fg3_m_e[p_i] + fg3m[idx]
            fg3_a_e[p_i] = d_fg3 * fg3_a_e[p_i] + fg3a[idx]
            ft_m_e[p_i] = d_ft * ft_m_e[p_i] + ftm[idx]
            ft_a_e[p_i] = d_ft * ft_a_e[p_i] + fta[idx]

            gk = (gids[idx], oi)
            if gk not in opp_g_tot:
                opp_g_tot[gk] = svals.copy()
            else:
                opp_g_tot[gk] += svals

            gpk = (gids[idx], oi, pb_i)
            if gpk not in opp_g_pos_stat:
                opp_g_pos_stat[gpk] = svals.copy()
            else:
                opp_g_pos_stat[gpk] += svals
            opp_g_pos_min[gpk] += m
            seen_teams.add(ti)

        for (_, ti), act_set in active_by_gt.items():
            tm_recent_roster[ti].append(act_set)
        for ti in seen_teams:
            tm_dates[ti].append(day_int)
        for (_, oi), sv in opp_g_tot.items():
            opp_tot_stat[oi] = d_opp * opp_tot_stat[oi] + sv
            opp_tot_den[oi] = d_opp * opp_tot_den[oi] + 1.0
        for (_, oi, pb_i), sv in opp_g_pos_stat.items():
            opp_pos_stat[oi, pb_i] = d_opp * opp_pos_stat[oi, pb_i] + sv
            opp_pos_min[oi, pb_i] = d_opp * opp_pos_min[oi, pb_i] + opp_g_pos_min[(_, oi, pb_i)]

    data: dict[str, Any] = {
        "game_id": out_gid,
        "season": out_szn,
        "gdate": out_gdate,
        "athlete_id": out_aid,
        "player_name": out_pname,
        "team": out_team,
        "opponent": out_opp,
        "pos_bucket": out_pos,
        "n_prev_games": out_nprev,
    }
    for j, col in enumerate(SCALAR_NAMES):
        data[col] = S_mat[:, j]
    for s_i, sp in enumerate(NBA_PROPS):
        data[f"{sp}_rate_fast"] = P_rf[:, s_i]
        data[f"{sp}_rate_opt"] = P_ro[:, s_i]
        data[f"{sp}_rate_slow"] = P_rs[:, s_i]
        data[f"{sp}_rate_career"] = P_rc[:, s_i]
        data[f"{sp}_raw_slow"] = P_raws[:, s_i]
        data[f"{sp}_hist_sd"] = P_hsd[:, s_i]
        data[f"{sp}_opp_allow"] = P_oa[:, s_i]
        data[f"{sp}_opp_pos_allow"] = P_opa[:, s_i]

    # Backward-compatible aliases & explicit interaction terms
    df_out = pd.DataFrame(data)
    df_out["starter_rate_ewma"] = df_out["starter_rate_fast"]
    df_out["usg_ewma"] = df_out["usg_pm_fast"]
    df_out["expected_pace"] = df_out["expected_pace_slow"]
    df_out["opp_drtg_ewma"] = df_out["opp_drtg_slow"]
    df_out["st_x_blowout"] = df_out["is_starter"] * df_out["pred_abs_margin"]
    df_out["st_x_playoffs"] = df_out["is_starter"] * df_out["is_playoffs"]
    df_out["st_x_miss_sp_min"] = (1.0 - df_out["is_starter"]) * df_out["missing_same_pos_min"]
    df_out["pl_x_blowout"] = df_out["starter_rate_fast"] * df_out["pred_abs_margin"]
    df_out["pl_x_playoffs"] = df_out["starter_rate_fast"] * df_out["is_playoffs"]
    df_out["pl_x_miss_sp_min"] = (1.0 - df_out["starter_rate_fast"]) * df_out["missing_same_pos_min"]

    # Optional strictly causal PBP EPV & Bayesian xRAPM player + opponent defense features
    if pbp_epv_ratings is not None and not pbp_epv_ratings.empty:
        ecols = ["game_id", "athlete_id", "pbp_shoot_oe_pm", "pbp_create_pm", "pbp_play_pm", "pbp_reb_pm", "pbp_epv_pm"]
        df_out = df_out.merge(pbp_epv_ratings[[c for c in ecols if c in pbp_epv_ratings.columns]], on=["game_id", "athlete_id"], how="left")
    if player_xrapm is not None and not player_xrapm.empty:
        xcols = ["game_id", "athlete_id", "xrapm_off", "xrapm_def", "xrapm_net"]
        df_out = df_out.merge(player_xrapm[[c for c in xcols if c in player_xrapm.columns]], on=["game_id", "athlete_id"], how="left")
    if team_xrapm is not None and not team_xrapm.empty and "active_xrapm_def" in team_xrapm.columns:
        opp_xr = team_xrapm[["game_id", "team", "active_xrapm_def"]].rename(
            columns={"team": "opponent", "active_xrapm_def": "opp_active_xrapm_def"}
        )
        df_out = df_out.merge(opp_xr, on=["game_id", "opponent"], how="left")

    for c in (
        "pbp_shoot_oe_pm", "pbp_create_pm", "pbp_play_pm", "pbp_reb_pm", "pbp_epv_pm",
        "xrapm_off", "xrapm_def", "xrapm_net", "opp_active_xrapm_def",
    ):
        df_out[c] = df_out[c].fillna(0.0) if c in df_out.columns else 0.0

    # Optional strictly causal Bio (age_at_game, height_in) & Hustle (boxout, opp_hustle_def)
    if bio_df is not None and not bio_df.empty:
        from .bio_aging import attach_causal_bio_features
        df_out = attach_causal_bio_features(df_out, bio_df, league=league)
    else:
        df_out["age_at_game"] = 25.5
        df_out["height_in"] = 79.0 if str(league).lower() == "nba" else 72.0

    rot_cut = float(lcfg["min_rotation_cut"])
    reg_min = float(lcfg["reg_minutes"])
    max_pred_m = float(lcfg["max_pred_min"])

    if hustle_df is not None and not hustle_df.empty:
        hcols = [c for c in ("game_id", "athlete_id", "hustle_def_pm", "hustle_screen_pm", "hustle_boxout_pm") if c in hustle_df.columns]
        df_out = df_out.merge(hustle_df[hcols], on=["game_id", "athlete_id"], how="left")
        for c in ("hustle_def_pm", "hustle_screen_pm", "hustle_boxout_pm"):
            df_out[c] = df_out[c].fillna(0.0) if c in df_out.columns else 0.0
        rot_m_h = df_out["min_ewma_slow"] >= rot_cut
        tm_hdef = (
            df_out[rot_m_h]
            .groupby(["game_id", "team"])["hustle_def_pm"]
            .mean()
            .reset_index()
            .rename(columns={"team": "opponent", "hustle_def_pm": "opp_hustle_def"})
        )
        df_out = df_out.merge(tm_hdef, on=["game_id", "opponent"], how="left")
        df_out["opp_hustle_def"] = df_out["opp_hustle_def"].fillna(0.0)
    else:
        df_out["hustle_def_pm"] = 0.0
        df_out["hustle_screen_pm"] = 0.0
        df_out["hustle_boxout_pm"] = 0.0
        df_out["opp_hustle_def"] = 0.0

    # Strictly causal (< gdate) official referee crew FTA tendency (0.0 when unavailable/WNBA)
    if referee_games is not None and not referee_games.empty and "ref_fta_oe" in referee_games.columns:
        rg_sub = (
            referee_games[["game_id", "ref_fta_oe"]]
            .assign(game_id=lambda d: d["game_id"].astype(str))
            .drop_duplicates(subset=["game_id"], keep="last")
        )
        df_out = df_out.merge(rg_sub, on="game_id", how="left")
        df_out["ref_fta_oe"] = pd.to_numeric(df_out["ref_fta_oe"], errors="coerce").fillna(0.0)
    else:
        df_out["ref_fta_oe"] = 0.0

    # Strictly causal (< gdate) player-pair teammate-out elasticity (v9.0: WF 2024-25 win overall & INJ>=25)
    pair_cols = ("pair_out_min_boost", "pair_out_pts_boost", "pair_out_ast_boost", "pair_out_reb_boost")
    if include_pair_elasticity:
        from .synergy import build_causal_teammate_out_elasticity
        p_el = build_causal_teammate_out_elasticity(player_box, schedule=schedule, league=league)
        if not p_el.empty:
            df_out = df_out.merge(p_el[["game_id", "athlete_id", *pair_cols]], on=["game_id", "athlete_id"], how="left")
    for c in pair_cols:
        df_out[c] = pd.to_numeric(df_out[c], errors="coerce").fillna(0.0) if c in df_out.columns else 0.0

    # Strictly causal (< gdate) trailing 90-day league centering on opp_active_xrapm_def & opp_hustle_def:
    # eliminates multi-season +0.88 SD / -0.83 SD era drift down to 0.01 SD while cutting points/PRA bias ~25%!
    for _c_col in ("opp_active_xrapm_def", "opp_hustle_def"):
        if _c_col in df_out.columns and float(df_out[_c_col].abs().sum()) > 1e-6:
            _daily = (
                df_out.groupby("gdate", as_index=False)[_c_col]
                .agg(["sum", "count"])
                .sort_values("gdate")
                .reset_index()
            )
            _days = _daily["gdate"].to_numpy().astype("datetime64[D]").astype(np.int64)
            _sums = _daily["sum"].to_numpy(dtype=np.float64)
            _cnts = _daily["count"].to_numpy(dtype=np.float64)
            _dmap: dict[Any, float] = {}
            _l, _rs, _rc = 0, 0.0, 0.0
            for _i in range(len(_days)):
                while _l < _i and (_days[_i] - _days[_l]) > 90:
                    _rs -= _sums[_l]
                    _rc -= _cnts[_l]
                    _l += 1
                _dmap[_daily["gdate"].iloc[_i]] = (_rs / _rc) if _rc >= 50.0 else 0.0
                _rs += _sums[_i]
                _rc += _cnts[_i]
            df_out[_c_col] = df_out[_c_col].to_numpy(dtype=np.float64) - df_out["gdate"].map(_dmap).fillna(0.0).to_numpy(dtype=np.float64)

    # Conservation-of-Possessions Team Shares (strictly rotation-only >= rot_cut -> zero garbage-time bench-count leak!
    # When pretip_injuries is supplied, denominator uses 100% honest < gdate recent roster weighted by pre-tipoff p_play!)
    mf_v = df_out["min_ewma_fast"].to_numpy(dtype=np.float64)
    usg_v = df_out["usg_pm_slow"].to_numpy(dtype=np.float64)
    pts_v = df_out["phys_pts_pm_slow"].to_numpy(dtype=np.float64)
    ast_v = df_out["assists_rate_slow"].to_numpy(dtype=np.float64)
    reb_v = df_out["rebounds_rate_slow"].to_numpy(dtype=np.float64)
    f3_v = df_out["fg3a_pm_slow"].to_numpy(dtype=np.float64)

    if pretip_injuries is not None and not pretip_injuries.empty:
        from .injuries import _norm_report_name
        inj_days = pretip_injuries["gdate"].to_numpy().astype("datetime64[D]").astype(np.int64)
        inj_map = {
            (int(d), str(t), str(p)): float(pp)
            for d, t, p, pp in zip(inj_days, pretip_injuries["team_abbr"], pretip_injuries["pname_norm"], pretip_injuries["p_play"])
        }
        df_out = df_out.sort_values(["gdate", "game_id", "athlete_id"]).reset_index(drop=True)
        mf_v = df_out["min_ewma_fast"].to_numpy(dtype=np.float64)
        ms_v = df_out["min_ewma_slow"].to_numpy(dtype=np.float64)
        usg_v = df_out["usg_pm_slow"].to_numpy(dtype=np.float64)
        pts_v = df_out["phys_pts_pm_slow"].to_numpy(dtype=np.float64)
        ast_v = df_out["assists_rate_slow"].to_numpy(dtype=np.float64)
        reb_v = df_out["rebounds_rate_slow"].to_numpy(dtype=np.float64)
        f3_v = df_out["fg3a_pm_slow"].to_numpy(dtype=np.float64)
        gdays_o = df_out["gdate"].to_numpy().astype("datetime64[D]").astype(np.int64)
        gids_o = df_out["game_id"].to_numpy()
        tms_o = df_out["team"].to_numpy()
        aids_o = df_out["athlete_id"].to_numpy()
        pns_o = df_out["player_name"].map(_norm_report_name).to_numpy()

        tm_hist_r: dict[str, list[set[str]]] = defaultdict(list)
        last_st: dict[str, tuple[str, str, float, float, float, float, float, float, float]] = {}
        den_mat = np.zeros((len(df_out), 6), dtype=np.float64)
        chg_o = np.flatnonzero(np.concatenate(([True], gdays_o[1:] != gdays_o[:-1], [True])))
        for bi in range(len(chg_o) - 1):
            lo, hi = int(chg_o[bi]), int(chg_o[bi + 1])
            day_i = int(gdays_o[lo])
            gt_den: dict[tuple[str, str], np.ndarray] = {}
            for idx in range(lo, hi):
                gt = (gids_o[idx], tms_o[idx])
                if gt not in gt_den:
                    tm = tms_o[idx]
                    pool: set[str] = set()
                    for rs in tm_hist_r[tm][-6:]:
                        pool |= rs
                    sums = np.zeros(6, dtype=np.float64)
                    for pid in pool:
                        st = last_st.get(pid)
                        if st is None or st[0] != tm or st[3] < max(10.0, rot_cut - 2.0):
                            continue
                        pp = inj_map.get((day_i, tm, st[1]), 0.928)
                        wm = pp * st[2]
                        sums[0] += wm
                        sums[1] += wm * st[4]
                        sums[2] += wm * st[5]
                        sums[3] += wm * st[6]
                        sums[4] += wm * st[7]
                        sums[5] += wm * st[8]
                    gt_den[gt] = np.maximum(np.array([60.0, 20.0, 20.0, 4.0, 8.0, 4.0]), sums)
                den_mat[idx] = gt_den[gt]
            act_tm: dict[str, set[str]] = defaultdict(set)
            for idx in range(lo, hi):
                pid = aids_o[idx]
                act_tm[tms_o[idx]].add(pid)
                last_st[pid] = (tms_o[idx], pns_o[idx], mf_v[idx], ms_v[idx], usg_v[idx], pts_v[idx], ast_v[idx], reb_v[idx], f3_v[idx])
            for tm, s in act_tm.items():
                tm_hist_r[tm].append(s)

        min_sh = np.clip(mf_v / den_mat[:, 0], 0.02, 0.25)
        usg_sh = np.clip((mf_v * usg_v) / den_mat[:, 1], 0.0, 0.65)
        pts_sh = np.clip((mf_v * pts_v) / den_mat[:, 2], 0.0, 0.65)
        ast_sh = np.clip((mf_v * ast_v) / den_mat[:, 3], 0.0, 0.65)
        reb_sh = np.clip((mf_v * reb_v) / den_mat[:, 4], 0.0, 0.65)
        fg3a_sh = np.clip((mf_v * f3_v) / den_mat[:, 5], 0.0, 0.65)
    else:
        rot_m = (df_out["min_ewma_slow"].to_numpy(dtype=np.float64) >= rot_cut).astype(np.float64)
        tmp_df = pd.DataFrame({
            "g": df_out["game_id"].to_numpy(),
            "t": df_out["team"].to_numpy(),
            "m": rot_m * mf_v,
            "u": rot_m * mf_v * usg_v,
            "p": rot_m * mf_v * pts_v,
            "a": rot_m * mf_v * ast_v,
            "r": rot_m * mf_v * reb_v,
            "f": rot_m * mf_v * f3_v,
        })
        gs = tmp_df.groupby(["g", "t"])
        min_sh = np.clip(mf_v / np.maximum(60.0, gs["m"].transform("sum").to_numpy()), 0.02, 0.25)
        usg_sh = np.clip((mf_v * usg_v) / np.maximum(20.0, gs["u"].transform("sum").to_numpy()), 0.0, 0.65)
        pts_sh = np.clip((mf_v * pts_v) / np.maximum(20.0, gs["p"].transform("sum").to_numpy()), 0.0, 0.65)
        ast_sh = np.clip((mf_v * ast_v) / np.maximum(4.0, gs["a"].transform("sum").to_numpy()), 0.0, 0.65)
        reb_sh = np.clip((mf_v * reb_v) / np.maximum(8.0, gs["r"].transform("sum").to_numpy()), 0.0, 0.65)
        fg3a_sh = np.clip((mf_v * f3_v) / np.maximum(4.0, gs["f"].transform("sum").to_numpy()), 0.0, 0.65)

    df_out["min_share_active"] = min_sh
    df_out["usg_share_active"] = usg_sh
    df_out["pts_share_active"] = pts_sh
    df_out["ast_share_active"] = ast_sh
    df_out["reb_share_active"] = reb_sh
    df_out["fg3a_share_active"] = fg3a_sh
    df_out["cons_min_anchor"] = np.clip(5.0 * reg_min * min_sh, 4.0, max_pred_m)
    df_out["cons_pts_anchor"] = pts_sh * df_out["pred_team_pts"].to_numpy(dtype=np.float64)
    df_out["cons_ast_anchor"] = ast_sh * (df_out["pred_team_pts"].to_numpy(dtype=np.float64) * 0.23)
    df_out["cons_reb_anchor"] = reb_sh * float(lcfg["opp_tot_priors"][1])
    return df_out


def _stat_matrix(df: pd.DataFrame, prop: str, pred_min: np.ndarray, *, mode: str = "confirmed") -> np.ndarray:
    """Prop-specific physics feature matrix (zero cross-stat noise pollution)."""
    rf = df[f"{prop}_rate_fast"].to_numpy(dtype=np.float64)
    rs = df[f"{prop}_rate_slow"].to_numpy(dtype=np.float64)
    rc = df[f"{prop}_rate_career"].to_numpy(dtype=np.float64)
    st_f = df["is_starter" if mode == "confirmed" else "starter_rate_fast"].to_numpy(dtype=np.float64)
    st_bo = df["st_x_blowout" if mode == "confirmed" else "pl_x_blowout"].to_numpy(dtype=np.float64)
    pos = df["pos_bucket"].to_numpy(dtype=np.int32)

    cols = [
        pred_min * rf,
        pred_min * rs,
        pred_min * rc,
        pred_min,
        rf,
        rs,
        rc,
        df["usg_pm_fast"].to_numpy(dtype=np.float64),
        df["usg_pm_slow"].to_numpy(dtype=np.float64),
        st_f,
        df["missing_team_min"].to_numpy(dtype=np.float64),
        df["missing_team_usg"].to_numpy(dtype=np.float64),
        df["missing_same_pos_min"].to_numpy(dtype=np.float64),
        df["missing_same_pos_usg"].to_numpy(dtype=np.float64),
        df["missing_same_pos_starters"].to_numpy(dtype=np.float64),
        df["missing_other_pos_min"].to_numpy(dtype=np.float64),
        df["expected_pace_slow"].to_numpy(dtype=np.float64),
        df["expected_pace_fast"].to_numpy(dtype=np.float64),
        df["opp_drtg_slow"].to_numpy(dtype=np.float64),
        df[f"{prop}_opp_allow"].to_numpy(dtype=np.float64),
        pred_min * df[f"{prop}_opp_pos_allow"].to_numpy(dtype=np.float64),
        df[f"{prop}_opp_pos_allow"].to_numpy(dtype=np.float64),
        df["pred_team_pts"].to_numpy(dtype=np.float64),
        df["pred_abs_margin"].to_numpy(dtype=np.float64),
        st_bo,
        df["is_home"].to_numpy(dtype=np.float64),
        df["is_b2b"].to_numpy(dtype=np.float64),
        df["away_at_altitude"].to_numpy(dtype=np.float64),
        df["is_b2b_altitude"].to_numpy(dtype=np.float64),
        df["is_playoffs"].to_numpy(dtype=np.float64),
        (pos == 0).astype(np.float64),
        (pos == 2).astype(np.float64),
    ]

    if prop in ("points", "pra"):
        cols.extend([
            pred_min * df[f"{prop}_rate_opt"].to_numpy(dtype=np.float64),
            pred_min * df["phys_pts_pm_fast"].to_numpy(dtype=np.float64),
            pred_min * df["phys_pts_pm_opt"].to_numpy(dtype=np.float64),
            pred_min * df["phys_pts_pm_slow"].to_numpy(dtype=np.float64),
            df["usg_pm_opt"].to_numpy(dtype=np.float64),
            pred_min * df["fga_pm_opt"].to_numpy(dtype=np.float64),
            pred_min * df["fga_pm_slow"].to_numpy(dtype=np.float64),
            pred_min * df["fg3a_pm_slow"].to_numpy(dtype=np.float64),
            pred_min * df["fta_pm_slow"].to_numpy(dtype=np.float64),
            df["fg2_pct_shrunk"].to_numpy(dtype=np.float64),
            df["fg3_pct_shrunk"].to_numpy(dtype=np.float64),
            df["ft_pct_shrunk"].to_numpy(dtype=np.float64),
            df["pts_luck_resid"].to_numpy(dtype=np.float64),
            df["opp_efg_def"].to_numpy(dtype=np.float64),
            df["opp_ftr_def"].to_numpy(dtype=np.float64),
            df["foul_pm_slow"].to_numpy(dtype=np.float64),
            pred_min * df["pbp_shoot_oe_pm"].to_numpy(dtype=np.float64) / 48.0,
            pred_min * df["pbp_create_pm"].to_numpy(dtype=np.float64) / 48.0,
            df["xrapm_off"].to_numpy(dtype=np.float64),
            df["opp_active_xrapm_def"].to_numpy(dtype=np.float64),
            df["usg_share_active"].to_numpy(dtype=np.float64),
            df["pts_share_active"].to_numpy(dtype=np.float64),
            df["cons_pts_anchor"].to_numpy(dtype=np.float64),
            df["age_at_game"].to_numpy(dtype=np.float64),
            df["opp_hustle_def"].to_numpy(dtype=np.float64),
            df["pair_out_pts_boost"].to_numpy(dtype=np.float64) if "pair_out_pts_boost" in df.columns else np.zeros(len(df), dtype=np.float64),
        ])
        if prop == "points":
            # Strictly causal crew FTA whistle x player FT-drawing physics interaction
            # (WF 2023-25 OOS verified on points only: 3/3 seasons, -0.91m CRPS / -1.58m MAE on top-Q FT-drawers)
            ref_fta = (
                df["ref_fta_oe"].to_numpy(dtype=np.float64)
                if "ref_fta_oe" in df.columns
                else np.zeros(len(df), dtype=np.float64)
            )
            cols.append(
                pred_min
                * df["fta_pm_slow"].to_numpy(dtype=np.float64)
                * df["ft_pct_shrunk"].to_numpy(dtype=np.float64)
                * ref_fta
            )
        if prop == "pra":
            cols.extend([
                pred_min * df["oreb_pm_slow"].to_numpy(dtype=np.float64),
                pred_min * df["dreb_pm_slow"].to_numpy(dtype=np.float64),
                df["missing_same_pos_reb"].to_numpy(dtype=np.float64),
                df["missing_same_pos_ast"].to_numpy(dtype=np.float64),
                pred_min * df["pbp_epv_pm"].to_numpy(dtype=np.float64) / 48.0,
                df["reb_share_active"].to_numpy(dtype=np.float64),
                df["ast_share_active"].to_numpy(dtype=np.float64),
                df["hustle_boxout_pm"].to_numpy(dtype=np.float64),
                (df["pair_out_reb_boost"].to_numpy(dtype=np.float64) + df["pair_out_ast_boost"].to_numpy(dtype=np.float64)) if "pair_out_reb_boost" in df.columns else np.zeros(len(df), dtype=np.float64),
            ])
    elif prop == "rebounds":
        cols.extend([
            pred_min * df["rebounds_rate_opt"].to_numpy(dtype=np.float64),
            pred_min * df["oreb_pm_slow"].to_numpy(dtype=np.float64),
            pred_min * df["dreb_pm_slow"].to_numpy(dtype=np.float64),
            df["missing_same_pos_reb"].to_numpy(dtype=np.float64),
            df["opp_efg_def"].to_numpy(dtype=np.float64),
            df["opp_orb_def"].to_numpy(dtype=np.float64),
            df["foul_pm_slow"].to_numpy(dtype=np.float64),
            pred_min * df["pbp_reb_pm"].to_numpy(dtype=np.float64) / 48.0,
            df["opp_active_xrapm_def"].to_numpy(dtype=np.float64),
            df["reb_share_active"].to_numpy(dtype=np.float64),
            df["cons_reb_anchor"].to_numpy(dtype=np.float64),
            df["height_in"].to_numpy(dtype=np.float64),
            df["hustle_boxout_pm"].to_numpy(dtype=np.float64),
            df["pair_out_reb_boost"].to_numpy(dtype=np.float64) if "pair_out_reb_boost" in df.columns else np.zeros(len(df), dtype=np.float64),
        ])
    elif prop == "assists":
        cols.extend([
            pred_min * df["assists_rate_opt"].to_numpy(dtype=np.float64),
            df["assists_rate_opt"].to_numpy(dtype=np.float64),
            df["missing_same_pos_ast"].to_numpy(dtype=np.float64),
            pred_min * df["fga_pm_slow"].to_numpy(dtype=np.float64),
            df["opp_tov_def"].to_numpy(dtype=np.float64),
            df["team_ortg_slow"].to_numpy(dtype=np.float64),
            pred_min * df["pbp_play_pm"].to_numpy(dtype=np.float64) / 48.0,
            df["xrapm_off"].to_numpy(dtype=np.float64),
            df["opp_active_xrapm_def"].to_numpy(dtype=np.float64),
            df["ast_share_active"].to_numpy(dtype=np.float64),
            df["cons_ast_anchor"].to_numpy(dtype=np.float64),
            df["usg_share_active"].to_numpy(dtype=np.float64),
            df["opp_hustle_def"].to_numpy(dtype=np.float64),
            df["pair_out_ast_boost"].to_numpy(dtype=np.float64) if "pair_out_ast_boost" in df.columns else np.zeros(len(df), dtype=np.float64),
        ])
    elif prop == "fg3m":
        cols.extend([
            pred_min * df["fg3m_rate_opt"].to_numpy(dtype=np.float64),
            pred_min * df["phys_fg3m_pm_fast"].to_numpy(dtype=np.float64),
            pred_min * df["phys_fg3m_pm_opt"].to_numpy(dtype=np.float64),
            pred_min * df["phys_fg3m_pm_slow"].to_numpy(dtype=np.float64),
            pred_min * df["fg3a_pm_fast"].to_numpy(dtype=np.float64),
            pred_min * df["fg3a_pm_opt"].to_numpy(dtype=np.float64),
            pred_min * df["fg3a_pm_slow"].to_numpy(dtype=np.float64),
            df["fg3_pct_shrunk"].to_numpy(dtype=np.float64),
            df["missing_same_pos_fg3a"].to_numpy(dtype=np.float64),
            df["opp_efg_def"].to_numpy(dtype=np.float64),
            pred_min * df["pbp_shoot_oe_pm"].to_numpy(dtype=np.float64) / 48.0,
            pred_min * df["pbp_create_pm"].to_numpy(dtype=np.float64) / 48.0,
            df["opp_active_xrapm_def"].to_numpy(dtype=np.float64),
            df["fg3a_share_active"].to_numpy(dtype=np.float64),
            df["usg_share_active"].to_numpy(dtype=np.float64),
            df["opp_hustle_def"].to_numpy(dtype=np.float64),
        ])

    return np.column_stack(cols)


def _fit_chronological_power_law_sd(
    tr: pd.DataFrame,
    m_cols: tuple[str, ...],
    cfg: NBAPropConfig,
    mode: str,
) -> tuple[float, float]:
    """Fit 2-parameter chronological-OOF Power-Law heteroscedastic SD multiplier for ``points``.

    Models ``sd_cal = pred_sd * exp(clip(a + b * log(max(3.0, pred_mu) / 15.0), -0.35, 0.35))``
    strictly on chronological out-of-fold residuals inside ``tr`` via exact Gaussian NLL,
    curing the -5% to -8% tight SD on 22+ ppg star scorers. Falls back to pre-holdout-verified
    defaults ``(0.0240, 0.0963)`` on compact synthetic datasets.
    """
    if len(tr) < 300:
        return DEFAULT_POINTS_PL_SD_A, DEFAULT_POINTS_PL_SD_B

    seasons = sorted(int(s) for s in tr["season"].dropna().unique())
    tr_sub: pd.DataFrame | None = None
    va_sub: pd.DataFrame | None = None
    if len(seasons) >= 2:
        last_szn = seasons[-1]
        cand_tr = tr[tr["season"] < last_szn]
        cand_va = tr[tr["season"] == last_szn]
        if len(cand_tr) >= 200 and len(cand_va) >= 100:
            tr_sub, va_sub = cand_tr, cand_va
    if tr_sub is None or va_sub is None:
        tr_ord = tr.sort_values("gdate") if "gdate" in tr.columns else tr
        cut = len(tr_ord) // 2
        if cut >= 150 and (len(tr_ord) - cut) >= 80:
            tr_sub = tr_ord.iloc[:cut]
            va_sub = tr_ord.iloc[cut:]
        else:
            return DEFAULT_POINTS_PL_SD_A, DEFAULT_POINTS_PL_SD_B

    X_min_tr = np.column_stack([
        tr_sub[c].to_numpy(dtype=np.float64) if c in tr_sub.columns else np.zeros(len(tr_sub), dtype=np.float64)
        for c in m_cols
    ])
    X_min_va = np.column_stack([
        va_sub[c].to_numpy(dtype=np.float64) if c in va_sub.columns else np.zeros(len(va_sub), dtype=np.float64)
        for c in m_cols
    ])
    min_oof = _fit_prop_head(
        X_min_tr,
        tr_sub["minutes"].to_numpy(dtype=np.float64),
        tr_sub["min_ewma_slow"].to_numpy(dtype=np.float64),
        tr_sub["min_sd_slow"].to_numpy(dtype=np.float64),
        alpha=cfg.ridge_alpha,
        use_lgbm=cfg.use_lgbm,
        lgb_weight=cfg.lgb_weight,
        use_catboost=cfg.use_catboost,
        cb_weight=cfg.cb_weight,
        dist_type="normal",
    )
    pm_tr_sub = np.clip(min_oof.predict(X_min_tr), 4.0, 44.0)
    pm_va = np.clip(min_oof.predict(X_min_va), 4.0, 44.0)

    X_pts_tr = _stat_matrix(tr_sub, "points", pm_tr_sub, mode=mode)
    X_pts_va = _stat_matrix(va_sub, "points", pm_va, mode=mode)
    pts_oof = _fit_prop_head(
        X_pts_tr,
        tr_sub["points"].to_numpy(dtype=np.float64),
        pm_tr_sub,
        tr_sub["points_hist_sd"].to_numpy(dtype=np.float64),
        alpha=cfg.ridge_alpha,
        use_lgbm=cfg.use_lgbm,
        lgb_weight=cfg.lgb_weight,
        use_catboost=cfg.use_catboost,
        cb_weight=cfg.cb_weight,
        dist_type="normal",
    )
    mu_va = pts_oof.predict(X_pts_va)
    sd_va = pts_oof.predict_sd(mu_va, pm_va, va_sub["points_hist_sd"].to_numpy(dtype=np.float64))
    err = va_sub["points"].to_numpy(dtype=np.float64) - mu_va
    psd = np.maximum(1.0, sd_va)
    lm = np.log(np.maximum(DEFAULT_POINTS_PL_SD_MIN_MU, mu_va) / DEFAULT_POINTS_PL_SD_REF_MU)

    def _pl_nll(th: np.ndarray) -> float:
        s = psd * np.exp(np.clip(th[0] + th[1] * lm, -0.35, 0.35))
        return float(np.mean(np.log(s) + 0.5 * (err / s) ** 2))

    res = minimize(
        _pl_nll,
        np.array([DEFAULT_POINTS_PL_SD_A, DEFAULT_POINTS_PL_SD_B], dtype=np.float64),
        method="L-BFGS-B",
        bounds=[(-0.20, 0.25), (0.0, 0.30)],
    )
    if (res.success or np.all(np.isfinite(res.x))) and np.all(np.isfinite(res.x)):
        return float(res.x[0]), float(res.x[1])
    return DEFAULT_POINTS_PL_SD_A, DEFAULT_POINTS_PL_SD_B


def fit_nba_player_prop_models(
    feat_df: pd.DataFrame,
    *,
    train_max_season: int = 2025,
    train_min_season: int | None = None,
    config: NBAPropConfig | None = None,
    mode: str = "confirmed",
    min_rotation_cut: float = 14.0,
) -> NBAPropModels:
    """Fit causal Minutes + 5 Player Prop models strictly on seasons <= train_max_season."""
    if mode not in ("confirmed", "pre_lineup"):
        raise ValueError(f"mode must be 'confirmed' or 'pre_lineup', got {mode!r}")
    cfg = config or NBAPropConfig()
    msk = (
        (feat_df["season"] <= train_max_season)
        & (feat_df["n_prev_games"] >= 5)
        & (feat_df["min_ewma_slow"] >= min_rotation_cut)
    )
    if train_min_season is not None:
        msk &= feat_df["season"] >= train_min_season
    tr = feat_df[msk].copy()

    m_cols = MIN_FEATS_CONFIRMED if mode == "confirmed" else MIN_FEATS_PRE_LINEUP
    X_min = np.column_stack([
        tr[c].to_numpy(dtype=np.float64) if c in tr.columns else np.zeros(len(tr), dtype=np.float64)
        for c in m_cols
    ])
    y_min = tr["minutes"].to_numpy(dtype=np.float64)
    min_hsd = tr["min_sd_slow"].to_numpy(dtype=np.float64)

    min_head = _fit_prop_head(
        X_min,
        y_min,
        tr["min_ewma_slow"].to_numpy(dtype=np.float64),
        min_hsd,
        alpha=cfg.ridge_alpha,
        use_lgbm=cfg.use_lgbm,
        lgb_weight=cfg.lgb_weight,
        use_catboost=cfg.use_catboost,
        cb_weight=cfg.cb_weight,
        dist_type="normal",
    )
    pred_min_tr = np.clip(min_head.predict(X_min), 4.0, 44.0)

    heads: dict[str, RidgeHead] = {}
    for prop in NBA_PROPS:
        X_st = _stat_matrix(tr, prop, pred_min_tr, mode=mode)
        y_st = tr[prop].to_numpy(dtype=np.float64)
        hsd = tr[f"{prop}_hist_sd"].to_numpy(dtype=np.float64)
        # Wave 4 domain-physics distribution selection (verified on locked 2025-26 Betfair PLAYER_POINTS):
        # - Heteroscedastic Normal + chronological-OOF Power-Law SD for points (eliminates -2.3% right-skew
        #   Under bias & tight star-scorer SD: bias -3.61% -> -0.23%, Kelly ROI +0.93% -> +4.42% pre_lineup);
        # - 50/50 Normal+Gamma for composite PRA;
        # - Heteroscedastic NegBin for discrete unit-step counts (rebounds, assists, fg3m).
        if prop == "points":
            d_type = "normal"
        elif prop == "pra":
            d_type = "normal_gamma"
        else:
            d_type = "nbinom_het"
        head = _fit_prop_head(
            X_st,
            y_st,
            pred_min_tr,
            hsd,
            alpha=cfg.ridge_alpha,
            use_lgbm=cfg.use_lgbm,
            lgb_weight=cfg.lgb_weight,
            use_catboost=cfg.use_catboost,
            cb_weight=cfg.cb_weight,
            dist_type=d_type,
        )
        if prop == "points":
            a_pl, b_pl = _fit_chronological_power_law_sd(tr, m_cols, cfg, mode)
            head.pl_sd_a = a_pl
            head.pl_sd_b = b_pl
        heads[prop] = head
    return NBAPropModels(config=cfg, minutes_head=min_head, stat_heads=heads, mode=mode)


def _eval_prop_ou_metrics(
    y: np.ndarray,
    mu: np.ndarray,
    sd_vec: np.ndarray,
    *,
    dist: str,
    nb_r: float | None,
) -> tuple[float, float, float]:
    """Score O/U LogLoss, Brier, and 10-bin ECE across 3 realistic half-integer prop lines per player-game."""
    base_line = np.maximum(0.5, np.floor(mu) + 0.5)
    lines = np.concatenate([np.maximum(0.5, base_line - 1.0), base_line, base_line + 1.0])
    ys = np.concatenate([y, y, y])
    mus = np.concatenate([mu, mu, mu])
    sds = np.concatenate([sd_vec, sd_vec, sd_vec])
    over_y = (ys > lines).astype(np.float64)
    p_over = predict_over_prob_vec(mus, sds, lines, dist=dist, nb_r=nb_r)

    ll = -float(np.mean(over_y * np.log(p_over) + (1.0 - over_y) * np.log(1.0 - p_over)))
    brier = float(np.mean((over_y - p_over) ** 2))
    bins = np.linspace(0.0, 1.0, 11)
    ece = 0.0
    n_tot = len(p_over)
    for i in range(10):
        msk = (p_over >= bins[i]) & (p_over < bins[i + 1])
        cnt = int(msk.sum())
        if cnt >= 20:
            ece += (cnt / n_tot) * abs(float(np.mean(over_y[msk])) - float(np.mean(p_over[msk])))
    return ll, brier, ece


def evaluate_nba_player_props_oos(
    models: NBAPropModels,
    feat_df: pd.DataFrame,
    *,
    test_min_season: int = 2026,
    test_max_season: int | None = None,
    min_rotation_cut: float = 14.0,
) -> pd.DataFrame:
    """Evaluate Minutes + 5 NBA/WNBA player props strictly out-of-sample (MAE, RMSE, O/U LogLoss, Brier, ECE)."""
    mask = (
        (feat_df["season"] >= test_min_season)
        & (feat_df["n_prev_games"] >= 5)
        & (feat_df["min_ewma_slow"] >= min_rotation_cut)
    )
    if test_max_season is not None:
        mask &= feat_df["season"] <= test_max_season
    te = feat_df[mask].copy()
    pf = models.predict_frame(te)

    rows: list[dict[str, Any]] = []
    # Minutes row
    y_min = te["minutes"].to_numpy(dtype=np.float64)
    p_min = pf["pred_minutes"].to_numpy(dtype=np.float64)
    b_min = te["min_ewma_slow"].to_numpy(dtype=np.float64)
    sd_min = pf["pred_minutes_sd"].to_numpy(dtype=np.float64)
    ll_m, br_m, ece_m = _eval_prop_ou_metrics(y_min, p_min, sd_min, dist="normal", nb_r=None)
    ll_m_ho, _, _ = _eval_prop_ou_metrics(y_min, p_min, np.full_like(p_min, models.minutes_head.resid_sd), dist="normal", nb_r=None)
    rows.append({
        "prop": "minutes",
        "n": len(te),
        "mae_model": round(float(np.mean(np.abs(y_min - p_min))), 3),
        "mae_base": round(float(np.mean(np.abs(y_min - b_min))), 3),
        "delta_mae": round(float(np.mean(np.abs(y_min - p_min)) - np.mean(np.abs(y_min - b_min))), 3),
        "rmse_model": round(float(np.sqrt(np.mean((y_min - p_min) ** 2))), 3),
        "resid_sd": round(models.minutes_head.resid_sd, 2),
        "dist": "het_norm",
        "ou_ll": round(ll_m, 4),
        "ou_ll_homo": round(ll_m_ho, 4),
        "ou_brier": round(br_m, 4),
        "ou_ece": round(ece_m, 4),
    })

    for prop in NBA_PROPS:
        head = models.stat_heads[prop]
        y = te[prop].to_numpy(dtype=np.float64)
        pred = pf[f"pred_{prop}"].to_numpy(dtype=np.float64)
        base = te[f"{prop}_raw_slow"].to_numpy(dtype=np.float64)
        sd_v = pf[f"pred_{prop}_sd"].to_numpy(dtype=np.float64)
        mae_m = float(np.mean(np.abs(y - pred)))
        mae_b = float(np.mean(np.abs(y - base)))
        rmse_m = float(np.sqrt(np.mean((y - pred) ** 2)))
        ll_v2, br_v2, ece_v2 = _eval_prop_ou_metrics(y, pred, sd_v, dist=head.dist_type, nb_r=head.nb_r)
        ll_ho, _, _ = _eval_prop_ou_metrics(y, pred, np.full_like(pred, head.resid_sd), dist="normal", nb_r=None)
        rows.append({
            "prop": prop,
            "n": len(te),
            "mae_model": round(mae_m, 3),
            "mae_base": round(mae_b, 3),
            "delta_mae": round(mae_m - mae_b, 3),
            "rmse_model": round(rmse_m, 3),
            "resid_sd": round(head.resid_sd, 2),
            "dist": (
                "normal_gamma"
                if head.dist_type == "normal_gamma"
                else (
                    f"nbinom_het(r0={head.nb_r:.1f})"
                    if head.dist_type == "nbinom_het" and head.nb_r
                    else (f"nbinom(r={head.nb_r:.1f})" if head.dist_type == "nbinom" and head.nb_r else "het_norm")
                )
            ),
            "ou_ll": round(ll_v2, 4),
            "ou_ll_homo": round(ll_ho, 4),
            "ou_brier": round(br_v2, 4),
            "ou_ece": round(ece_v2, 4),
        })
    return pd.DataFrame(rows)


# Exclude "points" so bench-heavy 60d multiplicative centering does not drag star-scorer lines down (-1.3%)
DEFAULT_CENTERED_PROPS: tuple[str, ...] = ("rebounds", "fg3m", "pra")


def compute_causal_prop_centering_factors(
    hist_df: pd.DataFrame,
    pred_hist_df: pd.DataFrame,
    *,
    props: tuple[str, ...] = DEFAULT_CENTERED_PROPS,
    win_days: int = 60,
    k_prior: float = 400.0,
    min_clip: float = 0.90,
    max_clip: float = 1.10,
) -> dict[str, dict[Any, float]]:
    """Compute strictly causal (< gdate) trailing multiplicative centering ratios per date & prop.

    For each date ``d``, uses strictly prior dates in ``[d - win_days, d)`` out-of-sample rows:
        ratio(d) = clip((sum(y) + k_prior * mu0) / (sum(pred) + k_prior * mu0), min_clip, max_clip)
    where ``mu0`` is the trailing/prior mean actual stat. Eliminates macro rotation-depth and
    scoring-regime drift (panna-style trailing centering) without touching relative rankings.
    Also stores ``"__latest__"`` with the post-last-date ratio for scoring future live slates.
    """
    if hist_df.empty or pred_hist_df.empty:
        return {}
    gdates = pd.to_datetime(hist_df["gdate"]).dt.normalize()
    factors: dict[str, dict[Any, float]] = {}
    for prop in props:
        pcol = f"pred_{prop}"
        if prop not in hist_df.columns or pcol not in pred_hist_df.columns:
            continue
        tmp = pd.DataFrame({
            "gdate": gdates.to_numpy(),
            "y": pd.to_numeric(hist_df[prop], errors="coerce").to_numpy(dtype=np.float64),
            "p": pd.to_numeric(pred_hist_df[pcol], errors="coerce").to_numpy(dtype=np.float64),
        })
        tmp = tmp[np.isfinite(tmp["y"]) & np.isfinite(tmp["p"])]
        if tmp.empty:
            continue
        daily = (
            tmp.groupby("gdate", as_index=False)
            .agg(sy=("y", "sum"), sp=("p", "sum"), c=("y", "count"))
            .sort_values("gdate")
            .reset_index(drop=True)
        )
        days = daily["gdate"].to_numpy().astype("datetime64[D]").astype(np.int64)
        sy = daily["sy"].to_numpy(dtype=np.float64)
        sp = daily["sp"].to_numpy(dtype=np.float64)
        cc = daily["c"].to_numpy(dtype=np.float64)

        dmap: dict[Any, float] = {}
        left = 0
        rsy = rsp = 0.0
        cum_sy = cum_cc = 0.0
        for i in range(len(days)):
            while left < i and (days[i] - days[left]) > win_days:
                rsy -= sy[left]
                rsp -= sp[left]
                left += 1
            if cum_cc <= 0.0:
                dmap[daily["gdate"].iloc[i]] = 1.0
            else:
                # Strictly causal (< day i) prior mean for Empirical-Bayes shrinkage
                mu0_i = max(0.5, cum_sy / cum_cc)
                num = rsy + k_prior * mu0_i
                den = rsp + k_prior * mu0_i
                dmap[daily["gdate"].iloc[i]] = float(np.clip(num / max(1e-6, den), min_clip, max_clip))
            rsy += sy[i]
            rsp += sp[i]
            cum_sy += sy[i]
            cum_cc += cc[i]

        # Post-last-date ratio for scoring strictly future live slates (includes full trailing window)
        last_day = int(days[-1])
        while left < len(days) and (last_day - days[left]) >= win_days:
            rsy -= sy[left]
            rsp -= sp[left]
            left += 1
        mu0_last = max(0.5, cum_sy / max(1.0, cum_cc))
        dmap["__latest__"] = float(np.clip((rsy + k_prior * mu0_last) / max(1e-6, rsp + k_prior * mu0_last), min_clip, max_clip))
        factors[prop] = dmap
    return factors


def apply_prop_centering_factors(
    pred_df: pd.DataFrame,
    factors: dict[str, dict[Any, float]],
    *,
    gdates: pd.Series | None = None,
    use_latest: bool = False,
) -> pd.DataFrame:
    """Apply strictly causal multiplicative centering ratios to ``pred_<prop>`` columns."""
    out = pred_df.copy()
    if not factors:
        return out
    gd_norm = pd.to_datetime(gdates).dt.normalize() if gdates is not None else None
    for prop, dmap in factors.items():
        pcol = f"pred_{prop}"
        if pcol not in out.columns or not dmap:
            continue
        if use_latest or gd_norm is None:
            sc = float(dmap.get("__latest__", 1.0))
            out[pcol] = np.maximum(0.05, out[pcol].to_numpy(dtype=np.float64) * sc)
        else:
            fallback = float(dmap.get("__latest__", 1.0))
            sc_vec = gd_norm.map(lambda d: dmap.get(d, fallback)).to_numpy(dtype=np.float64)
            out[pcol] = np.maximum(0.05, out[pcol].to_numpy(dtype=np.float64) * sc_vec)
    return out
