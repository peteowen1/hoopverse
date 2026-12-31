"""Correlated Player Props, Double-Double / Triple-Double & Alt-Line Copula Simulator.

Models empirical within-game residual correlations across (points, rebounds, assists, fg3m)
stratified by position bucket (G/F/C) using a Gaussian Copula paired with our exact calibrated
v8.1 marginals (50/50 Normal+Gamma for points, Heteroscedastic NegBin for rebounds/assists/fg3m).

100% strictly causal (correlation matrices fit strictly <= train_max_season) and market-free.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import gamma as gamma_dist, nbinom, norm, rankdata

from .evaluation import binary_logloss, calibration_diagnostics
from .player_props import NBAPropModels, predict_over_prob_vec

COPULA_STATS: tuple[str, ...] = ("points", "rebounds", "assists", "fg3m")


@dataclass
class PropCopulaModel:
    """Position-stratified Gaussian Copula over (points, rebounds, assists, fg3m) residuals."""
    corr_by_pos: dict[int, np.ndarray]   # pos_bucket (0=G, 1=F, 2=C) -> 4x4 correlation matrix
    chol_by_pos: dict[int, np.ndarray]   # Cholesky factors L where L @ L.T = corr
    global_corr: np.ndarray
    global_chol: np.ndarray

    def simulate_milestones(
        self,
        pred_df: pd.DataFrame,
        pos_buckets: np.ndarray,
        *,
        n_sim: int = 2000,
        seed: int = 42,
    ) -> pd.DataFrame:
        """Simulate correlated (points, rebounds, assists, fg3m) to score Double-Double & Triple-Double probs."""
        n = len(pred_df)
        mu_p = np.maximum(0.05, pred_df["pred_points"].to_numpy(dtype=np.float64))
        sd_p = np.maximum(0.4, pred_df["pred_points_sd"].to_numpy(dtype=np.float64))
        mu_r = np.maximum(0.05, pred_df["pred_rebounds"].to_numpy(dtype=np.float64))
        sd_r = np.maximum(0.4, pred_df["pred_rebounds_sd"].to_numpy(dtype=np.float64))
        mu_a = np.maximum(0.05, pred_df["pred_assists"].to_numpy(dtype=np.float64))
        sd_a = np.maximum(0.4, pred_df["pred_assists_sd"].to_numpy(dtype=np.float64))
        mu_3 = np.maximum(0.05, pred_df["pred_fg3m"].to_numpy(dtype=np.float64))
        sd_3 = np.maximum(0.4, pred_df["pred_fg3m_sd"].to_numpy(dtype=np.float64))

        # Exact marginal parameters
        sh_p = np.clip((mu_p / sd_p) ** 2, 0.25, 200.0)
        sc_p = (sd_p * sd_p) / mu_p

        def _nb_params(m: np.ndarray, s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            var_h = np.maximum(m + 0.35, s * s)
            r = np.clip((m * m) / (var_h - m), 1.2, 80.0)
            return r, r / (r + m)

        rr, pr = _nb_params(mu_r, sd_r)
        ra, pa = _nb_params(mu_a, sd_a)

        # Thresholds in standard-normal latent space for >= 10 (exact survival CDF -> z_cut!)
        # For Points (>= 10 = > 9.5 on Normal-Gamma mixture)
        p_pts10 = predict_over_prob_vec(mu_p, sd_p, np.full(n, 9.5), dist="normal_gamma", clip_bounds=(1e-5, 1.0 - 1e-5))
        p_reb10 = predict_over_prob_vec(mu_r, sd_r, np.full(n, 9.5), dist="nbinom_het", clip_bounds=(1e-5, 1.0 - 1e-5))
        p_ast10 = predict_over_prob_vec(mu_a, sd_a, np.full(n, 9.5), dist="nbinom_het", clip_bounds=(1e-5, 1.0 - 1e-5))

        # Latent Gaussian thresholds: event {stat >= 10} <=> {Z >= z_thr} where P(Z >= z_thr) = p_stat10
        z_pts = norm.isf(p_pts10)
        z_reb = norm.isf(p_reb10)
        z_ast = norm.isf(p_ast10)

        rng = np.random.default_rng(seed)
        # Antithetic standard normal draws: (n_sim, 3) for (PTS, REB, AST) — super fast vectorized!
        half = max(100, n_sim // 2)
        z_base = rng.standard_normal((half, 3))
        z_raw = np.vstack([z_base, -z_base])  # exact antithetic variance reduction!

        p_dd = np.empty(n, dtype=np.float64)
        p_td = np.empty(n, dtype=np.float64)
        p_dd_indep = (
            p_pts10 * p_reb10 * (1.0 - p_ast10)
            + p_pts10 * (1.0 - p_reb10) * p_ast10
            + (1.0 - p_pts10) * p_reb10 * p_ast10
            + p_pts10 * p_reb10 * p_ast10
        )
        p_td_indep = p_pts10 * p_reb10 * p_ast10

        pos_arr = np.asarray(pos_buckets, dtype=np.int32)
        for pb in np.unique(pos_arr):
            idx = np.flatnonzero(pos_arr == pb)
            L3 = self.chol_by_pos.get(int(pb), self.global_chol)[:3, :3]
            # Correlated draws (n_sim, 3)
            zc = z_raw @ L3.T
            # Vectorized chunked threshold checks
            chunk = 1024
            for s0 in range(0, len(idx), chunk):
                sl = idx[s0 : s0 + chunk]
                hit_p = zc[:, 0:1] >= z_pts[sl][None, :]
                hit_r = zc[:, 1:2] >= z_reb[sl][None, :]
                hit_a = zc[:, 2:3] >= z_ast[sl][None, :]
                cnt = hit_p.astype(np.int8) + hit_r.astype(np.int8) + hit_a.astype(np.int8)
                p_dd[sl] = np.clip(np.mean(cnt >= 2, axis=0), 0.002, 0.995)
                p_td[sl] = np.clip(np.mean(cnt >= 3, axis=0), 0.0005, 0.95)

        return pd.DataFrame({
            "p_pts_10": np.round(p_pts10, 4),
            "p_reb_10": np.round(p_reb10, 4),
            "p_ast_10": np.round(p_ast10, 4),
            "p_double_double": np.round(p_dd, 4),
            "p_triple_double": np.round(p_td, 4),
            "p_double_double_indep": np.round(np.clip(p_dd_indep, 0.002, 0.995), 4),
            "p_triple_double_indep": np.round(np.clip(p_td_indep, 0.0005, 0.95), 4),
        }, index=pred_df.index)


def _ensure_pd_corr(mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    m = 0.5 * (mat + mat.T)
    np.fill_diagonal(m, 1.0)
    vals, vecs = np.linalg.eigh(m)
    vals = np.maximum(vals, 1e-3)
    m_pd = vecs @ np.diag(vals) @ vecs.T
    d = np.sqrt(np.diag(m_pd))
    m_pd = m_pd / np.outer(d, d)
    np.fill_diagonal(m_pd, 1.0)
    return m_pd, np.linalg.cholesky(m_pd)


def fit_prop_copula_model(
    feat_df: pd.DataFrame,
    prop_models: NBAPropModels,
    *,
    train_max_season: int = 2025,
    train_min_season: int = 2019,
    min_rotation_cut: float = 14.0,
) -> PropCopulaModel:
    """Fit position-stratified Gaussian Copula residual correlations strictly <= train_max_season."""
    msk = (
        (feat_df["season"] <= train_max_season)
        & (feat_df["season"] >= train_min_season)
        & (feat_df["n_prev_games"] >= 5)
        & (feat_df["min_ewma_slow"] >= min_rotation_cut)
    )
    tr = feat_df[msk].copy()
    pf = prop_models.predict_frame(tr)

    # Standardized residuals mapped via Van der Waerden rank-normal scores for exact Gaussian Copula
    res_cols = []
    for sp in COPULA_STATS:
        r_raw = (tr[sp].to_numpy(float) - pf[f"pred_{sp}"].to_numpy(float)) / np.maximum(0.4, pf[f"pred_{sp}_sd"].to_numpy(float))
        u_rank = (rankdata(r_raw) - 0.5) / max(1, len(r_raw))
        res_cols.append(norm.ppf(np.clip(u_rank, 1e-5, 1.0 - 1e-5)))
    R = np.column_stack(res_cols)
    global_corr, global_chol = _ensure_pd_corr(np.corrcoef(R, rowvar=False))

    corr_by_pos: dict[int, np.ndarray] = {}
    chol_by_pos: dict[int, np.ndarray] = {}
    pos_arr = tr["pos_bucket"].to_numpy(dtype=np.int32)
    for pb in (0, 1, 2):
        sub = R[pos_arr == pb]
        if len(sub) >= 300:
            c_m, l_m = _ensure_pd_corr(np.corrcoef(sub, rowvar=False))
            corr_by_pos[pb] = c_m
            chol_by_pos[pb] = l_m
        else:
            corr_by_pos[pb] = global_corr
            chol_by_pos[pb] = global_chol

    return PropCopulaModel(
        corr_by_pos=corr_by_pos,
        chol_by_pos=chol_by_pos,
        global_corr=global_corr,
        global_chol=global_chol,
    )


def evaluate_milestones_oos(
    copula: PropCopulaModel,
    prop_models: NBAPropModels,
    feat_df: pd.DataFrame,
    *,
    test_min_season: int = 2026,
    min_rotation_cut: float = 14.0,
) -> dict[str, Any]:
    """Evaluate Double-Double & Triple-Double probabilities strictly OOS vs independent marginals."""
    msk = (
        (feat_df["season"] >= test_min_season)
        & (feat_df["n_prev_games"] >= 5)
        & (feat_df["min_ewma_slow"] >= min_rotation_cut)
    )
    te = feat_df[msk].copy()
    pf = prop_models.predict_frame(te)
    ms = copula.simulate_milestones(pf, te["pos_bucket"].to_numpy(np.int32), n_sim=2000)

    y_cnt = (
        (te["points"].to_numpy(float) >= 10.0).astype(int)
        + (te["rebounds"].to_numpy(float) >= 10.0).astype(int)
        + (te["assists"].to_numpy(float) >= 10.0).astype(int)
    )
    y_dd = (y_cnt >= 2).astype(float)
    y_td = (y_cnt >= 3).astype(float)

    return {
        "n": int(len(te)),
        "dd_rate": round(float(np.mean(y_dd)), 4),
        "td_rate": round(float(np.mean(y_td)), 4),
        "dd_copula": calibration_diagnostics(y_dd, ms["p_double_double"].to_numpy()),
        "dd_indep": calibration_diagnostics(y_dd, ms["p_double_double_indep"].to_numpy()),
        "td_copula": calibration_diagnostics(y_td, ms["p_triple_double"].to_numpy()),
        "td_indep": calibration_diagnostics(y_td, ms["p_triple_double_indep"].to_numpy()),
    }


def build_alt_line_ladder(
    mu: float,
    sd: float,
    *,
    prop: str,
    dist: str = "normal_gamma",
    nb_r: float | None = None,
) -> dict[str, float]:
    """Return calibrated Sportsbet-style alt-line probabilities (e.g. 15+, 20+, 25+, 30+ PTS)."""
    ladders: dict[str, tuple[float, ...]] = {
        "points": (9.5, 14.5, 19.5, 24.5, 29.5, 34.5),
        "rebounds": (3.5, 5.5, 7.5, 9.5, 11.5, 13.5),
        "assists": (3.5, 5.5, 7.5, 9.5, 11.5),
        "fg3m": (0.5, 1.5, 2.5, 3.5, 4.5),
        "pra": (19.5, 24.5, 29.5, 34.5, 39.5, 44.5),
    }
    lines = np.array(ladders.get(prop, ()), dtype=np.float64)
    if len(lines) == 0:
        return {}
    probs = predict_over_prob_vec(
        np.full(len(lines), float(mu)),
        np.full(len(lines), float(sd)),
        lines,
        dist=dist,
        nb_r=nb_r,
        clip_bounds=(1e-4, 1.0 - 1e-4),
    )
    return {f"{int(ln + 0.5)}+": round(float(p), 4) for ln, p in zip(lines, probs)}
