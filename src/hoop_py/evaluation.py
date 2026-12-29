"""Playbook-grade evaluation, dual market-residual X-ray, OOS logit-blend alpha, and CRPS diagnostics.

Strictly offline benchmarking & diagnostic toolkit:
  - Paired bootstrap 95% CIs & two-sided paired z/p-values.
  - OOS logit-blend alpha test (fit weight w in [0, 1] on earlier seasons, score held-out).
  - Dual Market-Residual X-Ray: regresses BOTH (market - model) AND (actual - model) onto
    candidate features simultaneously — requiring BOTH to align before promoting any feature
    (prevents chasing market-shading myths that hurt actual OOS accuracy).
  - Exact CRPS for Normal, Negative Binomial, and 50/50 Normal-Gamma prop distributions.
  - Calibration diagnostics: LogLoss, Brier, 10-bin quantile ECE, logistic slope & intercept.
"""
from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.special import expit, logit
from scipy.stats import gamma as gamma_dist, nbinom, norm


def binary_logloss(y: np.ndarray, p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Elementwise binary log-loss."""
    yv = np.asarray(y, dtype=np.float64)
    pv = np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)
    return -(yv * np.log(pv) + (1.0 - yv) * np.log(1.0 - pv))


def paired_bootstrap_diff(
    loss_model: np.ndarray,
    loss_bench: np.ndarray,
    *,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    """Paired difference (model - bench): negative means model beats benchmark."""
    lm = np.asarray(loss_model, dtype=np.float64)
    lb = np.asarray(loss_bench, dtype=np.float64)
    mask = np.isfinite(lm) & np.isfinite(lb)
    d = lm[mask] - lb[mask]
    n = len(d)
    if n < 2:
        return {
            "n": int(n), "model_mean": np.nan, "bench_mean": np.nan,
            "mean_diff": np.nan, "se": np.nan, "t_stat": np.nan,
            "ci_lo": np.nan, "ci_hi": np.nan, "p_two_sided": np.nan,
        }
    mean_d = float(np.mean(d))
    se = float(np.std(d, ddof=1) / math.sqrt(n))
    t_stat = mean_d / max(1e-12, se)
    p_val = float(2.0 * (1.0 - norm.cdf(abs(t_stat))))

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = d[idx].mean(axis=1)
    ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])
    return {
        "n": int(n),
        "model_mean": float(np.mean(lm[mask])),
        "bench_mean": float(np.mean(lb[mask])),
        "mean_diff": mean_d,
        "se": se,
        "t_stat": t_stat,
        "ci_lo": float(ci_lo),
        "ci_hi": float(ci_hi),
        "p_two_sided": p_val,
    }


def fit_oos_logit_blend(
    y_train: np.ndarray,
    p_mod_train: np.ndarray,
    p_mkt_train: np.ndarray,
    y_test: np.ndarray,
    p_mod_test: np.ndarray,
    p_mkt_test: np.ndarray,
) -> dict[str, float]:
    """Fit w in [0, 1] on train seasons: logit(p_blend) = w*logit(p_mod) + (1-w)*logit(p_mkt); score OOS."""
    eps = 1e-5
    zm_tr = logit(np.clip(p_mod_train, eps, 1.0 - eps))
    zk_tr = logit(np.clip(p_mkt_train, eps, 1.0 - eps))

    def obj(w: float) -> float:
        p = expit(w * zm_tr + (1.0 - w) * zk_tr)
        return float(np.mean(binary_logloss(y_train, p)))

    w_opt = float(minimize_scalar(obj, bounds=(0.0, 1.0), method="bounded").x)

    zm_te = logit(np.clip(p_mod_test, eps, 1.0 - eps))
    zk_te = logit(np.clip(p_mkt_test, eps, 1.0 - eps))
    p_blend_te = expit(w_opt * zm_te + (1.0 - w_opt) * zk_te)

    ll_blend = binary_logloss(y_test, p_blend_te)
    ll_mkt = binary_logloss(y_test, p_mkt_test)
    boot = paired_bootstrap_diff(ll_blend, ll_mkt)
    return {
        "w_model": round(w_opt, 4),
        "oos_blend_ll": round(float(np.mean(ll_blend)), 5),
        "oos_market_ll": round(float(np.mean(ll_mkt)), 5),
        "oos_delta_vs_mkt": round(boot["mean_diff"], 5),
        "oos_p_val": round(boot["p_two_sided"], 4),
        "oos_ci_lo": round(boot["ci_lo"], 5),
        "oos_ci_hi": round(boot["ci_hi"], 5),
    }


def _ols_xray_one(residual: np.ndarray, X_raw: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    n, k = X_raw.shape
    mu = X_raw.mean(axis=0)
    sd = np.where(X_raw.std(axis=0) > 1e-8, X_raw.std(axis=0), 1.0)
    Xs = (X_raw - mu) / sd
    X_des = np.column_stack([np.ones(n), Xs])
    reg = np.eye(k + 1) * 1e-5
    reg[0, 0] = 0.0
    xtx_inv = np.linalg.inv(X_des.T @ X_des + reg)
    beta = xtx_inv @ (X_des.T @ residual)
    err = residual - X_des @ beta
    s2 = float(np.sum(err ** 2) / max(1, n - k - 1))
    se = np.sqrt(np.maximum(1e-12, np.diag(xtx_inv) * s2))
    t_stats = beta[1:] / se[1:]
    r_univ = np.array(
        [float(np.corrcoef(Xs[:, j], residual)[0, 1]) if np.std(Xs[:, j]) > 1e-8 else 0.0 for j in range(k)],
        dtype=np.float64,
    )
    r2 = 1.0 - float(np.sum(err ** 2) / max(1e-12, np.sum((residual - residual.mean()) ** 2)))
    return beta[1:], t_stats, r_univ, r2


def dual_market_residual_xray(
    actual: np.ndarray,
    pred: np.ndarray,
    df: pd.DataFrame,
    cols: Sequence[str],
    *,
    market: np.ndarray | None = None,
) -> pd.DataFrame:
    """Dual Market-Residual X-Ray: regresses BOTH (actual - pred) AND (market - pred) on candidate features.

    Flags ``aligned = True`` only when both residuals have the same univariate sign and
    non-trivial actual correlation (preventing features that only chase market shading).
    """
    y_act = np.asarray(actual, dtype=np.float64) - np.asarray(pred, dtype=np.float64)
    X_raw = df[list(cols)].to_numpy(dtype=np.float64)
    mask = np.isfinite(y_act) & np.all(np.isfinite(X_raw), axis=1)
    has_mkt = market is not None
    if has_mkt:
        y_mkt = np.asarray(market, dtype=np.float64) - np.asarray(pred, dtype=np.float64)
        mask &= np.isfinite(y_mkt)
        y_mkt = y_mkt[mask]
    y_act = y_act[mask]
    X_raw = X_raw[mask]
    if len(y_act) <= len(cols) + 10:
        return pd.DataFrame(columns=["feature", "r_act", "t_act", "r_mkt", "t_mkt", "aligned"])

    b_act, t_act, r_act, r2_act = _ols_xray_one(y_act, X_raw)
    if has_mkt:
        b_mkt, t_mkt, r_mkt, r2_mkt = _ols_xray_one(y_mkt, X_raw)
    else:
        b_mkt = np.full(len(cols), np.nan)
        t_mkt = np.full(len(cols), np.nan)
        r_mkt = np.full(len(cols), np.nan)
        r2_mkt = np.nan

    rows = []
    for j, c in enumerate(cols):
        aligned = (
            bool((r_act[j] * r_mkt[j] > 0) and abs(r_act[j]) >= 0.025 and abs(r_mkt[j]) >= 0.03)
            if has_mkt
            else bool(abs(r_act[j]) >= 0.03)
        )
        rows.append({
            "feature": c,
            "beta_act": round(float(b_act[j]), 4),
            "r_act": round(float(r_act[j]), 4),
            "t_act": round(float(t_act[j]), 2),
            "beta_mkt": round(float(b_mkt[j]), 4) if has_mkt else np.nan,
            "r_mkt": round(float(r_mkt[j]), 4) if has_mkt else np.nan,
            "t_mkt": round(float(t_mkt[j]), 2) if has_mkt else np.nan,
            "aligned": aligned,
            "r2_act": round(r2_act, 4),
            "r2_mkt": round(r2_mkt, 4) if has_mkt else np.nan,
        })
    sort_col = "r_act" if not has_mkt else "t_act"
    return pd.DataFrame(rows).sort_values(sort_col, key=np.abs, ascending=False).reset_index(drop=True)


def calibration_diagnostics(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> dict[str, Any]:
    """Compute LogLoss, Brier, 10-bin quantile ECE, and logistic calibration slope & intercept."""
    yv = np.asarray(y, dtype=np.float64)
    pv = np.clip(np.asarray(p, dtype=np.float64), 1e-5, 1.0 - 1e-5)
    mask = np.isfinite(yv) & np.isfinite(pv)
    yv, pv = yv[mask], pv[mask]
    n = len(yv)
    if n < 10:
        return {"n": int(n), "ll": np.nan, "brier": np.nan, "ece": np.nan, "cal_slope": np.nan, "cal_intercept": np.nan}

    ll = float(np.mean(binary_logloss(yv, pv)))
    brier = float(np.mean((yv - pv) ** 2))

    edges = np.quantile(pv, np.linspace(0.0, 1.0, n_bins + 1))
    edges[0] -= 1e-6
    edges[-1] += 1e-6
    ece = 0.0
    for b in range(n_bins):
        m = (pv > edges[b]) & (pv <= edges[b + 1])
        if m.sum() == 0:
            continue
        ece += (float(m.sum()) / n) * abs(float(pv[m].mean()) - float(yv[m].mean()))

    lp = logit(pv)

    def _nll(ab: np.ndarray) -> float:
        q = expit(ab[0] + ab[1] * lp)
        return float(np.mean(binary_logloss(yv, q)))

    res = minimize(_nll, np.array([0.0, 1.0]), method="BFGS")
    cal_int, cal_slope = float(res.x[0]), float(res.x[1])
    return {
        "n": int(n),
        "ll": round(ll, 5),
        "brier": round(brier, 5),
        "ece": round(ece, 5),
        "cal_slope": round(cal_slope, 4),
        "cal_intercept": round(cal_int, 4),
    }


def crps_normal(y: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    """Exact closed-form Continuous Ranked Probability Score for Normal(mu, sd)."""
    yv = np.asarray(y, dtype=np.float64)
    mv = np.asarray(mu, dtype=np.float64)
    sv = np.maximum(1e-4, np.asarray(sd, dtype=np.float64))
    z = (yv - mv) / sv
    return sv * (z * (2.0 * norm.cdf(z) - 1.0) + 2.0 * norm.pdf(z) - 1.0 / math.sqrt(math.pi))


def crps_discrete_cdf(
    y: np.ndarray,
    cdf_fn,
    max_k: int = 85,
) -> np.ndarray:
    """Exact discrete Ranked Probability Score sum_{k=0}^{max_k} (F(k) - 1{y <= k})^2."""
    yv = np.asarray(y, dtype=np.float64)
    ks = np.arange(0, max_k + 1, dtype=np.float64)[:, None]  # (K, 1)
    F = cdf_fn(ks)  # (K, N)
    ind = (yv[None, :] <= ks).astype(np.float64)
    return np.sum((F - ind) ** 2, axis=0)


def crps_nbinom_het(y: np.ndarray, mu: np.ndarray, sd: np.ndarray, max_k: int = 85) -> np.ndarray:
    """Exact discrete CRPS for heteroscedastic Negative Binomial."""
    m = np.maximum(0.05, np.asarray(mu, dtype=np.float64))
    s = np.maximum(0.4, np.asarray(sd, dtype=np.float64))
    var_h = np.maximum(m + 0.35, s * s)
    r = np.clip((m * m) / (var_h - m), 1.2, 80.0)
    p = r / (r + m)
    return crps_discrete_cdf(y, lambda ks: nbinom.cdf(ks, r[None, :], p[None, :]), max_k=max_k)


def crps_nbinom_fixed(y: np.ndarray, mu: np.ndarray, r_val: float, max_k: int = 85) -> np.ndarray:
    """Exact discrete CRPS for global-dispersion Negative Binomial."""
    m = np.maximum(0.05, np.asarray(mu, dtype=np.float64))
    r = float(r_val)
    p = r / (r + m)
    return crps_discrete_cdf(y, lambda ks: nbinom.cdf(ks, r, p[None, :]), max_k=max_k)


def crps_normal_gamma(y: np.ndarray, mu: np.ndarray, sd: np.ndarray, max_k: int = 85) -> np.ndarray:
    """Discrete-grid CRPS for 50/50 Normal + Gamma predictive mixture (same grid as discrete counts)."""
    m = np.maximum(0.05, np.asarray(mu, dtype=np.float64))
    s = np.maximum(0.4, np.asarray(sd, dtype=np.float64))
    shape = np.clip((m / s) ** 2, 0.25, 200.0)
    scale = (s * s) / m

    def _cdf(ks: np.ndarray) -> np.ndarray:
        x = ks + 0.5  # continuity-corrected integer threshold
        return 0.5 * norm.cdf((x - m[None, :]) / s[None, :]) + 0.5 * gamma_dist.cdf(x, a=shape[None, :], scale=scale[None, :])

    return crps_discrete_cdf(y, _cdf, max_k=max_k)
