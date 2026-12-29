"""Data-Driven Empirical-Bayes Basketball Skill Models (NBA & WNBA):
  1. DerSimonian-Laird Empirical-Bayes k_prior = sigma_w^2 / tau_b^2 (zero hand-tuned k).
  2. xShot Zone Finishing Skill (Rim / Non-Rim 2PT / Corner 3 / Above-Break 3) on player-blind xpts_geo.
  3. Zero-Double-Counted Joint (Shooter + Passer) Assisted Shot-Quality Creation Ridge.
  4. Exact 5-on-5 Off-Ball Spacing/Gravity (Off xPts-RAPM) & Defensive Shot-Quality Deterrence
     (Def xPts-DRAPM) with exact conservation: Raw_Pts_RAPM = xPts_RAPM + Conversion_Residual_RAPM.

Every model is 100% market-free, strictly causal when fit <= max_season, and supports both NBA and WNBA.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import cg

from .constants import get_league_config


def estimate_eb_k_prior(
    group_means: np.ndarray,
    group_n: np.ndarray,
    within_var: float,
    *,
    min_k: float = 10.0,
    max_k: float = 2000.0,
) -> dict[str, float]:
    """DerSimonian-Laird Empirical-Bayes shrinkage constant k_prior = sigma_w^2 / tau_b^2.

    Estimates true between-player talent variance tau_b^2 directly from weighted group dispersion
    minus sampling noise (G - 1) * sigma_w^2 — zero hand-picked shrinkage constants!
    """
    m = np.asarray(group_means, dtype=np.float64)
    n = np.asarray(group_n, dtype=np.float64)
    ok = np.isfinite(m) & np.isfinite(n) & (n > 0.0)
    m, n = m[ok], n[ok]
    g = len(m)
    sw2 = max(1e-8, float(within_var))
    if g < 5 or float(np.sum(n)) <= 0.0:
        return {"k_prior": 100.0, "sigma_w2": sw2, "tau_b2": sw2 / 100.0, "n_groups": int(g)}

    n_tot = float(np.sum(n))
    grand_mean = float(np.sum(n * m) / n_tot)
    q_stat = float(np.sum(n * (m - grand_mean) ** 2))
    c_denom = max(1e-8, n_tot - float(np.sum(n * n)) / n_tot)
    tau_b2 = max(sw2 / max_k, (q_stat - (g - 1.0) * sw2) / c_denom)
    k_prior = float(np.clip(sw2 / tau_b2, min_k, max_k))
    return {
        "k_prior": round(k_prior, 2),
        "sigma_w2": round(sw2, 6),
        "tau_b2": round(tau_b2, 6),
        "grand_mean": round(grand_mean, 6),
        "n_groups": int(g),
    }


def fit_xshot_eb_finishing_ratings(
    shots_df: pd.DataFrame,
    xpts_geo: np.ndarray,
    *,
    max_season: int | None = None,
    min_season: int | None = None,
    season_half_life: float = 2.0,
) -> tuple[pd.DataFrame, dict[str, dict[str, float]]]:
    """Fit DerSimonian-Laird Empirical-Bayes shooting finishing skill overall & by 4 court zones.

    Zones:
      - ``rim``: is_rim == 1
      - ``mid2``: is_three == 0 & is_rim == 0
      - ``corner3``: is_three == 1 & is_corner_3 == 1
      - ``ab3``: is_three == 1 & is_corner_3 == 0
    Returns (player_table, eb_params_by_zone).
    """
    df = shots_df.copy()
    df["xpts_geo"] = np.asarray(xpts_geo, dtype=np.float64)
    if max_season is not None:
        df = df[df["season"] <= max_season]
    if min_season is not None:
        df = df[df["season"] >= min_season]
    df = df.dropna(subset=["shooter_player_id", "actual_shot_pts", "xpts_geo"]).copy()
    if df.empty:
        return pd.DataFrame(), {}

    df["shooter_player_id"] = df["shooter_player_id"].astype(str)
    df["pts_oe"] = df["actual_shot_pts"].to_numpy(float) - df["xpts_geo"].to_numpy(float)

    ref_szn = float(df["season"].max())
    df["w"] = 0.5 ** (np.maximum(0.0, ref_szn - df["season"].to_numpy(float)) / float(season_half_life))

    is3 = df["is_three"].to_numpy(float) > 0.5
    isr = df["is_rim"].to_numpy(float) > 0.5
    isc3 = (df["is_corner_3"].to_numpy(float) > 0.5) if "is_corner_3" in df.columns else np.zeros(len(df), dtype=bool)
    zone_masks = {
        "all": np.ones(len(df), dtype=bool),
        "rim": (~is3) & isr,
        "mid2": (~is3) & (~isr),
        "corner3": is3 & isc3,
        "ab3": is3 & (~isc3),
    }

    eb_meta: dict[str, dict[str, float]] = {}
    base = df.groupby("shooter_player_id", as_index=False).agg(
        fga_total=("pts_oe", "size"),
        fga_w=("w", "sum"),
        raw_pts_oe_total=("pts_oe", "sum"),
        mean_xpts_geo=("xpts_geo", "mean"),
    )

    for zname, msk in zone_masks.items():
        sub = df[msk]
        if len(sub) < 100:
            eb_meta[zname] = {"k_prior": 150.0, "sigma_w2": 1.0, "tau_b2": 0.0067, "n_groups": 0}
            base[f"fga_{zname}"] = 0
            base[f"xshot_oe_{zname}"] = 0.0
            continue

        # Within-player residual variance (unbiased across players with >= 20 shots in zone)
        sub_g = sub.groupby("shooter_player_id", as_index=False).agg(
            n_raw=("pts_oe", "size"),
            n_w=("w", "sum"),
            w_sum_oe=("pts_oe", lambda s: float(np.sum(s * sub.loc[s.index, "w"]))),
            var_oe=("pts_oe", "var"),
        )
        sub_g["mean_oe"] = sub_g["w_sum_oe"] / np.maximum(1e-8, sub_g["n_w"])
        elig = sub_g[sub_g["n_raw"] >= 20]
        if len(elig) >= 10:
            sigma_w2 = float(np.average(elig["var_oe"].fillna(1.0), weights=elig["n_raw"] - 1.0))
        else:
            sigma_w2 = float(np.var(sub["pts_oe"].to_numpy(float)))

        # Estimate DerSimonian-Laird k_prior strictly on unweighted shot counts (true sampling variance = sigma_w2 / n)
        g_unw = sub.groupby("shooter_player_id", as_index=False).agg(
            n_u=("pts_oe", "size"),
            m_u=("pts_oe", "mean"),
        )
        eb = estimate_eb_k_prior(g_unw["m_u"].to_numpy(float), g_unw["n_u"].to_numpy(float), sigma_w2)
        eb_meta[zname] = eb
        k_p = eb["k_prior"]
        prior_m = eb["grand_mean"]

        sub_g[f"fga_{zname}"] = sub_g["n_raw"].astype(int)
        sub_g[f"xshot_oe_{zname}"] = (sub_g["w_sum_oe"] + k_p * prior_m) / (sub_g["n_w"] + k_p)
        base = base.merge(
            sub_g[["shooter_player_id", f"fga_{zname}", f"xshot_oe_{zname}"]],
            on="shooter_player_id",
            how="left",
        )
        base[f"fga_{zname}"] = base[f"fga_{zname}"].fillna(0).astype(int)
        base[f"xshot_oe_{zname}"] = base[f"xshot_oe_{zname}"].fillna(prior_m)

    base = base.rename(columns={"shooter_player_id": "athlete_id"})
    return base.sort_values("xshot_oe_all", ascending=False).reset_index(drop=True), eb_meta


def fit_joint_shooter_passer_shot_quality(
    shots_df: pd.DataFrame,
    xpts_geo: np.ndarray,
    *,
    max_season: int | None = None,
    min_season: int | None = None,
    lam_shooter: float = 80.0,
    lam_passer: float = 80.0,
    season_half_life: float = 2.0,
) -> pd.DataFrame:
    """Zero-Double-Counted Joint (Shooter + Passer) Assisted Shot-Quality Creation Ridge.

    Solves on assisted shots (where both shooter and assister are recorded, immune to made-shot
    outcome selection bias because the target is strictly pre-release geometric ``xpts_geo``!):
        xpts_geo - mu_ast ~ beta_shooter[s] + beta_passer[p]
    with zero-centered passer & shooter effects so a passer feeding a rim-running center doesn't
    steal the center's shot-diet baseline (and vice-versa!).
    """
    df = shots_df.copy()
    df["xpts_geo"] = np.asarray(xpts_geo, dtype=np.float64)
    if max_season is not None:
        df = df[df["season"] <= max_season]
    if min_season is not None:
        df = df[df["season"] >= min_season]

    if "assist_player_id" not in df.columns:
        return pd.DataFrame(columns=["athlete_id", "n_assists", "passer_sq_created", "passer_sq_raw", "passer_total_sq_val"])

    ast = df[(df["is_assisted"] > 0.5) & df["assist_player_id"].notna() & df["shooter_player_id"].notna()].copy()
    ast["shooter_player_id"] = ast["shooter_player_id"].astype(str)
    ast["assist_player_id"] = ast["assist_player_id"].astype(str)
    ast = ast[(ast["assist_player_id"] != "") & (ast["assist_player_id"] != "nan") & (ast["assist_player_id"] != "None")]
    if len(ast) < 200:
        return pd.DataFrame(columns=["athlete_id", "n_assists", "passer_sq_created", "passer_sq_raw", "passer_total_sq_val"])

    ref_szn = float(ast["season"].max())
    w = 0.5 ** (np.maximum(0.0, ref_szn - ast["season"].to_numpy(float)) / float(season_half_life))
    y_raw = ast["xpts_geo"].to_numpy(float)
    mu_ast = float(np.average(y_raw, weights=w))
    y = y_raw - mu_ast

    sh_ids, sh_idx = np.unique(ast["shooter_player_id"].to_numpy(), return_inverse=True)
    pa_ids, pa_idx = np.unique(ast["assist_player_id"].to_numpy(), return_inverse=True)
    n_sh, n_pa = len(sh_ids), len(pa_ids)
    n_obs = len(ast)

    rows = np.concatenate([np.arange(n_obs), np.arange(n_obs)])
    cols = np.concatenate([sh_idx, n_sh + pa_idx])
    sw = np.sqrt(w)
    vals = np.concatenate([sw, sw])
    X = coo_matrix((vals, (rows, cols)), shape=(n_obs, n_sh + n_pa)).tocsr()

    reg = np.concatenate([np.full(n_sh, lam_shooter), np.full(n_pa, lam_passer)])
    XtX = (X.T @ X).tocsc()
    XtX.setdiag(XtX.diagonal() + reg)
    Xty = X.T @ (sw * y)
    beta, _ = cg(XtX, Xty, rtol=1e-6, maxiter=400)

    b_passer = beta[n_sh:]
    # Zero-center passer effects weighted by assist volume
    pa_counts = np.bincount(pa_idx, minlength=n_pa).astype(float)
    pa_w = np.bincount(pa_idx, weights=w, minlength=n_pa)
    b_passer = b_passer - float(np.sum(pa_w * b_passer) / max(1e-8, np.sum(pa_w)))
    raw_sq = np.bincount(pa_idx, weights=w * y, minlength=n_pa) / np.maximum(1e-8, pa_w)

    out = pd.DataFrame({
        "athlete_id": pa_ids,
        "n_assists": pa_counts.astype(int),
        "n_assists_w": np.round(pa_w, 1),
        "passer_sq_created": np.round(b_passer, 5),      # joint shooter-adjusted xPts/assist above avg
        "passer_sq_raw": np.round(raw_sq, 5),
        "passer_total_sq_val": np.round(b_passer * pa_w, 2),
    })
    return out.sort_values("passer_sq_created", ascending=False).reset_index(drop=True)


def fit_spacing_gravity_and_deterrence(
    stints_df: pd.DataFrame,
    *,
    max_season: int | None = None,
    min_season: int | None = None,
    lam_off: float = 2800.0,
    lam_def: float = 2800.0,
    season_half_life: float = 2.0,
    league: str = "nba",
) -> pd.DataFrame:
    """Exact 5-on-5 Off-Ball Spacing/Gravity (xPts ORAPM) & Defensive Shot-Quality Deterrence (xPts DRAPM).

    Decomposes every stint's points per 100 possessions cleanly with ZERO double-counting:
        Raw_Pts_100 = xPts_Geo_100 + Conversion_Resid_100
    Solving the exact same 10-man sparse-CG Ridge on both targets yields:
      - ``gravity_xpts_off``: Extra expected shot quality (pts/100 poss) a player's on-court presence
        creates for the 5-man offense (Curry/Jokic spacing & shot-diet creation!).
      - ``deterrence_xpts_def``: Expected shot quality prevented (pts/100 poss, positive = better defense!)
        by forcing tougher opponent shot locations/types (Wembanyama/Gobert rim deterrence!).
      - ``conv_resid_off`` / ``conv_resid_def``: Pure shot-making & shot-contesting residual over xPts.
    """
    st = stints_df.copy()
    if max_season is not None:
        st = st[st["season"] <= max_season]
    if min_season is not None:
        st = st[st["season"] >= min_season]
    st = st[(st["home_poss"] > 0.25) & (st["away_poss"] > 0.25)].copy()
    if st.empty or "home_xpts" not in st.columns:
        return pd.DataFrame()

    ref_szn = float(st["season"].max())
    szn_w = 0.5 ** (np.maximum(0.0, ref_szn - st["season"].to_numpy(float)) / float(season_half_life))

    h_cols = ["h1", "h2", "h3", "h4", "h5"]
    a_cols = ["a1", "a2", "a3", "a4", "a5"]
    all_ids = np.unique(np.concatenate([st[c].astype(str).to_numpy() for c in h_cols + a_cols]))
    id_map = {pid: i for i, pid in enumerate(all_ids)}
    n_p = len(all_ids)

    h_idx = np.column_stack([st[c].astype(str).map(id_map).to_numpy(np.int32) for c in h_cols])
    a_idx = np.column_stack([st[c].astype(str).map(id_map).to_numpy(np.int32) for c in a_cols])
    n_st = len(st)

    # Stack home-offense vs away-defense and away-offense vs home-defense into 2 * n_st observations
    off_idx = np.vstack([h_idx, a_idx])
    def_idx = np.vstack([a_idx, h_idx])
    poss = np.concatenate([st["home_poss"].to_numpy(float), st["away_poss"].to_numpy(float)])
    w_obs = np.concatenate([szn_w, szn_w]) * poss
    hca_sign = np.concatenate([np.where(st["neutral_site"].astype(bool), 0.0, 1.0), np.where(st["neutral_site"].astype(bool), 0.0, -1.0)])

    y_xpts = np.concatenate([
        100.0 * st["home_xpts"].to_numpy(float) / st["home_poss"].to_numpy(float),
        100.0 * st["away_xpts"].to_numpy(float) / st["away_poss"].to_numpy(float),
    ])
    y_raw = np.concatenate([
        100.0 * st["home_pts"].to_numpy(float) / st["home_poss"].to_numpy(float),
        100.0 * st["away_pts"].to_numpy(float) / st["away_poss"].to_numpy(float),
    ])
    y_conv = y_raw - y_xpts

    # Mean-center targets
    y_xpts_c = y_xpts - float(np.average(y_xpts, weights=w_obs))
    y_conv_c = y_conv - float(np.average(y_conv, weights=w_obs))

    n_obs = 2 * n_st
    sw = np.sqrt(w_obs)
    # Build sparse design matrix: [off (0..n_p-1), def (n_p..2*n_p-1), hca (2*n_p)]
    row_base = np.repeat(np.arange(n_obs, dtype=np.int32), 5)
    sw_rep = np.repeat(sw, 5)
    rows = np.concatenate([row_base, row_base, np.arange(n_obs, dtype=np.int32)])
    cols = np.concatenate([off_idx.ravel(), n_p + def_idx.ravel(), np.full(n_obs, 2 * n_p, dtype=np.int32)])
    vals = np.concatenate([sw_rep, -sw_rep, sw * hca_sign])  # def coef positive = prevents opponent points!
    X = coo_matrix((vals, (rows, cols)), shape=(n_obs, 2 * n_p + 1)).tocsr()

    reg = np.concatenate([np.full(n_p, lam_off), np.full(n_p, lam_def), np.array([10.0])])
    XtX = (X.T @ X).tocsc()
    XtX.setdiag(XtX.diagonal() + reg)

    beta_xpts, _ = cg(XtX, X.T @ (sw * y_xpts_c), rtol=1e-6, maxiter=500)
    beta_conv, _ = cg(XtX, X.T @ (sw * y_conv_c), rtol=1e-6, maxiter=500)

    # Weighted possessions per player for filtering / reporting
    poss_off_w = np.bincount(off_idx.ravel(), weights=np.repeat(w_obs, 5), minlength=n_p)
    poss_off_raw = np.bincount(off_idx.ravel(), weights=np.repeat(poss, 5), minlength=n_p)

    g_off = beta_xpts[:n_p]
    d_def = beta_xpts[n_p : 2 * n_p]
    c_off = beta_conv[:n_p]
    c_def = beta_conv[n_p : 2 * n_p]

    out = pd.DataFrame({
        "athlete_id": all_ids,
        "poss_off_raw": np.round(poss_off_raw, 1),
        "poss_off_w": np.round(poss_off_w, 1),
        "gravity_xpts_off": np.round(g_off, 3),
        "deterrence_xpts_def": np.round(d_def, 3),
        "xpts_net": np.round(g_off + d_def, 3),
        "conv_resid_off": np.round(c_off, 3),
        "conv_resid_def": np.round(c_def, 3),
        "raw_rapm_off": np.round(g_off + c_off, 3),
        "raw_rapm_def": np.round(d_def + c_def, 3),
        "raw_rapm_net": np.round(g_off + c_off + d_def + c_def, 3),
    })
    return out.sort_values("xpts_net", ascending=False).reset_index(drop=True)
