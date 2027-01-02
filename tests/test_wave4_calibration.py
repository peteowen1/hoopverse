"""Unit tests for Wave 4 NBA calibration & distribution fixes (match_model & player_props).

Verifies:
  1. Chronological expanding OOF mgn_resid_sd / tot_resid_sd >= in-sample SD + graceful tiny-data fallback.
  2. spread_cal_scale / total_cal_scale (default 1.35, configurable via arg or model dict/object)
     and exact Home <-> Away swap symmetry (< 1e-12).
  3. Points head uses Normal distribution + chronological-OOF Power-Law heteroscedastic SD multiplier
     scaling strictly monotonically with pred_mu, and "points" is excluded from DEFAULT_CENTERED_PROPS.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from hoop_py import (
    DEFAULT_CENTERED_PROPS,
    DEFAULT_HONEST_T60_MIN_SEASON,
    DEFAULT_POINTS_PL_SD_A,
    DEFAULT_POINTS_PL_SD_B,
    DEFAULT_SPREAD_CAL_SCALE,
    DEFAULT_TOTAL_CAL_SCALE,
    MIN_FEATS_PRE_LINEUP,
    NBA_MARGIN_FEATS,
    NBA_PROPS,
    NBA_TOTAL_FEATS,
    NBAPropConfig,
    RidgeHead,
    fit_nba_match_model,
    fit_nba_player_prop_models,
    predict_spread_prob,
    predict_total_prob,
)


def _synthetic_match_df(n_seasons: int = 4, games_per_season: int = 160, seed: int = 123) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = n_seasons * games_per_season
    seasons = np.repeat(np.arange(2020, 2020 + n_seasons), games_per_season)
    dates = pd.date_range("2020-10-20", periods=n, freq="D")

    data: dict[str, object] = {
        "game_id": [f"G{i}" for i in range(n)],
        "season": seasons,
        "gdate": dates,
        "phys_total_slow": 224.0 + rng.normal(0.0, 5.0, size=n),
        "rating_se_sum": np.abs(rng.normal(2.5, 0.5, size=n)),
    }
    for col in NBA_MARGIN_FEATS:
        if col == "hca_flag":
            data[col] = np.ones(n, dtype=np.float64)
        elif col == "hca_playoffs":
            data[col] = (rng.random(n) < 0.08).astype(np.float64)
        else:
            data[col] = rng.normal(0.0, 1.0, size=n)
    for col in NBA_TOTAL_FEATS:
        if col not in data:
            if col in ("exp_pace_slow", "exp_pace_fast"):
                data[col] = 99.0 + rng.normal(0.0, 2.5, size=n)
            elif col in ("is_playoffs", "is_play_in"):
                data[col] = (rng.random(n) < 0.08).astype(np.float64)
            else:
                data[col] = rng.normal(0.0, 1.0, size=n)

    df = pd.DataFrame(data)
    df["actual_margin"] = (
        2.5 * df["hca_flag"]
        + 4.0 * df["phys_margin_slow"]
        + 1.5 * df["xrapm_net_diff"]
        + rng.normal(0.0, 13.2, size=n)
    )
    df["actual_total"] = (
        df["phys_total_slow"]
        + 1.8 * df["phys_tot_fast_minus_slow"]
        + 1.2 * df["ref_tot_pts_oe"]
        + rng.normal(0.0, 17.5, size=n)
    )
    df["home_win"] = (df["actual_margin"] > 0.0).astype(np.float64)
    return df


def _synthetic_prop_feat_df(n_rows: int = 800, n_seasons: int = 2, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    seasons = np.repeat(np.arange(2024, 2024 + n_seasons), n_rows // n_seasons)
    if len(seasons) < n_rows:
        seasons = np.concatenate([seasons, np.full(n_rows - len(seasons), 2024 + n_seasons - 1)])
    dates = pd.date_range("2024-01-01", periods=n_rows, freq="6h")

    min_slow = rng.uniform(16.0, 36.0, size=n_rows)
    pts_rate = rng.uniform(0.28, 0.88, size=n_rows)
    true_min = np.clip(min_slow + rng.normal(0.0, 3.8, size=n_rows), 6.0, 44.0)
    mu_pts = true_min * pts_rate
    # Realistic star-scorer heteroscedasticity: higher-scoring players have steeper residual SD
    star_sd = 3.2 * (np.maximum(3.0, mu_pts) / 10.0) ** 0.72
    actual_pts = np.maximum(0.0, mu_pts + rng.normal(0.0, star_sd))

    data: dict[str, object] = {
        "game_id": [f"PG{i}" for i in range(n_rows)],
        "season": seasons,
        "gdate": dates,
        "n_prev_games": np.full(n_rows, 20, dtype=np.int64),
        "pos_bucket": rng.integers(0, 3, size=n_rows),
        "is_starter": (min_slow >= 25.0).astype(np.float64),
        "starter_rate_fast": (min_slow >= 25.0).astype(np.float64),
        "starter_rate_slow": (min_slow >= 25.0).astype(np.float64),
        "min_ewma_fast": min_slow + rng.normal(0.0, 1.0, size=n_rows),
        "min_ewma_opt": min_slow,
        "min_ewma_slow": min_slow,
        "min_ewma_career": min_slow,
        "min_sd_slow": np.full(n_rows, 4.5, dtype=np.float64),
        "minutes": true_min,
        "points": actual_pts,
        "rebounds": np.maximum(0.0, np.round(true_min * 0.18 + rng.normal(0.0, 2.2, size=n_rows))),
        "assists": np.maximum(0.0, np.round(true_min * 0.12 + rng.normal(0.0, 1.8, size=n_rows))),
        "fg3m": np.maximum(0.0, np.round(true_min * 0.05 + rng.normal(0.0, 1.1, size=n_rows))),
    }
    data["pra"] = np.asarray(data["points"]) + np.asarray(data["rebounds"]) + np.asarray(data["assists"])

    # Populate all required numeric feature columns cleanly (single-shot dict -> zero fragmentation warnings)
    for col in set(MIN_FEATS_PRE_LINEUP) | {
        "st_x_blowout", "st_x_playoffs", "st_x_miss_sp_min",
        "pl_x_blowout", "pl_x_playoffs", "pl_x_miss_sp_min",
        "usg_pm_fast", "usg_pm_opt", "usg_pm_slow",
        "expected_pace_slow", "expected_pace_fast", "opp_drtg_slow",
        "pred_team_pts", "pred_abs_margin", "is_home", "is_b2b",
        "away_at_altitude", "is_b2b_altitude", "is_playoffs",
        "phys_pts_pm_fast", "phys_pts_pm_opt", "phys_pts_pm_slow",
        "fga_pm_opt", "fga_pm_slow", "fg3a_pm_fast", "fg3a_pm_opt", "fg3a_pm_slow",
        "fta_pm_slow", "fg2_pct_shrunk", "fg3_pct_shrunk", "ft_pct_shrunk",
        "pts_luck_resid", "opp_efg_def", "opp_ftr_def", "opp_orb_def", "opp_tov_def",
        "foul_pm_slow", "pbp_shoot_oe_pm", "pbp_create_pm", "pbp_play_pm", "pbp_reb_pm",
        "pbp_epv_pm", "xrapm_off", "opp_active_xrapm_def", "usg_share_active",
        "pts_share_active", "cons_pts_anchor", "age_at_game", "opp_hustle_def",
        "pair_out_pts_boost", "pair_out_reb_boost", "pair_out_ast_boost", "pair_out_min_boost",
        "oreb_pm_slow", "dreb_pm_slow", "missing_same_pos_reb", "missing_same_pos_ast",
        "missing_same_pos_fg3a", "reb_share_active", "ast_share_active", "fg3a_share_active",
        "hustle_boxout_pm", "cons_reb_anchor", "cons_ast_anchor", "height_in",
        "team_ortg_slow", "phys_fg3m_pm_fast", "phys_fg3m_pm_opt", "phys_fg3m_pm_slow",
    }:
        if col not in data:
            data[col] = np.zeros(n_rows, dtype=np.float64)

    for prop, base_rate, base_sd in (
        ("points", pts_rate, 4.8),
        ("rebounds", np.full(n_rows, 0.18), 2.4),
        ("assists", np.full(n_rows, 0.12), 1.9),
        ("fg3m", np.full(n_rows, 0.05), 1.2),
        ("pra", pts_rate + 0.30, 6.2),
    ):
        data[f"{prop}_rate_fast"] = base_rate
        data[f"{prop}_rate_opt"] = base_rate
        data[f"{prop}_rate_slow"] = base_rate
        data[f"{prop}_rate_career"] = base_rate
        data[f"{prop}_raw_slow"] = min_slow * base_rate
        data[f"{prop}_hist_sd"] = np.full(n_rows, base_sd, dtype=np.float64)
        data[f"{prop}_opp_allow"] = np.zeros(n_rows, dtype=np.float64)
        data[f"{prop}_opp_pos_allow"] = np.zeros(n_rows, dtype=np.float64)
    data["phys_pts_pm_fast"] = pts_rate
    data["phys_pts_pm_opt"] = pts_rate
    data["phys_pts_pm_slow"] = pts_rate
    return pd.DataFrame(data)


def test_match_model_chronological_oof_sd_and_tiny_fallback() -> None:
    mdf = _synthetic_match_df(n_seasons=4, games_per_season=160, seed=123)
    mm = fit_nba_match_model(mdf, train_max_season=2023, train_min_season=2020)

    assert mm.mgn_in_sample_sd is not None
    assert mm.tot_in_sample_sd is not None
    assert mm.mgn_resid_sd >= mm.mgn_in_sample_sd
    assert mm.tot_resid_sd >= mm.tot_in_sample_sd
    assert mm.spread_cal_scale == DEFAULT_SPREAD_CAL_SCALE == 1.35
    assert mm.total_cal_scale == DEFAULT_TOTAL_CAL_SCALE == 1.35
    assert DEFAULT_HONEST_T60_MIN_SEASON == 2020

    # Tiny synthetic dataset falls back gracefully to in-sample SD without failing
    tiny = mdf.head(40).copy()
    mm_tiny = fit_nba_match_model(tiny, train_max_season=2023)
    assert np.isfinite(mm_tiny.mgn_resid_sd) and mm_tiny.mgn_resid_sd >= 8.0
    assert np.isfinite(mm_tiny.tot_resid_sd) and mm_tiny.tot_resid_sd >= 10.0
    assert mm_tiny.wp_cal_scale == 1.0

    # Chronological OOF wp_cal_scale must NOT suffer from in-sample shrinkage (noise-heavy DGP stays >= 0.90)
    assert 0.90 <= mm.wp_cal_scale <= 1.35
    # Exact neutral-site symmetry preserved under OOF wp_cal_scale (pred_margin=0 -> p_home_win=0.500000)
    zero_row = mdf.iloc[[0]].copy()
    for c in NBA_MARGIN_FEATS:
        zero_row[c] = 0.0
    pf_zero = mm.predict_full(zero_row)
    assert abs(float(pf_zero["pred_margin"].iloc[0])) < 1e-12
    assert abs(float(pf_zero["p_home_win"].iloc[0]) - 0.5) < 1e-12


def test_spread_and_total_cal_scale_symmetry_and_overrides() -> None:
    # Exact Home <-> Away swap symmetry (< 1e-12) across default 1.35x, explicit 1.0x, and dict/model overrides
    for margin in (-14.5, -6.2, -1.5, 0.0, 3.7, 9.8, 18.0):
        for hc in (-10.5, -4.5, -0.5, 0.0, 3.5, 8.5):
            p_fwd = predict_spread_prob(margin, 13.8, hc)
            p_rev = predict_spread_prob(-margin, 13.8, -hc)
            assert abs((p_fwd + p_rev) - 1.0) < 1e-12

            p_fwd_u = predict_spread_prob(margin, 13.8, hc, clip_bounds=(1e-4, 1.0 - 1e-4))
            p_rev_u = predict_spread_prob(-margin, 13.8, -hc, clip_bounds=(1e-4, 1.0 - 1e-4))
            assert abs((p_fwd_u + p_rev_u) - 1.0) < 1e-12

    # 1.35x calibration shrinks edge probabilities toward 0.50 compared to raw 1.0x
    p_cal = predict_spread_prob(6.0, 13.5, -1.5)
    p_raw = predict_spread_prob(6.0, 13.5, -1.5, spread_cal_scale=1.0)
    p_dict = predict_spread_prob(6.0, 13.5, -1.5, model={"spread_cal_scale": 1.0})
    assert 0.5 < p_cal < p_raw
    assert abs(p_raw - p_dict) < 1e-12

    # Totals calibration default 1.35x vs explicit 1.0x and mirror symmetry around pred_total
    t_cal = predict_total_prob(230.0, 18.0, 222.5)
    t_raw = predict_total_prob(230.0, 18.0, 222.5, total_cal_scale=1.0)
    t_dict = predict_total_prob(230.0, 18.0, 222.5, model={"total_cal_scale": 1.0})
    assert 0.5 < t_cal < t_raw
    assert abs(t_raw - t_dict) < 1e-12
    for delta in (0.0, 2.5, 7.5, 15.0):
        p_hi = predict_total_prob(226.0, 18.0, 226.0 + delta, clip_bounds=(1e-4, 1.0 - 1e-4))
        p_lo = predict_total_prob(226.0, 18.0, 226.0 - delta, clip_bounds=(1e-4, 1.0 - 1e-4))
        assert abs((p_hi + p_lo) - 1.0) < 1e-12


def test_points_normal_head_centering_and_power_law_sd_monotonic() -> None:
    # 1. "points" removed from DEFAULT_CENTERED_PROPS to stop bench-skewed c60 star-line drag
    assert "points" not in DEFAULT_CENTERED_PROPS
    assert DEFAULT_CENTERED_PROPS == ("rebounds", "fg3m", "pra")

    # 2. Power-Law SD multiplier scales strictly monotonically with pred_mu (>= 3.0)
    probe_head = RidgeHead(
        coef=np.zeros(1),
        intercept=15.0,
        feat_mu=np.zeros(1),
        feat_sd=np.ones(1),
        resid_sd=5.0,
        dist_type="normal",
        pl_sd_a=DEFAULT_POINTS_PL_SD_A,
        pl_sd_b=DEFAULT_POINTS_PL_SD_B,
    )
    grid = np.array([5.0, 10.0, 15.0, 22.0, 30.0, 40.0], dtype=np.float64)
    mults = probe_head.power_law_sd_multiplier(grid)
    assert np.all(np.diff(mults) > 0.0), f"Expected strictly increasing Power-Law SD multiplier: {mults}"
    # Clamping below min_mu=3.0 keeps multiplier identical for mu <= 3.0
    m_low = probe_head.power_law_sd_multiplier(np.array([0.5, 2.0, 3.0]))
    assert abs(m_low[0] - m_low[2]) < 1e-12 and abs(m_low[1] - m_low[2]) < 1e-12

    # 3. Full fit_nba_player_prop_models verifies Normal head on points & fitted Power-Law SD
    feat_df = _synthetic_prop_feat_df(n_rows=800, n_seasons=2, seed=42)
    fast_cfg = NBAPropConfig(use_lgbm=False, use_catboost=False)
    models = fit_nba_player_prop_models(feat_df, train_max_season=2025, config=fast_cfg, mode="pre_lineup")

    pts_head = models.stat_heads["points"]
    assert pts_head.dist_type == "normal"
    assert models.stat_heads["pra"].dist_type == "normal_gamma"
    for p in ("rebounds", "assists", "fg3m"):
        assert models.stat_heads[p].dist_type == "nbinom_het"
    assert pts_head.pl_sd_b > 0.0
    fit_mults = pts_head.power_law_sd_multiplier(grid)
    assert np.all(np.diff(fit_mults) > 0.0), f"Expected strictly increasing fitted Power-Law SD multiplier: {fit_mults}"

    pf = models.predict_frame(feat_df.tail(50))
    assert np.all(np.isfinite(pf["pred_points"].to_numpy()))
    assert np.all(np.isfinite(pf["pred_points_sd"].to_numpy()))
    assert (pf["pred_points_sd"].to_numpy() > 0.45).all()

    # 4. Tiny dataset falls back gracefully to pre-holdout-verified defaults
    tiny_models = fit_nba_player_prop_models(feat_df.head(120), train_max_season=2025, config=fast_cfg, mode="pre_lineup")
    assert tiny_models.stat_heads["points"].pl_sd_a == DEFAULT_POINTS_PL_SD_A
    assert tiny_models.stat_heads["points"].pl_sd_b == DEFAULT_POINTS_PL_SD_B
