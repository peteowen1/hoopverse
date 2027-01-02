"""Comprehensive unit & E2E tests for hoop_py v2.

Covers:
  - Strict zero-leakage causality (< game_date)
  - All-Star/non-NBA-30 filtering & Dean Oliver 48-min OT-normalized possessions
  - Position-aware injury redistribution & healthy coach's-decision DNP filtering
  - Match model strict orientation symmetry (neutral equal teams -> exact 0.0 / 0.50)
  - Dual-track lineup parity (T-24h pre_lineup completely invariant to post-hoc starter flag)
  - Normal & Negative Binomial probability monotonicity + spread/total helpers
  - Live upcoming slate scorer with injury override injection
  - Real NBA 2026-2027 locked OOS gate (point + probabilistic + match metrics)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hoop_py import (
    NBA_CACHE_DIR,
    NBAPropConfig,
    append_shadow_slate_log,
    build_causal_nba_player_features,
    build_causal_player_impact_and_roster,
    build_causal_team_ratings,
    build_nba_match_features,
    clean_team_box,
    evaluate_nba_match_oos,
    evaluate_nba_player_props_oos,
    fit_nba_match_model,
    fit_nba_player_prop_models,
    generate_oof_match_predictions,
    load_nba_cache,
    parse_official_nba_injury_pdf_text,
    predict_over_prob,
    predict_spread_prob,
    predict_total_prob,
    score_upcoming_nba_slate,
)


def _synthetic_nba() -> pd.DataFrame:
    rows = []
    dates = ["2025-01-01", "2025-01-03", "2025-01-05", "2025-01-06"]
    for i, gd in enumerate(dates, 1):
        gid = f"G{i}"
        # Star Guard sits out injured on Game 4 -> Guard2 sees same-pos missing, Center1 sees other-pos missing!
        rows.append({
            "game_id": gid, "season": 2025, "season_type": 2, "game_date": gd,
            "athlete_id": "STAR_G", "athlete_display_name": "Star Guard",
            "athlete_position_abbreviation": "PG",
            "team_abbreviation": "BOS", "opponent_team_abbreviation": "DEN", "home_away": "away",
            "starter": True, "did_not_play": (i == 4), "reason": "LEFT ANKLE SPRAIN" if i == 4 else "",
            "minutes": 0.0 if i == 4 else 36.0,
            "points": 0.0 if i == 4 else 28.0, "rebounds": 0.0 if i == 4 else 7.0,
            "offensive_rebounds": 0.0 if i == 4 else 1.0, "defensive_rebounds": 0.0 if i == 4 else 6.0,
            "assists": 0.0 if i == 4 else 6.0, "steals": 0.0 if i == 4 else 1.0, "blocks": 0.0,
            "three_point_field_goals_made": 0.0 if i == 4 else 3.0,
            "three_point_field_goals_attempted": 0.0 if i == 4 else 8.0,
            "field_goals_made": 0.0 if i == 4 else 10.0,
            "field_goals_attempted": 0.0 if i == 4 else 20.0,
            "free_throws_made": 0.0 if i == 4 else 5.0,
            "free_throws_attempted": 0.0 if i == 4 else 6.0,
            "turnovers": 0.0 if i == 4 else 3.0, "fouls": 2.0, "plus_minus": 8.0,
        })
        rows.append({
            "game_id": gid, "season": 2025, "season_type": 2, "game_date": gd,
            "athlete_id": "G2", "athlete_display_name": "Guard Two",
            "athlete_position_abbreviation": "SG",
            "team_abbreviation": "BOS", "opponent_team_abbreviation": "DEN", "home_away": "away",
            "starter": True, "did_not_play": False, "reason": "", "minutes": 32.0,
            "points": 18.0, "rebounds": 4.0, "offensive_rebounds": 1.0, "defensive_rebounds": 3.0,
            "assists": 5.0, "steals": 1.0, "blocks": 0.0,
            "three_point_field_goals_made": 2.0, "three_point_field_goals_attempted": 6.0,
            "field_goals_made": 7.0, "field_goals_attempted": 14.0,
            "free_throws_made": 2.0, "free_throws_attempted": 3.0,
            "turnovers": 2.0, "fouls": 2.0, "plus_minus": 5.0,
        })
        rows.append({
            "game_id": gid, "season": 2025, "season_type": 2, "game_date": gd,
            "athlete_id": "C1", "athlete_display_name": "Center One",
            "athlete_position_abbreviation": "C",
            "team_abbreviation": "BOS", "opponent_team_abbreviation": "DEN", "home_away": "away",
            "starter": True, "did_not_play": False, "reason": "", "minutes": 30.0,
            "points": 14.0, "rebounds": 11.0, "offensive_rebounds": 3.0, "defensive_rebounds": 8.0,
            "assists": 2.0, "steals": 0.0, "blocks": 2.0,
            "three_point_field_goals_made": 0.0, "three_point_field_goals_attempted": 1.0,
            "field_goals_made": 6.0, "field_goals_attempted": 10.0,
            "free_throws_made": 2.0, "free_throws_attempted": 3.0,
            "turnovers": 1.0, "fouls": 3.0, "plus_minus": 4.0,
        })
        # Deep bench player with COACH'S DECISION DNP on every game -> must NOT inflate missing minutes!
        rows.append({
            "game_id": gid, "season": 2025, "season_type": 2, "game_date": gd,
            "athlete_id": "BENCH_CD", "athlete_display_name": "Coach DNP Bench",
            "athlete_position_abbreviation": "SG",
            "team_abbreviation": "BOS", "opponent_team_abbreviation": "DEN", "home_away": "away",
            "starter": False, "did_not_play": True, "reason": "COACH'S DECISION", "minutes": 0.0,
            "points": 0.0, "rebounds": 0.0, "offensive_rebounds": 0.0, "defensive_rebounds": 0.0,
            "assists": 0.0, "steals": 0.0, "blocks": 0.0,
            "three_point_field_goals_made": 0.0, "three_point_field_goals_attempted": 0.0,
            "field_goals_made": 0.0, "field_goals_attempted": 0.0,
            "free_throws_made": 0.0, "free_throws_attempted": 0.0,
            "turnovers": 0.0, "fouls": 0.0, "plus_minus": 0.0,
        })
    return pd.DataFrame(rows)


def test_strict_causality_teammate_out_and_b2b_altitude() -> None:
    pb = _synthetic_nba()
    f1 = build_causal_nba_player_features(pb)
    pb_mut = pb.copy()
    pb_mut.loc[pb_mut["game_id"] == "G4", "points"] = 99.0
    pb_mut.loc[pb_mut["game_id"] == "G4", "rebounds"] = 30.0
    f2 = build_causal_nba_player_features(pb_mut)

    g4_g2_1 = f1[(f1["game_id"] == "G4") & (f1["athlete_id"] == "G2")].iloc[0]
    g4_g2_2 = f2[(f2["game_id"] == "G4") & (f2["athlete_id"] == "G2")].iloc[0]
    g4_c1 = f1[(f1["game_id"] == "G4") & (f1["athlete_id"] == "C1")].iloc[0]

    assert g4_g2_1["points_rate_fast"] == g4_g2_2["points_rate_fast"]
    assert g4_g2_1["phys_pts_pm_fast"] == g4_g2_2["phys_pts_pm_fast"]
    # Game 4 is Jan 6 after Jan 5 -> B2B at Denver altitude + STAR_G out!
    assert g4_g2_1["is_b2b"] == 1.0
    assert g4_g2_1["away_at_altitude"] == 1.0
    assert g4_g2_1["is_b2b_altitude"] == 1.0
    # Position-aware redistribution: SG sees PG out as same-pos, C sees PG out as other-pos!
    assert g4_g2_1["missing_same_pos_min"] >= 20.0
    assert g4_g2_1["missing_same_pos_usg"] > 10.0
    assert g4_c1["missing_same_pos_min"] == 0.0
    assert g4_c1["missing_other_pos_min"] >= 20.0


def test_clean_team_box_excludes_allstar_and_computes_oliver_poss() -> None:
    tb = pd.DataFrame([
        # Valid OT NBA game (status_period=5 -> 53 min)
        {
            "game_id": "100", "season": 2025, "season_type": 2, "game_date": "2025-02-10",
            "team_abbreviation": "BOS", "opponent_team_abbreviation": "DEN", "team_home_away": "home",
            "team_score": 120, "opponent_team_score": 115,
            "field_goals_made": 44, "field_goals_attempted": 92,
            "three_point_field_goals_made": 15, "three_point_field_goals_attempted": 40,
            "free_throws_made": 17, "free_throws_attempted": 22,
            "offensive_rebounds": 10, "defensive_rebounds": 36, "total_rebounds": 46,
            "turnovers": 12, "total_turnovers": 13, "sc_poss": 12.0,
        },
        {
            "game_id": "100", "season": 2025, "season_type": 2, "game_date": "2025-02-10",
            "team_abbreviation": "DEN", "opponent_team_abbreviation": "BOS", "team_home_away": "away",
            "team_score": 115, "opponent_team_score": 120,
            "field_goals_made": 42, "field_goals_attempted": 90,
            "three_point_field_goals_made": 12, "three_point_field_goals_attempted": 34,
            "free_throws_made": 19, "free_throws_attempted": 24,
            "offensive_rebounds": 11, "defensive_rebounds": 34, "total_rebounds": 45,
            "turnovers": 14, "total_turnovers": 15, "sc_poss": 11.0,
        },
        # All-Star game tagged season_type=2 -> MUST be filtered out!
        {
            "game_id": "999", "season": 2025, "season_type": 2, "game_date": "2025-02-16",
            "team_abbreviation": "EAST", "opponent_team_abbreviation": "WEST", "team_home_away": "home",
            "team_score": 211, "opponent_team_score": 186,
            "field_goals_made": 80, "field_goals_attempted": 140,
            "three_point_field_goals_made": 40, "three_point_field_goals_attempted": 90,
            "free_throws_made": 11, "free_throws_attempted": 14,
            "offensive_rebounds": 15, "defensive_rebounds": 40, "total_rebounds": 55,
            "turnovers": 10, "total_turnovers": 10, "sc_poss": 18.0,
        },
    ])
    sc = pd.DataFrame([{"game_id": "100", "status_period": 5.0, "neutral_site": False, "venue_address_city": "Boston", "season_type": 2}])
    cleaned = clean_team_box(tb, schedule=sc)
    assert set(cleaned["game_id"]) == {"100"}
    # Dean Oliver poss ~ 104.6 in 53 min OT -> pace_48 ~ 94.7 (NOT sc_poss=12 or clamped 75!)
    assert 100.0 <= float(cleaned["game_poss"].iloc[0]) <= 110.0
    assert 90.0 <= float(cleaned["pace_48"].iloc[0]) <= 100.0
    assert 105.0 <= float(cleaned["ortg"].iloc[0]) <= 120.0


def test_over_prob_monotonicity_normal_and_nbinom() -> None:
    assert predict_over_prob(24.0, 7.0, 19.5) > predict_over_prob(24.0, 7.0, 24.5) > predict_over_prob(24.0, 7.0, 29.5)
    assert (
        predict_over_prob(2.5, 1.5, 0.5, dist="nbinom", nb_r=10.0)
        > predict_over_prob(2.5, 1.5, 2.5, dist="nbinom", nb_r=10.0)
        > predict_over_prob(2.5, 1.5, 4.5, dist="nbinom", nb_r=10.0)
    )
    assert (
        predict_over_prob(24.0, 7.2, 19.5, dist="nbinom_het")
        > predict_over_prob(24.0, 7.2, 24.5, dist="nbinom_het")
        > predict_over_prob(24.0, 7.2, 29.5, dist="nbinom_het")
    )
    # Longshot tail probability supports custom unclipped bounds (e.g. 40+ points)
    assert predict_over_prob(15.0, 5.5, 39.5, dist="nbinom_het", clip_bounds=(1e-4, 1.0 - 1e-4)) < 0.01
    assert predict_spread_prob(5.0, 13.5, -2.5) > 0.5 > predict_spread_prob(5.0, 13.5, -8.5)
    assert predict_total_prob(226.0, 18.0, 220.5) > 0.5 > predict_total_prob(226.0, 18.0, 232.5)


def test_real_nba_e2e_oos_symmetry_parity_and_live() -> None:
    pb_p = NBA_CACHE_DIR / "nba_player_box_all.parquet"
    tb_p = NBA_CACHE_DIR / "nba_team_box_all.parquet"
    if not (pb_p.exists() and tb_p.exists()):
        pytest.skip("local NBA cache absent")

    pb, tb, sc = load_nba_cache(NBA_CACHE_DIR)
    pb = pb[pb["season"] >= 2016].copy()
    tb = tb[tb["season"] >= 2016].copy()
    sc = sc[sc["season"] >= 2016].copy()
    tr = build_causal_team_ratings(tb, schedule=sc)
    _, rost = build_causal_player_impact_and_roster(pb, schedule=sc)
    mdf = build_nba_match_features(tb, schedule=sc, team_ratings=tr, team_roster=rost)

    # Match model strict orientation symmetry on neutral equal-teams fixture
    mm = fit_nba_match_model(mdf, train_max_season=2025, train_min_season=2017)
    zero_row = mdf.iloc[[0]].copy()
    for c in mdf.columns:
        if pd.api.types.is_numeric_dtype(mdf[c]):
            zero_row[c] = 0.0
    zero_row["exp_pace_slow"] = 100.0
    pf_zero = mm.predict_full(zero_row)
    assert abs(float(pf_zero["pred_margin"].iloc[0])) < 1e-12
    assert abs(float(pf_zero["p_home_win"].iloc[0]) - 0.5) < 1e-12

    # Real 2026-2027 locked OOS match gate (must substantially beat v1's 11.511 MgnMAE / 15.315 TotMAE / 20.135 TotRMSE)
    mev = evaluate_nba_match_oos(mm, mdf, test_min_season=2026)
    assert mev["n_games"] >= 1500
    assert mev["margin_mae"] < 11.20
    assert mev["total_mae"] < 15.20
    assert mev["total_rmse"] < 19.20
    assert mev["win_logloss"] < 0.605
    assert mev["away_b2b_margin_boost"] > 0.0

    # Player props fast Ridge path for CI speed + T-24h zero-starter-leak parity check
    mp_oof = generate_oof_match_predictions(mdf)
    fast_cfg = NBAPropConfig(use_lgbm=False, use_catboost=False)
    feat = build_causal_nba_player_features(pb, schedule=sc, config=fast_cfg, team_ratings=tr, match_preds=mp_oof)
    models_conf = fit_nba_player_prop_models(feat, train_max_season=2025, config=fast_cfg, mode="confirmed")
    ev = evaluate_nba_player_props_oos(models_conf, feat, test_min_season=2026)
    assert len(ev) == 6
    assert (ev["delta_mae"] < 0.0).all(), f"Expected all 6 NBA props to beat baseline:\n{ev}"
    # Every discrete counting prop's calibrated NegBin must beat flat Homoscedastic Normal on O/U LogLoss!
    cnt_ev = ev[ev["prop"] != "minutes"]
    assert (cnt_ev["ou_ll"] < cnt_ev["ou_ll_homo"]).all(), f"Expected NegBin < HomoNorm O/U LL:\n{cnt_ev}"

    # Pre-lineup T-24h parity: mutating is_starter on 2026 rows MUST NOT alter pre_lineup predictions!
    models_t24 = fit_nba_player_prop_models(feat, train_max_season=2025, config=fast_cfg, mode="pre_lineup")
    sample_26 = feat[feat["season"] == 2026].head(100).copy()
    p1 = models_t24.predict_frame(sample_26)
    sample_26["is_starter"] = 1.0 - sample_26["is_starter"]
    sample_26["st_x_blowout"] = 999.0
    p2 = models_t24.predict_frame(sample_26)
    assert np.allclose(p1["pred_minutes"].to_numpy(), p2["pred_minutes"].to_numpy(), atol=1e-12)
    assert np.allclose(p1["pred_points"].to_numpy(), p2["pred_points"].to_numpy(), atol=1e-12)

    # Live upcoming slate scorer offline test (verifies mode="confirmed" safely routes unconfirmed
    # games to pre_lineup so healthy starters are NEVER scored with is_starter=0!)
    if not sc.empty:
        slate = score_upcoming_nba_slate(
            pb, tb, sc, horizon_days=2, mode="confirmed", prop_config=fast_cfg, match_model=mm, prop_models=models_t24
        )
        assert slate["oos_proven"] is False
        assert slate["n_matches"] >= 1
        assert slate["n_players"] >= 10
        assert all(p["prop_model_mode"] == "pre_lineup" for p in slate["player_props"] if not p["lineups_confirmed"])
        top_min = max(p["pred_minutes"] for p in slate["player_props"])
        assert top_min >= 30.0, f"Expected top healthy starter >= 30 min, got {top_min}"


def test_official_nba_injury_pdf_parser_and_shadow_log(tmp_path) -> None:
    sample_txt = """
Injury Report: 12/28/26 05:00 PM
Page 1 of 2
Game Date
Game Time
Matchup
Team
Player Name
Current Status
Reason
12/28/2026
07:30 (ET)
NOP@TOR
Toronto Raptors
Barnes, Scottie
Out
Injury/Illness - Right Knee Strain
Battle, Jamison
Questionable
Injury/Illness - Left Ankle Sprain
Boston Celtics
Tatum, Jayson
Probable
Injury/Illness - Right Wrist
"""
    df = parse_official_nba_injury_pdf_text(sample_txt, report_url="https://example.test/report.pdf")
    assert len(df) == 3
    barnes = df[df["player_name"] == "Scottie Barnes"].iloc[0]
    assert barnes["team"] == "TOR" and barnes["status"] == "OUT" and bool(barnes["is_out"]) is True
    assert barnes["p_play"] < 0.01
    battle = df[df["player_name"] == "Jamison Battle"].iloc[0]
    assert battle["status"] == "QUESTIONABLE" and 0.40 <= battle["p_play"] <= 0.60 and bool(battle["is_out"]) is False
    tatum = df[df["player_name"] == "Jayson Tatum"].iloc[0]
    assert tatum["team"] == "BOS" and tatum["status"] == "PROBABLE" and tatum["p_play"] > 0.80

    # Verify append-only shadow JSONL log
    log_p = tmp_path / "shadow.jsonl"
    fake_slate = {
        "generated_at_utc": "2026-12-29T05:00:00Z",
        "model_version": "v7.0",
        "slate_date": "2026-12-29",
        "nba_injury_report_label": "2026-12-28 05:00 PM ET",
        "n_matches": 1,
        "n_confirmed_matches": 1,
        "n_players": 1,
        "matches": [{
            "game_id": "401910211", "away_team": "CHI", "home_team": "ATL",
            "minutes_to_tipoff": 25.0, "lineups_confirmed": True,
            "pred_margin": 3.2, "pred_margin_sd": 13.5, "p_home_win": 0.59, "pred_total": 228.5,
            "home_out_players": ["Jalen Johnson"], "away_out_players": [],
        }],
        "player_props": [{
            "game_id": "401910211", "team": "ATL", "athlete_id": "123", "player_name": "Trae Young",
            "injury_status": "ACTIVE", "pred_minutes": 35.5,
            "props": {"points": {"mean": 25.4, "sd": 6.8}, "pra": {"mean": 39.8, "sd": 8.9}},
        }],
    }
    append_shadow_slate_log(fake_slate, log_p)
    append_shadow_slate_log(fake_slate, log_p)
    lines = log_p.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    assert '"lineups_confirmed":true' in lines[0]


def test_v8_evaluation_normal_gamma_and_skill_models() -> None:
    from hoop_py import (
        calibration_diagnostics,
        crps_normal_gamma,
        dual_market_residual_xray,
        estimate_eb_k_prior,
        fit_oos_logit_blend,
        predict_over_prob,
        predict_over_prob_vec,
    )

    # Normal-Gamma monotonicity & bounds
    p_lo = predict_over_prob(20.0, 6.0, 15.5, dist="normal_gamma")
    p_mid = predict_over_prob(20.0, 6.0, 19.5, dist="normal_gamma")
    p_hi = predict_over_prob(20.0, 6.0, 25.5, dist="normal_gamma")
    assert 0.01 <= p_hi < p_mid < p_lo <= 0.99
    pv = predict_over_prob_vec(np.array([20.0, 20.0]), np.array([6.0, 6.0]), np.array([15.5, 25.5]), dist="normal_gamma")
    assert abs(pv[0] - p_lo) < 1e-9 and abs(pv[1] - p_hi) < 1e-9
    c_ng = crps_normal_gamma(np.array([20.0, 22.0]), np.array([20.0, 20.0]), np.array([6.0, 6.0]), max_k=50)
    assert np.all(np.isfinite(c_ng)) and np.all(c_ng > 0.0)

    # DerSimonian-Laird EB k_prior recovery on synthetic known-variance groups
    rng = np.random.default_rng(7)
    n_g = np.full(200, 100.0)
    true_tau = 0.08
    true_sig = 0.80  # true k = 0.64 / 0.0064 = 100
    g_means = rng.normal(0.0, true_tau, size=200) + rng.normal(0.0, true_sig / np.sqrt(n_g))
    eb = estimate_eb_k_prior(g_means, n_g, true_sig ** 2)
    assert 40.0 <= eb["k_prior"] <= 220.0

    # Dual market-residual X-ray & calibration diagnostics
    n = 300
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    df_x = pd.DataFrame({"x1": x1, "x2": x2})
    pred = rng.normal(0.0, 5.0, size=n)
    actual = pred + 1.5 * x1 + rng.normal(0.0, 3.0, size=n)
    mkt = pred + 1.2 * x1 - 1.0 * x2 + rng.normal(0.0, 1.0, size=n)
    xr = dual_market_residual_xray(actual, pred, df_x, ["x1", "x2"], market=mkt)
    row_x1 = xr[xr["feature"] == "x1"].iloc[0]
    row_x2 = xr[xr["feature"] == "x2"].iloc[0]
    assert bool(row_x1["aligned"]) is True
    assert bool(row_x2["aligned"]) is False

    p_true = np.clip(1.0 / (1.0 + np.exp(-0.25 * pred)), 0.05, 0.95)
    y_bin = (rng.random(n) < p_true).astype(float)
    cal = calibration_diagnostics(y_bin, p_true)
    assert cal["ll"] < 0.70 and 0.5 < cal["cal_slope"] < 1.6
    bl = fit_oos_logit_blend(y_bin[:150], p_true[:150], np.full(150, 0.5), y_bin[150:], p_true[150:], np.full(150, 0.5))
    assert bl["w_model"] > 0.5 and bl["oos_delta_vs_mkt"] < 0.0


def test_v9_copula_simulator_synergy_referees_and_cache_safety(tmp_path) -> None:
    """Verify v9.0 Gaussian Copula DD/TD monotonicity, Alt-Line ladders, Pair Elasticity causality,
    Referee causality, Simulator probability conservation, and partial-season cache preservation."""
    from hoop_py import (
        PropCopulaModel,
        build_alt_line_ladder,
        build_causal_referee_ratings,
        build_causal_teammate_out_elasticity,
        sync_league_data,
    )
    from hoop_py.simulator import NBA_EAST, NBA_WEST, simulate_nba_season_and_playoffs

    # 1. Copula DD/TD monotonicity & positive correlation boosts joint milestones vs independent
    corr = np.array([
        [1.0, 0.30, 0.20, 0.65],
        [0.30, 1.0, 0.20, 0.10],
        [0.20, 0.20, 1.0, 0.10],
        [0.65, 0.10, 0.10, 1.0],
    ], dtype=np.float64)
    chol = np.linalg.cholesky(corr)
    cop = PropCopulaModel(
        corr_by_pos={0: corr, 1: corr, 2: corr},
        chol_by_pos={0: chol, 1: chol, 2: chol},
        global_corr=corr,
        global_chol=chol,
    )
    df_p = pd.DataFrame({
        "pred_points": [26.0, 12.0],
        "pred_points_sd": [6.5, 4.5],
        "pred_rebounds": [11.5, 4.0],
        "pred_rebounds_sd": [3.5, 2.0],
        "pred_assists": [9.5, 3.0],
        "pred_assists_sd": [3.0, 1.8],
        "pred_fg3m": [2.0, 1.5],
        "pred_fg3m_sd": [1.5, 1.2],
    })
    ms = cop.simulate_milestones(df_p, np.array([2, 0], dtype=np.int32), n_sim=4000, seed=7)
    assert ms["p_double_double"].iloc[0] > ms["p_double_double"].iloc[1]
    assert ms["p_double_double"].iloc[0] > ms["p_triple_double"].iloc[0]
    assert ms["p_triple_double"].iloc[0] > ms["p_triple_double_indep"].iloc[0]

    # 2. Alt-line ladder monotonicity
    lad = build_alt_line_ladder(24.0, 6.5, prop="points", dist="normal_gamma")
    assert lad["10+"] > lad["15+"] > lad["20+"] > lad["25+"] > lad["30+"] > lad["35+"]

    # 3. Simulator conservation laws (16 playoff teams, championship sums to 1.0, lottery #1 sums to 1.0)
    rng = np.random.default_rng(11)
    teams_30 = list(NBA_EAST) + list(NBA_WEST)
    tb_rows, sc_rows = [], []
    gid = 1000
    for g_idx in range(90):
        h = teams_30[g_idx % 30]
        a = teams_30[(g_idx + 7) % 30]
        if h == a:
            a = teams_30[(g_idx + 8) % 30]
        dt_s = str((pd.Timestamp("2026-10-22") + pd.Timedelta(days=g_idx // 3)).date())
        hs = int(105 + rng.integers(-12, 15))
        as_ = int(104 + rng.integers(-12, 15))
        if hs == as_:
            hs += 2
        gid += 1
        sc_rows.append({
            "game_id": str(gid), "season": 2027, "season_type": 2, "game_date": dt_s,
            "home_abbreviation": h, "away_abbreviation": a, "neutral_site": False,
            "status_period": 4, "venue_address_city": "", "notes_headline": "",
        })
        if g_idx < 60:
            for tm, opp, ha, ts, os_ in ((h, a, "home", hs, as_), (a, h, "away", as_, hs)):
                tb_rows.append({
                    "game_id": str(gid), "season": 2027, "season_type": 2, "game_date": dt_s,
                    "team_abbreviation": tm, "opponent_team_abbreviation": opp, "team_home_away": ha,
                    "team_score": ts, "opponent_team_score": os_,
                    "field_goals_made": 40, "field_goals_attempted": 86,
                    "three_point_field_goals_made": 12, "three_point_field_goals_attempted": 34,
                    "free_throws_made": 14, "free_throws_attempted": 18,
                    "offensive_rebounds": 10, "defensive_rebounds": 34, "total_rebounds": 44,
                    "turnovers": 13, "total_turnovers": 13, "fouls": 19,
                })
    tb_syn = pd.DataFrame(tb_rows)
    sc_syn = pd.DataFrame(sc_rows)
    sim = simulate_nba_season_and_playoffs(tb_syn, sc_syn, season=2027, n_sim=400, seed=42)
    assert len(sim) == 30
    assert abs(float(sim["p_champ"].sum()) - 1.0) < 0.02
    assert abs(float(sim["p_playoffs"].sum()) - 16.0) < 0.05
    assert abs(float(sim["p_pick1"].sum()) - 1.0) < 0.02

    # 4. Referee causality: first game has 0.0 pre-game expectation; future extreme foul game never leaks backward
    ref_syn = pd.DataFrame([
        {
            "season": 2027, "season_type_id": 2, "game_id": r["game_id"], "game_date": r["game_date"],
            "home_team_abbr": r["home_abbreviation"], "away_team_abbr": r["away_abbreviation"],
            "official_id": 9001, "official_name": "Ref Alpha",
        }
        for r in sc_rows[:60]
    ])
    g_ref1, _ = build_causal_referee_ratings(ref_syn, tb_syn, schedule=sc_syn, league="nba")
    tb_mut = tb_syn.copy()
    last_gid = tb_mut["game_id"].iloc[-1]
    tb_mut.loc[tb_mut["game_id"] == last_gid, "fouls"] = 99.0
    g_ref2, _ = build_causal_referee_ratings(ref_syn, tb_mut, schedule=sc_syn, league="nba")
    assert float(g_ref1["ref_pf_oe"].iloc[0]) == 0.0
    assert np.allclose(g_ref1["ref_pf_oe"].iloc[:-1].to_numpy(), g_ref2["ref_pf_oe"].iloc[:-1].to_numpy())

    # 5. Pair-elasticity causality: mutating final game never changes earlier pre-game boosts
    pb_rows = []
    for g_i in range(10):
        dt_s = str((pd.Timestamp("2026-11-01") + pd.Timedelta(days=g_i * 2)).date())
        for aid_i, pos_i, mn_i in ((101, "G", 34.0), (102, "G", 28.0 if g_i % 3 != 0 else 0.0), (103, "F", 30.0)):
            is_d = mn_i <= 0.0
            pb_rows.append({
                "game_id": f"G{g_i}", "season": 2027, "season_type": 2, "game_date": dt_s,
                "athlete_id": aid_i, "athlete_display_name": f"P{aid_i}",
                "athlete_position_abbreviation": pos_i, "team_abbreviation": "BOS",
                "opponent_team_abbreviation": "NY", "home_away": "home",
                "starter": not is_d, "did_not_play": is_d, "reason": "INJURY" if is_d else "",
                "minutes": mn_i, "points": mn_i * 0.6, "rebounds": mn_i * 0.2,
                "offensive_rebounds": 1.0, "defensive_rebounds": 4.0, "assists": mn_i * 0.2,
                "steals": 1.0, "blocks": 0.5, "turnovers": 2.0, "fouls": 2.0, "plus_minus": 2.0,
                "field_goals_made": 7.0, "field_goals_attempted": 15.0,
                "three_point_field_goals_made": 2.0, "three_point_field_goals_attempted": 6.0,
                "free_throws_made": 3.0, "free_throws_attempted": 4.0,
            })
    pb_syn = pd.DataFrame(pb_rows)
    el1 = build_causal_teammate_out_elasticity(pb_syn, league="nba")
    pb_mut = pb_syn.copy()
    max_dt = pb_mut["game_date"].max()
    pb_mut.loc[pb_mut["game_date"] == max_dt, "minutes"] = 48.0
    el2 = build_causal_teammate_out_elasticity(pb_mut, league="nba")
    early_gids = set(pb_syn[pb_syn["game_date"] < max_dt]["game_id"].astype(str))
    m1 = el1[el1["game_id"].isin(early_gids)]["pair_out_min_boost"].to_numpy()
    m2 = el2[el2["game_id"].isin(early_gids)]["pair_out_min_boost"].to_numpy()
    assert np.allclose(m1, m2)

    # 6. sync_league_data partial season refresh preserves all prior cached seasons in *_all.parquet
    for yr in (2025, 2026, 2027):
        pd.DataFrame({"season": [yr], "x": [yr]}).to_parquet(tmp_path / f"team_box_{yr}.parquet", index=False)
        pd.DataFrame({"season": [yr], "x": [yr]}).to_parquet(tmp_path / f"player_box_{yr}.parquet", index=False)
        pd.DataFrame({"season": [yr], "x": [yr]}).to_parquet(tmp_path / f"nba_schedule_{yr}.parquet", index=False)
    sync_league_data("nba", seasons=[2027], cache_dir=tmp_path, force=False, refresh_latest=False)
    merged_tb = pd.read_parquet(tmp_path / "nba_team_box_all.parquet")
    assert sorted(merged_tb["season"].unique().tolist()) == [2025, 2026, 2027]

    # 7. Official NBA daily lineups parser: strictly Confirmed starters + Inactive scratches (never Expected!)
    from hoop_py import parse_official_nba_daily_lineups
    sample_payload = {
        "games": [
            {
                "homeTeam": {
                    "teamAbbreviation": "BOS",
                    "players": [
                        {"playerName": f"Home St{i}", "lineupStatus": "Confirmed", "rosterStatus": "Active", "position": p}
                        for i, p in enumerate(["PG", "SG", "SF", "PF", "C"])
                    ] + [{"playerName": "Home Hurt", "lineupStatus": "Confirmed", "rosterStatus": "Inactive", "position": ""}],
                },
                "awayTeam": {
                    "teamAbbreviation": "GSW",
                    "players": [
                        {"playerName": f"Away St{i}", "lineupStatus": "Confirmed", "rosterStatus": "Active", "position": p}
                        for i, p in enumerate(["PG", "SG", "SF", "PF", "C"])
                    ],
                },
            },
            {
                "homeTeam": {
                    "teamAbbreviation": "NYK",
                    "players": [
                        {"playerName": f"Exp St{i}", "lineupStatus": "Expected", "rosterStatus": "Active", "position": p}
                        for i, p in enumerate(["PG", "SG", "SF", "PF", "C"])
                    ],
                },
                "awayTeam": {
                    "teamAbbreviation": "LAL",
                    "players": [
                        {"playerName": f"Exp Aw{i}", "lineupStatus": "Expected", "rosterStatus": "Active", "position": p}
                        for i, p in enumerate(["PG", "SG", "SF", "PF", "C"])
                    ],
                },
            },
        ]
    }
    parsed_lu = parse_official_nba_daily_lineups(sample_payload)
    assert parsed_lu[("BOS", "GS")]["lineups_confirmed"] is True
    assert len(parsed_lu[("BOS", "GS")]["home_starters"]) == 5
    assert "home hurt" in parsed_lu[("BOS", "GS")]["home_inactive"]
    assert parsed_lu[("NY", "LAL")]["lineups_confirmed"] is False
    assert len(parsed_lu[("NY", "LAL")]["home_starters"]) == 0
    # Verify NFKD diacritic folding matches official NBA Unicode names to ASCII ESPN names
    from hoop_py.injuries import _norm_report_name
    assert _norm_report_name("Dončić, Luka") == "luka doncic"
    assert _norm_report_name("Nikola Jokić") == "nikola jokic"
    assert _norm_report_name("Dennis Schröder") == "dennis schroder"
    assert _norm_report_name("Moussa Diabaté") == "moussa diabate"

    # 8. Per-shot Off-Ball Gravity excludes shooter (self-dunks don't inflate own off-ball gravity!)
    from hoop_py import fit_joint_shooter_passer_shot_quality, fit_spacing_gravity_and_deterrence
    rng_g = np.random.default_rng(19)
    n_sh_syn = 400
    pl_pool = [f"P{i}" for i in range(12)]
    sh_rows = []
    for k in range(n_sh_syn):
        # P0 is a pure rim-dunker (takes high-xpts shots himself) but does NOT boost teammates' shots
        # P1 is an elite off-ball spacer (boosts teammates' xpts by +0.18 whenever P1 is off-ball!)
        off5 = list(rng_g.choice(pl_pool[:6], size=5, replace=False))
        def5 = list(rng_g.choice(pl_pool[6:], size=5, replace=False))
        shooter = off5[0]
        off4 = [p for p in off5 if p != shooter]
        xpt = 1.00 + (0.35 if shooter == "P0" else 0.0) + (0.18 if "P1" in off4 else 0.0) + rng_g.normal(0.0, 0.03)
        sh_rows.append({
            "game_id": "G1", "season": 2026, "period": 1, "sec_rem_period": 500.0 - k,
            "shooter_player_id": shooter, "assist_player_id": off4[0], "is_assisted": 1.0,
            "is_made_shot": 1.0, "is_three": 0.0, "is_transition": 0.0, "is_second_chance_possession": 0.0,
            "h1": off5[0], "h2": off5[1], "h3": off5[2], "h4": off5[3], "h5": off5[4],
            "a1": def5[0], "a2": def5[1], "a3": def5[2], "a4": def5[3], "a5": def5[4],
            "xpts": xpt,
        })
    sh_df = pd.DataFrame(sh_rows)
    gr = fit_spacing_gravity_and_deterrence(
        pd.DataFrame(), shots_df=sh_df, xpts_geo=sh_df["xpts"].to_numpy(), lam_off=10.0, lam_def=10.0,
    )
    g_map = dict(zip(gr["athlete_id"], gr["gravity_xpts_off"]))
    sd_map = dict(zip(gr["athlete_id"], gr["shooter_diet_100"]))
    assert g_map["P1"] > g_map["P0"] + 5.0
    assert sd_map["P0"] > sd_map["P1"] + 3.0
    pa = fit_joint_shooter_passer_shot_quality(sh_df, sh_df["xpts"].to_numpy(), lam_passer=None)
    assert not pa.empty and "passer_eb_k" in pa.columns

    # 9. v9.2 invariants: 2D per-trial net_sim in Play-In/Playoffs, AR(1) career persistence, empirical xReb
    from hoop_py.bio_aging import AgingDraftModel
    from hoop_py.referees_coaches import EMPIRICAL_XREB_WEIGHTS
    from hoop_py.simulator import _sim_bo7_series, _sim_single_game
    net_2d = np.zeros((200, 2), dtype=np.float64)
    net_2d[:100, 0] = 25.0   # Team 0 dominates first 100 trials
    net_2d[100:, 1] = 25.0   # Team 1 dominates last 100 trials
    hi_2d = np.zeros(200, dtype=np.int32)
    lo_2d = np.ones(200, dtype=np.int32)
    w_s = _sim_single_game(hi_2d, lo_2d, net_2d, np.array([100.0, 100.0]), np.random.default_rng(3), hca=0.0, margin_sd=10.0)
    w_b = _sim_bo7_series(hi_2d, lo_2d, net_2d, np.array([100.0, 100.0]), np.random.default_rng(4), hca_playoffs=0.0, margin_sd=10.0)
    assert (w_s[:100] == 0).mean() > 0.85 and (w_s[100:] == 1).mean() > 0.85
    assert (w_b[:100] == 0).mean() > 0.95 and (w_b[100:] == 1).mean() > 0.95
    ag = AgingDraftModel("nba", 26.5, 0.0, 1.0, 1.2, 0.8, -0.7, 65.0, ar1_rho=0.831)
    y1, y2, y3 = ag.project_3yr_xrapm(6.0, 26.5)
    assert abs(float(y1) - round(6.0 * 0.831, 2)) < 0.02
    assert float(y3) < float(y2) < float(y1) < 6.0
    assert EMPIRICAL_XREB_WEIGHTS == (1.0, 0.2181, 0.2582)


def test_playoff_series_bo7_with_pregame1_injuries() -> None:
    """Verify injury-adjusted Bo7 playoff series pricer penalizes OUT stars & maintains symmetry."""
    from hoop_py import (
        bo7_series_win_prob_exact,
        compute_injury_adjusted_playoff_core,
        price_playoff_series_bo7,
    )

    assert abs(bo7_series_win_prob_exact(0.5, 0.5) - 0.5) < 1e-9
    eq = price_playoff_series_bo7("BOS", "DEN", higher_net_slow=5.0, lower_net_slow=5.0, is_neutral=True)
    assert abs(eq["p_higher_series"] - 0.5) < 1e-4
    assert abs(eq["p_higher_series"] + eq["p_lower_series"] - 1.0) < 1e-6

    # Synthetic 8-man BOS roster with a +5.0 star and 7 bench/role players
    rows, imp_rows = [], []
    for g_i, gd in enumerate(["2026-04-01", "2026-04-03", "2026-04-05", "2026-04-07", "2026-04-09"], 1):
        for p_i in range(8):
            aid = f"BOS_P{p_i}"
            nm = "Star One" if p_i == 0 else f"Role Player {p_i}"
            rows.append({
                "game_id": f"SG{g_i}", "season": 2026, "season_type": 2, "game_date": gd,
                "athlete_id": aid, "athlete_display_name": nm,
                "team_abbreviation": "BOS", "opponent_team_abbreviation": "NY", "home_away": "home",
                "starter": p_i < 5, "did_not_play": False, "minutes": 36.0 if p_i == 0 else 28.0,
                "points": 25.0 if p_i == 0 else 10.0, "rebounds": 6.0, "assists": 4.0,
            })
            imp_rows.append({"athlete_id": aid, "gdate": gd, "hoop_impact": 5.0 if p_i == 0 else 0.0})
    pb = pd.DataFrame(rows)
    pi = pd.DataFrame(imp_rows)

    healthy = compute_injury_adjusted_playoff_core(pb, pi, team="BOS", season=2026, as_of_date="2026-04-15")
    inj_df = pd.DataFrame([{"gdate": "2026-04-15", "team_abbr": "BOS", "pname_norm": "star one", "p_play": 0.002}])
    star_out = compute_injury_adjusted_playoff_core(
        pb, pi, team="BOS", season=2026, as_of_date="2026-04-15", pretip_injuries=inj_df
    )
    assert star_out["n_injured"] == 1
    assert star_out["inj_core"] < healthy["inj_core"] - 1.5

    p_h = price_playoff_series_bo7("BOS", "DEN", higher_net_slow=4.0, lower_net_slow=4.0, higher_inj_core=healthy["inj_core"], lower_inj_core=healthy["inj_core"])
    p_o = price_playoff_series_bo7("BOS", "DEN", higher_net_slow=4.0, lower_net_slow=4.0, higher_inj_core=star_out["inj_core"], lower_inj_core=healthy["inj_core"])
    assert p_o["p_higher_series"] < p_h["p_higher_series"] - 0.04


def test_v94_pretipoff_roster_parity_and_unclipped_alt_ladders() -> None:
    """Regression tests for v9.4 T-60m pre-tipoff roster & alt-line ladder fixes:
    1. Healthy unlisted starters MUST NOT register as missing (`p_miss > 0.05` bug).
    2. Listed OUT star registers positive VORP-scaled missing impact & drops active_xrapm_net.
    3. `build_alt_line_ladder` does not hard-clamp longshot tail probabilities at 0.01.
    """
    from hoop_py import build_alt_line_ladder, build_pretipoff_team_roster_strength

    # 1. Synthetic 6-game sequence for BOS with 6 rotation players (+1 star, 5 role players)
    pb_rows, xr_rows, imp_rows = [], [], []
    dates = ["2025-11-01", "2025-11-03", "2025-11-05", "2025-11-07", "2025-11-09", "2025-11-11"]
    for gi, gd in enumerate(dates, 1):
        gid = f"T60G{gi}"
        for pi in range(6):
            aid = f"P{pi}"
            nm = "Super Star" if pi == 0 else f"Role Guy {pi}"
            pb_rows.append({
                "game_id": gid, "season": 2026, "season_type": 2, "game_date": gd,
                "athlete_id": aid, "athlete_display_name": nm,
                "athlete_position_abbreviation": "G" if pi < 3 else "F",
                "team_abbreviation": "BOS", "opponent_team_abbreviation": "NY", "home_away": "home",
                "starter": pi < 5, "did_not_play": False, "reason": "",
                "minutes": 36.0 if pi == 0 else 28.0,
                "points": 28.0 if pi == 0 else 12.0, "rebounds": 6.0, "assists": 5.0,
            })
            xr_rows.append({
                "game_id": gid, "athlete_id": aid,
                "xrapm_off": 5.0 if pi == 0 else 0.5,
                "xrapm_def": 2.0 if pi == 0 else 0.0,
                "xrapm_net": 7.0 if pi == 0 else 0.5,
            })
            imp_rows.append({"game_id": gid, "athlete_id": aid, "hoop_impact": 6.0 if pi == 0 else -1.0})
    pb_df = pd.DataFrame(pb_rows)
    xr_df = pd.DataFrame(xr_rows)
    imp_df = pd.DataFrame(imp_rows)

    # Game 5: everyone healthy & unlisted -> missing impact/xRAPM MUST be exact 0.0!
    # Game 6: Super Star listed OUT -> missing impact & star impact > 0 and active_xrapm_net drops sharply!
    inj_df = pd.DataFrame([{
        "gdate": pd.Timestamp("2025-11-11"), "team_abbr": "BOS", "pname_norm": "super star",
        "status_upper": "OUT", "p_play": 0.0014,
    }])
    rost, xr = build_pretipoff_team_roster_strength(pb_df, xr_df, inj_df, player_impact=imp_df, league="nba")
    r5 = rost[rost["game_id"] == "T60G5"].iloc[0]
    r6 = rost[rost["game_id"] == "T60G6"].iloc[0]
    x5 = xr[xr["game_id"] == "T60G5"].iloc[0]
    x6 = xr[xr["game_id"] == "T60G6"].iloc[0]

    assert float(r5["missing_team_impact"]) == 0.0
    assert float(r5["missing_rotation_min"]) == 0.0
    assert float(x5["missing_xrapm_net"]) == 0.0
    # Active roster impact is on 1-player scale (~0..2), NOT 5x inflated (~10+)
    assert -5.0 <= float(r5["active_roster_impact"]) <= 5.0
    # Listed OUT star registers VORP-scaled missing impact (> 8.0 since 6.0 - (-11.99) = 17.99 * 36/48!)
    assert float(r6["missing_team_impact"]) > 8.0
    assert float(x6["missing_xrapm_net"]) > 3.0
    assert float(x6["active_xrapm_net"]) < float(x5["active_xrapm_net"]) - 3.0

    # 2. Alt-line ladder must allow longshot tail probabilities < 0.01 (not hard-clamped to 0.01!)
    lad_low = build_alt_line_ladder(10.0, 4.5, prop="points", dist="normal_gamma")
    assert lad_low["35+"] < 0.005
    assert lad_low["10+"] > lad_low["15+"] > lad_low["20+"] > lad_low["25+"] > lad_low["30+"] > lad_low["35+"]


def test_v95_season_boundary_roster_fix_wnba_alpha_and_causal_centering() -> None:
    """Regression tests for v9.5:
    1. injuries.py: prior-season April tanking players MUST NOT pollute Games 2+ of the new season,
       while Game 1 still retains prior-season carryover.
    2. LEAGUE_CONFIG sets empirically tuned alpha_margin (60.0 NBA, 450.0 WNBA).
    3. compute_causal_prop_centering_factors is strictly causal (< gdate): mutating day d actuals
       MUST NOT change day d's factor.
    """
    from hoop_py import (
        LEAGUE_CONFIG,
        apply_prop_centering_factors,
        build_pretipoff_team_roster_strength,
        compute_causal_prop_centering_factors,
    )

    assert LEAGUE_CONFIG["nba"]["alpha_margin"] == 60.0
    assert LEAGUE_CONFIG["wnba"]["alpha_margin"] == 450.0

    # 1. April 2026 tanker plays for MEM; Oct 2026 new starters play Game 1 (G_NEW1) and Game 2 (G_NEW2)
    pb_rows, xr_rows, imp_rows = [], [], []
    # 2 prior-season games with Tanker (negative xRAPM -5.0)
    for gi, gd in enumerate(["2026-04-10", "2026-04-12"], 1):
        for pi in range(5):
            aid = f"TANK{pi}"
            pb_rows.append({
                "game_id": f"OLD{gi}", "season": 2026, "season_type": 2, "game_date": gd,
                "athlete_id": aid, "athlete_display_name": f"Tanker {pi}",
                "athlete_position_abbreviation": "F",
                "team_abbreviation": "MEM", "opponent_team_abbreviation": "GS", "home_away": "home",
                "starter": True, "did_not_play": False, "reason": "",
                "minutes": 30.0, "points": 8.0, "rebounds": 4.0, "assists": 2.0,
            })
            xr_rows.append({"game_id": f"OLD{gi}", "athlete_id": aid, "xrapm_off": -2.5, "xrapm_def": -2.5, "xrapm_net": -5.0})
            imp_rows.append({"game_id": f"OLD{gi}", "athlete_id": aid, "hoop_impact": -6.0})
    # 2 new-season games with Real Starter (+4.0 xRAPM)
    for gi, gd in enumerate(["2026-10-21", "2026-10-23"], 1):
        for pi in range(5):
            aid = f"REAL{pi}"
            pb_rows.append({
                "game_id": f"NEW{gi}", "season": 2027, "season_type": 2, "game_date": gd,
                "athlete_id": aid, "athlete_display_name": f"Real {pi}",
                "athlete_position_abbreviation": "G",
                "team_abbreviation": "MEM", "opponent_team_abbreviation": "GS", "home_away": "away",
                "starter": True, "did_not_play": False, "reason": "",
                "minutes": 30.0, "points": 18.0, "rebounds": 5.0, "assists": 4.0,
            })
            xr_rows.append({"game_id": f"NEW{gi}", "athlete_id": aid, "xrapm_off": 2.0, "xrapm_def": 2.0, "xrapm_net": 4.0})
            imp_rows.append({"game_id": f"NEW{gi}", "athlete_id": aid, "hoop_impact": 3.0})

    inj_empty = pd.DataFrame(columns=["gdate", "team_abbr", "pname_norm", "status_upper", "p_play"])
    _, xr = build_pretipoff_team_roster_strength(
        pd.DataFrame(pb_rows), pd.DataFrame(xr_rows), inj_empty, player_impact=pd.DataFrame(imp_rows), league="nba",
    )
    # Game 1 retains prior-season carryover (non-zero active xRAPM from TANK players)
    assert float(xr[xr["game_id"] == "NEW1"]["active_xrapm_net"].iloc[0]) < -5.0
    # Game 2 MUST exclude prior-season TANK players completely and reflect only REAL (+4.0 * 5 = +20.0)!
    assert float(xr[xr["game_id"] == "NEW2"]["active_xrapm_net"].iloc[0]) > 15.0

    # 2. Strictly causal trailing 60-day multiplicative centering test
    dates = pd.date_range("2026-10-20", periods=40, freq="D")
    hist = pd.DataFrame({
        "gdate": np.repeat(dates, 20),
        "points": np.full(800, 12.0),
        "rebounds": np.full(800, 4.0),
    })
    preds = pd.DataFrame({
        "pred_points": np.full(800, 13.0),
        "pred_rebounds": np.full(800, 4.4),
    })
    f1 = compute_causal_prop_centering_factors(hist, preds, props=("points", "rebounds"), win_days=60, k_prior=200.0)
    hist_mut = hist.copy()
    last_d = dates[-1]
    hist_mut.loc[hist_mut["gdate"] == last_d, "points"] = 999.0
    f2 = compute_causal_prop_centering_factors(hist_mut, preds, props=("points", "rebounds"), win_days=60, k_prior=200.0)
    assert abs(f1["points"][last_d] - f2["points"][last_d]) < 1e-12
    assert f1["points"][last_d] < 1.0  # pred 13.0 > actual 12.0 -> scale < 1.0
    assert f1["points"]["__latest__"] < f2["points"]["__latest__"]  # future __latest__ reflects mutated last_d
    adj = apply_prop_centering_factors(preds.iloc[[-1]], f1, use_latest=True)
    assert float(adj["pred_points"].iloc[0]) < 13.0


def test_referee_fta_interaction_points_only_and_graceful_fallback() -> None:
    """Strictly causal ref_fta_oe x expected FT points interaction is wired ONLY into points."""
    from hoop_py.player_props import _stat_matrix

    pb = _synthetic_nba()
    f_none = build_causal_nba_player_features(pb)
    assert "ref_fta_oe" in f_none.columns
    assert np.all(f_none["ref_fta_oe"].to_numpy() == 0.0)

    # Duplicate G2 row verifies keep="last" deduplication without row expansion; G3/G4 unmatched -> 0.0
    rg = pd.DataFrame([
        {"game_id": "G1", "ref_fta_oe": 2.5},
        {"game_id": "G2", "ref_fta_oe": 99.0},
        {"game_id": "G2", "ref_fta_oe": -1.75},
    ])
    f_ref = build_causal_nba_player_features(pb, referee_games=rg)
    assert len(f_ref) == len(f_none)
    assert np.allclose(f_ref.loc[f_ref["game_id"] == "G1", "ref_fta_oe"], 2.5)
    assert np.allclose(f_ref.loc[f_ref["game_id"] == "G2", "ref_fta_oe"], -1.75)
    assert np.allclose(f_ref.loc[f_ref["game_id"].isin(["G3", "G4"]), "ref_fta_oe"], 0.0)

    pred_min = np.full(len(f_ref), 30.0, dtype=np.float64)
    # Points matrix last column equals exact physics term pred_min * fta_pm_slow * ft_pct_shrunk * ref_fta_oe
    x_pts_ref = _stat_matrix(f_ref, "points", pred_min, mode="pre_lineup")
    x_pts_none = _stat_matrix(f_none, "points", pred_min, mode="pre_lineup")
    expected_term = (
        pred_min
        * f_ref["fta_pm_slow"].to_numpy(dtype=np.float64)
        * f_ref["ft_pct_shrunk"].to_numpy(dtype=np.float64)
        * f_ref["ref_fta_oe"].to_numpy(dtype=np.float64)
    )
    assert np.allclose(x_pts_ref[:, -1], expected_term, atol=1e-12)
    assert np.allclose(x_pts_none[:, -1], 0.0, atol=1e-12)
    assert not np.allclose(x_pts_ref, x_pts_none)

    # Backward compatibility when ref_fta_oe column is absent
    x_pts_legacy = _stat_matrix(f_ref.drop(columns=["ref_fta_oe"]), "points", pred_min, mode="pre_lineup")
    assert np.allclose(x_pts_legacy, x_pts_none, atol=1e-12)

    # Rejected prop heads (pra, rebounds, assists, fg3m) MUST be 100% invariant to ref_fta_oe
    for prop in ("pra", "rebounds", "assists", "fg3m"):
        x_r = _stat_matrix(f_ref, prop, pred_min, mode="pre_lineup")
        x_n = _stat_matrix(f_none, prop, pred_min, mode="pre_lineup")
        assert np.allclose(x_r, x_n, atol=1e-12), f"{prop} should not depend on ref_fta_oe"


def test_wnba_league_aware_totals_and_pace_defaults() -> None:
    """WNBA uses sharper pace lambda (4/6), stronger totals Ridge (800, hl=None) & total_cal_scale=2.50,
    while default NBA settings remain untouched (8/12, 200, hl=2.0, cal_scales=1.35/1.35)."""
    from hoop_py import LEAGUE_CONFIG

    nba_cfg = LEAGUE_CONFIG["nba"]
    wnba_cfg = LEAGUE_CONFIG["wnba"]
    assert nba_cfg["alpha_total"] == 200.0 and nba_cfg["tot_season_hl"] == 2.0
    assert nba_cfg["total_cal_scale"] == 1.35 and nba_cfg["ridge_lambda_pace_slow"] == 12.0
    assert wnba_cfg["alpha_total"] == 800.0 and wnba_cfg["tot_season_hl"] is None
    assert wnba_cfg["spread_cal_scale"] == 1.35 and wnba_cfg["total_cal_scale"] == 2.50
    assert wnba_cfg["ridge_lambda_pace_fast"] == 4.0 and wnba_cfg["ridge_lambda_pace_slow"] == 6.0

    # Minimal synthetic match feature frame to verify league-aware cal_scale routing
    rng = np.random.default_rng(7)
    n = 60
    cols = {
        "game_id": [f"G{i}" for i in range(n)],
        "season": [2024] * n,
        "gdate": pd.date_range("2024-05-15", periods=n, freq="D"),
        "home_team": ["LV"] * n,
        "away_team": ["NY"] * n,
        "actual_margin": rng.normal(0.0, 11.0, n),
        "actual_total": rng.normal(164.0, 16.0, n),
        "phys_total_slow": np.full(n, 164.0),
        "home_win": (rng.random(n) > 0.5).astype(float),
    }
    from hoop_py.match_model import NBA_MARGIN_FEATS, NBA_MARGIN_SD_FEATS, NBA_TOTAL_FEATS
    for c in set(NBA_MARGIN_FEATS) | set(NBA_TOTAL_FEATS) | set(NBA_MARGIN_SD_FEATS):
        cols[c] = rng.normal(0.0, 1.0, n) if c != "hca_flag" else np.ones(n)
    mdf = pd.DataFrame(cols)
    mm_nba = fit_nba_match_model(mdf, train_max_season=2024)
    mm_wnba = fit_nba_match_model(mdf, league="wnba", train_max_season=2024)
    assert mm_nba.spread_cal_scale == 1.35 and mm_nba.total_cal_scale == 1.35
    assert mm_wnba.spread_cal_scale == 1.35 and mm_wnba.total_cal_scale == 2.50


def test_unsynced_prior_day_schedule_populates_b2b_and_travel() -> None:
    """When yesterday's game is in schedule (not postponed) but boxscores haven't synced yet,
    both match_model and player_props must still detect exact B2B, rest, and travel features."""
    # Team box has ONLY Dec 30 and Jan 2 (Jan 1 UTAH vs BOS boxscore hasn't landed yet!)
    tb = pd.DataFrame([
        {
            "game_id": "G1", "season": 2027, "season_type": 2, "game_date": "2026-12-30",
            "team_abbreviation": "OKC", "opponent_team_abbreviation": "MIA", "team_home_away": "home",
            "team_score": 115, "opponent_team_score": 105,
            "field_goals_made": 42, "field_goals_attempted": 88,
            "three_point_field_goals_made": 14, "three_point_field_goals_attempted": 35,
            "free_throws_made": 17, "free_throws_attempted": 20,
            "offensive_rebounds": 10, "defensive_rebounds": 34, "total_rebounds": 44,
            "turnovers": 12, "total_turnovers": 12,
        },
        {
            "game_id": "G1", "season": 2027, "season_type": 2, "game_date": "2026-12-30",
            "team_abbreviation": "MIA", "opponent_team_abbreviation": "OKC", "team_home_away": "away",
            "team_score": 105, "opponent_team_score": 115,
            "field_goals_made": 38, "field_goals_attempted": 86,
            "three_point_field_goals_made": 12, "three_point_field_goals_attempted": 34,
            "free_throws_made": 17, "free_throws_attempted": 22,
            "offensive_rebounds": 9, "defensive_rebounds": 32, "total_rebounds": 41,
            "turnovers": 14, "total_turnovers": 14,
        },
        {
            "game_id": "G3", "season": 2027, "season_type": 2, "game_date": "2027-01-02",
            "team_abbreviation": "OKC", "opponent_team_abbreviation": "UTAH", "team_home_away": "home",
            "team_score": 0, "opponent_team_score": 0,
            "field_goals_made": 0, "field_goals_attempted": 88,
            "three_point_field_goals_made": 0, "three_point_field_goals_attempted": 35,
            "free_throws_made": 0, "free_throws_attempted": 22,
            "offensive_rebounds": 10, "defensive_rebounds": 33, "total_rebounds": 43,
            "turnovers": 13, "total_turnovers": 14,
        },
        {
            "game_id": "G3", "season": 2027, "season_type": 2, "game_date": "2027-01-02",
            "team_abbreviation": "UTAH", "opponent_team_abbreviation": "OKC", "team_home_away": "away",
            "team_score": 0, "opponent_team_score": 0,
            "field_goals_made": 0, "field_goals_attempted": 88,
            "three_point_field_goals_made": 0, "three_point_field_goals_attempted": 35,
            "free_throws_made": 0, "free_throws_attempted": 22,
            "offensive_rebounds": 10, "defensive_rebounds": 33, "total_rebounds": 43,
            "turnovers": 13, "total_turnovers": 14,
        },
    ])
    sc = pd.DataFrame([
        {"game_id": "G1", "season_type": 2, "game_date": "2026-12-30", "home_abbreviation": "OKC", "away_abbreviation": "MIA", "status_type_name": "STATUS_FINAL", "neutral_site": False, "venue_address_city": "Oklahoma City"},
        {"game_id": "G2", "season_type": 2, "game_date": "2027-01-01", "home_abbreviation": "UTAH", "away_abbreviation": "BOS", "status_type_name": "STATUS_SCHEDULED", "neutral_site": False, "venue_address_city": "Salt Lake City"},
        {"game_id": "G2_PPD", "season_type": 2, "game_date": "2027-01-01", "home_abbreviation": "OKC", "away_abbreviation": "DEN", "status_type_name": "STATUS_POSTPONED", "neutral_site": False, "venue_address_city": "Oklahoma City"},
        {"game_id": "G3", "season_type": 2, "game_date": "2027-01-02", "home_abbreviation": "OKC", "away_abbreviation": "UTAH", "status_type_name": "STATUS_SCHEDULED", "neutral_site": False, "venue_address_city": "Oklahoma City"},
    ])
    mdf = build_nba_match_features(tb, schedule=sc, league="nba")
    g3 = mdf[mdf["game_id"] == "G3"].iloc[0]
    # UTAH played Jan 1 -> B2B (rest=1) and flew SLC -> OKC; OKC's Jan 1 game was POSTPONED -> NOT B2B (rest=3)!
    assert g3["a_is_b2b"] == 1.0 and g3["a_rest"] == 1.0
    assert g3["h_is_b2b"] == 0.0 and g3["h_rest"] == 3.0
    assert g3["b2b_diff"] == 1.0
    assert g3["travel_log_diff"] > 5.0  # SLC -> OKC (~1400 km) vs OKC at home (0 km)

    # Player props also detects UTAH B2B on Jan 2 even though Jan 1 player_box is absent
    pb = pd.DataFrame([
        {
            "game_id": "G3", "season": 2027, "season_type": 2, "game_date": "2027-01-02",
            "athlete_id": "U1", "athlete_display_name": "Jazz Guard", "athlete_position_abbreviation": "G",
            "team_abbreviation": "UTAH", "opponent_team_abbreviation": "OKC", "home_away": "away",
            "starter": True, "did_not_play": False, "reason": "", "minutes": 30.0,
            "points": 15.0, "rebounds": 4.0, "offensive_rebounds": 1.0, "defensive_rebounds": 3.0,
            "assists": 4.0, "steals": 1.0, "blocks": 0.0,
            "three_point_field_goals_made": 2.0, "three_point_field_goals_attempted": 5.0,
            "field_goals_made": 6.0, "field_goals_attempted": 12.0,
            "free_throws_made": 1.0, "free_throws_attempted": 2.0,
            "turnovers": 2.0, "fouls": 2.0, "plus_minus": -5.0,
        },
        {
            "game_id": "G3", "season": 2027, "season_type": 2, "game_date": "2027-01-02",
            "athlete_id": "O1", "athlete_display_name": "Thunder Guard", "athlete_position_abbreviation": "G",
            "team_abbreviation": "OKC", "opponent_team_abbreviation": "UTAH", "home_away": "home",
            "starter": True, "did_not_play": False, "reason": "", "minutes": 32.0,
            "points": 28.0, "rebounds": 5.0, "offensive_rebounds": 1.0, "defensive_rebounds": 4.0,
            "assists": 6.0, "steals": 2.0, "blocks": 0.0,
            "three_point_field_goals_made": 2.0, "three_point_field_goals_attempted": 5.0,
            "field_goals_made": 10.0, "field_goals_attempted": 18.0,
            "free_throws_made": 6.0, "free_throws_attempted": 7.0,
            "turnovers": 2.0, "fouls": 2.0, "plus_minus": 10.0,
        },
    ])
    pf = build_causal_nba_player_features(pb, schedule=sc, league="nba", include_pair_elasticity=False)
    u1 = pf[pf["athlete_id"] == "U1"].iloc[0]
    o1 = pf[pf["athlete_id"] == "O1"].iloc[0]
    assert u1["is_b2b"] == 1.0 and u1["days_rest_clip"] == 1.0
    assert o1["is_b2b"] == 0.0 and o1["days_rest_clip"] == 3.0




