"""Unit & E2E tests for Men's NBA & Women's WNBA PBP, Dual-Track Shot xPts, EPV, and Structural WP/WPA."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hoop_py import (
    EPV_GEO_FEATS,
    NBA_CACHE_DIR,
    STINT_PBP_COLS,
    WNBA_CACHE_DIR,
    XPTS_GEO_FEATS,
    build_causal_hustle_ratings,
    build_causal_matchup_tracking_ratings,
    build_causal_nba_player_features,
    build_causal_player_impact_and_roster,
    build_causal_team_ratings,
    build_causal_team_xrapm_roster,
    build_causal_xrapm_ratings,
    build_nba_match_features,
    build_player_bio_table,
    calibrate_injury_status_probs,
    compute_player_epv_ledger,
    compute_player_wpa_ledger,
    evaluate_dual_track_wp_oos,
    evaluate_epv_oos,
    evaluate_shot_dual_track_oos,
    extract_pbp_stints,
    fit_aging_and_draft_priors,
    fit_dual_track_wp_model,
    fit_empirical_game_margin_spm,
    fit_empirical_zone_xpts,
    fit_epv_model,
    fit_shot_dual_track_model,
    generate_oof_match_predictions,
    load_league_cache,
    load_league_pbp,
    load_league_player_core,
    load_nba_hustle_cache,
    load_nba_injury_reports,
    load_nba_matchups_cache,
    load_prepared_pbp,
    parse_pretipoff_injury_reports,
)


def test_xpts_and_epv_forbid_post_event_leakage_columns() -> None:
    forbidden = {"is_assisted", "is_blocked", "is_and_one", "is_made_shot", "is_missed_shot", "scoring_play", "score_value", "home_score", "away_score"}
    assert forbidden.isdisjoint(set(XPTS_GEO_FEATS)), "Post-event leakage column found in XPTS_GEO_FEATS!"
    assert forbidden.isdisjoint(set(EPV_GEO_FEATS)), "Post-event leakage column found in EPV_GEO_FEATS!"


def test_wnba_full_epv_and_dual_track_wp_oos() -> None:
    if not (WNBA_CACHE_DIR / "play_by_play_2026.parquet").exists():
        pytest.skip("local WNBA PBP cache absent")

    pb, tb, sc = load_league_cache("wnba")
    pb = pb[pb["season"] >= 2022].copy()
    tb = tb[tb["season"] >= 2022].copy()
    sc = sc[sc["season"] >= 2022].copy()
    tr = build_causal_team_ratings(tb, schedule=sc, league="wnba")
    _, rost = build_causal_player_impact_and_roster(pb, schedule=sc, league="wnba")
    mdf = build_nba_match_features(tb, schedule=sc, league="wnba", team_ratings=tr, team_roster=rost)
    mp_oof = generate_oof_match_predictions(mdf)

    pbp = load_prepared_pbp("wnba", seasons=range(2022, 2027))
    # Strict pre-event check: row 0 of every game must have pre_margin_home == 0.0
    first_rows = pbp.groupby("game_id", sort=False).head(1)
    assert (first_rows["pre_home_score"] == 0.0).all()
    assert (first_rows["pre_away_score"] == 0.0).all()

    # 1. Dual-Track Shot xPts
    shot_mdl, shots_c = fit_shot_dual_track_model(pbp, league="wnba", train_max_season=2025)
    sev = evaluate_shot_dual_track_oos(shots_c, test_min_season=2026)
    assert sev["n_shots"] >= 20_000
    assert sev["full_logloss"] < sev["geo_logloss"], f"Expected xpts_full < xpts_geo OOS LL: {sev}"
    assert sev["odd_even_finishing_r"] is not None and sev["odd_even_finishing_r"] > 0.15

    # 2. Canonical EPV (epv_geo) + Player Ledger
    epv_mdl = fit_epv_model(pbp, league="wnba", train_max_season=2025)
    eev = evaluate_epv_oos(epv_mdl, pbp, test_min_season=2026)
    assert eev["delta_rmse"] < 0.0
    assert 0.80 <= eev["base_poss_epv"] <= 1.25

    pbp_26 = pbp[pbp["season"] == 2026].copy()
    epv_led = compute_player_epv_ledger(pbp_26, shot_mdl, epv_mdl, league="wnba")
    assert len(epv_led) >= 100

    # 3. Dual-Track Structural WP + Symmetry + Monotonicity + Fair Clutch WPA Ledger
    wp_mdl = fit_dual_track_wp_model(pbp, epv_mdl, mp_oof, league="wnba", train_max_season=2025)
    wev = evaluate_dual_track_wp_oos(wp_mdl, epv_mdl, pbp, mp_oof, test_min_season=2026)
    assert wev["full_logloss"] < wev["neutral_logloss"], f"Expected wp_full < wp_neutral OOS LL: {wev}"
    assert wev["opening_neutral_max_dev_from_05"] < 0.05

    # Exact neutral 0-0 symmetry & strict monotonicity check
    probe = pd.DataFrame({
        "pre_margin_home": [-10.0, 0.0, 10.0],
        "t_rem_eff": [1200.0, 1200.0, 1200.0],
        "is_ot": [0.0, 0.0, 0.0],
        "home_poss_sign": [0.0, 0.0, 0.0],
    })
    p_probe = wp_mdl.predict_neutral(probe, np.array([1.0, 1.0, 1.0]))
    assert abs(float(p_probe[1]) - 0.5) < 1e-12
    assert p_probe[0] < p_probe[1] < p_probe[2]

    wpa_led = compute_player_wpa_ledger(pbp_26, wp_mdl, epv_mdl, mp_oof)
    assert len(wpa_led) >= 100
    assert wpa_led["wpa_neutral"].iloc[0] > 0.5


def test_wnba_stint_reconstruction_and_strict_xrapm_causality() -> None:
    if not (WNBA_CACHE_DIR / "play_by_play_2026.parquet").exists():
        pytest.skip("local WNBA PBP cache absent")

    pb, _, sc = load_league_cache("wnba")
    szns = [2024, 2025, 2026]
    pb_s = pb[pb["season"].isin(szns)].copy()
    sc_s = sc[sc["season"].isin(szns)].copy()
    raw_pbp = load_league_pbp("wnba", seasons=szns, columns=STINT_PBP_COLS)

    stints, diag = extract_pbp_stints(raw_pbp, pb_s, sc_s, league="wnba")
    assert diag["pct_stints_5v5"] >= 98.0, f"Low 5v5 stint coverage: {diag}"
    assert diag["minutes_corr"] is not None and diag["minutes_corr"] >= 0.99, f"Low stint minute corr: {diag}"

    p_imp, _ = build_causal_player_impact_and_roster(pb_s, sc_s, league="wnba")
    xr1 = build_causal_xrapm_ratings(stints, pb_s, player_impact=p_imp, schedule=sc_s, league="wnba")
    # Exact sign identity: xrapm_net == xrapm_off + xrapm_def (within clipping range)
    inner = (xr1["xrapm_off"].abs() < 9.5) & (xr1["xrapm_def"].abs() < 7.5)
    assert np.allclose(xr1.loc[inner, "xrapm_net"], xr1.loc[inner, "xrapm_off"] + xr1.loc[inner, "xrapm_def"], atol=1e-9)

    # Strict causality check: mutating 2026 stint scores MUST NOT change any 2025 xRAPM rating!
    stints_mut = stints.copy()
    stints_mut.loc[stints_mut["season"] == 2026, "home_pts"] = 99.0
    xr2 = build_causal_xrapm_ratings(stints_mut, pb_s, player_impact=p_imp, schedule=sc_s, league="wnba")
    m25 = xr1["season"] == 2025
    assert np.allclose(xr1.loc[m25, "xrapm_net"].to_numpy(), xr2.loc[m25, "xrapm_net"].to_numpy(), atol=1e-12)

    xr_rost = build_causal_team_xrapm_roster(pb_s, xr1, schedule=sc_s, league="wnba")
    assert len(xr_rost) >= 1000
    assert xr_rost["active_xrapm_net"].std() > 0.5


def test_bio_aging_hustle_and_pretipoff_injury_strict_causality() -> None:
    if not (NBA_CACHE_DIR / "nba_player_core_all.parquet").exists():
        pytest.skip("local NBA v5 bio/hustle/injury cache absent")

    # 1. DARKO Aging & Draft Priors strictly <= 2025
    pb, _, sc = load_league_cache("nba")
    core = load_league_player_core("nba")
    bio = build_player_bio_table(core, league="nba")
    ag = fit_aging_and_draft_priors(pb[pb["season"] >= 2015], bio, schedule=sc, league="nba", train_max_season=2025)
    assert 24.5 <= ag.peak_age <= 29.0
    assert ag.expected_annual_delta(20.0) > 0.0 > ag.expected_annual_delta(35.0)
    assert ag.rookie_prior(1.0) > ag.rookie_prior(30.0) > ag.rookie_prior(65.0)

    # 2. Causal per-game hustle ratings (< gdate strict invariance)
    gh, gl = load_nba_hustle_cache()
    pb25 = pb[pb["season"].isin([2025, 2026])].copy()
    sc25 = sc[sc["season"].isin([2025, 2026])].copy()
    h1 = build_causal_hustle_ratings(pb25, gh, gl, schedule=sc25, league="nba")
    assert h1.attrs["match_rate"] >= 0.75
    gh_mut = gh.copy()
    gh_mut.loc[gh_mut["season"] == 2026, "deflections"] = 99.0
    h2 = build_causal_hustle_ratings(pb25, gh_mut, gl, schedule=sc25, league="nba")
    m25 = h1["season"] == 2025
    assert np.allclose(h1.loc[m25, "hustle_def_pm"].to_numpy(), h2.loc[m25, "hustle_def_pm"].to_numpy(), atol=1e-12)

    # 3. Official NBA Injury Report strict pre-tipoff timestamp enforcement (report_dt <= tipoff_et - 60m)
    inj_raw = load_nba_injury_reports()
    pre60 = parse_pretipoff_injury_reports(inj_raw[inj_raw["season"] == 2025], lead_minutes=60, league="nba")
    assert len(pre60) >= 5000
    lead_sec = (pre60["tipoff_et"] - pre60["report_dt"]).dt.total_seconds()
    assert (lead_sec >= 3600.0 - 1e-6).all(), "Found post-cutoff injury report violating lead_minutes=60!"


def test_v6_xpts_stints_luck_adj_xrapm_matchup_and_darko_hl_causality() -> None:
    if not (NBA_CACHE_DIR / "nba_game_matchups_def_2018_2027.parquet").exists():
        pytest.skip("local NBA v6 matchups cache absent")

    pb, _, sc = load_league_cache("nba")
    pb25 = pb[pb["season"].isin([2025, 2026])].copy()
    sc25 = sc[sc["season"].isin([2025, 2026])].copy()

    # 1. Second Spectrum Matchup Tracking strict < gdate causality + match rate
    mo, md = load_nba_matchups_cache()
    m1 = build_causal_matchup_tracking_ratings(pb25, mo, md, schedule=sc25, league="nba")
    assert m1.attrs["def_match_rate"] >= 0.90
    assert m1["matchup_def_dpts100"].std() > 0.3
    md_mut = md.copy()
    md_mut.loc[md_mut["season"] == 2026, "dfgm"] = 99.0
    m2 = build_causal_matchup_tracking_ratings(pb25, mo, md_mut, schedule=sc25, league="nba")
    m25 = m1["season"] == 2025
    assert np.allclose(m1.loc[m25, "matchup_def_dpts100"].to_numpy(), m2.loc[m25, "matchup_def_dpts100"].to_numpy(), atol=1e-12)

    # 2. WNBA xPts-blended stints calibration + luck-adjusted xRAPM strict < gdate causality
    if (WNBA_CACHE_DIR / "play_by_play_2026.parquet").exists():
        pb_w, _, sc_w = load_league_cache("wnba")
        szns_w = [2024, 2025, 2026]
        raw_w = load_league_pbp("wnba", seasons=szns_w, columns=STINT_PBP_COLS)
        st_w, _ = extract_pbp_stints(raw_w, pb_w[pb_w["season"].isin(szns_w)], sc_w[sc_w["season"].isin(szns_w)], league="wnba")
        assert {"home_xpts", "away_xpts"}.issubset(st_w.columns)
        ratio = float(st_w["home_xpts"].mean() / max(1e-6, st_w["home_pts"].mean()))
        assert 0.90 <= ratio <= 1.10, f"Unexpected WNBA home_xpts/home_pts ratio: {ratio}"
        p_imp_w, _ = build_causal_player_impact_and_roster(pb_w[pb_w["season"].isin(szns_w)], sc_w[sc_w["season"].isin(szns_w)], league="wnba")
        xr1 = build_causal_xrapm_ratings(st_w, pb_w[pb_w["season"].isin(szns_w)], player_impact=p_imp_w, schedule=sc_w[sc_w["season"].isin(szns_w)], league="wnba")
        st_mut = st_w.copy()
        st_mut.loc[st_mut["season"] == 2026, "home_xpts"] = 99.0
        xr2 = build_causal_xrapm_ratings(st_mut, pb_w[pb_w["season"].isin(szns_w)], player_impact=p_imp_w, schedule=sc_w[sc_w["season"].isin(szns_w)], league="wnba")
        w25 = xr1["season"] == 2025
        assert np.allclose(xr1.loc[w25, "xrapm_net"].to_numpy(), xr2.loc[w25, "xrapm_net"].to_numpy(), atol=1e-12)

    # 3. DARKO per-stat optimal half-life features strictly causal (< gdate)
    f1 = build_causal_nba_player_features(pb25, schedule=sc25, league="nba")
    for col in ("min_ewma_opt", "points_rate_opt", "assists_rate_opt", "phys_pts_pm_opt", "fg3a_pm_opt"):
        assert col in f1.columns
    pb_mut = pb25.copy()
    pb_mut.loc[pb_mut["season"] == 2026, "points"] = 99.0
    f2 = build_causal_nba_player_features(pb_mut, schedule=sc25, league="nba")
    f25 = f1["season"] == 2025
    assert np.allclose(f1.loc[f25, "points_rate_opt"].to_numpy(), f2.loc[f25, "points_rate_opt"].to_numpy(), atol=1e-12)


def test_v7_empirical_spm_zone_xpts_and_unlisted_calibration() -> None:
    if not (WNBA_CACHE_DIR / "play_by_play_2026.parquet").exists():
        pytest.skip("local WNBA cache absent")

    # 1. Empirical Game-Margin SPM fitter (zero hand-picked BPM weights)
    pb_w, tb_w, sc_w = load_league_cache("wnba")
    spm_w = fit_empirical_game_margin_spm(pb_w[pb_w["season"] >= 2018], tb_w[tb_w["season"] >= 2018], sc_w[sc_w["season"] >= 2018], league="wnba", train_max_season=2024, ridge_alpha=200.0)
    assert len(spm_w["weights"]) == 13 and np.all(np.isfinite(spm_w["weights"]))
    assert spm_w["weights"][0] > 0.0 and spm_w["weights"][6] > 0.0 and spm_w["weights"][9] < 0.0
    assert spm_w["cold_start_prior"] < -3.0

    # 2. Empirical Zone xPts fitter
    raw_w = load_league_pbp("wnba", seasons=[2024, 2025], columns=STINT_PBP_COLS)
    zx = fit_empirical_zone_xpts(raw_w, train_max_season=2025)
    assert zx["rim"] > zx["ab3"] > zx["mid"]
    assert 0.70 <= zx["ft"] <= 0.88

    # 3. Empirical UNLISTED injury play-rate calibration
    if (NBA_CACHE_DIR / "nba_injury_report_all.parquet").exists():
        pb_n, _, _ = load_league_cache("nba")
        inj = load_nba_injury_reports()
        pre60 = parse_pretipoff_injury_reports(inj[inj["season"] == 2025], lead_minutes=60, league="nba")
        cal = calibrate_injury_status_probs(pre60, pb_n[pb_n["season"] == 2025], train_max_season=2025, league="nba")
        assert "UNLISTED" in cal and 0.85 <= cal["UNLISTED"] <= 0.98
