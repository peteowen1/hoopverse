"""Unit & E2E tests for Men's NBA & Women's WNBA PBP, Dual-Track Shot xPts, EPV, and Structural WP/WPA."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hoop_py import (
    EPV_GEO_FEATS,
    WNBA_CACHE_DIR,
    XPTS_GEO_FEATS,
    build_causal_player_impact_and_roster,
    build_causal_team_ratings,
    build_nba_match_features,
    compute_player_epv_ledger,
    compute_player_wpa_ledger,
    evaluate_dual_track_wp_oos,
    evaluate_epv_oos,
    evaluate_shot_dual_track_oos,
    fit_dual_track_wp_model,
    fit_epv_model,
    fit_shot_dual_track_model,
    generate_oof_match_predictions,
    load_league_cache,
    load_prepared_pbp,
)


def test_xpts_and_epv_forbid_post_event_leakage_columns() -> None:
    forbidden = {"is_assisted", "is_blocked", "is_and_one", "is_made_shot", "is_missed_shot", "scoring_play", "score_value", "home_score", "away_score"}
    assert forbidden.isdisjoint(set(XPTS_GEO_FEATS)), "Post-event leakage column found in XPTS_GEO_FEATS!"
    assert forbidden.isdisjoint(set(EPV_GEO_FEATS)), "Post-event leakage column found in EPV_GEO_FEATS!"


def test_wnba_full_epv_and_dual_track_wp_oos() -> None:
    if not (WNBA_CACHE_DIR / "play_by_play_2026.parquet").exists():
        pytest.skip("local WNBA PBP cache absent")

    pb, tb, sc = load_league_cache("wnba")
    tr = build_causal_team_ratings(tb, schedule=sc, league="wnba")
    _, rost = build_causal_player_impact_and_roster(pb, schedule=sc, league="wnba")
    mdf = build_nba_match_features(tb, schedule=sc, league="wnba", team_ratings=tr, team_roster=rost)
    mp_oof = generate_oof_match_predictions(mdf)

    pbp = load_prepared_pbp("wnba")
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
