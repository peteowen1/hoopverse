"""Unit tests for hoop_py (strict causality, teammate-out redistribution, B2B/altitude physics, E2E)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hoop_py import (
    NBA_CACHE_DIR,
    build_causal_nba_player_features,
    build_nba_match_features,
    evaluate_nba_match_oos,
    evaluate_nba_player_props_oos,
    fit_nba_match_model,
    fit_nba_player_prop_models,
    predict_over_prob,
)


def _synthetic_nba() -> pd.DataFrame:
    rows = []
    dates = ["2025-01-01", "2025-01-03", "2025-01-05", "2025-01-06"]
    for i, gd in enumerate(dates, 1):
        gid = f"G{i}"
        # Star sits out on Game 4 (did_not_play=True) -> Guard2 must see missing_team_min & missing_team_usg > 0!
        rows.append({
            "game_id": gid, "season": 2025, "season_type": 2, "game_date": gd,
            "athlete_id": "STAR1", "athlete_display_name": "Star One",
            "team_abbreviation": "BOS", "opponent_team_abbreviation": "DEN", "home_away": "away",
            "starter": True, "did_not_play": (i == 4), "minutes": 0.0 if i == 4 else 36.0,
            "points": 0.0 if i == 4 else 28.0, "rebounds": 0.0 if i == 4 else 7.0,
            "assists": 0.0 if i == 4 else 6.0, "three_point_field_goals_made": 0.0 if i == 4 else 3.0,
            "field_goals_attempted": 0.0 if i == 4 else 20.0, "free_throws_attempted": 0.0 if i == 4 else 6.0,
            "turnovers": 0.0 if i == 4 else 3.0,
        })
        rows.append({
            "game_id": gid, "season": 2025, "season_type": 2, "game_date": gd,
            "athlete_id": "G2", "athlete_display_name": "Guard Two",
            "team_abbreviation": "BOS", "opponent_team_abbreviation": "DEN", "home_away": "away",
            "starter": True, "did_not_play": False, "minutes": 32.0,
            "points": 18.0, "rebounds": 4.0, "assists": 5.0, "three_point_field_goals_made": 2.0,
            "field_goals_attempted": 14.0, "free_throws_attempted": 3.0, "turnovers": 2.0,
        })
    return pd.DataFrame(rows)


def test_strict_causality_teammate_out_and_b2b_altitude() -> None:
    pb = _synthetic_nba()
    f1 = build_causal_nba_player_features(pb)
    pb_mut = pb.copy()
    pb_mut.loc[pb_mut["game_id"] == "G4", "points"] = 99.0
    f2 = build_causal_nba_player_features(pb_mut)

    g4_1 = f1[(f1["game_id"] == "G4") & (f1["athlete_id"] == "G2")].iloc[0]
    g4_2 = f2[(f2["game_id"] == "G4") & (f2["athlete_id"] == "G2")].iloc[0]
    assert g4_1["points_rate_fast"] == g4_2["points_rate_fast"]
    # Game 4 is Jan 6 after Jan 5 -> B2B at Denver altitude + STAR1 out!
    assert g4_1["is_b2b"] == 1.0
    assert g4_1["away_at_altitude"] == 1.0
    assert g4_1["is_b2b_altitude"] == 1.0
    assert g4_1["missing_team_min"] >= 20.0
    assert g4_1["missing_team_usg"] > 10.0


def test_over_prob_monotonicity() -> None:
    assert predict_over_prob(24.0, 7.0, 19.5) > predict_over_prob(24.0, 7.0, 24.5) > predict_over_prob(24.0, 7.0, 29.5)


def test_real_nba_e2e_oos() -> None:
    pb_p = NBA_CACHE_DIR / "nba_player_box_all.parquet"
    tb_p = NBA_CACHE_DIR / "nba_team_box_all.parquet"
    if not (pb_p.exists() and tb_p.exists()):
        pytest.skip("local NBA cache absent")
    pb = pd.read_parquet(pb_p)
    tb = pd.read_parquet(tb_p)
    feat = build_causal_nba_player_features(pb, team_box=tb)
    models = fit_nba_player_prop_models(feat, train_max_season=2025)
    ev = evaluate_nba_player_props_oos(models, feat, test_min_season=2026)
    assert len(ev) == 6
    # Every single NBA prop + minutes must strictly beat the simple rolling baseline OOS on 2026-27!
    assert (ev["delta_mae"] < 0.0).all(), f"Expected all 6 NBA props to beat baseline:\n{ev}"

    mdf = build_nba_match_features(tb)
    mm = fit_nba_match_model(mdf, train_max_season=2025)
    mev = evaluate_nba_match_oos(mm, mdf, test_min_season=2026)
    assert mev["n_games"] >= 500
    assert mev["away_b2b_margin_boost"] > 0.0
