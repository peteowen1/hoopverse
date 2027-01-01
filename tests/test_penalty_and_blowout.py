"""Unit tests for pre-event bonus reconstruction, orphaned pre-FT foul repair, and smooth blowout RAPM weighting."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hoop_py import (
    BLOWOUT_WEIGHT_MODES,
    EPV_GEO_FEATS,
    EPV_TRACK_B_TEAM_FEATS,
    NBA_CACHE_DIR,
    NON_TEAM_FOUL_CLASSES,
    XRAPMConfig,
    build_causal_xrapm_ratings,
    compute_blowout_stint_weights,
    extract_pbp_stints,
    fit_epv_model,
    prepare_pbp_events,
    reconstruct_pre_event_foul_state,
)


def _base_pbp_row(**overrides: object) -> dict[str, object]:
    """Minimal valid NBA PBP event row for deterministic unit tests."""
    row: dict[str, object] = {
        "game_id": "G1",
        "season": 2025,
        "season_type": 2,
        "game_date": "2025-01-15",
        "order_index": 1,
        "period": 1,
        "start_quarter_seconds_remaining": 600.0,
        "start_game_seconds_remaining": 2760.0,
        "home_team_id": 100,
        "away_team_id": 200,
        "home_team_abbrev": "BOS",
        "away_team_abbrev": "LAL",
        "team_id": 100,
        "offense_team_id": 100,
        "home_score": 0.0,
        "away_score": 0.0,
        "scoring_play": False,
        "score_value": 0.0,
        "points_attempted": np.nan,
        "is_field_goal": False,
        "is_made_shot": False,
        "is_missed_shot": False,
        "is_free_throw": False,
        "is_rebound": False,
        "is_offensive_rebound": False,
        "is_turnover": False,
        "is_live_ball_turnover": False,
        "is_steal": False,
        "is_block": False,
        "is_foul": False,
        "foul_class": "",
        "is_shooting_foul": False,
        "is_offensive_foul": False,
        "is_assisted": False,
        "is_blocked": False,
        "is_and_one": False,
        "is_transition": False,
        "is_putback": False,
        "is_ato": False,
        "is_second_chance_possession": False,
        "is_second_chance_play": False,
        "is_end_period_heave": False,
        "is_clutch": False,
        "is_garbage_time": False,
        "shot_distance": np.nan,
        "shot_family": "",
        "coordinate_x_raw": 25.0,
        "coordinate_y_raw": 12.0,
        "is_driving": False,
        "is_pullup": False,
        "is_step_back": False,
        "is_floater": False,
        "is_turnaround": False,
        "is_fadeaway": False,
        "is_running": False,
        "is_cutting": False,
        "is_alley_oop": False,
        "is_tip": False,
        "is_bank": False,
        "is_reverse": False,
        "is_finger_roll": False,
        "possession_number": 1,
        "chance_number": 1,
        "possession_start_type": "after_made_fg",
        "seconds_into_possession": 5.0,
        "team_fouls_period": np.nan,
        "in_penalty": np.nan,
        "ft_number": np.nan,
        "ft_attempts": np.nan,
        "shooter_player_id": "",
        "shooter_player_name": "",
        "assist_player_id": "",
        "assist_player_name": "",
        "block_player_id": "",
        "block_player_name": "",
        "steal_player_id": "",
        "steal_player_name": "",
        "turnover_player_id": "",
        "turnover_player_name": "",
        "foul_player_id": "",
        "foul_player_name": "",
        "rebound_player_id": "",
        "rebound_player_name": "",
        "type_text": "",
        "text": "",
    }
    row.update(overrides)
    return row


def test_orphaned_pre_ft_defensive_foul_reassignment() -> None:
    """Orphaned defensive fouls stamped on possession P-1 before FT 1-of-2 on P move cleanly onto P."""
    rows = [
        # Poss 1: Away scores a 2pt FG
        _base_pbp_row(
            order_index=1, period=1, start_quarter_seconds_remaining=650.0,
            team_id=200, offense_team_id=200, possession_number=1,
            is_field_goal=True, is_made_shot=True, scoring_play=True, score_value=2.0,
            home_score=0.0, away_score=2.0,
        ),
        # Orphaned defensive foul by Away (200) mistakenly stamped on possession_number=1!
        _base_pbp_row(
            order_index=2, period=1, start_quarter_seconds_remaining=640.0,
            team_id=200, offense_team_id=200, possession_number=1,
            is_foul=True, foul_class="shooting", is_shooting_foul=True,
            team_fouls_period=1.0, in_penalty=False,
            home_score=0.0, away_score=2.0,
        ),
        # Intervening substitution row (should be skipped during 1..3 lookback)
        _base_pbp_row(
            order_index=3, period=1, start_quarter_seconds_remaining=640.0,
            team_id=200, offense_team_id=100, possession_number=1,
            type_text="Substitution", home_score=0.0, away_score=2.0,
        ),
        # Poss 2: Home (100) shoots FT 1 of 2 (made) and FT 2 of 2 (made)
        _base_pbp_row(
            order_index=4, period=1, start_quarter_seconds_remaining=640.0,
            team_id=100, offense_team_id=100, possession_number=2,
            is_free_throw=True, scoring_play=True, score_value=1.0,
            home_score=1.0, away_score=2.0,
        ),
        _base_pbp_row(
            order_index=5, period=1, start_quarter_seconds_remaining=640.0,
            team_id=100, offense_team_id=100, possession_number=2,
            is_free_throw=True, scoring_play=True, score_value=1.0,
            home_score=2.0, away_score=2.0,
        ),
        # Poss 3: Technical foul (non-team foul) before an Away FT should NOT be reassigned!
        _base_pbp_row(
            order_index=6, period=1, start_quarter_seconds_remaining=610.0,
            team_id=100, offense_team_id=100, possession_number=2,
            is_foul=True, foul_class="technical",
            home_score=2.0, away_score=2.0,
        ),
        _base_pbp_row(
            order_index=7, period=1, start_quarter_seconds_remaining=610.0,
            team_id=200, offense_team_id=200, possession_number=3,
            is_free_throw=True, scoring_play=True, score_value=1.0,
            home_score=2.0, away_score=3.0,
        ),
    ]
    out = prepare_pbp_events(pd.DataFrame(rows), league="nba")

    # Row 1 (order_index=2, the orphaned shooting foul) was reassigned to possession 2 & Home offense
    assert int(out.loc[1, "possession_number"]) == 2
    assert float(out.loc[1, "home_poss_sign"]) == 1.0
    assert float(out.loc[1, "is_home_off"]) == 1.0
    assert float(out.loc[1, "poss_pts_remaining"]) == pytest.approx(2.0)
    # Row 1 sees strictly pre-event defensive foul count (0 BEFORE foul #1!)
    assert float(out.loc[1, "def_tf_pre"]) == 0.0
    # Row 3 (FT 1-of-2) sees Away's post-foul count = 1, and poss_pts_remaining == 2.0
    assert float(out.loc[3, "def_tf_pre"]) == 1.0
    assert float(out.loc[3, "poss_pts_remaining"]) == pytest.approx(2.0)
    # Row 5 (technical foul, non-team foul) stays on possession 2 and does NOT increment Home's team fouls
    assert int(out.loc[5, "possession_number"]) == 2
    assert float(out.loc[6, "def_tf_pre"]) == 0.0


def test_pre_event_bonus_reconstruction_reg_ot_l2m_and_zero_leakage() -> None:
    """Verify exact pre-event bonus rules (0..4 reg, 0..3 OT, last 2:00) and zero post-event leakage."""
    rows = []
    oi = 1
    # --- Q1 Regulation: 5 Away defensive fouls while Home has ball ---
    # Post-event official team_fouls_period = 1..5; row i MUST see count BEFORE foul i (0..4)!
    for k in range(1, 6):
        rows.append(_base_pbp_row(
            order_index=oi, period=1, start_quarter_seconds_remaining=600.0 - 40.0 * k,
            team_id=200, offense_team_id=100, possession_number=oi,
            is_foul=True, foul_class="personal",
            team_fouls_period=float(k), in_penalty=(k >= 5),
        ))
        oi += 1
    # Non-team fouls by Away (offensive, charge, technical, defensive_three_seconds) must NOT increment!
    for fcls in ("offensive", "charge", "technical", "defensive_three_seconds"):
        rows.append(_base_pbp_row(
            order_index=oi, period=1, start_quarter_seconds_remaining=300.0,
            team_id=200, offense_team_id=100, possession_number=oi,
            is_foul=True, foul_class=fcls,
        ))
        oi += 1
    # Regular play after all 5 + 4 non-team fouls -> Away still at 5 team fouls
    rows.append(_base_pbp_row(
        order_index=oi, period=1, start_quarter_seconds_remaining=250.0,
        team_id=100, offense_team_id=100, possession_number=oi,
    ))
    oi += 1

    # --- Q2 Last-2-Minute Bonus Rule with < 4 total period fouls ---
    # 1 foul outside last 2:00 (t=400s), then 2 fouls inside last 2:00 (t=90s, t=45s)
    rows.append(_base_pbp_row(
        order_index=oi, period=2, start_quarter_seconds_remaining=400.0,
        team_id=200, offense_team_id=100, possession_number=oi,
        is_foul=True, foul_class="personal", team_fouls_period=1.0, in_penalty=False,
    ))
    oi += 1
    rows.append(_base_pbp_row(
        order_index=oi, period=2, start_quarter_seconds_remaining=90.0,
        team_id=200, offense_team_id=100, possession_number=oi,
        is_foul=True, foul_class="personal", team_fouls_period=2.0, in_penalty=False,
    ))
    oi += 1
    rows.append(_base_pbp_row(
        order_index=oi, period=2, start_quarter_seconds_remaining=45.0,
        team_id=200, offense_team_id=100, possession_number=oi,
        is_foul=True, foul_class="personal", team_fouls_period=3.0, in_penalty=True,
    ))
    oi += 1

    # --- OT (Period 5): 4 Away fouls outside last 2:00 -> bonus starts at pre_fouls >= 3 ---
    for k in range(1, 5):
        rows.append(_base_pbp_row(
            order_index=oi, period=5, start_quarter_seconds_remaining=280.0 - 20.0 * k,
            team_id=200, offense_team_id=100, possession_number=oi,
            is_foul=True, foul_class="personal",
            team_fouls_period=float(k), in_penalty=(k >= 4),
        ))
        oi += 1

    out = prepare_pbp_events(pd.DataFrame(rows), league="nba")

    # 1. Q1 regulation fouls 1..5: strictly pre-event counts 0, 1, 2, 3, 4!
    assert out.loc[0:4, "def_tf_pre"].tolist() == [0.0, 1.0, 2.0, 3.0, 4.0]
    assert out.loc[0:4, "def_in_bonus_pre"].tolist() == [0.0, 0.0, 0.0, 0.0, 1.0]
    assert out.loc[0:4, "def_ftb_pre"].tolist() == [4.0, 3.0, 2.0, 1.0, 0.0]
    # Proof of zero post-event leakage: foul row 4 (the 4th foul) sees def_tf_pre==3 & NOT in bonus!
    assert out.loc[3, "def_tf_pre"] == 3.0 and out.loc[3, "def_in_bonus_pre"] == 0.0
    # Foul row 5 (the 5th foul) sees def_tf_pre==4 & IN bonus with def_p_reach_bonus == 1.0!
    assert out.loc[4, "def_tf_pre"] == 4.0 and out.loc[4, "def_in_bonus_pre"] == 1.0
    assert out.loc[4, "def_p_reach_bonus"] == pytest.approx(1.0)

    # Non-team fouls did NOT increment Away's period team-foul count beyond 5
    assert out.loc[9, "def_tf_pre"] == 5.0

    # 2. Q2 period reset + Last-2-Minute rule:
    # Row 10 (Q2 t=400s, foul #1): reset to 0 pre-event!
    assert out.loc[10, "def_tf_pre"] == 0.0
    assert out.loc[10, "def_l2m_pre"] == 0.0
    assert out.loc[10, "def_in_bonus_pre"] == 0.0
    # Row 11 (Q2 t=90s, foul #2, 1st in last 2:00): def_tf_pre=1, def_l2m_pre=0 -> NOT in bonus yet, 1 foul to bonus!
    assert out.loc[11, "def_tf_pre"] == 1.0
    assert out.loc[11, "def_l2m_pre"] == 0.0
    assert out.loc[11, "def_in_bonus_pre"] == 0.0
    assert out.loc[11, "def_ftb_pre"] == 1.0
    # Row 12 (Q2 t=45s, foul #3, 2nd in last 2:00): def_tf_pre=2 < 4, def_l2m_pre=1 -> IN BONUS!
    assert out.loc[12, "def_tf_pre"] == 2.0
    assert out.loc[12, "def_l2m_pre"] == 1.0
    assert out.loc[12, "def_in_bonus_pre"] == 1.0
    assert out.loc[12, "def_ftb_pre"] == 0.0
    assert out.loc[12, "def_p_reach_bonus"] == pytest.approx(1.0)

    # 3. OT (Period 5): fouls 1..4 see pre-event counts 0, 1, 2, 3 -> bonus triggers on pre_fouls >= 3!
    assert out.loc[13:16, "def_tf_pre"].tolist() == [0.0, 1.0, 2.0, 3.0]
    assert out.loc[13:16, "def_in_bonus_pre"].tolist() == [0.0, 0.0, 0.0, 1.0]
    assert out.loc[13:16, "def_ftb_pre"].tolist() == [3.0, 2.0, 1.0, 0.0]

    # 4. Smooth Poisson def_p_reach_bonus is strictly in [0, 1] and finite everywhere
    prb = out["def_p_reach_bonus"].to_numpy()
    assert np.all(np.isfinite(prb))
    assert np.all((prb >= 0.0) & (prb <= 1.0))


def test_epv_features_clean_and_track_b_supported() -> None:
    """EPV_GEO_FEATS must exclude broken raw in_penalty/team_fouls_q & noisy on-court foul load."""
    feats = set(EPV_GEO_FEATS)
    # Broken raw fields eliminated
    assert "in_penalty" not in feats
    assert "team_fouls_q" not in feats
    # Noisy on-court defender foul load held out of Track A
    for noisy in ("def_oc_fl_mean", "def_oc_fl_max", "def_oc_haz_sum", "off_oc_fl_mean"):
        assert noisy not in feats
    # Clean strictly pre-event bonus features present
    assert {"def_in_bonus_pre", "def_p_reach_bonus", "def_tf_pre"}.issubset(feats)
    assert set(EPV_TRACK_B_TEAM_FEATS) == {"off_ortg", "def_drtg"}

    # Verify Track A vs Track B EPV fitting works cleanly on synthetic prepared PBP
    rng = np.random.default_rng(7)
    n_rows = 400
    rows = []
    for i in range(n_rows):
        rows.append(_base_pbp_row(
            game_id=f"G{i // 40}",
            order_index=(i % 40) + 1,
            period=(i % 4) + 1,
            start_quarter_seconds_remaining=float(700 - 15 * (i % 40)),
            possession_number=(i % 40) + 1,
            team_id=100 if (i % 2 == 0) else 200,
            offense_team_id=100 if (i % 2 == 0) else 200,
            scoring_play=bool(rng.random() < 0.45),
            score_value=float(rng.choice([2.0, 3.0])),
            is_foul=bool(rng.random() < 0.15),
            foul_class="personal",
        ))
    pbp = prepare_pbp_events(pd.DataFrame(rows), league="nba")
    m_a = fit_epv_model(pbp, league="nba", train_max_season=2025)
    assert not m_a.uses_team_strength
    assert m_a.feature_cols == EPV_GEO_FEATS
    p_a = m_a.predict_epv(pbp)
    assert p_a.shape == (len(pbp),) and np.all(np.isfinite(p_a))

    tr_df = pd.DataFrame([
        {"game_id": f"G{g}", "team": t, "ortg_slow": 116.0 if t == "BOS" else 111.0, "drtg_slow": 110.0 if t == "BOS" else 115.0}
        for g in range(10)
        for t in ("BOS", "LAL")
    ])
    m_b = fit_epv_model(pbp, league="nba", train_max_season=2025, team_ratings=tr_df)
    assert m_b.uses_team_strength
    assert m_b.feature_cols == EPV_GEO_FEATS + EPV_TRACK_B_TEAM_FEATS
    p_b = m_b.predict_epv(pbp, team_ratings=tr_df)
    assert p_b.shape == (len(pbp),) and np.all(np.isfinite(p_b))


def test_real_nba_2025_pre_event_bonus_rule_accuracy() -> None:
    """Strictly <= 2025 check: verify >= 99.9% exact match vs official NBA in_penalty on 2025 PBP."""
    p25 = NBA_CACHE_DIR / "play_by_play_2025.parquet"
    if not p25.exists():
        pytest.skip("local NBA 2025 PBP cache absent")

    cols = [
        "game_id", "period", "start_quarter_seconds_remaining",
        "home_team_id", "away_team_id", "team_id", "offense_team_id",
        "is_foul", "foul_class", "team_fouls_period", "in_penalty", "order_index",
    ]
    raw = pd.read_parquet(p25, columns=cols).sort_values(["game_id", "order_index"]).reset_index(drop=True)
    out = reconstruct_pre_event_foul_state(raw, league="nba")
    is_foul = raw["is_foul"].fillna(False).astype(bool).to_numpy()
    fclass = raw["foul_class"].fillna("").astype(str).str.lower().to_numpy()
    is_team_foul = is_foul & (~np.isin(fclass, list(NON_TEAM_FOUL_CLASSES)))
    check_m = is_team_foul & raw["in_penalty"].notna().to_numpy()

    tm_id = pd.to_numeric(raw["team_id"], errors="coerce").fillna(-9).to_numpy(dtype=np.int64)
    ht_id = pd.to_numeric(raw["home_team_id"], errors="coerce").fillna(-1).to_numpy(dtype=np.int64)
    pred_pen = np.where(tm_id == ht_id, out["home_in_bonus_pre"].to_numpy() > 0.5, out["away_in_bonus_pre"].to_numpy() > 0.5)
    actual_pen = raw["in_penalty"].fillna(False).astype(bool).to_numpy()
    acc = float((pred_pen[check_m] == actual_pen[check_m]).mean())
    assert acc >= 0.999, f"Expected >= 99.9% exact NBA bonus rule match on 2025 PBP, got {acc*100:.3f}%"


def test_smooth_blowout_stint_weights_properties_and_fallbacks() -> None:
    """Verify 0 -> 1.0, monotonic decay, strictly > 0, smooth derivative (zero cliffs), and fallbacks."""
    margins = np.linspace(0.0, 60.0, 601)
    # 1. tanh_margin mode (default)
    w_m = compute_blowout_stint_weights(margins, mode="tanh_margin")
    assert w_m[0] == pytest.approx(1.0)
    assert np.all(w_m > 0.0) and np.all(w_m <= 1.0)
    # Strictly monotonically decreasing with |pre_margin|
    assert np.all(np.diff(w_m) < 0.0)
    # Exact symmetry w(+m) == w(-m)
    w_neg = compute_blowout_stint_weights(-margins, mode="tanh_margin")
    assert np.allclose(w_m, w_neg, atol=1e-15)
    # Extreme margin asymptotic floor = 1 - 0.60 = 0.40 > 0
    w_ext = compute_blowout_stint_weights(np.array([150.0, -200.0]), mode="tanh_margin")
    assert np.allclose(w_ext, 0.40, atol=1e-4)
    # Smooth derivative — zero hard cliff anywhere (specifically around |margin| = 15, 18, 20, 25!)
    for m_probe in (15.0, 18.0, 20.0, 25.0):
        eps = 1e-3
        w_l, w_c, w_r = compute_blowout_stint_weights(np.array([m_probe - eps, m_probe, m_probe + eps]), mode="tanh_margin")
        d_left = (w_c - w_l) / eps
        d_right = (w_r - w_c) / eps
        assert abs(d_right - d_left) < 1e-3, f"Non-smooth kink detected near margin={m_probe}!"

    # 2. tanh_clock mode
    t_late = np.full_like(margins, 360.0)   # 6 min left in Q4
    t_early = np.full_like(margins, 2880.0)  # tipoff
    w_c_late = compute_blowout_stint_weights(margins, t_late, mode="tanh_clock", reg_sec=2880.0)
    w_c_early = compute_blowout_stint_weights(margins, t_early, mode="tanh_clock", reg_sec=2880.0)
    assert w_c_late[0] == pytest.approx(1.0)
    assert np.allclose(w_c_early, 1.0, atol=1e-12)
    assert np.all(w_c_late > 0.0) and np.all(w_c_late <= 1.0)
    assert np.all(np.diff(w_c_late) < 0.0)
    # Clock monotonicity: for fixed |m|=20, weight decreases smoothly as t_rem_eff decreases
    t_grid = np.linspace(2880.0, 0.0, 289)
    w_clock_m20 = compute_blowout_stint_weights(np.full_like(t_grid, 20.0), t_grid, mode="tanh_clock", reg_sec=2880.0)
    assert np.all(np.diff(w_clock_m20) < 0.0)
    assert w_clock_m20[-1] == pytest.approx(1.0 - 0.80 * (np.tanh(20.0 / 18.0) ** 2), abs=1e-12)

    # 3. none mode & backwards-compatible fallbacks
    assert np.allclose(compute_blowout_stint_weights(margins, mode="none"), 1.0)
    assert np.allclose(compute_blowout_stint_weights(None, mode="tanh_margin", n_fallback=5), np.ones(5))
    assert np.allclose(compute_blowout_stint_weights(margins, None, mode="tanh_clock"), 1.0)
    assert set(BLOWOUT_WEIGHT_MODES) == {"tanh_margin", "tanh_clock", "none"}
    with pytest.raises(ValueError, match="Unsupported blowout_weight_mode"):
        compute_blowout_stint_weights(margins, mode="hard_cliff_20")


def test_extract_pbp_stints_carries_pre_margin_and_t_rem_eff() -> None:
    """extract_pbp_stints must record exact pre-stint margin and effective clock remaining per stint."""
    h_players = [f"H{i}" for i in range(1, 7)]
    a_players = [f"A{i}" for i in range(1, 6)]
    pbox_rows = []
    for idx, pid in enumerate(h_players):
        pbox_rows.append({
            "game_id": "G1", "season": 2025, "season_type": 2, "game_date": "2025-01-15",
            "team_abbreviation": "BOS", "opponent_team_abbreviation": "LAL", "home_away": "home",
            "athlete_id": pid, "athlete_display_name": pid,
            "starter": idx < 5, "did_not_play": False, "minutes": 24.0 if idx < 5 else 6.0, "points": 2.0,
        })
    for pid in a_players:
        pbox_rows.append({
            "game_id": "G1", "season": 2025, "season_type": 2, "game_date": "2025-01-15",
            "team_abbreviation": "LAL", "opponent_team_abbreviation": "BOS", "home_away": "away",
            "athlete_id": pid, "athlete_display_name": pid,
            "starter": True, "did_not_play": False, "minutes": 24.0, "points": 2.0,
        })
    pb_df = pd.DataFrame(pbox_rows)

    pbp_rows = [
        # Stint 1 (Q1 720s -> 400s): Home scores 10, Away scores 4 (pre_margin=0, t_rem_eff=2880)
        _base_pbp_row(
            order_index=1, period=1, start_quarter_seconds_remaining=650.0,
            team_id=100, offense_team_id=100, possession_number=1,
            is_field_goal=True, is_made_shot=True, scoring_play=True, score_value=10.0,
            is_substitution=False, sub_in_player_id="", sub_out_player_id="",
        ),
        _base_pbp_row(
            order_index=2, period=1, start_quarter_seconds_remaining=550.0,
            team_id=200, offense_team_id=200, possession_number=2,
            is_field_goal=True, is_made_shot=True, scoring_play=True, score_value=4.0,
            is_substitution=False, sub_in_player_id="", sub_out_player_id="",
        ),
        # Substitution at Q1 400s: H6 in for H5
        _base_pbp_row(
            order_index=3, period=1, start_quarter_seconds_remaining=400.0,
            team_id=100, offense_team_id=100, possession_number=3,
            is_substitution=True, sub_in_player_id="H6", sub_out_player_id="H5",
            type_text="Substitution",
        ),
        # Stint 2 (Q1 400s -> 0s): Away scores 2 (pre_margin=+6, t_rem_eff=3*720+400=2560)
        _base_pbp_row(
            order_index=4, period=1, start_quarter_seconds_remaining=200.0,
            team_id=200, offense_team_id=200, possession_number=4,
            is_field_goal=True, is_made_shot=True, scoring_play=True, score_value=2.0,
            is_substitution=False, sub_in_player_id="", sub_out_player_id="",
        ),
    ]
    stints, diag = extract_pbp_stints(pd.DataFrame(pbp_rows), pb_df, league="nba")
    assert diag["pct_stints_5v5"] == 100.0
    assert len(stints) == 2
    assert {"pre_margin", "t_rem_eff"}.issubset(stints.columns)
    assert stints.loc[0, "pre_margin"] == pytest.approx(0.0)
    assert stints.loc[0, "t_rem_eff"] == pytest.approx(2880.0)
    assert stints.loc[1, "pre_margin"] == pytest.approx(6.0)
    assert stints.loc[1, "t_rem_eff"] == pytest.approx(2560.0)


def test_xrapm_blowout_backwards_compatible_when_pre_margin_absent() -> None:
    """When pre_margin is absent from stints_df, default tanh_margin mode falls back cleanly to 1.0."""
    rng = np.random.default_rng(123)
    h_pids = [f"H{i}" for i in range(1, 6)]
    a_pids = [f"A{i}" for i in range(1, 6)]
    dates = pd.date_range("2025-01-01", periods=10, freq="D")

    st_rows = []
    pb_rows = []
    for d_i, dt in enumerate(dates):
        gid = f"G{d_i}"
        for k in range(6):
            hp = float(rng.integers(3, 8))
            ap = float(rng.integers(3, 8))
            st_rows.append({
                "game_id": gid, "season": 2025, "gdate": dt, "period": (k % 4) + 1,
                "home_team": "BOS", "away_team": "LAL", "neutral_site": False, "is_playoffs": 0.0,
                "duration_sec": 180.0, "home_poss": hp, "away_poss": ap,
                "home_pts": hp * 1.15, "away_pts": ap * 1.05,
                "home_xpts": hp * 1.12, "away_xpts": ap * 1.06,
                "pre_margin": float(k * 7 - 10), "t_rem_eff": float(2880 - k * 450),
                "h1": h_pids[0], "h2": h_pids[1], "h3": h_pids[2], "h4": h_pids[3], "h5": h_pids[4],
                "a1": a_pids[0], "a2": a_pids[1], "a3": a_pids[2], "a4": a_pids[3], "a5": a_pids[4],
            })
        for tm, opp, ha, pids in (("BOS", "LAL", "home", h_pids), ("LAL", "BOS", "away", a_pids)):
            for pid in pids:
                pb_rows.append({
                    "game_id": gid, "season": 2025, "season_type": 2, "game_date": dt.strftime("%Y-%m-%d"),
                    "team_abbreviation": tm, "opponent_team_abbreviation": opp, "home_away": ha,
                    "athlete_id": pid, "athlete_display_name": pid,
                    "starter": True, "did_not_play": False, "minutes": 32.0, "points": 14.0,
                })

    st_with = pd.DataFrame(st_rows)
    st_no_margin = st_with.drop(columns=["pre_margin", "t_rem_eff"])
    pb_df = pd.DataFrame(pb_rows)

    cfg_def = XRAPMConfig(min_stints_to_solve=20, solve_interval_days=1)
    cfg_none = XRAPMConfig(min_stints_to_solve=20, solve_interval_days=1, blowout_weight_mode="none")
    cfg_clk = XRAPMConfig(min_stints_to_solve=20, solve_interval_days=1, blowout_weight_mode="tanh_clock")

    xr_no_m_def = build_causal_xrapm_ratings(st_no_margin, pb_df, league="nba", config=cfg_def)
    xr_no_m_none = build_causal_xrapm_ratings(st_no_margin, pb_df, league="nba", config=cfg_none)
    assert np.allclose(xr_no_m_def["xrapm_net"], xr_no_m_none["xrapm_net"], atol=1e-12)

    # With pre_margin present, tanh_margin & tanh_clock run cleanly and respect strict < gdate causality
    xr_tm = build_causal_xrapm_ratings(st_with, pb_df, league="nba", config=cfg_def)
    xr_tc = build_causal_xrapm_ratings(st_with, pb_df, league="nba", config=cfg_clk)
    assert np.all(np.isfinite(xr_tm["xrapm_net"])) and np.all(np.isfinite(xr_tc["xrapm_net"]))

    st_mut = st_with.copy()
    st_mut.loc[st_mut["gdate"] >= pd.Timestamp("2025-01-08"), "pre_margin"] = 45.0
    st_mut.loc[st_mut["gdate"] >= pd.Timestamp("2025-01-08"), "home_pts"] = 50.0
    xr_tm_mut = build_causal_xrapm_ratings(st_mut, pb_df, league="nba", config=cfg_def)
    early_m = xr_tm["gdate"] < pd.Timestamp("2025-01-08")
    assert np.allclose(xr_tm.loc[early_m, "xrapm_net"], xr_tm_mut.loc[early_m, "xrapm_net"], atol=1e-12)
