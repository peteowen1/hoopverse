"""Unit tests for the Unified 17-Feature Individual Defensive Prior and xRAPM integration."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hoop_py import (
    UNIFIED_DEF_PRIOR_LG_RATES,
    UNIFIED_DEF_PRIOR_MEANS,
    UNIFIED_DEF_PRIOR_WEIGHTS,
    UNIFIED_OFF_PRIOR_LG_RATES,
    UNIFIED_OFF_PRIOR_MEANS,
    UNIFIED_OFF_PRIOR_WEIGHTS,
    XRAPMConfig,
    build_causal_unified_def_prior,
    build_causal_unified_off_prior,
    build_causal_xrapm_ratings,
)


def _make_synth_inputs(
    n_days: int = 12,
    *,
    p1_blk: float = 4.0,
    p1_dfgm_2: float = 2.0,
    p1_dfga_2: float = 7.0,
    p1_defl: float = 4.0,
    p1_sf: float = 0.2,
    p1_tov: float = 2.0,
):
    dates = pd.date_range("2025-01-01", periods=n_days, freq="D")
    pb_rows, h_rows, gl_rows, md_rows, st_rows = [], [], [], [], []
    h_pids = [f"H{i}" for i in range(1, 6)]
    a_pids = [f"A{i}" for i in range(1, 6)]

    for d_i, dt in enumerate(dates):
        gid = f"G{d_i}"
        d_str = dt.strftime("%Y-%m-%d")
        gl_rows.append({"game_id": gid, "game_date": d_str})

        for tm, opp, ha, pids in (("BOS", "LAL", "home", h_pids), ("LAL", "BOS", "away", a_pids)):
            for pid in pids:
                is_star = (pid == "H1")
                pb_rows.append({
                    "game_id": gid,
                    "season": 2025,
                    "season_type": 2,
                    "game_date": d_str,
                    "team_abbreviation": tm,
                    "opponent_team_abbreviation": opp,
                    "home_away": ha,
                    "athlete_id": pid,
                    "athlete_display_name": f"Player {pid}",
                    "starter": True,
                    "did_not_play": False,
                    "minutes": 34.0,
                    "points": 14.0,
                    "steals": 1.8 if is_star else 0.8,
                    "blocks": p1_blk if is_star else 0.5,
                    "defensive_rebounds": 7.5 if is_star else 4.0,
                    "fouls": 2.0,
                })
                h_rows.append({
                    "game_id": gid,
                    "team_abbreviation": tm,
                    "player_name": f"Player {pid}",
                    "deflections": p1_defl if is_star else 1.5,
                    "charges_drawn": 0.2 if is_star else 0.0,
                    "def_loose_balls_recovered": 1.0 if is_star else 0.4,
                    "contested_shots_2_pt": 5.0,
                    "contested_shots_3_pt": 2.5,
                    "def_boxouts": 2.0,
                })
                md_rows.append({
                    "game_id": gid,
                    "season": 2025,
                    "gdate": d_str,
                    "def_team_tricode": tm,
                    "def_name": f"Player {pid}",
                    "def_poss": 60.0,
                    "dfgm": (p1_dfgm_2 + 1.0) if is_star else 5.5,
                    "dfga": (p1_dfga_2 + 4.0) if is_star else 12.0,
                    "dfg3m": 1.0,
                    "dfg3a": 4.0,
                    "tov_forced": p1_tov if is_star else 1.0,
                    "sfouls_comm": p1_sf if is_star else 1.5,
                })

        for k in range(4):
            st_rows.append({
                "game_id": gid, "season": 2025, "gdate": dt, "period": k + 1,
                "home_team": "BOS", "away_team": "LAL", "neutral_site": False, "is_playoffs": 0.0,
                "duration_sec": 300.0, "home_poss": 10.0, "away_poss": 10.0,
                "home_pts": 11.0, "away_pts": 10.5, "home_xpts": 11.0, "away_xpts": 10.5,
                "pre_margin": 0.0, "t_rem_eff": float(2880 - 720 * k),
                "h1": h_pids[0], "h2": h_pids[1], "h3": h_pids[2], "h4": h_pids[3], "h5": h_pids[4],
                "a1": a_pids[0], "a2": a_pids[1], "a3": a_pids[2], "a4": a_pids[3], "a5": a_pids[4],
            })

    core = pd.DataFrame([
        {
            "athlete_id": pid,
            "season": 2025,
            "date_of_birth": "2004-01-04",
            "height": 88.0 if pid == "H1" else 79.0,
            "weight": 235.0 if pid == "H1" else 215.0,
            "draft_year": 2023,
            "draft_round": 1,
            "draft_selection": 1 if pid == "H1" else 25,
        }
        for pid in h_pids + a_pids
    ])
    return (
        pd.DataFrame(pb_rows),
        pd.DataFrame(h_rows),
        pd.DataFrame(gl_rows),
        pd.DataFrame(md_rows),
        core,
        pd.DataFrame(st_rows),
    )


def test_unified_def_prior_constants_and_physical_direction() -> None:
    """Frozen unconstrained joint Ridge weights must reward blocks/steals/deflections/TOVs and penalize FG% allowed."""
    assert set(UNIFIED_DEF_PRIOR_WEIGHTS) == set(UNIFIED_DEF_PRIOR_MEANS) == set(UNIFIED_DEF_PRIOR_LG_RATES)
    assert len(UNIFIED_DEF_PRIOR_WEIGHTS) == 17
    # No collinear sign-flip: blocks, steals, deflections, charges, forced TOVs are strictly positive;
    # defended 2P%/3P%, shooting fouls committed, and 2PA allowed per 100 poss are strictly negative!
    assert UNIFIED_DEF_PRIOR_WEIGHTS["blk_48"] > 0.0
    assert UNIFIED_DEF_PRIOR_WEIGHTS["stl_48"] > 0.0
    assert UNIFIED_DEF_PRIOR_WEIGHTS["defl_48"] > 0.0
    assert UNIFIED_DEF_PRIOR_WEIGHTS["chg_48"] > 0.0
    assert UNIFIED_DEF_PRIOR_WEIGHTS["m_tov_100"] > 0.0
    assert UNIFIED_DEF_PRIOR_WEIGHTS["m_dfg2"] < 0.0
    assert UNIFIED_DEF_PRIOR_WEIGHTS["m_dfg3"] < 0.0
    assert UNIFIED_DEF_PRIOR_WEIGHTS["m_sf_100"] < 0.0
    assert UNIFIED_DEF_PRIOR_WEIGHTS["m_fg2a_100"] < 0.0


def test_unified_def_prior_strict_causality_and_blocks_help_rating() -> None:
    """Verify strictly < gdate causality and that blocking more shots strictly raises unified_def_prior."""
    pb, gh, gl, md, core, _ = _make_synth_inputs(n_days=12, p1_blk=4.5)
    out = build_causal_unified_def_prior(pb, gh, gl, md, player_core=core, league="nba")
    assert out.attrs["hustle_match_rate"] == 1.0
    assert out.attrs["matchup_match_rate"] == 1.0
    assert np.all(np.isfinite(out["unified_def_prior"]))

    # Strict causality: mutating future games (>= day 7) must have ZERO effect on days < day 7
    cut = pd.Timestamp("2025-01-07")
    pb_mut = pb.copy()
    pb_mut.loc[pd.to_datetime(pb_mut["game_date"]) >= cut, "blocks"] = 20.0
    pb_mut.loc[pd.to_datetime(pb_mut["game_date"]) >= cut, "steals"] = 15.0
    md_mut = md.copy()
    md_mut.loc[pd.to_datetime(md_mut["gdate"]) >= cut, "dfgm"] = 0.0
    out_mut = build_causal_unified_def_prior(pb_mut, gh, gl, md_mut, player_core=core, league="nba")

    early = out["gdate"] < cut
    assert np.allclose(
        out.loc[early, "unified_def_prior"],
        out_mut.loc[early, "unified_def_prior"],
        atol=1e-12,
    )
    # Later games DO reflect the mutation
    late_h1 = (out["gdate"] > cut) & (out["athlete_id"] == "H1")
    assert (out_mut.loc[late_h1, "unified_def_prior"] > out.loc[late_h1, "unified_def_prior"]).all()

    # Zero Wembanyama block-penalty bug: raising H1's blocks from 0.5 -> 4.5 strictly raises H1's rating!
    pb_lo, gh_lo, gl_lo, md_lo, core_lo, _ = _make_synth_inputs(n_days=12, p1_blk=0.5)
    out_lo = build_causal_unified_def_prior(pb_lo, gh_lo, gl_lo, md_lo, player_core=core_lo, league="nba")
    last_hi = float(out[out["athlete_id"] == "H1"].iloc[-1]["unified_def_prior"])
    last_lo = float(out_lo[out_lo["athlete_id"] == "H1"].iloc[-1]["unified_def_prior"])
    assert last_hi > last_lo + 0.25


def test_unified_def_prior_xrapm_integration_and_backwards_compat() -> None:
    """Passing unified_def_prior into build_causal_xrapm_ratings anchors xrapm_def cleanly without breaking defaults."""
    pb, gh, gl, md, core, st = _make_synth_inputs(n_days=12, p1_blk=4.5, p1_dfgm_2=1.5, p1_dfga_2=7.0)
    u_def = build_causal_unified_def_prior(pb, gh, gl, md, player_core=core, league="nba")

    # 1. Default config (prior_def_unified_weight=0.0) ignores unified_def_prior for exact backwards parity
    cfg_default = XRAPMConfig(min_stints_to_solve=10, solve_interval_days=1)
    xr_base = build_causal_xrapm_ratings(st, pb, league="nba", config=cfg_default)
    xr_same = build_causal_xrapm_ratings(st, pb, unified_def_prior=u_def, league="nba", config=cfg_default)
    assert np.allclose(xr_base["xrapm_def"], xr_same["xrapm_def"], atol=1e-12)

    # 2. Enabling prior_def_unified_weight=1.0 lifts elite rim-protector H1's xrapm_def above teammates
    cfg_uni = XRAPMConfig(
        min_stints_to_solve=10,
        solve_interval_days=1,
        prior_def_unified_weight=1.0,
        ridge_lambda_def=8000.0,
    )
    xr_uni = build_causal_xrapm_ratings(st, pb, unified_def_prior=u_def, league="nba", config=cfg_uni)
    last_day = xr_uni["gdate"].max()
    snap = xr_uni[xr_uni["gdate"] == last_day].set_index("athlete_id")
    assert snap.loc["H1", "xrapm_def"] > snap.loc["H2", "xrapm_def"] + 0.5
    assert np.all(np.isfinite(xr_uni["xrapm_net"]))

    # 3. Graceful fallback when hustle/matchup/core are None (box-only still works without crashing)
    u_box_only = build_causal_unified_def_prior(pb, league="nba")
    assert len(u_box_only) == len(u_def)
    assert np.all(np.isfinite(u_box_only["unified_def_prior"]))


def test_unified_off_prior_signs_causality_and_xrapm_integration() -> None:
    """Verify all 12 unconstrained offensive weights, strict < gdate causality, and xRAPM integration."""
    assert set(UNIFIED_OFF_PRIOR_WEIGHTS) == set(UNIFIED_OFF_PRIOR_MEANS)
    assert len(UNIFIED_OFF_PRIOR_WEIGHTS) == 12
    assert UNIFIED_OFF_PRIOR_WEIGHTS["ast_48"] > 0.0
    assert UNIFIED_OFF_PRIOR_WEIGHTS["pts_48"] > 0.0
    assert UNIFIED_OFF_PRIOR_WEIGHTS["oreb_48"] > 0.0
    assert UNIFIED_OFF_PRIOR_WEIGHTS["fg2_pct"] > 0.0
    assert UNIFIED_OFF_PRIOR_WEIGHTS["fg3_pct"] > 0.0
    assert UNIFIED_OFF_PRIOR_WEIGHTS["fg3a_rate"] > 0.0
    assert UNIFIED_OFF_PRIOR_WEIGHTS["tov_48"] < 0.0
    assert UNIFIED_OFF_PRIOR_WEIGHTS["age"] < 0.0

    pb, _, _, _, core, st = _make_synth_inputs(n_days=12)
    pb["assists"] = np.where(pb["athlete_id"] == "H1", 10.0, 2.0)
    pb["points"] = np.where(pb["athlete_id"] == "H1", 30.0, 10.0)
    pb["turnovers"] = 2.0
    pb["offensive_rebounds"] = np.where(pb["athlete_id"] == "H1", 3.0, 0.8)
    pb["field_goals_attempted"] = np.where(pb["athlete_id"] == "H1", 18.0, 9.0)
    pb["field_goals_made"] = np.where(pb["athlete_id"] == "H1", 10.5, 4.0)
    pb["three_point_field_goals_attempted"] = np.where(pb["athlete_id"] == "H1", 7.0, 3.0)
    pb["three_point_field_goals_made"] = np.where(pb["athlete_id"] == "H1", 3.2, 1.0)
    pb["free_throws_attempted"] = np.where(pb["athlete_id"] == "H1", 7.0, 2.0)
    pb["free_throws_made"] = np.where(pb["athlete_id"] == "H1", 6.2, 1.5)

    u_off = build_causal_unified_off_prior(pb, player_core=core, league="nba")
    assert np.all(np.isfinite(u_off["unified_off_prior"]))

    # Strict causality: mutating >= day 7 must have zero impact on days < day 7
    cut = pd.Timestamp("2025-01-07")
    pb_mut = pb.copy()
    pb_mut.loc[pd.to_datetime(pb_mut["game_date"]) >= cut, "assists"] = 25.0
    u_mut = build_causal_unified_off_prior(pb_mut, player_core=core, league="nba")
    early = u_off["gdate"] < cut
    assert np.allclose(u_off.loc[early, "unified_off_prior"], u_mut.loc[early, "unified_off_prior"], atol=1e-12)
    late_h1 = (u_off["gdate"] > cut) & (u_off["athlete_id"] == "H1")
    assert (u_mut.loc[late_h1, "unified_off_prior"] > u_off.loc[late_h1, "unified_off_prior"]).all()

    # Backwards compatibility + integration with build_causal_xrapm_ratings
    cfg_def = XRAPMConfig(min_stints_to_solve=10, solve_interval_days=1)
    xr_base = build_causal_xrapm_ratings(st, pb, league="nba", config=cfg_def)
    xr_same = build_causal_xrapm_ratings(st, pb, unified_off_prior=u_off, league="nba", config=cfg_def)
    assert np.allclose(xr_base["xrapm_off"], xr_same["xrapm_off"], atol=1e-12)

    cfg_uni = XRAPMConfig(min_stints_to_solve=10, solve_interval_days=1, prior_off_unified_weight=1.0, ridge_lambda_off=8000.0)
    xr_uni = build_causal_xrapm_ratings(st, pb, unified_off_prior=u_off, league="nba", config=cfg_uni)
    snap = xr_uni[xr_uni["gdate"] == xr_uni["gdate"].max()].set_index("athlete_id")
    assert snap.loc["H1", "xrapm_off"] > snap.loc["H2", "xrapm_off"] + 1.0
    assert np.all(np.isfinite(xr_uni["xrapm_net"]))
