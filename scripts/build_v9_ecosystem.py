"""Build & export all hoopverse v9.0 ecosystem tables (out of git under C:\\dev\\local_odds_cache\\):
  1. 2026-27 NBA Season, Play-In, Playoff Bracket & Draft Lottery Monte Carlo Simulator (10,000 trials)
  2. Official NBA Referee Crew Tendencies (2016-2027, 44,060 assignments) + Live Today Crew Check
  3. NBA Head Coach Over-Roster Margin + ATO EPV + Official Timeout Habits (2016-2026)
  4. Half-Court vs Transition xShot/EPV Splits + xReb Box-Out Credit (NBA & WNBA)
  5. Non-Additive 2-Man Lineup Synergy (NBA & WNBA, DerSimonian-Laird EB on 5v5 stints)
"""
from __future__ import annotations

import pathlib
import sys
import time
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from hoop_py import (
    NBA_CACHE_DIR,
    WNBA_CACHE_DIR,
    XRAPMConfig,
    build_causal_hustle_ratings,
    build_causal_pbp_epv_player_ratings,
    build_causal_player_impact_and_roster,
    build_causal_team_ratings,
    build_causal_team_xrapm_roster,
    build_causal_unified_def_prior,
    build_causal_unified_off_prior,
    build_causal_xrapm_ratings,
    build_nba_match_features,
    fit_epv_model,
    fit_shot_dual_track_model,
    load_league_cache,
    load_league_player_core,
    load_nba_hustle_cache,
    load_nba_matchups_cache,
    load_or_extract_pbp_stints,
    load_prepared_pbp,
)
from hoop_py.referees_coaches import (
    build_causal_referee_ratings,
    build_coach_ratings,
    build_halfcourt_transition_and_xreb,
    fetch_live_nba_referees,
)
from hoop_py.simulator import simulate_nba_season_and_playoffs
from hoop_py.synergy import fit_two_man_lineup_synergy


def main() -> None:
    t0 = time.perf_counter()
    pb, tb, sc = load_league_cache("nba")

    # 1. Build core causal ratings + 2026-27 NBA Season, Play-In, Playoff & Lottery Simulator (10,000 trials!)
    print("=== 1. 2026-27 NBA SEASON, PLAY-IN, PLAYOFF & LOTTERY SIMULATOR (10,000 TRIALS, MATCH + PLAYOFF-STAR COMPOSITE) ===")
    pb16, tb16, sc16 = pb[pb["season"] >= 2016].copy(), tb[tb["season"] >= 2016].copy(), sc[sc["season"] >= 2016].copy()
    tr = build_causal_team_ratings(tb16, schedule=sc16, league="nba")
    p_imp, rost = build_causal_player_impact_and_roster(pb16, schedule=sc16, league="nba")
    stints, _ = load_or_extract_pbp_stints("nba", seasons=list(range(2015, 2028)))
    pg_epv = pd.read_parquet(NBA_CACHE_DIR / "per_game_epv_nba_2021_2027.parquet")
    c_epv = build_causal_pbp_epv_player_ratings(pg_epv, pb16, sc16, league="nba")
    core_nba = load_league_player_core("nba")
    gh, gl = load_nba_hustle_cache()
    _, md = load_nba_matchups_cache()
    pb18, sc18 = pb[pb["season"] >= 2018].copy(), sc[sc["season"] >= 2018].copy()
    u_off = build_causal_unified_off_prior(pb18, player_core=core_nba if not core_nba.empty else None, schedule=sc18, league="nba")
    u_def = (
        build_causal_unified_def_prior(pb18, gh, gl, md, player_core=core_nba if not core_nba.empty else None, schedule=sc18, league="nba")
        if (not gh.empty and not gl.empty and not md.empty)
        else None
    )
    xr_cfg = XRAPMConfig(
        prior_off_unified_weight=1.0,
        prior_def_unified_weight=1.0 if u_def is not None else 0.0,
        ridge_lambda_off=8000.0,
        ridge_lambda_def=8000.0 if u_def is not None else 3500.0,
    )
    xrapm = build_causal_xrapm_ratings(
        stints, pb16, player_impact=p_imp, pbp_epv_ratings=c_epv,
        unified_def_prior=u_def, unified_off_prior=u_off,
        schedule=sc16, league="nba", config=xr_cfg,
    )
    xr_rost = build_causal_team_xrapm_roster(pb16, xrapm, pbp_epv_df=c_epv, schedule=sc16, league="nba")
    # Save unfiltered latest player xRAPM (incl. low-game injured stars) for fast daily --refresh-futures
    xr_lat_all = (
        xrapm[xrapm["season"] >= 2025]
        .sort_values("gdate")
        .groupby("athlete_id", as_index=False)
        .tail(1)[["athlete_id", "season", "gdate", "xrapm_off", "xrapm_def", "xrapm_net"]]
    )
    xr_lat_all.to_parquet(NBA_CACHE_DIR / "v9_nba_player_xrapm_latest.parquet", index=False)

    sim_df = simulate_nba_season_and_playoffs(
        tb, sc, player_box=pb, player_xrapm=xrapm, player_impact=p_imp, season=2027, n_sim=10000, seed=42
    )
    sim_df.to_csv(NBA_CACHE_DIR / "v9_nba_2027_season_sim.csv", index=False)
    print(sim_df[["team", "conference", "cur_wins", "cur_losses", "net_rtg", "playoff_rtg", "proj_wins", "p_playoffs", "p_finals", "p_champ", "p_pick1"]].head(12).to_string(index=False))
    print("\n  Top 6 Draft Lottery #1 Pick Odds:")
    print(sim_df.sort_values("p_pick1", ascending=False)[["team", "cur_wins", "cur_losses", "proj_wins", "p_pick1"]].head(6).to_string(index=False))

    # 2. Official NBA Referee Crew Profiles (2016-2027) + Live Today Check
    print(f"\n=== 2. OFFICIAL NBA REFEREE CREW TENDENCIES (2016-2027) [{time.perf_counter()-t0:.1f}s] ===")
    ref_raw = pd.read_parquet(NBA_CACHE_DIR / "nba_referee_assignments_all.parquet")
    _, ref_lb = build_causal_referee_ratings(ref_raw, tb[tb["season"] >= 2016], schedule=sc[sc["season"] >= 2016], league="nba")
    ref_lb.to_csv(NBA_CACHE_DIR / "v9_nba_referees.csv", index=False)
    print("  Top 8 Tightest-Whistle (Highest Fouls Over Expected) Officials:")
    print(ref_lb[ref_lb["last_season"] >= 2026][["official_name", "games", "pf_oe", "fta_oe", "tot_pts_oe", "home_whistle_oe"]].head(8).to_string(index=False))
    print("  Top 5 Loosest-Whistle (Lowest Fouls Over Expected) Officials:")
    print(ref_lb[ref_lb["last_season"] >= 2026].sort_values("pf_oe")[["official_name", "games", "pf_oe", "fta_oe", "tot_pts_oe", "home_whistle_oe"]].head(5).to_string(index=False))
    try:
        live_refs = fetch_live_nba_referees()
        print(f"  Live today official.nba.com crews fetched: {len(live_refs)} games")
    except Exception as exc:
        print(f"  Live refs fetch note: {exc}")

    # 3. NBA Head Coach Over-Roster + ATO EPV + Timeout Habits
    print(f"\n=== 3. NBA HEAD COACH OVER-ROSTER + ATO EPV + TIMEOUT HABITS [{time.perf_counter()-t0:.1f}s] ===")
    mdf = build_nba_match_features(tb16, schedule=sc16, league="nba", team_ratings=tr, team_roster=rost, team_xrapm=xr_rost)

    pbp_nba = load_prepared_pbp("nba", seasons=list(range(2021, 2028)))
    sm_nba, _ = fit_shot_dual_track_model(pbp_nba, league="nba", train_max_season=2025)
    em_nba = fit_epv_model(pbp_nba, league="nba", train_max_season=2025)

    coach_h = pd.read_parquet(NBA_CACHE_DIR / "nba_timeout_habits_coach.parquet")
    coach_df = build_coach_ratings(coach_h, mdf, pbp_df=pbp_nba, epv_model=em_nba, min_season=2016)
    coach_df.to_csv(NBA_CACHE_DIR / "v9_nba_coaches.csv", index=False)
    print("  Top 10 Active Head Coaches (2025-26, Over-Roster Margin + ATO EPV/100):")
    print(coach_df[coach_df["last_season"] >= 2025][["coach_name", "last_team", "games", "coach_mgn_eb", "ato_epv_100", "timeouts_per_game", "run_against_at_timeout"]].head(10).to_string(index=False))

    # 4. Half-Court vs Transition + xReb Box-Out Credit (NBA)
    print(f"\n=== 4. HALF-COURT VS TRANSITION & xREB BOX-OUT CREDIT (NBA & WNBA) [{time.perf_counter()-t0:.1f}s] ===")
    hustle = build_causal_hustle_ratings(pb16, gh, gl, schedule=sc16, league="nba")
    hc_nba = build_halfcourt_transition_and_xreb(pbp_nba, sm_nba, pb, sc, hustle_df=hustle, league="nba", seasons=list(range(2021, 2028)))
    hc_nba.to_csv(NBA_CACHE_DIR / "v9_nba_hc_trans_xreb.csv", index=False)
    print("  Top 8 NBA Half-Court Shot-Makers (>= 500 HC FGA):")
    print(hc_nba[hc_nba["hc_fga"] >= 500][["player_name", "team", "hc_fga", "hc_oe", "trans_oe", "trans_shot_share"]].head(8).to_string(index=False))
    print("  Top 8 NBA xReb Box-Out Rebounders (>= 1500 min):")
    print(hc_nba[hc_nba["tot_min"] >= 1500].sort_values("xreb_score", ascending=False)[["player_name", "team", "oreb_48", "dreb_48", "boxout_48", "xreb_score"]].head(8).to_string(index=False))

    # WNBA Half-Court vs Transition
    pbw, tbw, scw = load_league_cache("wnba")
    pbp_w = load_prepared_pbp("wnba", seasons=list(range(2022, 2027)))
    sm_w, _ = fit_shot_dual_track_model(pbp_w, league="wnba", train_max_season=2025)
    hc_w = build_halfcourt_transition_and_xreb(pbp_w, sm_w, pbw, scw, league="wnba", seasons=list(range(2022, 2027)))
    hc_w.to_csv(WNBA_CACHE_DIR / "v9_wnba_hc_trans_xreb.csv", index=False)
    print(f"  WNBA Half-Court/Transition exported: {len(hc_w)} players")

    # 5. Non-Additive 2-Man Lineup Synergy (NBA 2025-27 & WNBA 2024-26)
    print(f"\n=== 5. NON-ADDITIVE 2-MAN LINEUP SYNERGY [{time.perf_counter()-t0:.1f}s] ===")
    syn_nba = fit_two_man_lineup_synergy(stints, xrapm, player_box=pb16, league="nba", seasons=[2025, 2026, 2027], min_shared_poss=800.0)
    syn_nba.to_csv(NBA_CACHE_DIR / "v9_nba_synergy_pairs.csv", index=False)
    print("  Top 8 NBA 2-Man Synergy Pairs (2025-27, >= 800 shared poss):")
    print(syn_nba[["player_1", "player_2", "team_1", "shared_poss", "raw_net_100", "synergy_eb_100"]].head(8).to_string(index=False))

    stints_w, _ = load_or_extract_pbp_stints("wnba", seasons=list(range(2017, 2027)))
    p_imp_w, _ = build_causal_player_impact_and_roster(pbw[pbw["season"] >= 2017], schedule=scw[scw["season"] >= 2017], league="wnba")
    xrapm_w = build_causal_xrapm_ratings(stints_w, pbw[pbw["season"] >= 2017], player_impact=p_imp_w, schedule=scw[scw["season"] >= 2017], league="wnba")
    syn_w = fit_two_man_lineup_synergy(stints_w, xrapm_w, player_box=pbw, league="wnba", seasons=[2024, 2025, 2026], min_shared_poss=400.0)
    syn_w.to_csv(WNBA_CACHE_DIR / "v9_wnba_synergy_pairs.csv", index=False)
    print(f"  WNBA 2-Man Synergy exported: {len(syn_w)} pairs ({time.perf_counter()-t0:.1f}s total)")


if __name__ == "__main__":
    main()
