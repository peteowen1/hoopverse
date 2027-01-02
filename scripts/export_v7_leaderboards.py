r"""Export Men's NBA & Women's WNBA v7.0 Player Leaderboards (xRAPM, EPV, Hustle/Matchup DRAPM) out-of-git.

Writes clean JSON + CSV tables into ``C:\dev\local_odds_cache\{league}\v7_leaderboards.{json,csv}``
ready for ``inthegame.blog`` or scouting exploration. 100% strictly causal & market-free.
"""
from __future__ import annotations

import datetime as dt
import json
import pathlib
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from hoop_py import (
    XRAPMConfig,
    build_causal_hustle_ratings,
    build_causal_matchup_tracking_ratings,
    build_causal_pbp_epv_player_ratings,
    build_causal_player_impact_and_roster,
    build_causal_unified_def_prior,
    build_causal_unified_off_prior,
    build_causal_xrapm_ratings,
    build_player_bio_table,
    get_league_cache_dir,
    load_league_cache,
    load_league_player_core,
    load_nba_hustle_cache,
    load_nba_matchups_cache,
    load_or_extract_pbp_stints,
)
from hoop_py.bio_aging import attach_causal_bio_features
from hoop_py.constants import clean_player_box


def export_league_leaderboard(league: str, min_hist: int, target_season: int, min_minutes: float) -> pd.DataFrame:
    cdir = get_league_cache_dir(league)
    pb, _, sc = load_league_cache(league)
    pb = pb[pb["season"] >= min_hist].copy()
    sc = sc[sc["season"] >= min_hist].copy()
    szns = sorted(int(s) for s in pb["season"].dropna().unique())
    stints, _ = load_or_extract_pbp_stints(league, seasons=szns)
    p_imp, _ = build_causal_player_impact_and_roster(pb, schedule=sc, league=league)

    epv_p = cdir / f"per_game_epv_{league}_{2021 if league == 'nba' else 2022}_{max(szns)}.parquet"
    pg_epv = pd.read_parquet(epv_p) if epv_p.exists() else pd.DataFrame()
    c_epv = build_causal_pbp_epv_player_ratings(pg_epv, pb, sc, league=league) if not pg_epv.empty else None

    core = load_league_player_core(league)

    u_def = None
    u_off = None
    gh = gl = mo = md = pd.DataFrame()
    xr_cfg = XRAPMConfig()
    if league == "nba":
        gh, gl = load_nba_hustle_cache()
        mo, md = load_nba_matchups_cache()
        u_off = build_causal_unified_off_prior(
            pb[pb["season"] >= 2018],
            player_core=core if not core.empty else None,
            schedule=sc[sc["season"] >= 2018],
            league="nba",
        )
        if not gh.empty and not gl.empty and not md.empty:
            u_def = build_causal_unified_def_prior(
                pb[pb["season"] >= 2018],
                gh,
                gl,
                md,
                player_core=core if not core.empty else None,
                schedule=sc[sc["season"] >= 2018],
                league="nba",
            )
            xr_cfg = XRAPMConfig(
                prior_off_unified_weight=1.0,
                prior_def_unified_weight=1.0,
                ridge_lambda_off=8000.0,
                ridge_lambda_def=8000.0,
            )

    xr = build_causal_xrapm_ratings(
        stints,
        pb,
        player_impact=p_imp,
        pbp_epv_ratings=c_epv,
        unified_def_prior=u_def,
        unified_off_prior=u_off,
        schedule=sc,
        league=league,
        config=xr_cfg,
    )

    # Take latest strictly causal snapshot in target_season per player
    pbc = clean_player_box(pb[pb["season"] == target_season], schedule=sc[sc["season"] == target_season], league=league)
    act = pbc[~pbc["dnp"]]
    szn_agg = act.groupby("athlete_id", as_index=False).agg(
        player_name=("athlete_display_name", "last"),
        team=("team", "last"),
        pos=("pos_bucket", "last"),
        games=("game_id", "nunique"),
        tot_min=("minutes", "sum"),
        ppg=("points", "mean"),
        rpg=("rebounds", "mean"),
        apg=("assists", "mean"),
    )
    szn_agg["mpg"] = szn_agg["tot_min"] / np.maximum(1, szn_agg["games"])
    szn_agg = szn_agg[szn_agg["tot_min"] >= min_minutes].copy()

    xr_last = xr[xr["season"] == target_season].sort_values("gdate").groupby("athlete_id", as_index=False).last()
    board = szn_agg.merge(
        xr_last[["athlete_id", "gdate", "xrapm_off", "xrapm_def", "xrapm_net", "xrapm_poss_eff"]],
        on="athlete_id",
        how="inner",
    )

    if c_epv is not None:
        ep_last = c_epv[c_epv["season"] == target_season].sort_values("gdate").groupby("athlete_id", as_index=False).last()
        board = board.merge(
            ep_last[["athlete_id", "pbp_epv_pm", "pbp_shoot_oe_pm", "pbp_create_pm", "pbp_play_pm", "pbp_def_pm"]],
            on="athlete_id",
            how="left",
        )

    if not core.empty:
        bio = build_player_bio_table(core, league=league)
        board = attach_causal_bio_features(board, bio, league=league)

    if league == "nba":
        if u_off is not None and not u_off.empty:
            uo_l = u_off[u_off["season"] == target_season].sort_values("gdate").groupby("athlete_id", as_index=False).last()
            board = board.merge(uo_l[["athlete_id", "unified_off_prior"]], on="athlete_id", how="left")
        if u_def is not None and not u_def.empty:
            ud_l = u_def[u_def["season"] == target_season].sort_values("gdate").groupby("athlete_id", as_index=False).last()
            board = board.merge(ud_l[["athlete_id", "unified_def_prior"]], on="athlete_id", how="left")
        if not gh.empty and not gl.empty:
            hu = build_causal_hustle_ratings(pb[pb["season"] >= 2018], gh, gl, schedule=sc[sc["season"] >= 2018], league="nba")
            hu_l = hu[hu["season"] == target_season].sort_values("gdate").groupby("athlete_id", as_index=False).last()
            board = board.merge(hu_l[["athlete_id", "hustle_def_pm", "hustle_boxout_pm"]], on="athlete_id", how="left")
        if not mo.empty and not md.empty:
            ma = build_causal_matchup_tracking_ratings(pb[pb["season"] >= 2018], mo, md, schedule=sc[sc["season"] >= 2018], league="nba")
            ma_l = ma[ma["season"] == target_season].sort_values("gdate").groupby("athlete_id", as_index=False).last()
            board = board.merge(ma_l[["athlete_id", "matchup_def_dpts100", "matchup_dfg2_pct"]], on="athlete_id", how="left")
        board["def_tracking_blend"] = 0.5 * board.get("hustle_def_pm", 0.0).fillna(0.0) + 0.5 * board.get("matchup_def_dpts100", 0.0).fillna(0.0)

    board = board.sort_values("xrapm_net", ascending=False).reset_index(drop=True)
    board["rank"] = np.arange(1, len(board) + 1)
    board["gdate"] = pd.to_datetime(board["gdate"]).dt.strftime("%Y-%m-%d")

    num_cols = board.select_dtypes(include=[np.number]).columns
    for c in num_cols:
        if c not in ("rank", "games"):
            board[c] = board[c].round(2)

    out_csv = cdir / f"v7_leaderboard_{league}_{target_season}.csv"
    out_json = cdir / f"v7_leaderboard_{league}_{target_season}.json"
    board.to_csv(out_csv, index=False)
    payload = {
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "league": league,
        "season": target_season,
        "model_version": "v7.0",
        "min_minutes": min_minutes,
        "n_players": int(len(board)),
        "players": board.to_dict(orient="records"),
    }
    tmp = out_json.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(out_json)

    print(f"\n=== {league.upper()} {target_season} v7.0 LEADERBOARD (n={len(board)} >= {min_minutes:.0f}m -> {out_json.name}) ===")
    cols_show = [c for c in ("rank", "player_name", "team", "age_at_game", "mpg", "xrapm_off", "xrapm_def", "xrapm_net", "unified_off_prior", "unified_def_prior") if c in board.columns]
    print(board[cols_show].head(10).to_string(index=False))
    return board


if __name__ == "__main__":
    export_league_leaderboard("wnba", min_hist=2016, target_season=2026, min_minutes=300.0)
    export_league_leaderboard("nba", min_hist=2015, target_season=2027, min_minutes=350.0)
