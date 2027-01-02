"""Build & publish compact Basketball (NBA & WNBA) Parquets to Cloudflare R2 (`inthegame-data/basketball/`).

Publishes 9 compact, hyparquet-friendly Parquets powering `https://inthegame.blog/basketball/`:
  1. `basketball/nba-players.parquet`   — NBA 2027 xRAPM + PBP EPV + Hustle/Matchup DRAPM + v8 xShot/Passer/Gravity + v9 Half-Court/Transition & xReb
  2. `basketball/wnba-players.parquet`  — WNBA 2026 xRAPM + PBP EPV + v8 xShot/Passer/Gravity + v9 Half-Court/Transition & xReb
  3. `basketball/teams.parquet`         — NBA (30 teams, 2027) & WNBA (15 teams, 2026) Opponent-Adjusted Ridge Team Ratings
  4. `basketball/matches.parquet`       — Live upcoming NBA v9.0 match forecasts (with Referee Crew tendencies)
  5. `basketball/props.parquet`         — Live upcoming NBA v9.0 player prop projections + Correlated Copula DD/TD %
  6. `basketball/futures.parquet`       — 2026-27 NBA Season, Play-In, Playoff Bracket & Draft Lottery Simulator (10,000 trials)
  7. `basketball/coaches.parquet`       — NBA Head Coach Over-Roster Margin + ATO EPV/100 + Timeout Habits (2016-2026)
  8. `basketball/referees.parquet`      — Official NBA Referee Crew Tendencies (PF/FTA/Totals/Home Whistle OE, 2016-2027)
  9. `basketball/synergy.parquet`       — Non-Additive 2-Man Lineup Synergy (NBA 2025-27 & WNBA 2024-26)
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import subprocess
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from hoop_py import (
    NBA_CACHE_DIR,
    WNBA_CACHE_DIR,
    build_causal_team_ratings,
    load_league_cache,
)
from hoop_py.constants import normalize_pos_bucket
from hoop_py.live import NBA_ABBR_TO_FULL_NAME

OUT_DIR = pathlib.Path(r"C:\dev\local_odds_cache\r2_basketball")
R2_BUCKET = "inthegame-data"
R2_PREFIX = "basketball"

WNBA_ABBR_TO_FULL_NAME: dict[str, str] = {
    "ATL": "Atlanta Dream", "CHI": "Chicago Sky", "CON": "Connecticut Sun",
    "DAL": "Dallas Wings", "GS": "Golden State Valkyries", "IND": "Indiana Fever",
    "LA": "Los Angeles Sparks", "LV": "Las Vegas Aces", "MIN": "Minnesota Lynx",
    "NY": "New York Liberty", "PHX": "Phoenix Mercury", "POR": "Portland Fire",
    "SEA": "Seattle Storm", "TOR": "Toronto Tempo", "WSH": "Washington Mystics",
}


def _clean_id(s: pd.Series) -> pd.Series:
    return s.astype(str).str.replace(r"\.0$", "", regex=True).str.strip()


def _build_players_parquet(
    league: str,
    v7_csv: pathlib.Path,
    v8_csv: pathlib.Path,
    season: int,
    hc_csv: pathlib.Path | None = None,
) -> pd.DataFrame:
    v7 = pd.read_csv(v7_csv)
    v8 = pd.read_csv(v8_csv)
    v7["athlete_id"] = _clean_id(v7["athlete_id"])
    v8["athlete_id"] = _clean_id(v8["athlete_id"])

    skill_cols = [
        "athlete_id", "poss_off_raw", "gravity_xpts_off", "deterrence_xpts_def", "xpts_net",
        "conv_resid_off", "conv_resid_def", "fga_total", "xshot_oe_all", "fga_rim", "xshot_oe_rim",
        "fga_mid2", "xshot_oe_mid2", "fga_corner3", "xshot_oe_corner3", "fga_ab3", "xshot_oe_ab3",
        "n_assists", "passer_sq_created", "passer_total_sq_val",
    ]
    v8_keep = v8[[c for c in skill_cols if c in v8.columns]].drop_duplicates("athlete_id")
    df = v7.merge(v8_keep, on="athlete_id", how="left")

    if hc_csv is not None and hc_csv.exists():
        hc = pd.read_csv(hc_csv)
        hc["athlete_id"] = _clean_id(hc["athlete_id"])
        hc_cols = [
            "athlete_id", "hc_fga", "hc_xpts", "hc_oe", "trans_fga", "trans_xpts",
            "trans_oe", "trans_shot_share", "oreb_48", "dreb_48", "boxout_48", "xreb_score",
        ]
        df = df.merge(hc[[c for c in hc_cols if c in hc.columns]].drop_duplicates("athlete_id"), on="athlete_id", how="left")
    df["league"] = league.upper()
    df["season"] = int(season)
    df["pos_group"] = df["pos"].map(normalize_pos_bucket)

    # Attach 1-, 2-, 3-year DARKO delta-method forward xRAPM career trajectory projections
    try:
        from hoop_py import build_player_bio_table, fit_aging_and_draft_priors, load_league_player_core
        pb_l, _, sc_l = load_league_cache(league)
        core_l = load_league_player_core(league)
        if not core_l.empty:
            bio_l = build_player_bio_table(core_l, league=league)
            ag_m = fit_aging_and_draft_priors(pb_l[pb_l["season"] >= 2010], bio_l, schedule=sc_l[sc_l["season"] >= 2010], league=league, train_max_season=2025)
            y1, y2, y3 = ag_m.project_3yr_xrapm(
                pd.to_numeric(df["xrapm_net"], errors="coerce").fillna(0.0).to_numpy(float),
                pd.to_numeric(df["age_at_game"], errors="coerce").fillna(25.5).to_numpy(float),
            )
            df["proj_yr1"] = y1
            df["proj_yr2"] = y2
            df["proj_yr3"] = y3
            df["proj_3yr_delta"] = np.round(y3 - pd.to_numeric(df["xrapm_net"], errors="coerce").fillna(0.0).to_numpy(float), 2)
    except Exception:
        for c_p in ("proj_yr1", "proj_yr2", "proj_yr3", "proj_3yr_delta"):
            df[c_p] = np.nan

    # Ensure optional NBA-only tracking cols exist cleanly on WNBA too (NaN -> float64)
    for opt in ("unified_off_prior", "unified_def_prior", "hustle_def_pm", "hustle_boxout_pm", "matchup_def_dpts100", "def_tracking_blend", "boxout_48"):
        if opt not in df.columns:
            df[opt] = np.nan

    keep_cols = [
        "league", "season", "rank", "athlete_id", "player_name", "team", "pos", "pos_group",
        "games", "tot_min", "mpg", "ppg", "rpg", "apg", "age_at_game",
        "xrapm_net", "xrapm_off", "xrapm_def", "unified_off_prior", "unified_def_prior",
        "proj_yr1", "proj_yr2", "proj_yr3", "proj_3yr_delta",
        "pbp_epv_pm", "pbp_shoot_oe_pm",
        "pbp_create_pm", "pbp_play_pm", "pbp_def_pm",
        "hustle_def_pm", "matchup_def_dpts100", "def_tracking_blend",
        "gravity_xpts_off", "deterrence_xpts_def", "xpts_net", "conv_resid_off", "conv_resid_def",
        "fga_total", "xshot_oe_all", "xshot_oe_rim", "xshot_oe_mid2", "xshot_oe_corner3", "xshot_oe_ab3",
        "n_assists", "passer_sq_created", "passer_total_sq_val",
        "hc_fga", "hc_xpts", "hc_oe", "trans_fga", "trans_xpts", "trans_oe", "trans_shot_share",
        "oreb_48", "dreb_48", "boxout_48", "xreb_score",
    ]
    out = df[[c for c in keep_cols if c in df.columns]].copy()
    # Cast ints to int32 (avoids BigInt friction in JS hyparquet) and round floats cleanly
    for c in ("season", "rank", "games", "fga_total", "n_assists", "hc_fga", "trans_fga"):
        if c in out.columns:
            out[c] = pd.to_numeric(out[c], errors="coerce").fillna(0).astype(np.int32)
    for c in out.columns:
        if pd.api.types.is_float_dtype(out[c]):
            dp = 4 if c in ("xshot_oe_all", "xshot_oe_rim", "xshot_oe_mid2", "xshot_oe_corner3", "xshot_oe_ab3", "passer_sq_created", "hc_oe", "trans_oe") else (3 if c in ("hc_xpts", "trans_xpts", "trans_shot_share") else 2)
            out[c] = out[c].round(dp).astype(np.float64)
    return out.sort_values("xrapm_net", ascending=False).reset_index(drop=True)


def _build_teams_parquet() -> pd.DataFrame:
    rows = []
    for league, min_szn, target_szn, name_map in [
        ("nba", 2023, 2027, NBA_ABBR_TO_FULL_NAME),
        ("wnba", 2023, 2026, WNBA_ABBR_TO_FULL_NAME),
    ]:
        _, tb, sc = load_league_cache(league)
        tb_s = tb[tb["season"] >= min_szn].copy()
        sc_s = sc[sc["season"] >= min_szn].copy()
        tr = build_causal_team_ratings(tb_s, schedule=sc_s, league=league)
        tr_t = tr[tr["season"] == target_szn].sort_values("gdate").groupby("team", as_index=False).tail(1).copy()

        # Compute actual W-L record for target_szn from team_box
        from hoop_py.constants import clean_team_box
        tb_c = clean_team_box(tb_s[tb_s["season"] == target_szn], schedule=sc_s, league=league)
        rec = tb_c.groupby("team", as_index=False).agg(
            games=("team_score", "size"),
            wins=("team_score", lambda s: int((s.to_numpy() > tb_c.loc[s.index, "opponent_team_score"].to_numpy()).sum())),
            ppg=("team_score", "mean"),
            opp_ppg=("opponent_team_score", "mean"),
        )
        rec["losses"] = rec["games"] - rec["wins"]
        tr_t = tr_t.merge(rec, on="team", how="left")
        tr_t["league"] = league.upper()
        tr_t["season"] = np.int32(target_szn)
        tr_t["team_name"] = tr_t["team"].map(lambda t: name_map.get(str(t), str(t)))
        tr_t["as_of_date"] = tr_t["gdate"].astype(str).str.slice(0, 10)
        tr_t = tr_t.sort_values("net_slow", ascending=False).reset_index(drop=True)
        tr_t["rank"] = np.arange(1, len(tr_t) + 1, dtype=np.int32)
        keep = [
            "league", "season", "rank", "team", "team_name", "games", "wins", "losses",
            "ppg", "opp_ppg", "ortg_slow", "drtg_slow", "net_slow", "net_fast", "pace_slow",
            "efg_off", "efg_def", "tov_off", "tov_def", "orb_off", "ftr_off", "as_of_date",
        ]
        sub = tr_t[[c for c in keep if c in tr_t.columns]].copy()
        for c in ("games", "wins", "losses"):
            sub[c] = pd.to_numeric(sub[c], errors="coerce").fillna(0).astype(np.int32)
        for c in sub.columns:
            if pd.api.types.is_float_dtype(sub[c]):
                dp = 3 if c in ("efg_off", "efg_def", "tov_off", "tov_def", "orb_off", "ftr_off") else 2
                sub[c] = sub[c].round(dp).astype(np.float64)
        rows.append(sub)
    return pd.concat(rows, ignore_index=True)


def _build_upcoming_parquets(slate_path: pathlib.Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    slate = json.loads(slate_path.read_text(encoding="utf-8"))
    gen_at = str(slate.get("generated_at_utc", ""))
    model_v = str(slate.get("model_version", "v8.1"))
    pdf_lbl = str(slate.get("nba_injury_report_label", ""))

    m_rows = []
    for m in slate.get("matches", []):
        m_rows.append({
            "league": "NBA",
            "model_version": model_v,
            "generated_at_utc": gen_at,
            "injury_report": pdf_lbl,
            "game_id": str(m["game_id"]),
            "game_date": str(m.get("game_date", "")),
            "game_date_time": str(m.get("game_date_time", "")),
            "lineups_confirmed": bool(m.get("lineups_confirmed", False)),
            "away_team": str(m["away_team"]),
            "away_team_name": str(m.get("away_team_name", m["away_team"])),
            "home_team": str(m["home_team"]),
            "home_team_name": str(m.get("home_team_name", m["home_team"])),
            "pred_margin": float(m["pred_margin"]),
            "pred_margin_sd": float(m["pred_margin_sd"]),
            "p_home_win": float(m["p_home_win"]),
            "p_away_win": float(m.get("p_away_win", 1.0 - float(m["p_home_win"]))),
            "pred_total": float(m["pred_total"]),
            "pred_total_sd": float(m.get("pred_total_sd", 18.7)),
            "home_net": float(m.get("home_net_slow", 0.0)),
            "away_net": float(m.get("away_net_slow", 0.0)),
            "home_out": ", ".join(m.get("home_out_players", [])),
            "away_out": ", ".join(m.get("away_out_players", [])),
            "home_q": ", ".join(m.get("home_questionable_players", [])),
            "away_q": ", ".join(m.get("away_questionable_players", [])),
            "referees": ", ".join(m.get("referees", [])),
            "ref_tot_pts_oe": float(m.get("ref_tot_pts_oe", 0.0)),
            "ref_pf_oe": float(m.get("ref_pf_oe", 0.0)),
        })
    matches_df = pd.DataFrame(m_rows)

    p_rows = []
    for p in slate.get("player_props", []):
        props = p.get("props", {})
        p_rows.append({
            "league": "NBA",
            "model_version": model_v,
            "generated_at_utc": gen_at,
            "game_id": str(p["game_id"]),
            "game_date": str(p.get("game_date", "")),
            "game_date_time": str(p.get("game_date_time", "")),
            "team": str(p["team"]),
            "opponent": str(p["opponent"]),
            "is_home": bool(p.get("is_home", False)),
            "athlete_id": str(p["athlete_id"]),
            "player_name": str(p["player_name"]),
            "injury_status": str(p.get("injury_status", "ACTIVE")),
            "prop_model_mode": str(p.get("prop_model_mode", "pre_lineup")),
            "pred_minutes": float(p.get("pred_minutes", 0.0)),
            "points": float(props.get("points", {}).get("mean", 0.0)),
            "points_sd": float(props.get("points", {}).get("sd", 0.0)),
            "rebounds": float(props.get("rebounds", {}).get("mean", 0.0)),
            "rebounds_sd": float(props.get("rebounds", {}).get("sd", 0.0)),
            "assists": float(props.get("assists", {}).get("mean", 0.0)),
            "assists_sd": float(props.get("assists", {}).get("sd", 0.0)),
            "fg3m": float(props.get("fg3m", {}).get("mean", 0.0)),
            "fg3m_sd": float(props.get("fg3m", {}).get("sd", 0.0)),
            "pra": float(props.get("pra", {}).get("mean", 0.0)),
            "pra_sd": float(props.get("pra", {}).get("sd", 0.0)),
            "p_double_double": float(p.get("p_double_double", 0.0)),
            "p_triple_double": float(p.get("p_triple_double", 0.0)),
        })
    props_df = pd.DataFrame(p_rows)
    if not props_df.empty:
        props_df = props_df.sort_values("points", ascending=False).reset_index(drop=True)
    return matches_df, props_df


def _upload_r2(local_path: pathlib.Path, key: str) -> None:
    import shutil
    npx = shutil.which("npx.cmd") or shutil.which("npx") or r"C:\Program Files\nodejs\npx.cmd"
    cmd = [
        npx, "--yes", "wrangler", "r2", "object", "put",
        f"{R2_BUCKET}/{key}",
        "--file", str(local_path),
        "--remote",
        "--content-type", "application/octet-stream",
        "--cache-control", "public, max-age=300",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, shell=False, cwd=r"C:\dev\inthegame-blog")
    if res.returncode != 0:
        raise RuntimeError(f"R2 upload failed for {key}:\n{res.stdout}\n{res.stderr}")
    print(f"  [R2 OK] {R2_BUCKET}/{key} ({local_path.stat().st_size:,} bytes)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Build & publish Basketball R2 Parquets for inthegame.blog")
    ap.add_argument("--no-upload", action="store_true", help="Write local parquets only (skip R2 upload).")
    ap.add_argument("--upcoming-only", action="store_true", help="Only refresh matches.parquet & props.parquet.")
    ap.add_argument("--refresh-futures", action="store_true", help="Re-run 10,000-trial 2026-27 NBA Season/Playoff/Lottery sim and publish futures.parquet.")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    to_upload: list[tuple[pathlib.Path, str]] = []

    if not args.upcoming_only:
        nba_df = _build_players_parquet(
            "nba",
            NBA_CACHE_DIR / "v7_leaderboard_nba_2027.csv",
            NBA_CACHE_DIR / "v8_skill_ratings_nba_2027.csv",
            2027,
            hc_csv=NBA_CACHE_DIR / "v9_nba_hc_trans_xreb.csv",
        )
        p_nba = OUT_DIR / "nba-players.parquet"
        nba_df.to_parquet(p_nba, index=False)
        print(f"Built {p_nba.name}: {len(nba_df)} rows, {len(nba_df.columns)} cols")
        to_upload.append((p_nba, f"{R2_PREFIX}/nba-players.parquet"))
        to_upload.append((p_nba, f"{R2_PREFIX}/nba-players-v9.parquet"))

        wnba_df = _build_players_parquet(
            "wnba",
            WNBA_CACHE_DIR / "v7_leaderboard_wnba_2026.csv",
            WNBA_CACHE_DIR / "v8_skill_ratings_wnba_2026.csv",
            2026,
            hc_csv=WNBA_CACHE_DIR / "v9_wnba_hc_trans_xreb.csv",
        )
        p_wnba = OUT_DIR / "wnba-players.parquet"
        wnba_df.to_parquet(p_wnba, index=False)
        print(f"Built {p_wnba.name}: {len(wnba_df)} rows, {len(wnba_df.columns)} cols")
        to_upload.append((p_wnba, f"{R2_PREFIX}/wnba-players.parquet"))
        to_upload.append((p_wnba, f"{R2_PREFIX}/wnba-players-v9.parquet"))

        teams_df = _build_teams_parquet()
        p_teams = OUT_DIR / "teams.parquet"
        teams_df.to_parquet(p_teams, index=False)
        print(f"Built {p_teams.name}: {len(teams_df)} rows ({int((teams_df['league']=='NBA').sum())} NBA + {int((teams_df['league']=='WNBA').sum())} WNBA)")
        to_upload.append((p_teams, f"{R2_PREFIX}/teams.parquet"))

        # v9.0 Ecosystem tables: Season/Playoff Futures, Coaches, Referees, 2-Man Synergy
        if not args.refresh_futures:
            sim_csv = NBA_CACHE_DIR / "v9_nba_2027_season_sim.csv"
            if sim_csv.exists():
                f_df = pd.read_csv(sim_csv)
                for c in ("cur_wins", "cur_losses", "rem_games"):
                    if c in f_df.columns:
                        f_df[c] = pd.to_numeric(f_df[c], errors="coerce").fillna(0).astype(np.int32)
                p_fut = OUT_DIR / "futures.parquet"
                f_df.to_parquet(p_fut, index=False)
                print(f"Built {p_fut.name}: {len(f_df)} rows")
                to_upload.append((p_fut, f"{R2_PREFIX}/futures.parquet"))

        coach_csv = NBA_CACHE_DIR / "v9_nba_coaches.csv"
        if coach_csv.exists():
            c_df = pd.read_csv(coach_csv)
            for c in ("games", "last_season", "ato_poss_w", "challenge_timeouts"):
                if c in c_df.columns:
                    c_df[c] = pd.to_numeric(c_df[c], errors="coerce").fillna(0).astype(np.int32)
            p_cch = OUT_DIR / "coaches.parquet"
            c_df.to_parquet(p_cch, index=False)
            print(f"Built {p_cch.name}: {len(c_df)} rows")
            to_upload.append((p_cch, f"{R2_PREFIX}/coaches.parquet"))

        ref_csv = NBA_CACHE_DIR / "v9_nba_referees.csv"
        if ref_csv.exists():
            r_df = pd.read_csv(ref_csv)
            for c in ("games", "last_season"):
                if c in r_df.columns:
                    r_df[c] = pd.to_numeric(r_df[c], errors="coerce").fillna(0).astype(np.int32)
            p_ref = OUT_DIR / "referees.parquet"
            r_df.to_parquet(p_ref, index=False)
            print(f"Built {p_ref.name}: {len(r_df)} rows")
            to_upload.append((p_ref, f"{R2_PREFIX}/referees.parquet"))

        syn_parts = []
        for lg_s, scsv in [("NBA", NBA_CACHE_DIR / "v9_nba_synergy_pairs.csv"), ("WNBA", WNBA_CACHE_DIR / "v9_wnba_synergy_pairs.csv")]:
            if scsv.exists():
                sd = pd.read_csv(scsv).head(250).copy()
                sd["league"] = lg_s
                syn_parts.append(sd)
        if syn_parts:
            s_df = pd.concat(syn_parts, ignore_index=True)
            s_df["shared_poss"] = pd.to_numeric(s_df["shared_poss"], errors="coerce").fillna(0).astype(np.int32)
            p_syn = OUT_DIR / "synergy.parquet"
            s_df.to_parquet(p_syn, index=False)
            print(f"Built {p_syn.name}: {len(s_df)} rows")
            to_upload.append((p_syn, f"{R2_PREFIX}/synergy.parquet"))

    if args.refresh_futures:
        from hoop_py import simulate_nba_season_and_playoffs
        pb_f, tb_f, sc_f = load_league_cache("nba")
        xr_pq = NBA_CACHE_DIR / "v9_nba_player_xrapm_latest.parquet"
        lb_p = NBA_CACHE_DIR / "v7_leaderboard_nba_2027.csv"
        if xr_pq.exists():
            xr_f = pd.read_parquet(xr_pq)[["athlete_id", "xrapm_net"]]
        elif lb_p.exists():
            xr_f = pd.read_csv(lb_p)[["athlete_id", "xrapm_net"]]
        else:
            xr_f = None
        f_df = simulate_nba_season_and_playoffs(
            tb_f, sc_f, player_box=pb_f, player_xrapm=xr_f, season=2027, n_sim=10000, seed=42
        )
        f_df.to_csv(NBA_CACHE_DIR / "v9_nba_2027_season_sim.csv", index=False)
        for c in ("cur_wins", "cur_losses", "rem_games"):
            if c in f_df.columns:
                f_df[c] = pd.to_numeric(f_df[c], errors="coerce").fillna(0).astype(np.int32)
        p_fut = OUT_DIR / "futures.parquet"
        f_df.to_parquet(p_fut, index=False)
        print(f"Refreshed {p_fut.name}: {len(f_df)} rows (10k Monte Carlo trials, Match + Playoff-Star composite)")
        to_upload.append((p_fut, f"{R2_PREFIX}/futures.parquet"))

    slate_p = NBA_CACHE_DIR / "upcoming_nba_slate.json"
    if slate_p.exists():
        m_df, p_df = _build_upcoming_parquets(slate_p)
        p_m = OUT_DIR / "matches.parquet"
        p_pr = OUT_DIR / "props.parquet"
        m_df.to_parquet(p_m, index=False)
        p_df.to_parquet(p_pr, index=False)
        print(f"Built {p_m.name}: {len(m_df)} rows | {p_pr.name}: {len(p_df)} rows")
        to_upload.append((p_m, f"{R2_PREFIX}/matches.parquet"))
        to_upload.append((p_m, f"{R2_PREFIX}/matches-v9.parquet"))
        to_upload.append((p_pr, f"{R2_PREFIX}/props.parquet"))
        to_upload.append((p_pr, f"{R2_PREFIX}/props-v9.parquet"))

    if not args.no_upload:
        for lp, key in to_upload:
            _upload_r2(lp, key)
        print("All Basketball Parquets published to R2!")


if __name__ == "__main__":
    main()
