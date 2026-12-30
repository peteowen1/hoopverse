"""Build & export Data-Driven Empirical-Bayes Skill Ratings for NBA (2021-2027) & WNBA (2022-2026).

Produces strictly causal OOS-verified skill ratings & exports leaderboards out of git to
`C:\\dev\\local_odds_cache\\{nba,wnba}\\v8_skill_ratings_{league}_{max_szn}.{csv,json}`:
  1. DerSimonian-Laird EB xShot Zone Finishing (Rim / Mid2 / Corner-3 / Above-Break-3 / All)
  2. Zero-Double-Counted Joint (Shooter + Passer) Assisted Shot-Quality Creation
  3. 5-on-5 Off-Ball Spacing/Gravity (Off xPts-RAPM) & Defensive Shot-Quality Deterrence (Def xPts-DRAPM)
"""
from __future__ import annotations

import json
import pathlib
import sys
import time
import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from hoop_py import (
    fit_shot_dual_track_model,
    load_league_cache,
    load_or_extract_pbp_stints,
    load_prepared_pbp,
)
from hoop_py.skill_models import (
    fit_joint_shooter_passer_shot_quality,
    fit_spacing_gravity_and_deterrence,
    fit_xshot_eb_finishing_ratings,
)


def _weighted_corr(x: np.ndarray, y: np.ndarray, w: np.ndarray) -> float:
    ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(w) & (w > 0)
    if ok.sum() < 10:
        return float("nan")
    xv, yv, wv = x[ok], y[ok], w[ok]
    mx = np.average(xv, weights=wv)
    my = np.average(yv, weights=wv)
    cov = np.sum(wv * (xv - mx) * (yv - my))
    vx = np.sum(wv * (xv - mx) ** 2)
    vy = np.sum(wv * (yv - my) ** 2)
    return float(cov / max(1e-12, np.sqrt(vx * vy)))


def run_league(league: str, seasons: list[int], train_max: int = 2025) -> None:
    t0 = time.perf_counter()
    print(f"\n{'=' * 86}\n  HOOPVERSE v8 SKILL MODELS — {league.upper()} (Seasons {min(seasons)}-{max(seasons)})\n{'=' * 86}")

    pb, _, sc = load_league_cache(league)
    from hoop_py.constants import clean_player_box
    pb_c = clean_player_box(pb[pb["season"].isin(seasons)].copy(), schedule=sc[sc["season"].isin(seasons)].copy(), league=league)
    names = (
        pb_c.sort_values("gdate")
        .groupby("athlete_id", as_index=False)
        .agg(player_name=("athlete_display_name", "last"), team=("team", "last"), pos=("athlete_position_abbreviation", "last"))
    )

    # 1. Load PBP shots & predict strictly OOF/OOS player-blind xpts_geo (fit strictly <= train_max!)
    pbp_in = load_prepared_pbp(league, seasons=seasons)
    sm, shots = fit_shot_dual_track_model(pbp_in, league=league, train_max_season=train_max)
    shots = shots.copy()
    shots["actual_shot_pts"] = shots["is_made_shot"].to_numpy(float) * np.where(shots["is_three"].to_numpy(float) > 0.5, 3.0, 2.0)
    xpts_geo = shots["xpts_geo_oof"].to_numpy(float)

    # Strict OOS stability check: Train <= train_max -> Test > train_max
    xshot_tr, eb_tr = fit_xshot_eb_finishing_ratings(shots, xpts_geo, max_season=train_max)
    xshot_te_raw = (
        shots[shots["season"] > train_max]
        .assign(pts_oe=lambda d: d["actual_shot_pts"].to_numpy(float) - xpts_geo[shots["season"].to_numpy() > train_max])
        .groupby(shots.loc[shots["season"] > train_max, "shooter_player_id"].astype(str), as_index=False)
        .agg(te_fga=("pts_oe", "size"), te_oe=("pts_oe", "mean"))
        .rename(columns={"shooter_player_id": "athlete_id"})
    )
    j_xs = xshot_tr.merge(xshot_te_raw, on="athlete_id", how="inner")
    j_xs["raw_tr_oe"] = j_xs["raw_pts_oe_total"] / np.maximum(1.0, j_xs["fga_total"])
    r_eb = _weighted_corr(j_xs["xshot_oe_all"].to_numpy(float), j_xs["te_oe"].to_numpy(float), j_xs["te_fga"].to_numpy(float))
    r_raw = _weighted_corr(j_xs["raw_tr_oe"].to_numpy(float), j_xs["te_oe"].to_numpy(float), j_xs["te_fga"].to_numpy(float))
    print(f"  DerSimonian-Laird EB k_prior (Train <= {train_max}): " + ", ".join(f"{z}={v['k_prior']:.1f}" for z, v in eb_tr.items()))
    print(f"  OOS xShot Finishing Stability (n={len(j_xs)} players, >={train_max+1}): EB r={r_eb:+.4f} vs Raw unshrunk r={r_raw:+.4f}")

    # 2. Joint (Shooter + Passer) Shot-Quality Creation OOS stability check
    pass_tr = fit_joint_shooter_passer_shot_quality(shots, xpts_geo, max_season=train_max)
    pass_te = fit_joint_shooter_passer_shot_quality(shots, xpts_geo, min_season=train_max + 1)
    j_pa = pass_tr.merge(pass_te[["athlete_id", "n_assists", "passer_sq_raw"]], on="athlete_id", how="inner", suffixes=("_tr", "_te"))
    r_pa = _weighted_corr(j_pa["passer_sq_created"].to_numpy(float), j_pa["passer_sq_raw_te"].to_numpy(float), j_pa["n_assists_te"].to_numpy(float))
    print(f"  OOS Joint Passer Shot-Quality Created Stability (n={len(j_pa)}): r={r_pa:+.4f}")

    # 3. 5-on-5 Per-Shot Off-Ball Spacing/Gravity & Defensive Deterrence OOS check (zero OREB/self-shot confound!)
    stint_szns = list(range(2015, 2028)) if league == "nba" else list(range(2017, 2027))
    stints_all, _ = load_or_extract_pbp_stints(league, seasons=stint_szns)
    stints = stints_all[stints_all["season"].isin(seasons)].copy()
    lam = 2500.0 if league == "nba" else 1200.0
    grav_tr = fit_spacing_gravity_and_deterrence(
        stints, shots_df=shots, xpts_geo=xpts_geo, max_season=train_max, lam_off=lam, lam_def=lam, league=league,
    )
    grav_te = fit_spacing_gravity_and_deterrence(
        stints, shots_df=shots, xpts_geo=xpts_geo, min_season=train_max + 1, lam_off=lam, lam_def=lam, league=league,
    )
    j_gr = grav_tr.merge(grav_te[["athlete_id", "poss_off_raw", "gravity_xpts_off", "deterrence_xpts_def"]], on="athlete_id", how="inner", suffixes=("_tr", "_te"))
    r_go = _weighted_corr(j_gr["gravity_xpts_off_tr"].to_numpy(float), j_gr["gravity_xpts_off_te"].to_numpy(float), j_gr["poss_off_raw_te"].to_numpy(float))
    r_gd = _weighted_corr(j_gr["deterrence_xpts_def_tr"].to_numpy(float), j_gr["deterrence_xpts_def_te"].to_numpy(float), j_gr["poss_off_raw_te"].to_numpy(float))
    print(f"  OOS 5v5 Per-Shot Gravity/Deterrence Stability (n={len(j_gr)}): Off-Ball Gravity r={r_go:+.4f} | Def Deterrence r={r_gd:+.4f}")

    # Fit full current leaderboards (through max(seasons))
    xshot_full, eb_full = fit_xshot_eb_finishing_ratings(shots, xpts_geo)
    pass_full = fit_joint_shooter_passer_shot_quality(shots, xpts_geo)
    grav_full = fit_spacing_gravity_and_deterrence(stints, shots_df=shots, xpts_geo=xpts_geo, lam_off=lam, lam_def=lam, league=league)

    board = (
        grav_full
        .merge(xshot_full, on="athlete_id", how="outer")
        .merge(pass_full[["athlete_id", "n_assists", "passer_sq_created", "passer_total_sq_val"]], on="athlete_id", how="left")
        .merge(names, on="athlete_id", how="left")
    )
    # Keep active players from latest 2 seasons with meaningful volume
    active_ids = set(pb_c[pb_c["season"] >= max(seasons) - 1]["athlete_id"].astype(str).unique())
    min_poss = 1500.0 if league == "nba" else 600.0
    board_act = board[board["athlete_id"].isin(active_ids) & (board["poss_off_raw"].fillna(0) >= min_poss)].copy()

    print(f"\n  Top 8 Off-Ball Spacing/Gravity (gravity_xpts_off, pts/100 poss, {league.upper()}):")
    for r in board_act.sort_values("gravity_xpts_off", ascending=False).head(8).itertuples(index=False):
        print(f"    {str(r.player_name):24s} ({str(r.team):3s}) | Gravity={r.gravity_xpts_off:+.2f} | ConvOff={r.conv_resid_off:+.2f} | xShotOE={r.xshot_oe_all:+.3f} | PasserSQ={float(r.passer_sq_created or 0):+.3f}")

    print(f"\n  Top 8 Defensive Shot-Quality Deterrence (deterrence_xpts_def, pts/100 poss, {league.upper()}):")
    for r in board_act.sort_values("deterrence_xpts_def", ascending=False).head(8).itertuples(index=False):
        print(f"    {str(r.player_name):24s} ({str(r.team):3s}) | Deterrence={r.deterrence_xpts_def:+.2f} | ConvDef={r.conv_resid_def:+.2f} | xPtsNet={r.xpts_net:+.2f}")

    print(f"\n  Top 8 xShot Zone Finishers (xshot_oe_all, pts/shot over geo, min 300 FGA, {league.upper()}):")
    fin_cut = 300 if league == "nba" else 150
    for r in board_act[board_act["fga_total"].fillna(0) >= fin_cut].sort_values("xshot_oe_all", ascending=False).head(8).itertuples(index=False):
        print(f"    {str(r.player_name):24s} ({str(r.team):3s}) | All={r.xshot_oe_all:+.3f} (Rim={r.xshot_oe_rim:+.3f}, Mid={r.xshot_oe_mid2:+.3f}, C3={r.xshot_oe_corner3:+.3f}, AB3={r.xshot_oe_ab3:+.3f}) | FGA={int(r.fga_total)}")

    print(f"\n  Top 8 Joint Passer Shot-Quality Creators (passer_sq_created, min 150 AST, {league.upper()}):")
    ast_cut = 150 if league == "nba" else 60
    for r in board_act[board_act["n_assists"].fillna(0) >= ast_cut].sort_values("passer_sq_created", ascending=False).head(8).itertuples(index=False):
        print(f"    {str(r.player_name):24s} ({str(r.team):3s}) | PasserSQ={r.passer_sq_created:+.4f} xPts/ast | AST={int(r.n_assists)} | TotalSQ={r.passer_total_sq_val:+.1f}")

    out_dir = pathlib.Path(rf"C:\dev\local_odds_cache\{league}")
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_p = out_dir / f"v8_skill_ratings_{league}_{max(seasons)}.csv"
    json_p = out_dir / f"v8_skill_ratings_{league}_{max(seasons)}.json"
    board_act.sort_values("xpts_net", ascending=False).to_csv(csv_p, index=False)
    payload = {
        "league": league,
        "seasons": [min(seasons), max(seasons)],
        "eb_k_priors_full": eb_full,
        "oos_stability": {
            "xshot_eb_r": round(r_eb, 4),
            "xshot_raw_r": round(r_raw, 4),
            "passer_sq_r": round(r_pa, 4),
            "gravity_off_r": round(r_go, 4),
            "deterrence_def_r": round(r_gd, 4),
        },
        "n_players": int(len(board_act)),
        "players": json.loads(board_act.sort_values("xpts_net", ascending=False).to_json(orient="records")),
    }
    json_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"  Exported {len(board_act)} players -> {csv_p} & {json_p} ({time.perf_counter()-t0:.1f}s)")


def main() -> None:
    run_league("nba", list(range(2021, 2028)), train_max=2025)
    run_league("wnba", list(range(2022, 2027)), train_max=2025)


if __name__ == "__main__":
    main()
