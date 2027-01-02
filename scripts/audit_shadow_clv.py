"""Audit live NBA shadow slate logs (`shadow_slate_log.jsonl`) against settled outcomes & Betfair/Sportsbet CLV.

Grades pre-tipoff snapshots from `C:\\dev\\local_odds_cache\\nba\\shadow_slate_log.jsonl` across three
zero-leakage timing slices:
  1. ``open_earliest``  — earliest pre-tipoff snapshot per game (tracks Honest T-24h / Open alpha)
  2. ``latest_pregame`` — final pre-tipoff snapshot per game
  3. ``confirmed_t30``  — final confirmed-lineup snapshot (``lineups_confirmed == True``)

Computes settled match accuracy (Win LogLoss, Brier, Acc, Margin MAE/RMSE/Bias, Total MAE/RMSE/Bias)
and player prop accuracy (`points`, `minutes`, `pra` MAE/Bias & z-score calibration) against first-party
`team_box` & `player_box` actuals, and optionally summarizes paired Betfair/Sportsbet CLV buckets from
`C:\\dev\\betting\\store\\shadow\\nba_nfl_shadow_summary.json`.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from hoop_py.constants import clean_player_box, clean_team_box
from hoop_py.ingest import NBA_CACHE_DIR, load_nba_cache

DEFAULT_BETTING_SUMMARY = pathlib.Path(r"C:\dev\betting\store\shadow\nba_nfl_shadow_summary.json")


def _binary_ll(y: np.ndarray, p: np.ndarray) -> float:
    pc = np.clip(p.astype(float), 1e-6, 1.0 - 1e-6)
    return float(-np.mean(y * np.log(pc) + (1.0 - y) * np.log(1.0 - pc)))


def load_shadow_jsonl(path: pathlib.Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    recs: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s:
            continue
        try:
            recs.append(json.loads(s))
        except json.JSONDecodeError:
            continue
    return recs


def grade_shadow_slate_log(
    records: list[dict[str, Any]],
    team_box: pd.DataFrame,
    player_box: pd.DataFrame,
) -> dict[str, Any]:
    """Pure grading function comparing pre-tipoff shadow snapshots against settled actuals."""
    if not records:
        return {"n_snapshots": 0, "match_slices": {}, "player_slices": {}}

    # Extract actual home-perspective match outcomes from team_box
    tb = team_box.copy()
    if "team_home_away" in tb.columns and "is_home" not in tb.columns:
        tb = clean_team_box(tb, league="nba")
    hm = tb[tb["is_home"].astype(bool)].copy() if "is_home" in tb.columns else tb[tb["team_home_away"] == "home"].copy()
    hm["gid_s"] = hm["game_id"].astype(str).str.replace(r"\.0$", "", regex=True)
    hm["actual_margin"] = pd.to_numeric(hm["team_score"], errors="coerce") - pd.to_numeric(hm["opponent_team_score"], errors="coerce")
    hm["actual_total"] = pd.to_numeric(hm["team_score"], errors="coerce") + pd.to_numeric(hm["opponent_team_score"], errors="coerce")
    hm["actual_home_win"] = (hm["actual_margin"] > 0).astype(float)
    actual_games = hm.drop_duplicates("gid_s").set_index("gid_s")[["actual_margin", "actual_total", "actual_home_win"]]

    # Extract actual player outcomes (played > 0 minutes) from player_box
    pb = player_box.copy()
    if "dnp" not in pb.columns and "did_not_play" in pb.columns:
        pb = clean_player_box(pb, league="nba")
    pb["gid_s"] = pb["game_id"].astype(str).str.replace(r"\.0$", "", regex=True)
    pb["aid_s"] = pb["athlete_id"].astype(str).str.replace(r"\.0$", "", regex=True)
    pb["actual_min"] = pd.to_numeric(pb["minutes"], errors="coerce").fillna(0.0)
    pb["actual_pts"] = pd.to_numeric(pb["points"], errors="coerce").fillna(0.0)
    pb["actual_reb"] = pd.to_numeric(pb["rebounds"], errors="coerce").fillna(0.0)
    pb["actual_ast"] = pd.to_numeric(pb["assists"], errors="coerce").fillna(0.0)
    pb["actual_pra"] = pb["actual_pts"] + pb["actual_reb"] + pb["actual_ast"]
    actual_players = pb.drop_duplicates(["gid_s", "aid_s"]).set_index(["gid_s", "aid_s"])[
        ["actual_min", "actual_pts", "actual_pra"]
    ]

    # Flatten match & player snapshots strictly pre-tipoff (minutes_to_tipoff is None or > 0)
    m_rows: list[dict[str, Any]] = []
    p_rows: list[dict[str, Any]] = []
    for rec in records:
        ts = str(rec.get("generated_at_utc") or "")
        ver = str(rec.get("model_version") or "")
        conf_by_gid: dict[str, bool] = {}
        for m in rec.get("matches", []) or []:
            gid = str(m.get("game_id") or "").replace(".0", "").strip()
            if not gid:
                continue
            mtt = m.get("minutes_to_tipoff")
            if mtt is not None and float(mtt) <= 0.0:
                continue
            is_conf = bool(m.get("lineups_confirmed", False))
            conf_by_gid[gid] = is_conf
            m_rows.append({
                "generated_at_utc": ts,
                "model_version": ver,
                "game_id": gid,
                "away_team": str(m.get("away_team") or ""),
                "home_team": str(m.get("home_team") or ""),
                "minutes_to_tipoff": float(mtt) if mtt is not None else np.nan,
                "lineups_confirmed": is_conf,
                "pred_margin": float(m.get("pred_margin", np.nan)),
                "pred_margin_sd": float(m.get("pred_margin_sd", np.nan)),
                "p_home_win": float(m.get("p_home_win", np.nan)),
                "pred_total": float(m.get("pred_total", np.nan)),
            })
        for p in rec.get("player_points", []) or []:
            gid = str(p.get("game_id") or "").replace(".0", "").strip()
            aid = str(p.get("athlete_id") or "").replace(".0", "").strip()
            if not gid or not aid:
                continue
            mtt = p.get("minutes_to_tipoff")
            if mtt is not None and float(mtt) <= 0.0:
                continue
            p_rows.append({
                "generated_at_utc": ts,
                "game_id": gid,
                "athlete_id": aid,
                "player_name": str(p.get("player_name") or ""),
                "team": str(p.get("team") or ""),
                "minutes_to_tipoff": float(mtt) if mtt is not None else np.nan,
                "lineups_confirmed": conf_by_gid.get(gid, False),
                "pred_minutes": float(p.get("pred_minutes", np.nan)),
                "pred_points": float(p.get("pred_points", np.nan)),
                "pred_points_sd": float(p.get("pred_points_sd", np.nan)),
                "pred_pra": float(p.get("pred_pra", np.nan)),
            })

    df_m = pd.DataFrame(m_rows)
    df_p = pd.DataFrame(p_rows)

    def _summarize_matches(sub: pd.DataFrame) -> dict[str, Any]:
        if sub.empty:
            return {"n_logged": 0, "n_settled": 0}
        j = sub.merge(actual_games, left_on="game_id", right_index=True, how="inner")
        if j.empty:
            return {"n_logged": int(len(sub)), "n_settled": 0}
        y = j["actual_home_win"].to_numpy(float)
        p = j["p_home_win"].to_numpy(float)
        m_err = j["pred_margin"].to_numpy(float) - j["actual_margin"].to_numpy(float)
        t_err = j["pred_total"].to_numpy(float) - j["actual_total"].to_numpy(float)
        return {
            "n_logged": int(len(sub)),
            "n_settled": int(len(j)),
            "win_ll": round(_binary_ll(y, p), 5),
            "brier": round(float(np.mean((p - y) ** 2)), 5),
            "win_acc": round(float(np.mean((p >= 0.5) == (y >= 0.5))), 4),
            "margin_mae": round(float(np.mean(np.abs(m_err))), 3),
            "margin_rmse": round(float(np.sqrt(np.mean(m_err ** 2))), 3),
            "margin_bias": round(float(np.mean(m_err)), 3),
            "total_mae": round(float(np.mean(np.abs(t_err))), 3),
            "total_rmse": round(float(np.sqrt(np.mean(t_err ** 2))), 3),
            "total_bias": round(float(np.mean(t_err)), 3),
            "median_min_to_tip": round(float(j["minutes_to_tipoff"].median()), 1) if j["minutes_to_tipoff"].notna().any() else None,
        }

    def _summarize_players(sub: pd.DataFrame) -> dict[str, Any]:
        if sub.empty:
            return {"n_logged": 0, "n_settled_played": 0}
        j = sub.merge(actual_players, left_on=["game_id", "athlete_id"], right_index=True, how="inner")
        j = j[j["actual_min"] > 0.0].copy()
        if j.empty:
            return {"n_logged": int(len(sub)), "n_settled_played": 0}
        pts_err = j["pred_points"].to_numpy(float) - j["actual_pts"].to_numpy(float)
        min_err = j["pred_minutes"].to_numpy(float) - j["actual_min"].to_numpy(float)
        pra_err = j["pred_pra"].to_numpy(float) - j["actual_pra"].to_numpy(float)
        sd_v = np.maximum(1.0, j["pred_points_sd"].to_numpy(float))
        z = (j["actual_pts"].to_numpy(float) - j["pred_points"].to_numpy(float)) / sd_v
        return {
            "n_logged": int(len(sub)),
            "n_settled_played": int(len(j)),
            "pts_mae": round(float(np.mean(np.abs(pts_err))), 3),
            "pts_bias": round(float(np.mean(pts_err)), 3),
            "pts_z_sd": round(float(np.std(z)), 3),
            "min_mae": round(float(np.mean(np.abs(min_err))), 3),
            "pra_mae": round(float(np.mean(np.abs(pra_err))), 3),
        }

    match_slices: dict[str, Any] = {}
    if not df_m.empty:
        df_m = df_m.sort_values("generated_at_utc")
        match_slices["open_earliest"] = _summarize_matches(df_m.groupby("game_id", as_index=False).first())
        match_slices["latest_pregame"] = _summarize_matches(df_m.groupby("game_id", as_index=False).last())
        conf_m = df_m[df_m["lineups_confirmed"]]
        match_slices["confirmed_t30"] = _summarize_matches(conf_m.groupby("game_id", as_index=False).last()) if not conf_m.empty else {"n_logged": 0, "n_settled": 0}

    player_slices: dict[str, Any] = {}
    if not df_p.empty:
        df_p = df_p.sort_values("generated_at_utc")
        player_slices["open_earliest"] = _summarize_players(df_p.groupby(["game_id", "athlete_id"], as_index=False).first())
        player_slices["latest_pregame"] = _summarize_players(df_p.groupby(["game_id", "athlete_id"], as_index=False).last())
        conf_p = df_p[df_p["lineups_confirmed"]]
        player_slices["confirmed_t30"] = _summarize_players(conf_p.groupby(["game_id", "athlete_id"], as_index=False).last()) if not conf_p.empty else {"n_logged": 0, "n_settled_played": 0}

    return {
        "n_snapshots": len(records),
        "first_snapshot_utc": str(records[0].get("generated_at_utc") or ""),
        "last_snapshot_utc": str(records[-1].get("generated_at_utc") or ""),
        "match_slices": match_slices,
        "player_slices": player_slices,
    }


def load_betting_nba_shadow_buckets(summary_path: pathlib.Path = DEFAULT_BETTING_SUMMARY) -> list[dict[str, Any]]:
    if not summary_path.exists():
        return []
    try:
        data = json.loads(summary_path.read_text(encoding="utf-8"))
        return [b for b in (data.get("by_bucket") or []) if str(b.get("sport", "")).upper() == "NBA"]
    except Exception:
        return []


def main() -> None:
    ap = argparse.ArgumentParser(description="Grade live swish NBA shadow slate snapshots against settled actuals & Betfair/Sportsbet CLV.")
    ap.add_argument("--shadow-log", type=pathlib.Path, default=NBA_CACHE_DIR / "shadow_slate_log.jsonl")
    ap.add_argument("--betting-summary", type=pathlib.Path, default=DEFAULT_BETTING_SUMMARY)
    ap.add_argument("--out", type=pathlib.Path, default=NBA_CACHE_DIR / "shadow_audit_report.json")
    args = ap.parse_args()

    records = load_shadow_jsonl(args.shadow_log)
    pb, tb, _ = load_nba_cache(NBA_CACHE_DIR)
    report = grade_shadow_slate_log(records, tb, pb)
    report["betting_clv_buckets"] = load_betting_nba_shadow_buckets(args.betting_summary)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"=== SWISH LIVE NBA SHADOW AUDIT ({report['n_snapshots']} snapshots: {report.get('first_snapshot_utc')} .. {report.get('last_snapshot_utc')}) ===")
    print("\nMatches (vs settled actuals):")
    for k, v in report.get("match_slices", {}).items():
        if v.get("n_settled", 0) > 0:
            print(
                f"  {k:15s} | n={v['n_settled']:3d}/{v['n_logged']:3d} | WinLL={v['win_ll']:.5f} Acc={v['win_acc']:.1%} | "
                f"MgnMAE={v['margin_mae']:.2f} (bias={v['margin_bias']:+.2f}) | TotMAE={v['total_mae']:.2f} (bias={v['total_bias']:+.2f})"
            )
        else:
            print(f"  {k:15s} | n_settled=0 / {v.get('n_logged', 0)} logged")

    print("\nPlayer Props (played > 0 min vs actuals):")
    for k, v in report.get("player_slices", {}).items():
        if v.get("n_settled_played", 0) > 0:
            print(
                f"  {k:15s} | n={v['n_settled_played']:4d}/{v['n_logged']:4d} | PTS_MAE={v['pts_mae']:.2f} (bias={v['pts_bias']:+.2f}, zSD={v['pts_z_sd']:.2f}) | "
                f"MIN_MAE={v['min_mae']:.2f} | PRA_MAE={v['pra_mae']:.2f}"
            )
        else:
            print(f"  {k:15s} | n_settled=0 / {v.get('n_logged', 0)} logged")

    if report["betting_clv_buckets"]:
        print("\nPaired Betfair / Sportsbet Shadow CLV (from betting ledger):")
        for b in report["betting_clv_buckets"]:
            conf_s = "CONF" if b.get("lineups_confirmed") else "PRE "
            clv = f"{b['avg_line_clv_pct']:+.2f}%" if b.get("avg_line_clv_pct") is not None else "n/a"
            roi = f"{b['sim_kelly_roi_pct']:+.2f}%" if b.get("sim_kelly_roi_pct") is not None else "n/a"
            dll = f"{b['delta_ll']:+.5f}" if b.get("delta_ll") is not None else "n/a"
            print(
                f"  {b['market_type']:16s} [{b['venue']:9s} | {conf_s}] | pos={b['unique_positions']:4d} settled={b['n_settled']:3d} | "
                f"CLV={clv:7s} | dLL={dll:9s} | simKellyROI={roi:7s} (bets={b.get('sim_kelly_bets', 0)})"
            )
    print(f"\n[OK] Wrote shadow audit report -> {args.out}")


if __name__ == "__main__":
    main()
