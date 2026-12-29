"""Full multi-cut OOS benchmark & model-validation audit for hoopverse v2.

Evaluates strictly out-of-sample (Train <= 2025):
  1. Locked 2026 OOS (full season)
  2. Untouched 2027 Confirmation Holdout (through latest cached game)
  3. Combined 2026-2027 (exact apples-to-apples comparison against v1)
  4. Dual-track lineup parity: Confirmed (T-30m) vs Pre-Lineup (T-24h)
  5. Multi-cut bias & calibration audit (injury slice, starter/bench, reg/playoffs,
     B2B/altitude, win-prob calibration buckets, and top-8 match/prop outlier audit).
"""
from __future__ import annotations

import pathlib
import sys
import time
import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from hoop_py import (
    NBA_CACHE_DIR,
    build_causal_nba_player_features,
    build_causal_player_impact_and_roster,
    build_causal_team_ratings,
    build_nba_match_features,
    evaluate_nba_match_oos,
    evaluate_nba_player_props_oos,
    fit_nba_match_model,
    fit_nba_player_prop_models,
    generate_oof_match_predictions,
    load_nba_cache,
)


def _print_winprob_calibration(mdf: pd.DataFrame, pf: pd.DataFrame, label: str) -> None:
    yw = mdf["home_win"].to_numpy(dtype=np.float64)
    pw = pf["p_home_win"].to_numpy(dtype=np.float64)
    bins = [(0.0, 0.25), (0.25, 0.40), (0.40, 0.50), (0.50, 0.60), (0.60, 0.75), (0.75, 1.01)]
    print(f"\n=== WIN-PROB CALIBRATION BUCKETS ({label}, n={len(yw):,}) ===")
    print(f"  {'Bucket':12s} {'n':>5s} {'PredMean':>9s} {'ActualWin':>10s} {'Diff':>8s}")
    ece = 0.0
    for lo, hi in bins:
        msk = (pw >= lo) & (pw < hi)
        cnt = int(msk.sum())
        if cnt == 0:
            continue
        pm = float(np.mean(pw[msk]))
        am = float(np.mean(yw[msk]))
        ece += (cnt / len(yw)) * abs(am - pm)
        print(f"  [{lo:.2f}, {hi:.2f}) {cnt:5d} {pm:9.4f} {am:10.4f} {am - pm:+8.4f}")
    print(f"  Calibration ECE: {ece:.4f}")


def main() -> None:
    t0 = time.perf_counter()
    pb, tb, sc = load_nba_cache(NBA_CACHE_DIR)
    t1 = time.perf_counter()
    tr = build_causal_team_ratings(tb, schedule=sc)
    t2 = time.perf_counter()
    _, rost = build_causal_player_impact_and_roster(pb, schedule=sc)
    t3 = time.perf_counter()
    mdf = build_nba_match_features(tb, schedule=sc, team_ratings=tr, team_roster=rost)
    t4 = time.perf_counter()
    mp_oof = generate_oof_match_predictions(mdf)
    t5 = time.perf_counter()
    feat = build_causal_nba_player_features(pb, schedule=sc, team_ratings=tr, match_preds=mp_oof)
    t6 = time.perf_counter()

    print(
        f"=== PIPELINE TIMING (End-to-End: {t6 - t0:.2f}s) ===\n"
        f"  load={t1 - t0:.2f}s | team_ratings={t2 - t1:.2f}s | player_impact={t3 - t2:.2f}s "
        f"| match_feats={t4 - t3:.2f}s | match_oof={t5 - t4:.2f}s | prop_feats={t6 - t5:.2f}s"
    )

    # 1. Match model: Train <= 2025 -> Locked 2026, Confirmation 2027, Combined 2026-27
    mm = fit_nba_match_model(mdf, train_max_season=2025)
    for lbl, lo_s, hi_s in (
        ("LOCKED 2026 OOS", 2026, 2026),
        ("CONFIRMATION 2027 HOLDOUT", 2027, 2027),
        ("COMBINED 2026-2027 OOS (vs v1)", 2026, 2027),
    ):
        mev = evaluate_nba_match_oos(mm, mdf, test_min_season=lo_s, test_max_season=hi_s)
        print(f"\n=== NBA MATCH MODEL v2 — {lbl} (Train <= 2025) ===")
        for k, v in mev.items():
            print(f"  {k:24s}: {v}")

    # Match multi-cut bias audit (2026-2027)
    te_m = mdf[mdf["season"] >= 2026].copy()
    pf_m = mm.predict_full(te_m)
    _print_winprob_calibration(te_m, pf_m, "2026-2027 OOS")

    print("\n=== MATCH MULTI-CUT AUDIT (2026-2027 OOS) ===")
    cuts = [
        ("Regular Season", te_m["is_playoffs"] < 0.5),
        ("Playoffs", te_m["is_playoffs"] > 0.5),
        ("High Injury (miss_imp_sum>=4)", te_m["miss_imp_sum"] >= 4.0),
        ("Healthy (miss_imp_sum<1)", te_m["miss_imp_sum"] < 1.0),
        ("Away B2B", te_m["a_is_b2b"] > 0.5),
        ("Away at Altitude (DEN/UTAH)", te_m["away_at_altitude"] > 0.5),
        ("Early Season (g<=10)", te_m["h_team_season_games"] <= 10.0),
        ("Mid/Late Season (g>10)", te_m["h_team_season_games"] > 10.0),
    ]
    for name, msk in cuts:
        sub = te_m[msk]
        if len(sub) < 20:
            continue
        sp = pf_m.loc[sub.index]
        ym = sub["actual_margin"].to_numpy()
        pm = sp["pred_margin"].to_numpy()
        yt = sub["actual_total"].to_numpy()
        pt = sp["pred_total"].to_numpy()
        yw = sub["home_win"].to_numpy()
        pw = sp["p_home_win"].to_numpy()
        ll = -float(np.mean(yw * np.log(pw) + (1.0 - yw) * np.log(1.0 - pw)))
        print(
            f"  {name:32s} | n={len(sub):4d} | MgnMAE={np.mean(np.abs(ym - pm)):5.2f} "
            f"Bias={np.mean(ym - pm):+5.2f} | TotMAE={np.mean(np.abs(yt - pt)):5.2f} "
            f"Bias={np.mean(yt - pt):+5.2f} | WinLL={ll:.4f} Acc={np.mean((pw >= 0.5) == (yw > 0.5)):.3f}"
        )

    # Top-5 biggest match surprises (model-validation eye-check)
    te_m["_pred_mgn"] = pf_m["pred_margin"].to_numpy()
    te_m["_p_home"] = pf_m["p_home_win"].to_numpy()
    te_m["_abs_err"] = np.abs(te_m["actual_margin"] - te_m["_pred_mgn"])
    print("\n=== TOP 5 BIGGEST MATCH MARGIN ERRORS (2026-2027 Eye-Check) ===")
    cols_eye = ["gdate", "home_team", "away_team", "actual_margin", "_pred_mgn", "_p_home", "h_missing_team_impact", "a_missing_team_impact"]
    print(te_m.sort_values("_abs_err", ascending=False)[cols_eye].head(5).to_string(index=False))

    # 2. Player Props v2: Confirmed (T-30m) & Pre-Lineup (T-24h)
    t_fit0 = time.perf_counter()
    models_conf = fit_nba_player_prop_models(feat, train_max_season=2025, mode="confirmed")
    models_t24 = fit_nba_player_prop_models(feat, train_max_season=2025, mode="pre_lineup")
    print(f"\nFit both Player Prop tracks (confirmed + pre_lineup) in {time.perf_counter() - t_fit0:.2f}s")

    for lbl, lo_s, hi_s in (
        ("LOCKED 2026 OOS (Confirmed T-30m)", 2026, 2026),
        ("CONFIRMATION 2027 HOLDOUT (Confirmed T-30m)", 2027, 2027),
        ("COMBINED 2026-2027 OOS (Confirmed T-30m, vs v1)", 2026, 2027),
    ):
        ev = evaluate_nba_player_props_oos(models_conf, feat, test_min_season=lo_s, test_max_season=hi_s)
        print(f"\n=== NBA PLAYER PROPS v2 — {lbl} ===")
        print(ev.to_string(index=False))

    ev_t24 = evaluate_nba_player_props_oos(models_t24, feat, test_min_season=2026, test_max_season=2027)
    print("\n=== NBA PLAYER PROPS v2 — COMBINED 2026-2027 OOS (Pre-Lineup T-24h, Zero Starter Leak) ===")
    print(ev_t24.to_string(index=False))

    # Injury redistribution slice & Starter/Bench cuts
    for cut_lbl, cond in (
        ("INJURY SLICE (missing_team_min >= 30)", feat["missing_team_min"] >= 30.0),
        ("SAME-POS INJURY SLICE (missing_same_pos_min >= 20)", feat["missing_same_pos_min"] >= 20.0),
        ("STARTERS SLICE (is_starter == 1)", feat["is_starter"] > 0.5),
        ("BENCH SLICE (is_starter == 0)", feat["is_starter"] < 0.5),
        ("PLAYOFFS SLICE (is_playoffs == 1)", feat["is_playoffs"] > 0.5),
    ):
        sub_f = feat[(feat["season"] >= 2026) & cond]
        if len(sub_f) >= 200:
            ev_c = evaluate_nba_player_props_oos(models_conf, sub_f, test_min_season=2026, test_max_season=2027)
            print(f"\n=== PROP MULTI-CUT: {cut_lbl} ===")
            print(ev_c[["prop", "n", "mae_model", "mae_base", "delta_mae", "ou_ll", "ou_ll_homo", "ou_ece"]].to_string(index=False))


if __name__ == "__main__":
    main()
