"""Full Dual-Track Shot xPts, EPV, Structural WP/WPA & Offline Closing-Spread OOS Benchmark
for BOTH Men's NBA and Women's WNBA.

100% market-free models; ESPN closing spreads are used STRICTLY offline for benchmark X-ray.
"""
from __future__ import annotations

import argparse
import pathlib
import sys
import time
import numpy as np
import pandas as pd
from scipy.stats import norm

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from hoop_py import (
    build_causal_nba_player_features,
    build_causal_player_impact_and_roster,
    build_causal_team_ratings,
    build_nba_match_features,
    compute_player_epv_ledger,
    compute_player_wpa_ledger,
    evaluate_dual_track_wp_oos,
    evaluate_epv_oos,
    evaluate_nba_match_oos,
    evaluate_nba_player_props_oos,
    evaluate_shot_dual_track_oos,
    fit_dual_track_wp_model,
    fit_epv_model,
    fit_nba_match_model,
    fit_nba_player_prop_models,
    fit_shot_dual_track_model,
    generate_oof_match_predictions,
    get_league_config,
    load_league_cache,
    load_offline_closing_spreads,
    load_prepared_pbp,
)


def _offline_spread_xray(mdf: pd.DataFrame, mm, league: str, test_min_season: int) -> None:
    """Strictly offline comparison of 100% market-free model vs closing Vegas home_team_spread."""
    sp = load_offline_closing_spreads(league)
    te = mdf[mdf["season"] >= test_min_season].copy()
    pf = mm.predict_full(te)
    te["pred_margin"] = pf["pred_margin"].to_numpy()
    te["pred_margin_sd"] = pf["pred_margin_sd"].to_numpy()
    te["p_home_win"] = pf["p_home_win"].to_numpy()

    j = te.merge(sp[["game_id", "market_home_spread"]], on="game_id", how="inner")
    if len(j) < 30:
        print(f"  [Offline Market X-Ray] Insufficient matched closing spreads (n={len(j)})")
        return

    ym = j["actual_margin"].to_numpy(dtype=np.float64)
    yw = j["home_win"].to_numpy(dtype=np.float64)
    pm = j["pred_margin"].to_numpy(dtype=np.float64)
    pw = j["p_home_win"].to_numpy(dtype=np.float64)
    ms_raw = j["market_home_spread"].to_numpy(dtype=np.float64)
    # Auto-detect sign convention (ESPN home_team_spread is positive when home favored OR negative when home favored)
    r_pos = float(np.corrcoef(ym, ms_raw)[0, 1])
    ms = ms_raw if r_pos >= 0 else -ms_raw
    # Calibrate market spread -> win prob with same game SD scale
    mkt_sd = float(np.std(ym - ms))
    p_mkt = np.clip(norm.cdf(ms / max(8.0, mkt_sd)), 0.01, 0.99)

    ll_mod_i = -(yw * np.log(pw) + (1.0 - yw) * np.log(1.0 - pw))
    ll_mkt_i = -(yw * np.log(p_mkt) + (1.0 - yw) * np.log(1.0 - p_mkt))
    diff_i = ll_mod_i - ll_mkt_i

    rng = np.random.default_rng(42)
    boot = np.array([np.mean(rng.choice(diff_i, size=len(diff_i), replace=True)) for _ in range(2000)])
    ci_lo, ci_hi = float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))

    mae_mod = float(np.mean(np.abs(ym - pm)))
    mae_mkt = float(np.mean(np.abs(ym - ms)))
    rmse_mod = float(np.sqrt(np.mean((ym - pm) ** 2)))
    rmse_mkt = float(np.sqrt(np.mean((ym - ms) ** 2)))

    # Market-residual regression: (ms - pm) ~ key differentials (offline diagnostic X-ray!)
    resid = ms - pm
    print(f"\n=== OFFLINE CLOSING SPREAD BENCHMARK ({league.upper()} >= {test_min_season}, n={len(j):,}, MARKET-FREE MODEL) ===")
    print(f"  Margin MAE : Model={mae_mod:.3f} vs MarketClose={mae_mkt:.3f} (gap {mae_mod - mae_mkt:+.3f} pts)")
    print(f"  Margin RMSE: Model={rmse_mod:.3f} vs MarketClose={rmse_mkt:.3f} (gap {rmse_mod - rmse_mkt:+.3f} pts)")
    print(f"  Win LogLoss: Model={np.mean(ll_mod_i):.4f} vs MarketClose={np.mean(ll_mkt_i):.4f} (gap {np.mean(diff_i):+.4f}, 95% CI [{ci_lo:+.4f}, {ci_hi:+.4f}])")
    print(f"  Corr(Model, MarketClose) = {np.corrcoef(pm, ms)[0, 1]:.4f}")

    # Top residual correlations (what does the closing market price differently from our model?)
    cand = ["phys_margin_slow", "phys_margin_fast", "roster_imp_diff", "miss_imp_diff", "miss_star_diff", "b2b_diff", "rest_diff", "travel_log_diff", "away_at_altitude", "fg3_luck_off_diff", "fg3_luck_def_diff"]
    print("  Market-Residual X-Ray corr(mkt - mod, feature):")
    corrs = []
    for c in cand:
        if c in j.columns and j[c].std() > 1e-6:
            r = float(np.corrcoef(resid, j[c].to_numpy(dtype=np.float64))[0, 1])
            corrs.append((abs(r), c, r))
    for _, c, r in sorted(corrs, reverse=True)[:6]:
        print(f"    {c:22s}: r = {r:+.4f}")


def run_league(league: str, train_max_season: int = 2025, test_min_season: int = 2026) -> None:
    lcfg = get_league_config(league)
    t0 = time.perf_counter()
    print(f"\n{'=' * 78}\n  HOOPVERSE v3.0 FULL BENCHMARK — {league.upper()} (Train <= {train_max_season}, OOS >= {test_min_season})\n{'=' * 78}")

    pb, tb, sc = load_league_cache(league)
    tr = build_causal_team_ratings(tb, schedule=sc, league=league)
    _, rost = build_causal_player_impact_and_roster(pb, schedule=sc, league=league)
    mdf = build_nba_match_features(tb, schedule=sc, league=league, team_ratings=tr, team_roster=rost)
    mm = fit_nba_match_model(mdf, train_max_season=train_max_season)
    mev = evaluate_nba_match_oos(mm, mdf, test_min_season=test_min_season)
    print(f"\n=== {league.upper()} MATCH MODEL v2 OOS (>= {test_min_season}) ===")
    for k, v in mev.items():
        print(f"  {k:24s}: {v}")

    _offline_spread_xray(mdf, mm, league, test_min_season)

    mp_oof = generate_oof_match_predictions(mdf)
    if league == "wnba":
        feat = build_causal_nba_player_features(pb, schedule=sc, league=league, team_ratings=tr, match_preds=mp_oof)
        pm = fit_nba_player_prop_models(
            feat, train_max_season=train_max_season, mode="confirmed", min_rotation_cut=float(lcfg["min_rotation_cut"])
        )
        ev_p = evaluate_nba_player_props_oos(
            pm, feat, test_min_season=test_min_season, min_rotation_cut=float(lcfg["min_rotation_cut"])
        )
        print(f"\n=== {league.upper()} PLAYER PROPS v2 OOS (>= {test_min_season}, Confirmed T-30m) ===")
        print(ev_p[["prop", "n", "mae_model", "mae_base", "delta_mae", "dist", "ou_ll", "ou_ll_homo", "ou_ece"]].to_string(index=False))

    # Load PBP for Dual-Track Shot xPts, EPV, and Structural WP/WPA
    tp0 = time.perf_counter()
    pbp = load_prepared_pbp(league)
    tp1 = time.perf_counter()
    print(f"\nLoaded & prepared {league.upper()} PBP: {len(pbp):,} plays across {pbp['game_id'].nunique():,} games in {tp1 - tp0:.2f}s")

    # 1. Dual-Track Shot xPts
    ts0 = time.perf_counter()
    shot_mdl, shots_c = fit_shot_dual_track_model(pbp, league=league, train_max_season=train_max_season)
    shot_ev = evaluate_shot_dual_track_oos(shots_c, test_min_season=test_min_season)
    print(f"\n=== {league.upper()} DUAL-TRACK SHOT xPTS OOS (>= {test_min_season}, fit+eval {time.perf_counter() - ts0:.1f}s) ===")
    for k, v in shot_ev.items():
        print(f"  {k:24s}: {v}")

    # 2. Canonical EPV (epv_geo) + Player EPV Ledger
    te0 = time.perf_counter()
    epv_mdl = fit_epv_model(pbp, league=league, train_max_season=train_max_season)
    epv_ev = evaluate_epv_oos(epv_mdl, pbp, test_min_season=test_min_season)
    print(f"\n=== {league.upper()} EPV (epv_geo) OOS (>= {test_min_season}, fit+eval {time.perf_counter() - te0:.1f}s) ===")
    for k, v in epv_ev.items():
        print(f"  {k:24s}: {v}")

    pbp_oos = pbp[pbp["season"] >= test_min_season].copy()
    epv_led = compute_player_epv_ledger(pbp_oos, shot_mdl, epv_mdl, league=league)
    latest_szn = int(pbp_oos["season"].max())
    # Show 2026 full-season leaderboard (for both NBA and WNBA)
    show_szn = 2026 if (epv_led["season"] == 2026).any() else latest_szn
    print(f"\n=== TOP 12 {league.upper()} PLAYERS BY EPV ({show_szn} OOS Season) ===")
    print(
        epv_led[epv_led["season"] == show_szn]
        .head(12)[["player_name", "games", "epv_shooting", "epv_shot_creation", "epv_playmaking", "epv_rebounding", "epv_defense", "epv_total", "epv_per_game"]]
        .to_string(index=False)
    )

    # 3. Dual-Track Structural WP (wp_neutral vs wp_full) + Fair Clutch WPA Ledger
    tw0 = time.perf_counter()
    wp_mdl = fit_dual_track_wp_model(pbp, epv_mdl, mp_oof, league=league, train_max_season=train_max_season)
    wp_ev = evaluate_dual_track_wp_oos(wp_mdl, epv_mdl, pbp, mp_oof, test_min_season=test_min_season)
    print(f"\n=== {league.upper()} DUAL-TRACK STRUCTURAL WP OOS (>= {test_min_season}, fit+eval {time.perf_counter() - tw0:.1f}s) ===")
    for k, v in wp_ev.items():
        if k != "cuts":
            print(f"  {k:32s}: {v}")
    print("  By Quarter & Clutch:")
    for ck, cv in wp_ev["cuts"].items():
        print(f"    {ck:16s} | n={cv['n']:7,d} | NeutralLL={cv['neutral_ll']:.4f} | FullLL={cv['full_ll']:.4f} | dLL={cv['delta_ll']:+.4f} | FullECE={cv['full_ece']:.4f}")

    wpa_led = compute_player_wpa_ledger(pbp_oos, wp_mdl, epv_mdl, mp_oof)
    print(f"\n=== TOP 12 {league.upper()} PLAYERS BY FAIR CLUTCH WPA ({show_szn} OOS Season) ===")
    print(
        wpa_led[wpa_led["season"] == show_szn]
        .head(12)[["player_name", "games", "wpa_neutral", "wpa_full", "wpa_clutch", "wpa_per_game", "avg_li"]]
        .to_string(index=False)
    )
    print(f"\n[{league.upper()} completed in {time.perf_counter() - t0:.1f}s]")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--league", choices=("nba", "wnba", "both"), default="both")
    args = ap.parse_args()
    if args.league in ("wnba", "both"):
        run_league("wnba", train_max_season=2025, test_min_season=2026)
    if args.league in ("nba", "both"):
        run_league("nba", train_max_season=2025, test_min_season=2026)


if __name__ == "__main__":
    main()
