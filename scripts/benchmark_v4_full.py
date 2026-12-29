"""Locked OOS Benchmark for hoopverse v4.0 (Men's NBA 2026-27 & Women's WNBA 2026).

100% market-free models trained strictly <= 2025:
  - NBA: 2015-2027 archive, 2015-2027 5v5 stint Bayesian xRAPM + PBP EPV, Train 2017-2025 -> Locked 2026-2027 OOS
  - WNBA: 2016-2026 archive, 2016-2026 5v5 stint Bayesian xRAPM + PBP EPV, Train 2018-2025 -> Locked 2026 OOS
  - Offline closing Vegas spread benchmark (95% bootstrap CI) + Market-Residual X-Ray
  - Player Props v4.0 (Hierarchical EB shrinkage + PBP EPV + xRAPM + nbinom_het)
"""
from __future__ import annotations

import pathlib
import sys
import time
import numpy as np
import pandas as pd
from scipy.stats import norm

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from hoop_py import (
    build_causal_nba_player_features,
    build_causal_pbp_epv_player_ratings,
    build_causal_player_impact_and_roster,
    build_causal_team_ratings,
    build_causal_team_xrapm_roster,
    build_causal_xrapm_ratings,
    build_nba_match_features,
    compute_per_game_pbp_epv,
    evaluate_nba_match_oos,
    evaluate_nba_player_props_oos,
    fit_epv_model,
    fit_nba_match_model,
    fit_nba_player_prop_models,
    fit_shot_dual_track_model,
    generate_oof_match_predictions,
    get_league_config,
    load_league_cache,
    load_offline_closing_spreads,
    load_or_extract_pbp_stints,
    load_prepared_pbp,
)


def _offline_spread_check(mdf: pd.DataFrame, mm, league: str, test_min: int, test_max: int | None = None) -> dict:
    sp = load_offline_closing_spreads(league)
    msk = mdf["season"] >= test_min
    if test_max is not None:
        msk &= mdf["season"] <= test_max
    te = mdf[msk].copy()
    pf = mm.predict_full(te)
    te["pred_margin"] = pf["pred_margin"].to_numpy()
    te["p_home_win"] = pf["p_home_win"].to_numpy()
    j = te.merge(sp[["game_id", "market_home_spread"]], on="game_id", how="inner")
    ym = j["actual_margin"].to_numpy(float)
    yw = j["home_win"].to_numpy(float)
    pm = j["pred_margin"].to_numpy(float)
    pw = j["p_home_win"].to_numpy(float)
    ms_raw = j["market_home_spread"].to_numpy(float)
    ms = ms_raw if float(np.corrcoef(ym, ms_raw)[0, 1]) >= 0 else -ms_raw
    mkt_sd = float(np.std(ym - ms))
    p_mkt = np.clip(norm.cdf(ms / max(8.0, mkt_sd)), 0.01, 0.99)
    ll_mod = -(yw * np.log(pw) + (1 - yw) * np.log(1 - pw))
    ll_mkt = -(yw * np.log(p_mkt) + (1 - yw) * np.log(1 - p_mkt))
    diff = ll_mod - ll_mkt
    rng = np.random.default_rng(42)
    boot = np.array([np.mean(rng.choice(diff, size=len(diff), replace=True)) for _ in range(2000)])
    ci_lo, ci_hi = float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))
    return {
        "n": int(len(j)),
        "mae_mod": float(np.mean(np.abs(ym - pm))),
        "mae_mkt": float(np.mean(np.abs(ym - ms))),
        "rmse_mod": float(np.sqrt(np.mean((ym - pm) ** 2))),
        "rmse_mkt": float(np.sqrt(np.mean((ym - ms) ** 2))),
        "ll_mod": float(np.mean(ll_mod)),
        "ll_mkt": float(np.mean(ll_mkt)),
        "ll_gap": float(np.mean(diff)),
        "ci_lo": ci_lo,
        "ci_hi": ci_hi,
        "corr": float(np.corrcoef(pm, ms)[0, 1]),
    }


def run_league(league: str, min_hist_szn: int, train_min_szn: int, train_max_szn: int = 2025, test_min_szn: int = 2026) -> None:
    t0 = time.perf_counter()
    lcfg = get_league_config(league)
    print(f"\n{'=' * 82}\n  HOOPVERSE v4.0 LOCKED OOS BENCHMARK — {league.upper()} (Hist {min_hist_szn}+, Train {train_min_szn}-{train_max_szn}, OOS >= {test_min_szn})\n{'=' * 82}")

    pb, tb, sc = load_league_cache(league)
    pb = pb[pb["season"] >= min_hist_szn].copy()
    tb = tb[tb["season"] >= min_hist_szn].copy()
    sc = sc[sc["season"] >= min_hist_szn].copy()

    tr = build_causal_team_ratings(tb, schedule=sc, league=league)
    p_imp, rost = build_causal_player_impact_and_roster(pb, schedule=sc, league=league)

    # Load or extract 5-on-5 stints & compute causal PBP EPV (on modern window) + Bayesian xRAPM
    szns = sorted(int(s) for s in pb["season"].dropna().unique())
    stints, sdiag = load_or_extract_pbp_stints(league, seasons=szns)
    print(f"Stints loaded: {sdiag}")

    # Load or compute per-game PBP EPV for modern seasons (>= 2021 NBA, >= 2022 WNBA)
    epv_cache = pathlib.Path(rf"C:\dev\local_odds_cache\{league}\per_game_epv_{league}_{max(2021 if league=='nba' else 2022, min(szns))}_{max(szns)}.parquet")
    if epv_cache.exists():
        pg_epv = pd.read_parquet(epv_cache)
    else:
        epv_szns = [s for s in szns if s >= (2021 if league == "nba" else 2022)]
        pbp_epv_in = load_prepared_pbp(league, seasons=epv_szns)
        sm, _ = fit_shot_dual_track_model(pbp_epv_in, league=league, train_max_season=train_max_szn)
        em = fit_epv_model(pbp_epv_in, league=league, train_max_season=train_max_szn)
        pg_epv = compute_per_game_pbp_epv(pbp_epv_in, sm, em, league=league)
        pg_epv.to_parquet(epv_cache, index=False)

    c_epv = build_causal_pbp_epv_player_ratings(pg_epv, pb, sc, league=league)
    xrapm = build_causal_xrapm_ratings(stints, pb, player_impact=p_imp, pbp_epv_ratings=c_epv, schedule=sc, league=league)
    xr_rost = build_causal_team_xrapm_roster(pb, xrapm, pbp_epv_df=c_epv, schedule=sc, league=league)

    # Match Model v4.0 (with xRAPM) vs v3.0-equivalent (without xRAPM) on identical locked holdout
    mdf_v4 = build_nba_match_features(tb, schedule=sc, league=league, team_ratings=tr, team_roster=rost, team_xrapm=xr_rost)
    mm_v4 = fit_nba_match_model(mdf_v4, train_max_season=train_max_szn, train_min_season=train_min_szn)
    ev_m = evaluate_nba_match_oos(mm_v4, mdf_v4, test_min_season=test_min_szn)
    print(f"\n=== {league.upper()} MATCH MODEL v4.0 LOCKED OOS (>= {test_min_szn}) ===")
    for k, v in ev_m.items():
        print(f"  {k:24s}: {v}")

    if league == "nba":
        for lbl, lo_s, hi_s in (("LOCKED 2026", 2026, 2026), ("CONFIRMATION 2027", 2027, 2027), ("COMBINED 2026-2027", 2026, 2027)):
            sc_r = _offline_spread_check(mdf_v4, mm_v4, league, lo_s, hi_s)
            print(
                f"  [CloseSpread {lbl:18s} n={sc_r['n']:4d}] "
                f"WinLL={sc_r['ll_mod']:.4f} vs Mkt={sc_r['ll_mkt']:.4f} (gap {sc_r['ll_gap']:+.4f}, 95% CI [{sc_r['ci_lo']:+.4f}, {sc_r['ci_hi']:+.4f}]) | "
                f"MgnMAE={sc_r['mae_mod']:.3f} vs {sc_r['mae_mkt']:.3f} ({sc_r['mae_mod']-sc_r['mae_mkt']:+.3f}) | Corr={sc_r['corr']:.4f}"
            )
    else:
        sc_r = _offline_spread_check(mdf_v4, mm_v4, league, test_min_szn)
        print(
            f"  [CloseSpread LOCKED 2026 n={sc_r['n']:4d}] "
            f"WinLL={sc_r['ll_mod']:.4f} vs Mkt={sc_r['ll_mkt']:.4f} (gap {sc_r['ll_gap']:+.4f}, 95% CI [{sc_r['ci_lo']:+.4f}, {sc_r['ci_hi']:+.4f}]) | "
            f"MgnMAE={sc_r['mae_mod']:.3f} vs {sc_r['mae_mkt']:.3f} ({sc_r['mae_mod']-sc_r['mae_mkt']:+.3f}) | Corr={sc_r['corr']:.4f}"
        )

    # Player Props v4.0 (Hierarchical EB shrinkage + PBP EPV + xRAPM + nbinom_het)
    mp_oof = generate_oof_match_predictions(mdf_v4[mdf_v4["season"] >= train_min_szn - 1])
    prop_min_szn = 2018 if league == "nba" else 2018
    pb_p = pb[pb["season"] >= prop_min_szn].copy()
    sc_p = sc[sc["season"] >= prop_min_szn].copy()
    feat = build_causal_nba_player_features(
        pb_p, schedule=sc_p, league=league, team_ratings=tr, match_preds=mp_oof,
        player_xrapm=xrapm, pbp_epv_ratings=c_epv, team_xrapm=xr_rost,
    )
    rot_cut = float(lcfg["min_rotation_cut"])
    pm_conf = fit_nba_player_prop_models(feat, train_max_season=train_max_szn, train_min_season=prop_min_szn + 1, mode="confirmed", min_rotation_cut=rot_cut)
    ev_conf = evaluate_nba_player_props_oos(pm_conf, feat, test_min_season=test_min_szn, min_rotation_cut=rot_cut)
    print(f"\n=== {league.upper()} PLAYER PROPS v4.0 LOCKED OOS (>= {test_min_szn}, Confirmed T-30m) ===")
    print(ev_conf[["prop", "n", "mae_model", "mae_base", "delta_mae", "dist", "ou_ll", "ou_ll_homo", "ou_ece"]].to_string(index=False))

    pm_t24 = fit_nba_player_prop_models(feat, train_max_season=train_max_szn, train_min_season=prop_min_szn + 1, mode="pre_lineup", min_rotation_cut=rot_cut)
    ev_t24 = evaluate_nba_player_props_oos(pm_t24, feat, test_min_season=test_min_szn, min_rotation_cut=rot_cut)
    print(f"\n=== {league.upper()} PLAYER PROPS v4.0 LOCKED OOS (>= {test_min_szn}, Pre-Lineup T-24h) ===")
    print(ev_t24[["prop", "n", "mae_model", "mae_base", "delta_mae", "dist", "ou_ll", "ou_ll_homo", "ou_ece"]].to_string(index=False))

    # Verify star shrinkage fix on locked 2026-2027 stars
    stars = feat[(feat["season"] >= test_min_szn) & (feat["min_ewma_career"] >= (30.0 if league == "nba" else 28.0))]
    if len(stars) > 50:
        print(
            f"\nStar-shrinkage check (n={len(stars):,}): Actual min={stars['minutes'].mean():.2f} | "
            f"min_fast={stars['min_ewma_fast'].mean():.2f} | min_slow={stars['min_ewma_slow'].mean():.2f} | min_career={stars['min_ewma_career'].mean():.2f}"
        )
    print(f"[{league.upper()} v4.0 benchmark completed in {time.perf_counter() - t0:.1f}s]")


if __name__ == "__main__":
    run_league("wnba", min_hist_szn=2016, train_min_szn=2018, train_max_szn=2025, test_min_szn=2026)
    run_league("nba", min_hist_szn=2015, train_min_szn=2017, train_max_szn=2025, test_min_szn=2026)
