"""Locked OOS Benchmark + Per-Cut Calibration Audit + Copula DD/TD for hoopverse v9.0
(Men's NBA 2026-27 & Women's WNBA 2026).

100% empirically fitted & market-free models trained strictly <= 2025:
  - v9.0 Match Model: Champion v7.0 Empirical Margin/Totals + strictly causal Official NBA
    Referee Crew tendencies (`ref_tot_pts_oe`, `ref_fta_oe`, `ref_pf_oe`).
  - v9.0 Player Props: 3-Family Ensemble (Ridge + 0.35 LGBM + 0.35 CatBoost) + domain-physics
    50/50 Normal+Gamma (`normal_gamma`) / Heteroscedastic NegBin (`nbinom_het`) + strictly
    causal trailing 90-day league centering + Player-Pair Teammate-Out Elasticity.
  - v9.0 Correlated Gaussian Copula: Position-stratified Double-Double & Triple-Double odds
    strictly OOS vs independent marginals.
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
    DEFAULT_CENTERED_PROPS,
    apply_prop_centering_factors,
    build_causal_hustle_ratings,
    build_causal_nba_player_features,
    build_causal_pbp_epv_player_ratings,
    build_causal_player_impact_and_roster,
    build_causal_referee_ratings,
    build_causal_team_ratings,
    build_causal_team_xrapm_roster,
    build_causal_xrapm_ratings,
    build_nba_match_features,
    build_player_bio_table,
    build_pretipoff_team_roster_strength,
    calibrate_injury_status_probs,
    calibrate_pretipoff_play_tables,
    calibration_diagnostics,
    compute_causal_prop_centering_factors,
    compute_per_game_pbp_epv,
    evaluate_milestones_oos,
    evaluate_nba_player_props_oos,
    fit_epv_model,
    fit_nba_match_model,
    fit_nba_player_prop_models,
    fit_prop_copula_model,
    fit_shot_dual_track_model,
    generate_oof_match_predictions,
    get_league_config,
    load_league_cache,
    load_league_player_core,
    load_nba_hustle_cache,
    load_nba_injury_reports,
    load_nba_referees_and_coaches,
    load_offline_closing_spreads,
    load_or_extract_pbp_stints,
    load_prepared_pbp,
    parse_pretipoff_injury_reports,
)


def _offline_spread_check(mdf: pd.DataFrame, mm, league: str, test_min: int, test_max: int | None = None) -> dict:
    sp = load_offline_closing_spreads(league)
    msk = mdf["season"] >= test_min
    if test_max is not None:
        msk &= mdf["season"] <= test_max
    te = mdf[msk].copy()
    pf = mm.predict_full(te)
    te["pred_margin"] = pf["pred_margin"].to_numpy()
    te["pred_total"] = pf["pred_total"].to_numpy()
    te["p_home_win"] = pf["p_home_win"].to_numpy()
    j = te.merge(sp[["game_id", "market_home_spread"]], on="game_id", how="inner")
    ym = j["actual_margin"].to_numpy(float)
    yt = j["actual_total"].to_numpy(float)
    yw = j["home_win"].to_numpy(float)
    pm = j["pred_margin"].to_numpy(float)
    pt = j["pred_total"].to_numpy(float)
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
    # Two-sided paired permutation / bootstrap p-value
    p_val = float(2.0 * min(np.mean(boot <= 0.0), np.mean(boot >= 0.0)))
    cal = calibration_diagnostics(yw, pw)
    return {
        "n": int(len(j)),
        "mae_mod": float(np.mean(np.abs(ym - pm))),
        "mae_mkt": float(np.mean(np.abs(ym - ms))),
        "tot_mae": float(np.mean(np.abs(yt - pt))),
        "tot_rmse": float(np.sqrt(np.mean((yt - pt) ** 2))),
        "tot_bias": float(np.mean(pt - yt)),
        "ll_mod": float(np.mean(ll_mod)),
        "ll_mkt": float(np.mean(ll_mkt)),
        "ll_gap": float(np.mean(diff)),
        "ci_lo": float(np.quantile(boot, 0.025)),
        "ci_hi": float(np.quantile(boot, 0.975)),
        "p_val": p_val,
        "corr": float(np.corrcoef(pm, ms)[0, 1]),
        "slope": cal["cal_slope"],
        "ece": cal["ece"],
    }


def run_league(league: str, min_hist_szn: int, train_min_szn: int, train_max_szn: int = 2025, test_min_szn: int = 2026) -> None:
    t0 = time.perf_counter()
    lcfg = get_league_config(league)
    print(f"\n{'=' * 88}\n  HOOPVERSE v9.0 LOCKED OOS BENCHMARK — {league.upper()} (Hist {min_hist_szn}+, Train {train_min_szn}-{train_max_szn}, OOS >= {test_min_szn})\n{'=' * 88}")

    pb, tb, sc = load_league_cache(league)
    pb = pb[pb["season"] >= min_hist_szn].copy()
    tb = tb[tb["season"] >= min_hist_szn].copy()
    sc = sc[sc["season"] >= min_hist_szn].copy()

    core = load_league_player_core(league)
    bio = build_player_bio_table(core, league=league) if not core.empty else None

    hustle = None
    pretip_60 = None
    unlisted_p = None
    game_refs = None
    if league == "nba":
        gh, gl = load_nba_hustle_cache()
        if not gh.empty and not gl.empty:
            hustle = build_causal_hustle_ratings(pb[pb["season"] >= 2016], gh, gl, schedule=sc[sc["season"] >= 2016], league="nba")
        ref_raw, _ = load_nba_referees_and_coaches()
        if not ref_raw.empty:
            game_refs, _ = build_causal_referee_ratings(ref_raw, tb[tb["season"] >= 2016], schedule=sc[sc["season"] >= 2016], league="nba")
        inj_raw = load_nba_injury_reports()
        if not inj_raw.empty:
            pretip_60 = parse_pretipoff_injury_reports(inj_raw, lead_minutes=60, league="nba")
            cal_p = calibrate_injury_status_probs(pretip_60, pb, train_max_season=train_max_szn, league="nba")
            pretip_60["p_play"] = pretip_60["status_upper"].map(cal_p).fillna(0.50)
            unlisted_p = cal_p.get("UNLISTED")

    tr = build_causal_team_ratings(tb, schedule=sc, league=league)
    p_imp, rost = build_causal_player_impact_and_roster(pb, schedule=sc, league=league)
    szns = sorted(int(s) for s in pb["season"].dropna().unique())
    stints, _ = load_or_extract_pbp_stints(league, seasons=szns)

    epv_cache = pathlib.Path(rf"C:\dev\local_odds_cache\{league}\per_game_epv_{league}_{max(2021 if league=='nba' else 2022, min(szns))}_{max(szns)}.parquet")
    if epv_cache.exists():
        pg_epv = pd.read_parquet(epv_cache)
    else:
        epv_szns = [s for s in szns if s >= (2021 if league == "nba" else 2022)]
        pbp_in = load_prepared_pbp(league, seasons=epv_szns)
        sm, _ = fit_shot_dual_track_model(pbp_in, league=league, train_max_season=train_max_szn)
        em = fit_epv_model(pbp_in, league=league, train_max_season=train_max_szn)
        pg_epv = compute_per_game_pbp_epv(pbp_in, sm, em, league=league)
        pg_epv.to_parquet(epv_cache, index=False)

    c_epv = build_causal_pbp_epv_player_ratings(pg_epv, pb, sc, league=league)
    xrapm = build_causal_xrapm_ratings(stints, pb, player_impact=p_imp, pbp_epv_ratings=c_epv, schedule=sc, league=league)
    xr_rost = build_causal_team_xrapm_roster(pb, xrapm, pbp_epv_df=c_epv, schedule=sc, league=league)

    alpha_m = float(lcfg["alpha_margin"])
    mdf = build_nba_match_features(tb, schedule=sc, league=league, team_ratings=tr, team_roster=rost, team_xrapm=xr_rost, referee_games=game_refs)
    mm = fit_nba_match_model(mdf, train_max_season=train_max_szn, train_min_season=train_min_szn, alpha_margin=alpha_m)
    sc_r = _offline_spread_check(mdf, mm, league, test_min_szn)
    print(
        f"Match v9.5 [T-0m Active, alpha_m={alpha_m:.0f}, n={sc_r['n']:4d}] WinLL={sc_r['ll_mod']:.5f} vs Mkt={sc_r['ll_mkt']:.5f} "
        f"(gap {sc_r['ll_gap']:+.5f}, p={sc_r['p_val']:.4f}, 95% CI [{sc_r['ci_lo']:+.5f}, {sc_r['ci_hi']:+.5f}], slope={sc_r['slope']:.3f}, ECE={sc_r['ece']:.4f}) | "
        f"MgnMAE={sc_r['mae_mod']:.3f} vs {sc_r['mae_mkt']:.3f} | TotMAE={sc_r['tot_mae']:.3f} TotRMSE={sc_r['tot_rmse']:.3f} Bias={sc_r['tot_bias']:+.2f} | Corr={sc_r['corr']:.4f}"
    )

    if league == "nba":
        sc_26 = _offline_spread_check(mdf, mm, league, 2026, 2026)
        print(
            f"Match v9.0 [2026 Full Szn, n={sc_26['n']:4d}] WinLL={sc_26['ll_mod']:.5f} vs Mkt={sc_26['ll_mkt']:.5f} "
            f"(gap {sc_26['ll_gap']:+.5f}, p={sc_26['p_val']:.4f}, 95% CI [{sc_26['ci_lo']:+.5f}, {sc_26['ci_hi']:+.5f}]) | "
            f"MgnMAE={sc_26['mae_mod']:.3f} vs {sc_26['mae_mkt']:.3f} | TotMAE={sc_26['tot_mae']:.3f} TotRMSE={sc_26['tot_rmse']:.3f}"
        )

    if league == "nba" and pretip_60 is not None:
        pb19 = pb[pb["season"] >= 2019].copy()
        tb19 = tb[tb["season"] >= 2019].copy()
        sc19 = sc[sc["season"] >= 2019].copy()
        play_tbls = calibrate_pretipoff_play_tables(pretip_60, pb, schedule=sc, train_max_season=train_max_szn, league="nba")
        r_t60, xr_t60 = build_pretipoff_team_roster_strength(
            pb19, xrapm, pretip_60, player_impact=p_imp, schedule=sc19, league="nba", play_tables=play_tbls,
        )
        mdf_t60 = build_nba_match_features(tb19, schedule=sc19, league="nba", team_ratings=tr, team_roster=r_t60, team_xrapm=xr_t60, referee_games=game_refs)
        mm_t60 = fit_nba_match_model(mdf_t60, train_max_season=train_max_szn, train_min_season=2020)
        sc_t60 = _offline_spread_check(mdf_t60, mm_t60, league, test_min_szn)
        print(
            f"Match v9.0 [100% HONEST T-60m Injury, n={sc_t60['n']:4d}] WinLL={sc_t60['ll_mod']:.5f} vs Mkt={sc_t60['ll_mkt']:.5f} "
            f"(gap {sc_t60['ll_gap']:+.5f}, p={sc_t60['p_val']:.4f}, 95% CI [{sc_t60['ci_lo']:+.5f}, {sc_t60['ci_hi']:+.5f}]) | "
            f"MgnMAE={sc_t60['mae_mod']:.3f} vs {sc_t60['mae_mkt']:.3f} | TotMAE={sc_t60['tot_mae']:.3f} TotRMSE={sc_t60['tot_rmse']:.3f} | Corr={sc_t60['corr']:.4f}"
        )

    mp_oof = generate_oof_match_predictions(mdf[mdf["season"] >= train_min_szn - 1], alpha_margin=alpha_m)
    pb_p = pb[pb["season"] >= 2018].copy()
    sc_p = sc[sc["season"] >= 2018].copy()
    rot_cut = float(lcfg["min_rotation_cut"])
    feat = build_causal_nba_player_features(
        pb_p, tb, sc_p, league=league, team_ratings=tr, match_preds=mp_oof,
        player_xrapm=xrapm, pbp_epv_ratings=c_epv, team_xrapm=xr_rost, bio_df=bio, hustle_df=hustle,
        referee_games=game_refs,
    )
    pm_c = fit_nba_player_prop_models(feat, train_max_season=train_max_szn, train_min_season=2019, mode="confirmed", min_rotation_cut=rot_cut)
    ev_c = evaluate_nba_player_props_oos(pm_c, feat, test_min_season=test_min_szn, min_rotation_cut=rot_cut)
    print(f"\n--- {league.upper()} Player Props v9.0 (Confirmed T-30m, +Pair Elasticity & 90d Centering) ---")
    print(ev_c[["prop", "n", "mae_model", "mae_base", "delta_mae", "dist", "ou_ll", "ou_ece"]].to_string(index=False))

    cop = fit_prop_copula_model(feat, pm_c, train_max_season=train_max_szn, train_min_season=2019, min_rotation_cut=rot_cut)
    ms_oos = evaluate_milestones_oos(cop, pm_c, feat, test_min_season=test_min_szn, min_rotation_cut=rot_cut)
    print(f"\n--- {league.upper()} Correlated Copula Milestones Locked >={test_min_szn} (n={ms_oos['n']:,}) ---")
    print(f"  Double-Double Copula: {ms_oos['dd_copula']} | Indep: {ms_oos['dd_indep']}")
    print(f"  Triple-Double Copula: {ms_oos['td_copula']} | Indep: {ms_oos['td_indep']}")

    pm_p = fit_nba_player_prop_models(feat, train_max_season=train_max_szn, train_min_season=2019, mode="pre_lineup", min_rotation_cut=rot_cut)
    ev_p = evaluate_nba_player_props_oos(pm_p, feat, test_min_season=test_min_szn, min_rotation_cut=rot_cut)
    print(f"\n--- {league.upper()} Player Props v9.5 (Pre-Lineup T-24h, raw) ---")
    print(ev_p[["prop", "n", "mae_model", "mae_base", "delta_mae", "dist", "ou_ll", "ou_ece"]].to_string(index=False))

    if league == "nba":
        te_p = feat[(feat["season"] >= test_min_szn) & (feat["n_prev_games"] >= 5) & (feat["min_ewma_slow"] >= rot_cut)].copy()
        pf_p = pm_p.predict_frame(te_p)
        c_fac = compute_causal_prop_centering_factors(te_p, pf_p, props=DEFAULT_CENTERED_PROPS, win_days=60, k_prior=400.0)
        pf_c = apply_prop_centering_factors(pf_p, c_fac, gdates=te_p["gdate"])
        print("\n--- NBA Player Props v9.5 (Pre-Lineup T-24h + Causal 60d Multiplicative Centering) ---")
        for sp_c in DEFAULT_CENTERED_PROPS:
            yv = te_p[sp_c].to_numpy(float)
            mr = pf_p[f"pred_{sp_c}"].to_numpy(float)
            mc = pf_c[f"pred_{sp_c}"].to_numpy(float)
            print(f"  {sp_c:9s}: raw MAE={np.mean(np.abs(yv-mr)):.4f} (bias={(mr-yv).mean():+.3f}) -> c60 MAE={np.mean(np.abs(yv-mc)):.4f} (bias={(mc-yv).mean():+.3f}) | latest_scale={c_fac[sp_c]['__latest__']:.4f}")

    if league == "nba" and pretip_60 is not None:
        feat_t60 = build_causal_nba_player_features(
            pb[pb["season"] >= 2019].copy(), tb, sc[sc["season"] >= 2019].copy(), league="nba",
            team_ratings=tr, match_preds=mp_oof, player_xrapm=xrapm, pbp_epv_ratings=c_epv,
            team_xrapm=xr_rost, bio_df=bio, hustle_df=hustle, referee_games=game_refs, pretip_injuries=pretip_60,
        )
        pm_t60 = fit_nba_player_prop_models(feat_t60, train_max_season=train_max_szn, train_min_season=2020, mode="pre_lineup", min_rotation_cut=rot_cut)
        ev_t60 = evaluate_nba_player_props_oos(pm_t60, feat_t60, test_min_season=test_min_szn, min_rotation_cut=rot_cut)
        print("\n--- NBA Player Props v9.0 (100% HONEST T-60m Injury Report) ---")
        print(ev_t60[["prop", "n", "mae_model", "mae_base", "delta_mae", "dist", "ou_ll", "ou_ece"]].to_string(index=False))

    print(f"\n[{league.upper()} v9.0 locked benchmark completed in {time.perf_counter() - t0:.1f}s]")


def main() -> None:
    run_league("nba", min_hist_szn=2015, train_min_szn=2016)
    run_league("wnba", min_hist_szn=2017, train_min_szn=2018)


if __name__ == "__main__":
    main()
