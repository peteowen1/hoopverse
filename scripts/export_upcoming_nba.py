"""Export live v7.0 upcoming NBA match & player-prop projections JSON + append-only shadow CLV log.

Fetches real-time Official NBA 15-min Injury Report PDF + ESPN live tipoff / T-30m confirmed
starting-5 lineups, scores through the full v7.0 stack (luck-adjusted xRAPM + Game-Margin Empirical
SPM + DARKO optimal-HL props + Bio + Hustle), writes ``upcoming_nba_slate.json`` atomically, and
appends a timestamped snapshot to ``shadow_slate_log.jsonl`` for Betfair/Sportsbet CLV auditing.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from hoop_py import (
    NBA_CACHE_DIR,
    append_shadow_slate_log,
    archive_live_nba_injury_pdf,
    fetch_live_nba_lineups,
    load_nba_cache,
    score_upcoming_nba_slate,
    scrape_espn_incremental,
    scrape_nba_stats_incremental,
    sync_nba_data,
)


def main() -> None:
    ap = argparse.ArgumentParser(description="Export live v7.0 NBA slate JSON + append shadow CLV log.")
    ap.add_argument("--sync", action="store_true", help="Incrementally scrape latest games directly from ESPN + stats.nba.com + NBA injury PDF.")
    ap.add_argument("--use-sdv", action="store_true", help="Fallback to third-party sportsdataverse-data release sync instead of first-party scraper.")
    ap.add_argument("--offline", action="store_true", help="Skip live NBA PDF & ESPN fetches (cached schedule only).")
    ap.add_argument("--fast", action="store_true", help="Skip xRAPM/hustle stack (fast v7_fast mode for quick tests).")
    ap.add_argument("--as-of", type=str, default=None, help="Override slate date YYYY-MM-DD.")
    ap.add_argument("--horizon-days", type=int, default=2, help="Lookahead days in schedule.")
    ap.add_argument("--mode", choices=("pre_lineup", "confirmed"), default="pre_lineup")
    ap.add_argument("--no-shadow-log", action="store_true", help="Do not append to shadow_slate_log.jsonl.")
    ap.add_argument(
        "--out",
        type=pathlib.Path,
        default=NBA_CACHE_DIR / "upcoming_nba_slate.json",
        help="Output JSON path (outside git by default).",
    )
    ap.add_argument(
        "--shadow-log",
        type=pathlib.Path,
        default=NBA_CACHE_DIR / "shadow_slate_log.jsonl",
        help="Append-only JSONL shadow CLV log path.",
    )
    args = ap.parse_args()

    if args.sync and not args.offline:
        if args.use_sdv:
            sync_nba_data(seasons=[2027], refresh_latest=True)
        else:
            res_espn = scrape_espn_incremental("nba", lookback_days=7, forward_days=7, include_pbp=True)
            print(f"[SYNC ESPN] {res_espn}")
            try:
                res_nba = scrape_nba_stats_incremental(season=2027, max_games_per_run=25)
                print(f"[SYNC NBA STATS] {res_nba}")
            except Exception as exc:
                print(f"[WARN] Direct stats.nba.com sync skipped ({exc}); continuing with ESPN cache.")
            try:
                res_inj = archive_live_nba_injury_pdf(season=2027)
                print(f"[SYNC INJURY PDF] {res_inj}")
            except Exception as exc:
                print(f"[WARN] Injury PDF archive skipped ({exc}).")

    pb, tb, sc = load_nba_cache(NBA_CACHE_DIR)
    live_info = None
    if not args.offline:
        try:
            live_info = fetch_live_nba_lineups(as_of_date=args.as_of, horizon_days=args.horizon_days)
            n_inj = len(live_info["injuries_df"])
            n_out = int(live_info["injuries_df"]["is_out"].sum()) if n_inj else 0
            n_conf = sum(1 for g in live_info["games"].values() if g["lineups_confirmed"])
            print(
                f"Fetched live T-30m feeds: {len(live_info['games'])} ESPN games ({n_conf} confirmed starting-5), "
                f"{n_inj} injury rows ({n_out} OUT/DOUBTFUL), NBA PDF='{live_info['nba_pdf_label'] or 'none'}'."
            )
        except Exception as exc:
            print(f"[WARN] Live lineup fetch failed ({exc}); continuing offline.")

    slate = score_upcoming_nba_slate(
        pb,
        tb,
        sc,
        live_lineups=live_info,
        as_of_date=args.as_of,
        horizon_days=args.horizon_days,
        mode=args.mode,
        use_v7_stack=(not args.fast),
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(slate, indent=2), encoding="utf-8")
    tmp.replace(args.out)

    if not args.no_shadow_log and slate["n_matches"] > 0:
        append_shadow_slate_log(slate, args.shadow_log)
        print(f"[OK] Appended shadow CLV snapshot -> {args.shadow_log}")

    print(
        f"[OK] Exported {slate['model_version']} NBA slate ({slate.get('slate_date', 'none')}): "
        f"{slate['n_matches']} matches ({slate.get('n_confirmed_matches', 0)} confirmed T-30m), "
        f"{slate['n_players']} players -> {args.out}"
    )
    if slate["matches"]:
        print("\nUpcoming NBA matches:")
        for m in slate["matches"][:10]:
            mtt = f"T-{m['minutes_to_tipoff']:.0f}m" if m.get("minutes_to_tipoff") is not None else "sched"
            cf = "CONFIRMED" if m.get("lineups_confirmed") else "PRE-LINEUP"
            print(
                f"  {m['away_team']:4s} @ {m['home_team']:4s} [{mtt:7s} | {cf:10s}] | "
                f"Mgn={m['pred_margin']:+5.1f} (SD={m['pred_margin_sd']:.1f}, P_home={m['p_home_win']:.1%}) | "
                f"Tot={m['pred_total']:.1f} | OUT: H={len(m.get('home_out_players',[]))} A={len(m.get('away_out_players',[]))}"
            )
    if slate["player_props"]:
        print("\nTop projected scorers:")
        top_p = sorted(slate["player_props"], key=lambda x: x["props"]["points"]["mean"], reverse=True)[:10]
        for p in top_p:
            pts = p["props"]["points"]["mean"]
            reb = p["props"]["rebounds"]["mean"]
            ast = p["props"]["assists"]["mean"]
            fg3 = p["props"]["fg3m"]["mean"]
            print(
                f"  {p['player_name']:24s} ({p['team']:4s} vs {p['opponent']:4s}) [{p['injury_status'][:4]:4s}] | "
                f"Min={p['pred_minutes']:4.1f} | PTS={pts:4.1f} REB={reb:4.1f} AST={ast:4.1f} 3PM={fg3:3.1f}"
            )


if __name__ == "__main__":
    main()
