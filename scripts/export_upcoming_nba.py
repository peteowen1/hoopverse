"""Export daily upcoming NBA match & player-prop projections JSON for betting / hub integration."""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from hoop_py import (
    NBA_CACHE_DIR,
    fetch_espn_nba_injuries,
    load_nba_cache,
    score_upcoming_nba_slate,
    sync_nba_data,
)


def main() -> None:
    ap = argparse.ArgumentParser(description="Export upcoming NBA match & player-prop projections JSON.")
    ap.add_argument("--sync", action="store_true", help="Refresh current-season parquets from sportsdataverse first.")
    ap.add_argument("--offline", action="store_true", help="Skip live ESPN injury API fetch (use cached schedule only).")
    ap.add_argument("--as-of", type=str, default=None, help="Override slate date YYYY-MM-DD.")
    ap.add_argument("--horizon-days", type=int, default=2, help="Lookahead days in schedule.")
    ap.add_argument("--mode", choices=("pre_lineup", "confirmed"), default="pre_lineup")
    ap.add_argument(
        "--out",
        type=pathlib.Path,
        default=NBA_CACHE_DIR / "upcoming_nba_slate.json",
        help="Output JSON path (outside git by default).",
    )
    args = ap.parse_args()

    if args.sync and not args.offline:
        sync_nba_data()

    pb, tb, sc = load_nba_cache(NBA_CACHE_DIR)
    inj_df = None
    if not args.offline:
        try:
            inj_df = fetch_espn_nba_injuries()
            print(f"Fetched {len(inj_df)} ESPN injury rows ({int(inj_df['is_out'].sum())} OUT/DOUBTFUL).")
        except Exception as exc:
            print(f"[WARN] ESPN injury fetch failed ({exc}); continuing without live injuries.")

    slate = score_upcoming_nba_slate(
        pb,
        tb,
        sc,
        injuries_df=inj_df,
        as_of_date=args.as_of,
        horizon_days=args.horizon_days,
        mode=args.mode,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(slate, indent=2), encoding="utf-8")
    tmp.replace(args.out)

    print(
        f"[OK] Exported NBA slate ({slate.get('slate_date', 'none')}): "
        f"{slate['n_matches']} matches, {slate['n_players']} players -> {args.out}"
    )
    if slate["matches"]:
        print("\nTop upcoming matches:")
        for m in slate["matches"][:6]:
            print(
                f"  {m['away_team']} @ {m['home_team']} | "
                f"Mgn={m['pred_margin']:+.1f} (SD={m['pred_margin_sd']:.1f}, P_home={m['p_home_win']:.1%}) | "
                f"Tot={m['pred_total']:.1f}"
            )
    if slate["player_props"]:
        print("\nTop projected scorers:")
        top_p = sorted(slate["player_props"], key=lambda x: x["props"]["points"]["mean"], reverse=True)[:8]
        for p in top_p:
            pts = p["props"]["points"]["mean"]
            reb = p["props"]["rebounds"]["mean"]
            ast = p["props"]["assists"]["mean"]
            fg3 = p["props"]["fg3m"]["mean"]
            print(
                f"  {p['player_name']:24s} ({p['team']} vs {p['opponent']}) | "
                f"Min={p['pred_minutes']:4.1f} | PTS={pts:4.1f} REB={reb:4.1f} AST={ast:4.1f} 3PM={fg3:3.1f}"
            )


if __name__ == "__main__":
    main()
