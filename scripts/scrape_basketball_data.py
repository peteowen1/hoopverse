"""CLI runner for swish's first-party incremental basketball scraper (NBA & WNBA).

Scrapes directly from official public endpoints with ZERO sportsdataverse-data dependency:
  - ESPN scoreboard + summary -> schedule, team_box, player_box, play_by_play, rookie bios
  - stats.nba.com (curl_cffi Chrome TLS) -> team game logs, hustle, Second Spectrum matchups, referees
  - ak-static.cms.nba.com -> archives official NBA 15-min Injury Report PDF snapshots
"""
from __future__ import annotations

import argparse
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from hoop_py.scraper import (
    archive_live_nba_injury_pdf,
    scrape_espn_incremental,
    scrape_nba_stats_incremental,
)


def main() -> None:
    ap = argparse.ArgumentParser(description="First-party incremental NBA/WNBA scraper for swish")
    ap.add_argument("--league", choices=["nba", "wnba", "all"], default="nba")
    ap.add_argument("--start-date", default=None, help="Optional YYYY-MM-DD start date")
    ap.add_argument("--end-date", default=None, help="Optional YYYY-MM-DD end date")
    ap.add_argument("--lookback-days", type=int, default=7, help="Days back from today UTC when --start-date omitted")
    ap.add_argument("--forward-days", type=int, default=7, help="Days forward for schedule refresh")
    ap.add_argument("--season", type=int, default=2027, help="NBA stats.nba.com season end year (e.g. 2027 for 2026-27)")
    ap.add_argument("--skip-pbp", action="store_true")
    ap.add_argument("--skip-nba-stats", action="store_true")
    ap.add_argument("--max-nba-games", type=int, default=120, help="Max missing NBA stats.nba.com games per run")
    ap.add_argument("--skip-injuries", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    leagues = ["nba", "wnba"] if args.league == "all" else [args.league]
    for lg in leagues:
        res = scrape_espn_incremental(
            lg,
            start_date=args.start_date,
            end_date=args.end_date,
            lookback_days=args.lookback_days,
            forward_days=args.forward_days,
            include_pbp=not args.skip_pbp,
        )
        print(f"[ESPN {lg.upper()}] {res}")

    if "nba" in leagues and not args.skip_nba_stats:
        res_nba = scrape_nba_stats_incremental(
            season=args.season,
            max_games_per_run=args.max_nba_games,
        )
        print(f"[NBA STATS] {res_nba}")

    if "nba" in leagues and not args.skip_injuries:
        res_inj = archive_live_nba_injury_pdf(season=args.season)
        print(f"[NBA INJURY PDF] {res_inj}")

    print(f"[Done in {time.perf_counter() - t0:.1f}s]")


if __name__ == "__main__":
    main()
