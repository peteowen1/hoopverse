"""Free sportsdataverse-data NBA parquet ingestion for hoopverse (cached in C:/dev/local_odds_cache/nba)."""
from __future__ import annotations

import pathlib
from typing import Any, Iterable

import pandas as pd
import requests

NBA_CACHE_DIR = pathlib.Path(r"C:\dev\local_odds_cache\nba")
SDV_BASE = "https://github.com/sportsdataverse/sportsdataverse-data/releases/download"


def _download_parquet(url: str, dest: pathlib.Path, *, force: bool = False) -> pathlib.Path | None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and not force and dest.stat().st_size > 1024:
        return dest
    r = requests.get(url, timeout=60, allow_redirects=True)
    if r.status_code != 200 or len(r.content) < 512:
        return None
    tmp = dest.with_suffix(".parquet.tmp")
    tmp.write_bytes(r.content)
    tmp.replace(dest)
    return dest


def _write_parquet_atomic(df: pd.DataFrame, dest: pathlib.Path) -> pathlib.Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".parquet.tmp")
    df.to_parquet(tmp, index=False)
    tmp.replace(dest)
    return dest


def sync_nba_data(
    seasons: Iterable[int] = (2023, 2024, 2025, 2026, 2027),
    cache_dir: pathlib.Path = NBA_CACHE_DIR,
    *,
    force: bool = False,
    refresh_latest: bool = True,
) -> dict[str, pathlib.Path]:
    """Download NBA player boxscores, team boxscores, and schedules from sportsdataverse-data."""
    out: dict[str, pathlib.Path] = {}
    seasons_list = sorted({int(s) for s in seasons})
    max_yr = max(seasons_list) if seasons_list else 2027

    for kind, tag, prefix, merged_name in (
        ("player_box", "espn_nba_player_boxscores", "player_box", "nba_player_box_all.parquet"),
        ("team_box", "espn_nba_team_boxscores", "team_box", "nba_team_box_all.parquet"),
        ("schedule", "espn_nba_schedules", "nba_schedule", "nba_schedule_all.parquet"),
    ):
        frames: list[pd.DataFrame] = []
        for yr in seasons_list:
            do_force = force or (refresh_latest and yr == max_yr)
            p = _download_parquet(
                f"{SDV_BASE}/{tag}/{prefix}_{yr}.parquet",
                cache_dir / f"{prefix}_{yr}.parquet",
                force=do_force,
            )
            if p is not None:
                frames.append(pd.read_parquet(p))
        if frames:
            merged = pd.concat(frames, ignore_index=True)
            dest = _write_parquet_atomic(merged, cache_dir / merged_name)
            out[kind] = dest

    return out


def load_nba_cache(cache_dir: pathlib.Path = NBA_CACHE_DIR) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load merged local NBA player_box, team_box, and schedule parquets."""
    pb = pd.read_parquet(cache_dir / "nba_player_box_all.parquet")
    tb = pd.read_parquet(cache_dir / "nba_team_box_all.parquet")
    sc_p = cache_dir / "nba_schedule_all.parquet"
    sc = pd.read_parquet(sc_p) if sc_p.exists() else pd.DataFrame()
    return pb, tb, sc


def cache_health_summary(cache_dir: pathlib.Path = NBA_CACHE_DIR) -> dict[str, Any]:
    """Return freshness & coverage diagnostics for the local NBA parquet cache."""
    pb, tb, sc = load_nba_cache(cache_dir)
    pb_dates = pd.to_datetime(pb["game_date"], errors="coerce")
    tb_dates = pd.to_datetime(tb["game_date"], errors="coerce")
    return {
        "player_box_rows": int(len(pb)),
        "team_box_rows": int(len(tb)),
        "schedule_rows": int(len(sc)),
        "seasons": sorted(int(s) for s in tb["season"].dropna().unique()),
        "min_game_date": str(tb_dates.min().date()) if tb_dates.notna().any() else None,
        "max_game_date": str(tb_dates.max().date()) if tb_dates.notna().any() else None,
        "player_max_date": str(pb_dates.max().date()) if pb_dates.notna().any() else None,
    }


if __name__ == "__main__":
    res = sync_nba_data()
    for k, p in res.items():
        df = pd.read_parquet(p)
        print(f"NBA {k:14s}: {df.shape} | cols={list(df.columns)[:12]}")
