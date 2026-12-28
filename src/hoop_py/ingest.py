"""Free sportsdataverse-data NBA parquet ingestion for hoopverse (cached in C:/dev/local_odds_cache/nba)."""
from __future__ import annotations

import pathlib
from typing import Iterable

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


def sync_nba_data(
    seasons: Iterable[int] = (2023, 2024, 2025, 2026, 2027),
    cache_dir: pathlib.Path = NBA_CACHE_DIR,
    *,
    force: bool = False,
) -> dict[str, pathlib.Path]:
    """Download NBA player boxscores, team boxscores, and schedules from sportsdataverse-data."""
    out: dict[str, pathlib.Path] = {}
    seasons_list = sorted({int(s) for s in seasons})

    for kind, tag, prefix, merged_name in (
        ("player_box", "espn_nba_player_boxscores", "player_box", "nba_player_box_all.parquet"),
        ("team_box", "espn_nba_team_boxscores", "team_box", "nba_team_box_all.parquet"),
        ("schedule", "espn_nba_schedules", "nba_schedule", "nba_schedule_all.parquet"),
    ):
        frames: list[pd.DataFrame] = []
        for yr in seasons_list:
            # Always force-refresh the live current season (max yr) if requested
            p = _download_parquet(
                f"{SDV_BASE}/{tag}/{prefix}_{yr}.parquet",
                cache_dir / f"{prefix}_{yr}.parquet",
                force=force,
            )
            if p is not None:
                frames.append(pd.read_parquet(p))
        if frames:
            merged = pd.concat(frames, ignore_index=True)
            dest = cache_dir / merged_name
            merged.to_parquet(dest, index=False)
            out[kind] = dest

    return out


if __name__ == "__main__":
    res = sync_nba_data()
    for k, p in res.items():
        df = pd.read_parquet(p)
        print(f"NBA {k:14s}: {df.shape} | cols={list(df.columns)[:12]}")
