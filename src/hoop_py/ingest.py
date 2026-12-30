"""Free sportsdataverse-data NBA & WNBA parquet ingestion for hoopverse.

Caches strictly outside git under:
  - Men's NBA:   C:/dev/local_odds_cache/nba/
  - Women's WNBA: C:/dev/local_odds_cache/wnba/
"""
from __future__ import annotations

import pathlib
from typing import Any, Iterable

import pandas as pd
import requests

NBA_CACHE_DIR = pathlib.Path(r"C:\dev\local_odds_cache\nba")
WNBA_CACHE_DIR = pathlib.Path(r"C:\dev\local_odds_cache\wnba")
SDV_BASE = "https://github.com/sportsdataverse/sportsdataverse-data/releases/download"

LEAGUE_SPECS: dict[str, dict[str, Any]] = {
    "nba": {
        "cache_dir": NBA_CACHE_DIR,
        "default_seasons": tuple(range(2002, 2028)),
        "tables": (
            ("player_box", "espn_nba_player_boxscores", "player_box", "nba_player_box_all.parquet"),
            ("team_box", "espn_nba_team_boxscores", "team_box", "nba_team_box_all.parquet"),
            ("schedule", "espn_nba_schedules", "nba_schedule", "nba_schedule_all.parquet"),
        ),
        "pbp": ("pbp", "espn_nba_pbp", "play_by_play"),
    },
    "wnba": {
        "cache_dir": WNBA_CACHE_DIR,
        "default_seasons": tuple(range(2002, 2027)),
        "tables": (
            ("player_box", "espn_wnba_player_boxscores", "player_box", "wnba_player_box_all.parquet"),
            ("team_box", "espn_wnba_team_boxscores", "team_box", "wnba_team_box_all.parquet"),
            ("schedule", "espn_wnba_schedules", "wnba_schedule", "wnba_schedule_all.parquet"),
        ),
        "pbp": ("pbp", "espn_wnba_pbp", "play_by_play"),
    },
}


def get_league_cache_dir(league: str = "nba") -> pathlib.Path:
    lg = str(league).strip().lower()
    if lg not in LEAGUE_SPECS:
        raise ValueError(f"Unsupported league {league!r}; expected one of {tuple(LEAGUE_SPECS)}")
    return LEAGUE_SPECS[lg]["cache_dir"]


def _download_parquet(url: str, dest: pathlib.Path, *, force: bool = False) -> pathlib.Path | None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and not force and dest.stat().st_size > 1024:
        return dest
    r = requests.get(url, timeout=120, allow_redirects=True)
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


def sync_league_data(
    league: str = "nba",
    seasons: Iterable[int] | None = None,
    cache_dir: pathlib.Path | None = None,
    *,
    include_pbp: bool = False,
    force: bool = False,
    refresh_latest: bool = True,
) -> dict[str, Any]:
    """Download boxscores, schedules, and (optionally) play-by-play parquets for NBA or WNBA."""
    lg = str(league).strip().lower()
    if lg not in LEAGUE_SPECS:
        raise ValueError(f"Unsupported league {league!r}")
    spec = LEAGUE_SPECS[lg]
    cdir = cache_dir or spec["cache_dir"]
    seasons_list = sorted({int(s) for s in (seasons if seasons is not None else spec["default_seasons"])})
    max_yr = max(seasons_list) if seasons_list else 2027
    out: dict[str, Any] = {}

    for kind, tag, prefix, merged_name in spec["tables"]:
        for yr in seasons_list:
            do_force = force or (refresh_latest and yr == max_yr)
            _download_parquet(
                f"{SDV_BASE}/{tag}/{prefix}_{yr}.parquet",
                cdir / f"{prefix}_{yr}.parquet",
                force=do_force,
            )
        # Always merge ALL cached per-season parquets on disk so a partial season refresh
        # (e.g. seasons=[2027]) never truncates historical seasons in *_all.parquet.
        cached_parts = sorted(cdir.glob(f"{prefix}_[0-9][0-9][0-9][0-9].parquet"))
        frames = [pd.read_parquet(p) for p in cached_parts]
        if frames:
            merged = pd.concat(frames, ignore_index=True)
            out[kind] = _write_parquet_atomic(merged, cdir / merged_name)

    if include_pbp:
        _, tag, prefix = spec["pbp"]
        pbp_paths: list[pathlib.Path] = []
        for yr in seasons_list:
            do_force = force or (refresh_latest and yr == max_yr)
            p = _download_parquet(
                f"{SDV_BASE}/{tag}/{prefix}_{yr}.parquet",
                cdir / f"{prefix}_{yr}.parquet",
                force=do_force,
            )
            if p is not None:
                pbp_paths.append(p)
        out["pbp"] = pbp_paths

    return out


def sync_nba_data(
    seasons: Iterable[int] = tuple(range(2002, 2028)),
    cache_dir: pathlib.Path = NBA_CACHE_DIR,
    *,
    include_pbp: bool = False,
    force: bool = False,
    refresh_latest: bool = True,
) -> dict[str, Any]:
    """Download Men's NBA boxscores, schedules, and optional PBP from sportsdataverse-data."""
    return sync_league_data(
        "nba", seasons=seasons, cache_dir=cache_dir,
        include_pbp=include_pbp, force=force, refresh_latest=refresh_latest,
    )


def sync_wnba_data(
    seasons: Iterable[int] = tuple(range(2002, 2027)),
    cache_dir: pathlib.Path = WNBA_CACHE_DIR,
    *,
    include_pbp: bool = True,
    force: bool = False,
    refresh_latest: bool = True,
) -> dict[str, Any]:
    """Download Women's WNBA boxscores, schedules, and optional PBP from sportsdataverse-data."""
    return sync_league_data(
        "wnba", seasons=seasons, cache_dir=cache_dir,
        include_pbp=include_pbp, force=force, refresh_latest=refresh_latest,
    )


def load_league_cache(
    league: str = "nba",
    cache_dir: pathlib.Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load merged local player_box, team_box, and schedule parquets for NBA or WNBA."""
    lg = str(league).strip().lower()
    cdir = cache_dir or get_league_cache_dir(lg)
    pb = pd.read_parquet(cdir / f"{lg}_player_box_all.parquet")
    tb = pd.read_parquet(cdir / f"{lg}_team_box_all.parquet")
    sc_p = cdir / f"{lg}_schedule_all.parquet"
    sc = pd.read_parquet(sc_p) if sc_p.exists() else pd.DataFrame()
    return pb, tb, sc


def load_nba_cache(cache_dir: pathlib.Path = NBA_CACHE_DIR) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load merged local NBA player_box, team_box, and schedule parquets."""
    return load_league_cache("nba", cache_dir=cache_dir)


def load_league_pbp(
    league: str = "nba",
    seasons: Iterable[int] | None = None,
    columns: list[str] | None = None,
    cache_dir: pathlib.Path | None = None,
) -> pd.DataFrame:
    """Load per-season PBP parquets for NBA or WNBA with optional column pruning."""
    lg = str(league).strip().lower()
    cdir = cache_dir or get_league_cache_dir(lg)
    if seasons is None:
        files = sorted(cdir.glob("play_by_play_*.parquet"))
    else:
        files = [cdir / f"play_by_play_{int(yr)}.parquet" for yr in sorted({int(s) for s in seasons})]
        files = [p for p in files if p.exists()]
    if not files:
        raise FileNotFoundError(f"No play_by_play_*.parquet files found in {cdir}")
    import pyarrow.parquet as pq
    frames = []
    for p in files:
        if columns is not None:
            avail = set(pq.ParquetFile(p).schema_arrow.names)
            cols_use = [c for c in columns if c in avail]
            df_i = pd.read_parquet(p, columns=cols_use)
        else:
            df_i = pd.read_parquet(p)
        frames.append(df_i)
    return pd.concat(frames, ignore_index=True)


def load_league_player_core(
    league: str = "nba",
    cache_dir: pathlib.Path | None = None,
) -> pd.DataFrame:
    """Load merged local player bio/age/draft parquet (``{league}_player_core_all.parquet``)."""
    lg = str(league).strip().lower()
    cdir = cache_dir or get_league_cache_dir(lg)
    p = cdir / f"{lg}_player_core_all.parquet"
    return pd.read_parquet(p) if p.exists() else pd.DataFrame()


def load_nba_hustle_cache(
    cache_dir: pathlib.Path = NBA_CACHE_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load local official NBA per-game hustle logs and team game-log date bridge."""
    hp = cache_dir / "nba_game_hustle_all.parquet"
    gp = cache_dir / "nba_team_game_logs_all.parquet"
    h = pd.read_parquet(hp) if hp.exists() else pd.DataFrame()
    g = pd.read_parquet(gp) if gp.exists() else pd.DataFrame()
    return h, g


def load_nba_injury_reports(cache_dir: pathlib.Path = NBA_CACHE_DIR) -> pd.DataFrame:
    """Load local official hourly timestamped NBA injury reports (2019-2027)."""
    p = cache_dir / "nba_injury_report_all.parquet"
    return pd.read_parquet(p) if p.exists() else pd.DataFrame()


def load_nba_matchups_cache(
    cache_dir: pathlib.Path = NBA_CACHE_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load pre-aggregated per-game NBA Second Spectrum offensive & defensive matchup logs (2018-2027)."""
    op = cache_dir / "nba_game_matchups_off_2018_2027.parquet"
    dp = cache_dir / "nba_game_matchups_def_2018_2027.parquet"
    mo = pd.read_parquet(op) if op.exists() else pd.DataFrame()
    md = pd.read_parquet(dp) if dp.exists() else pd.DataFrame()
    return mo, md


def sync_nba_referees_and_coaches(
    seasons: Iterable[int] = tuple(range(2016, 2028)),
    cache_dir: pathlib.Path = NBA_CACHE_DIR,
    *,
    force: bool = False,
    refresh_latest: bool = True,
) -> dict[str, pathlib.Path]:
    """Download official NBA referee assignments (2016-2027) and coach timeout habits from sportsdataverse-data."""
    out: dict[str, pathlib.Path] = {}
    seasons_list = sorted({int(s) for s in seasons})
    max_yr = max(seasons_list) if seasons_list else 2027
    for yr in seasons_list:
        do_force = force or (refresh_latest and yr == max_yr)
        _download_parquet(
            f"{SDV_BASE}/nba_stats_referee_assignments/nba_referee_assignments_{yr}.parquet",
            cache_dir / f"nba_referee_assignments_{yr}.parquet",
            force=do_force,
        )
    ref_parts = sorted(cache_dir.glob("nba_referee_assignments_[0-9][0-9][0-9][0-9].parquet"))
    if ref_parts:
        out["referees"] = _write_parquet_atomic(
            pd.concat([pd.read_parquet(p) for p in ref_parts], ignore_index=True),
            cache_dir / "nba_referee_assignments_all.parquet",
        )
    p_coach = _download_parquet(
        f"{SDV_BASE}/nba_timeout_habits/nba_timeout_habits_coach.parquet",
        cache_dir / "nba_timeout_habits_coach.parquet",
        force=force or refresh_latest,
    )
    if p_coach is not None:
        out["coaches"] = p_coach
    return out


def load_nba_referees_and_coaches(
    cache_dir: pathlib.Path = NBA_CACHE_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load local official NBA referee assignments and head coach timeout habits."""
    rp = cache_dir / "nba_referee_assignments_all.parquet"
    cp = cache_dir / "nba_timeout_habits_coach.parquet"
    r = pd.read_parquet(rp) if rp.exists() else pd.DataFrame()
    c = pd.read_parquet(cp) if cp.exists() else pd.DataFrame()
    return r, c


def cache_health_summary(league: str = "nba", cache_dir: pathlib.Path | None = None) -> dict[str, Any]:
    """Return freshness & coverage diagnostics for the local NBA or WNBA parquet cache."""
    lg = str(league).strip().lower()
    cdir = cache_dir or get_league_cache_dir(lg)
    pb, tb, sc = load_league_cache(lg, cache_dir=cdir)
    pb_dates = pd.to_datetime(pb["game_date"], errors="coerce")
    tb_dates = pd.to_datetime(tb["game_date"], errors="coerce")
    pbp_files = sorted(p.name for p in cdir.glob("play_by_play_*.parquet"))
    return {
        "league": lg,
        "player_box_rows": int(len(pb)),
        "team_box_rows": int(len(tb)),
        "schedule_rows": int(len(sc)),
        "pbp_files": pbp_files,
        "seasons": sorted(int(s) for s in tb["season"].dropna().unique()),
        "min_game_date": str(tb_dates.min().date()) if tb_dates.notna().any() else None,
        "max_game_date": str(tb_dates.max().date()) if tb_dates.notna().any() else None,
        "player_max_date": str(pb_dates.max().date()) if pb_dates.notna().any() else None,
    }


if __name__ == "__main__":
    for lg in ("nba", "wnba"):
        res = sync_league_data(lg, include_pbp=True, refresh_latest=False)
        print(f"Synced {lg.upper()}: { {k: (len(v) if isinstance(v, list) else str(v.name)) for k, v in res.items()} }")
