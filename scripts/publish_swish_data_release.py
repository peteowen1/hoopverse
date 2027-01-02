"""Publish compact current-season first-party basketball parquets to GitHub Releases (`peteowen1/swish`).

Creates/updates a compact release (e.g. ``data-2027``) containing only the active season's
first-party scraped parquets (ESPN boxscores/schedule/PBP/bios + stats.nba.com game logs,
hustle, Second Spectrum matchups, referees + archived official NBA injury PDF snapshots)
along with a SHA-256 ``manifest.json``, so GitHub Actions or any fresh machine can pull
fresh first-party data without relying on third-party ``sportsdataverse-data`` releases.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import pathlib
import shutil
import subprocess
import sys
from typing import Any

import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from hoop_py.ingest import NBA_CACHE_DIR, WNBA_CACHE_DIR, _write_parquet_atomic

DEFAULT_REPO = "peteowen1/swish"


def _sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _max_date_str(df: pd.DataFrame) -> str | None:
    for c in ("game_date", "gdate", "report_datetime"):
        if c in df.columns:
            s = pd.to_datetime(df[c], errors="coerce").dropna()
            if not s.empty:
                return str(s.max().date())
    return None


def stage_season_release_assets(
    *,
    league: str = "nba",
    season: int = 2027,
    cache_dir: pathlib.Path | None = None,
    stage_dir: pathlib.Path | None = None,
) -> tuple[pathlib.Path, dict[str, Any]]:
    """Build compact single-season parquet assets + ``manifest.json`` in ``stage_dir``."""
    lg = str(league).strip().lower()
    cdir = cache_dir or (NBA_CACHE_DIR if lg == "nba" else WNBA_CACHE_DIR)
    sdir = stage_dir or (cdir / "release_staging" / f"{lg}-data-{season}")
    sdir.mkdir(parents=True, exist_ok=True)

    # 1. Direct per-season files (copy verbatim)
    direct_files = [
        f"{lg}_schedule_{season}.parquet",
        f"team_box_{season}.parquet",
        f"player_box_{season}.parquet",
        f"play_by_play_{season}.parquet",
    ]
    # 2. Multi-season files -> filter cleanly to `season == season`
    sliced_specs: list[tuple[str, str]] = [
        (f"{lg}_player_core_all.parquet", f"{lg}_player_core_{season}.parquet"),
    ]
    if lg == "nba":
        sliced_specs.extend([
            ("nba_team_game_logs_all.parquet", f"nba_team_game_logs_{season}.parquet"),
            ("nba_game_hustle_all.parquet", f"nba_game_hustle_{season}.parquet"),
            ("nba_game_matchups_off_2018_2027.parquet", f"nba_game_matchups_off_{season}.parquet"),
            ("nba_game_matchups_def_2018_2027.parquet", f"nba_game_matchups_def_{season}.parquet"),
            ("nba_referee_assignments_all.parquet", f"nba_referee_assignments_{season}.parquet"),
            ("nba_injury_report_all.parquet", f"nba_injury_report_{season}.parquet"),
        ])

    assets_meta: list[dict[str, Any]] = []
    for fname in direct_files:
        src = cdir / fname
        if not src.exists():
            continue
        dst = sdir / fname
        shutil.copy2(src, dst)
        df = pd.read_parquet(dst)
        assets_meta.append({
            "file": fname,
            "rows": int(len(df)),
            "bytes": int(dst.stat().st_size),
            "max_date": _max_date_str(df),
            "sha256": _sha256_file(dst),
        })

    for src_name, dst_name in sliced_specs:
        src = cdir / src_name
        if not src.exists():
            continue
        df = pd.read_parquet(src)
        if "season" in df.columns:
            df = df[pd.to_numeric(df["season"], errors="coerce") == int(season)].reset_index(drop=True)
        if df.empty:
            continue
        dst = sdir / dst_name
        _write_parquet_atomic(df, dst)
        assets_meta.append({
            "file": dst_name,
            "rows": int(len(df)),
            "bytes": int(dst.stat().st_size),
            "max_date": _max_date_str(df),
            "sha256": _sha256_file(dst),
        })

    manifest = {
        "league": lg,
        "season": int(season),
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source": "swish first-party scraper (ESPN + stats.nba.com + official NBA injury PDF)",
        "assets": assets_meta,
    }
    man_path = sdir / "manifest.json"
    man_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return sdir, manifest


def publish_release(
    stage_dir: pathlib.Path,
    *,
    repo: str = DEFAULT_REPO,
    tag: str = "data-2027",
    title: str | None = None,
    clobber: bool = False,
    dry_run: bool = False,
) -> list[pathlib.Path]:
    """Upload staged parquet assets + ``manifest.json`` to GitHub Release ``tag``."""
    files = sorted(p for p in stage_dir.iterdir() if p.is_file() and p.suffix in (".parquet", ".json"))
    if not files:
        raise FileNotFoundError(f"No staged assets found in {stage_dir}")
    if dry_run:
        return files

    rel_title = title or f"swish First-Party Data ({tag})"
    # Check whether release already exists
    chk = subprocess.run(
        ["gh", "release", "view", tag, "--repo", repo],
        capture_output=True,
        text=True,
    )
    if chk.returncode != 0:
        notes = (
            f"Automated first-party scraped basketball datasets (`{tag}`) produced by "
            f"`scripts/scrape_basketball_data.py` (ESPN + stats.nba.com + official NBA injury PDF)."
        )
        cmd = ["gh", "release", "create", tag, "--repo", repo, "--title", rel_title, "--notes", notes] + [str(p) for p in files]
        subprocess.run(cmd, check=True)
    else:
        cmd = ["gh", "release", "upload", tag, "--repo", repo]
        if clobber:
            cmd.append("--clobber")
        cmd.extend(str(p) for p in files)
        subprocess.run(cmd, check=True)
    return files


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage & publish compact current-season swish data to GitHub Releases.")
    ap.add_argument("--league", choices=["nba", "wnba"], default="nba")
    ap.add_argument("--season", type=int, default=2027)
    ap.add_argument("--repo", default=DEFAULT_REPO)
    ap.add_argument("--tag", default=None, help="Release tag (default: data-{season} for NBA, wnba-data-{season} for WNBA)")
    ap.add_argument("--clobber", action="store_true", help="Overwrite existing assets on an existing release tag.")
    ap.add_argument("--dry-run", action="store_true", help="Stage files locally without uploading to GitHub.")
    args = ap.parse_args()

    tag = args.tag or (f"data-{args.season}" if args.league == "nba" else f"wnba-data-{args.season}")
    sdir, manifest = stage_season_release_assets(league=args.league, season=args.season)
    tot_mb = sum(a["bytes"] for a in manifest["assets"]) / (1024 * 1024)
    print(f"[STAGED] {len(manifest['assets'])} parquet assets ({tot_mb:.2f} MB) -> {sdir}")
    for a in manifest["assets"]:
        print(f"  - {a['file']:42s} rows={a['rows']:8,d}  max_date={str(a['max_date']):10s}  ({a['bytes']/1024:7.1f} KB)")
    if not args.dry_run:
        publish_release(sdir, repo=args.repo, tag=tag, clobber=args.clobber, dry_run=False)
        print(f"[OK] Published release '{tag}' to {args.repo}")


if __name__ == "__main__":
    main()
