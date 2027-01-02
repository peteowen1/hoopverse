"""Live NBA T-30m Confirmed Lineup / Official Injury PDF Fetcher & v7.0 Upcoming Slate Scorer.

Combines TWO zero-auth official live feeds for real-time T-30m active/inactive & starting-5 parity:
  1. Official NBA 15-min / hourly Injury Report PDF
     (``https://ak-static.cms.nba.com/referee/injury/Injury-Report_YYYY-MM-DD_HH_MM{AM|PM}.pdf``)
     — the exact same official source as our 1.44M-row historical injury archive!
  2. ESPN Live Scoreboard + Per-Game Summary
     (``site.api.espn.com/apis/site/v2/sports/basketball/nba/{scoreboard,summary,injuries}``)
     — provides exact UTC tipoff times (``minutes_to_tipoff``), pre-tipoff confirmed starting-5 &
     inactive lists once published (~T-30m), and multi-day injury statuses.

Uses exact train/serve parity: upcoming games are appended as unplayed placeholder rows
strictly AFTER all completed historical games and scored through the identical causal
``v7.0`` ``ratings``, ``rapm`` (luck-adjusted xRAPM), ``bio_aging`` (Bio + Hustle),
``match_model``, and ``player_props`` feature builders!
"""
from __future__ import annotations

import datetime as dt
import io
import json
import pathlib
import re
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

from .constants import NBA_30, clean_player_box, normalize_team_abbr
from .injuries import DEFAULT_STATUS_PLAY_PROB, _norm_report_name
from .match_model import (
    DEFAULT_HONEST_T60_MIN_SEASON,
    DEFAULT_SPREAD_CAL_SCALE,
    DEFAULT_TOTAL_CAL_SCALE,
    NBAMatchModel,
    build_nba_match_features,
    fit_nba_match_model,
    generate_oof_match_predictions,
    predict_spread_prob,
    predict_total_prob,
)
from .player_props import (
    NBA_PROPS,
    NBAPropConfig,
    NBAPropModels,
    build_causal_nba_player_features,
    fit_nba_player_prop_models,
    predict_over_prob,
)
from .ratings import build_causal_player_impact_and_roster, build_causal_team_ratings

ESPN_NBA_INJURIES_URL = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/injuries"
ESPN_NBA_SCOREBOARD_URL = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard"
ESPN_NBA_SUMMARY_URL = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/summary"
NBA_INJURY_PDF_BASE = "https://ak-static.cms.nba.com/referee/injury/Injury-Report"

OUT_STATUSES: frozenset[str] = frozenset({"OUT", "SUSPENSION", "SUSPENDED", "DOUBTFUL", "INACTIVE"})
ET_TZ = ZoneInfo("America/New_York")

NBA_FULL_TEAM_MAP: dict[str, str] = {
    "Atlanta Hawks": "ATL", "Boston Celtics": "BOS", "Brooklyn Nets": "BKN",
    "Charlotte Hornets": "CHA", "Chicago Bulls": "CHI", "Cleveland Cavaliers": "CLE",
    "Dallas Mavericks": "DAL", "Denver Nuggets": "DEN", "Detroit Pistons": "DET",
    "Golden State Warriors": "GS", "Houston Rockets": "HOU", "Indiana Pacers": "IND",
    "LA Clippers": "LAC", "Los Angeles Clippers": "LAC", "Los Angeles Lakers": "LAL",
    "Memphis Grizzlies": "MEM", "Miami Heat": "MIA", "Milwaukee Bucks": "MIL",
    "Minnesota Timberwolves": "MIN", "New Orleans Pelicans": "NO", "New York Knicks": "NY",
    "Oklahoma City Thunder": "OKC", "Orlando Magic": "ORL", "Philadelphia 76ers": "PHI",
    "Phoenix Suns": "PHX", "Portland Trail Blazers": "POR", "Sacramento Kings": "SAC",
    "San Antonio Spurs": "SA", "Toronto Raptors": "TOR", "Utah Jazz": "UTAH",
    "Washington Wizards": "WSH",
}

NBA_ABBR_TO_FULL_NAME: dict[str, str] = {
    abbr: name for name, abbr in NBA_FULL_TEAM_MAP.items() if name != "LA Clippers"
}


def _norm_name(s: Any) -> str:
    return _norm_report_name(s)


def _extract_pdf_text(pdf_bytes: bytes) -> str:
    """Extract text from official NBA injury report PDF using PyMuPDF (fitz) or pypdf."""
    try:
        import fitz  # type: ignore
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        return "\n".join(p.get_text("text") for p in doc)
    except Exception:
        pass
    try:
        import pypdf  # type: ignore
        reader = pypdf.PdfReader(io.BytesIO(pdf_bytes))
        return "\n".join((p.extract_text() or "") for p in reader.pages)
    except Exception as exc:
        raise RuntimeError(f"No PDF parser (fitz/pypdf) available: {exc}") from exc


def parse_official_nba_injury_pdf_text(text: str, *, report_label: str = "", report_url: str = "") -> pd.DataFrame:
    """Parse raw text extracted from an official NBA Injury Report PDF into structured player statuses."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    valid_statuses = {"OUT", "DOUBTFUL", "QUESTIONABLE", "PROBABLE", "AVAILABLE"}
    rows: list[dict[str, Any]] = []

    cur_date = ""
    cur_time = ""
    cur_matchup = ""
    cur_team = ""
    i = 0
    n = len(lines)
    while i < n:
        ln = lines[i]
        if ln.startswith("Injury Report:") or ln.startswith("Page ") or ln in {
            "Game Date", "Game Time", "Matchup", "Team", "Player Name", "Current Status", "Reason", "NOT YET SUBMITTED",
        }:
            if ln.startswith("Injury Report:") and not report_label:
                report_label = ln.replace("Injury Report:", "").strip()
            i += 1
            continue
        if re.fullmatch(r"\d{2}/\d{2}/\d{4}", ln):
            cur_date = ln
            i += 1
            continue
        if re.fullmatch(r"\d{2}:\d{2}\s*\(ET\)", ln):
            cur_time = ln
            i += 1
            continue
        if re.fullmatch(r"[A-Z]{2,4}@[A-Z]{2,4}", ln):
            cur_matchup = ln
            i += 1
            continue
        if ln in NBA_FULL_TEAM_MAP:
            cur_team = NBA_FULL_TEAM_MAP[ln]
            i += 1
            continue
        # Player line is typically "Last, First" followed by a valid status token on the next line
        if cur_team and (i + 1 < n) and lines[i + 1].upper() in valid_statuses:
            pname_raw = ln
            st = lines[i + 1].upper()
            reason_parts: list[str] = []
            j = i + 2
            while j < n:
                nxt = lines[j]
                if (
                    nxt.startswith("Injury Report:")
                    or nxt.startswith("Page ")
                    or nxt in NBA_FULL_TEAM_MAP
                    or re.fullmatch(r"\d{2}/\d{2}/\d{4}", nxt)
                    or re.fullmatch(r"\d{2}:\d{2}\s*\(ET\)", nxt)
                    or re.fullmatch(r"[A-Z]{2,4}@[A-Z]{2,4}", nxt)
                    or nxt == "NOT YET SUBMITTED"
                    or (j + 1 < n and lines[j + 1].upper() in valid_statuses)
                ):
                    break
                reason_parts.append(nxt)
                j += 1
            # Convert "Last, First" -> "First Last" for readable display
            if "," in pname_raw:
                p_parts = [p.strip() for p in pname_raw.split(",", 1)]
                pname_disp = f"{p_parts[1]} {p_parts[0]}".strip()
            else:
                pname_disp = pname_raw
            rows.append({
                "report_label": report_label,
                "report_url": report_url,
                "game_date": cur_date,
                "game_time_et": cur_time,
                "matchup": cur_matchup,
                "team": cur_team,
                "athlete_id": "",
                "player_name": pname_disp,
                "pname_norm": _norm_name(pname_raw),
                "status": st,
                "p_play": float(DEFAULT_STATUS_PLAY_PROB.get(st, 0.50)),
                "is_out": st in OUT_STATUSES,
                "detail": " ".join(reason_parts).strip(),
                "source": "nba_official_pdf",
            })
            i = j
            continue
        i += 1

    cols = [
        "report_label", "report_url", "game_date", "game_time_et", "matchup",
        "team", "athlete_id", "player_name", "pname_norm", "status", "p_play", "is_out", "detail", "source",
    ]
    return pd.DataFrame(rows, columns=cols)


def fetch_official_nba_injury_pdf(
    *,
    as_of_et: dt.datetime | None = None,
    lookback_hours: int = 16,
    timeout: int = 10,
) -> tuple[pd.DataFrame, str, str]:
    """Fetch and parse the latest published Official NBA Injury Report PDF from ``ak-static.cms.nba.com``.

    Walks backward in 15-minute increments from ``as_of_et`` (default: now in America/New_York)
    checking both ``HH_MMPM`` and legacy ``HHPM`` URL conventions.
    Returns ``(df, report_label, report_url)``.
    """
    now_et = as_of_et or dt.datetime.now(ET_TZ)
    # Round down to latest 15-minute boundary
    minute_q = (now_et.minute // 15) * 15
    cursor = now_et.replace(minute=minute_q, second=0, microsecond=0)
    hdrs = {"User-Agent": "Mozilla/5.0"}

    # Check 15-min slots for the last 3 hours, then hourly slots back to lookback_hours
    slots: list[dt.datetime] = []
    for k in range(12):
        slots.append(cursor - dt.timedelta(minutes=15 * k))
    hr_cur = cursor.replace(minute=0) - dt.timedelta(hours=3)
    for k in range(max(1, lookback_hours - 2)):
        slots.append(hr_cur - dt.timedelta(hours=k))

    seen: set[str] = set()
    for t_slot in slots:
        d_str = t_slot.strftime("%Y-%m-%d")
        h12 = t_slot.strftime("%I")
        ampm = t_slot.strftime("%p")
        mm = t_slot.strftime("%M")
        cands = [f"{NBA_INJURY_PDF_BASE}_{d_str}_{h12}_{mm}{ampm}.pdf"]
        if mm == "00":
            cands.append(f"{NBA_INJURY_PDF_BASE}_{d_str}_{h12}{ampm}.pdf")
        for url in cands:
            if url in seen:
                continue
            seen.add(url)
            try:
                rh = requests.head(url, headers=hdrs, timeout=timeout)
                if rh.status_code == 200:
                    rg = requests.get(url, headers=hdrs, timeout=timeout)
                    if rg.status_code == 200 and len(rg.content) > 1000:
                        txt = _extract_pdf_text(rg.content)
                        lbl = t_slot.strftime("%Y-%m-%d %I:%M %p ET")
                        df = parse_official_nba_injury_pdf_text(txt, report_label=lbl, report_url=url)
                        if not df.empty:
                            return df, lbl, url
            except Exception:
                continue
    return parse_official_nba_injury_pdf_text(""), "", ""


def fetch_espn_nba_injuries(*, timeout: int = 20) -> pd.DataFrame:
    """Fetch current NBA injury report from ESPN's public JSON endpoint."""
    r = requests.get(
        ESPN_NBA_INJURIES_URL,
        headers={"User-Agent": "ITG-Hoopverse/7.0", "Accept": "application/json"},
        timeout=timeout,
    )
    r.raise_for_status()
    payload = r.json()
    rows: list[dict[str, Any]] = []
    for team_block in payload.get("injuries", []) or []:
        t_abbr = normalize_team_abbr(
            (team_block.get("team") or {}).get("abbreviation")
            or team_block.get("abbreviation")
            or ""
        )
        for inj in team_block.get("injuries", []) or []:
            ath = inj.get("athlete", {}) or {}
            aid = str(ath.get("id", "") or "").strip()
            name = str(ath.get("displayName", "") or "").strip()
            status = str(inj.get("status", "") or "").strip().upper()
            detail = str(inj.get("shortComment") or inj.get("longComment") or "").strip()
            if t_abbr not in NBA_30:
                t_abbr = normalize_team_abbr((ath.get("team") or {}).get("abbreviation", ""))
            st_mapped = "QUESTIONABLE" if status == "DAY-TO-DAY" else status
            rows.append({
                "team": t_abbr,
                "athlete_id": aid,
                "player_name": name,
                "pname_norm": _norm_name(name),
                "status": status,
                "p_play": float(DEFAULT_STATUS_PLAY_PROB.get(st_mapped, 0.50)),
                "is_out": status in OUT_STATUSES,
                "detail": detail,
                "source": "espn_injuries",
            })
    cols = ["team", "athlete_id", "player_name", "pname_norm", "status", "p_play", "is_out", "detail", "source"]
    return pd.DataFrame(rows, columns=cols)


NBA_DAILY_LINEUPS_URL = "https://stats.nba.com/js/data/leaders/00_daily_lineups_{date_ymd}.json"
_STARTER_POSITIONS = frozenset({"PG", "SG", "SF", "PF", "C"})


def parse_official_nba_daily_lineups(payload: dict[str, Any]) -> dict[tuple[str, str], dict[str, Any]]:
    """Parse official NBA `00_daily_lineups_{YYYYMMDD}.json` payload into confirmed starters & inactives.

    Strictly accepts ONLY `lineupStatus == "Confirmed"` (never `"Expected"`) for confirmed starting-5
    flags, and extracts all `rosterStatus == "Inactive"` players as confirmed scratches.
    """
    out: dict[tuple[str, str], dict[str, Any]] = {}
    for g in payload.get("games", []) or []:
        ht_blk = g.get("homeTeam") or {}
        at_blk = g.get("awayTeam") or {}
        ht = normalize_team_abbr(ht_blk.get("teamAbbreviation", ""))
        at = normalize_team_abbr(at_blk.get("teamAbbreviation", ""))
        if ht not in NBA_30 or at not in NBA_30:
            continue

        def _extract(blk: dict[str, Any]) -> tuple[set[str], set[str]]:
            st_s: set[str] = set()
            in_s: set[str] = set()
            for p in blk.get("players", []) or []:
                nm = _norm_name(p.get("playerName") or f"{p.get('firstName', '')} {p.get('lastName', '')}")
                if not nm:
                    continue
                rs = str(p.get("rosterStatus", "") or "").strip().lower()
                ls = str(p.get("lineupStatus", "") or "").strip().lower()
                pos = str(p.get("position", "") or "").strip().upper()
                if rs == "inactive":
                    in_s.add(nm)
                elif ls == "confirmed" and pos in _STARTER_POSITIONS:
                    st_s.add(nm)
            return st_s, in_s

        h_st, h_in = _extract(ht_blk)
        a_st, a_in = _extract(at_blk)
        out[(ht, at)] = {
            "home_starters": h_st,
            "away_starters": a_st,
            "home_inactive": h_in,
            "away_inactive": a_in,
            "lineups_confirmed": (len(h_st) == 5 and len(a_st) == 5),
        }
    return out


def fetch_official_nba_daily_lineups(
    dates_ymd: list[str],
    *,
    timeout: int = 12,
) -> dict[tuple[str, str, str], dict[str, Any]]:
    """Fetch official NBA T-30m daily starting-5 & inactive lineups for the given YYYYMMDD dates."""
    hdrs = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)",
        "Referer": "https://www.nba.com/",
        "Accept": "application/json",
    }
    by_date_match: dict[tuple[str, str, str], dict[str, Any]] = {}
    for d_str in sorted(set(dates_ymd)):
        try:
            r = requests.get(NBA_DAILY_LINEUPS_URL.format(date_ymd=d_str), headers=hdrs, timeout=timeout)
            if r.status_code != 200:
                continue
            parsed = parse_official_nba_daily_lineups(r.json())
            for (ht, at), info in parsed.items():
                by_date_match[(d_str, ht, at)] = info
        except Exception:
            continue
    return by_date_match


def fetch_live_nba_lineups(
    *,
    as_of_date: str | pd.Timestamp | None = None,
    horizon_days: int = 1,
    include_nba_pdf: bool = True,
    timeout: int = 15,
) -> dict[str, Any]:
    """Fetch live T-30m NBA tipoff times, official NBA T-30m confirmed starting-5 / inactives, ESPN summary, and official NBA injury PDF."""
    now_utc = dt.datetime.now(dt.timezone.utc)
    now_et = now_utc.astimezone(ET_TZ)
    base_d = pd.Timestamp(as_of_date).date() if as_of_date is not None else now_et.date()

    hdrs = {"User-Agent": "ITG-Hoopverse/9.1", "Accept": "application/json"}
    games_meta: dict[str, dict[str, Any]] = {}
    starters_by_gt: dict[tuple[str, str], set[str]] = {}
    inactive_by_gt: dict[tuple[str, str], set[str]] = {}
    espn_game_inj_rows: list[dict[str, Any]] = []

    date_strs = [(base_d + dt.timedelta(days=d_off)).strftime("%Y%m%d") for d_off in range(max(1, int(horizon_days) + 1))]
    # Official NBA T-30m daily lineups JSON (publishes Confirmed starting-5 & Inactive scratches ~30m before tip!)
    nba_official_lineups = fetch_official_nba_daily_lineups(date_strs, timeout=min(timeout, 12))

    for d_str in date_strs:
        try:
            rsb = requests.get(f"{ESPN_NBA_SCOREBOARD_URL}?dates={d_str}", headers=hdrs, timeout=timeout)
            if rsb.status_code != 200:
                continue
            evs = rsb.json().get("events", []) or []
        except Exception:
            continue

        for ev in evs:
            gid = str(ev.get("id", "")).strip()
            if not gid or gid in games_meta:
                continue
            comp = (ev.get("competitions") or [{}])[0]
            comps = comp.get("competitors") or []
            ht = at = ""
            for c in comps:
                ab = normalize_team_abbr((c.get("team") or {}).get("abbreviation", ""))
                if c.get("homeAway") == "home":
                    ht = ab
                elif c.get("homeAway") == "away":
                    at = ab
            if ht not in NBA_30 or at not in NBA_30:
                continue
            st_name = str(((ev.get("status") or {}).get("type") or {}).get("name", ""))
            tip_raw = str(ev.get("date", "") or "")
            min_to_tip: float | None = None
            try:
                tip_dt = dt.datetime.fromisoformat(tip_raw.replace("Z", "+00:00"))
                min_to_tip = round((tip_dt - now_utc).total_seconds() / 60.0, 1)
            except Exception:
                pass

            # Fetch per-game summary for confirmed pre-tipoff starters, active/inactive, and game injuries
            h_starters: set[str] = set()
            a_starters: set[str] = set()
            h_inact: set[str] = set()
            a_inact: set[str] = set()
            lineup_src = "none"
            nba_lu = nba_official_lineups.get((d_str, ht, at))
            if nba_lu is not None:
                h_starters |= set(nba_lu["home_starters"])
                a_starters |= set(nba_lu["away_starters"])
                h_inact |= set(nba_lu["home_inactive"])
                a_inact |= set(nba_lu["away_inactive"])
                if nba_lu["lineups_confirmed"]:
                    lineup_src = "nba_official_daily_lineups"
            try:
                rsum = requests.get(f"{ESPN_NBA_SUMMARY_URL}?event={gid}", headers=hdrs, timeout=timeout)
                if rsum.status_code == 200:
                    js = rsum.json()
                    for pblk in (js.get("boxscore") or {}).get("players", []) or []:
                        t_ab = normalize_team_abbr((pblk.get("team") or {}).get("abbreviation", ""))
                        aths = ((pblk.get("statistics") or [{}])[0]).get("athletes", []) or []
                        st_set: set[str] = set()
                        in_set: set[str] = set()
                        for a in aths:
                            ath = a.get("athlete") or {}
                            nm = _norm_name(ath.get("displayName", ""))
                            if not nm:
                                continue
                            if a.get("starter"):
                                st_set.add(nm)
                            if a.get("didNotPlay"):
                                in_set.add(nm)
                        if t_ab == ht:
                            if len(h_starters) < 5:
                                h_starters |= st_set
                            h_inact |= in_set
                        elif t_ab == at:
                            if len(a_starters) < 5:
                                a_starters |= st_set
                            a_inact |= in_set
                    for ib in js.get("injuries", []) or []:
                        t_ab = normalize_team_abbr((ib.get("team") or {}).get("abbreviation", ""))
                        for inj in ib.get("injuries", []) or []:
                            ath = inj.get("athlete") or {}
                            nm = str(ath.get("displayName", "") or "").strip()
                            aid = str(ath.get("id", "") or "").strip()
                            st = str(inj.get("status", "") or "").strip().upper()
                            st_m = "QUESTIONABLE" if st == "DAY-TO-DAY" else st
                            if t_ab in NBA_30 and nm:
                                espn_game_inj_rows.append({
                                    "team": t_ab,
                                    "athlete_id": aid,
                                    "player_name": nm,
                                    "pname_norm": _norm_name(nm),
                                    "status": st,
                                    "p_play": float(DEFAULT_STATUS_PLAY_PROB.get(st_m, 0.50)),
                                    "is_out": st in OUT_STATUSES,
                                    "detail": str(inj.get("shortComment") or inj.get("longComment") or ""),
                                    "source": "espn_summary",
                                })
            except Exception:
                pass

            if lineup_src == "none" and len(h_starters) == 5 and len(a_starters) == 5:
                lineup_src = "espn_summary"
            starters_by_gt[(gid, ht)] = h_starters
            starters_by_gt[(gid, at)] = a_starters
            inactive_by_gt[(gid, ht)] = h_inact
            inactive_by_gt[(gid, at)] = a_inact
            games_meta[gid] = {
                "game_id": gid,
                "home_team": ht,
                "away_team": at,
                "tipoff_utc": tip_raw,
                "minutes_to_tipoff": min_to_tip,
                "status_name": st_name,
                "lineups_confirmed": (len(h_starters) == 5 and len(a_starters) == 5),
                "lineup_source": lineup_src,
                "n_confirmed_starters_home": len(h_starters),
                "n_confirmed_starters_away": len(a_starters),
            }

    # Combine injuries: Official NBA 15-min PDF (highest priority) + ESPN summary + ESPN league-wide
    frames: list[pd.DataFrame] = []
    pdf_label = ""
    pdf_url = ""
    if include_nba_pdf:
        pdf_df, pdf_label, pdf_url = fetch_official_nba_injury_pdf(timeout=min(timeout, 10))
        if not pdf_df.empty:
            frames.append(pdf_df[["team", "athlete_id", "player_name", "pname_norm", "status", "p_play", "is_out", "detail", "source"]])
    if espn_game_inj_rows:
        frames.append(pd.DataFrame(espn_game_inj_rows))
    try:
        espn_all = fetch_espn_nba_injuries(timeout=timeout)
        if not espn_all.empty:
            frames.append(espn_all)
    except Exception:
        pass

    if frames:
        merged_inj = pd.concat(frames, ignore_index=True)
        # Keep highest-priority source per (team, pname_norm): nba_official_pdf > espn_summary > espn_injuries
        prio = {"nba_official_pdf": 0, "espn_summary": 1, "espn_injuries": 2}
        merged_inj["_prio"] = merged_inj["source"].map(prio).fillna(9)
        merged_inj = merged_inj.sort_values("_prio").drop_duplicates(["team", "pname_norm"], keep="first").drop(columns=["_prio"]).reset_index(drop=True)
    else:
        merged_inj = pd.DataFrame(columns=["team", "athlete_id", "player_name", "pname_norm", "status", "p_play", "is_out", "detail", "source"])

    return {
        "fetched_at_utc": now_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "nba_pdf_label": pdf_label,
        "nba_pdf_url": pdf_url,
        "games": games_meta,
        "injuries_df": merged_inj,
        "starters_by_game_team": starters_by_gt,
        "inactive_by_game_team": inactive_by_gt,
    }


def get_upcoming_nba_games(
    schedule: pd.DataFrame,
    *,
    as_of_date: str | pd.Timestamp | None = None,
    horizon_days: int = 2,
) -> pd.DataFrame:
    """Extract upcoming uncompleted NBA-30 games within [as_of_date, as_of_date + horizon_days]."""
    sc = schedule.copy()
    sc["gdate"] = pd.to_datetime(sc["game_date"], errors="coerce").dt.normalize()
    sc["home_team"] = sc["home_abbreviation"].map(normalize_team_abbr)
    sc["away_team"] = sc["away_abbreviation"].map(normalize_team_abbr)
    sc = sc[sc["home_team"].isin(NBA_30) & sc["away_team"].isin(NBA_30)].copy()

    if "status_type_completed" in sc.columns:
        comp = sc["status_type_completed"].fillna(False).astype(bool)
        sc = sc[~comp].copy()

    if as_of_date is None:
        anchor = pd.Timestamp(dt.datetime.now(ET_TZ).date()).normalize()
        if sc["gdate"].notna().any() and (sc["gdate"] >= anchor).any():
            start = anchor
        elif sc["gdate"].notna().any():
            start = sc["gdate"].min()
        else:
            start = anchor
    else:
        start = pd.Timestamp(as_of_date).normalize()

    end = start + pd.Timedelta(days=int(horizon_days))
    sub = sc[(sc["gdate"] >= start) & (sc["gdate"] <= end)].copy()
    sub["game_id"] = sub["game_id"].astype(str)
    sub = sub.drop_duplicates("game_id").sort_values(["gdate", "game_id"]).reset_index(drop=True)
    return sub


def score_upcoming_nba_slate(
    player_box: pd.DataFrame,
    team_box: pd.DataFrame,
    schedule: pd.DataFrame,
    *,
    injuries_df: pd.DataFrame | None = None,
    live_lineups: dict[str, Any] | None = None,
    as_of_date: str | pd.Timestamp | None = None,
    horizon_days: int = 2,
    mode: str = "pre_lineup",
    prop_config: NBAPropConfig | None = None,
    match_model: NBAMatchModel | None = None,
    prop_models: NBAPropModels | None = None,
    use_v7_stack: bool = False,
    honest_t60_match: bool = True,
) -> dict[str, Any]:
    """Score upcoming NBA matches and rotation player props with exact train/serve parity.

    When ``live_lineups`` (from ``fetch_live_nba_lineups()``) is supplied, injects confirmed
    T-30m starters, active/inactive statuses, official NBA injury report statuses, and exact
    ``minutes_to_tipoff`` per game. When ``use_v7_stack=True``, loads local cached xRAPM stints,
    PBP EPV, bio/age, and hustle ratings to run the full ``v7.0`` stack.
    """
    upcoming = get_upcoming_nba_games(schedule, as_of_date=as_of_date, horizon_days=horizon_days)
    if upcoming.empty:
        return {
            "generated_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "model_version": "v9.6" if use_v7_stack else "v9.6_fast",
            "mode": mode,
            "oos_proven": False,
            "n_matches": 0,
            "n_players": 0,
            "matches": [],
            "player_props": [],
        }

    eff_inj = injuries_df
    if (eff_inj is None or eff_inj.empty) and live_lineups is not None:
        eff_inj = live_lineups.get("injuries_df")

    live_games = (live_lineups or {}).get("games", {})
    starters_by_gt = (live_lineups or {}).get("starters_by_game_team", {})
    inactive_by_gt = (live_lineups or {}).get("inactive_by_game_team", {})

    # Parse injury exclusions & statuses
    out_aids: set[str] = set()
    out_team_names: set[tuple[str, str]] = set()
    inj_status_by_aid: dict[str, str] = {}
    inj_status_by_tn: dict[tuple[str, str], str] = {}
    inj_pplay_by_tn: dict[tuple[str, str], float] = {}
    if eff_inj is not None and not eff_inj.empty:
        for r in eff_inj.itertuples(index=False):
            t = normalize_team_abbr(getattr(r, "team", ""))
            aid = str(getattr(r, "athlete_id", "") or "").strip()
            nm = _norm_name(getattr(r, "player_name", ""))
            st = str(getattr(r, "status", "") or "").upper()
            is_out = bool(getattr(r, "is_out", st in OUT_STATUSES))
            pp = float(getattr(r, "p_play", 0.002 if is_out else 0.50))
            if aid:
                inj_status_by_aid[aid] = st
                if is_out:
                    out_aids.add(aid)
            if t and nm:
                inj_status_by_tn[(t, nm)] = st
                inj_pplay_by_tn[(t, nm)] = pp
                if is_out:
                    out_team_names.add((t, nm))

    pb_hist = clean_player_box(player_box, schedule=schedule)
    max_hist_date = pb_hist["gdate"].max()
    upcoming = upcoming[upcoming["gdate"] > max_hist_date].copy()
    if upcoming.empty:
        upcoming = get_upcoming_nba_games(schedule, as_of_date=as_of_date, horizon_days=horizon_days)
        hist_gids = set(pb_hist["game_id"].astype(str))
        upcoming = upcoming[~upcoming["game_id"].isin(hist_gids)].copy()

    if upcoming.empty:
        return {
            "generated_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "model_version": "v9.6" if use_v7_stack else "v9.6_fast",
            "mode": mode,
            "oos_proven": False,
            "n_matches": 0,
            "n_players": 0,
            "matches": [],
            "player_props": [],
        }

    # Filter out already-started or completed games using live ESPN scoreboard status when available
    if live_games:
        def _is_unstarted(gid_val: Any) -> bool:
            info = live_games.get(str(gid_val))
            if not info:
                return True
            st_n = str(info.get("status_name", "")).upper()
            if any(k in st_n for k in ("FINAL", "IN_PROGRESS", "HALFTIME", "END_PERIOD")):
                return False
            mtt = info.get("minutes_to_tipoff")
            if mtt is not None and float(mtt) < -5.0:
                return False
            return True

        live_unstarted = upcoming[upcoming["game_id"].map(_is_unstarted)].copy()
        if not live_unstarted.empty:
            upcoming = live_unstarted

    # Build realistic active rotation pool per team matching real-game ~9.2 active rotation players
    # (empirically validated on 2027 NBA games: last1 | avg_min10 >= 24.0 gives n_rot=9.44 vs real 9.23,
    # cutting >50% of the conservation-of-possessions denominator inflation from last3 | >=18m!).
    tm_recent_players: dict[str, pd.DataFrame] = {}
    for team, grp in pb_hist[~pb_hist["dnp"]].groupby("team"):
        g_ordered = grp.sort_values("gdate")["game_id"].drop_duplicates()
        last10_gids = set(g_ordered.tail(10))
        last1_gids = set(g_ordered.tail(1))
        sub10 = grp[grp["game_id"].isin(last10_gids)]
        avg_min10 = sub10.groupby("athlete_id")["minutes"].mean()
        played_last1 = set(sub10[sub10["game_id"].isin(last1_gids)]["athlete_id"].astype(str).unique())
        sub = sub10.sort_values("gdate").groupby("athlete_id").tail(1).copy()
        sub["in_active_rot"] = sub["athlete_id"].astype(str).isin(played_last1) | (
            sub["athlete_id"].map(avg_min10).fillna(0.0) >= 24.0
        )
        tm_recent_players[str(team)] = sub[
            ["athlete_id", "athlete_display_name", "athlete_position_abbreviation", "in_active_rot"]
        ].copy()

    first_up_date = upcoming["gdate"].min()
    upcoming_1 = upcoming[upcoming["gdate"] == first_up_date].copy()

    fut_tb_rows: list[dict[str, Any]] = []
    fut_pb_rows: list[dict[str, Any]] = []
    up_meta: dict[str, dict[str, Any]] = {}

    for r in upcoming_1.itertuples(index=False):
        gid = str(r.game_id)
        szn = int(getattr(r, "season", 2027))
        st_type = int(pd.to_numeric(getattr(r, "season_type", 2), errors="coerce") or 2)
        gdate = pd.Timestamp(r.gdate)
        ht = str(r.home_team)
        at = str(r.away_team)
        lg_info = live_games.get(gid, {})

        out_list: dict[str, list[str]] = {ht: [], at: []}
        q_list: dict[str, list[str]] = {ht: [], at: []}
        for ta, oa, ha in ((ht, at, "home"), (at, ht, "away")):
            fut_tb_rows.append({
                "game_id": gid, "season": szn, "season_type": st_type, "game_date": gdate,
                "team_abbreviation": ta, "opponent_team_abbreviation": oa, "team_home_away": ha,
                "team_score": 0.0, "opponent_team_score": 0.0,
                "field_goals_made": 0.0, "field_goals_attempted": 88.0,
                "three_point_field_goals_made": 0.0, "three_point_field_goals_attempted": 35.0,
                "free_throws_made": 0.0, "free_throws_attempted": 22.0,
                "offensive_rebounds": 10.0, "defensive_rebounds": 33.0, "total_rebounds": 43.0,
                "turnovers": 13.0, "total_turnovers": 14.0,
            })
            roster_df = tm_recent_players.get(ta)
            if roster_df is None:
                continue
            conf_st = starters_by_gt.get((gid, ta), set())
            conf_in = inactive_by_gt.get((gid, ta), set())
            for pr in roster_df.itertuples(index=False):
                aid = str(pr.athlete_id)
                pname = str(pr.athlete_display_name)
                pnorm = _norm_name(pname)
                pos = str(pr.athlete_position_abbreviation)
                is_out = (aid in out_aids) or ((ta, pnorm) in out_team_names) or (pnorm in conf_in)
                is_st = (pnorm in conf_st) and (not is_out)
                in_rot = bool(getattr(pr, "in_active_rot", True)) or is_st
                is_dnp_row = is_out or (not in_rot)
                st_str = inj_status_by_aid.get(aid) or inj_status_by_tn.get((ta, pnorm), "ACTIVE")
                if is_out:
                    out_list[ta].append(pname)
                elif st_str in ("QUESTIONABLE", "DAY-TO-DAY"):
                    q_list[ta].append(pname)
                fut_pb_rows.append({
                    "game_id": gid, "season": szn, "season_type": st_type, "game_date": gdate,
                    "athlete_id": aid, "athlete_display_name": pname,
                    "athlete_position_abbreviation": pos,
                    "team_abbreviation": ta, "opponent_team_abbreviation": oa, "home_away": ha,
                    "starter": is_st, "did_not_play": is_dnp_row,
                    "reason": "INJURY_REPORT" if is_out else ("COACHES_DECISION" if not in_rot else ""),
                    "minutes": 0.0 if is_dnp_row else 20.0,
                    "points": 0.0, "rebounds": 0.0, "offensive_rebounds": 0.0, "defensive_rebounds": 0.0,
                    "assists": 0.0, "steals": 0.0, "blocks": 0.0, "turnovers": 0.0, "fouls": 0.0,
                    "plus_minus": 0.0, "field_goals_made": 0.0, "field_goals_attempted": 0.0,
                    "three_point_field_goals_made": 0.0, "three_point_field_goals_attempted": 0.0,
                    "free_throws_made": 0.0, "free_throws_attempted": 0.0,
                })

        up_meta[gid] = {
            "game_id": gid,
            "game_date": str(gdate.date()),
            "game_date_time": str(lg_info.get("tipoff_utc") or getattr(r, "game_date_time", "") or ""),
            "minutes_to_tipoff": lg_info.get("minutes_to_tipoff"),
            "lineups_confirmed": bool(lg_info.get("lineups_confirmed", False)),
            "n_confirmed_starters_home": int(lg_info.get("n_confirmed_starters_home", 0)),
            "n_confirmed_starters_away": int(lg_info.get("n_confirmed_starters_away", 0)),
            "home_team": ht,
            "away_team": at,
            "neutral_site": bool(getattr(r, "neutral_site", False)),
            "venue_city": str(getattr(r, "venue_address_city", "") or ""),
            "home_out_players": out_list[ht],
            "away_out_players": out_list[at],
            "home_questionable_players": q_list[ht],
            "away_questionable_players": q_list[at],
        }

    up_gids_1 = set(up_meta.keys())
    # Keep modern 2015+ window when running full v7 stack for fast live scoring
    pb_base = player_box[player_box["season"] >= 2015] if use_v7_stack else player_box
    tb_base = team_box[team_box["season"] >= 2015] if use_v7_stack else team_box
    sc_base = schedule[schedule["season"] >= 2015] if (use_v7_stack and not schedule.empty) else schedule

    tb_aug_1 = pd.concat([tb_base, pd.DataFrame(fut_tb_rows)], ignore_index=True)
    pb_aug_1 = pd.concat([pb_base, pd.DataFrame(fut_pb_rows)], ignore_index=True)

    tr_all = build_causal_team_ratings(tb_aug_1, schedule=sc_base)
    p_imp_all, rost_all = build_causal_player_impact_and_roster(pb_aug_1, schedule=sc_base)

    # Optional full v9.0 stack (luck-adjusted xRAPM + PBP EPV + Bio + Hustle + Official Referees)
    xrapm_all = None
    c_epv_all = None
    xr_rost_all = None
    bio_df = None
    hustle_df = None
    ref_games_all = None
    live_ref_crews: dict[tuple[str, str], list[str]] = {}
    if use_v7_stack:
        from .bio_aging import build_causal_hustle_ratings, build_player_bio_table
        from .ingest import NBA_CACHE_DIR, load_league_player_core, load_nba_hustle_cache, load_nba_referees_and_coaches
        from .rapm import (
            build_causal_pbp_epv_player_ratings,
            build_causal_team_xrapm_roster,
            build_causal_xrapm_ratings,
            load_or_extract_pbp_stints,
        )
        from .referees_coaches import build_causal_referee_ratings, fetch_live_nba_referees

        core = load_league_player_core("nba")
        if not core.empty:
            bio_df = build_player_bio_table(core, league="nba")
        gh, gl = load_nba_hustle_cache()
        if not gh.empty and not gl.empty:
            hustle_df = build_causal_hustle_ratings(pb_aug_1[pb_aug_1["season"] >= 2016], gh, gl, schedule=sc_base, league="nba")
        ref_hist, _ = load_nba_referees_and_coaches()
        if not ref_hist.empty:
            ref_games_all, ref_lb = build_causal_referee_ratings(ref_hist, tb_base[tb_base["season"] >= 2016], schedule=sc_base, league="nba")
            try:
                live_r = fetch_live_nba_referees(timeout=10)
                if not live_r.empty and not ref_lb.empty:
                    ref_by_nm = {
                        str(rw.official_name).strip().lower(): (float(rw.tot_pts_oe), float(rw.fta_oe), float(rw.pf_oe), float(rw.home_whistle_oe))
                        for rw in ref_lb.itertuples(index=False)
                    }
                    up_ref_rows = []
                    for lr in live_r.itertuples(index=False):
                        live_ref_crews[(str(lr.home_team), str(lr.away_team))] = list(lr.officials)
                    for gid_u, um in up_meta.items():
                        offs = live_ref_crews.get((um["home_team"], um["away_team"]), [])
                        vals = [ref_by_nm[o.strip().lower()] for o in offs if o.strip().lower() in ref_by_nm]
                        if vals:
                            arr = np.mean(vals, axis=0)
                            up_ref_rows.append({
                                "game_id": gid_u,
                                "ref_tot_pts_oe": float(arr[0]),
                                "ref_fta_oe": float(arr[1]),
                                "ref_pf_oe": float(arr[2]),
                                "ref_home_foul_edge": float(arr[3]),
                            })
                    if up_ref_rows:
                        ref_games_all = pd.concat([ref_games_all, pd.DataFrame(up_ref_rows)], ignore_index=True)
            except Exception:
                pass
        szns_st = sorted(int(s) for s in pb_base["season"].dropna().unique())
        st_path = NBA_CACHE_DIR / f"stints_nba_{min(szns_st)}_{max(szns_st)}.parquet"
        if st_path.exists():
            stints, _ = load_or_extract_pbp_stints("nba", seasons=szns_st)
            epv_p = NBA_CACHE_DIR / f"per_game_epv_nba_2021_{max(szns_st)}.parquet"
            pg_epv = pd.read_parquet(epv_p) if epv_p.exists() else pd.DataFrame()
            if not pg_epv.empty:
                c_epv_all = build_causal_pbp_epv_player_ratings(pg_epv, pb_aug_1, sc_base, league="nba")
            xrapm_all = build_causal_xrapm_ratings(
                stints, pb_aug_1, player_impact=p_imp_all, pbp_epv_ratings=c_epv_all, schedule=sc_base, league="nba",
            )
            xr_rost_all = build_causal_team_xrapm_roster(pb_aug_1, xrapm_all, pbp_epv_df=c_epv_all, schedule=sc_base, league="nba")

    mdf_all = build_nba_match_features(
        tb_aug_1, schedule=sc_base, team_ratings=tr_all, team_roster=rost_all,
        team_xrapm=xr_rost_all, referee_games=ref_games_all,
    )
    mdf_hist = mdf_all[~mdf_all["game_id"].isin(up_gids_1)].copy()
    mdf_up = mdf_all[mdf_all["game_id"].isin(up_gids_1)].copy()

    max_hist_szn = int(mdf_hist["season"].max())
    min_fit_szn = max(2017, max_hist_szn - 9)
    used_t60_match = False
    if match_model is not None:
        mm = match_model
    else:
        mm = None
        if use_v7_stack and honest_t60_match and xrapm_all is not None:
            try:
                from .ingest import load_nba_injury_reports
                from .injuries import (
                    build_pretipoff_team_roster_strength,
                    calibrate_pretipoff_play_tables,
                    parse_pretipoff_injury_reports,
                )
                inj_raw = load_nba_injury_reports()
                if not inj_raw.empty:
                    pretip_60 = parse_pretipoff_injury_reports(inj_raw, lead_minutes=60, league="nba")
                    if not pretip_60.empty:
                        # Append live upcoming injury rows so train/serve T-60m roster strength is 100% aligned
                        live_inj_rows = [
                            {
                                "gdate": pd.Timestamp(um["game_date"]).normalize(),
                                "team_abbr": ta,
                                "pname_norm": pnorm,
                                "status_upper": inj_status_by_tn.get((ta, pnorm), "OUT"),
                                "p_play": float(inj_pplay_by_tn.get((ta, pnorm), 0.002)),
                            }
                            for um in up_meta.values()
                            for (ta, pnorm) in inj_pplay_by_tn
                            if ta in (um["home_team"], um["away_team"])
                        ]
                        pretip_aug = (
                            pd.concat([pretip_60, pd.DataFrame(live_inj_rows)], ignore_index=True)
                            if live_inj_rows
                            else pretip_60
                        )
                        pb19 = pb_aug_1[pb_aug_1["season"] >= 2019].copy()
                        tb19 = tb_aug_1[tb_aug_1["season"] >= 2019].copy()
                        sc19 = sc_base[sc_base["season"] >= 2019].copy() if not sc_base.empty else sc_base
                        play_tbls = calibrate_pretipoff_play_tables(
                            pretip_60, pb_base, schedule=sc_base, train_max_season=max_hist_szn, league="nba",
                        )
                        r_t60, xr_t60 = build_pretipoff_team_roster_strength(
                            pb19, xrapm_all, pretip_aug, player_impact=p_imp_all, schedule=sc19,
                            league="nba", play_tables=play_tbls,
                        )
                        mdf_t60 = build_nba_match_features(
                            tb19, schedule=sc19, league="nba", team_ratings=tr_all,
                            team_roster=r_t60, team_xrapm=xr_t60, referee_games=ref_games_all,
                        )
                        mdf_t60_hist = mdf_t60[~mdf_t60["game_id"].isin(up_gids_1)].copy()
                        mdf_t60_up = mdf_t60[mdf_t60["game_id"].isin(up_gids_1)].copy()
                        if len(mdf_t60_hist[mdf_t60_hist["season"] >= DEFAULT_HONEST_T60_MIN_SEASON]) >= 200 and not mdf_t60_up.empty:
                            mm = fit_nba_match_model(
                                mdf_t60_hist,
                                train_max_season=max_hist_szn,
                                train_min_season=DEFAULT_HONEST_T60_MIN_SEASON,
                            )
                            mdf_up = mdf_t60_up
                            used_t60_match = True
            except Exception:
                mm = None
        if mm is None:
            mm = fit_nba_match_model(mdf_hist, train_max_season=max_hist_szn, train_min_season=min_fit_szn)
    mp_up_df = mm.predict_full(mdf_up)
    for c in mp_up_df.columns:
        mdf_up[c] = mp_up_df[c].to_numpy()

    mp_hist_oof = generate_oof_match_predictions(mdf_hist[mdf_hist["season"] >= min_fit_szn - 1])
    mp_combined = pd.concat(
        [
            mp_hist_oof,
            mdf_up[["game_id", "season", "gdate", "home_team", "away_team", "pred_total", "pred_total_sd", "pred_margin", "pred_margin_sd", "p_home_win"]],
        ],
        ignore_index=True,
    )

    pb_prop_in = pb_aug_1[pb_aug_1["season"] >= 2018] if use_v7_stack else pb_aug_1
    sc_prop_in = sc_base[sc_base["season"] >= 2018] if (use_v7_stack and not sc_base.empty) else sc_base
    feat_all = build_causal_nba_player_features(
        pb_prop_in,
        schedule=sc_prop_in,
        config=prop_config,
        team_ratings=tr_all,
        match_preds=mp_combined,
        player_xrapm=xrapm_all,
        pbp_epv_ratings=c_epv_all,
        team_xrapm=xr_rost_all,
        bio_df=bio_df,
        hustle_df=hustle_df,
        referee_games=ref_games_all,
    )
    feat_hist = feat_all[~feat_all["game_id"].isin(up_gids_1)].copy()
    feat_up = feat_all[
        feat_all["game_id"].isin(up_gids_1)
        & (feat_all["n_prev_games"] >= 5)
        & (feat_all["min_ewma_slow"] >= 14.0)
    ].copy()

    # Route strictly PER-GAME: ONLY use the confirmed-starter head (`pm_conf`) on games where
    # live ESPN starting-5 lineups are actually confirmed (`lineups_confirmed == True`)!
    # Unconfirmed games MUST always use `pm_pre` (`mode="pre_lineup"`, starter_rate_fast/slow)
    # so healthy starters aren't treated as benched (`is_starter = 0.0`) before T-30m!
    conf_gids = {g for g, mt in up_meta.items() if mt["lineups_confirmed"]}
    use_conf_any = (mode != "pre_lineup") and bool(conf_gids)
    pm_pre = (
        prop_models
        if (prop_models is not None and prop_models.mode == "pre_lineup")
        else fit_nba_player_prop_models(feat_hist, train_max_season=max_hist_szn, train_min_season=max(2019, min_fit_szn), config=prop_config, mode="pre_lineup")
    )
    pm_conf = (
        prop_models
        if (prop_models is not None and prop_models.mode == "confirmed")
        else (
            fit_nba_player_prop_models(feat_hist, train_max_season=max_hist_szn, train_min_season=max(2019, min_fit_szn), config=prop_config, mode="confirmed")
            if use_conf_any
            else None
        )
    )

    pred_up = pm_pre.predict_frame(feat_up)
    if use_conf_any and pm_conf is not None:
        m_c = feat_up["game_id"].isin(conf_gids)
        if m_c.any():
            pred_up.loc[m_c] = pm_conf.predict_frame(feat_up.loc[m_c])

    # Strictly causal trailing 60-day multiplicative centering (v9.5, panna transfer):
    # uses ONLY strictly OOS rows from the current season predicted by a prior-season model!
    centering_scales_out: dict[str, float] = {}
    if use_v7_stack and prop_models is None and not feat_up.empty:
        from .player_props import (
            DEFAULT_CENTERED_PROPS,
            apply_prop_centering_factors,
            compute_causal_prop_centering_factors,
        )
        cur_szn_hist = feat_hist[
            (feat_hist["season"] == max_hist_szn)
            & (feat_hist["n_prev_games"] >= 5)
            & (feat_hist["min_ewma_slow"] >= 14.0)
        ]
        if len(cur_szn_hist) >= 1000 and max_hist_szn > max(2019, min_fit_szn):
            try:
                pm_lag = fit_nba_player_prop_models(
                    feat_hist,
                    train_max_season=max_hist_szn - 1,
                    train_min_season=max(2019, min_fit_szn),
                    config=prop_config,
                    mode="pre_lineup",
                )
                p_cur_oos = pm_lag.predict_frame(cur_szn_hist)
                c_factors = compute_causal_prop_centering_factors(
                    cur_szn_hist, p_cur_oos, props=DEFAULT_CENTERED_PROPS, win_days=60, k_prior=400.0,
                )
                pred_up = apply_prop_centering_factors(pred_up, c_factors, use_latest=True)
                centering_scales_out = {k: round(float(v.get("__latest__", 1.0)), 4) for k, v in c_factors.items()}
            except Exception:
                pass

    for c in pred_up.columns:
        feat_up[c] = pred_up[c].to_numpy()

    # Fit Correlated Gaussian Copula for exact Double-Double / Triple-Double probabilities (v9.0)
    feat_up["p_double_double"] = 0.0
    feat_up["p_triple_double"] = 0.0
    try:
        from .correlated_props import fit_prop_copula_model
        copula_model = fit_prop_copula_model(
            feat_hist, pm_pre, train_max_season=max_hist_szn, train_min_season=max(2019, min_fit_szn),
        )
        if not feat_up.empty:
            ms_up = copula_model.simulate_milestones(
                feat_up, feat_up["pos_bucket"].to_numpy(dtype=np.int32), n_sim=4000, seed=42,
            )
            feat_up["p_double_double"] = ms_up["p_double_double"].to_numpy()
            feat_up["p_triple_double"] = ms_up["p_triple_double"].to_numpy()
    except Exception:
        pass

    matches_out: list[dict[str, Any]] = []
    for r in mdf_up.itertuples(index=False):
        meta = up_meta[str(r.game_id)]
        matches_out.append({
            **meta,
            "home_team_name": NBA_ABBR_TO_FULL_NAME.get(meta["home_team"], meta["home_team"]),
            "away_team_name": NBA_ABBR_TO_FULL_NAME.get(meta["away_team"], meta["away_team"]),
            "referees": live_ref_crews.get((meta["home_team"], meta["away_team"]), []),
            "ref_tot_pts_oe": round(float(getattr(r, "ref_tot_pts_oe", 0.0)), 2),
            "ref_fta_oe": round(float(getattr(r, "ref_fta_oe", 0.0)), 2),
            "ref_pf_oe": round(float(getattr(r, "ref_pf_oe", 0.0)), 2),
            "pred_margin": round(float(r.pred_margin), 2),
            "pred_margin_sd": round(float(r.pred_margin_sd), 2),
            "spread_cal_scale": round(float(getattr(mm, "spread_cal_scale", DEFAULT_SPREAD_CAL_SCALE)), 4),
            "p_home_win": round(float(r.p_home_win), 4),
            "p_away_win": round(1.0 - float(r.p_home_win), 4),
            "pred_total": round(float(r.pred_total), 2),
            "pred_total_sd": round(float(r.pred_total_sd), 2),
            "total_cal_scale": round(float(getattr(mm, "total_cal_scale", DEFAULT_TOTAL_CAL_SCALE)), 4),
            "home_net_slow": round(float(r.h_net_slow), 2),
            "away_net_slow": round(float(r.a_net_slow), 2),
            "home_xrapm_net": round(float(getattr(r, "h_active_xrapm_net", 0.0)), 2),
            "away_xrapm_net": round(float(getattr(r, "a_active_xrapm_net", 0.0)), 2),
            "home_missing_impact": round(float(r.h_missing_team_impact), 2),
            "away_missing_impact": round(float(r.a_missing_team_impact), 2),
            "home_is_b2b": bool(r.h_is_b2b > 0.5),
            "away_is_b2b": bool(r.a_is_b2b > 0.5),
            "away_at_altitude": bool(r.away_at_altitude > 0.5),
            "oos_proven": False,
        })

    props_out: list[dict[str, Any]] = []
    for r in feat_up.sort_values(["game_id", "team", "pred_points"], ascending=[True, True, False]).itertuples(index=False):
        aid = str(r.athlete_id)
        ta = str(r.team)
        pname = str(r.player_name)
        pnorm = _norm_name(pname)
        istatus = inj_status_by_aid.get(aid) or inj_status_by_tn.get((ta, pnorm), "ACTIVE")
        p_play = inj_pplay_by_tn.get((ta, pnorm), float(DEFAULT_STATUS_PLAY_PROB["UNLISTED"]))
        gid_s = str(r.game_id)
        row_confirmed = use_conf_any and (pm_conf is not None) and (gid_s in conf_gids)
        pm_row = pm_conf if row_confirmed else pm_pre
        prop_cards: dict[str, Any] = {}
        for sp in NBA_PROPS:
            mu_v = float(getattr(r, f"pred_{sp}"))
            sd_v = float(getattr(r, f"pred_{sp}_sd"))
            head = pm_row.stat_heads[sp]
            c_line = max(0.5, float(np.floor(mu_v)) + 0.5)
            lines = sorted({max(0.5, c_line - 1.0), c_line, c_line + 1.0})
            prop_cards[sp] = {
                "mean": round(mu_v, 2),
                "sd": round(sd_v, 2),
                "dist": head.dist_type,
                "nb_r": round(float(head.nb_r), 2) if head.nb_r is not None else None,
                "over_probs": {
                    f"{ln:.1f}": round(predict_over_prob(mu_v, sd_v, ln, dist=head.dist_type, nb_r=head.nb_r), 4)
                    for ln in lines
                },
            }
        p_dd_val = float(getattr(r, "p_double_double", 0.0))
        p_td_val = float(getattr(r, "p_triple_double", 0.0))
        props_out.append({
            "game_id": gid_s,
            "game_date": up_meta[gid_s]["game_date"],
            "game_date_time": up_meta[gid_s].get("game_date_time", ""),
            "minutes_to_tipoff": up_meta[gid_s].get("minutes_to_tipoff"),
            "lineups_confirmed": up_meta[gid_s]["lineups_confirmed"],
            "prop_model_mode": "confirmed" if row_confirmed else "pre_lineup",
            "team": ta,
            "opponent": str(r.opponent),
            "is_home": bool(r.is_home > 0.5),
            "athlete_id": aid,
            "player_name": pname,
            "is_confirmed_starter": bool(r.is_starter > 0.5),
            "injury_status": istatus,
            "p_play": round(float(p_play), 4),
            "pred_minutes": round(float(r.pred_minutes), 2),
            "pred_minutes_sd": round(float(r.pred_minutes_sd), 2),
            "p_double_double": round(p_dd_val, 4),
            "p_triple_double": round(p_td_val, 4),
            "missing_team_min": round(float(r.missing_team_min), 1),
            "missing_same_pos_min": round(float(r.missing_same_pos_min), 1),
            "props": prop_cards,
            "oos_proven": False,
        })

    return {
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model_version": "v9.6" if use_v7_stack else "v9.6_fast",
        "match_roster_mode": "t60_honest" if used_t60_match else "t0_active",
        "prop_centering_scales": centering_scales_out,
        "nba_injury_report_label": (live_lineups or {}).get("nba_pdf_label", ""),
        "nba_injury_report_url": (live_lineups or {}).get("nba_pdf_url", ""),
        "slate_date": str(first_up_date.date()),
        "mode": mode,
        "oos_proven": False,
        "n_matches": len(matches_out),
        "n_confirmed_matches": sum(1 for m in matches_out if m["lineups_confirmed"]),
        "n_players": len(props_out),
        "matches": matches_out,
        "player_props": props_out,
    }


def append_shadow_slate_log(slate: dict[str, Any], log_path: pathlib.Path) -> pathlib.Path:
    """Append an immutable timestamped JSONL shadow-tracking record for live CLV auditing."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "generated_at_utc": slate.get("generated_at_utc"),
        "model_version": slate.get("model_version"),
        "slate_date": slate.get("slate_date"),
        "nba_injury_report_label": slate.get("nba_injury_report_label", ""),
        "n_matches": slate.get("n_matches", 0),
        "n_confirmed_matches": slate.get("n_confirmed_matches", 0),
        "n_players": slate.get("n_players", 0),
        "matches": [
            {
                "game_id": m["game_id"],
                "away_team": m["away_team"],
                "away_team_name": m.get("away_team_name", NBA_ABBR_TO_FULL_NAME.get(m["away_team"], m["away_team"])),
                "home_team": m["home_team"],
                "home_team_name": m.get("home_team_name", NBA_ABBR_TO_FULL_NAME.get(m["home_team"], m["home_team"])),
                "game_date_time": m.get("game_date_time", ""),
                "minutes_to_tipoff": m.get("minutes_to_tipoff"),
                "lineups_confirmed": m.get("lineups_confirmed", False),
                "pred_margin": m["pred_margin"],
                "pred_margin_sd": m["pred_margin_sd"],
                "p_home_win": m["p_home_win"],
                "pred_total": m["pred_total"],
                "home_out": m.get("home_out_players", []),
                "away_out": m.get("away_out_players", []),
            }
            for m in slate.get("matches", [])
        ],
        "player_points": [
            {
                "game_id": p["game_id"],
                "game_date_time": p.get("game_date_time", ""),
                "minutes_to_tipoff": p.get("minutes_to_tipoff"),
                "team": p["team"],
                "athlete_id": p["athlete_id"],
                "player_name": p["player_name"],
                "injury_status": p.get("injury_status", "ACTIVE"),
                "pred_minutes": p["pred_minutes"],
                "pred_points": p["props"]["points"]["mean"],
                "pred_points_sd": p["props"]["points"]["sd"],
                "pred_pra": p["props"]["pra"]["mean"],
            }
            for p in slate.get("player_props", [])
        ],
    }
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, separators=(",", ":")) + "\n")
    return log_path
