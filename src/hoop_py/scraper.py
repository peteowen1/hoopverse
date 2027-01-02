"""First-party incremental NBA & WNBA data scraper (zero sportsdataverse-data dependency).

Replaces overnight-lagging third-party GitHub releases with direct, schema-compatible
incremental scraping from official public endpoints:
  1. ESPN public JSON API (NBA & WNBA):
       - ``scoreboard`` -> ``{league}_schedule_{yr}.parquet`` & ``{league}_schedule_all.parquet``
       - ``summary?event={id}`` -> ``team_box_{yr}``, ``player_box_{yr}``, ``play_by_play_{yr}``
         (all 3 tables + PBP possession/shot/foul/substitution enrichment in 1 GET/game!)
       - ``sports.core.api.espn.com/.../athletes/{id}`` -> rookie/new-player bios in ``{league}_player_core_all.parquet``
  2. Official ``stats.nba.com`` via ``curl_cffi`` Chrome TLS impersonation (NBA):
       - ``leaguegamelog`` -> ``nba_team_game_logs_all.parquet``
       - ``boxscorehustlev2`` -> ``nba_game_hustle_all.parquet``
       - ``boxscorematchupsv3`` -> ``nba_game_matchups_{off,def}_2018_2027.parquet``
       - ``boxscoresummaryv3`` -> ``nba_referee_assignments_all.parquet``
  3. Official NBA 15-min Injury Report PDF (``ak-static.cms.nba.com``):
       - Archives live snapshots directly into ``nba_injury_report_all.parquet``.

Historical seasons already cached in ``C:\\dev\\local_odds_cache\\{nba,wnba}\\`` remain
frozen and untouched; this module appends & deduplicates new games atomically.
"""
from __future__ import annotations

import datetime as dt
import pathlib
import re
import time
from typing import Any, Iterable

import numpy as np
import pandas as pd
import requests

from .constants import get_league_config, normalize_team_abbr
from .ingest import LEAGUE_SPECS, NBA_CACHE_DIR, _write_parquet_atomic, get_league_cache_dir

ESPN_SITE_BASE = "https://site.api.espn.com/apis/site/v2/sports/basketball"
ESPN_CORE_BASE = "https://sports.core.api.espn.com/v2/sports/basketball"
NBA_STATS_BASE = "https://stats.nba.com/stats"
NBA_STATS_HEADERS: dict[str, str] = {
    "Referer": "https://www.nba.com/",
    "Origin": "https://www.nba.com",
    "x-nba-stats-origin": "stats",
    "x-nba-stats-token": "true",
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.9",
}
ESPN_HEADERS: dict[str, str] = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
    "Accept": "application/json",
}

_DIST_RE = re.compile(r"\b(\d{1,2})-foot\b", re.IGNORECASE)
_FT_OF_RE = re.compile(r"free throw\s+(\d+)\s+of\s+(\d+)", re.IGNORECASE)


def _split_made_att(val: Any) -> tuple[float, float]:
    s = str(val or "").strip()
    if "-" in s:
        parts = s.split("-", 1)
        try:
            return float(parts[0]), float(parts[1])
        except ValueError:
            return 0.0, 0.0
    return 0.0, 0.0


def _to_float(val: Any, default: float = 0.0) -> float:
    if val is None:
        return default
    s = str(val).strip()
    if not s or s in ("--", "nan", "None"):
        return default
    if ":" in s:
        # MM:SS format (e.g. hustle minutes)
        p = s.split(":")
        try:
            return float(p[0]) + float(p[1]) / 60.0
        except ValueError:
            return default
    try:
        return float(s)
    except ValueError:
        return default


def _parse_clock_seconds(clock_str: Any) -> float:
    s = str(clock_str or "").strip()
    if not s:
        return 0.0
    if ":" in s:
        parts = s.split(":", 1)
        try:
            return float(parts[0]) * 60.0 + float(parts[1])
        except ValueError:
            return 0.0
    try:
        return float(s)
    except ValueError:
        return 0.0


def _utc_to_et_date(iso_str: Any) -> dt.date:
    ts = pd.to_datetime(iso_str, utc=True, errors="coerce")
    if pd.isna(ts):
        return dt.date.today()
    # Subtract 6 hours so late US West Coast tipoffs (e.g. 03:30 UTC) map to the true US local game date
    return (ts - pd.Timedelta(hours=6)).date()


def _infer_shot_family(tt_low: str, txt_low: str) -> str:
    combined = f"{tt_low} {txt_low}"
    if "dunk" in combined:
        return "dunk"
    if "layup" in combined or "finger roll" in combined:
        return "layup"
    if "hook" in combined:
        return "hook"
    if "tip" in combined:
        return "tip"
    return "jump_shot"


def _infer_foul_class(tt_low: str, txt_low: str) -> str | None:
    combined = f"{tt_low} {txt_low}"
    if "foul" not in combined and "charge" not in combined and "technical" not in combined and "flagrant" not in combined:
        return None
    if "defensive 3" in combined or "defensive three" in combined:
        return "defensive_three_seconds"
    if "double technical" in combined:
        return "double_technical"
    if "technical" in combined:
        return "technical"
    if "flagrant" in combined:
        return "flagrant_2" if ("type 2" in combined or "flagrant 2" in combined) else "flagrant_1"
    if "charge" in combined:
        return "charge"
    if "offensive" in combined:
        return "offensive"
    if "shooting" in combined:
        return "shooting"
    if "loose ball" in combined:
        return "loose_ball"
    if "take" in combined:
        return "take"
    if "clear path" in combined:
        return "clear_path"
    if "away from play" in combined:
        return "away_from_play"
    return "personal"


def parse_espn_scoreboard_events(payload: dict[str, Any], *, league: str = "nba") -> pd.DataFrame:
    """Parse ESPN ``scoreboard`` JSON into schema-compatible schedule rows."""
    rows: list[dict[str, Any]] = []
    for ev in payload.get("events", []) or []:
        gid = str(ev.get("id") or "").strip()
        if not gid:
            continue
        comps = ev.get("competitions", []) or []
        if not comps:
            continue
        comp = comps[0]
        comps_tm = comp.get("competitors", []) or []
        hm = next((c for c in comps_tm if c.get("homeAway") == "home"), None)
        aw = next((c for c in comps_tm if c.get("homeAway") == "away"), None)
        if not hm or not aw:
            continue
        h_tm = hm.get("team", {}) or {}
        a_tm = aw.get("team", {}) or {}
        st = (comp.get("status") or ev.get("status") or {})
        st_type = st.get("type", {}) or {}
        szn_obj = ev.get("season", {}) or {}
        venue = comp.get("venue", {}) or {}
        addr = venue.get("address", {}) or {}
        notes = comp.get("notes", []) or []
        note_hl = str(notes[0].get("headline", "")) if notes and isinstance(notes[0], dict) else ""
        date_iso = str(comp.get("date") or ev.get("date") or "")
        gdate = _utc_to_et_date(date_iso)
        rows.append({
            "id": int(gid) if gid.isdigit() else gid,
            "game_id": int(gid) if gid.isdigit() else gid,
            "date": date_iso,
            "start_date": date_iso,
            "game_date": gdate,
            "game_date_time": pd.to_datetime(date_iso, utc=True, errors="coerce"),
            "season": int(szn_obj.get("year") or gdate.year),
            "season_type": int(szn_obj.get("type") or 2),
            "neutral_site": bool(comp.get("neutralSite", False)),
            "play_by_play_available": bool(comp.get("playByPlayAvailable", False)),
            "notes_headline": note_hl,
            "status_period": float(st.get("period") or 4.0),
            "status_type_name": str(st_type.get("name") or ""),
            "status_type_state": str(st_type.get("state") or ""),
            "status_type_completed": bool(st_type.get("completed", False)),
            "status_type_description": str(st_type.get("description") or ""),
            "home_id": int(h_tm["id"]) if str(h_tm.get("id", "")).isdigit() else np.nan,
            "home_abbreviation": str(h_tm.get("abbreviation") or ""),
            "home_display_name": str(h_tm.get("displayName") or ""),
            "home_score": _to_float(hm.get("score"), np.nan),
            "home_winner": bool(hm.get("winner", False)),
            "away_id": int(a_tm["id"]) if str(a_tm.get("id", "")).isdigit() else np.nan,
            "away_abbreviation": str(a_tm.get("abbreviation") or ""),
            "away_display_name": str(a_tm.get("displayName") or ""),
            "away_score": _to_float(aw.get("score"), np.nan),
            "away_winner": bool(aw.get("winner", False)),
            "venue_full_name": str(venue.get("fullName") or ""),
            "venue_address_city": str(addr.get("city") or ""),
            "venue_address_state": str(addr.get("state") or ""),
        })
    return pd.DataFrame(rows)


def parse_espn_game_summary(
    summary: dict[str, Any],
    *,
    league: str = "nba",
) -> dict[str, pd.DataFrame]:
    """Parse one ESPN ``summary?event={game_id}`` payload into exact swish-schema DataFrames.

    Returns ``{"team_box", "player_box", "pbp", "officials"}``. Pure function (no I/O).
    """
    lcfg = get_league_config(league)
    per_sec_reg = float(lcfg["period_sec"])
    reg_sec = float(lcfg["reg_sec"])
    ot_sec = float(lcfg["ot_sec"])

    header = summary.get("header", {}) or {}
    comps = header.get("competitions", []) or []
    if not comps:
        return {"team_box": pd.DataFrame(), "player_box": pd.DataFrame(), "pbp": pd.DataFrame(), "officials": pd.DataFrame()}
    comp = comps[0]
    gid_str = str(header.get("id") or comp.get("id") or "").strip()
    gid_int: Any = int(gid_str) if gid_str.isdigit() else gid_str
    szn_obj = header.get("season", {}) or {}
    date_iso = str(comp.get("date") or "")
    gdate = _utc_to_et_date(date_iso)
    gdt_ts = pd.to_datetime(date_iso, utc=True, errors="coerce")
    season = int(szn_obj.get("year") or gdate.year)
    season_type = int(szn_obj.get("type") or 2)

    competitors = comp.get("competitors", []) or []
    hm = next((c for c in competitors if c.get("homeAway") == "home"), None)
    aw = next((c for c in competitors if c.get("homeAway") == "away"), None)
    if not hm or not aw:
        return {"team_box": pd.DataFrame(), "player_box": pd.DataFrame(), "pbp": pd.DataFrame(), "officials": pd.DataFrame()}

    h_tm = hm.get("team", {}) or {}
    a_tm = aw.get("team", {}) or {}
    h_tid = int(h_tm["id"]) if str(h_tm.get("id", "")).isdigit() else -1
    a_tid = int(a_tm["id"]) if str(a_tm.get("id", "")).isdigit() else -2
    h_abbr = str(h_tm.get("abbreviation") or "")
    a_abbr = str(a_tm.get("abbreviation") or "")
    h_score = _to_float(hm.get("score"), 0.0)
    a_score = _to_float(aw.get("score"), 0.0)

    box = summary.get("boxscore", {}) or {}
    tid_meta = {
        h_tid: ("home", h_abbr, str(h_tm.get("displayName") or h_abbr), h_score, a_tid, a_abbr, a_score),
        a_tid: ("away", a_abbr, str(a_tm.get("displayName") or a_abbr), a_score, h_tid, h_abbr, h_score),
    }

    # --- 1. TEAM BOX ---
    tb_rows: list[dict[str, Any]] = []
    for t_entry in box.get("teams", []) or []:
        t_obj = t_entry.get("team", {}) or {}
        tid = int(t_obj["id"]) if str(t_obj.get("id", "")).isdigit() else -99
        if tid not in tid_meta:
            continue
        ha, tabbr, tdisp, tscore, otid, oabbr, oscore = tid_meta[tid]
        smap = {str(st.get("name") or ""): st.get("displayValue") for st in (t_entry.get("statistics") or [])}
        fgm, fga = _split_made_att(smap.get("fieldGoalsMade-fieldGoalsAttempted"))
        fg3m, fg3a = _split_made_att(smap.get("threePointFieldGoalsMade-threePointFieldGoalsAttempted"))
        ftm, fta = _split_made_att(smap.get("freeThrowsMade-freeThrowsAttempted"))
        oreb = _to_float(smap.get("offensiveRebounds"))
        dreb = _to_float(smap.get("defensiveRebounds"))
        treb = _to_float(smap.get("totalRebounds"), oreb + dreb)
        tov = _to_float(smap.get("turnovers"))
        tot_tov = _to_float(smap.get("totalTurnovers"), tov + _to_float(smap.get("teamTurnovers")))
        tb_rows.append({
            "game_id": gid_int,
            "season": season,
            "season_type": season_type,
            "game_date": gdate,
            "game_date_time": gdt_ts,
            "team_id": tid,
            "team_abbreviation": tabbr,
            "team_display_name": tdisp,
            "team_home_away": ha,
            "team_score": int(round(tscore)),
            "team_winner": bool(tscore > oscore),
            "opponent_team_id": otid,
            "opponent_team_abbreviation": oabbr,
            "opponent_team_score": int(round(oscore)),
            "field_goals_made": fgm,
            "field_goals_attempted": fga,
            "three_point_field_goals_made": fg3m,
            "three_point_field_goals_attempted": fg3a,
            "free_throws_made": ftm,
            "free_throws_attempted": fta,
            "offensive_rebounds": oreb,
            "defensive_rebounds": dreb,
            "total_rebounds": treb,
            "assists": _to_float(smap.get("assists")),
            "steals": _to_float(smap.get("steals")),
            "blocks": _to_float(smap.get("blocks")),
            "turnovers": tov,
            "team_turnovers": _to_float(smap.get("teamTurnovers")),
            "total_turnovers": tot_tov,
            "fouls": _to_float(smap.get("fouls")),
        })
    df_tb = pd.DataFrame(tb_rows)

    # --- 2. PLAYER BOX ---
    pb_rows: list[dict[str, Any]] = []
    aid_to_name: dict[str, str] = {}
    for p_grp in box.get("players", []) or []:
        t_obj = p_grp.get("team", {}) or {}
        tid = int(t_obj["id"]) if str(t_obj.get("id", "")).isdigit() else -99
        if tid not in tid_meta:
            continue
        ha, tabbr, tdisp, tscore, otid, oabbr, oscore = tid_meta[tid]
        stat_blocks = p_grp.get("statistics", []) or []
        if not stat_blocks:
            continue
        blk = stat_blocks[0]
        names = [str(x).upper() for x in (blk.get("names") or blk.get("labels") or [])]
        for a_rec in blk.get("athletes", []) or []:
            ath = a_rec.get("athlete", {}) or {}
            aid_s = str(ath.get("id") or "").strip()
            if not aid_s:
                continue
            pname = str(ath.get("displayName") or ath.get("shortName") or "")
            aid_to_name[aid_s] = pname
            pos_abbr = str((ath.get("position") or {}).get("abbreviation") or "")
            dnp = bool(a_rec.get("didNotPlay", False))
            starter = bool(a_rec.get("starter", False))
            reason = str(a_rec.get("reason") or "") if dnp else ""
            vals = a_rec.get("stats", []) or []
            sdict = {names[i]: vals[i] for i in range(min(len(names), len(vals)))}
            mins = 0.0 if dnp else _to_float(sdict.get("MIN"))
            fgm, fga = (0.0, 0.0) if dnp else _split_made_att(sdict.get("FG"))
            fg3m, fg3a = (0.0, 0.0) if dnp else _split_made_att(sdict.get("3PT"))
            ftm, fta = (0.0, 0.0) if dnp else _split_made_att(sdict.get("FT"))
            pb_rows.append({
                "game_id": gid_int,
                "season": season,
                "season_type": season_type,
                "game_date": gdate,
                "game_date_time": gdt_ts,
                "athlete_id": int(aid_s) if aid_s.isdigit() else aid_s,
                "athlete_display_name": pname,
                "athlete_position_abbreviation": pos_abbr,
                "team_id": tid,
                "team_abbreviation": tabbr,
                "team_display_name": tdisp,
                "home_away": ha,
                "opponent_team_id": otid,
                "opponent_team_abbreviation": oabbr,
                "starter": starter,
                "did_not_play": dnp,
                "reason": reason,
                "minutes": mins,
                "field_goals_made": fgm,
                "field_goals_attempted": fga,
                "three_point_field_goals_made": fg3m,
                "three_point_field_goals_attempted": fg3a,
                "free_throws_made": ftm,
                "free_throws_attempted": fta,
                "offensive_rebounds": 0.0 if dnp else _to_float(sdict.get("OREB")),
                "defensive_rebounds": 0.0 if dnp else _to_float(sdict.get("DREB")),
                "rebounds": 0.0 if dnp else _to_float(sdict.get("REB")),
                "assists": 0.0 if dnp else _to_float(sdict.get("AST")),
                "steals": 0.0 if dnp else _to_float(sdict.get("STL")),
                "blocks": 0.0 if dnp else _to_float(sdict.get("BLK")),
                "turnovers": 0.0 if dnp else _to_float(sdict.get("TO")),
                "fouls": 0.0 if dnp else _to_float(sdict.get("PF")),
                "plus_minus": 0.0 if dnp else _to_float(sdict.get("+/-")),
                "points": 0.0 if dnp else _to_float(sdict.get("PTS")),
                "team_score": int(round(tscore)),
                "opponent_team_score": int(round(oscore)),
                "team_winner": bool(tscore > oscore),
            })
    df_pb = pd.DataFrame(pb_rows)

    # --- 3. PLAY-BY-PLAY (Enriched to exact PBP_REQUIRED_COLS + rapm substitution cols) ---
    plays = summary.get("plays", []) or []
    pbp_rows: list[dict[str, Any]] = []
    poss_num = 1
    chance_num = 1
    poss_start_type = "period_start"
    poss_start_qsec = per_sec_reg
    poss_off_tid: int | None = None
    prev_period = 1
    prev_event = "period_start"
    prev_event_qsec = per_sec_reg
    prev_was_timeout = False
    is_second_chance_poss = False
    team_fouls_q: dict[tuple[int, int], int] = {}

    for idx, pl in enumerate(plays):
        per_obj = pl.get("period", {}) or {}
        period = int(per_obj.get("number") or 1)
        q_sec = _parse_clock_seconds((pl.get("clock") or {}).get("displayValue"))
        if period <= 4:
            g_sec = float((4 - period) * per_sec_reg + q_sec)
        else:
            g_sec = float(q_sec)

        if period != prev_period:
            poss_num += 1
            chance_num = 1
            poss_start_type = "period_start"
            poss_start_qsec = per_sec_reg if period <= 4 else ot_sec
            poss_off_tid = None
            is_second_chance_poss = False
            prev_was_timeout = False
            prev_event = "period_start"
            prev_period = period

        tt_raw = str((pl.get("type") or {}).get("text") or "")
        tt_id = str((pl.get("type") or {}).get("id") or "")
        txt_raw = str(pl.get("text") or "")
        tt_low = tt_raw.lower()
        txt_low = txt_raw.lower()

        tm_obj = pl.get("team", {}) or {}
        tm_id = int(tm_obj["id"]) if str(tm_obj.get("id", "")).isdigit() else np.nan
        opp_tid = (a_tid if tm_id == h_tid else (h_tid if tm_id == a_tid else np.nan))

        parts = pl.get("participants", []) or []
        p_ids: list[float] = []
        p_names: list[str] = []
        for p in parts[:3]:
            aid_p = str((p.get("athlete") or {}).get("id") or "").strip()
            if aid_p.isdigit():
                p_ids.append(float(int(aid_p)))
                p_names.append(aid_to_name.get(aid_p, ""))
            else:
                p_ids.append(np.nan)
                p_names.append("")
        while len(p_ids) < 3:
            p_ids.append(np.nan)
            p_names.append("")

        scoring = bool(pl.get("scoringPlay", False))
        shooting = bool(pl.get("shootingPlay", False))
        sc_val = int(pl.get("scoreValue") or 0)
        pts_att = int(pl.get("pointsAttempted") or 0)
        is_ft = ("free throw" in tt_low) or ("free throw" in txt_low)
        is_fg = bool(shooting and (not is_ft))
        if is_fg and pts_att <= 0:
            pts_att = 3 if ("three point" in txt_low or "3-pt" in txt_low or "3pt" in txt_low) else 2
        if is_ft and pts_att <= 0:
            pts_att = 1
        is_made = bool(is_fg and scoring)
        is_miss = bool(is_fg and (not scoring))
        is_reb = ("rebound" in tt_low) or ("rebound" in txt_low)
        is_oreb = bool(is_reb and ("offensive" in tt_low or "offensive" in txt_low))
        is_tov = ("turnover" in tt_low) or ("turnover" in txt_low) or ("traveling" in tt_low) or ("shot clock" in tt_low)
        is_steal = ("steal" in txt_low) or ("steal" in tt_low)
        is_live_tov = bool(is_tov and (is_steal or "bad pass" in tt_low or "lost ball" in tt_low))
        is_blk = ("blocks" in txt_low) or ("block" in tt_low)
        is_foul = bool((not is_tov) and (not is_ft) and (("foul" in tt_low) or ("foul" in txt_low) or ("technical" in tt_low)))
        fclass = _infer_foul_class(tt_low, txt_low) if is_foul else None
        is_shoot_foul = bool(is_foul and fclass == "shooting")
        is_off_foul = bool(is_foul and fclass in ("offensive", "charge"))
        is_sub = ("substitution" in tt_low) or ("enters the game for" in txt_low)
        is_timeout = "timeout" in tt_low or "timeout" in txt_low
        is_jump = "jumpball" in tt_low or "jump ball" in tt_low

        # Determine offense_team_id
        if is_fg or is_ft or is_tov or is_oreb or is_off_foul:
            off_tid = tm_id
        elif is_reb and (not is_oreb):
            off_tid = opp_tid
        elif is_foul and (not is_off_foul) and fclass not in ("technical", "double_technical"):
            off_tid = opp_tid
        else:
            off_tid = poss_off_tid if poss_off_tid is not None else tm_id

        # Track possession transitions cleanly
        if pd.notna(off_tid) and poss_off_tid is not None and int(off_tid) != int(poss_off_tid) and (not is_sub) and (not is_timeout):
            poss_num += 1
            chance_num = 1
            is_second_chance_poss = False
            poss_start_qsec = q_sec
            if prev_event == "def_reb":
                poss_start_type = "after_def_rebound"
            elif prev_event == "made_fg":
                poss_start_type = "after_made_fg"
            elif prev_event == "live_tov":
                poss_start_type = "after_live_ball_turnover"
            elif prev_event == "made_ft":
                poss_start_type = "after_made_ft"
            elif prev_event == "dead_tov":
                poss_start_type = "after_dead_ball_turnover"
            elif prev_event == "jump":
                poss_start_type = "after_jump_ball"
            else:
                poss_start_type = "after_other_dead_ball"
            poss_off_tid = int(off_tid)
        elif poss_off_tid is None and pd.notna(off_tid) and (not is_sub) and (not is_timeout):
            poss_off_tid = int(off_tid)

        if is_oreb:
            chance_num += 1
            is_second_chance_poss = True

        sec_into_poss = float(max(0.0, poss_start_qsec - q_sec))

        # Shot coordinates & descriptors
        coord = pl.get("coordinate") or {}
        cx = _to_float(coord.get("x"), np.nan)
        cy = _to_float(coord.get("y"), np.nan)
        if pd.notna(cx) and (cx < -500 or cx > 500):
            cx = np.nan
        if pd.notna(cy) and (cy < -500 or cy > 500):
            cy = np.nan
        m_dist = _DIST_RE.search(txt_raw)
        if m_dist:
            sdist = float(m_dist.group(1))
        elif is_fg and pd.notna(cx) and pd.notna(cy):
            sdist = float(min(94.0, np.hypot(cx - 25.0, cy)))
        else:
            sdist = np.nan

        ft_num, ft_att = np.nan, np.nan
        if is_ft:
            m_ft = _FT_OF_RE.search(txt_raw)
            if m_ft:
                ft_num, ft_att = float(m_ft.group(1)), float(m_ft.group(2))
            else:
                ft_num, ft_att = 1.0, 1.0

        # Participant role mapping
        shooter_id = p_ids[0] if (is_fg or is_ft) else np.nan
        shooter_nm = p_names[0] if (is_fg or is_ft) else ""
        is_assisted = bool(is_made and ("assist" in txt_low) and pd.notna(p_ids[1]))
        assist_id = p_ids[1] if is_assisted else np.nan
        assist_nm = p_names[1] if is_assisted else ""
        block_id = p_ids[1] if (is_miss and is_blk and pd.notna(p_ids[1])) else np.nan
        block_nm = p_names[1] if pd.notna(block_id) else ""
        tov_id = p_ids[0] if is_tov else np.nan
        tov_nm = p_names[0] if is_tov else ""
        steal_id = p_ids[1] if (is_tov and is_steal and pd.notna(p_ids[1])) else np.nan
        steal_nm = p_names[1] if pd.notna(steal_id) else ""
        foul_id = p_ids[0] if is_foul else np.nan
        foul_nm = p_names[0] if is_foul else ""
        reb_id = p_ids[0] if is_reb else np.nan
        reb_nm = p_names[0] if is_reb else ""
        sub_in_id = p_ids[0] if is_sub else np.nan
        sub_out_id = p_ids[1] if is_sub else np.nan
        jb_win_id = p_ids[0] if is_jump else np.nan
        jb_lose_id = p_ids[1] if is_jump else np.nan

        # Team fouls counter (for legacy column parity; pbp.py reconstructs strictly pre-event anyway)
        tf_cur = np.nan
        in_pen = False
        if is_foul and pd.notna(tm_id) and fclass not in ("offensive", "charge", "technical", "double_technical", "defensive_three_seconds"):
            fk = (period, int(tm_id))
            team_fouls_q[fk] = team_fouls_q.get(fk, 0) + 1
            tf_cur = float(team_fouls_q[fk])
            in_pen = bool(tf_cur >= (5 if period <= 4 else 4))

        hs_v = int(pl.get("homeScore") or 0)
        as_v = int(pl.get("awayScore") or 0)
        is_trans = bool(is_fg and poss_start_type in ("after_def_rebound", "after_live_ball_turnover") and sec_into_poss <= 7.0)
        is_putback = bool(is_fg and is_second_chance_poss and (prev_event == "oreb") and (prev_event_qsec - q_sec <= 3.0))
        is_heave = bool(is_fg and q_sec <= 3.0 and (pd.notna(sdist) and sdist >= 35.0))
        is_clutch = bool(period >= 4 and g_sec <= 300.0 and abs(hs_v - as_v) <= 5)
        is_garb = bool(period == 4 and g_sec <= 300.0 and abs(hs_v - as_v) >= 20)

        pbp_rows.append({
            "game_id": gid_int,
            "season": season,
            "season_type": season_type,
            "game_date": gdate,
            "order_index": idx,
            "sequence_number": str(pl.get("sequenceNumber") or idx),
            "period": period,
            "period_number": period,
            "start_quarter_seconds_remaining": q_sec,
            "start_game_seconds_remaining": g_sec,
            "home_team_id": h_tid,
            "away_team_id": a_tid,
            "home_team_abbrev": h_abbr,
            "away_team_abbrev": a_abbr,
            "team_id": tm_id,
            "offense_team_id": off_tid,
            "home_score": hs_v,
            "away_score": as_v,
            "scoring_play": scoring,
            "score_value": sc_val,
            "points_attempted": pts_att,
            "is_field_goal": is_fg,
            "is_made_shot": is_made,
            "is_missed_shot": is_miss,
            "is_free_throw": is_ft,
            "is_rebound": is_reb,
            "is_offensive_rebound": is_oreb,
            "is_turnover": is_tov,
            "is_live_ball_turnover": is_live_tov,
            "is_steal": is_steal,
            "is_block": is_blk,
            "is_foul": is_foul,
            "foul_class": fclass,
            "is_shooting_foul": is_shoot_foul,
            "is_offensive_foul": is_off_foul,
            "is_assisted": is_assisted,
            "is_blocked": bool(is_miss and is_blk),
            "is_and_one": False,
            "is_transition": is_trans,
            "is_putback": is_putback,
            "is_ato": bool(is_fg and prev_was_timeout),
            "is_second_chance_possession": is_second_chance_poss,
            "is_second_chance_play": is_second_chance_poss,
            "is_end_period_heave": is_heave,
            "is_clutch": is_clutch,
            "is_garbage_time": is_garb,
            "shot_distance": sdist,
            "shot_family": _infer_shot_family(tt_low, txt_low) if is_fg else None,
            "coordinate_x_raw": cx,
            "coordinate_y_raw": cy,
            "is_driving": bool(is_fg and "driving" in tt_low),
            "is_pullup": bool(is_fg and "pullup" in tt_low),
            "is_step_back": bool(is_fg and ("step back" in tt_low or "stepback" in tt_low)),
            "is_floater": bool(is_fg and ("floating" in tt_low or "floater" in tt_low)),
            "is_turnaround": bool(is_fg and "turnaround" in tt_low),
            "is_fadeaway": bool(is_fg and "fadeaway" in tt_low),
            "is_running": bool(is_fg and "running" in tt_low),
            "is_cutting": bool(is_fg and "cutting" in tt_low),
            "is_alley_oop": bool(is_fg and "alley oop" in tt_low),
            "is_tip": bool(is_fg and "tip" in tt_low),
            "is_bank": bool(is_fg and "bank" in tt_low),
            "is_reverse": bool(is_fg and "reverse" in tt_low),
            "is_finger_roll": bool(is_fg and "finger roll" in tt_low),
            "possession_number": float(poss_num),
            "chance_number": float(chance_num),
            "possession_start_type": poss_start_type,
            "seconds_into_possession": sec_into_poss,
            "team_fouls_period": tf_cur,
            "in_penalty": in_pen,
            "ft_number": ft_num,
            "ft_attempts": ft_att,
            "shooter_player_id": shooter_id,
            "shooter_player_name": shooter_nm,
            "assist_player_id": assist_id,
            "assist_player_name": assist_nm,
            "block_player_id": block_id,
            "block_player_name": block_nm,
            "steal_player_id": steal_id,
            "steal_player_name": steal_nm,
            "turnover_player_id": tov_id,
            "turnover_player_name": tov_nm,
            "foul_player_id": foul_id,
            "foul_player_name": foul_nm,
            "rebound_player_id": reb_id,
            "rebound_player_name": reb_nm,
            "is_substitution": is_sub,
            "sub_in_player_id": sub_in_id,
            "sub_out_player_id": sub_out_id,
            "jump_ball_winner_player_id": jb_win_id,
            "jump_ball_loser_player_id": jb_lose_id,
            "athlete_id_1": p_ids[0],
            "athlete_id_2": p_ids[1],
            "athlete_id_3": p_ids[2],
            "type_id": tt_id,
            "type_text": tt_raw,
            "text": txt_raw,
        })

        if is_timeout:
            prev_was_timeout = True
        elif is_fg or is_tov:
            prev_was_timeout = False

        if is_made:
            prev_event = "made_fg"
            prev_event_qsec = q_sec
        elif is_ft and scoring:
            prev_event = "made_ft"
            prev_event_qsec = q_sec
        elif is_oreb:
            prev_event = "oreb"
            prev_event_qsec = q_sec
        elif is_reb:
            prev_event = "def_reb"
            prev_event_qsec = q_sec
        elif is_live_tov:
            prev_event = "live_tov"
            prev_event_qsec = q_sec
        elif is_tov:
            prev_event = "dead_tov"
            prev_event_qsec = q_sec
        elif is_jump:
            prev_event = "jump"
            prev_event_qsec = q_sec

    df_pbp = pd.DataFrame(pbp_rows)

    # --- 4. OFFICIALS (ESPN gameInfo.officials fallback/direct) ---
    off_rows: list[dict[str, Any]] = []
    for c_i, o in enumerate((summary.get("gameInfo") or {}).get("officials", []) or [], 1):
        nm = str(o.get("fullName") or o.get("displayName") or "").strip()
        if not nm:
            continue
        off_rows.append({
            "season": season,
            "season_type_id": str(season_type),
            "game_id": gid_str,
            "game_date": gdate,
            "home_team_id": h_tid,
            "away_team_id": a_tid,
            "home_team_abbr": normalize_team_abbr(h_abbr, league=league),
            "away_team_abbr": normalize_team_abbr(a_abbr, league=league),
            "crew_position": c_i,
            "official_id": np.nan,
            "official_name": nm,
            "jersey_num": "",
        })
    df_off = pd.DataFrame(off_rows)
    return {"team_box": df_tb, "player_box": df_pb, "pbp": df_pbp, "officials": df_off}


def _align_new_to_old_dtypes(old_df: pd.DataFrame, new_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Harmonize overlapping column dtypes between ``old_df`` and ``new_df`` so PyArrow parquet writes never fail."""
    old_df = old_df.copy()
    new_df = new_df.copy()
    for c in new_df.columns:
        if c not in old_df.columns:
            continue
        od = old_df[c].dtype
        nd = new_df[c].dtype
        if c == "game_date":
            sample_o = old_df[c].dropna().iloc[0] if old_df[c].notna().any() else None
            if isinstance(sample_o, str) or pd.api.types.is_string_dtype(od):
                old_df[c] = pd.to_datetime(old_df[c], errors="coerce").dt.strftime("%Y-%m-%d")
                new_df[c] = pd.to_datetime(new_df[c], errors="coerce").dt.strftime("%Y-%m-%d")
            else:
                old_df[c] = pd.to_datetime(old_df[c], errors="coerce").dt.date
                new_df[c] = pd.to_datetime(new_df[c], errors="coerce").dt.date
            continue
        if isinstance(od, pd.DatetimeTZDtype):
            new_ts = pd.to_datetime(new_df[c], utc=True, errors="coerce")
            new_df[c] = new_ts.dt.tz_convert(od.tz)
            continue
        if pd.api.types.is_datetime64_any_dtype(od):
            new_ts = pd.to_datetime(new_df[c], errors="coerce")
            if isinstance(new_ts.dtype, pd.DatetimeTZDtype):
                new_ts = new_ts.dt.tz_localize(None)
            new_df[c] = new_ts
            continue
        if pd.api.types.is_bool_dtype(od):
            if not pd.api.types.is_bool_dtype(nd):
                new_df[c] = new_df[c].fillna(False).astype(bool)
            continue
        if pd.api.types.is_integer_dtype(od):
            if not pd.api.types.is_integer_dtype(nd):
                num_n = pd.to_numeric(new_df[c], errors="coerce")
                if num_n.notna().all():
                    new_df[c] = num_n.astype(od)
                else:
                    old_df[c] = old_df[c].astype(float)
                    new_df[c] = num_n.astype(float)
            continue
        if pd.api.types.is_float_dtype(od):
            if not pd.api.types.is_numeric_dtype(nd):
                new_df[c] = pd.to_numeric(new_df[c], errors="coerce").astype(float)
            continue
        if pd.api.types.is_string_dtype(od) or pd.api.types.is_object_dtype(od):
            non_null = old_df[c].dropna()
            if not non_null.empty:
                sample_v = non_null.iloc[0]
                if isinstance(sample_v, dt.date) and not isinstance(sample_v, dt.datetime):
                    old_df[c] = pd.to_datetime(old_df[c], errors="coerce").dt.date
                    new_df[c] = pd.to_datetime(new_df[c], errors="coerce").dt.date
                elif isinstance(sample_v, str):
                    old_df[c] = old_df[c].where(old_df[c].isna(), old_df[c].astype(str))
                    new_df[c] = new_df[c].where(new_df[c].isna(), new_df[c].astype(str))
            elif pd.api.types.is_string_dtype(od):
                new_df[c] = new_df[c].where(new_df[c].isna(), new_df[c].astype(str))
    return old_df, new_df


def _merge_and_write_table(
    path: pathlib.Path,
    new_df: pd.DataFrame,
    key_cols: list[str],
) -> int:
    """Append ``new_df`` onto existing parquet ``path``, deduplicating on ``key_cols`` (keep='last')."""
    if new_df is None or new_df.empty:
        return 0
    new_df = new_df.copy()
    if path.exists():
        old_df = pd.read_parquet(path)
        old_df, new_df = _align_new_to_old_dtypes(old_df, new_df)
        comb = pd.concat([old_df, new_df], ignore_index=True)
    else:
        comb = new_df
    valid_keys = [k for k in key_cols if k in comb.columns]
    if valid_keys:
        comb = comb.drop_duplicates(subset=valid_keys, keep="last").reset_index(drop=True)
    _write_parquet_atomic(comb, path)
    return int(len(new_df))


def _rebuild_merged_all(cdir: pathlib.Path, prefix: str, merged_name: str, key_cols: list[str]) -> pathlib.Path | None:
    parts = sorted(cdir.glob(f"{prefix}_[0-9][0-9][0-9][0-9].parquet"))
    if not parts:
        return None
    frames = [pd.read_parquet(p) for p in parts]
    # Align every frame against the latest season's schema to avoid mixed object/float/string Arrow errors
    ref = frames[-1]
    aligned: list[pd.DataFrame] = []
    for f in frames:
        _, f_al = _align_new_to_old_dtypes(ref, f)
        aligned.append(f_al)
    comb = pd.concat(aligned, ignore_index=True)
    valid_keys = [k for k in key_cols if k in comb.columns]
    if valid_keys:
        comb = comb.drop_duplicates(subset=valid_keys, keep="last").reset_index(drop=True)
    return _write_parquet_atomic(comb, cdir / merged_name)


def scrape_espn_new_bios(
    league: str,
    athlete_ids: Iterable[str],
    *,
    season: int,
    cache_dir: pathlib.Path | None = None,
    sleep_sec: float = 0.12,
    timeout: int = 12,
) -> int:
    """Fetch ESPN Core athlete bios (DOB, height, weight, draft) ONLY for missing athlete_ids."""
    lg = str(league).strip().lower()
    cdir = cache_dir or get_league_cache_dir(lg)
    core_p = cdir / f"{lg}_player_core_all.parquet"
    existing_ids: set[str] = set()
    if core_p.exists():
        cdf = pd.read_parquet(core_p, columns=["athlete_id"])
        existing_ids = set(cdf["athlete_id"].astype(str).str.replace(r"\.0$", "", regex=True))
    missing = [a for a in sorted({str(x).replace(".0", "").strip() for x in athlete_ids}) if a.isdigit() and a not in existing_ids]
    if not missing:
        return 0
    rows: list[dict[str, Any]] = []
    sess = requests.Session()
    sess.headers.update(ESPN_HEADERS)
    for aid in missing:
        try:
            r = sess.get(f"{ESPN_CORE_BASE}/leagues/{lg}/athletes/{aid}", timeout=timeout)
            if r.status_code != 200:
                continue
            j = r.json()
            draft = j.get("draft", {}) or {}
            pos = j.get("position", {}) or {}
            rows.append({
                "season": int(season),
                "athlete_id": int(aid),
                "first_name": str(j.get("firstName") or ""),
                "last_name": str(j.get("lastName") or ""),
                "full_name": str(j.get("fullName") or ""),
                "display_name": str(j.get("displayName") or ""),
                "short_name": str(j.get("shortName") or ""),
                "height": _to_float(j.get("height"), np.nan),
                "display_height": str(j.get("displayHeight") or ""),
                "weight": _to_float(j.get("weight"), np.nan),
                "display_weight": str(j.get("displayWeight") or ""),
                "age": _to_float(j.get("age"), np.nan),
                "date_of_birth": str(j.get("dateOfBirth") or ""),
                "position_abbreviation": str(pos.get("abbreviation") or ""),
                "draft_year": _to_float(draft.get("year"), np.nan),
                "draft_round": _to_float(draft.get("round"), np.nan),
                "draft_selection": _to_float(draft.get("selection"), np.nan),
                "active": bool(j.get("active", True)),
            })
            if sleep_sec > 0:
                time.sleep(sleep_sec)
        except Exception:
            continue
    if not rows:
        return 0
    new_df = pd.DataFrame(rows)
    _merge_and_write_table(core_p, new_df, ["athlete_id", "season"])
    return len(rows)


def scrape_espn_incremental(
    league: str = "nba",
    *,
    start_date: str | dt.date | None = None,
    end_date: str | dt.date | None = None,
    lookback_days: int = 7,
    forward_days: int = 7,
    cache_dir: pathlib.Path | None = None,
    include_pbp: bool = True,
    fetch_new_bios: bool = True,
    sleep_sec: float = 0.15,
    timeout: int = 20,
) -> dict[str, Any]:
    """Incrementally scrape schedule, team_box, player_box, play_by_play, and rookie bios directly from ESPN."""
    lg = str(league).strip().lower()
    cdir = cache_dir or get_league_cache_dir(lg)
    spec = LEAGUE_SPECS[lg]
    cdir.mkdir(parents=True, exist_ok=True)

    today_utc = dt.datetime.now(dt.timezone.utc).date()
    d_start = pd.to_datetime(start_date).date() if start_date else (today_utc - dt.timedelta(days=lookback_days))
    d_end = pd.to_datetime(end_date).date() if end_date else (today_utc + dt.timedelta(days=forward_days))

    sess = requests.Session()
    sess.headers.update(ESPN_HEADERS)

    sc_frames: list[pd.DataFrame] = []
    cur = d_start
    while cur <= d_end:
        try:
            r = sess.get(f"{ESPN_SITE_BASE}/{lg}/scoreboard", params={"dates": cur.strftime("%Y%m%d")}, timeout=timeout)
            if r.status_code == 200:
                df_d = parse_espn_scoreboard_events(r.json(), league=lg)
                if not df_d.empty:
                    sc_frames.append(df_d)
        except Exception:
            pass
        cur += dt.timedelta(days=1)
        if sleep_sec > 0:
            time.sleep(min(0.10, sleep_sec))

    if not sc_frames:
        return {"league": lg, "schedule_events": 0, "new_games_scraped": 0, "new_bios": 0}

    sc_new = pd.concat(sc_frames, ignore_index=True).drop_duplicates(subset=["game_id"], keep="last")
    # Write schedule per season + rebuild *_schedule_all.parquet
    sc_prefix = spec["tables"][2][2]
    sc_merged = spec["tables"][2][3]
    for szn, grp in sc_new.groupby("season"):
        _merge_and_write_table(cdir / f"{sc_prefix}_{int(szn)}.parquet", grp.copy(), ["game_id"])
    _rebuild_merged_all(cdir, sc_prefix, sc_merged, ["game_id"])

    # Identify completed games missing from team_box, player_box, OR play_by_play
    fin = sc_new[sc_new["status_type_completed"].astype(bool) & sc_new["season_type"].isin([2, 3, 5])].copy()
    valid_teams = get_league_config(lg)["teams"]
    fin = fin[
        fin["home_abbreviation"].map(lambda x: normalize_team_abbr(x, league=lg)).isin(valid_teams)
        & fin["away_abbreviation"].map(lambda x: normalize_team_abbr(x, league=lg)).isin(valid_teams)
    ].copy()

    scraped_games = 0
    new_aids_by_szn: dict[int, set[str]] = {}
    for szn, grp in fin.groupby("season"):
        szn_i = int(szn)
        tb_p = cdir / f"team_box_{szn_i}.parquet"
        pb_p = cdir / f"player_box_{szn_i}.parquet"
        pbp_p = cdir / f"play_by_play_{szn_i}.parquet"

        have_tb = set(pd.read_parquet(tb_p, columns=["game_id"])["game_id"].astype(str)) if tb_p.exists() else set()
        have_pb = set(pd.read_parquet(pb_p, columns=["game_id"])["game_id"].astype(str)) if pb_p.exists() else set()
        have_pbp = set(pd.read_parquet(pbp_p, columns=["game_id"])["game_id"].astype(str)) if (include_pbp and pbp_p.exists()) else set()

        need_tb_l, need_pb_l, need_pbp_l = [], [], []
        for gid_val in grp["game_id"].astype(str).unique():
            need_t = gid_val not in have_tb
            need_p = gid_val not in have_pb
            need_y = include_pbp and (gid_val not in have_pbp)
            if not (need_t or need_p or need_y):
                continue
            try:
                r = sess.get(f"{ESPN_SITE_BASE}/{lg}/summary", params={"event": gid_val}, timeout=timeout)
                if r.status_code != 200:
                    continue
                parsed = parse_espn_game_summary(r.json(), league=lg)
                if need_t and not parsed["team_box"].empty:
                    need_tb_l.append(parsed["team_box"])
                if need_p and not parsed["player_box"].empty:
                    need_pb_l.append(parsed["player_box"])
                    new_aids_by_szn.setdefault(szn_i, set()).update(parsed["player_box"]["athlete_id"].astype(str))
                if need_y and not parsed["pbp"].empty:
                    need_pbp_l.append(parsed["pbp"])
                scraped_games += 1
                if sleep_sec > 0:
                    time.sleep(sleep_sec)
            except Exception:
                continue

        if need_tb_l:
            _merge_and_write_table(tb_p, pd.concat(need_tb_l, ignore_index=True), ["game_id", "team_id"])
        if need_pb_l:
            _merge_and_write_table(pb_p, pd.concat(need_pb_l, ignore_index=True), ["game_id", "athlete_id"])
        if need_pbp_l:
            _merge_and_write_table(pbp_p, pd.concat(need_pbp_l, ignore_index=True), ["game_id", "order_index"])

    if scraped_games > 0:
        _rebuild_merged_all(cdir, "team_box", f"{lg}_team_box_all.parquet", ["game_id", "team_id"])
        _rebuild_merged_all(cdir, "player_box", f"{lg}_player_box_all.parquet", ["game_id", "athlete_id"])

    n_bios = 0
    if fetch_new_bios and new_aids_by_szn:
        for szn_i, aids in new_aids_by_szn.items():
            n_bios += scrape_espn_new_bios(lg, aids, season=szn_i, cache_dir=cdir)

    return {
        "league": lg,
        "date_range": f"{d_start}..{d_end}",
        "schedule_events": int(len(sc_new)),
        "new_games_scraped": scraped_games,
        "new_bios": n_bios,
    }


def _nba_season_str(season_end_yr: int) -> str:
    return f"{season_end_yr - 1}-{str(season_end_yr)[-2:]}"


def parse_nba_hustle_payload(payload: dict[str, Any], *, season: int, season_type_id: str = "2") -> pd.DataFrame:
    """Parse ``stats.nba.com/stats/boxscorehustlev2`` JSON into exact ``nba_game_hustle_all`` schema."""
    bh = payload.get("boxScoreHustle") or {}
    gid = str(bh.get("gameId") or "").strip()
    if not gid:
        return pd.DataFrame()
    rows: list[dict[str, Any]] = []
    for side in ("homeTeam", "awayTeam"):
        tm = bh.get(side) or {}
        tid = int(tm.get("teamId") or 0)
        tabbr = str(tm.get("teamTricode") or "")
        tcity = str(tm.get("teamCity") or "")
        for p in tm.get("players", []) or []:
            st = p.get("statistics") or {}
            rows.append({
                "game_id": gid,
                "team_id": tid,
                "team_abbreviation": tabbr,
                "team_city": tcity,
                "player_id": int(p.get("personId") or 0),
                "player_name": f"{p.get('firstName', '')} {p.get('familyName', '')}".strip(),
                "start_position": str(p.get("position") or ""),
                "comment": str(p.get("comment") or ""),
                "minutes": str(st.get("minutes") or ""),
                "pts": int(st.get("points") or 0),
                "contested_shots": float(st.get("contestedShots") or 0.0),
                "contested_shots_2_pt": float(st.get("contestedShots2pt") or 0.0),
                "contested_shots_3_pt": float(st.get("contestedShots3pt") or 0.0),
                "deflections": int(st.get("deflections") or 0),
                "charges_drawn": int(st.get("chargesDrawn") or 0),
                "screen_assists": float(st.get("screenAssists") or 0.0),
                "screen_ast_pts": float(st.get("screenAssistPoints") or 0.0),
                "off_loose_balls_recovered": float(st.get("looseBallsRecoveredOffensive") or 0.0),
                "def_loose_balls_recovered": float(st.get("looseBallsRecoveredDefensive") or 0.0),
                "loose_balls_recovered": int(st.get("looseBallsRecoveredTotal") or 0),
                "off_boxouts": float(st.get("offensiveBoxOuts") or 0.0),
                "def_boxouts": float(st.get("defensiveBoxOuts") or 0.0),
                "box_out_player_team_rebs": float(st.get("boxOutPlayerTeamRebounds") or 0.0),
                "box_out_player_rebs": float(st.get("boxOutPlayerRebounds") or 0.0),
                "box_outs": float(st.get("boxOuts") or 0.0),
                "season": int(season),
                "season_type_id": str(season_type_id),
            })
    return pd.DataFrame(rows)


def parse_nba_matchups_payload(
    payload: dict[str, Any],
    *,
    season: int,
    gdate: pd.Timestamp,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Parse ``stats.nba.com/stats/boxscorematchupsv3`` JSON into exact pre-aggregated ``off`` & ``def`` tables.

    In NBA ``boxscorematchupsv3``, the outer ``homeTeam.players`` / ``awayTeam.players`` entries are the
    **OFFENSIVE** players (``off_person_id``), and each item in their ``matchups`` array is the **DEFENSIVE**
    player (``def_person_id``) who guarded them on those possessions.
    """
    bm = payload.get("boxScoreMatchups") or {}
    gid = str(bm.get("gameId") or "").strip()
    if not gid:
        return pd.DataFrame(), pd.DataFrame()
    off_acc: dict[tuple[str, int, str], dict[str, float]] = {}
    def_acc: dict[tuple[str, int, str], dict[str, float]] = {}

    for off_side, def_side in (("homeTeam", "awayTeam"), ("awayTeam", "homeTeam")):
        o_tm = bm.get(off_side) or {}
        d_tm = bm.get(def_side) or {}
        o_tri = str(o_tm.get("teamTricode") or "")
        d_tri = str(d_tm.get("teamTricode") or "")
        for op in o_tm.get("players", []) or []:
            opid = int(op.get("personId") or 0)
            oname = f"{op.get('firstName', '')} {op.get('familyName', '')}".strip()
            for mu in op.get("matchups", []) or []:
                dpid = int(mu.get("personId") or 0)
                dname = f"{mu.get('firstName', '')} {mu.get('familyName', '')}".strip()
                st = mu.get("statistics") or {}
                poss = float(st.get("partialPossessions") or 0.0)
                if poss <= 0.0:
                    continue
                dk = (d_tri, dpid, dname)
                da = def_acc.setdefault(dk, {
                    "def_poss": 0.0, "pts_allowed": 0.0, "team_pts_allowed": 0.0,
                    "dfgm": 0.0, "dfga": 0.0, "dfg3m": 0.0, "dfg3a": 0.0,
                    "m_blocks": 0.0, "help_blocks": 0.0, "switches_on": 0.0,
                    "tov_forced": 0.0, "sfouls_comm": 0.0,
                })
                da["def_poss"] += poss
                da["pts_allowed"] += float(st.get("playerPoints") or 0.0)
                da["team_pts_allowed"] += float(st.get("teamPoints") or 0.0)
                da["dfgm"] += float(st.get("matchupFieldGoalsMade") or 0.0)
                da["dfga"] += float(st.get("matchupFieldGoalsAttempted") or 0.0)
                da["dfg3m"] += float(st.get("matchupThreePointersMade") or 0.0)
                da["dfg3a"] += float(st.get("matchupThreePointersAttempted") or 0.0)
                da["m_blocks"] += float(st.get("matchupBlocks") or 0.0)
                da["help_blocks"] += float(st.get("helpBlocks") or 0.0)
                da["switches_on"] += float(st.get("switchesOn") or 0.0)
                da["tov_forced"] += float(st.get("matchupTurnovers") or 0.0)
                da["sfouls_comm"] += float(st.get("shootingFouls") or 0.0)

                ok = (o_tri, opid, oname)
                oa = off_acc.setdefault(ok, {
                    "off_poss": 0.0, "pot_assists": 0.0, "m_assists": 0.0,
                    "m_pts": 0.0, "m_fga": 0.0, "m_tov": 0.0, "sfouls_drawn": 0.0,
                })
                oa["off_poss"] += poss
                oa["pot_assists"] += float(st.get("matchupPotentialAssists") or 0.0)
                oa["m_assists"] += float(st.get("matchupAssists") or 0.0)
                oa["m_pts"] += float(st.get("playerPoints") or 0.0)
                oa["m_fga"] += float(st.get("matchupFieldGoalsAttempted") or 0.0)
                oa["m_tov"] += float(st.get("matchupTurnovers") or 0.0)
                oa["sfouls_drawn"] += float(st.get("shootingFouls") or 0.0)

    off_rows = [
        {"game_id": gid, "season": int(season), "gdate": pd.Timestamp(gdate).normalize(), "off_team_tricode": k[0], "off_person_id": k[1], "off_name": k[2], **v}
        for k, v in off_acc.items()
    ]
    def_rows = [
        {"game_id": gid, "season": int(season), "gdate": pd.Timestamp(gdate).normalize(), "def_team_tricode": k[0], "def_person_id": k[1], "def_name": k[2], **v}
        for k, v in def_acc.items()
    ]
    return pd.DataFrame(off_rows), pd.DataFrame(def_rows)


def parse_nba_referees_summary_v3(
    payload: dict[str, Any],
    *,
    season: int,
    game_date: dt.date,
    season_type_id: str = "2",
) -> pd.DataFrame:
    """Parse ``stats.nba.com/stats/boxscoresummaryv3`` JSON into exact ``nba_referee_assignments_all`` schema."""
    bs = payload.get("boxScoreSummary") or {}
    gid = str(bs.get("gameId") or "").strip()
    if not gid:
        return pd.DataFrame()
    ht = bs.get("homeTeam") or {}
    at = bs.get("awayTeam") or {}
    rows: list[dict[str, Any]] = []
    for c_i, o in enumerate(bs.get("officials", []) or [], 1):
        nm = str(o.get("name") or f"{o.get('firstName', '')} {o.get('familyName', '')}").strip()
        if not nm:
            continue
        rows.append({
            "season": int(season),
            "season_type_id": str(season_type_id),
            "game_id": gid,
            "game_date": game_date,
            "home_team_id": int(ht.get("teamId") or 0),
            "away_team_id": int(at.get("teamId") or 0),
            "home_team_abbr": str(ht.get("teamTricode") or ""),
            "away_team_abbr": str(at.get("teamTricode") or ""),
            "crew_position": c_i,
            "official_id": int(o.get("personId") or 0),
            "official_name": nm,
            "jersey_num": str(o.get("jerseyNum") or "").strip(),
        })
    return pd.DataFrame(rows)


def scrape_nba_stats_incremental(
    season: int = 2027,
    *,
    cache_dir: pathlib.Path | None = None,
    max_games_per_run: int = 120,
    sleep_sec: float = 0.55,
    timeout: int = 18,
) -> dict[str, Any]:
    """Incrementally scrape NBA team game logs, hustle, Second Spectrum matchups, and referees directly from ``stats.nba.com``.

    Uses ``curl_cffi`` Chrome TLS impersonation to bypass Akamai JA3 tarpitting on Python urllib3.
    Fails fast after 5 consecutive HTTP failures so we never hammer rate-limited endpoints.
    """
    from curl_cffi import requests as c_req

    cdir = cache_dir or NBA_CACHE_DIR
    cdir.mkdir(parents=True, exist_ok=True)
    s = c_req.Session(impersonate="chrome")
    szn_str = _nba_season_str(season)

    # 1. Team game logs (Regular Season + Playoffs + PlayIn)
    gl_frames: list[pd.DataFrame] = []
    for st_label, st_slug, st_id in (
        ("Regular Season", "regular-season", "2"),
        ("PlayIn", "play-in", "5"),
        ("Playoffs", "playoffs", "4"),
    ):
        try:
            r = s.get(
                f"{NBA_STATS_BASE}/leaguegamelog",
                params={"Season": szn_str, "SeasonType": st_label, "PlayerOrTeam": "T", "LeagueID": "00"},
                headers=NBA_STATS_HEADERS,
                timeout=timeout,
            )
            if r.status_code == 200:
                rs = r.json()["resultSets"][0]
                if rs["rowSet"]:
                    df_t = pd.DataFrame(rs["rowSet"], columns=[c.lower() for c in rs["headers"]])
                    df_t["season"] = int(season)
                    df_t["season_type"] = st_slug
                    df_t["season_type_id"] = st_id
                    gl_frames.append(df_t)
        except Exception:
            continue

    if not gl_frames:
        return {"season": season, "game_logs": 0, "hustle_games": 0, "matchup_games": 0, "ref_games": 0}

    gl_new = pd.concat(gl_frames, ignore_index=True)
    gl_save = gl_new.drop(columns=["season_type_id"]).copy()
    gl_p = cdir / "nba_team_game_logs_all.parquet"
    _merge_and_write_table(gl_p, gl_save, ["game_id", "team_id"])

    # Unique completed games with date & season_type_id (newest first so daily capped runs prioritize recent games)
    games_meta = (
        gl_new[["game_id", "game_date", "season_type_id"]]
        .drop_duplicates("game_id")
        .sort_values("game_date", ascending=False)
        .reset_index(drop=True)
    )
    games_meta["game_id"] = games_meta["game_id"].astype(str)

    # Check existing game_ids per target parquet
    h_p = cdir / "nba_game_hustle_all.parquet"
    mo_p = cdir / "nba_game_matchups_off_2018_2027.parquet"
    md_p = cdir / "nba_game_matchups_def_2018_2027.parquet"
    ref_p = cdir / "nba_referee_assignments_all.parquet"

    have_h = set(pd.read_parquet(h_p, columns=["game_id"])["game_id"].astype(str)) if h_p.exists() else set()
    have_m = set(pd.read_parquet(md_p, columns=["game_id"])["game_id"].astype(str)) if md_p.exists() else set()
    have_r = set(pd.read_parquet(ref_p, columns=["game_id"])["game_id"].astype(str)) if ref_p.exists() else set()

    h_new_l, mo_new_l, md_new_l, r_new_l = [], [], [], []
    n_h, n_m, n_r = 0, 0, 0
    consec_err = 0
    processed = 0

    for row in games_meta.itertuples(index=False):
        gid = str(row.game_id)
        gdate_d = pd.to_datetime(row.game_date).date()
        st_id = str(row.season_type_id)
        need_h = gid not in have_h
        need_m = gid not in have_m
        need_r = gid not in have_r
        if not (need_h or need_m or need_r):
            continue
        if processed >= max_games_per_run or consec_err >= 5:
            break
        processed += 1

        if need_h:
            try:
                rh = s.get(f"{NBA_STATS_BASE}/boxscorehustlev2", params={"GameID": gid}, headers=NBA_STATS_HEADERS, timeout=timeout)
                if rh.status_code == 200:
                    df_h = parse_nba_hustle_payload(rh.json(), season=season, season_type_id=st_id)
                    if not df_h.empty:
                        h_new_l.append(df_h)
                        n_h += 1
                    consec_err = 0
                else:
                    consec_err += 1
            except Exception:
                consec_err += 1
            if sleep_sec > 0:
                time.sleep(sleep_sec)

        if need_m and consec_err < 5:
            try:
                rm = s.get(f"{NBA_STATS_BASE}/boxscorematchupsv3", params={"GameID": gid}, headers=NBA_STATS_HEADERS, timeout=timeout)
                if rm.status_code == 200:
                    df_mo, df_md = parse_nba_matchups_payload(rm.json(), season=season, gdate=pd.Timestamp(gdate_d))
                    # Require complete game tracking (>= 100 total tracked points) so half-published games retry later
                    if not df_mo.empty and not df_md.empty and float(df_mo["m_pts"].sum()) >= 100.0:
                        mo_new_l.append(df_mo)
                        md_new_l.append(df_md)
                        n_m += 1
                    consec_err = 0
                else:
                    consec_err += 1
            except Exception:
                consec_err += 1
            if sleep_sec > 0:
                time.sleep(sleep_sec)

        if need_r and consec_err < 5:
            try:
                rr = s.get(f"{NBA_STATS_BASE}/boxscoresummaryv3", params={"GameID": gid}, headers=NBA_STATS_HEADERS, timeout=timeout)
                if rr.status_code == 200:
                    df_r = parse_nba_referees_summary_v3(rr.json(), season=season, game_date=gdate_d, season_type_id=st_id)
                    if not df_r.empty:
                        r_new_l.append(df_r)
                        n_r += 1
                    consec_err = 0
                else:
                    consec_err += 1
            except Exception:
                consec_err += 1
            if sleep_sec > 0:
                time.sleep(sleep_sec)

    if h_new_l:
        _merge_and_write_table(h_p, pd.concat(h_new_l, ignore_index=True), ["game_id", "player_id"])
    if mo_new_l:
        _merge_and_write_table(mo_p, pd.concat(mo_new_l, ignore_index=True), ["game_id", "off_person_id"])
    if md_new_l:
        _merge_and_write_table(md_p, pd.concat(md_new_l, ignore_index=True), ["game_id", "def_person_id"])
    if r_new_l:
        _merge_and_write_table(ref_p, pd.concat(r_new_l, ignore_index=True), ["game_id", "official_id"])

    return {
        "season": season,
        "game_logs_rows": int(len(gl_save)),
        "games_checked": processed,
        "hustle_games": n_h,
        "matchup_games": n_m,
        "ref_games": n_r,
        "stopped_on_errors": consec_err >= 5,
    }


def archive_live_nba_injury_pdf(
    *,
    season: int = 2027,
    cache_dir: pathlib.Path | None = None,
) -> dict[str, Any]:
    """Fetch today's latest official NBA Injury Report PDF and archive rows into ``nba_injury_report_all.parquet``."""
    from .live import fetch_official_nba_injury_pdf

    cdir = cache_dir or NBA_CACHE_DIR
    inj_p = cdir / "nba_injury_report_all.parquet"
    df_live, label, _url = fetch_official_nba_injury_pdf()
    if df_live is None or df_live.empty:
        return {"archived_rows": 0, "label": str(label or "")}

    # Parse report timestamp from label e.g. '2027-01-02 07:45 AM ET'
    rep_dt = pd.to_datetime(str(label).replace(" ET", ""), errors="coerce")
    if pd.isna(rep_dt):
        rep_dt = pd.Timestamp.now().floor("min")
    today_et = (dt.datetime.now(dt.timezone.utc) - dt.timedelta(hours=5)).date()

    arch_rows = []
    for row in df_live.itertuples(index=False):
        gdate_v = pd.to_datetime(getattr(row, "game_date", None), errors="coerce")
        gdate_d = gdate_v.date() if pd.notna(gdate_v) else today_et
        mu = str(getattr(row, "matchup", "") or "").strip()
        away_ab, home_ab = (mu.split("@", 1) if "@" in mu else ("", ""))
        arch_rows.append({
            "season": int(season),
            "report_datetime": rep_dt,
            "game_date": gdate_d,
            "game_time": str(getattr(row, "game_time_et", "") or ""),
            "report_matchup": mu,
            "away_team_abbr": away_ab.strip(),
            "home_team_abbr": home_ab.strip(),
            "team": str(getattr(row, "team", "") or ""),
            "report_player_name": str(getattr(row, "player_name", "") or ""),
            "current_status": str(getattr(row, "status", "") or ""),
            "reason": str(getattr(row, "detail", "") or ""),
            "category": "",
            "previous_status": "",
            "game_id": "",
            "team_id": np.nan,
            "person_id": np.nan,
            "match_method": "direct_pdf",
        })
    new_df = pd.DataFrame(arch_rows)
    n_add = _merge_and_write_table(inj_p, new_df, ["report_datetime", "game_date", "team", "report_player_name"])
    return {"archived_rows": n_add, "label": str(label or "")}
