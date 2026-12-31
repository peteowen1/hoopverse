"""Strict Pre-Tipoff Official NBA Injury Report Parser & Zero-Lookahead Roster Aggregator.

Uses ``nba_stats_injury_report`` (2019-2027 hourly official NBA injury reports) to construct
100% strictly pre-tipoff player availability probabilities ``p_play`` using ONLY reports
published at or before ``tipoff_et - lead_minutes`` (e.g. T-60m or T-180m), eliminating
all boxscore-scratch lookahead when evaluating pre-tipoff Match & Betfair markets!
"""
from __future__ import annotations

import re
import unicodedata
from collections import defaultdict
from typing import Any

import numpy as np
import pandas as pd

from .constants import clean_player_box, get_league_config, normalize_team_abbr
from .ratings import EMPIRICAL_SPM_SPECS

DEFAULT_STATUS_PLAY_PROB: dict[str, float] = {
    "OUT": 0.0014,
    "DOUBTFUL": 0.0214,
    "QUESTIONABLE": 0.5263,
    "PROBABLE": 0.9109,
    "AVAILABLE": 0.8293,
    "UNLISTED": 0.928,  # empirically calibrated P(played | rotation >=14m not on T-60m report, <=2025)
}

# Empirically calibrated strictly <= 2025 NBA P(played | unlisted, em_tier, games_missed)
# em_tier: 0 = bench (6-16m), 1 = role (16-26m), 2 = core starter (>=26m); gm_bucket: 0..5 (5 = 5+)
DEFAULT_UNLISTED_EM_GM_PROB: dict[tuple[int, int], float] = {
    (0, 0): 0.7259, (0, 1): 0.4533, (0, 2): 0.3864, (0, 3): 0.3435, (0, 4): 0.2937, (0, 5): 0.0960,
    (1, 0): 0.9702, (1, 1): 0.6540, (1, 2): 0.4764, (1, 3): 0.4403, (1, 4): 0.3654, (1, 5): 0.1072,
    (2, 0): 0.9938, (2, 1): 0.9198, (2, 2): 0.7897, (2, 3): 0.6775, (2, 4): 0.5742, (2, 5): 0.2334,
}

# Empirically calibrated strictly <= 2025 NBA P(played | listed status, gm_bucket: 0=lastG, 1=missed1-2, 2=missed3+)
DEFAULT_LISTED_GM_PROB: dict[tuple[str, int], float] = {
    ("OUT", 0): 0.0018, ("OUT", 1): 0.0016, ("OUT", 2): 0.0012,
    ("DOUBTFUL", 0): 0.0140, ("DOUBTFUL", 1): 0.0240, ("DOUBTFUL", 2): 0.0250,
    ("QUESTIONABLE", 0): 0.5620, ("QUESTIONABLE", 1): 0.5240, ("QUESTIONABLE", 2): 0.4780,
    ("PROBABLE", 0): 0.9460, ("PROBABLE", 1): 0.8720, ("PROBABLE", 2): 0.7920,
    ("AVAILABLE", 0): 0.9340, ("AVAILABLE", 1): 0.8090, ("AVAILABLE", 2): 0.6250,
}


def _norm_report_name(s: Any) -> str:
    """Convert official NBA report 'Last, First' or 'First Last' into canonical ASCII 'first last'."""
    raw = str(s or "").strip()
    if "," in raw:
        parts = [p.strip() for p in raw.split(",", 1)]
        raw = f"{parts[1]} {parts[0]}"
    raw = raw.replace("đ", "d").replace("Đ", "D").replace("ł", "l").replace("Ł", "L").replace("ø", "o").replace("Ø", "O")
    ascii_raw = unicodedata.normalize("NFKD", raw).encode("ascii", "ignore").decode("ascii")
    txt = re.sub(r"[^a-z0-9 ]+", "", ascii_raw.lower()).strip()
    txt = re.sub(r"\b(jr|sr|ii|iii|iv|v)\b", "", txt).strip()
    return re.sub(r"\s+", " ", txt)


def _parse_tipoff_et(game_date: pd.Series, game_time: pd.Series) -> pd.Series:
    """Parse NBA injury report ``game_date`` + ``game_time`` (e.g. '07:30 (ET)') into ET datetime."""
    gd_str = pd.to_datetime(game_date, errors="coerce").dt.strftime("%Y-%m-%d")
    gt_clean = game_time.fillna("19:30").astype(str).str.replace(r"\s*\(ET\)\s*", "", regex=True).str.strip()
    # Official NBA injury report game_time uses 12h clock without AM/PM (01:00..11:30 = PM except 12:xx = noon/PM)
    hrs = pd.to_numeric(gt_clean.str.split(":").str[0], errors="coerce").fillna(7.0)
    mins = pd.to_numeric(gt_clean.str.split(":").str[1], errors="coerce").fillna(30.0)
    hrs_24 = np.where((hrs >= 1.0) & (hrs <= 11.0), hrs + 12.0, hrs)
    base_dt = pd.to_datetime(gd_str, errors="coerce")
    return base_dt + pd.to_timedelta(hrs_24, unit="h") + pd.to_timedelta(mins, unit="m")


def parse_pretipoff_injury_reports(
    injury_df: pd.DataFrame,
    *,
    lead_minutes: int = 60,
    status_prob_map: dict[str, float] | None = None,
    league: str = "nba",
) -> pd.DataFrame:
    """Extract the latest strictly pre-tipoff status per ``(gdate, team, pname_norm)``.

    Strictly enforces ``report_datetime <= tipoff_et - lead_minutes`` so zero post-tipoff
    or late-scratch leakage can enter.
    """
    pmap = status_prob_map or DEFAULT_STATUS_PLAY_PROB
    df = injury_df[injury_df["current_status"].notna() & injury_df["report_player_name"].notna()].copy()
    df["gdate"] = pd.to_datetime(df["game_date"], errors="coerce").dt.normalize()
    df["report_dt"] = pd.to_datetime(df["report_datetime"], errors="coerce")
    df["tipoff_et"] = _parse_tipoff_et(df["game_date"], df["game_time"])
    cutoff = df["tipoff_et"] - pd.to_timedelta(int(lead_minutes), unit="m")
    df = df[df["report_dt"].notna() & df["tipoff_et"].notna() & (df["report_dt"] <= cutoff)].copy()

    # Map team full name / away & home abbr to canonical team abbr
    TEAM_FULL_MAP: dict[str, str] = {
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
    df["team_abbr"] = df["team"].map(TEAM_FULL_MAP)
    # Fallback via away/home abbr when team column uses abbr
    miss = df["team_abbr"].isna()
    if miss.any():
        df.loc[miss, "team_abbr"] = df.loc[miss, "team"].map(lambda x: normalize_team_abbr(x, league=league))
    df = df[df["team_abbr"].notna()].copy()

    df["pname_norm"] = df["report_player_name"].map(_norm_report_name)
    df["status_upper"] = df["current_status"].astype(str).str.strip().str.upper()
    df["p_play"] = df["status_upper"].map(pmap).fillna(0.50)

    # Keep strictly the latest pre-cutoff report per (gdate, team_abbr, pname_norm)
    df = df.sort_values("report_dt").groupby(["gdate", "team_abbr", "pname_norm"], as_index=False).tail(1)
    return df[["season", "gdate", "team_abbr", "pname_norm", "status_upper", "p_play", "report_dt", "tipoff_et", "reason"]].reset_index(drop=True)


def calibrate_injury_status_probs(
    pretip_df: pd.DataFrame,
    player_box: pd.DataFrame,
    *,
    train_max_season: int = 2024,
    league: str = "nba",
) -> dict[str, float]:
    """Empirically calibrate actual play rate P(played > 0 min | status) strictly <= train_max_season."""
    pb = clean_player_box(player_box, league=league)
    pb = pb[pb["season"] <= train_max_season].copy()
    pb["pname_norm"] = pb["athlete_display_name"].map(_norm_report_name)
    played_set = set(zip(pb.loc[~pb["dnp"], "gdate"], pb.loc[~pb["dnp"], "team"], pb.loc[~pb["dnp"], "pname_norm"]))

    tr = pretip_df[pretip_df["season"] <= train_max_season].copy()
    tr["did_play"] = [1.0 if (gd, tm, pn) in played_set else 0.0 for gd, tm, pn in zip(tr["gdate"], tr["team_abbr"], tr["pname_norm"])]
    cal: dict[str, float] = dict(DEFAULT_STATUS_PLAY_PROB)
    for st, grp in tr.groupby("status_upper"):
        if len(grp) >= 50:
            cal[str(st)] = round(float(grp["did_play"].mean()), 4)
    # Empirically calibrate UNLISTED rotation-player play rate (replaces guessed 0.97)
    listed_set = set(zip(tr["gdate"], tr["team_abbr"], tr["pname_norm"]))
    tm_hist: dict[str, list[set[tuple[str, str]]]] = defaultdict(list)
    min_ew: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0])
    last_tm_c: dict[str, str] = {}
    unlist_played: list[float] = []
    for gd, grp in pb.groupby("gdate", sort=True):
        for tm in grp["team"].unique():
            pool: set[tuple[str, str]] = set()
            for rs in tm_hist[tm][-6:]:
                pool |= rs
            for aid, pn in pool:
                if last_tm_c.get(aid) != tm:
                    continue
                em = min_ew[aid][0] / max(1e-6, min_ew[aid][1])
                if em >= 14.0 and (gd, tm, pn) not in listed_set:
                    unlist_played.append(1.0 if (gd, tm, pn) in played_set else 0.0)
        act_tm: dict[str, set[tuple[str, str]]] = defaultdict(set)
        for r in grp[~grp["dnp"]][["team", "athlete_id", "pname_norm", "minutes_48"]].itertuples(index=False):
            act_tm[r.team].add((r.athlete_id, r.pname_norm))
            last_tm_c[r.athlete_id] = r.team
            min_ew[r.athlete_id][0] = 0.89 * min_ew[r.athlete_id][0] + float(r.minutes_48)
            min_ew[r.athlete_id][1] = 0.89 * min_ew[r.athlete_id][1] + 1.0
        for tm, s_tm in act_tm.items():
            tm_hist[tm].append(s_tm)
    if len(unlist_played) >= 200:
        cal["UNLISTED"] = round(float(np.mean(unlist_played)), 4)
    return cal


def calibrate_pretipoff_play_tables(
    pretip_df: pd.DataFrame,
    player_box: pd.DataFrame,
    *,
    schedule: pd.DataFrame | None = None,
    train_max_season: int = 2025,
    league: str = "nba",
) -> dict[str, dict[Any, float]]:
    """Empirically calibrate strictly <= train_max_season play-probability tables stratified by:
      - ``unlist_tbl[(em_tier, gm_bucket)]``: unlisted players by role tier (0=6-16m, 1=16-26m, 2=>=26m)
        and consecutive team games missed (0..5, where 5 pools 5+), EB-smoothed & monotone in games missed.
      - ``listed_tbl[(status_upper, gm3)]``: listed injury statuses by recent-absence tier (0=lastG, 1=1-2, 2=3+).
      - ``status_tbl[status_upper]``: overall status play rates.
    """
    pbc = clean_player_box(
        player_box[player_box["season"].between(2019, train_max_season)],
        schedule=schedule,
        league=league,
    )
    inj = pretip_df[pretip_df["season"] <= train_max_season].copy()
    inj_days = inj["gdate"].to_numpy().astype("datetime64[D]").astype(np.int64)
    inj_map = {
        (int(d), str(tm), str(pn)): str(st)
        for d, tm, pn, st in zip(inj_days, inj["team_abbr"], inj["pname_norm"], inj["status_upper"])
    }

    uniq_aids, aid_idx = np.unique(pbc["athlete_id"].to_numpy(), return_inverse=True)
    n_p = len(uniq_aids)
    aid_to_pnorm = {int(pi): _norm_report_name(nm) for pi, nm in zip(aid_idx, pbc["athlete_display_name"].to_numpy())}
    gdays = pbc["gdate"].to_numpy().astype("datetime64[D]").astype(np.int64)
    teams_str = pbc["team"].to_numpy()
    dnps = pbc["dnp"].to_numpy(dtype=bool)
    mins48 = pbc["minutes_48"].to_numpy(dtype=np.float64)
    seasons_arr = pbc["season"].to_numpy(dtype=np.int32)

    d_m = 0.5 ** (1.0 / 6.0)
    min_num = np.zeros(n_p, dtype=np.float64)
    min_den = np.zeros(n_p, dtype=np.float64)
    last_team: dict[int, str] = {}
    last_szn: dict[int, int] = {}
    last_tm_gnum: dict[int, int] = {}
    tm_gnum: dict[str, int] = defaultdict(int)
    tm_szn_roster: dict[str, set[int]] = defaultdict(set)
    prev_szn: int | None = None

    u_acc: dict[tuple[int, int], list[int]] = defaultdict(lambda: [0, 0])
    l_acc: dict[tuple[str, int], list[int]] = defaultdict(lambda: [0, 0])
    s_acc: dict[str, list[int]] = defaultdict(lambda: [0, 0])

    chg = np.flatnonzero(np.concatenate(([True], gdays[1:] != gdays[:-1], [True])))
    for bi in range(len(chg) - 1):
        lo, hi = int(chg[bi]), int(chg[bi + 1])
        day_i = int(gdays[lo])
        szn_i = int(seasons_arr[lo])
        if prev_szn is not None and szn_i != prev_szn:
            tm_szn_roster.clear()
            tm_gnum.clear()
            last_tm_gnum.clear()
        prev_szn = szn_i

        played_today: dict[str, set[int]] = defaultdict(set)
        gt_teams: set[str] = set()
        for idx in range(lo, hi):
            tm = teams_str[idx]
            gt_teams.add(tm)
            if not dnps[idx]:
                played_today[tm].add(int(aid_idx[idx]))

        if szn_i >= 2020:
            for tm in gt_teams:
                gnum = tm_gnum[tm]
                for pi in tm_szn_roster[tm]:
                    if last_team.get(pi) != tm or last_szn.get(pi, -1) != szn_i:
                        continue
                    em = (min_num[pi] + 2.0 * 14.0) / (min_den[pi] + 2.0) if min_den[pi] > 0.0 else 12.0
                    if em < 6.0:
                        continue
                    gm = max(0, gnum - last_tm_gnum.get(pi, gnum))
                    gm_b = min(gm, 5)
                    em_t = 2 if em >= 26.0 else (1 if em >= 16.0 else 0)
                    did_play = 1 if pi in played_today[tm] else 0
                    st = inj_map.get((day_i, tm, aid_to_pnorm[pi]))
                    if st is None:
                        u_acc[(em_t, gm_b)][0] += did_play
                        u_acc[(em_t, gm_b)][1] += 1
                    else:
                        gb3 = 0 if gm == 0 else (1 if gm <= 2 else 2)
                        l_acc[(st, gb3)][0] += did_play
                        l_acc[(st, gb3)][1] += 1
                        s_acc[st][0] += did_play
                        s_acc[st][1] += 1

        for tm in gt_teams:
            gnum = tm_gnum[tm] + 1
            tm_gnum[tm] = gnum
            for pi in played_today[tm]:
                last_tm_gnum[pi] = gnum
        for idx in range(lo, hi):
            if dnps[idx]:
                continue
            pi = int(aid_idx[idx])
            tm = teams_str[idx]
            min_num[pi] = d_m * min_num[pi] + mins48[idx]
            min_den[pi] = d_m * min_den[pi] + 1.0
            last_team[pi] = tm
            last_szn[pi] = szn_i
            tm_szn_roster[tm].add(pi)

    unlist_tbl: dict[tuple[int, int], float] = dict(DEFAULT_UNLISTED_EM_GM_PROB)
    for em_t in (0, 1, 2):
        prev_v = 1.0
        for gm_b in range(6):
            p_c, tot = u_acc[(em_t, gm_b)]
            tot_all = sum(u_acc[(t2, gm_b)][1] for t2 in (0, 1, 2))
            if tot_all >= 20:
                p_all = sum(u_acc[(t2, gm_b)][0] for t2 in (0, 1, 2)) / float(tot_all)
                val = (p_c + 20.0 * p_all) / (tot + 20.0)
                val = min(prev_v, val)
                unlist_tbl[(em_t, gm_b)] = round(float(val), 4)
                prev_v = val
            else:
                prev_v = min(prev_v, unlist_tbl[(em_t, gm_b)])

    status_tbl: dict[str, float] = dict(DEFAULT_STATUS_PLAY_PROB)
    for st, (p_c, tot) in s_acc.items():
        if tot >= 50:
            status_tbl[st] = round(p_c / float(tot), 4)

    listed_tbl: dict[tuple[str, int], float] = dict(DEFAULT_LISTED_GM_PROB)
    for (st, gb3), (p_c, tot) in l_acc.items():
        p0 = status_tbl.get(st, 0.50)
        listed_tbl[(st, gb3)] = round((p_c + 30.0 * p0) / (tot + 30.0), 4)

    return {"unlist_tbl": unlist_tbl, "listed_tbl": listed_tbl, "status_tbl": status_tbl}


def build_pretipoff_team_roster_strength(
    player_box: pd.DataFrame,
    xrapm_df: pd.DataFrame,
    pretip_injuries: pd.DataFrame,
    *,
    player_impact: pd.DataFrame | None = None,
    schedule: pd.DataFrame | None = None,
    league: str = "nba",
    unlisted_p_play: float | None = None,
    play_tables: dict[str, dict[Any, float]] | None = None,
    top_k_rot: int = 10,
    cap_240_fill: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute 100% HONEST PRE-TIPOFF team roster impact & xRAPM using ONLY recent rotation (< gdate)
    weighted by empirically calibrated pre-tipoff ``p_play`` from ``pretip_injuries`` — ZERO boxscore-scratch
    lookahead!

    Uses exact schema & physical scale parity with ``ratings.build_causal_player_impact_and_roster``
    (1-player weighted average ``active_roster_impact``, VORP above replacement ``prior_impact`` for
    missing impact, Top-K / 240-min greedy active rotation cap, and recency-stratified play rates
    eliminating ghost bench players and false missing-star inflation on healthy unlisted starters).

    Returns ``(pretip_team_roster, pretip_team_xrapm)`` with identical schemas to
    ``ratings.build_causal_player_impact_and_roster`` and ``rapm.build_causal_team_xrapm_roster``.
    """
    lcfg = get_league_config(league)
    reg_min = float(lcfg["reg_minutes"])
    absent_cut = float(lcfg["min_absent_cut"])
    spec = EMPIRICAL_SPM_SPECS.get(str(league).lower(), EMPIRICAL_SPM_SPECS["nba"])
    prior_impact = float(spec["cold_start_prior"])

    unlist_tbl: dict[tuple[int, int], float] = (
        play_tables["unlist_tbl"] if (play_tables and "unlist_tbl" in play_tables) else DEFAULT_UNLISTED_EM_GM_PROB
    )
    listed_tbl: dict[tuple[str, int], float] = (
        play_tables["listed_tbl"] if (play_tables and "listed_tbl" in play_tables) else DEFAULT_LISTED_GM_PROB
    )
    status_tbl: dict[str, float] = (
        play_tables["status_tbl"] if (play_tables and "status_tbl" in play_tables) else DEFAULT_STATUS_PLAY_PROB
    )
    # Honor explicit scalar unlisted_p_play override only when caller explicitly requests custom flat rate
    # without providing stratified play_tables (preserving backward compatibility for legacy callers/tests)
    use_flat_unlisted = (play_tables is None) and (unlisted_p_play is not None) and (abs(float(unlisted_p_play) - float(DEFAULT_STATUS_PLAY_PROB["UNLISTED"])) > 0.08)

    pb = clean_player_box(player_box, schedule=schedule, league=league)
    uniq_aids, aid_idx = np.unique(pb["athlete_id"].to_numpy(), return_inverse=True)
    n_p = len(uniq_aids)

    # Latest known normalized player name per integer player index
    aid_to_pnorm: dict[int, str] = {}
    for pi, nm in zip(aid_idx, pb["athlete_display_name"].to_numpy()):
        aid_to_pnorm[int(pi)] = _norm_report_name(nm)

    # Lookup pre-tipoff injury (status_upper, p_play) by (day_int, team, pname_norm)
    inj_days = pretip_injuries["gdate"].to_numpy().astype("datetime64[D]").astype(np.int64)
    has_status_col = "status_upper" in pretip_injuries.columns
    if has_status_col:
        inj_map: dict[tuple[int, str, str], tuple[str, float]] = {
            (int(d), str(tm), str(pn)): (str(st).upper(), float(pp))
            for d, tm, pn, st, pp in zip(
                inj_days, pretip_injuries["team_abbr"], pretip_injuries["pname_norm"],
                pretip_injuries["status_upper"], pretip_injuries["p_play"],
            )
        }
    else:
        inj_map = {
            (int(d), str(tm), str(pn)): ("", float(pp))
            for d, tm, pn, pp in zip(
                inj_days, pretip_injuries["team_abbr"], pretip_injuries["pname_norm"], pretip_injuries["p_play"],
            )
        }

    # Strictly causal pre-game player ratings lookup by (game_id, athlete_id)
    xr_map: dict[tuple[str, str], tuple[float, float, float]] = {
        (str(r.game_id), str(r.athlete_id)): (float(r.xrapm_off), float(r.xrapm_def), float(r.xrapm_net))
        for r in xrapm_df[["game_id", "athlete_id", "xrapm_off", "xrapm_def", "xrapm_net"]].itertuples(index=False)
    }
    imp_map: dict[tuple[str, str], float] = {}
    if player_impact is not None and not player_impact.empty:
        imp_map = {
            (str(r.game_id), str(r.athlete_id)): float(r.hoop_impact)
            for r in player_impact[["game_id", "athlete_id", "hoop_impact"]].itertuples(index=False)
        }

    gdates = pb["gdate"].to_numpy()
    gdays = gdates.astype("datetime64[D]").astype(np.int64)
    gids = pb["game_id"].to_numpy()
    teams_str = pb["team"].to_numpy()
    aids_str = pb["athlete_id"].to_numpy()
    dnps = pb["dnp"].to_numpy(dtype=bool)
    mins48 = pb["minutes_48"].to_numpy(dtype=np.float64)

    d_m = 0.5 ** (1.0 / 6.0)
    min_num = np.zeros(n_p, dtype=np.float64)
    min_den = np.zeros(n_p, dtype=np.float64)
    last_xr = np.zeros((n_p, 3), dtype=np.float64)
    last_imp = np.full(n_p, prior_impact, dtype=np.float64)
    last_team: dict[int, str] = {}
    last_season_seen: dict[int, int] = {}
    last_tm_gnum: dict[int, int] = {}
    tm_gnum: dict[str, int] = defaultdict(int)
    tm_recent_roster: dict[str, list[set[int]]] = defaultdict(list)
    tm_season_roster: dict[str, set[int]] = defaultdict(set)
    prev_szn: int | None = None
    seasons_arr = pb["season"].to_numpy(dtype=np.int32)

    rost_rows: list[tuple[Any, ...]] = []
    xr_rows: list[tuple[Any, ...]] = []

    chg = np.flatnonzero(np.concatenate(([True], gdays[1:] != gdays[:-1], [True])))
    for bi in range(len(chg) - 1):
        lo, hi = int(chg[bi]), int(chg[bi + 1])
        day_i = int(gdays[lo])
        szn_i = int(seasons_arr[lo])
        if prev_szn is not None and szn_i != prev_szn:
            tm_season_roster.clear()
            tm_gnum.clear()
            last_tm_gnum.clear()
        prev_szn = szn_i

        # Identify which (game_id, team) pairs play on day_i (schedule info only - 100% pre-tipoff!)
        gt_pairs: set[tuple[str, str]] = set()
        for idx in range(lo, hi):
            gt_pairs.add((gids[idx], teams_str[idx]))

        for gid, tm in gt_pairs:
            gnum = tm_gnum[tm]
            # Candidate roster: recent 8 games + any same-season teammate (captures stars returning from >8-game injury!).
            # Once a team has played >= 1 game in the current season (gnum >= 1), require last_season_seen == szn_i so
            # prior-season April tanking G-Leaguers and summer departures never pollute Games 2-8 of the new season.
            recent_8: set[int] = set()
            for rs in tm_recent_roster[tm][-8:]:
                for pi in rs:
                    if last_team.get(pi) == tm and (gnum == 0 or last_season_seen.get(pi) == szn_i):
                        recent_8.add(pi)
            cand_pool = set(recent_8)
            for pi in tm_season_roster[tm]:
                if last_team.get(pi) == tm and last_season_seen.get(pi) == szn_i:
                    cand_pool.add(pi)

            if not cand_pool:
                rost_rows.append((gid, tm, prior_impact, 0.0, 0.0, 0.0, 0.85, 0.0))
                xr_rows.append((gid, tm, 0.0, 0.0, 0.0, 0.0, 0.0))
                continue

            prev_g_set = tm_recent_roster[tm][-1] if tm_recent_roster[tm] else set()
            entries: list[tuple[int, float, float, float, bool, int]] = []
            for pi in cand_pool:
                em = (min_num[pi] + 2.0 * 14.0) / (min_den[pi] + 2.0) if min_den[pi] > 0.0 else 12.0
                if em < 6.0:
                    continue
                if gnum >= 1 and last_season_seen.get(pi) != szn_i:
                    continue
                pn = aid_to_pnorm.get(pi, "")
                gm = max(0, gnum - last_tm_gnum.get(pi, gnum))
                gm_b = min(gm, 5)
                em_t = 2 if em >= 26.0 else (1 if em >= 16.0 else 0)

                inj_rec = inj_map.get((day_i, tm, pn))
                is_listed = inj_rec is not None
                if is_listed:
                    st_u, raw_pp = inj_rec
                    if st_u:
                        gb3 = 0 if gm == 0 else (1 if gm <= 2 else 2)
                        p_play = listed_tbl.get((st_u, gb3), status_tbl.get(st_u, raw_pp))
                    else:
                        p_play = raw_pp
                elif use_flat_unlisted:
                    p_play = float(unlisted_p_play)  # type: ignore[arg-type]
                else:
                    p_play = unlist_tbl.get((em_t, gm_b), 0.10)

                entries.append((pi, em, p_play, p_play * em, is_listed, gm))

            # Active rotation aggregation: Top-K players by expected minutes + greedy 240-min cap
            entries_sorted = sorted(entries, key=lambda t: t[3], reverse=True)
            act_entries = entries_sorted[:top_k_rot] if (top_k_rot > 0 and len(entries_sorted) > top_k_rot) else entries_sorted
            if cap_240_fill:
                rem = 5.0 * reg_min
                capped: list[tuple[int, float, float, float, bool, int]] = []
                for pi, em, pp, wa, il, gm in act_entries:
                    use_w = min(wa, rem)
                    if use_w > 0.0:
                        capped.append((pi, em, pp, use_w, il, gm))
                        rem -= use_w
                    if rem <= 1e-6:
                        break
                act_entries = capped

            w_sum = 0.0
            imp_sum = 0.0
            xo_sum = 0.0
            xd_sum = 0.0
            xn_sum = 0.0
            cont_num = 0.0
            cont_den = 0.0
            for pi, em, p_play, w_act, _il, _gm in act_entries:
                xo, xd, xn = float(last_xr[pi, 0]), float(last_xr[pi, 1]), float(last_xr[pi, 2])
                bi_v = float(last_imp[pi])
                w_sum += w_act
                imp_sum += w_act * bi_v
                xo_sum += w_act * xo
                xd_sum += w_act * xd
                xn_sum += w_act * xn
                if pi in prev_g_set:
                    cont_num += p_play * em
                    cont_den += em

            # Missing player accounting: ONLY genuinely injured/questionable or recently absent rotation players
            # (fixes prior bug where p_miss = 1 - 0.928 = 0.072 > 0.05 counted healthy superstars as "missing"!)
            miss_imp = 0.0
            miss_star = 0.0
            miss_min = 0.0
            miss_xn = 0.0
            miss_xstar = 0.0
            for pi, em, p_play, _wa, is_listed, gm in entries:
                p_miss = 1.0 - p_play
                is_actually_missing = (
                    (is_listed and p_miss >= 0.15)
                    or ((not is_listed) and (pi in recent_8) and (gm >= 1) and p_miss >= 0.35)
                )
                if em >= absent_cut and is_actually_missing:
                    xn = float(last_xr[pi, 2])
                    bi_v = float(last_imp[pi])
                    ms = (p_miss * em) / reg_min
                    miss_min += p_miss * em
                    vorp_g = max(0.0, bi_v - prior_impact) * ms
                    miss_imp += vorp_g
                    miss_star = max(miss_star, vorp_g)
                    miss_xn += ms * max(0.0, xn)
                    miss_xstar = max(miss_xstar, ms * max(0.0, xn))

            scale_xr = 5.0 / max(1.0, w_sum)
            act_imp = (imp_sum / w_sum) if w_sum > 0.0 else prior_impact
            cont = cont_num / max(1.0, cont_den) if cont_den > 0.0 else 0.85
            rost_rows.append((
                gid, tm, act_imp,
                min(18.0, miss_imp), min(10.0, miss_star), min(120.0, miss_min),
                float(np.clip(cont, 0.0, 1.0)), float(len(act_entries)),
            ))
            xr_rows.append((gid, tm, xo_sum * scale_xr, xd_sum * scale_xr, xn_sum * scale_xr, miss_xn, miss_xstar))

        # Strictly post-date state updates ONLY AFTER day_i completes
        act_by_tm: dict[str, set[int]] = defaultdict(set)
        played_tms: set[str] = set()
        for idx in range(lo, hi):
            played_tms.add(teams_str[idx])
            if dnps[idx]:
                continue
            pi = int(aid_idx[idx])
            tm = teams_str[idx]
            min_num[pi] = d_m * min_num[pi] + mins48[idx]
            min_den[pi] = d_m * min_den[pi] + 1.0
            last_team[pi] = tm
            last_season_seen[pi] = szn_i
            tm_season_roster[tm].add(pi)
            act_by_tm[tm].add(pi)
            k = (gids[idx], aids_str[idx])
            if k in xr_map:
                last_xr[pi] = xr_map[k]
            if k in imp_map:
                last_imp[pi] = imp_map[k]
        for tm in played_tms:
            gnum = tm_gnum[tm] + 1
            tm_gnum[tm] = gnum
            aset = act_by_tm.get(tm, set())
            for pi in aset:
                last_tm_gnum[pi] = gnum
            tm_recent_roster[tm].append(aset)

    rost_df = pd.DataFrame(
        rost_rows,
        columns=[
            "game_id", "team",
            "active_roster_impact", "missing_team_impact", "missing_star_impact",
            "missing_rotation_min", "roster_continuity", "active_roster_n_eff",
        ],
    )
    xr_df = pd.DataFrame(
        xr_rows,
        columns=[
            "game_id", "team",
            "active_xrapm_off", "active_xrapm_def", "active_xrapm_net",
            "missing_xrapm_net", "missing_xrapm_star",
        ],
    )
    return rost_df, xr_df
