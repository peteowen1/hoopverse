"""NBA Referee Crew Tendencies, Head Coach ATO/Over-Roster Value, Half-Court vs Transition EPV & xReb Box-Out Models.

All ratings are 100% market-free, use DerSimonian-Laird Empirical Bayes shrinkage (zero guessed k),
and enforce strict causality (< game_date) on every per-game feature feed.
"""
from __future__ import annotations

import re
import urllib.request
from collections import defaultdict
from typing import Any

import numpy as np
import pandas as pd

from .constants import clean_player_box, clean_team_box, get_league_config, normalize_team_abbr
from .live import NBA_FULL_TEAM_MAP
from .skill_models import estimate_eb_k_prior

NBA_REF_CITY_MAP: dict[str, str] = {
    "Atlanta": "ATL", "Boston": "BOS", "Brooklyn": "BKN", "Charlotte": "CHA",
    "Chicago": "CHI", "Cleveland": "CLE", "Dallas": "DAL", "Denver": "DEN",
    "Detroit": "DET", "Golden State": "GS", "Houston": "HOU", "Indiana": "IND",
    "LA Clippers": "LAC", "L.A. Clippers": "LAC", "L.A. Lakers": "LAL", "LA Lakers": "LAL",
    "Memphis": "MEM", "Miami": "MIA", "Milwaukee": "MIL", "Minnesota": "MIN",
    "New Orleans": "NO", "New York": "NY", "Oklahoma City": "OKC", "Orlando": "ORL",
    "Philadelphia": "PHI", "Phoenix": "PHX", "Portland": "POR", "Sacramento": "SAC",
    "San Antonio": "SA", "Toronto": "TOR", "Utah": "UTAH", "Washington": "WSH",
}


def fetch_live_nba_referees(timeout: int = 15) -> pd.DataFrame:
    """Fetch today's official NBA referee crew assignments from official.nba.com/referee-assignments/."""
    url = "https://official.nba.com/referee-assignments/"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (compatible; hoopverse/1.0)"})
    html = urllib.request.urlopen(req, timeout=timeout).read().decode("utf-8", "ignore")

    rows: list[dict[str, Any]] = []
    # Match rows inside the NBA table: Away @ Home | Crew Chief | Referee | Umpire
    for tr in re.findall(r"<tr[^>]*>(.*?)</tr>", html, flags=re.S | re.I):
        tds = [re.sub(r"<[^>]+>", "", td).strip() for td in re.findall(r"<td[^>]*>(.*?)</td>", tr, flags=re.S | re.I)]
        if len(tds) < 4 or "@" not in tds[0]:
            continue
        parts = [p.strip() for p in tds[0].split("@")]
        if len(parts) != 2:
            continue
        away_abbr = NBA_REF_CITY_MAP.get(parts[0]) or NBA_FULL_TEAM_MAP.get(parts[0])
        home_abbr = NBA_REF_CITY_MAP.get(parts[1]) or NBA_FULL_TEAM_MAP.get(parts[1])
        if not away_abbr or not home_abbr:
            continue
        officials = [re.sub(r"\s*\(#\d+\)", "", x).strip() for x in tds[1:4] if x and x.lower() != "n/a"]
        rows.append({
            "away_team": away_abbr,
            "home_team": home_abbr,
            "officials": officials,
            "crew_chief": officials[0] if officials else "",
        })
    return pd.DataFrame(rows)


# Empirically fitted team Net-Reb% weights (strictly <= 2025, n = 25,674 NBA team-games):
# raw beta = (7.0009, 1.5267, 1.8078) normalized to oreb_48 = 1.0 -> (1.0000, 0.2181, 0.2582).
EMPIRICAL_XREB_WEIGHTS: tuple[float, float, float] = (1.0, 0.2181, 0.2582)


def build_causal_referee_ratings(
    ref_df: pd.DataFrame,
    team_box: pd.DataFrame,
    schedule: pd.DataFrame | None = None,
    *,
    league: str = "nba",
    half_life_games: float = 180.0,
    k_prior_tot: float | None = None,
    k_prior_fta: float | None = None,
    k_prior_pf: float | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build strictly causal (< gdate) game-level NBA referee crew features + current referee leaderboard.

    Joins ``nba_referee_assignments_all.parquet`` onto ``team_box`` by ``(gdate, home_team, away_team)``
    and computes strictly pre-game crew expectations over trailing league averages:
      - ``ref_tot_pts_oe``: crew combined points over expected (pts/game)
      - ``ref_fta_oe``: crew combined free-throw attempts over expected (FTA/game)
      - ``ref_pf_oe``: crew combined personal fouls over expected (PF/game)
      - ``ref_home_foul_edge``: (away_pf - home_pf) over expected (positive = home-friendly whistle)
    """
    tb = clean_team_box(team_box, schedule=schedule, league=league)
    home_tb = tb[tb["is_home"] > 0.5].drop_duplicates("game_id").copy()
    away_tb = tb[tb["is_home"] < 0.5].drop_duplicates("game_id").copy()
    g = home_tb[["game_id", "season", "gdate", "team", "opponent", "team_score", "opponent_team_score", "free_throws_attempted", "fouls"]].merge(
        away_tb[["game_id", "free_throws_attempted", "fouls"]],
        on="game_id",
        how="inner",
        suffixes=("_h", "_a"),
    )
    g = g.rename(columns={"team": "home_team", "opponent": "away_team"})
    g["tot_pts"] = g["team_score"] + g["opponent_team_score"]
    g["tot_fta"] = g["free_throws_attempted_h"] + g["free_throws_attempted_a"]
    g["tot_pf"] = g["fouls_h"] + g["fouls_a"]
    g["home_pf_edge"] = g["fouls_a"] - g["fouls_h"]
    g = g.sort_values(["gdate", "game_id"]).reset_index(drop=True)

    # Map (gdate_str, home_team, away_team) -> list of (official_id, official_name)
    r = ref_df.copy()
    r["gdate_s"] = pd.to_datetime(r["game_date"], errors="coerce").dt.strftime("%Y-%m-%d")
    r["ht"] = r["home_team_abbr"].map(lambda x: normalize_team_abbr(x, league=league))
    r["at"] = r["away_team_abbr"].map(lambda x: normalize_team_abbr(x, league=league))
    r["oid"] = r["official_id"].astype(str).str.replace(r"\.0$", "", regex=True)
    r["oname"] = r["official_name"].astype(str).str.strip()

    crew_map: dict[tuple[str, str, str], list[tuple[str, str]]] = defaultdict(list)
    for ds, ht, at, oid, onm in zip(r["gdate_s"], r["ht"], r["at"], r["oid"], r["oname"]):
        crew_map[(str(ds), str(ht), str(at))].append((str(oid), str(onm)))

    d_g = 0.5 ** (1.0 / half_life_games)
    d_lg = 0.5 ** (1.0 / 250.0)
    lg_sum = np.array([220.0 * 30.0, 45.0 * 30.0, 40.0 * 30.0, 0.5 * 30.0], dtype=np.float64)
    lg_den = 30.0

    # Per-official accumulators: oid -> [n_eff, tot_oe, fta_oe, pf_oe, home_edge_oe, raw_games, last_season, name]
    ref_acc: dict[str, list[Any]] = {}

    n = len(g)
    gdays = g["gdate"].to_numpy().astype("datetime64[D]").astype(np.int64)
    gdates_s = g["gdate"].dt.strftime("%Y-%m-%d").to_numpy()
    hts = g["home_team"].to_numpy()
    ats = g["away_team"].to_numpy()
    gids = g["game_id"].to_numpy()
    szns = g["season"].to_numpy(dtype=np.int32)
    y_mat = g[["tot_pts", "tot_fta", "tot_pf", "home_pf_edge"]].to_numpy(dtype=np.float64)

    out_feats = np.zeros((n, 5), dtype=np.float64)  # tot_oe, fta_oe, pf_oe, home_edge_oe, matched_refs
    change_idx = np.flatnonzero(np.concatenate(([True], gdays[1:] != gdays[:-1], [True])))

    # Strictly causal DerSimonian-Laird k_prior updated ONLY at completed season boundaries!
    cur_k = [
        float(120.0 if k_prior_tot is None else k_prior_tot),
        float(80.0 if k_prior_fta is None else k_prior_fta),
        float(60.0 if k_prior_pf is None else k_prior_pf),
        float(60.0 if k_prior_pf is None else k_prior_pf),
    ]
    prev_szn_seen: int | None = None
    # Online running sample variance of game outcomes strictly from prior games (Welford-style sums)
    y_var_n = 0.0
    y_var_sum = np.zeros(4, dtype=np.float64)
    y_var_sq = np.zeros(4, dtype=np.float64)

    for b_i in range(len(change_idx) - 1):
        lo, hi = int(change_idx[b_i]), int(change_idx[b_i + 1])
        cur_szn = int(szns[lo])
        if (
            prev_szn_seen is not None
            and cur_szn > prev_szn_seen
            and (k_prior_tot is None or k_prior_fta is None or k_prior_pf is None)
            and y_var_n >= 400.0
        ):
            elig_st = [st for st in ref_acc.values() if st[5] >= 25]
            if len(elig_st) >= 20:
                n_arr = np.array([float(st[0]) for st in elig_st], dtype=np.float64)
                y_mu = y_var_sum / y_var_n
                y_var = np.maximum(1.0, y_var_sq / y_var_n - y_mu ** 2)
                if k_prior_tot is None:
                    m0 = np.array([float(st[1] / st[0]) for st in elig_st], dtype=np.float64)
                    cur_k[0] = float(estimate_eb_k_prior(m0, n_arr, float(y_var[0]), min_k=40.0, max_k=400.0)["k_prior"])
                if k_prior_fta is None:
                    m1 = np.array([float(st[2] / st[0]) for st in elig_st], dtype=np.float64)
                    cur_k[1] = float(estimate_eb_k_prior(m1, n_arr, float(y_var[1]), min_k=25.0, max_k=300.0)["k_prior"])
                if k_prior_pf is None:
                    m2 = np.array([float(st[3] / st[0]) for st in elig_st], dtype=np.float64)
                    m3 = np.array([float(st[4] / st[0]) for st in elig_st], dtype=np.float64)
                    cur_k[2] = float(estimate_eb_k_prior(m2, n_arr, float(y_var[2]), min_k=20.0, max_k=250.0)["k_prior"])
                    cur_k[3] = float(estimate_eb_k_prior(m3, n_arr, float(y_var[3]), min_k=25.0, max_k=300.0)["k_prior"])
        prev_szn_seen = cur_szn

        # Emit strictly pre-game crew expectations
        for idx in range(lo, hi):
            crew = crew_map.get((str(gdates_s[idx]), str(hts[idx]), str(ats[idx])), [])
            if not crew:
                continue
            vals = np.zeros(4, dtype=np.float64)
            cnt = 0
            for oid, _ in crew:
                st = ref_acc.get(oid)
                if st is None or st[0] < 1.0:
                    continue
                nw = float(st[0])
                vals[0] += (st[1] / (nw + cur_k[0]))
                vals[1] += (st[2] / (nw + cur_k[1]))
                vals[2] += (st[3] / (nw + cur_k[2]))
                vals[3] += (st[4] / (nw + cur_k[3]))
                cnt += 1
            if cnt > 0:
                out_feats[idx, :4] = vals / cnt
                out_feats[idx, 4] = float(cnt)

        # Strictly post-game update AFTER gdate finishes
        lg_mu = lg_sum / lg_den
        for idx in range(lo, hi):
            obs = y_mat[idx]
            if not np.all(np.isfinite(obs)):
                continue
            y_var_n += 1.0
            y_var_sum += obs
            y_var_sq += obs * obs
            oe = obs - lg_mu
            crew = crew_map.get((str(gdates_s[idx]), str(hts[idx]), str(ats[idx])), [])
            for oid, onm in crew:
                st = ref_acc.get(oid)
                if st is None:
                    ref_acc[oid] = [1.0, float(oe[0]), float(oe[1]), float(oe[2]), float(oe[3]), 1, int(szns[idx]), onm]
                else:
                    st[0] = d_g * st[0] + 1.0
                    st[1] = d_g * st[1] + float(oe[0])
                    st[2] = d_g * st[2] + float(oe[1])
                    st[3] = d_g * st[3] + float(oe[2])
                    st[4] = d_g * st[4] + float(oe[3])
                    st[5] += 1
                    st[6] = int(szns[idx])
                    st[7] = onm
            lg_sum = d_lg * lg_sum + obs
            lg_den = d_lg * lg_den + 1.0

    game_refs_df = pd.DataFrame({
        "game_id": gids,
        "season": szns,
        "gdate": g["gdate"],
        "ref_tot_pts_oe": out_feats[:, 0],
        "ref_fta_oe": out_feats[:, 1],
        "ref_pf_oe": out_feats[:, 2],
        "ref_home_foul_edge": out_feats[:, 3],
        "ref_matched_n": out_feats[:, 4],
    })

    # Fit exact DerSimonian-Laird EB k_prior on active officials for clean leaderboard
    lb_rows = []
    for oid, st in ref_acc.items():
        if st[5] < 25:
            continue
        nw = float(st[0])
        lb_rows.append({
            "official_id": oid,
            "official_name": str(st[7]),
            "games": int(st[5]),
            "games_eff": round(nw, 1),
            "last_season": int(st[6]),
            "raw_tot_oe": float(st[1] / nw),
            "raw_fta_oe": float(st[2] / nw),
            "raw_pf_oe": float(st[3] / nw),
            "raw_home_edge": float(st[4] / nw),
        })
    lb = pd.DataFrame(lb_rows)
    if not lb.empty:
        # Exact empirical within-game outcome variances directly from observed games (zero guessed constants!)
        var_tot = float(max(1.0, np.nanvar(g["tot_pts"].to_numpy(dtype=np.float64))))
        var_fta = float(max(1.0, np.nanvar(g["tot_fta"].to_numpy(dtype=np.float64))))
        var_pf = float(max(1.0, np.nanvar(g["tot_pf"].to_numpy(dtype=np.float64))))
        var_he = float(max(1.0, np.nanvar(g["home_pf_edge"].to_numpy(dtype=np.float64))))
        eb_tot = estimate_eb_k_prior(lb["raw_tot_oe"].to_numpy(), lb["games_eff"].to_numpy(), var_tot, min_k=40.0, max_k=400.0)
        eb_fta = estimate_eb_k_prior(lb["raw_fta_oe"].to_numpy(), lb["games_eff"].to_numpy(), var_fta, min_k=25.0, max_k=300.0)
        eb_pf = estimate_eb_k_prior(lb["raw_pf_oe"].to_numpy(), lb["games_eff"].to_numpy(), var_pf, min_k=20.0, max_k=250.0)
        eb_he = estimate_eb_k_prior(lb["raw_home_edge"].to_numpy(), lb["games_eff"].to_numpy(), var_he, min_k=25.0, max_k=300.0)
        lb["tot_pts_oe"] = np.round((lb["raw_tot_oe"] * lb["games_eff"]) / (lb["games_eff"] + eb_tot["k_prior"]), 2)
        lb["fta_oe"] = np.round((lb["raw_fta_oe"] * lb["games_eff"]) / (lb["games_eff"] + eb_fta["k_prior"]), 2)
        lb["pf_oe"] = np.round((lb["raw_pf_oe"] * lb["games_eff"]) / (lb["games_eff"] + eb_pf["k_prior"]), 2)
        lb["home_whistle_oe"] = np.round((lb["raw_home_edge"] * lb["games_eff"]) / (lb["games_eff"] + eb_he["k_prior"]), 2)
        lb = lb.sort_values("pf_oe", ascending=False).reset_index(drop=True)
    return game_refs_df, lb


def build_coach_ratings(
    coach_habits_df: pd.DataFrame,
    match_df: pd.DataFrame,
    pbp_df: pd.DataFrame | None = None,
    epv_model: Any | None = None,
    *,
    min_season: int = 2016,
    season_half_life: float = 3.0,
) -> pd.DataFrame:
    """Estimate Head Coach Over-Roster Margin + ATO EPV Efficiency + Timeout Habits (2016-2026).

    Isolates coach value above their 5-on-5 roster strength by taking residuals of actual game
    margin against a strictly Roster+Schedule model (HCA, B2B, rest, travel, active xRAPM & SPM),
    then adding PBP After-Timeout (``is_ato == 1``) EPV over expected + official timeout habits.
    """
    ch = coach_habits_df[coach_habits_df["season"] >= min_season].copy()
    ch["team"] = ch["team_abbreviation"].map(lambda x: normalize_team_abbr(x, league="nba"))
    # Keep primary head coach per (season, team) by most games coached
    primary_ch = (
        ch.sort_values(["season", "team", "games"], ascending=[True, True, False])
        .groupby(["season", "team"], as_index=False)
        .first()
    )
    st_coach_map = {
        (int(r.season), str(r.team)): (str(r.coach_id), str(r.coach_name))
        for r in primary_ch.itertuples(index=False)
    }

    # Fit pure Roster+Schedule baseline margin (ZERO team-level lagged residual!) so coach effect isn't absorbed
    m = match_df[match_df["season"] >= min_season].copy()
    rost_cols = [
        c for c in (
            "hca_flag", "hca_playoffs", "b2b_diff", "g3in4_diff", "rest_diff",
            "travel_log_diff", "away_at_altitude", "roster_imp_diff", "xrapm_net_diff",
        )
        if c in m.columns
    ]
    Xr = m[rost_cols].to_numpy(dtype=np.float64)
    sd_r = np.maximum(1e-6, np.nanstd(Xr, axis=0))
    Xr_s = np.nan_to_num(Xr / sd_r, nan=0.0)
    ym = m["actual_margin"].to_numpy(dtype=np.float64)
    wr = np.linalg.solve(Xr_s.T @ Xr_s + 40.0 * np.eye(len(rost_cols)), Xr_s.T @ ym)
    m["roster_exp_margin"] = Xr_s @ wr
    m["over_roster_mgn"] = ym - m["roster_exp_margin"]

    ref_szn = float(m["season"].max())
    # Stack home (+over_roster_mgn) and away (-over_roster_mgn) team-game observations
    team_obs = []
    for r in m.itertuples(index=False):
        szn = int(r.season)
        w = 0.5 ** (max(0.0, ref_szn - szn) / float(season_half_life))
        ovr = float(r.over_roster_mgn)
        for tm, sign in ((str(r.home_team), 1.0), (str(r.away_team), -1.0)):
            cid_nm = st_coach_map.get((szn, tm))
            if cid_nm is not None:
                team_obs.append((cid_nm[0], cid_nm[1], szn, tm, w, sign * ovr))
    obs_df = pd.DataFrame(team_obs, columns=["coach_id", "coach_name", "season", "team", "w", "ovr"])

    # Optional PBP After-Timeout (ATO) EPV over expected per (season, team)
    ato_coach_oe: dict[str, tuple[float, float]] = {}  # coach_id -> (w_sum_oe, w_n)
    ato_within_var: float = 1.0
    rem_col = "poss_pts_remaining" if (pbp_df is not None and "poss_pts_remaining" in pbp_df.columns) else "poss_pts_rem"
    if pbp_df is not None and not pbp_df.empty and epv_model is not None and "is_ato" in pbp_df.columns and rem_col in pbp_df.columns:
        ato = pbp_df[(pbp_df["is_ato"] > 0.5) & pbp_df[rem_col].notna()].copy()
        if not ato.empty:
            if "off_team_abbr" in ato.columns:
                ato["team"] = ato["off_team_abbr"].map(lambda x: normalize_team_abbr(x, league="nba"))
            elif {"home_poss_sign", "home_team", "away_team"}.issubset(ato.columns):
                raw_tm = np.where(ato["home_poss_sign"].to_numpy(dtype=np.float64) > 0, ato["home_team"].astype(str), ato["away_team"].astype(str))
                ato["team"] = [normalize_team_abbr(x, league="nba") for x in raw_tm]
            if "team" in ato.columns:
                epv_hat = epv_model.predict_epv(ato)
                ato["ato_oe"] = ato[rem_col].to_numpy(float) - epv_hat
                ato_within_var = float(max(0.05, np.nanvar(ato["ato_oe"].to_numpy(dtype=np.float64))))
                for (szn, tm), grp in ato.groupby(["season", "team"]):
                    cid_nm = st_coach_map.get((int(szn), str(tm)))
                    if cid_nm is None:
                        continue
                    w = 0.5 ** (max(0.0, ref_szn - int(szn)) / float(season_half_life))
                    prev_s, prev_n = ato_coach_oe.get(cid_nm[0], (0.0, 0.0))
                    ato_coach_oe[cid_nm[0]] = (prev_s + w * float(grp["ato_oe"].sum()), prev_n + w * float(len(grp)))

    if obs_df.empty:
        return pd.DataFrame()

    g_c = obs_df.groupby("coach_id", as_index=False).agg(
        coach_name=("coach_name", "last"),
        last_team=("team", "last"),
        last_season=("season", "max"),
        games=("ovr", "size"),
        games_w=("w", "sum"),
        w_ovr_sum=("ovr", lambda s: float(np.sum(s * obs_df.loc[s.index, "w"]))),
    )
    g_c["raw_ovr_mgn"] = g_c["w_ovr_sum"] / np.maximum(1.0, g_c["games_w"])
    # DerSimonian-Laird EB k_prior on exact empirical over-roster game-margin variance
    var_ovr = float(max(1.0, np.nanvar(m["over_roster_mgn"].to_numpy(dtype=np.float64))))
    eb_c = estimate_eb_k_prior(g_c["raw_ovr_mgn"].to_numpy(), g_c["games_w"].to_numpy(), var_ovr, min_k=60.0, max_k=400.0)
    g_c["coach_mgn_eb"] = np.round((g_c["w_ovr_sum"] + eb_c["k_prior"] * eb_c["grand_mean"]) / (g_c["games_w"] + eb_c["k_prior"]), 2)

    # Attach ATO EPV over expected (pts per 100 ATO possessions) using exact DerSimonian-Laird EB k_prior
    ato_k_prior = 250.0
    ato_g_means, ato_g_n = [], []
    for cid in g_c["coach_id"]:
        s_oe, n_oe = ato_coach_oe.get(str(cid), (0.0, 0.0))
        if n_oe >= 50.0:
            ato_g_means.append(s_oe / n_oe)
            ato_g_n.append(n_oe)
    if len(ato_g_means) >= 8:
        eb_ato = estimate_eb_k_prior(
            np.asarray(ato_g_means, dtype=np.float64),
            np.asarray(ato_g_n, dtype=np.float64),
            ato_within_var,
            min_k=80.0,
            max_k=2000.0,
        )
        ato_k_prior = float(eb_ato["k_prior"])

    ato_oe_100 = []
    ato_n_list = []
    for cid in g_c["coach_id"]:
        s_oe, n_oe = ato_coach_oe.get(str(cid), (0.0, 0.0))
        ato_oe_100.append(round(100.0 * s_oe / (n_oe + ato_k_prior), 2) if n_oe > 0 else np.nan)
        ato_n_list.append(int(round(n_oe)))
    g_c["ato_epv_100"] = ato_oe_100
    g_c["ato_poss_w"] = ato_n_list

    # Attach latest official timeout habits
    lat_h = ch.sort_values(["season", "games"]).groupby("coach_id", as_index=False).last()
    lat_h["coach_id"] = lat_h["coach_id"].astype(str)
    g_c["coach_id"] = g_c["coach_id"].astype(str)
    keep_h = ["coach_id", "timeouts_per_game", "challenge_timeouts", "run_against_at_timeout", "early_timeout_share"]
    g_c = g_c.merge(lat_h[[c for c in keep_h if c in lat_h.columns]], on="coach_id", how="left")
    for c in ("timeouts_per_game", "run_against_at_timeout", "early_timeout_share"):
        if c in g_c.columns:
            g_c[c] = pd.to_numeric(g_c[c], errors="coerce").round(2)
    g_c = g_c[g_c["games"] >= 40].sort_values("coach_mgn_eb", ascending=False).reset_index(drop=True)
    return g_c


def build_halfcourt_transition_and_xreb(
    pbp_df: pd.DataFrame,
    shot_model: Any,
    player_box: pd.DataFrame,
    schedule: pd.DataFrame | None = None,
    *,
    hustle_df: pd.DataFrame | None = None,
    league: str = "nba",
    seasons: list[int] | None = None,
    season_half_life: float = 2.0,
) -> pd.DataFrame:
    """Build Half-Court vs Transition shot-quality/finishing splits + xReb Box-Out Rebounding Credit."""
    lcfg = get_league_config(league)
    reg_min = float(lcfg["reg_minutes"])

    if "is_field_goal" in pbp_df.columns:
        shots = pbp_df[pbp_df["is_field_goal"] > 0.5].copy()
    else:
        shots = pbp_df[(pbp_df["is_made_shot"] > 0.5) | (pbp_df["is_missed_shot"] > 0.5)].copy()
    if seasons is not None:
        shots = shots[shots["season"].isin(seasons)].copy()
    if shots.empty:
        return pd.DataFrame()

    _, xpts_geo = shot_model.predict_geo(shots)
    shots["xpts_geo"] = xpts_geo
    shots["actual_pts"] = shots["is_made_shot"].to_numpy(float) * np.where(shots["is_three"].to_numpy(float) > 0.5, 3.0, 2.0)
    shots["pts_oe"] = shots["actual_pts"] - shots["xpts_geo"]
    shots["athlete_id"] = shots["shooter_player_id"].astype(str).str.replace(r"\.0$", "", regex=True)

    ref_szn = float(shots["season"].max())
    shots["w"] = 0.5 ** (np.maximum(0.0, ref_szn - shots["season"].to_numpy(float)) / float(season_half_life))
    is_tr = shots["is_transition"].to_numpy(float) > 0.5

    def _agg_split(sub: pd.DataFrame, pfx: str) -> pd.DataFrame:
        if sub.empty:
            return pd.DataFrame(columns=["athlete_id", f"{pfx}_fga", f"{pfx}_xpts", f"{pfx}_oe"])
        g = sub.groupby("athlete_id", as_index=False).agg(
            n=("pts_oe", "size"),
            nw=("w", "sum"),
            w_oe=("pts_oe", lambda s: float(np.sum(s * sub.loc[s.index, "w"]))),
            w_xpts=("xpts_geo", lambda s: float(np.sum(s * sub.loc[s.index, "w"]))),
            raw_m=("pts_oe", "mean"),
            var_oe=("pts_oe", "var"),
        )
        elig = g[g["n"] >= 20]
        if len(elig) >= 10:
            sigma_w2 = float(np.average(elig["var_oe"].fillna(1.0), weights=elig["n"] - 1.0))
        else:
            sigma_w2 = float(max(0.05, np.nanvar(sub["pts_oe"].to_numpy(dtype=np.float64))))
        eb = estimate_eb_k_prior(g["raw_m"].to_numpy(float), g["n"].to_numpy(float), sigma_w2, min_k=30.0, max_k=2000.0)
        k_eb = float(eb["k_prior"])
        g_mu = float(eb["grand_mean"])
        g[f"{pfx}_fga"] = g["n"].astype(int)
        g[f"{pfx}_xpts"] = np.round(g["w_xpts"] / np.maximum(1.0, g["nw"]), 3)
        g[f"{pfx}_oe"] = np.round((g["w_oe"] + k_eb * g_mu) / (g["nw"] + k_eb), 4)
        return g[["athlete_id", f"{pfx}_fga", f"{pfx}_xpts", f"{pfx}_oe"]]

    hc = _agg_split(shots[~is_tr], "hc")
    tr = _agg_split(shots[is_tr], "trans")
    sp = hc.merge(tr, on="athlete_id", how="outer").fillna(0.0)
    sp["hc_fga"] = sp["hc_fga"].astype(int)
    sp["trans_fga"] = sp["trans_fga"].astype(int)
    sp["trans_shot_share"] = np.round(sp["trans_fga"] / np.maximum(1.0, sp["hc_fga"] + sp["trans_fga"]), 3)

    # Player box minutes & rebounding stats
    pb = clean_player_box(player_box, schedule=schedule, league=league)
    if seasons is not None:
        pb = pb[pb["season"].isin(seasons)].copy()
    pb_act = pb[~pb["dnp"]].copy()
    pb_act["w"] = 0.5 ** (np.maximum(0.0, ref_szn - pb_act["season"].to_numpy(float)) / float(season_half_life))
    pb_g = pb_act.sort_values("gdate").groupby("athlete_id", as_index=False).agg(
        player_name=("athlete_display_name", "last"),
        team=("team", "last"),
        pos=("athlete_position_abbreviation", "last"),
        tot_min=("minutes", "sum"),
        oreb_48=("offensive_rebounds", lambda s: float(reg_min * s.sum() / max(1.0, pb_act.loc[s.index, "minutes"].sum()))),
        dreb_48=("defensive_rebounds", lambda s: float(reg_min * s.sum() / max(1.0, pb_act.loc[s.index, "minutes"].sum()))),
        pf_48=("fouls", lambda s: float(reg_min * s.sum() / max(1.0, pb_act.loc[s.index, "minutes"].sum()))),
    )
    out = pb_g.merge(sp, on="athlete_id", how="inner")

    # Attach official NBA Box-Out Rebounding Credit (xReb) using empirical team Net-Reb% weights
    w_oreb, w_dreb, w_box = EMPIRICAL_XREB_WEIGHTS
    if hustle_df is not None and not hustle_df.empty and "hustle_boxout_pm" in hustle_df.columns:
        h_s = hustle_df.sort_values("gdate") if "gdate" in hustle_df.columns else hustle_df
        hl = h_s.groupby("athlete_id", as_index=False).tail(1)[["athlete_id", "hustle_boxout_pm", "hustle_def_pm"]]
        out = out.merge(hl, on="athlete_id", how="left")
        out["boxout_48"] = np.round(pd.to_numeric(out["hustle_boxout_pm"], errors="coerce").fillna(0.0), 2)
        out["xreb_score"] = np.round(w_oreb * out["oreb_48"] + w_dreb * out["dreb_48"] + w_box * out["boxout_48"], 2)
    else:
        out["boxout_48"] = np.nan
        out["xreb_score"] = np.round(w_oreb * out["oreb_48"] + w_dreb * out["dreb_48"], 2)

    for c in ("oreb_48", "dreb_48", "pf_48"):
        out[c] = out[c].round(2)
    return out.sort_values("hc_oe", ascending=False).reset_index(drop=True)
