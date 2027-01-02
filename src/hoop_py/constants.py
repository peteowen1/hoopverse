"""Canonical NBA & WNBA constants, arena geo/altitude registries, and clean boxscore utilities."""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

# Canonical ESPN abbreviations used by sportsdataverse-data NBA & WNBA parquets
NBA_30: frozenset[str] = frozenset({
    "ATL", "BKN", "BOS", "CHA", "CHI", "CLE", "DAL", "DEN", "DET", "GS",
    "HOU", "IND", "LAC", "LAL", "MEM", "MIA", "MIL", "MIN", "NO", "NY",
    "OKC", "ORL", "PHI", "PHX", "POR", "SA", "SAC", "TOR", "UTAH", "WSH",
})

# Canonical active + expansion + defunct historical WNBA franchises (2002-2026; excludes All-Star / Team USA)
WNBA_TEAMS: frozenset[str] = frozenset({
    "ATL", "CHA", "CHI", "CLE", "CON", "DAL", "GS", "HOU", "IND", "LA", "LV",
    "MIN", "NY", "PHX", "POR", "SAC", "SEA", "TOR", "WSH",
})

TEAM_ALIASES: dict[str, str] = {
    "GSW": "GS",
    "GSV": "GS",
    "NOP": "NO",
    "NOH": "NO",
    "NOK": "NO",
    "NYK": "NY",
    "NYL": "NY",
    "SAS": "SA",
    "UTA": "UTAH",
    "WAS": "WSH",
    "BRK": "BKN",
    "NJ": "BKN",
    "NJN": "BKN",
    "CHO": "CHA",
    "CHH": "CHA",
    "PHO": "PHX",
    "SEA": "SEA",
    "VAN": "MEM",
    "CONN": "CON",
    "CT": "CON",
    "LAS": "LA",
    "LOS": "LA",
    "LVA": "LV",
}

NBA_TEAM_ALIASES: dict[str, str] = {**TEAM_ALIASES, "SEA": "OKC"}
WNBA_TEAM_ALIASES: dict[str, str] = {
    **TEAM_ALIASES,
    "SEA": "SEA",
    "CONN": "CON",
    "CT": "CON",
    "GSV": "GS",
    "LOS": "LA",
    "TUL": "DAL",
    "DET": "DAL",
    "SA": "LV",
    "SAS": "LV",
}

HIGH_ALTITUDE_TEAMS: frozenset[str] = frozenset({"DEN", "UTAH"})

# League-specific basketball physics parameters
LEAGUE_CONFIG: dict[str, dict[str, Any]] = {
    "nba": {
        "teams": NBA_30,
        "aliases": NBA_TEAM_ALIASES,
        "reg_minutes": 48.0,
        "period_sec": 720.0,
        "reg_sec": 2880.0,
        "ot_sec": 300.0,
        "prior_ortg": 114.0,
        "prior_pace": 99.5,
        "prior_efg": 0.545,
        "prior_tov": 0.135,
        "prior_orb": 0.245,
        "prior_ftr": 0.245,
        "prior_fg3": 0.363,
        "prior_ft": 0.785,
        "hca_prior": 2.5,
        "sigma_game": 13.8,
        "alpha_margin": 60.0,
        "alpha_total": 200.0,
        "tot_season_hl": 2.0,
        "spread_cal_scale": 1.35,
        "total_cal_scale": 1.35,
        "ridge_lambda_pace_fast": 8.0,
        "ridge_lambda_pace_slow": 12.0,
        "high_altitude_teams": HIGH_ALTITUDE_TEAMS,
        "prop_priors_pm": (0.44, 0.18, 0.10, 0.05, 0.72),
        "opp_tot_priors": (113.5, 44.0, 26.0, 13.0, 183.5),
        "min_prior": 18.0,
        "min_rotation_cut": 14.0,
        "min_absent_cut": 12.0,
        "max_pred_min": 44.0,
    },
    "wnba": {
        "teams": WNBA_TEAMS,
        "aliases": WNBA_TEAM_ALIASES,
        "reg_minutes": 40.0,
        "period_sec": 600.0,
        "reg_sec": 2400.0,
        "ot_sec": 300.0,
        "prior_ortg": 102.0,
        "prior_pace": 79.5,
        "prior_efg": 0.500,
        "prior_tov": 0.160,
        "prior_orb": 0.235,
        "prior_ftr": 0.250,
        "prior_fg3": 0.338,
        "prior_ft": 0.795,
        "hca_prior": 2.2,
        "sigma_game": 11.8,
        "alpha_margin": 450.0,
        "alpha_total": 800.0,
        "tot_season_hl": None,
        "spread_cal_scale": 1.35,
        "total_cal_scale": 2.50,
        "ridge_lambda_pace_fast": 4.0,
        "ridge_lambda_pace_slow": 6.0,
        "high_altitude_teams": frozenset(),
        "prop_priors_pm": (0.39, 0.17, 0.095, 0.04, 0.655),
        "opp_tot_priors": (82.0, 34.5, 20.0, 8.0, 136.5),
        "min_prior": 16.0,
        "min_rotation_cut": 12.0,
        "min_absent_cut": 10.0,
        "max_pred_min": 38.0,
    },
}


def get_league_config(league: str = "nba") -> dict[str, Any]:
    lg = str(league).strip().lower()
    if lg not in LEAGUE_CONFIG:
        raise ValueError(f"Unsupported league {league!r}; expected one of {tuple(LEAGUE_CONFIG)}")
    return LEAGUE_CONFIG[lg]


# Arena registry: canonical_abbr -> (lat, lon, elevation_m, utc_standard_offset)
ARENA_REGISTRY: dict[str, tuple[float, float, float, float]] = {
    "ATL": (33.7573, -84.3963, 320.0, -5.0),
    "BKN": (40.6826, -73.9754, 18.0, -5.0),
    "BOS": (42.3662, -71.0621, 6.0, -5.0),
    "CHA": (35.2251, -80.8392, 232.0, -5.0),
    "CHI": (41.8807, -87.6742, 182.0, -6.0),
    "CLE": (41.4965, -81.6882, 199.0, -5.0),
    "DAL": (32.7905, -96.8103, 131.0, -6.0),
    "DEN": (39.7487, -105.0077, 1609.0, -7.0),
    "DET": (42.3410, -83.0550, 183.0, -5.0),
    "GS":  (37.7680, -122.3877, 3.0, -8.0),
    "HOU": (29.7508, -95.3621, 15.0, -6.0),
    "IND": (39.7639, -86.1555, 218.0, -5.0),
    "LAC": (33.9445, -118.3425, 36.0, -8.0),
    "LAL": (34.0430, -118.2673, 82.0, -8.0),
    "MEM": (35.1382, -90.0505, 81.0, -6.0),
    "MIA": (25.7814, -80.1870, 2.0, -5.0),
    "MIL": (43.0451, -87.9172, 188.0, -6.0),
    "MIN": (44.9795, -93.2761, 256.0, -6.0),
    "NO":  (29.9490, -90.0821, 1.0, -6.0),
    "NY":  (40.7505, -73.9934, 10.0, -5.0),
    "OKC": (35.4634, -97.5151, 366.0, -6.0),
    "ORL": (28.5392, -81.3839, 25.0, -5.0),
    "PHI": (39.9012, -75.1720, 12.0, -5.0),
    "PHX": (33.4457, -112.0712, 331.0, -7.0),
    "POR": (45.5316, -122.6668, 15.0, -8.0),
    "SA":  (29.4270, -98.4375, 198.0, -6.0),
    "SAC": (38.5802, -121.4997, 9.0, -8.0),
    "TOR": (43.6435, -79.3791, 76.0, -5.0),
    "UTAH": (40.7683, -111.9011, 1288.0, -7.0),
    "WSH": (38.8981, -77.0209, 12.0, -5.0),
}

WNBA_ARENA_REGISTRY: dict[str, tuple[float, float, float, float]] = {
    **ARENA_REGISTRY,
    "CON": (41.4912, -72.0915, 25.0, -5.0),   # Mohegan Sun Arena, Uncasville CT
    "LA":  (34.0430, -118.2673, 82.0, -8.0),  # Crypto.com Arena
    "LV":  (36.0909, -115.1786, 610.0, -8.0), # Michelob ULTRA Arena
    "NY":  (40.6826, -73.9754, 18.0, -5.0),   # Barclays Center
    "SEA": (47.6221, -122.3540, 28.0, -8.0),  # Climate Pledge Arena
}

NEUTRAL_CITY_COORDS: dict[str, tuple[float, float, float, float]] = {
    "las vegas": (36.1029, -115.1785, 610.0, -8.0),
    "paris": (48.8386, 2.3785, 35.0, 1.0),
    "mexico city": (19.4969, -99.1763, 2240.0, -6.0),
    "london": (51.5030, 0.0032, 11.0, 0.0),
    "abu dhabi": (24.4672, 54.6031, 6.0, 4.0),
}

POS_BUCKET_MAP: dict[str, str] = {
    "PG": "G",
    "SG": "G",
    "G": "G",
    "SF": "F",
    "PF": "F",
    "F": "F",
    "C": "C",
}


def normalize_team_abbr(abbr: Any, *, league: str = "nba") -> str:
    s = str(abbr or "").strip().upper()
    aliases = get_league_config(league)["aliases"]
    return aliases.get(s, s)


def normalize_pos_bucket(pos: Any) -> str:
    s = str(pos or "").strip().upper()
    return POS_BUCKET_MAP.get(s, "F")


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in kilometers between two lat/lon points."""
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp * 0.5) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl * 0.5) ** 2
    return 2.0 * r * math.asin(min(1.0, math.sqrt(max(0.0, a))))


def arena_info(
    team_abbr: str,
    *,
    neutral_city: str | None = None,
    league: str = "nba",
) -> tuple[float, float, float, float]:
    """Return (lat, lon, elevation_m, tz_offset) for the game venue."""
    if neutral_city:
        nc = str(neutral_city).strip().lower()
        if nc in NEUTRAL_CITY_COORDS:
            return NEUTRAL_CITY_COORDS[nc]
    t = normalize_team_abbr(team_abbr, league=league)
    reg = WNBA_ARENA_REGISTRY if str(league).lower() == "wnba" else ARENA_REGISTRY
    return reg.get(t, (39.0, -95.0, 150.0, -6.0))


def _dean_oliver_poss(fga: pd.Series, fta: pd.Series, oreb: pd.Series, tov: pd.Series) -> pd.Series:
    """Standard Dean Oliver possession estimate: FGA + 0.44 * FTA - OREB + TOV."""
    return (
        pd.to_numeric(fga, errors="coerce").fillna(0.0)
        + 0.44 * pd.to_numeric(fta, errors="coerce").fillna(0.0)
        - pd.to_numeric(oreb, errors="coerce").fillna(0.0)
        + pd.to_numeric(tov, errors="coerce").fillna(0.0)
    )


def clean_schedule(schedule: pd.DataFrame | None, *, league: str = "nba") -> pd.DataFrame:
    """Extract per-game schedule metadata (OT periods, neutral site, city, playoffs/play-in)."""
    lcfg = get_league_config(league)
    reg_min = float(lcfg["reg_minutes"])
    if schedule is None or schedule.empty:
        return pd.DataFrame(columns=[
            "game_id", "game_minutes", "neutral_site", "venue_city",
            "is_playoffs", "is_play_in", "is_nba_cup",
        ])
    sc = schedule.copy()
    sc["game_id"] = sc["game_id"].astype(str)
    sc = sc.drop_duplicates("game_id")
    period = pd.to_numeric(sc["status_period"], errors="coerce") if "status_period" in sc.columns else pd.Series(4.0, index=sc.index)
    ot_periods = np.where(period >= 4.0, period - 4.0, 0.0)
    sc["game_minutes"] = reg_min + 5.0 * ot_periods
    sc["neutral_site"] = sc["neutral_site"].fillna(False).astype(bool) if "neutral_site" in sc.columns else False
    sc["venue_city"] = sc["venue_address_city"].fillna("").astype(str) if "venue_address_city" in sc.columns else ""
    st = pd.to_numeric(sc["season_type"], errors="coerce").fillna(2) if "season_type" in sc.columns else pd.Series(2, index=sc.index)
    sc["is_playoffs"] = (st == 3).astype(float)
    sc["is_play_in"] = (st == 5).astype(float)
    nh = sc["notes_headline"].fillna("").astype(str) if "notes_headline" in sc.columns else pd.Series("", index=sc.index)
    sc["is_nba_cup"] = nh.str.contains("NBA Cup|In-Season Tournament|Commissioner's Cup", case=False, regex=True).astype(float)
    return sc[["game_id", "game_minutes", "neutral_site", "venue_city", "is_playoffs", "is_play_in", "is_nba_cup"]]


def extract_schedule_day_events(
    schedule: pd.DataFrame | None,
    *,
    league: str = "nba",
) -> list[tuple[int, str, str, bool, str]]:
    """Return sorted ``(day_int, home_team, away_team, neutral_site, venue_city)`` tuples from ``schedule``.

    Used by ``match_model.py`` and ``player_props.py`` so live upcoming games still receive exact
    strictly-causal (< day_int) rest, B2B, 3-in-4, and Haversine travel features even when
    yesterday's completed boxscores have not yet synced into ``team_box`` / ``player_box``.
    Excludes postponed/canceled and exhibition games.
    """
    if schedule is None or schedule.empty or "game_date" not in schedule.columns:
        return []
    h_col = "home_abbreviation" if "home_abbreviation" in schedule.columns else ("home_team" if "home_team" in schedule.columns else None)
    a_col = "away_abbreviation" if "away_abbreviation" in schedule.columns else ("away_team" if "away_team" in schedule.columns else None)
    if h_col is None or a_col is None:
        return []

    lcfg = get_league_config(league)
    valid_teams = lcfg["teams"]
    sc = schedule.copy()
    if "game_id" in sc.columns:
        sc = sc.drop_duplicates("game_id")
    sc["gdate"] = pd.to_datetime(sc["game_date"], errors="coerce").dt.normalize()
    sc = sc[sc["gdate"].notna()].copy()
    if "season_type" in sc.columns:
        sc = sc[pd.to_numeric(sc["season_type"], errors="coerce").isin([2, 3, 5])].copy()
    if "status_type_name" in sc.columns:
        st_nm = sc["status_type_name"].fillna("").astype(str).str.upper()
        sc = sc[~st_nm.isin(["STATUS_POSTPONED", "STATUS_CANCELED", "STATUS_CANCELLED"])].copy()
    if sc.empty:
        return []

    ht_s = sc[h_col].map(lambda x: normalize_team_abbr(x, league=league))
    at_s = sc[a_col].map(lambda x: normalize_team_abbr(x, league=league))
    keep = ht_s.isin(valid_teams) & at_s.isin(valid_teams)
    if not bool(keep.any()):
        return []
    sc = sc.loc[keep].copy()
    ht_arr = ht_s.loc[keep].to_numpy()
    at_arr = at_s.loc[keep].to_numpy()
    days = sc["gdate"].to_numpy().astype("datetime64[D]").astype(np.int64)
    neuts = sc["neutral_site"].fillna(False).astype(bool).to_numpy() if "neutral_site" in sc.columns else np.zeros(len(sc), dtype=bool)
    vcities = sc["venue_address_city"].fillna("").astype(str).to_numpy() if "venue_address_city" in sc.columns else np.full(len(sc), "", dtype=object)

    order = np.argsort(days, kind="mergesort")
    return [
        (int(days[i]), str(ht_arr[i]), str(at_arr[i]), bool(neuts[i]), str(vcities[i]))
        for i in order
    ]


def clean_team_box(
    team_box: pd.DataFrame,
    schedule: pd.DataFrame | None = None,
    *,
    league: str = "nba",
) -> pd.DataFrame:
    """Clean team boxscores to strict NBA/WNBA franchise games with Dean Oliver possessions & Four Factors."""
    lcfg = get_league_config(league)
    valid_teams = lcfg["teams"]
    reg_min = float(lcfg["reg_minutes"])

    tb = team_box.copy()
    tb["gdate"] = pd.to_datetime(tb["game_date"], errors="coerce").dt.normalize()
    tb = tb[tb["gdate"].notna()].copy()
    if "season_type" in tb.columns:
        tb = tb[pd.to_numeric(tb["season_type"], errors="coerce").isin([2, 3, 5])].copy()
    tb["game_id"] = tb["game_id"].astype(str)
    tb["team"] = tb["team_abbreviation"].map(lambda x: normalize_team_abbr(x, league=league))
    tb["opponent"] = tb["opponent_team_abbreviation"].map(lambda x: normalize_team_abbr(x, league=league))
    tb = tb[tb["team"].isin(valid_teams) & tb["opponent"].isin(valid_teams)].copy()

    num_cols = (
        "team_score", "opponent_team_score",
        "field_goals_made", "field_goals_attempted",
        "three_point_field_goals_made", "three_point_field_goals_attempted",
        "free_throws_made", "free_throws_attempted",
        "offensive_rebounds", "defensive_rebounds", "total_rebounds",
        "assists", "steals", "blocks", "turnovers", "total_turnovers", "fouls",
    )
    for c in num_cols:
        if c in tb.columns:
            tb[c] = pd.to_numeric(tb[c], errors="coerce")
        else:
            tb[c] = np.nan

    tb["tov_clean"] = tb["total_turnovers"].fillna(tb["turnovers"]).fillna(0.0)
    tb["team_poss_raw"] = _dean_oliver_poss(
        tb["field_goals_attempted"],
        tb["free_throws_attempted"],
        tb["offensive_rebounds"],
        tb["tov_clean"],
    )

    poss_lo = 55.0 if str(league).lower() == "wnba" else 75.0
    poss_game = tb.groupby("game_id")["team_poss_raw"].mean()
    tb["game_poss"] = tb["game_id"].map(poss_game).clip(lower=poss_lo, upper=145.0)

    if schedule is not None and not schedule.empty:
        sc_clean = clean_schedule(schedule, league=league)
        tb = tb.merge(sc_clean, on="game_id", how="left")
    else:
        tb["game_minutes"] = reg_min
        tb["neutral_site"] = False
        tb["venue_city"] = ""
        st = pd.to_numeric(tb["season_type"], errors="coerce").fillna(2) if "season_type" in tb.columns else pd.Series(2, index=tb.index)
        tb["is_playoffs"] = (st == 3).astype(float)
        tb["is_play_in"] = (st == 5).astype(float)
        tb["is_nba_cup"] = 0.0

    tb["game_minutes"] = tb["game_minutes"].fillna(reg_min).clip(lower=reg_min, upper=reg_min + 25.0)
    tb["neutral_site"] = tb["neutral_site"].fillna(False).astype(bool)
    tb["venue_city"] = tb["venue_city"].fillna("").astype(str)
    # Pace normalized to regulation length (48m NBA / 40m WNBA)
    tb["pace_48"] = tb["game_poss"] * (reg_min / tb["game_minutes"])

    fga = tb["field_goals_attempted"].clip(lower=1.0)
    fgm = tb["field_goals_made"].fillna(0.0)
    fg3m = tb["three_point_field_goals_made"].fillna(0.0)
    fg3a = tb["three_point_field_goals_attempted"].fillna(0.0)
    fta = tb["free_throws_attempted"].fillna(0.0)
    oreb = tb["offensive_rebounds"].fillna(0.0)

    tb["ortg"] = 100.0 * tb["team_score"] / tb["game_poss"]
    tb["drtg"] = 100.0 * tb["opponent_team_score"] / tb["game_poss"]
    tb["efg"] = (fgm + 0.5 * fg3m) / fga
    tb["tov_pct"] = tb["tov_clean"] / tb["game_poss"]
    tb["ftr"] = fta / fga
    tb["fg3_rate"] = fg3a / fga
    tb["fg3_pct"] = np.where(fg3a > 0.0, fg3m / np.maximum(1.0, fg3a), np.nan)

    opp_dreb_map = dict(zip(zip(tb["game_id"], tb["team"]), tb["defensive_rebounds"]))
    dreb_prior = 26.0 if str(league).lower() == "wnba" else 33.0
    opp_dreb = pd.Series(
        [opp_dreb_map.get((g, o), np.nan) for g, o in zip(tb["game_id"], tb["opponent"])],
        index=tb.index,
        dtype=np.float64,
    )
    tb["orb_pct"] = oreb / np.maximum(1.0, oreb + opp_dreb.fillna(dreb_prior))
    tb["is_home"] = (tb["team_home_away"].astype(str).str.lower() == "home").astype(float)
    tb = tb.dropna(subset=["team_score", "opponent_team_score"]).sort_values(["gdate", "game_id", "is_home"]).reset_index(drop=True)
    return tb


def clean_player_box(
    player_box: pd.DataFrame,
    schedule: pd.DataFrame | None = None,
    *,
    league: str = "nba",
) -> pd.DataFrame:
    """Clean player boxscores to strict NBA/WNBA franchise games with OT minutes normalization."""
    lcfg = get_league_config(league)
    valid_teams = lcfg["teams"]
    reg_min = float(lcfg["reg_minutes"])

    pb = player_box.copy()
    pb["gdate"] = pd.to_datetime(pb["game_date"], errors="coerce").dt.normalize()
    pb = pb[pb["gdate"].notna()].copy()
    if "season_type" in pb.columns:
        pb = pb[pd.to_numeric(pb["season_type"], errors="coerce").isin([2, 3, 5])].copy()
    pb["game_id"] = pb["game_id"].astype(str)
    pb = pb[pb["athlete_id"].notna()].copy()
    pb["athlete_id"] = pb["athlete_id"].astype(str).str.replace(r"\.0$", "", regex=True)
    pb["team"] = pb["team_abbreviation"].map(lambda x: normalize_team_abbr(x, league=league))
    pb["opponent"] = pb["opponent_team_abbreviation"].map(lambda x: normalize_team_abbr(x, league=league))
    pb = pb[pb["team"].isin(valid_teams) & pb["opponent"].isin(valid_teams)].copy()

    num_cols = (
        "minutes", "points", "rebounds", "offensive_rebounds", "defensive_rebounds",
        "assists", "steals", "blocks", "turnovers", "fouls", "plus_minus",
        "field_goals_made", "field_goals_attempted",
        "three_point_field_goals_made", "three_point_field_goals_attempted",
        "free_throws_made", "free_throws_attempted",
    )
    for c in num_cols:
        if c in pb.columns:
            pb[c] = pd.to_numeric(pb[c], errors="coerce").fillna(0.0)
        else:
            pb[c] = 0.0

    pb["fg3m"] = pb["three_point_field_goals_made"]
    pb["fg3a"] = pb["three_point_field_goals_attempted"]
    pb["fg2m"] = np.maximum(0.0, pb["field_goals_made"] - pb["fg3m"])
    pb["fg2a"] = np.maximum(0.0, pb["field_goals_attempted"] - pb["fg3a"])
    pb["pra"] = pb["points"] + pb["rebounds"] + pb["assists"]
    pb["usg_proxy"] = pb["field_goals_attempted"] + 0.44 * pb["free_throws_attempted"] + pb["turnovers"]
    pb["is_starter"] = pb["starter"].fillna(False).astype(bool).astype(float) if "starter" in pb.columns else 0.0
    pb["dnp"] = (
        pb["did_not_play"].fillna(False).astype(bool) | (pb["minutes"] <= 0.0)
        if "did_not_play" in pb.columns
        else (pb["minutes"] <= 0.0)
    )
    reason_s = pb["reason"].fillna("").astype(str).str.upper() if "reason" in pb.columns else pd.Series("", index=pb.index)
    pb["is_coach_dnp"] = pb["dnp"] & reason_s.str.contains("COACH", na=False)
    pb["is_injury_dnp"] = pb["dnp"] & (~pb["is_coach_dnp"])
    pb["is_home"] = (pb["home_away"].astype(str).str.lower() == "home").astype(float)
    pos_col = "athlete_position_abbreviation" if "athlete_position_abbreviation" in pb.columns else None
    pb["pos_bucket"] = pb[pos_col].map(normalize_pos_bucket) if pos_col else "F"
    st = pd.to_numeric(pb["season_type"], errors="coerce").fillna(2) if "season_type" in pb.columns else pd.Series(2, index=pb.index)
    pb["is_playoffs"] = (st == 3).astype(float)
    pb["is_play_in"] = (st == 5).astype(float)

    if schedule is not None and not schedule.empty:
        sc_clean = clean_schedule(schedule, league=league)[["game_id", "game_minutes", "neutral_site", "venue_city"]]
        pb = pb.merge(sc_clean, on="game_id", how="left")
    else:
        pb["game_minutes"] = np.nan
        pb["neutral_site"] = False
        pb["venue_city"] = ""

    tm_min_tot = pb.groupby(["game_id", "team"])["minutes"].transform("sum")
    ot_thresh = 5.0 * reg_min + 12.0
    inferred_gm = np.where(tm_min_tot > ot_thresh, np.round(tm_min_tot / 5.0), reg_min)
    pb["game_minutes"] = pb["game_minutes"].fillna(pd.Series(inferred_gm, index=pb.index)).clip(lower=reg_min, upper=reg_min + 25.0)
    pb["minutes_48"] = pb["minutes"] * (reg_min / pb["game_minutes"])

    pb = pb.drop_duplicates(subset=["game_id", "athlete_id"]).sort_values(["gdate", "game_id", "athlete_id"]).reset_index(drop=True)
    return pb
