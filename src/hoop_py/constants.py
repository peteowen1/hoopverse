"""Canonical NBA constants, 30-arena geo/altitude registry, and clean boxscore utilities."""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

# Canonical ESPN abbreviations used by sportsdataverse-data NBA parquets
NBA_30: frozenset[str] = frozenset({
    "ATL", "BKN", "BOS", "CHA", "CHI", "CLE", "DAL", "DEN", "DET", "GS",
    "HOU", "IND", "LAC", "LAL", "MEM", "MIA", "MIL", "MIN", "NO", "NY",
    "OKC", "ORL", "PHI", "PHX", "POR", "SA", "SAC", "TOR", "UTAH", "WSH",
})

TEAM_ALIASES: dict[str, str] = {
    "GSW": "GS",
    "NOP": "NO",
    "NOH": "NO",
    "NOK": "NO",
    "NYK": "NY",
    "SAS": "SA",
    "UTA": "UTAH",
    "WAS": "WSH",
    "BRK": "BKN",
    "NJN": "BKN",
    "CHO": "CHA",
    "CHH": "CHA",
    "PHO": "PHX",
    "SEA": "OKC",
    "VAN": "MEM",
}

HIGH_ALTITUDE_TEAMS: frozenset[str] = frozenset({"DEN", "UTAH"})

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

# Neutral-site international / Las Vegas NBA Cup venues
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


def normalize_team_abbr(abbr: Any) -> str:
    s = str(abbr or "").strip().upper()
    return TEAM_ALIASES.get(s, s)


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


def arena_info(team_abbr: str, *, neutral_city: str | None = None) -> tuple[float, float, float, float]:
    """Return (lat, lon, elevation_m, tz_offset) for the game venue."""
    if neutral_city:
        nc = str(neutral_city).strip().lower()
        if nc in NEUTRAL_CITY_COORDS:
            return NEUTRAL_CITY_COORDS[nc]
    t = normalize_team_abbr(team_abbr)
    return ARENA_REGISTRY.get(t, (39.0, -95.0, 150.0, -6.0))


def _dean_oliver_poss(fga: pd.Series, fta: pd.Series, oreb: pd.Series, tov: pd.Series) -> pd.Series:
    """Standard Dean Oliver possession estimate: FGA + 0.44 * FTA - OREB + TOV."""
    return (
        pd.to_numeric(fga, errors="coerce").fillna(0.0)
        + 0.44 * pd.to_numeric(fta, errors="coerce").fillna(0.0)
        - pd.to_numeric(oreb, errors="coerce").fillna(0.0)
        + pd.to_numeric(tov, errors="coerce").fillna(0.0)
    )


def clean_schedule(schedule: pd.DataFrame | None) -> pd.DataFrame:
    """Extract per-game schedule metadata (OT periods, neutral site, city, playoffs/play-in)."""
    if schedule is None or schedule.empty:
        return pd.DataFrame(columns=[
            "game_id", "game_minutes", "neutral_site", "venue_city",
            "is_playoffs", "is_play_in", "is_nba_cup",
        ])
    sc = schedule.copy()
    sc["game_id"] = sc["game_id"].astype(str)
    sc = sc.drop_duplicates("game_id")
    period = pd.to_numeric(sc["status_period"], errors="coerce") if "status_period" in sc.columns else pd.Series(4.0, index=sc.index)
    # Completed games have period >= 4 (4 = regulation 48 min, 5 = 1OT 53 min, ...)
    ot_periods = np.where(period >= 4.0, period - 4.0, 0.0)
    sc["game_minutes"] = 48.0 + 5.0 * ot_periods
    sc["neutral_site"] = sc["neutral_site"].fillna(False).astype(bool) if "neutral_site" in sc.columns else False
    sc["venue_city"] = sc["venue_address_city"].fillna("").astype(str) if "venue_address_city" in sc.columns else ""
    st = pd.to_numeric(sc["season_type"], errors="coerce").fillna(2) if "season_type" in sc.columns else pd.Series(2, index=sc.index)
    sc["is_playoffs"] = (st == 3).astype(float)
    sc["is_play_in"] = (st == 5).astype(float)
    nh = sc["notes_headline"].fillna("").astype(str) if "notes_headline" in sc.columns else pd.Series("", index=sc.index)
    sc["is_nba_cup"] = nh.str.contains("NBA Cup|In-Season Tournament", case=False, regex=True).astype(float)
    return sc[["game_id", "game_minutes", "neutral_site", "venue_city", "is_playoffs", "is_play_in", "is_nba_cup"]]


def clean_team_box(
    team_box: pd.DataFrame,
    schedule: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Clean team boxscores to strict NBA-30 games (regular season, play-in, playoffs)
    with exact team+opponent averaged Dean Oliver possessions, 48-min pace, and Four Factors.
    """
    tb = team_box.copy()
    tb["gdate"] = pd.to_datetime(tb["game_date"], errors="coerce").dt.normalize()
    tb = tb[tb["gdate"].notna()].copy()
    if "season_type" in tb.columns:
        tb = tb[pd.to_numeric(tb["season_type"], errors="coerce").isin([2, 3, 5])].copy()
    tb["game_id"] = tb["game_id"].astype(str)
    tb["team"] = tb["team_abbreviation"].map(normalize_team_abbr)
    tb["opponent"] = tb["opponent_team_abbreviation"].map(normalize_team_abbr)
    # Exclude All-Star / Rising Stars / exhibition games strictly
    tb = tb[tb["team"].isin(NBA_30) & tb["opponent"].isin(NBA_30)].copy()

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

    tov_col = tb["total_turnovers"].fillna(tb["turnovers"]).fillna(0.0)
    tb["tov_clean"] = tov_col
    tb["team_poss_raw"] = _dean_oliver_poss(
        tb["field_goals_attempted"],
        tb["free_throws_attempted"],
        tb["offensive_rebounds"],
        tb["tov_clean"],
    )

    # Average both teams' possession estimates per game_id for clean symmetric pace
    poss_game = tb.groupby("game_id")["team_poss_raw"].mean()
    tb["game_poss"] = tb["game_id"].map(poss_game).clip(lower=75.0, upper=145.0)

    # Merge schedule metadata (OT minutes, neutral_site, playoffs)
    if schedule is not None and not schedule.empty:
        sc_clean = clean_schedule(schedule)
        tb = tb.merge(sc_clean, on="game_id", how="left")
    else:
        tb["game_minutes"] = 48.0
        tb["neutral_site"] = False
        tb["venue_city"] = ""
        st = pd.to_numeric(tb["season_type"], errors="coerce").fillna(2) if "season_type" in tb.columns else pd.Series(2, index=tb.index)
        tb["is_playoffs"] = (st == 3).astype(float)
        tb["is_play_in"] = (st == 5).astype(float)
        tb["is_nba_cup"] = 0.0

    tb["game_minutes"] = tb["game_minutes"].fillna(48.0).clip(lower=48.0, upper=73.0)
    tb["neutral_site"] = tb["neutral_site"].fillna(False).astype(bool)
    tb["venue_city"] = tb["venue_city"].fillna("").astype(str)
    tb["pace_48"] = tb["game_poss"] * (48.0 / tb["game_minutes"])

    # Exact efficiency & Four Factors per team-game
    fga = tb["field_goals_attempted"].clip(lower=1.0)
    fgm = tb["field_goals_made"].fillna(0.0)
    fg3m = tb["three_point_field_goals_made"].fillna(0.0)
    fg3a = tb["three_point_field_goals_attempted"].fillna(0.0)
    fta = tb["free_throws_attempted"].fillna(0.0)
    oreb = tb["offensive_rebounds"].fillna(0.0)
    dreb = tb["defensive_rebounds"].fillna(0.0)

    tb["ortg"] = 100.0 * tb["team_score"] / tb["game_poss"]
    tb["drtg"] = 100.0 * tb["opponent_team_score"] / tb["game_poss"]
    tb["efg"] = (fgm + 0.5 * fg3m) / fga
    tb["tov_pct"] = tb["tov_clean"] / tb["game_poss"]
    tb["ftr"] = fta / fga
    tb["fg3_rate"] = fg3a / fga
    tb["fg3_pct"] = np.where(fg3a > 0.0, fg3m / np.maximum(1.0, fg3a), np.nan)

    # Opponent DREB needed for exact ORB% = OREB / (OREB + opp_DREB)
    opp_dreb_map = dict(zip(zip(tb["game_id"], tb["team"]), tb["defensive_rebounds"]))
    opp_dreb = pd.Series(
        [opp_dreb_map.get((g, o), np.nan) for g, o in zip(tb["game_id"], tb["opponent"])],
        index=tb.index,
        dtype=np.float64,
    )
    tb["orb_pct"] = oreb / np.maximum(1.0, oreb + opp_dreb.fillna(33.0))

    tb["is_home"] = (tb["team_home_away"].astype(str).str.lower() == "home").astype(float)
    tb = tb.dropna(subset=["team_score", "opponent_team_score"]).sort_values(["gdate", "game_id", "is_home"]).reset_index(drop=True)
    return tb


def clean_player_box(
    player_box: pd.DataFrame,
    schedule: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Clean player boxscores to strict NBA-30 games with OT minutes normalization and position buckets."""
    pb = player_box.copy()
    pb["gdate"] = pd.to_datetime(pb["game_date"], errors="coerce").dt.normalize()
    pb = pb[pb["gdate"].notna()].copy()
    if "season_type" in pb.columns:
        pb = pb[pd.to_numeric(pb["season_type"], errors="coerce").isin([2, 3, 5])].copy()
    pb["game_id"] = pb["game_id"].astype(str)
    pb = pb[pb["athlete_id"].notna()].copy()
    pb["athlete_id"] = pb["athlete_id"].astype(str)
    pb["team"] = pb["team_abbreviation"].map(normalize_team_abbr)
    pb["opponent"] = pb["opponent_team_abbreviation"].map(normalize_team_abbr)
    pb = pb[pb["team"].isin(NBA_30) & pb["opponent"].isin(NBA_30)].copy()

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

    # Infer exact game_minutes from schedule or team total player minutes (240 = 48, 265 = 53, 290 = 58)
    if schedule is not None and not schedule.empty:
        sc_clean = clean_schedule(schedule)[["game_id", "game_minutes", "neutral_site", "venue_city"]]
        pb = pb.merge(sc_clean, on="game_id", how="left")
    else:
        pb["game_minutes"] = np.nan
        pb["neutral_site"] = False
        pb["venue_city"] = ""

    # Fallback OT inference from sum(minutes)/5 for any game absent from schedule
    tm_min_tot = pb.groupby(["game_id", "team"])["minutes"].transform("sum")
    inferred_gm = np.where(tm_min_tot > 252.0, np.round(tm_min_tot / 5.0), 48.0)
    pb["game_minutes"] = pb["game_minutes"].fillna(pd.Series(inferred_gm, index=pb.index)).clip(lower=48.0, upper=73.0)
    pb["minutes_48"] = pb["minutes"] * (48.0 / pb["game_minutes"])

    pb = pb.drop_duplicates(subset=["game_id", "athlete_id"]).sort_values(["gdate", "game_id", "athlete_id"]).reset_index(drop=True)
    return pb
