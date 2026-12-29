"""Zero-leakage NBA & WNBA Play-by-Play preprocessor, possession-value target & shot geometry builder.

Enforces strict pre-event frame discipline:
  - ``pre_home_score``, ``pre_away_score``, ``pre_margin_home`` are derived strictly from
    within-game previous play state (never post-event ``home_score`` / ``away_score``).
  - Opening play of every game is guaranteed ``0 - 0`` pre-event scoreboard.
  - Excludes All-Star / exhibition games via canonical ``NBA_30`` / ``WNBA_TEAMS`` filters.
  - Provides offline-only closing market spread extraction (never fed as model inputs).
"""
from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd

from .constants import get_league_config, normalize_team_abbr
from .ingest import load_league_pbp

PBP_REQUIRED_COLS: list[str] = [
    "game_id", "season", "season_type", "game_date", "order_index",
    "period", "start_quarter_seconds_remaining", "start_game_seconds_remaining",
    "home_team_id", "away_team_id", "home_team_abbrev", "away_team_abbrev",
    "team_id", "offense_team_id",
    "home_score", "away_score", "scoring_play", "score_value", "points_attempted",
    "is_field_goal", "is_made_shot", "is_missed_shot", "is_free_throw",
    "is_rebound", "is_offensive_rebound", "is_turnover", "is_live_ball_turnover",
    "is_steal", "is_block", "is_foul", "is_shooting_foul", "is_offensive_foul",
    "is_assisted", "is_blocked", "is_and_one",
    "is_transition", "is_putback", "is_ato", "is_second_chance_possession", "is_second_chance_play",
    "is_end_period_heave", "is_clutch", "is_garbage_time",
    "shot_distance", "shot_family", "coordinate_x_raw", "coordinate_y_raw",
    "is_driving", "is_pullup", "is_step_back", "is_floater", "is_turnaround",
    "is_fadeaway", "is_running", "is_cutting", "is_alley_oop", "is_tip",
    "is_bank", "is_reverse", "is_finger_roll",
    "possession_number", "chance_number", "possession_start_type", "seconds_into_possession",
    "team_fouls_period", "in_penalty", "ft_number", "ft_attempts",
    "shooter_player_id", "shooter_player_name",
    "assist_player_id", "assist_player_name",
    "block_player_id", "block_player_name",
    "steal_player_id", "steal_player_name",
    "turnover_player_id", "turnover_player_name",
    "foul_player_id", "foul_player_name",
    "rebound_player_id", "rebound_player_name",
    "type_text", "text",
]

POSS_START_MAP: dict[str, int] = {
    "after_def_rebound": 0,
    "after_made_fg": 1,
    "after_live_ball_turnover": 2,
    "after_made_ft": 3,
    "after_dead_ball_turnover": 4,
    "after_other_dead_ball": 5,
    "period_start": 6,
    "after_jump_ball": 7,
}

SHOT_FAMILY_MAP: dict[str, int] = {
    "jump_shot": 0,
    "layup": 1,
    "dunk": 2,
    "hook": 3,
    "tip": 4,
}


def prepare_pbp_events(
    pbp: pd.DataFrame,
    *,
    league: str = "nba",
) -> pd.DataFrame:
    """Clean PBP rows and attach strictly pre-event scoreboard, clock, shot geometry & possession outcomes."""
    lcfg = get_league_config(league)
    valid_teams = lcfg["teams"]
    reg_sec = float(lcfg["reg_sec"])
    per_sec = float(lcfg["period_sec"])
    ot_sec = float(lcfg["ot_sec"])

    df = pbp.copy()
    if "season_type" in df.columns:
        df = df[pd.to_numeric(df["season_type"], errors="coerce").isin([2, 3, 5])].copy()

    df["home_team"] = df["home_team_abbrev"].map(lambda x: normalize_team_abbr(x, league=league))
    df["away_team"] = df["away_team_abbrev"].map(lambda x: normalize_team_abbr(x, league=league))
    df = df[df["home_team"].isin(valid_teams) & df["away_team"].isin(valid_teams)].copy()
    df["game_id"] = df["game_id"].astype(str)
    df["gdate"] = pd.to_datetime(df["game_date"], errors="coerce").dt.normalize()
    df["order_index"] = pd.to_numeric(df["order_index"], errors="coerce").fillna(0).astype(np.int64)
    df = df.sort_values(["gdate", "game_id", "order_index"]).reset_index(drop=True)

    # Numeric coercion of scores & clock
    hs = pd.to_numeric(df["home_score"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    as_ = pd.to_numeric(df["away_score"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    gids = df["game_id"].to_numpy()

    # STRICT PRE-EVENT SCOREBOARD via within-game shift(1) (row 0 of every game is guaranteed 0 - 0!)
    same_game = np.concatenate(([False], gids[1:] == gids[:-1]))
    pre_hs = np.where(same_game, np.concatenate(([0.0], hs[:-1])), 0.0)
    pre_as = np.where(same_game, np.concatenate(([0.0], as_[:-1])), 0.0)

    df["pre_home_score"] = pre_hs
    df["pre_away_score"] = pre_as
    df["pre_margin_home"] = pre_hs - pre_as
    df["post_margin_home"] = hs - as_

    # Final game result (home_win = 1 if final_home > final_away)
    last_idx = np.flatnonzero(np.concatenate((gids[:-1] != gids[1:], [True])))
    fin_h_map = dict(zip(gids[last_idx], hs[last_idx]))
    fin_a_map = dict(zip(gids[last_idx], as_[last_idx]))
    fin_h = df["game_id"].map(fin_h_map).to_numpy(dtype=np.float64)
    fin_a = df["game_id"].map(fin_a_map).to_numpy(dtype=np.float64)
    df["final_home_score"] = fin_h
    df["final_away_score"] = fin_a
    df["home_win"] = (fin_h > fin_a).astype(np.float64)

    # Effective clock remaining (regulation 2880..0 NBA / 2400..0 WNBA; OT 300..0)
    period = pd.to_numeric(df["period"], errors="coerce").fillna(1).to_numpy(dtype=np.float64)
    q_rem = pd.to_numeric(df["start_quarter_seconds_remaining"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    is_ot = (period > 4.0).astype(np.float64)
    t_rem_eff = np.where(period <= 4.0, (4.0 - period) * per_sec + np.clip(q_rem, 0.0, per_sec), np.clip(q_rem, 0.0, ot_sec))
    df["period_num"] = period
    df["sec_rem_period"] = np.clip(q_rem, 0.0, per_sec)
    df["is_ot"] = is_ot
    df["t_rem_eff"] = np.clip(t_rem_eff, 0.0, reg_sec)
    df["reg_sec"] = reg_sec

    # Possession team sign: +1 home has ball, -1 away has ball, 0 neutral/jump/dead
    ht_id = pd.to_numeric(df["home_team_id"], errors="coerce").fillna(-1).to_numpy(dtype=np.float64)
    at_id = pd.to_numeric(df["away_team_id"], errors="coerce").fillna(-2).to_numpy(dtype=np.float64)
    off_id = pd.to_numeric(df["offense_team_id"], errors="coerce").fillna(-9).to_numpy(dtype=np.float64)
    tm_id = pd.to_numeric(df["team_id"], errors="coerce").fillna(-9).to_numpy(dtype=np.float64)
    eff_off = np.where(off_id > 0, off_id, tm_id)
    home_poss_sign = np.where(eff_off == ht_id, 1.0, np.where(eff_off == at_id, -1.0, 0.0))
    df["home_poss_sign"] = home_poss_sign
    df["is_home_off"] = (home_poss_sign > 0.0).astype(np.float64)
    df["pre_margin_off"] = df["pre_margin_home"].to_numpy() * np.where(home_poss_sign != 0.0, home_poss_sign, 1.0)

    # Actual points scored on this play (always >= 0)
    sc_play = df["scoring_play"].fillna(False).astype(bool).to_numpy()
    sc_val = pd.to_numeric(df["score_value"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    play_pts = np.where(sc_play, np.maximum(0.0, sc_val), 0.0)
    # Assign play points to offensive team (signed: + if scored by offense_team_id)
    play_pts_off = np.where((tm_id == eff_off) | (off_id <= 0), play_pts, 0.0)
    df["play_pts"] = play_pts
    df["play_pts_off"] = play_pts_off

    # Exact remaining points scored by offense in this (game_id, possession_number) from play i onward!
    pnum = pd.to_numeric(df["possession_number"], errors="coerce").fillna(-1).to_numpy(dtype=np.int64)
    # Reverse cumsum within each (game_id, possession_number) in O(N) NumPy!
    n = len(df)
    poss_pts_rem = np.zeros(n, dtype=np.float64)
    acc = 0.0
    for i in range(n - 1, -1, -1):
        if i == n - 1 or gids[i] != gids[i + 1] or pnum[i] != pnum[i + 1] or pnum[i] < 0:
            acc = play_pts_off[i]
        else:
            acc += play_pts_off[i]
        poss_pts_rem[i] = acc
    df["poss_pts_remaining"] = np.clip(poss_pts_rem, 0.0, 6.0)

    # Pre-release spatial shot geometry (100% pre-event!)
    xr = pd.to_numeric(df["coordinate_x_raw"], errors="coerce").fillna(25.0).to_numpy(dtype=np.float64)
    yr = pd.to_numeric(df["coordinate_y_raw"], errors="coerce").fillna(12.0).to_numpy(dtype=np.float64)
    dx = np.abs(xr - 25.0)
    dy = np.clip(yr, -5.0, 90.0)
    geo_dist = np.sqrt(dx * dx + np.maximum(0.0, dy) ** 2)
    sdist = pd.to_numeric(df["shot_distance"], errors="coerce").fillna(pd.Series(geo_dist, index=df.index)).to_numpy(dtype=np.float64)
    sdist = np.clip(sdist, 0.0, 90.0)
    pts_att = (
        pd.to_numeric(df["points_attempted"], errors="coerce")
        if "points_attempted" in df.columns
        else pd.Series(np.nan, index=df.index)
    )
    txt_3 = (
        df["text"].fillna("").astype(str).str.contains("three point|3-pt|3pt", case=False, regex=True)
        if "text" in df.columns
        else pd.Series(False, index=df.index)
    )
    is_three = np.where(pts_att.notna(), (pts_att >= 3.0), txt_3).astype(np.float64)

    df["shot_dist_clean"] = sdist
    df["shot_abs_x"] = dx
    df["shot_y"] = dy
    df["shot_angle"] = np.arctan2(dx, np.maximum(0.5, dy))
    df["is_three"] = is_three
    df["is_corner_3"] = ((is_three > 0.5) & (dy <= 10.5)).astype(np.float64)
    df["is_rim"] = (sdist <= 4.5).astype(np.float64)
    df["is_paint_non_rim"] = ((sdist > 4.5) & (sdist <= 11.0) & (dx <= 8.5)).astype(np.float64)
    df["shot_zone"] = np.where(
        is_three > 0.5,
        np.where(dy <= 10.5, 4, 3),  # 4=corner_3, 3=above_break_3
        np.where(sdist <= 4.5, 0, np.where((sdist <= 11.0) & (dx <= 8.5), 1, 2)),  # 0=rim, 1=paint, 2=mid
    )

    # Encoded categoricals & strictly pre-event context flags
    df["poss_start_code"] = df["possession_start_type"].map(POSS_START_MAP).fillna(5).astype(np.int32)
    df["shot_family_code"] = df["shot_family"].map(SHOT_FAMILY_MAP).fillna(0).astype(np.int32)
    df["sec_into_poss"] = pd.to_numeric(df["seconds_into_possession"], errors="coerce").fillna(8.0).clip(0.0, 24.0)
    df["chance_num"] = pd.to_numeric(df["chance_number"], errors="coerce").fillna(1.0).clip(1.0, 4.0)
    df["team_fouls_q"] = pd.to_numeric(df["team_fouls_period"], errors="coerce").fillna(2.0).clip(0.0, 8.0)

    bool_cols = (
        "is_field_goal", "is_made_shot", "is_missed_shot", "is_free_throw",
        "is_rebound", "is_offensive_rebound", "is_turnover", "is_live_ball_turnover",
        "is_steal", "is_block", "is_foul", "is_shooting_foul", "is_offensive_foul",
        "is_assisted", "is_blocked", "is_and_one",
        "is_transition", "is_putback", "is_ato", "is_second_chance_possession", "is_second_chance_play",
        "is_end_period_heave", "in_penalty",
        "is_driving", "is_pullup", "is_step_back", "is_floater", "is_turnaround",
        "is_fadeaway", "is_running", "is_cutting", "is_alley_oop", "is_tip",
        "is_bank", "is_reverse", "is_finger_roll",
    )
    for c in bool_cols:
        if c in df.columns:
            df[c] = df[c].fillna(False).astype(bool).astype(np.float64)
        else:
            df[c] = 0.0

    # Clean player ID strings
    for id_col in (
        "shooter_player_id", "assist_player_id", "block_player_id",
        "steal_player_id", "turnover_player_id", "foul_player_id", "rebound_player_id",
    ):
        if id_col in df.columns:
            s = df[id_col]
            df[id_col] = np.where(s.notna(), s.astype(str).str.replace(r"\.0$", "", regex=True), "")
        else:
            df[id_col] = ""

    return df


def load_prepared_pbp(
    league: str = "nba",
    seasons: Iterable[int] | None = None,
) -> pd.DataFrame:
    """Load and prepare NBA or WNBA play-by-play data with strict pre-event framing."""
    raw = load_league_pbp(league, seasons=seasons, columns=PBP_REQUIRED_COLS)
    return prepare_pbp_events(raw, league=league)


def load_offline_closing_spreads(
    league: str = "nba",
    seasons: Iterable[int] | None = None,
) -> pd.DataFrame:
    """Load ESPN closing home_team_spread strictly for OFFLINE market-benchmarking (NEVER model inputs!)."""
    raw = load_league_pbp(
        league,
        seasons=seasons,
        columns=["game_id", "season", "game_date", "home_team_abbrev", "away_team_abbrev", "game_spread_available", "home_team_spread"],
    )
    df = raw.drop_duplicates("game_id").copy()
    avail = df["game_spread_available"].fillna(False).astype(bool)
    df = df[avail].copy()
    df["game_id"] = df["game_id"].astype(str)
    # ESPN home_team_spread convention: positive = home favored by X pts (verify sign vs actual margin!)
    df["market_home_spread"] = pd.to_numeric(df["home_team_spread"], errors="coerce")
    df = df.dropna(subset=["market_home_spread"]).reset_index(drop=True)
    return df[["game_id", "season", "game_date", "home_team_abbrev", "away_team_abbrev", "market_home_spread"]]
