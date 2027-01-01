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
    "is_steal", "is_block", "is_foul", "foul_class", "is_shooting_foul", "is_offensive_foul",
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

# Fouls that do NOT increment a team's period defensive team-foul / bonus counter
NON_TEAM_FOUL_CLASSES: frozenset[str] = frozenset({
    "offensive",
    "charge",
    "technical",
    "double_technical",
    "defensive_three_seconds",
})


def _poisson_tail(lam: np.ndarray, k: np.ndarray) -> np.ndarray:
    """Exact smooth P(Pois(lam) >= k) for integer k >= 0 (vectorized, C^inf in lam, zero hard cliffs)."""
    lam_c = np.maximum(0.0, np.asarray(lam, dtype=np.float64))
    k_arr = np.asarray(k, dtype=np.float64)
    e = np.exp(-lam_c)
    cdf = np.zeros_like(lam_c)
    term = e.copy()
    for j in range(6):
        cdf = np.where(k_arr > j, cdf + term, cdf)
        term = term * lam_c / float(j + 1)
    return np.where(k_arr <= 0.0, 1.0, np.clip(1.0 - cdf, 0.0, 1.0))


def _extract_foul_class(df: pd.DataFrame) -> np.ndarray:
    """Return normalized lowercase foul_class string array with safe fallback when column is absent."""
    n = len(df)
    if "foul_class" in df.columns:
        return df["foul_class"].fillna("").astype(str).str.strip().str.lower().to_numpy()
    out = np.full(n, "", dtype=object)
    if "is_offensive_foul" in df.columns:
        off_m = df["is_offensive_foul"].fillna(False).astype(bool).to_numpy()
        out = np.where(off_m, "offensive", out)
    if "type_text" in df.columns:
        tt = df["type_text"].fillna("").astype(str).str.lower()
        out = np.where(tt.str.contains("technical", regex=False).to_numpy(), "technical", out)
        out = np.where(tt.str.contains("three second", regex=False).to_numpy(), "defensive_three_seconds", out)
    return out


def reconstruct_pre_event_foul_state(
    df: pd.DataFrame,
    *,
    league: str = "nba",
    eff_off: np.ndarray | None = None,
) -> pd.DataFrame:
    """Attach strictly pre-event period team fouls, last-2m fouls, bonus state & smooth Poisson bonus probability.

    Zero post-event leakage: every row ``i`` sees ONLY team fouls committed strictly BEFORE row ``i``.
    NBA & WNBA rules:
      - Regulation (``period <= 4``): in bonus when ``pre_fouls >= 4`` OR (``q_rem <= 120`` & ``pre_l2m >= 1``).
      - Overtime (``period > 4``): in bonus when ``pre_fouls >= 3`` OR (``q_rem <= 120`` & ``pre_l2m >= 1``).
    """
    lcfg = get_league_config(league)
    per_sec = float(lcfg["period_sec"])
    ot_sec = float(lcfg["ot_sec"])

    n = len(df)
    gids = df["game_id"].astype(str).to_numpy()
    periods = pd.to_numeric(df["period"], errors="coerce").fillna(1).to_numpy(dtype=np.int32)
    q_rem = pd.to_numeric(df["start_quarter_seconds_remaining"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    ht_id = pd.to_numeric(df["home_team_id"], errors="coerce").fillna(-1).to_numpy(dtype=np.int64)
    at_id = pd.to_numeric(df["away_team_id"], errors="coerce").fillna(-2).to_numpy(dtype=np.int64)
    tm_id = pd.to_numeric(df["team_id"], errors="coerce").fillna(-9).to_numpy(dtype=np.int64)
    off_id = pd.to_numeric(df["offense_team_id"], errors="coerce").fillna(-9).to_numpy(dtype=np.int64)
    if eff_off is None:
        eff_off_arr = np.where(off_id > 0, off_id, tm_id)
    else:
        eff_off_arr = np.asarray(eff_off, dtype=np.int64)

    is_foul = df["is_foul"].fillna(False).astype(bool).to_numpy() if "is_foul" in df.columns else np.zeros(n, dtype=bool)
    fclass = _extract_foul_class(df)
    tfp_raw = (
        pd.to_numeric(df["team_fouls_period"], errors="coerce").to_numpy(dtype=np.float64)
        if "team_fouls_period" in df.columns
        else np.full(n, np.nan, dtype=np.float64)
    )

    is_team_foul = is_foul & (~np.isin(fclass, list(NON_TEAM_FOUL_CLASSES)))
    is_home_tm = tm_id == ht_id
    is_away_tm = tm_id == at_id
    in_last2m = q_rem <= 120.0

    h_tf_pre = np.zeros(n, dtype=np.float64)
    a_tf_pre = np.zeros(n, dtype=np.float64)
    h_l2m_pre = np.zeros(n, dtype=np.float64)
    a_l2m_pre = np.zeros(n, dtype=np.float64)

    cur_g = None
    cur_p = -1
    hf = 0
    af = 0
    hl2 = 0
    al2 = 0

    for i in range(n):
        if gids[i] != cur_g or periods[i] != cur_p:
            cur_g = gids[i]
            cur_p = int(periods[i])
            hf = 0
            af = 0
            hl2 = 0
            al2 = 0
        # Emit strictly PRE-EVENT counts for row i BEFORE updating from row i
        h_tf_pre[i] = float(hf)
        a_tf_pre[i] = float(af)
        h_l2m_pre[i] = float(hl2)
        a_l2m_pre[i] = float(al2)

        if is_team_foul[i]:
            if is_home_tm[i]:
                hf = int(tfp_raw[i]) if np.isfinite(tfp_raw[i]) else (hf + 1)
                if in_last2m[i]:
                    hl2 += 1
            elif is_away_tm[i]:
                af = int(tfp_raw[i]) if np.isfinite(tfp_raw[i]) else (af + 1)
                if in_last2m[i]:
                    al2 += 1

    # Official NBA & WNBA bonus rule (strictly pre-event!)
    bonus_thresh = np.where(periods <= 4, 4.0, 3.0)
    h_in_bonus_pre = ((h_tf_pre >= bonus_thresh) | (in_last2m & (h_l2m_pre >= 1.0))).astype(np.float64)
    a_in_bonus_pre = ((a_tf_pre >= bonus_thresh) | (in_last2m & (a_l2m_pre >= 1.0))).astype(np.float64)

    h_ftb_pre = np.where(
        h_in_bonus_pre > 0.5,
        0.0,
        np.minimum(
            np.maximum(0.0, bonus_thresh - h_tf_pre),
            np.where(in_last2m, np.maximum(0.0, 1.0 - h_l2m_pre), 99.0),
        ),
    )
    a_ftb_pre = np.where(
        a_in_bonus_pre > 0.5,
        0.0,
        np.minimum(
            np.maximum(0.0, bonus_thresh - a_tf_pre),
            np.where(in_last2m, np.maximum(0.0, 1.0 - a_l2m_pre), 99.0),
        ),
    )

    q_frac_rem = np.where(
        periods <= 4,
        np.clip(q_rem / per_sec, 0.0, 1.0),
        np.clip(q_rem / ot_sec, 0.0, 1.0),
    )
    lam_reg_full = 4.2 * (per_sec / 720.0)
    lam_rem = np.where(periods <= 4, lam_reg_full * q_frac_rem, 2.2 * q_frac_rem)
    h_p_reach = _poisson_tail(lam_rem, h_ftb_pre)
    a_p_reach = _poisson_tail(lam_rem, a_ftb_pre)

    is_ho = eff_off_arr == ht_id
    is_ao = eff_off_arr == at_id

    def_in_bonus_pre = np.where(is_ho, a_in_bonus_pre, np.where(is_ao, h_in_bonus_pre, 0.0))
    def_ftb_pre = np.where(is_ho, a_ftb_pre, np.where(is_ao, h_ftb_pre, bonus_thresh))
    def_p_reach_bonus = np.where(is_ho, a_p_reach, np.where(is_ao, h_p_reach, 0.0))

    foul_cols = {
        "home_tf_pre": h_tf_pre,
        "away_tf_pre": a_tf_pre,
        "home_l2m_pre": h_l2m_pre,
        "away_l2m_pre": a_l2m_pre,
        "home_in_bonus_pre": h_in_bonus_pre,
        "away_in_bonus_pre": a_in_bonus_pre,
        "home_p_reach_bonus": h_p_reach,
        "away_p_reach_bonus": a_p_reach,
        "def_tf_pre": np.where(is_ho, a_tf_pre, np.where(is_ao, h_tf_pre, 0.0)),
        "off_tf_pre": np.where(is_ho, h_tf_pre, np.where(is_ao, a_tf_pre, 0.0)),
        "def_l2m_pre": np.where(is_ho, a_l2m_pre, np.where(is_ao, h_l2m_pre, 0.0)),
        "off_l2m_pre": np.where(is_ho, h_l2m_pre, np.where(is_ao, a_l2m_pre, 0.0)),
        "def_in_bonus_pre": def_in_bonus_pre,
        "off_in_bonus_pre": np.where(is_ho, h_in_bonus_pre, np.where(is_ao, a_in_bonus_pre, 0.0)),
        "def_ftb_pre": def_ftb_pre,
        "def_p_reach_bonus": def_p_reach_bonus,
        "def_bonus_time_rem": def_in_bonus_pre * q_frac_rem,
        "def_exp_bonus_time": def_p_reach_bonus * q_frac_rem,
        "def_ftb_x_qrem": def_ftb_pre * q_frac_rem,
    }
    drop_existing = [c for c in foul_cols if c in df.columns]
    base_df = df.drop(columns=drop_existing) if drop_existing else df
    return pd.concat([base_df, pd.DataFrame(foul_cols, index=df.index)], axis=1)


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

    # Possession team IDs & orphaned pre-FT defensive foul hygiene repair:
    # In sportsdataverse-data PBP, when a possession begins after a made FG/FT and the first
    # event is a defensive foul (shooting or bonus), the foul row is stamped with the PREVIOUS
    # possession_number while FT 1-of-2 starts the NEW possession_number. Re-assigning those
    # orphaned defensive fouls onto their true FT possession ensures every possession starts
    # strictly pre-foul with zero post-foul leakage.
    ht_id = pd.to_numeric(df["home_team_id"], errors="coerce").fillna(-1).to_numpy(dtype=np.int64)
    at_id = pd.to_numeric(df["away_team_id"], errors="coerce").fillna(-2).to_numpy(dtype=np.int64)
    off_id = pd.to_numeric(df["offense_team_id"], errors="coerce").fillna(-9).to_numpy(dtype=np.int64)
    tm_id = pd.to_numeric(df["team_id"], errors="coerce").fillna(-9).to_numpy(dtype=np.int64)
    eff_off = np.where(off_id > 0, off_id, tm_id).copy()
    pnum = pd.to_numeric(df["possession_number"], errors="coerce").fillna(-1).to_numpy(dtype=np.int64, copy=True)

    n = len(df)
    per_int = period.astype(np.int32)
    is_ft_arr = df["is_free_throw"].fillna(False).astype(bool).to_numpy() if "is_free_throw" in df.columns else np.zeros(n, dtype=bool)
    is_foul_arr = df["is_foul"].fillna(False).astype(bool).to_numpy() if "is_foul" in df.columns else np.zeros(n, dtype=bool)
    is_fg_arr = df["is_field_goal"].fillna(False).astype(bool).to_numpy() if "is_field_goal" in df.columns else np.zeros(n, dtype=bool)
    is_tov_arr = df["is_turnover"].fillna(False).astype(bool).to_numpy() if "is_turnover" in df.columns else np.zeros(n, dtype=bool)
    fclass_arr = _extract_foul_class(df)

    for i in range(1, n):
        if (
            is_ft_arr[i]
            and pnum[i] > 0
            and eff_off[i] > 0
            and gids[i] == gids[i - 1]
            and per_int[i] == per_int[i - 1]
            and pnum[i] != pnum[i - 1]
        ):
            for k in range(1, 4):
                j = i - k
                if j < 0 or gids[j] != gids[i] or per_int[j] != per_int[i]:
                    break
                if (
                    is_foul_arr[j]
                    and (fclass_arr[j] not in NON_TEAM_FOUL_CLASSES)
                    and tm_id[j] != eff_off[i]
                    and (tm_id[j] == ht_id[i] or tm_id[j] == at_id[i])
                ):
                    for m in range(j, i):
                        pnum[m] = pnum[i]
                        eff_off[m] = eff_off[i]
                    break
                if is_fg_arr[j] or is_tov_arr[j] or is_ft_arr[j]:
                    break

    df["possession_number"] = pnum
    home_poss_sign = np.where(eff_off == ht_id, 1.0, np.where(eff_off == at_id, -1.0, 0.0))
    df["home_poss_sign"] = home_poss_sign
    df["is_home_off"] = (home_poss_sign > 0.0).astype(np.float64)
    df["pre_margin_off"] = df["pre_margin_home"].to_numpy() * np.where(home_poss_sign != 0.0, home_poss_sign, 1.0)

    # Strictly pre-event period team fouls, last-2m bonus & smooth Poisson reach-bonus probability
    df = reconstruct_pre_event_foul_state(df, league=league, eff_off=eff_off)

    # Actual points scored on this play (always >= 0)
    sc_play = df["scoring_play"].fillna(False).astype(bool).to_numpy()
    sc_val = pd.to_numeric(df["score_value"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    play_pts = np.where(sc_play, np.maximum(0.0, sc_val), 0.0)
    # Assign play points to offensive team (signed: + if scored by offense_team_id)
    play_pts_off = np.where((tm_id == eff_off) | (off_id <= 0), play_pts, 0.0)
    df["play_pts"] = play_pts
    df["play_pts_off"] = play_pts_off

    # Exact remaining points scored by offense in this (game_id, possession_number) from play i onward!
    # Reverse cumsum within each (game_id, possession_number) in O(N) NumPy!
    poss_pts_rem = np.zeros(n, dtype=np.float64)
    is_poss_start = np.zeros(n, dtype=np.float64)
    acc = 0.0
    for i in range(n - 1, -1, -1):
        if i == n - 1 or gids[i] != gids[i + 1] or pnum[i] != pnum[i + 1] or pnum[i] < 0:
            acc = play_pts_off[i]
        else:
            acc += play_pts_off[i]
        poss_pts_rem[i] = acc
    for i in range(n):
        if pnum[i] > 0 and (i == 0 or gids[i] != gids[i - 1] or pnum[i] != pnum[i - 1]):
            is_poss_start[i] = 1.0
    df["poss_pts_remaining"] = np.clip(poss_pts_rem, 0.0, 6.0)
    df["is_poss_start"] = is_poss_start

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
        "is_steal", "is_block", "is_foul", "foul_class", "is_shooting_foul", "is_offensive_foul",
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
