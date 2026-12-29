"""Live NBA injury report fetcher and upcoming slate match + player-prop scorer.

Uses exact train/serve parity: upcoming games are appended as unplayed placeholder rows
strictly AFTER all completed historical games and scored through the identical causal
``ratings``, ``match_model``, and ``player_props`` feature builders!
"""
from __future__ import annotations

import datetime as dt
import re
from typing import Any

import numpy as np
import pandas as pd
import requests

from .constants import NBA_30, clean_player_box, normalize_team_abbr
from .match_model import (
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
OUT_STATUSES: frozenset[str] = frozenset({"OUT", "SUSPENSION", "SUSPENDED", "DOUBTFUL"})


def _norm_name(s: Any) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", str(s or "").lower())).strip()


def fetch_espn_nba_injuries(*, timeout: int = 20) -> pd.DataFrame:
    """Fetch current NBA injury report from ESPN's public JSON endpoint."""
    r = requests.get(
        ESPN_NBA_INJURIES_URL,
        headers={"User-Agent": "ITG-Hoopverse/2.0", "Accept": "application/json"},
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
            rows.append({
                "team": t_abbr,
                "athlete_id": aid,
                "player_name": name,
                "status": status,
                "detail": detail,
                "is_out": status in OUT_STATUSES,
            })
    cols = ["team", "athlete_id", "player_name", "status", "detail", "is_out"]
    return pd.DataFrame(rows, columns=cols)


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
        anchor = pd.Timestamp(dt.date.today()).normalize()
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
    as_of_date: str | pd.Timestamp | None = None,
    horizon_days: int = 2,
    mode: str = "pre_lineup",
    prop_config: NBAPropConfig | None = None,
    match_model: NBAMatchModel | None = None,
    prop_models: NBAPropModels | None = None,
) -> dict[str, Any]:
    """Score upcoming NBA matches and rotation player props with exact train/serve parity.

    Uses ``mode="pre_lineup"`` (T-24h) by default so unannounced starters use strictly causal
    ``starter_rate_fast`` rather than post-hoc boxscore starter flags.
    """
    upcoming = get_upcoming_nba_games(schedule, as_of_date=as_of_date, horizon_days=horizon_days)
    if upcoming.empty:
        return {
            "generated_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "mode": mode,
            "oos_proven": False,
            "n_matches": 0,
            "n_players": 0,
            "matches": [],
            "player_props": [],
        }

    # Parse injury exclusions (OUT / DOUBTFUL / SUSPENDED)
    out_aids: set[str] = set()
    out_team_names: set[tuple[str, str]] = set()
    inj_status_by_aid: dict[str, str] = {}
    inj_status_by_tn: dict[tuple[str, str], str] = {}
    if injuries_df is not None and not injuries_df.empty:
        for r in injuries_df.itertuples(index=False):
            t = normalize_team_abbr(getattr(r, "team", ""))
            aid = str(getattr(r, "athlete_id", "") or "").strip()
            nm = _norm_name(getattr(r, "player_name", ""))
            st = str(getattr(r, "status", "") or "").upper()
            is_out = bool(getattr(r, "is_out", st in OUT_STATUSES))
            if aid:
                inj_status_by_aid[aid] = st
                if is_out:
                    out_aids.add(aid)
            if t and nm:
                inj_status_by_tn[(t, nm)] = st
                if is_out:
                    out_team_names.add((t, nm))

    # Build recent active roster pool per team from last 8 completed games in player_box
    pb_hist = clean_player_box(player_box, schedule=schedule)
    max_hist_date = pb_hist["gdate"].max()
    # Restrict upcoming to strictly after max historical game_date (never collide with completed games!)
    upcoming = upcoming[upcoming["gdate"] > max_hist_date].copy()
    if upcoming.empty:
        # Allow scoring on earliest uncompleted date if it equals max_hist_date for late-night games
        upcoming = get_upcoming_nba_games(schedule, as_of_date=as_of_date, horizon_days=horizon_days)
        hist_gids = set(pb_hist["game_id"].astype(str))
        upcoming = upcoming[~upcoming["game_id"].isin(hist_gids)].copy()

    if upcoming.empty:
        return {
            "generated_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "mode": mode,
            "oos_proven": False,
            "n_matches": 0,
            "n_players": 0,
            "matches": [],
            "player_props": [],
        }

    # Determine each team's recent rotation (active in team's last 8 games)
    tm_recent_players: dict[str, pd.DataFrame] = {}
    for team, grp in pb_hist[~pb_hist["dnp"]].groupby("team"):
        last_gids = set(grp.sort_values("gdate")["game_id"].drop_duplicates().tail(8))
        sub = grp[grp["game_id"].isin(last_gids)].sort_values("gdate").groupby("athlete_id").tail(1)
        tm_recent_players[str(team)] = sub[["athlete_id", "athlete_display_name", "athlete_position_abbreviation"]].copy()

    # Create synthetic placeholder rows for upcoming games (strictly zero-outcome rows AFTER history)
    fut_tb_rows: list[dict[str, Any]] = []
    fut_pb_rows: list[dict[str, Any]] = []
    up_meta: dict[str, dict[str, Any]] = {}

    for r in upcoming.itertuples(index=False):
        gid = str(r.game_id)
        szn = int(getattr(r, "season", 2027))
        st_type = int(pd.to_numeric(getattr(r, "season_type", 2), errors="coerce") or 2)
        gdate = pd.Timestamp(r.gdate)
        ht = str(r.home_team)
        at = str(r.away_team)
        up_meta[gid] = {
            "game_id": gid,
            "game_date": str(gdate.date()),
            "game_date_time": str(getattr(r, "game_date_time", "") or ""),
            "home_team": ht,
            "away_team": at,
            "neutral_site": bool(getattr(r, "neutral_site", False)),
            "venue_city": str(getattr(r, "venue_address_city", "") or ""),
        }
        # Two placeholder team_box rows (scores=0 so they are valid rows; emitted strictly BEFORE update!)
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
            for pr in roster_df.itertuples(index=False):
                aid = str(pr.athlete_id)
                pname = str(pr.athlete_display_name)
                pos = str(pr.athlete_position_abbreviation)
                is_out = (aid in out_aids) or ((ta, _norm_name(pname)) in out_team_names)
                fut_pb_rows.append({
                    "game_id": gid, "season": szn, "season_type": st_type, "game_date": gdate,
                    "athlete_id": aid, "athlete_display_name": pname,
                    "athlete_position_abbreviation": pos,
                    "team_abbreviation": ta, "opponent_team_abbreviation": oa, "home_away": ha,
                    "starter": False, "did_not_play": is_out,
                    "reason": "INJURY_REPORT" if is_out else "",
                    "minutes": 0.0 if is_out else 20.0,
                    "points": 0.0, "rebounds": 0.0, "offensive_rebounds": 0.0, "defensive_rebounds": 0.0,
                    "assists": 0.0, "steals": 0.0, "blocks": 0.0, "turnovers": 0.0, "fouls": 0.0,
                    "plus_minus": 0.0, "field_goals_made": 0.0, "field_goals_attempted": 0.0,
                    "three_point_field_goals_made": 0.0, "three_point_field_goals_attempted": 0.0,
                    "free_throws_made": 0.0, "free_throws_attempted": 0.0,
                })

    up_gids = set(up_meta.keys())
    # Keep upcoming strictly on dates AFTER history (or score single-day batch so placeholder outcomes never feed into future days)
    tb_aug = pd.concat([team_box, pd.DataFrame(fut_tb_rows)], ignore_index=True)
    pb_aug = pd.concat([player_box, pd.DataFrame(fut_pb_rows)], ignore_index=True)

    # IMPORTANT: build ratings on historical + upcoming; because placeholder games have zero outcomes,
    # filter to earliest upcoming date only if multi-day so placeholder rows never pollute day+1 state!
    first_up_date = upcoming["gdate"].min()
    tb_aug_1 = pd.concat(
        [team_box, pd.DataFrame([r for r in fut_tb_rows if r["game_date"] == first_up_date])],
        ignore_index=True,
    )
    pb_aug_1 = pd.concat(
        [player_box, pd.DataFrame([r for r in fut_pb_rows if r["game_date"] == first_up_date])],
        ignore_index=True,
    )
    up_gids_1 = {gid for gid, meta in up_meta.items() if pd.Timestamp(meta["game_date"]) == first_up_date}

    tr_all = build_causal_team_ratings(tb_aug_1, schedule=schedule)
    _, rost_all = build_causal_player_impact_and_roster(pb_aug_1, schedule=schedule)
    mdf_all = build_nba_match_features(tb_aug_1, schedule=schedule, team_ratings=tr_all, team_roster=rost_all)

    mdf_hist = mdf_all[~mdf_all["game_id"].isin(up_gids_1)].copy()
    mdf_up = mdf_all[mdf_all["game_id"].isin(up_gids_1)].copy()

    max_hist_szn = int(mdf_hist["season"].max())
    min_fit_szn = max(2017, max_hist_szn - 9)
    mm = (
        match_model
        if match_model is not None
        else fit_nba_match_model(mdf_hist, train_max_season=max_hist_szn, train_min_season=min_fit_szn)
    )
    mp_up_df = mm.predict_full(mdf_up)
    for c in mp_up_df.columns:
        mdf_up[c] = mp_up_df[c].to_numpy()

    # Build OOF match predictions for modern history + live match predictions for upcoming (zero lookahead!)
    mp_hist_oof = generate_oof_match_predictions(mdf_hist[mdf_hist["season"] >= min_fit_szn - 1])
    mp_combined = pd.concat(
        [
            mp_hist_oof,
            mdf_up[["game_id", "season", "gdate", "home_team", "away_team", "pred_total", "pred_total_sd", "pred_margin", "pred_margin_sd", "p_home_win"]],
        ],
        ignore_index=True,
    )

    feat_all = build_causal_nba_player_features(
        pb_aug_1,
        schedule=schedule,
        config=prop_config,
        team_ratings=tr_all,
        match_preds=mp_combined,
    )
    feat_hist = feat_all[~feat_all["game_id"].isin(up_gids_1)].copy()
    feat_up = feat_all[
        feat_all["game_id"].isin(up_gids_1)
        & (feat_all["n_prev_games"] >= 5)
        & (feat_all["min_ewma_slow"] >= 14.0)
    ].copy()

    pm = (
        prop_models
        if prop_models is not None
        else fit_nba_player_prop_models(
            feat_hist,
            train_max_season=max_hist_szn,
            train_min_season=min_fit_szn,
            config=prop_config,
            mode=mode,
        )
    )
    pred_up = pm.predict_frame(feat_up)
    for c in pred_up.columns:
        feat_up[c] = pred_up[c].to_numpy()

    # Format JSON payloads
    matches_out: list[dict[str, Any]] = []
    for r in mdf_up.itertuples(index=False):
        meta = up_meta[str(r.game_id)]
        matches_out.append({
            **meta,
            "pred_margin": round(float(r.pred_margin), 2),
            "pred_margin_sd": round(float(r.pred_margin_sd), 2),
            "p_home_win": round(float(r.p_home_win), 4),
            "p_away_win": round(1.0 - float(r.p_home_win), 4),
            "pred_total": round(float(r.pred_total), 2),
            "pred_total_sd": round(float(r.pred_total_sd), 2),
            "home_net_slow": round(float(r.h_net_slow), 2),
            "away_net_slow": round(float(r.a_net_slow), 2),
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
        istatus = inj_status_by_aid.get(aid) or inj_status_by_tn.get((ta, _norm_name(pname)), "ACTIVE")
        prop_cards: dict[str, Any] = {}
        for sp in NBA_PROPS:
            mu_v = float(getattr(r, f"pred_{sp}"))
            sd_v = float(getattr(r, f"pred_{sp}_sd"))
            head = pm.stat_heads[sp]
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
        props_out.append({
            "game_id": str(r.game_id),
            "game_date": up_meta[str(r.game_id)]["game_date"],
            "team": ta,
            "opponent": str(r.opponent),
            "is_home": bool(r.is_home > 0.5),
            "athlete_id": aid,
            "player_name": pname,
            "injury_status": istatus,
            "pred_minutes": round(float(r.pred_minutes), 2),
            "pred_minutes_sd": round(float(r.pred_minutes_sd), 2),
            "missing_team_min": round(float(r.missing_team_min), 1),
            "missing_same_pos_min": round(float(r.missing_same_pos_min), 1),
            "props": prop_cards,
            "oos_proven": False,
        })

    return {
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "slate_date": str(first_up_date.date()),
        "mode": mode,
        "oos_proven": False,
        "n_matches": len(matches_out),
        "n_players": len(props_out),
        "matches": matches_out,
        "player_props": props_out,
    }
