"""Offline unit tests for swish's first-party ESPN & stats.nba.com scraper parsers and atomic merge."""
from __future__ import annotations

import datetime as dt
import pathlib

import numpy as np
import pandas as pd

from hoop_py.constants import clean_player_box, clean_team_box
from hoop_py.pbp import PBP_REQUIRED_COLS, prepare_pbp_events
from hoop_py.rapm import STINT_PBP_COLS
from hoop_py.scraper import (
    _merge_and_write_table,
    parse_espn_game_summary,
    parse_espn_scoreboard_events,
    parse_nba_hustle_payload,
    parse_nba_matchups_payload,
    parse_nba_referees_summary_v3,
)


def _sample_espn_summary(*, league: str = "nba") -> dict:
    h_abbr, a_abbr = ("DEN", "BOS") if league == "nba" else ("NYL", "MIN")
    clock_start = "12:00" if league == "nba" else "10:00"
    clock_mid = "11:40" if league == "nba" else "9:40"
    clock_late = "11:10" if league == "nba" else "9:10"
    return {
        "header": {
            "id": "401999001",
            "season": {"year": 2027, "type": 2},
            "competitions": [
                {
                    "id": "401999001",
                    "date": "2027-01-02T01:00:00Z",
                    "competitors": [
                        {"homeAway": "home", "score": "112", "winner": True, "team": {"id": "7", "abbreviation": h_abbr, "displayName": "Home Team"}},
                        {"homeAway": "away", "score": "104", "winner": False, "team": {"id": "2", "abbreviation": a_abbr, "displayName": "Away Team"}},
                    ],
                }
            ],
        },
        "gameInfo": {
            "officials": [
                {"fullName": "Tony Brothers"},
                {"fullName": "Natalie Sago"},
                {"fullName": "JB DeRosa"},
            ]
        },
        "boxscore": {
            "teams": [
                {
                    "team": {"id": "7", "abbreviation": h_abbr},
                    "statistics": [
                        {"name": "fieldGoalsMade-fieldGoalsAttempted", "displayValue": "42-86"},
                        {"name": "threePointFieldGoalsMade-threePointFieldGoalsAttempted", "displayValue": "14-35"},
                        {"name": "freeThrowsMade-freeThrowsAttempted", "displayValue": "14-18"},
                        {"name": "offensiveRebounds", "displayValue": "10"},
                        {"name": "defensiveRebounds", "displayValue": "34"},
                        {"name": "totalRebounds", "displayValue": "44"},
                        {"name": "assists", "displayValue": "28"},
                        {"name": "steals", "displayValue": "7"},
                        {"name": "blocks", "displayValue": "5"},
                        {"name": "turnovers", "displayValue": "11"},
                        {"name": "teamTurnovers", "displayValue": "1"},
                        {"name": "totalTurnovers", "displayValue": "12"},
                        {"name": "fouls", "displayValue": "18"},
                    ],
                },
                {
                    "team": {"id": "2", "abbreviation": a_abbr},
                    "statistics": [
                        {"name": "fieldGoalsMade-fieldGoalsAttempted", "displayValue": "38-84"},
                        {"name": "threePointFieldGoalsMade-threePointFieldGoalsAttempted", "displayValue": "12-34"},
                        {"name": "freeThrowsMade-freeThrowsAttempted", "displayValue": "16-20"},
                        {"name": "offensiveRebounds", "displayValue": "9"},
                        {"name": "defensiveRebounds", "displayValue": "31"},
                        {"name": "totalRebounds", "displayValue": "40"},
                        {"name": "assists", "displayValue": "24"},
                        {"name": "steals", "displayValue": "6"},
                        {"name": "blocks", "displayValue": "4"},
                        {"name": "turnovers", "displayValue": "13"},
                        {"name": "teamTurnovers", "displayValue": "0"},
                        {"name": "totalTurnovers", "displayValue": "13"},
                        {"name": "fouls", "displayValue": "19"},
                    ],
                },
            ],
            "players": [
                {
                    "team": {"id": "7", "abbreviation": h_abbr},
                    "statistics": [
                        {
                            "names": ["MIN", "FG", "3PT", "FT", "OREB", "DREB", "REB", "AST", "STL", "BLK", "TO", "PF", "+/-", "PTS"],
                            "athletes": [
                                {
                                    "athlete": {"id": "3112335", "displayName": "Nikola Jokic", "position": {"abbreviation": "C"}},
                                    "starter": True,
                                    "didNotPlay": False,
                                    "stats": ["36", "11-18", "2-5", "6-7", "3", "9", "12", "10", "1", "1", "2", "2", "+12", "30"],
                                },
                                {
                                    "athlete": {"id": "4065648", "displayName": "Bench Player", "position": {"abbreviation": "G"}},
                                    "starter": False,
                                    "didNotPlay": True,
                                    "reason": "Coach's Decision",
                                    "stats": [],
                                },
                            ],
                        }
                    ],
                },
                {
                    "team": {"id": "2", "abbreviation": a_abbr},
                    "statistics": [
                        {
                            "names": ["MIN", "FG", "3PT", "FT", "OREB", "DREB", "REB", "AST", "STL", "BLK", "TO", "PF", "+/-", "PTS"],
                            "athletes": [
                                {
                                    "athlete": {"id": "4065649", "displayName": "Jayson Tatum", "position": {"abbreviation": "F"}},
                                    "starter": True,
                                    "didNotPlay": False,
                                    "stats": ["38", "10-20", "4-10", "4-5", "1", "7", "8", "5", "1", "0", "3", "2", "-8", "28"],
                                },
                            ],
                        }
                    ],
                },
            ],
        },
        "plays": [
            {
                "sequenceNumber": "1",
                "period": {"number": 1},
                "clock": {"displayValue": clock_start},
                "type": {"id": "615", "text": "Jumpball"},
                "text": "Nikola Jokic vs. Jayson Tatum",
                "team": {"id": "7"},
                "homeScore": 0,
                "awayScore": 0,
                "scoringPlay": False,
                "shootingPlay": False,
                "participants": [{"athlete": {"id": "3112335"}}, {"athlete": {"id": "4065649"}}],
            },
            {
                "sequenceNumber": "2",
                "period": {"number": 1},
                "clock": {"displayValue": clock_mid},
                "type": {"id": "92", "text": "Jump Shot"},
                "text": "Nikola Jokic makes 26-foot three point jumper (Bench Player assists)",
                "team": {"id": "7"},
                "homeScore": 3,
                "awayScore": 0,
                "scoringPlay": True,
                "shootingPlay": True,
                "scoreValue": 3,
                "pointsAttempted": 3,
                "coordinate": {"x": 25, "y": 26},
                "participants": [{"athlete": {"id": "3112335"}}, {"athlete": {"id": "4065648"}}],
            },
            {
                "sequenceNumber": "3",
                "period": {"number": 1},
                "clock": {"displayValue": clock_late},
                "type": {"id": "64", "text": "Offensive Foul Turnover"},
                "text": "Jayson Tatum offensive foul turnover",
                "team": {"id": "2"},
                "homeScore": 3,
                "awayScore": 0,
                "scoringPlay": False,
                "shootingPlay": False,
                "participants": [{"athlete": {"id": "4065649"}}],
            },
            {
                "sequenceNumber": "4",
                "period": {"number": 1},
                "clock": {"displayValue": clock_late},
                "type": {"id": "584", "text": "Substitution"},
                "text": "Bench Player enters the game for Nikola Jokic",
                "team": {"id": "7"},
                "homeScore": 3,
                "awayScore": 0,
                "scoringPlay": False,
                "shootingPlay": False,
                "participants": [{"athlete": {"id": "4065648"}}, {"athlete": {"id": "3112335"}}],
            },
        ],
    }


def test_parse_espn_scoreboard_events():
    payload = {
        "events": [
            {
                "id": "401999001",
                "date": "2027-01-02T03:00:00Z",
                "season": {"year": 2027, "type": 2},
                "competitions": [
                    {
                        "date": "2027-01-02T03:00:00Z",
                        "neutralSite": False,
                        "playByPlayAvailable": True,
                        "venue": {"fullName": "Ball Arena", "address": {"city": "Denver", "state": "CO"}},
                        "status": {"period": 4, "type": {"name": "STATUS_FINAL", "state": "post", "completed": True, "description": "Final"}},
                        "competitors": [
                            {"homeAway": "home", "score": "112", "winner": True, "team": {"id": "7", "abbreviation": "DEN", "displayName": "Denver Nuggets"}},
                            {"homeAway": "away", "score": "104", "winner": False, "team": {"id": "2", "abbreviation": "BOS", "displayName": "Boston Celtics"}},
                        ],
                    }
                ],
            }
        ]
    }
    df = parse_espn_scoreboard_events(payload, league="nba")
    assert len(df) == 1
    assert int(df["game_id"].iloc[0]) == 401999001
    # 03:00 UTC on Jan 2 maps to Jan 1 US ET local game date
    assert df["game_date"].iloc[0] == dt.date(2027, 1, 1)
    assert bool(df["status_type_completed"].iloc[0]) is True


def test_parse_espn_game_summary_nba_and_wnba_pipeline_compat():
    for lg, exp_reg_sec in (("nba", 2880.0), ("wnba", 2400.0)):
        out = parse_espn_game_summary(_sample_espn_summary(league=lg), league=lg)
        tb, pb, pbp, off = out["team_box"], out["player_box"], out["pbp"], out["officials"]
        assert len(tb) == 2
        assert len(pb) == 3
        assert len(pbp) == 4
        assert len(off) == 3

        # Downstream swish cleaners & PBP preparation must run with zero missing columns
        ctb = clean_team_box(tb, league=lg)
        cpb = clean_player_box(pb, league=lg)
        assert len(ctb) == 2
        assert len(cpb) == 3
        for c in PBP_REQUIRED_COLS:
            assert c in pbp.columns, f"Missing PBP_REQUIRED_COLS col: {c}"
        for c in STINT_PBP_COLS:
            assert c in pbp.columns, f"Missing STINT_PBP_COLS col: {c}"

        # Clock normalization matches league regulation length
        assert pbp["start_game_seconds_remaining"].iloc[0] == exp_reg_sec
        # Jump ball winner/loser populated
        assert pbp["jump_ball_winner_player_id"].iloc[0] == 3112335.0
        assert pbp["jump_ball_loser_player_id"].iloc[0] == 4065649.0
        # Offensive Foul Turnover is a turnover, NOT double-counted as a foul
        assert bool(pbp["is_turnover"].iloc[2]) is True
        assert bool(pbp["is_foul"].iloc[2]) is False
        # Substitution parses sub_in / sub_out cleanly
        assert bool(pbp["is_substitution"].iloc[3]) is True
        assert pbp["sub_in_player_id"].iloc[3] == 4065648.0
        assert pbp["sub_out_player_id"].iloc[3] == 3112335.0

        prep = prepare_pbp_events(pbp, league=lg)
        assert len(prep) == 4


def test_parse_nba_hustle_matchups_and_referees_orientation():
    h_payload = {
        "boxScoreHustle": {
            "gameId": "0022600474",
            "homeTeam": {
                "teamId": 1610612743, "teamTricode": "DEN", "teamCity": "Denver",
                "players": [{
                    "personId": 203999, "firstName": "Nikola", "familyName": "Jokic", "position": "C", "comment": "",
                    "statistics": {
                        "minutes": "35:10", "points": 28, "contestedShots": 9, "contestedShots2pt": 6,
                        "contestedShots3pt": 3, "deflections": 4, "chargesDrawn": 0, "screenAssists": 5,
                        "screenAssistPoints": 11, "looseBallsRecoveredOffensive": 1, "looseBallsRecoveredDefensive": 2,
                        "looseBallsRecoveredTotal": 3, "offensiveBoxOuts": 1, "defensiveBoxOuts": 4,
                        "boxOutPlayerTeamRebounds": 3, "boxOutPlayerRebounds": 2, "boxOuts": 5,
                    },
                }],
            },
            "awayTeam": {"teamId": 1610612738, "teamTricode": "BOS", "teamCity": "Boston", "players": []},
        }
    }
    df_h = parse_nba_hustle_payload(h_payload, season=2027, season_type_id="2")
    assert len(df_h) == 1
    assert df_h["game_id"].iloc[0] == "0022600474"
    assert df_h["contested_shots"].iloc[0] == 9.0
    assert df_h["deflections"].iloc[0] == 4

    # Verify outer=OFFENSE, inner=DEFENSE orientation in boxscorematchupsv3
    m_payload = {
        "boxScoreMatchups": {
            "gameId": "0022600474",
            "homeTeam": {
                "teamTricode": "DEN",
                "players": [{
                    "personId": 203999, "firstName": "Nikola", "familyName": "Jokic",
                    "matchups": [{
                        "personId": 201143, "firstName": "Al", "familyName": "Horford",
                        "statistics": {
                            "partialPossessions": 24.5, "playerPoints": 18, "teamPoints": 32,
                            "matchupAssists": 4, "matchupPotentialAssists": 7, "matchupTurnovers": 1,
                            "matchupBlocks": 1, "helpBlocks": 0, "switchesOn": 2,
                            "matchupFieldGoalsMade": 7, "matchupFieldGoalsAttempted": 12,
                            "matchupThreePointersMade": 2, "matchupThreePointersAttempted": 4,
                            "shootingFouls": 2,
                        },
                    }],
                }],
            },
            "awayTeam": {"teamTricode": "BOS", "players": []},
        }
    }
    df_mo, df_md = parse_nba_matchups_payload(m_payload, season=2027, gdate=pd.Timestamp("2026-12-30"))
    assert len(df_mo) == 1 and len(df_md) == 1
    assert int(df_mo["off_person_id"].iloc[0]) == 203999
    assert df_mo["m_pts"].iloc[0] == 18.0
    assert df_mo["pot_assists"].iloc[0] == 7.0
    assert int(df_md["def_person_id"].iloc[0]) == 201143
    assert df_md["pts_allowed"].iloc[0] == 18.0
    assert df_md["def_poss"].iloc[0] == 24.5

    ref_payload = {
        "boxScoreSummary": {
            "gameId": "0022600474",
            "homeTeam": {"teamId": 1610612743, "teamTricode": "DEN"},
            "awayTeam": {"teamId": 1610612738, "teamTricode": "BOS"},
            "officials": [
                {"personId": 1146, "name": "Tony Brothers", "jerseyNum": "25"},
                {"personId": 1155, "name": "Natalie Sago", "jerseyNum": "9"},
            ],
        }
    }
    df_r = parse_nba_referees_summary_v3(ref_payload, season=2027, game_date=dt.date(2026, 12, 30))
    assert len(df_r) == 2
    assert df_r["official_id"].tolist() == [1146, 1155]
    assert df_r["official_name"].tolist() == ["Tony Brothers", "Natalie Sago"]


def test_merge_and_write_table_harmonizes_mixed_dtypes_and_deduplicates(tmp_path: pathlib.Path):
    p = tmp_path / "player_box_2027.parquet"
    old_df = pd.DataFrame({
        "game_id": np.array([401909090], dtype=np.int32),
        "athlete_id": np.array([3112335], dtype=np.int64),
        "game_date": [dt.date(2026, 12, 31)],
        "plus_minus": ["+12"],  # legacy string object column
        "points": [30.0],
    })
    old_df.to_parquet(p, index=False)

    new_df = pd.DataFrame({
        "game_id": [401909090, 401910233],
        "athlete_id": [3112335, 3112335],
        "game_date": [dt.date(2026, 12, 31), dt.date(2027, 1, 1)],
        "plus_minus": [12.0, -4.0],  # float in newly scraped frame
        "points": [31.0, 25.0],
    })
    _merge_and_write_table(p, new_df, ["game_id", "athlete_id"])
    res = pd.read_parquet(p)
    assert len(res) == 2
    # Deduplicated keep='last' updated game 401909090 to 31.0
    assert float(res.loc[res["game_id"] == 401909090, "points"].iloc[0]) == 31.0
    assert set(res["game_id"].astype(int).tolist()) == {401909090, 401910233}


def test_shadow_clv_grader_and_release_staging(tmp_path: pathlib.Path):
    import importlib.util

    def _load_script(name: str, rel: str):
        p = pathlib.Path(__file__).resolve().parents[1] / rel
        spec = importlib.util.spec_from_file_location(name, p)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    audit_mod = _load_script("audit_shadow_clv", "scripts/audit_shadow_clv.py")
    pub_mod = _load_script("publish_swish_data_release", "scripts/publish_swish_data_release.py")

    # 1. Pure shadow grader test (checks open_earliest vs latest_pregame vs confirmed_t30 & excludes post-tipoff)
    records = [
        {
            "generated_at_utc": "2027-01-01T10:00:00Z",
            "model_version": "v9.6",
            "matches": [
                {"game_id": "401999001", "away_team": "BOS", "home_team": "DEN", "minutes_to_tipoff": 600.0, "lineups_confirmed": False, "pred_margin": 4.0, "pred_margin_sd": 13.0, "p_home_win": 0.62, "pred_total": 220.0},
            ],
            "player_points": [
                {"game_id": "401999001", "athlete_id": "3112335", "player_name": "Nikola Jokic", "team": "DEN", "minutes_to_tipoff": 600.0, "pred_minutes": 35.0, "pred_points": 26.0, "pred_points_sd": 7.0, "pred_pra": 48.0},
            ],
        },
        {
            "generated_at_utc": "2027-01-01T19:35:00Z",
            "model_version": "v9.6",
            "matches": [
                {"game_id": "401999001", "away_team": "BOS", "home_team": "DEN", "minutes_to_tipoff": 25.0, "lineups_confirmed": True, "pred_margin": 6.0, "pred_margin_sd": 12.5, "p_home_win": 0.68, "pred_total": 218.0},
            ],
            "player_points": [
                {"game_id": "401999001", "athlete_id": "3112335", "player_name": "Nikola Jokic", "team": "DEN", "minutes_to_tipoff": 25.0, "pred_minutes": 36.0, "pred_points": 28.0, "pred_points_sd": 7.0, "pred_pra": 50.0},
            ],
        },
        {
            "generated_at_utc": "2027-01-01T20:15:00Z",
            "model_version": "v9.6",
            "matches": [
                {"game_id": "401999001", "away_team": "BOS", "home_team": "DEN", "minutes_to_tipoff": -15.0, "lineups_confirmed": True, "pred_margin": 20.0, "pred_margin_sd": 12.0, "p_home_win": 0.99, "pred_total": 230.0},
            ],
            "player_points": [],
        },
    ]
    tb = pd.DataFrame([
        {"game_id": 401999001, "team_home_away": "home", "is_home": True, "team_score": 112, "opponent_team_score": 104},
        {"game_id": 401999001, "team_home_away": "away", "is_home": False, "team_score": 104, "opponent_team_score": 112},
    ])
    pb = pd.DataFrame([
        {"game_id": 401999001, "athlete_id": 3112335, "minutes": 36.0, "points": 30.0, "rebounds": 12.0, "assists": 10.0, "dnp": False},
    ])
    rep = audit_mod.grade_shadow_slate_log(records, tb, pb)
    assert rep["match_slices"]["open_earliest"]["margin_mae"] == 4.0  # |4 - 8|
    assert rep["match_slices"]["latest_pregame"]["margin_mae"] == 2.0  # |6 - 8| (post-tipoff -15m excluded!)
    assert rep["match_slices"]["confirmed_t30"]["n_settled"] == 1
    assert rep["player_slices"]["confirmed_t30"]["pts_mae"] == 2.0  # |28 - 30|

    # 2. Release staging test (filters multi-season tables to target season cleanly + writes manifest.json)
    cdir = tmp_path / "cache"
    sdir = tmp_path / "stage"
    cdir.mkdir()
    pd.DataFrame({"game_id": [1], "season": [2027], "game_date": [dt.date(2027, 1, 1)]}).to_parquet(cdir / "team_box_2027.parquet", index=False)
    pd.DataFrame({"game_id": ["00225", "00226"], "season": [2026, 2027], "game_date": ["2026-01-01", "2027-01-01"]}).to_parquet(cdir / "nba_team_game_logs_all.parquet", index=False)
    out_dir, man = pub_mod.stage_season_release_assets(league="nba", season=2027, cache_dir=cdir, stage_dir=sdir)
    assert (out_dir / "manifest.json").exists()
    gl_27 = pd.read_parquet(out_dir / "nba_team_game_logs_2027.parquet")
    assert len(gl_27) == 1 and int(gl_27["season"].iloc[0]) == 2027
    assert len(man["assets"]) == 2

