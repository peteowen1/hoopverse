"""Strictly causal NBA Match Model v2: Spread, Total, Moneyline & Heteroscedastic Uncertainty.

Domain-physics architecture:
  1. Two-horizon opponent-adjusted Team Ridge ratings (ORtg, DRtg, Net, Pace per 48 min,
     Four Factors eFG%/TOV%/ORB%/FTr, 3P-luck reversion, and posterior epistemic SE).
  2. Strictly causal Player Impact aggregation (active roster strength, missing star/rotation
     impact, and lineup continuity from ``ratings.build_causal_player_impact_and_roster``).
  3. Geographic schedule physics (Haversine travel distance from prior game venue, rest days,
     back-to-back, 3-in-4, Denver/Utah altitude, neutral site, and playoff context).
  4. Strict orientation symmetry: antisymmetric zero-intercept margin head (so neutral-site
     equal teams predict exact 0.0 margin and 50.0% win prob) + symmetric total head.
  5. Heteroscedastic margin variance head + calibrated Win/Spread/Total probabilities.

100% market-free: zero bookmaker or Betfair prices enter features or training.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.special import expit
from scipy.stats import norm
from sklearn.linear_model import HuberRegressor

from .constants import (
    HIGH_ALTITUDE_TEAMS,
    arena_info,
    clean_team_box,
    extract_schedule_day_events,
    get_league_config,
    haversine_km,
)
from .ratings import (
    TeamRatingConfig,
    build_causal_player_impact_and_roster,
    build_causal_team_ratings,
)

NBA_MARGIN_FEATS: tuple[str, ...] = (
    "hca_flag",
    "hca_playoffs",
    "phys_margin_slow",
    "phys_margin_fast",
    "efg_net_diff",
    "tov_net_diff",
    "orb_net_diff",
    "ftr_net_diff",
    "fg3_luck_off_diff",
    "fg3_luck_def_diff",
    "b2b_diff",
    "g3in4_diff",
    "rest_diff",
    "travel_log_diff",
    "away_at_altitude",
    "away_b2b_altitude",
    "roster_imp_diff",
    "miss_imp_diff",
    "miss_star_diff",
    "miss_min_diff",
    "cont_diff",
    "xrapm_net_diff",
    "xrapm_off_diff",
    "xrapm_def_diff",
    "miss_xrapm_diff",
    "miss_xrapm_star_diff",
)

NBA_TOTAL_FEATS: tuple[str, ...] = (
    "phys_tot_fast_minus_slow",
    "exp_pace_slow",
    "exp_pace_fast",
    "efg_sum",
    "tov_sum",
    "orb_sum",
    "ftr_sum",
    "fg3_luck_sum",
    "b2b_sum",
    "g3in4_sum",
    "is_playoffs",
    "is_play_in",
    "venue_elev_km",
    "roster_imp_sum",
    "miss_imp_sum",
    "xrapm_tot_net_sum",
    "ref_tot_pts_oe",
    "ref_fta_oe",
    "ref_pf_oe",
)

NBA_MARGIN_SD_FEATS: tuple[str, ...] = (
    "exp_pace_slow",
    "rating_se_sum",
    "miss_imp_sum",
    "is_playoffs",
)

# Legacy alias retained for backward compatibility with callers inspecting feature lists
NBA_MATCH_FEATS: tuple[str, ...] = NBA_MARGIN_FEATS

# Wave 4 pre-holdout-fitted (<=2024) Betfair line calibration scales & honest T-60m window
DEFAULT_SPREAD_CAL_SCALE: float = 1.35
DEFAULT_TOTAL_CAL_SCALE: float = 1.35
DEFAULT_HONEST_T60_MIN_SEASON: int = 2020
_UNSET: Any = object()


def _resolve_cal_scale(
    explicit_scale: float | None,
    model: NBAMatchModel | dict[str, Any] | None,
    key: str,
    default: float,
) -> float:
    if explicit_scale is not None:
        return max(0.5, float(explicit_scale))
    if model is not None:
        if isinstance(model, dict):
            return max(0.5, float(model.get(key, default)))
        return max(0.5, float(getattr(model, key, default)))
    return float(default)


@dataclass
class NBAMatchModel:
    tot_coef: np.ndarray
    tot_int: float
    tot_mu: np.ndarray
    tot_sd: np.ndarray
    tot_resid_sd: float
    mgn_coef: np.ndarray
    mgn_sd: np.ndarray
    mgn_resid_sd: float
    mgn_sd_coef: np.ndarray
    mgn_sd_mu: np.ndarray
    mgn_sd_scale: np.ndarray
    mgn_sd_norm: float
    wp_cal_scale: float
    logit_coef: np.ndarray | None = None
    logit_weight: float = 0.0
    spread_cal_scale: float = DEFAULT_SPREAD_CAL_SCALE
    total_cal_scale: float = DEFAULT_TOTAL_CAL_SCALE
    mgn_in_sample_sd: float | None = None
    tot_in_sample_sd: float | None = None

    def predict_margin_sd(self, df: pd.DataFrame) -> np.ndarray:
        Xs = df[list(NBA_MARGIN_SD_FEATS)].to_numpy(dtype=np.float64)
        Xs_s = np.nan_to_num((Xs - self.mgn_sd_mu) / self.mgn_sd_scale, nan=0.0)
        mult = np.exp(np.clip(Xs_s @ self.mgn_sd_coef, -0.45, 0.45)) / max(1e-6, self.mgn_sd_norm)
        return np.clip(self.mgn_resid_sd * mult, 10.5, 18.5)

    def predict_full(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return DataFrame with pred_total, pred_total_sd, pred_margin, pred_margin_sd, p_home_win."""
        Xt = np.column_stack([
            df[c].to_numpy(dtype=np.float64) if c in df.columns else np.zeros(len(df), dtype=np.float64)
            for c in NBA_TOTAL_FEATS
        ])
        Xt_s = np.nan_to_num((Xt - self.tot_mu) / self.tot_sd, nan=0.0)
        pred_tot = df["phys_total_slow"].to_numpy(dtype=np.float64) + self.tot_int + Xt_s @ self.tot_coef

        Xm = df[list(NBA_MARGIN_FEATS)].to_numpy(dtype=np.float64)
        Xm_s = np.nan_to_num(Xm / self.mgn_sd, nan=0.0)
        pred_mgn = Xm_s @ self.mgn_coef

        mgn_sd = self.predict_margin_sd(df)
        tot_sd = np.full(len(df), self.tot_resid_sd, dtype=np.float64)
        p_norm = np.clip(norm.cdf(pred_mgn / (self.wp_cal_scale * mgn_sd)), 0.01, 0.99)
        if self.logit_coef is not None and self.logit_weight > 0.0:
            p_log = np.clip(expit(Xm_s @ self.logit_coef), 0.01, 0.99)
            p_home = np.clip(self.logit_weight * p_log + (1.0 - self.logit_weight) * p_norm, 0.01, 0.99)
        else:
            p_home = p_norm
        return pd.DataFrame(
            {
                "pred_total": pred_tot,
                "pred_total_sd": tot_sd,
                "pred_margin": pred_mgn,
                "pred_margin_sd": mgn_sd,
                "p_home_win": p_home,
            },
            index=df.index,
        )

    def predict(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(pred_total, pred_margin)`` arrays (compatible with v1 API)."""
        full = self.predict_full(df)
        return full["pred_total"].to_numpy(), full["pred_margin"].to_numpy()

    def predict_spread_prob(
        self,
        pred_margin: float,
        pred_margin_sd: float,
        home_handicap: float,
        *,
        spread_cal_scale: float | None = None,
        clip_bounds: tuple[float, float] = (0.01, 0.99),
    ) -> float:
        """Return calibrated P(home_margin + home_handicap > 0) using this model's spread_cal_scale."""
        return predict_spread_prob(
            pred_margin,
            pred_margin_sd,
            home_handicap,
            spread_cal_scale=spread_cal_scale,
            model=self,
            clip_bounds=clip_bounds,
        )

    def predict_total_prob(
        self,
        pred_total: float,
        pred_total_sd: float,
        total_line: float,
        *,
        total_cal_scale: float | None = None,
        clip_bounds: tuple[float, float] = (0.01, 0.99),
    ) -> float:
        """Return calibrated P(actual_total > total_line) using this model's total_cal_scale."""
        return predict_total_prob(
            pred_total,
            pred_total_sd,
            total_line,
            total_cal_scale=total_cal_scale,
            model=self,
            clip_bounds=clip_bounds,
        )


def predict_spread_prob(
    pred_margin: float,
    pred_margin_sd: float,
    home_handicap: float,
    *,
    spread_cal_scale: float | None = None,
    model: NBAMatchModel | dict[str, Any] | None = None,
    clip_bounds: tuple[float, float] = (0.01, 0.99),
) -> float:
    """Return P(home_margin + home_handicap > 0) (e.g. home_handicap = -4.5 -> P(margin > 4.5)).

    Applies pre-holdout-fitted ``spread_cal_scale`` (default ``1.35``; pass
    ``spread_cal_scale=1.0`` or a ``model`` dict/object to override) while preserving
    exact Home <-> Away swap symmetry ``P(m, h) + P(-m, -h) == 1.0`` (< 1e-12).
    """
    scale = _resolve_cal_scale(spread_cal_scale, model, "spread_cal_scale", DEFAULT_SPREAD_CAL_SCALE)
    sd = max(6.0, float(pred_margin_sd)) * scale
    lo_c, hi_c = clip_bounds
    return float(np.clip(norm.cdf((float(pred_margin) + float(home_handicap)) / sd), lo_c, hi_c))


def predict_total_prob(
    pred_total: float,
    pred_total_sd: float,
    total_line: float,
    *,
    total_cal_scale: float | None = None,
    model: NBAMatchModel | dict[str, Any] | None = None,
    clip_bounds: tuple[float, float] = (0.01, 0.99),
) -> float:
    """Return P(actual_total > total_line).

    Applies pre-holdout-fitted ``total_cal_scale`` (default ``1.35``; pass
    ``total_cal_scale=1.0`` or a ``model`` dict/object to override).
    """
    scale = _resolve_cal_scale(total_cal_scale, model, "total_cal_scale", DEFAULT_TOTAL_CAL_SCALE)
    sd = max(8.0, float(pred_total_sd)) * scale
    lo_c, hi_c = clip_bounds
    return float(np.clip(norm.cdf((float(pred_total) - float(total_line)) / sd), lo_c, hi_c))


def build_nba_match_features(
    team_box: pd.DataFrame,
    player_box: pd.DataFrame | None = None,
    schedule: pd.DataFrame | None = None,
    *,
    league: str = "nba",
    team_ratings: pd.DataFrame | None = None,
    team_roster: pd.DataFrame | None = None,
    team_xrapm: pd.DataFrame | None = None,
    referee_games: pd.DataFrame | None = None,
    rating_config: TeamRatingConfig | None = None,
) -> pd.DataFrame:
    """Construct strictly causal pre-game NBA or WNBA match features (< game_date)."""
    lcfg = get_league_config(league)
    alt_teams = lcfg["high_altitude_teams"]
    tb_clean = clean_team_box(team_box, schedule=schedule, league=league)
    tr = team_ratings if team_ratings is not None else build_causal_team_ratings(team_box, schedule=schedule, config=rating_config, league=league)

    if team_roster is not None:
        rost = team_roster
    elif player_box is not None and not player_box.empty:
        _, rost = build_causal_player_impact_and_roster(player_box, schedule=schedule, league=league)
    else:
        rost = None

    home_tb = (
        tb_clean[tb_clean["is_home"] > 0.5]
        .drop_duplicates("game_id")
        .sort_values(["gdate", "game_id"])
        .reset_index(drop=True)
    )

    tr_h = tr.rename(columns={c: f"h_{c}" for c in tr.columns if c not in ("game_id", "team")})
    tr_a = tr.rename(columns={c: f"a_{c}" for c in tr.columns if c not in ("game_id", "team")})

    m = home_tb[
        [
            "game_id", "season", "gdate", "team", "opponent",
            "team_score", "opponent_team_score",
            "neutral_site", "venue_city", "is_playoffs", "is_play_in", "is_nba_cup", "game_minutes",
        ]
    ].copy()
    m = m.rename(columns={"team": "home_team", "opponent": "away_team"})
    m["actual_total"] = m["team_score"] + m["opponent_team_score"]
    m["actual_margin"] = m["team_score"] - m["opponent_team_score"]
    m["home_win"] = (m["actual_margin"] > 0.0).astype(float)

    m = m.merge(tr_h, left_on=["game_id", "home_team"], right_on=["game_id", "team"], how="left").drop(columns=["team"])
    m = m.merge(tr_a, left_on=["game_id", "away_team"], right_on=["game_id", "team"], how="left").drop(columns=["team"])

    if rost is not None and not rost.empty:
        rost_h = rost.rename(columns={c: f"h_{c}" for c in rost.columns if c not in ("game_id", "team")})
        rost_a = rost.rename(columns={c: f"a_{c}" for c in rost.columns if c not in ("game_id", "team")})
        m = m.merge(rost_h, left_on=["game_id", "home_team"], right_on=["game_id", "team"], how="left").drop(columns=["team"])
        m = m.merge(rost_a, left_on=["game_id", "away_team"], right_on=["game_id", "team"], how="left").drop(columns=["team"])
    else:
        for side in ("h", "a"):
            m[f"{side}_active_roster_impact"] = 0.0
            m[f"{side}_missing_team_impact"] = 0.0
            m[f"{side}_missing_star_impact"] = 0.0
            m[f"{side}_missing_rotation_min"] = 0.0
            m[f"{side}_roster_continuity"] = 0.85
            m[f"{side}_active_roster_n_eff"] = 0.5

    # Strictly causal rest, B2B, 3-in-4, travel distance & altitude (fast NumPy slice iteration)
    tm_dates: dict[str, list[int]] = defaultdict(list)
    tm_prev_venue: dict[str, tuple[float, float, float, float]] = {}
    sc_events = extract_schedule_day_events(schedule, league=league)
    sc_ptr = 0
    n_sc = len(sc_events)

    gdays = m["gdate"].to_numpy().astype("datetime64[D]").astype(np.int64)
    hts = m["home_team"].to_numpy()
    ats = m["away_team"].to_numpy()
    neuts = m["neutral_site"].to_numpy(dtype=bool)
    vcities = m["venue_city"].to_numpy()
    nm = len(m)

    s_h_rest = np.empty(nm); s_a_rest = np.empty(nm); s_rest_diff = np.empty(nm)
    s_hb2b = np.empty(nm); s_ab2b = np.empty(nm); s_b2b_diff = np.empty(nm); s_b2b_sum = np.empty(nm)
    s_g34_diff = np.empty(nm); s_g34_sum = np.empty(nm)
    s_trv_diff = np.empty(nm); s_alt = np.empty(nm); s_ab2b_alt = np.empty(nm); s_velev = np.empty(nm)

    change_idx = np.flatnonzero(np.concatenate(([True], gdays[1:] != gdays[:-1], [True])))

    for b_i in range(len(change_idx) - 1):
        lo, hi = int(change_idx[b_i]), int(change_idx[b_i + 1])
        day_int = int(gdays[lo])

        # Incorporate any strictly prior (< day_int) scheduled games whose boxscores have not yet synced
        while sc_ptr < n_sc and sc_events[sc_ptr][0] < day_int:
            sc_day, sc_ht, sc_at, sc_neut, sc_city = sc_events[sc_ptr]
            sc_ptr += 1
            sc_vinfo = arena_info(sc_ht, neutral_city=(sc_city if sc_neut else None), league=league)
            for sc_tm in (sc_ht, sc_at):
                if (not tm_dates[sc_tm]) or tm_dates[sc_tm][-1] < sc_day:
                    tm_dates[sc_tm].append(sc_day)
                    tm_prev_venue[sc_tm] = sc_vinfo
        for idx in range(lo, hi):
            ht = str(hts[idx]); at = str(ats[idx])
            is_n = bool(neuts[idx])
            v_city = str(vcities[idx]) if is_n else None
            v_lat, v_lon, v_elev, _ = arena_info(ht, neutral_city=v_city, league=league)

            # Home schedule
            hds = tm_dates[ht]
            if hds:
                hr = day_int - hds[-1]
                hb2b = 1.0 if hr == 1 else 0.0
                h34 = 1.0 if sum(1 for d in hds[-5:] if 1 <= (day_int - d) <= 3) >= 2 else 0.0
            else:
                hr, hb2b, h34 = 4, 0.0, 0.0
            hpv = arena_info(ht, league=league) if hr > 6 else tm_prev_venue.get(ht, arena_info(ht, league=league))
            hdist = haversine_km(hpv[0], hpv[1], v_lat, v_lon)

            # Away schedule
            ads = tm_dates[at]
            if ads:
                ar = day_int - ads[-1]
                ab2b = 1.0 if ar == 1 else 0.0
                a34 = 1.0 if sum(1 for d in ads[-5:] if 1 <= (day_int - d) <= 3) >= 2 else 0.0
            else:
                ar, ab2b, a34 = 4, 0.0, 0.0
            apv = arena_info(at, league=league) if ar > 6 else tm_prev_venue.get(at, arena_info(at, league=league))
            adist = haversine_km(apv[0], apv[1], v_lat, v_lon)

            hr_c = min(5, max(1, hr)); ar_c = min(5, max(1, ar))
            alt_flag = 1.0 if ((not is_n) and ht in alt_teams) else 0.0
            s_h_rest[idx] = float(hr_c); s_a_rest[idx] = float(ar_c)
            s_rest_diff[idx] = float(min(4, hr_c) - min(4, ar_c))
            s_hb2b[idx] = hb2b; s_ab2b[idx] = ab2b
            s_b2b_diff[idx] = ab2b - hb2b; s_b2b_sum[idx] = ab2b + hb2b
            s_g34_diff[idx] = a34 - h34; s_g34_sum[idx] = a34 + h34
            s_trv_diff[idx] = float(np.log1p(adist) - np.log1p(hdist))
            s_alt[idx] = alt_flag; s_ab2b_alt[idx] = ab2b * alt_flag
            s_velev[idx] = v_elev / 1000.0

        for idx in range(lo, hi):
            ht = str(hts[idx]); at = str(ats[idx])
            v_info = arena_info(ht, neutral_city=(str(vcities[idx]) if bool(neuts[idx]) else None), league=league)
            tm_dates[ht].append(day_int)
            tm_dates[at].append(day_int)
            tm_prev_venue[ht] = v_info
            tm_prev_venue[at] = v_info

    m["h_rest"] = s_h_rest; m["a_rest"] = s_a_rest; m["rest_diff"] = s_rest_diff
    m["h_is_b2b"] = s_hb2b; m["a_is_b2b"] = s_ab2b
    m["b2b_diff"] = s_b2b_diff; m["b2b_sum"] = s_b2b_sum
    m["g3in4_diff"] = s_g34_diff; m["g3in4_sum"] = s_g34_sum
    m["travel_log_diff"] = s_trv_diff; m["away_at_altitude"] = s_alt
    m["away_b2b_altitude"] = s_ab2b_alt; m["venue_elev_km"] = s_velev

    # Physics anchors & strictly antisymmetric/symmetric feature columns
    m["hca_flag"] = (~m["neutral_site"].astype(bool)).astype(float)
    m["hca_playoffs"] = m["hca_flag"] * m["is_playoffs"]
    m["exp_pace_slow"] = 0.5 * (m["h_pace_slow"] + m["a_pace_slow"])
    m["exp_pace_fast"] = 0.5 * (m["h_pace_fast"] + m["a_pace_fast"])
    m["phys_margin_slow"] = m["exp_pace_slow"] * (m["h_net_slow"] - m["a_net_slow"]) / 100.0
    m["phys_margin_fast"] = m["exp_pace_fast"] * (m["h_net_fast"] - m["a_net_fast"]) / 100.0
    mu_s = m["h_ortg_slow"] - m["h_off_delta_slow"]
    mu_f = m["h_ortg_fast"] - m["h_off_delta_fast"]
    m["phys_total_slow"] = (
        m["exp_pace_slow"]
        * (2.0 * mu_s + m["h_off_delta_slow"] + m["a_def_delta_slow"] + m["a_off_delta_slow"] + m["h_def_delta_slow"])
        / 100.0
    )
    m["phys_total_fast"] = (
        m["exp_pace_fast"]
        * (2.0 * mu_f + m["h_off_delta_fast"] + m["a_def_delta_fast"] + m["a_off_delta_fast"] + m["h_def_delta_fast"])
        / 100.0
    )
    m["phys_tot_fast_minus_slow"] = m["phys_total_fast"] - m["phys_total_slow"]

    m["efg_net_diff"] = (m["h_efg_off"] - m["h_efg_def"]) - (m["a_efg_off"] - m["a_efg_def"])
    m["tov_net_diff"] = (m["h_tov_def"] - m["h_tov_off"]) - (m["a_tov_def"] - m["a_tov_off"])
    m["orb_net_diff"] = (m["h_orb_off"] - m["h_orb_def"]) - (m["a_orb_off"] - m["a_orb_def"])
    m["ftr_net_diff"] = (m["h_ftr_off"] - m["h_ftr_def"]) - (m["a_ftr_off"] - m["a_ftr_def"])
    m["fg3_luck_off_diff"] = m["h_fg3_luck_off"] - m["a_fg3_luck_off"]
    m["fg3_luck_def_diff"] = m["h_fg3_luck_def"] - m["a_fg3_luck_def"]

    m["efg_sum"] = m["h_efg_off"] + m["h_efg_def"] + m["a_efg_off"] + m["a_efg_def"]
    m["tov_sum"] = m["h_tov_off"] + m["h_tov_def"] + m["a_tov_off"] + m["a_tov_def"]
    m["orb_sum"] = m["h_orb_off"] + m["h_orb_def"] + m["a_orb_off"] + m["a_orb_def"]
    m["ftr_sum"] = m["h_ftr_off"] + m["h_ftr_def"] + m["a_ftr_off"] + m["a_ftr_def"]
    m["fg3_luck_sum"] = m["h_fg3_luck_off"] + m["a_fg3_luck_off"] + m["h_fg3_luck_def"] + m["a_fg3_luck_def"]

    for col, default in (
        ("active_roster_impact", 0.0),
        ("missing_team_impact", 0.0),
        ("missing_star_impact", 0.0),
        ("missing_rotation_min", 0.0),
        ("roster_continuity", 0.85),
    ):
        m[f"h_{col}"] = m[f"h_{col}"].fillna(default)
        m[f"a_{col}"] = m[f"a_{col}"].fillna(default)

    m["roster_imp_diff"] = m["h_active_roster_impact"] - m["a_active_roster_impact"]
    m["miss_imp_diff"] = m["a_missing_team_impact"] - m["h_missing_team_impact"]
    m["miss_star_diff"] = m["a_missing_star_impact"] - m["h_missing_star_impact"]
    m["miss_min_diff"] = m["a_missing_rotation_min"] - m["h_missing_rotation_min"]
    m["cont_diff"] = m["h_roster_continuity"] - m["a_roster_continuity"]

    m["roster_imp_sum"] = m["h_active_roster_impact"] + m["a_active_roster_impact"]
    m["miss_imp_sum"] = m["h_missing_team_impact"] + m["a_missing_team_impact"]
    m["rating_se_sum"] = m["h_rating_se_slow"] + m["a_rating_se_slow"]

    # Optional strictly causal stint-level Bayesian xRAPM team roster differentials
    xr_cols = (
        "active_xrapm_off", "active_xrapm_def", "active_xrapm_net",
        "missing_xrapm_net", "missing_xrapm_star",
    )
    if team_xrapm is not None and not team_xrapm.empty:
        keep = ["game_id", "team"] + [c for c in xr_cols if c in team_xrapm.columns]
        xr_h = team_xrapm[keep].rename(columns={c: f"h_{c}" for c in keep if c not in ("game_id", "team")})
        xr_a = team_xrapm[keep].rename(columns={c: f"a_{c}" for c in keep if c not in ("game_id", "team")})
        m = m.merge(xr_h, left_on=["game_id", "home_team"], right_on=["game_id", "team"], how="left").drop(columns=["team"])
        m = m.merge(xr_a, left_on=["game_id", "away_team"], right_on=["game_id", "team"], how="left").drop(columns=["team"])
    for c in xr_cols:
        m[f"h_{c}"] = m[f"h_{c}"].fillna(0.0) if f"h_{c}" in m.columns else 0.0
        m[f"a_{c}"] = m[f"a_{c}"].fillna(0.0) if f"a_{c}" in m.columns else 0.0

    m["xrapm_net_diff"] = m["h_active_xrapm_net"] - m["a_active_xrapm_net"]
    m["xrapm_off_diff"] = m["h_active_xrapm_off"] - m["a_active_xrapm_off"]
    m["xrapm_def_diff"] = m["h_active_xrapm_def"] - m["a_active_xrapm_def"]
    m["miss_xrapm_diff"] = m["a_missing_xrapm_net"] - m["h_missing_xrapm_net"]
    m["miss_xrapm_star_diff"] = m["a_missing_xrapm_star"] - m["h_missing_xrapm_star"]
    m["xrapm_tot_net_sum"] = (
        (m["h_active_xrapm_off"] - m["a_active_xrapm_def"])
        + (m["a_active_xrapm_off"] - m["h_active_xrapm_def"])
    )

    # Optional strictly causal NBA referee crew tendencies (v9.0: verified WF 2023-25 Totals win)
    ref_cols = ("ref_tot_pts_oe", "ref_fta_oe", "ref_pf_oe", "ref_home_foul_edge")
    if referee_games is not None and not referee_games.empty and "game_id" in referee_games.columns:
        rk = ["game_id"] + [c for c in ref_cols if c in referee_games.columns]
        rg_sub = referee_games[rk].copy()
        rg_sub["game_id"] = rg_sub["game_id"].astype(str)
        rg_sub = rg_sub.drop_duplicates("game_id", keep="last")
        m = m.merge(rg_sub, on="game_id", how="left")
    for c in ref_cols:
        m[c] = pd.to_numeric(m[c], errors="coerce").fillna(0.0) if c in m.columns else 0.0
    return m


def _fit_margin_ridge_core(
    Xm: np.ndarray,
    ym: np.ndarray,
    alpha_margin: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit antisymmetric zero-intercept margin Ridge and return ``(wm, sd_m, pm_pred)``."""
    sd_m = np.maximum(1e-6, np.nanstd(Xm, axis=0))
    Xm_s = np.nan_to_num(Xm / sd_m, nan=0.0)
    reg_m = np.full(Xm.shape[1], alpha_margin, dtype=np.float64)
    reg_m[NBA_MARGIN_FEATS.index("hca_flag")] = 5.0
    wm = np.linalg.solve(Xm_s.T @ Xm_s + np.diag(reg_m), Xm_s.T @ ym)
    return wm, sd_m, Xm_s @ wm


def _fit_total_head_core(
    Xt: np.ndarray,
    yt_resid: np.ndarray,
    wt_obs: np.ndarray,
    alpha_total: float,
    use_huber_totals: bool,
) -> tuple[np.ndarray, float, np.ndarray, np.ndarray, np.ndarray]:
    """Fit symmetric total residual head and return ``(wt, ym_t, mu_t, sd_t, pt_resid_pred)``."""
    mu_t = np.nanmean(Xt, axis=0)
    sd_t = np.maximum(1e-6, np.nanstd(Xt, axis=0))
    Xt_s = np.nan_to_num((Xt - mu_t) / sd_t, nan=0.0)
    if use_huber_totals and len(yt_resid) >= 50:
        try:
            hb = HuberRegressor(alpha=float(alpha_total), epsilon=1.35, max_iter=500)
            hb.fit(Xt_s, yt_resid, sample_weight=wt_obs)
            wt = np.asarray(hb.coef_, dtype=np.float64)
            ym_t = float(hb.intercept_)
        except Exception:
            ym_t = float(np.average(yt_resid, weights=wt_obs))
            sw_t = np.sqrt(wt_obs)
            Xtw = Xt_s * sw_t[:, None]
            wt = np.linalg.solve(Xtw.T @ Xtw + 200.0 * np.eye(Xt.shape[1]), Xtw.T @ ((yt_resid - ym_t) * sw_t))
    else:
        ym_t = float(np.average(yt_resid, weights=wt_obs))
        sw_t = np.sqrt(wt_obs)
        Xtw = Xt_s * sw_t[:, None]
        wt = np.linalg.solve(
            Xtw.T @ Xtw + max(20.0, alpha_total) * np.eye(Xt.shape[1]),
            Xtw.T @ ((yt_resid - ym_t) * sw_t),
        )
    return wt, ym_t, mu_t, sd_t, ym_t + Xt_s @ wt


def _chronological_oof_resid_sds(
    tr: pd.DataFrame,
    Xm: np.ndarray,
    ym: np.ndarray,
    yw: np.ndarray,
    Xs: np.ndarray,
    Xt: np.ndarray,
    yt_resid: np.ndarray,
    wt_obs: np.ndarray,
    *,
    alpha_margin: float,
    alpha_total: float,
    use_huber_totals: bool,
    mgn_in_sd: float,
    tot_in_sd: float,
) -> tuple[float, float, float]:
    """Compute strictly chronological expanding OOF margin/total residual SDs and win-prob temperature inside ``tr``.

    Eliminates both the ~5-8% in-sample residual SD underestimation on modern windows AND the
    ~10% in-sample ``wp_cal_scale`` overconfidence bias on favorites (fitting ``wp_cal`` on
    in-sample ``pm_tr`` previously shrank ``sd`` back down by ~0.87x, producing +3% favorite
    overconfidence). Falls back gracefully to ``(mgn_in_sd, tot_in_sd, 1.0)`` on tiny datasets.
    """
    n = len(tr)
    if n < 80:
        return mgn_in_sd, tot_in_sd, 1.0

    szn_arr = tr["season"].to_numpy(dtype=np.int64)
    szns = sorted(int(s) for s in np.unique(szn_arr))
    folds: list[tuple[np.ndarray, np.ndarray]] = []
    if len(szns) >= 2 and n >= 120:
        for s in szns[1:]:
            tr_m = szn_arr < s
            va_m = szn_arr == s
            if int(tr_m.sum()) >= 60 and int(va_m.sum()) >= 10:
                folds.append((tr_m, va_m))
    if not folds:
        # Single-season or compact chronological fallback: 4 expanding chronological blocks
        order = (
            np.argsort(pd.to_datetime(tr["gdate"], errors="coerce").to_numpy().astype("int64"), kind="mergesort")
            if "gdate" in tr.columns
            else np.arange(n)
        )
        blocks = np.array_split(order, 4)
        for b_i in range(1, len(blocks)):
            tr_idx = np.concatenate(blocks[:b_i])
            va_idx = blocks[b_i]
            if len(tr_idx) >= 30 and len(va_idx) >= 10:
                tr_m = np.zeros(n, dtype=bool)
                va_m = np.zeros(n, dtype=bool)
                tr_m[tr_idx] = True
                va_m[va_idx] = True
                folds.append((tr_m, va_m))

    mgn_oof_errs: list[np.ndarray] = []
    mgn_oof_preds: list[np.ndarray] = []
    mgn_oof_sd_mults: list[np.ndarray] = []
    mgn_oof_wins: list[np.ndarray] = []
    tot_oof_errs: list[np.ndarray] = []
    tot_oof_w: list[np.ndarray] = []
    for tr_m, va_m in folds:
        wm_f, sd_m_f, pm_tr_f = _fit_margin_ridge_core(Xm[tr_m], ym[tr_m], alpha_margin=alpha_margin)
        Xm_va_s = np.nan_to_num(Xm[va_m] / sd_m_f, nan=0.0)
        pm_va_f = Xm_va_s @ wm_f
        mgn_oof_errs.append(ym[va_m] - pm_va_f)
        mgn_oof_preds.append(pm_va_f)
        mgn_oof_wins.append(yw[va_m])

        # Fold-causal heteroscedastic SD multiplier (zero leakage into wp_cal calibration)
        mu_sf = np.nanmean(Xs[tr_m], axis=0)
        sd_sf = np.maximum(1e-6, np.nanstd(Xs[tr_m], axis=0))
        Xs_tr_sf = np.nan_to_num((Xs[tr_m] - mu_sf) / sd_sf, nan=0.0)
        Xs_va_sf = np.nan_to_num((Xs[va_m] - mu_sf) / sd_sf, nan=0.0)
        y_la_f = np.log(np.abs(ym[tr_m] - pm_tr_f) + 1.5)
        w_sd_f = np.linalg.solve(
            Xs_tr_sf.T @ Xs_tr_sf + 200.0 * np.eye(Xs.shape[1]),
            Xs_tr_sf.T @ (y_la_f - float(np.mean(y_la_f))),
        )
        sd_norm_f = float(np.mean(np.exp(np.clip(Xs_tr_sf @ w_sd_f, -0.45, 0.45))))
        mult_va_f = np.exp(np.clip(Xs_va_sf @ w_sd_f, -0.45, 0.45)) / max(1e-6, sd_norm_f)
        mgn_oof_sd_mults.append(mult_va_f)

        wt_f, ym_t_f, mu_t_f, sd_t_f, _ = _fit_total_head_core(
            Xt[tr_m], yt_resid[tr_m], wt_obs[tr_m],
            alpha_total=alpha_total, use_huber_totals=use_huber_totals,
        )
        Xt_va_s = np.nan_to_num((Xt[va_m] - mu_t_f) / sd_t_f, nan=0.0)
        tot_oof_errs.append(yt_resid[va_m] - (ym_t_f + Xt_va_s @ wt_f))
        tot_oof_w.append(wt_obs[va_m])

    if not mgn_oof_errs:
        return mgn_in_sd, tot_in_sd, 1.0

    all_mgn = np.concatenate(mgn_oof_errs)
    all_tot = np.concatenate(tot_oof_errs)
    all_w = np.concatenate(tot_oof_w)
    if len(all_mgn) < 20:
        return mgn_in_sd, tot_in_sd, 1.0

    mgn_oof_sd = float(np.std(all_mgn))
    tot_oof_sd = float(np.sqrt(np.average(all_tot ** 2, weights=all_w)))
    mgn_resid_sd = max(8.0, mgn_in_sd, mgn_oof_sd)
    tot_resid_sd = max(10.0, tot_in_sd, tot_oof_sd)

    all_pm = np.concatenate(mgn_oof_preds)
    all_mult = np.concatenate(mgn_oof_sd_mults)
    all_yw = np.concatenate(mgn_oof_wins)
    if len(all_pm) >= 50:
        sd_oof_vec = np.clip(mgn_resid_sd * all_mult, 10.5, 18.5)

        def _wp_oof_nll(scale: float) -> float:
            p = np.clip(norm.cdf(all_pm / (scale * sd_oof_vec)), 1e-4, 1.0 - 1e-4)
            return -float(np.mean(all_yw * np.log(p) + (1.0 - all_yw) * np.log(1.0 - p)))

        wp_cal_oof = float(minimize_scalar(_wp_oof_nll, bounds=(0.82, 1.35), method="bounded").x)
    else:
        wp_cal_oof = 1.0

    return mgn_resid_sd, tot_resid_sd, wp_cal_oof


def fit_nba_match_model(
    mdf: pd.DataFrame,
    *,
    league: str = "nba",
    train_max_season: int = 2025,
    train_min_season: int | None = None,
    alpha_margin: float | Any = _UNSET,
    alpha_total: float | Any = _UNSET,
    tot_season_hl: float | None | Any = _UNSET,
    use_huber_totals: bool = False,
    logit_weight: float = 0.0,
    spread_cal_scale: float | Any = _UNSET,
    total_cal_scale: float | Any = _UNSET,
) -> NBAMatchModel:
    """Fit antisymmetric NBA/WNBA Margin + recency-weighted Total Ridge + Heteroscedastic SD models <= train_max_season.

    Optional ``use_huber_totals=True`` and ``logit_weight>0`` knobs are retained for research/ablation;
    defaults pull league-specific pre-holdout-verified hyperparameters from ``LEAGUE_CONFIG[league]``
    (NBA: alpha_margin=60, alpha_total=200, tot_season_hl=2.0, cal_scales=1.35/1.35;
    WNBA: alpha_margin=450, alpha_total=800, tot_season_hl=None, cal_scales=1.35/2.50).
    """
    lcfg = get_league_config(league)
    alpha_margin = float(lcfg.get("alpha_margin", 60.0)) if alpha_margin is _UNSET else float(alpha_margin)
    alpha_total = float(lcfg.get("alpha_total", 200.0)) if alpha_total is _UNSET else float(alpha_total)
    tot_season_hl = lcfg.get("tot_season_hl", 2.0) if tot_season_hl is _UNSET else tot_season_hl
    spread_cal_scale = float(lcfg.get("spread_cal_scale", DEFAULT_SPREAD_CAL_SCALE)) if spread_cal_scale is _UNSET else float(spread_cal_scale)
    total_cal_scale = float(lcfg.get("total_cal_scale", DEFAULT_TOTAL_CAL_SCALE)) if total_cal_scale is _UNSET else float(total_cal_scale)
    mask = mdf["season"] <= train_max_season
    if train_min_season is not None:
        mask &= mdf["season"] >= train_min_season
    tr = mdf[mask].copy()
    if "gdate" in tr.columns:
        sort_cols = ["season", "gdate"] + (["game_id"] if "game_id" in tr.columns else [])
        tr = tr.sort_values(sort_cols).reset_index(drop=True)

    # Antisymmetric Margin head (zero intercept -> neutral equal teams predict exact 0.0 margin)
    Xm = tr[list(NBA_MARGIN_FEATS)].to_numpy(dtype=np.float64)
    ym = tr["actual_margin"].to_numpy(dtype=np.float64)
    wm, sd_m, pm_tr = _fit_margin_ridge_core(Xm, ym, alpha_margin=alpha_margin)
    Xm_s = np.nan_to_num(Xm / sd_m, nan=0.0)
    mgn_in_sd = max(8.0, float(np.std(ym - pm_tr)))

    # Symmetric Total residual head anchored on exact causal physics expected total.
    Xt = np.column_stack([
        tr[c].to_numpy(dtype=np.float64) if c in tr.columns else np.zeros(len(tr), dtype=np.float64)
        for c in NBA_TOTAL_FEATS
    ])
    yt_resid = (tr["actual_total"] - tr["phys_total_slow"]).to_numpy(dtype=np.float64)
    if tot_season_hl is not None and tot_season_hl > 0.0 and len(tr) > 0:
        max_s = float(tr["season"].max())
        wt_obs = 0.5 ** (np.maximum(0.0, max_s - tr["season"].to_numpy(dtype=np.float64)) / float(tot_season_hl))
    else:
        wt_obs = np.ones(len(tr), dtype=np.float64)

    wt, ym_t, mu_t, sd_t, pt_resid_tr = _fit_total_head_core(
        Xt, yt_resid, wt_obs, alpha_total=alpha_total, use_huber_totals=use_huber_totals,
    )
    tot_in_sd = max(10.0, float(np.sqrt(np.average((yt_resid - pt_resid_tr) ** 2, weights=wt_obs))))

    # Strictly chronological expanding OOF margin/total residual SDs + win-prob temperature
    yw = tr["home_win"].to_numpy(dtype=np.float64)
    Xs = tr[list(NBA_MARGIN_SD_FEATS)].to_numpy(dtype=np.float64)
    mgn_resid_sd, tot_resid_sd, wp_cal_oof = _chronological_oof_resid_sds(
        tr, Xm, ym, yw, Xs, Xt, yt_resid, wt_obs,
        alpha_margin=alpha_margin,
        alpha_total=alpha_total,
        use_huber_totals=use_huber_totals,
        mgn_in_sd=mgn_in_sd,
        tot_in_sd=tot_in_sd,
    )

    # Heteroscedastic Margin SD head (pace + epistemic rating SE + missing impact + playoffs)
    mu_s = np.nanmean(Xs, axis=0)
    sd_s = np.maximum(1e-6, np.nanstd(Xs, axis=0))
    Xs_s = np.nan_to_num((Xs - mu_s) / sd_s, nan=0.0)
    y_log_abs = np.log(np.abs(ym - pm_tr) + 1.5)
    w_sd = np.linalg.solve(
        Xs_s.T @ Xs_s + 200.0 * np.eye(len(NBA_MARGIN_SD_FEATS)),
        Xs_s.T @ (y_log_abs - float(np.mean(y_log_abs))),
    )
    sd_norm = float(np.mean(np.exp(np.clip(Xs_s @ w_sd, -0.45, 0.45))))

    # Exact zero-intercept antisymmetric Direct L2 Logistic head (preserves exact 50% neutral symmetry)
    logit_coef: np.ndarray | None = None
    eff_logit_w = 0.0
    if logit_weight > 0.0 and len(tr) >= 100:
        reg_base = 180.0 if len(tr) > 4000 else 80.0
        reg_l = np.full(len(NBA_MARGIN_FEATS), reg_base, dtype=np.float64)
        reg_l[NBA_MARGIN_FEATS.index("hca_flag")] = 5.0
        n_tr = float(len(yw))

        def _logit_obj(w_vec: np.ndarray) -> tuple[float, np.ndarray]:
            p = expit(Xm_s @ w_vec)
            p_c = np.clip(p, 1e-6, 1.0 - 1e-6)
            loss = -float(np.mean(yw * np.log(p_c) + (1.0 - yw) * np.log(1.0 - p_c)))
            pen = 0.5 * float(np.sum(reg_l * w_vec * w_vec)) / n_tr
            grad = (Xm_s.T @ (p - yw)) / n_tr + (reg_l * w_vec) / n_tr
            return loss + pen, grad

        res_l = minimize(_logit_obj, np.zeros(len(NBA_MARGIN_FEATS), dtype=np.float64), jac=True, method="L-BFGS-B")
        if res_l.success or np.all(np.isfinite(res_l.x)):
            logit_coef = np.asarray(res_l.x, dtype=np.float64)
            eff_logit_w = float(logit_weight)

    # Strictly chronological OOF Win-Probability temperature (eliminates in-sample pm_tr favorite overconfidence)
    wp_cal = 1.0 if eff_logit_w > 0.0 else wp_cal_oof

    return NBAMatchModel(
        tot_coef=wt,
        tot_int=ym_t,
        tot_mu=mu_t,
        tot_sd=sd_t,
        tot_resid_sd=tot_resid_sd,
        mgn_coef=wm,
        mgn_sd=sd_m,
        mgn_resid_sd=mgn_resid_sd,
        mgn_sd_coef=w_sd,
        mgn_sd_mu=mu_s,
        mgn_sd_scale=sd_s,
        mgn_sd_norm=sd_norm,
        wp_cal_scale=wp_cal,
        logit_coef=logit_coef,
        logit_weight=eff_logit_w,
        spread_cal_scale=float(spread_cal_scale),
        total_cal_scale=float(total_cal_scale),
        mgn_in_sample_sd=mgn_in_sd,
        tot_in_sample_sd=tot_in_sd,
    )


def generate_oof_match_predictions(
    mdf: pd.DataFrame,
    *,
    league: str = "nba",
    alpha_margin: float | Any = _UNSET,
    alpha_total: float | Any = _UNSET,
    tot_season_hl: float | None | Any = _UNSET,
) -> pd.DataFrame:
    """Produce strictly causal expanding-window out-of-sample match predictions per season.

    Used to supply market-free expected game script (``pred_total``, ``pred_margin``) into
    the player-prop engine with zero lookahead leakage.
    """
    seasons = sorted(int(s) for s in mdf["season"].dropna().unique())
    parts: list[pd.DataFrame] = []
    for i, szn in enumerate(seasons):
        sub = mdf[mdf["season"] == szn].copy()
        if i == 0:
            # First season in archive: pure causal physics anchor (zero future model fit)
            sub["pred_total"] = sub["phys_total_slow"].to_numpy(dtype=np.float64)
            sub["pred_margin"] = sub["phys_margin_slow"].to_numpy(dtype=np.float64) + 2.4 * sub["hca_flag"].to_numpy(dtype=np.float64)
            sub["pred_margin_sd"] = 14.0
            sub["pred_total_sd"] = 18.5
            sub["p_home_win"] = np.clip(norm.cdf(sub["pred_margin"] / 14.0), 0.01, 0.99)
        else:
            mdl = fit_nba_match_model(
                mdf,
                league=league,
                train_max_season=szn - 1,
                alpha_margin=alpha_margin,
                alpha_total=alpha_total,
                tot_season_hl=tot_season_hl,
            )
            pf = mdl.predict_full(sub)
            for c in pf.columns:
                sub[c] = pf[c].to_numpy()
        parts.append(sub[["game_id", "season", "gdate", "home_team", "away_team", "pred_total", "pred_total_sd", "pred_margin", "pred_margin_sd", "p_home_win"]])
    return pd.concat(parts, ignore_index=True)


def evaluate_nba_match_oos(
    model: NBAMatchModel,
    mdf: pd.DataFrame,
    *,
    test_min_season: int = 2026,
    test_max_season: int | None = None,
) -> dict[str, Any]:
    """Evaluate NBA Match Model strictly out-of-sample on point and probabilistic metrics."""
    mask = mdf["season"] >= test_min_season
    if test_max_season is not None:
        mask &= mdf["season"] <= test_max_season
    te = mdf[mask].copy()
    pf = model.predict_full(te)
    ptot = pf["pred_total"].to_numpy()
    pmgn = pf["pred_margin"].to_numpy()
    msd = pf["pred_margin_sd"].to_numpy()
    pw = pf["p_home_win"].to_numpy()

    yt = te["actual_total"].to_numpy(dtype=np.float64)
    ym = te["actual_margin"].to_numpy(dtype=np.float64)
    yw = te["home_win"].to_numpy(dtype=np.float64)

    win_ll = -float(np.mean(yw * np.log(pw) + (1.0 - yw) * np.log(1.0 - pw)))
    win_brier = float(np.mean((yw - pw) ** 2))
    win_acc = float(np.mean((pw >= 0.5) == (yw > 0.5)))
    mgn_gnll = float(np.mean(0.5 * np.log(2.0 * np.pi * msd ** 2) + 0.5 * ((ym - pmgn) / msd) ** 2))

    # Coefficient sign checks in standardized units
    b2b_idx = NBA_MARGIN_FEATS.index("b2b_diff")
    alt_idx = NBA_MARGIN_FEATS.index("away_at_altitude")
    return {
        "n_games": int(len(te)),
        "total_mae": round(float(np.mean(np.abs(yt - ptot))), 3),
        "total_rmse": round(float(np.sqrt(np.mean((yt - ptot) ** 2))), 3),
        "margin_mae": round(float(np.mean(np.abs(ym - pmgn))), 3),
        "margin_rmse": round(float(np.sqrt(np.mean((ym - pmgn) ** 2))), 3),
        "margin_gnll": round(mgn_gnll, 4),
        "win_logloss": round(win_ll, 4),
        "win_brier": round(win_brier, 4),
        "win_accuracy": round(win_acc, 4),
        "away_b2b_margin_boost": round(float(model.mgn_coef[b2b_idx]), 3),
        "altitude_margin_boost": round(float(model.mgn_coef[alt_idx]), 3),
    }
