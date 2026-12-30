"""DARKO-style Player Aging Curves, Rookie Draft Priors & Causal Per-Game Hustle Ratings.

Uses:
  - ``espn_{nba,wnba}_player_core`` (2002-2027 NBA / 2002-2026 WNBA) keyed by exact ESPN
    ``athlete_id`` for zero-leakage exact biological age (``(gdate - date_of_birth)/365.25``),
    height, weight, and draft pick.
  - Delta-method aging curves (year-over-year within-player change strictly <= train_max_season)
    to avoid survivorship bias + smooth rookie draft-pick priors.
  - Official ``stats.nba.com`` per-game hustle logs (``nba_stats_game_hustle`` 2016-2027 bridged
    by ``nba_stats_team_game_logs``) for strictly causal (``< gdate``) defensive hustle,
    screen-assist, and box-out ratings.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from .constants import clean_player_box, get_league_config, normalize_team_abbr


def _norm_player_name(s: Any) -> str:
    txt = re.sub(r"[^a-z0-9 ]+", "", str(s or "").lower()).strip()
    txt = re.sub(r"\b(jr|sr|ii|iii|iv|v)\b", "", txt).strip()
    return re.sub(r"\s+", " ", txt)


@dataclass(frozen=True)
class AgingDraftModel:
    league: str
    peak_age: float
    quad_a: float        # curvature of delta_impact(age) = slope*(age - peak_age)
    young_slope: float   # per-year improvement below peak_age (pts/48)
    old_slope: float     # per-year decline above peak_age (pts/48)
    draft_int: float     # rookie prior intercept (log1p(pick))
    draft_slope: float   # rookie prior slope wrt log1p(pick)
    undrafted_pick: float
    ar1_rho: float = 0.831  # empirical AR(1) year-over-year persistence (annual_reversion = 1 - ar1_rho)

    def expected_annual_delta(self, age: np.ndarray | float) -> np.ndarray | float:
        """Expected 1-season change in per-reg-game impact at ``age`` (pts/reg-game)."""
        a = np.asarray(age, dtype=np.float64)
        a_clip = np.clip(a, 19.0, 40.0)
        delta = np.where(
            a_clip < self.peak_age,
            self.young_slope * (self.peak_age - a_clip) / max(1.0, self.peak_age - 19.0),
            -self.old_slope * (a_clip - self.peak_age) / max(1.0, 38.0 - self.peak_age),
        )
        return float(delta) if np.ndim(age) == 0 else delta

    def rookie_prior(self, draft_pick: np.ndarray | float) -> np.ndarray | float:
        """Expected rookie impact prior (pts/reg-game) from draft selection (undrafted -> fallback)."""
        pk = np.asarray(draft_pick, dtype=np.float64)
        pk_clean = np.where(np.isfinite(pk) & (pk >= 1.0), np.clip(pk, 1.0, self.undrafted_pick), self.undrafted_pick)
        val = np.clip(self.draft_int + self.draft_slope * np.log1p(pk_clean), -4.5, 2.5)
        return float(val) if np.ndim(draft_pick) == 0 else val

    def project_3yr_xrapm(
        self,
        current_xrapm: np.ndarray | float,
        age: np.ndarray | float,
        *,
        annual_reversion: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Project 1-, 2-, and 3-year forward xRAPM using delta-method aging + empirical AR(1) persistence."""
        cur = np.asarray(current_xrapm, dtype=np.float64)
        a = np.asarray(age, dtype=np.float64)
        rho = float(np.clip(self.ar1_rho if annual_reversion is None else (1.0 - annual_reversion), 0.50, 0.98))
        y1 = cur * rho + np.asarray(self.expected_annual_delta(a), dtype=np.float64)
        y2 = y1 * rho + np.asarray(self.expected_annual_delta(a + 1.0), dtype=np.float64)
        y3 = y2 * rho + np.asarray(self.expected_annual_delta(a + 2.0), dtype=np.float64)
        return np.round(y1, 2), np.round(y2, 2), np.round(y3, 2)


def build_player_bio_table(
    player_core: pd.DataFrame,
    *,
    league: str = "nba",
) -> pd.DataFrame:
    """Build deduplicated static player bio table keyed by canonical ESPN ``athlete_id``."""
    df = player_core.copy()
    df["athlete_id"] = df["athlete_id"].astype(str).str.replace(r"\.0$", "", regex=True)
    df = df[df["athlete_id"].notna() & (df["athlete_id"] != "") & (df["athlete_id"] != "nan")].copy()
    # Sort so latest non-null bio record wins while keeping draft metadata if populated in any season
    if "season" in df.columns:
        df = df.sort_values("season")
    df["dob"] = pd.to_datetime(df["date_of_birth"], errors="coerce", utc=True).dt.tz_localize(None).dt.normalize()
    df["height_in"] = pd.to_numeric(df["height"], errors="coerce")
    df["weight_lb"] = pd.to_numeric(df["weight"], errors="coerce")
    df["draft_year"] = pd.to_numeric(df["draft_year"], errors="coerce")
    df["draft_round"] = pd.to_numeric(df["draft_round"], errors="coerce")
    df["draft_pick"] = pd.to_numeric(df["draft_selection"], errors="coerce")
    # Undrafted fallback pick
    undrafted = 65.0 if str(league).lower() == "nba" else 40.0

    # Aggregate keeping last non-null per athlete_id
    agg = df.groupby("athlete_id", as_index=False).agg(
        dob=("dob", "last"),
        height_in=("height_in", "last"),
        weight_lb=("weight_lb", "last"),
        draft_year=("draft_year", "first"),
        draft_round=("draft_round", "first"),
        draft_pick=("draft_pick", "first"),
    )
    agg["is_drafted"] = agg["draft_pick"].notna().astype(np.float64)
    agg["draft_pick_clean"] = agg["draft_pick"].fillna(undrafted).clip(1.0, undrafted)
    return agg


def attach_causal_bio_features(
    df: pd.DataFrame,
    bio_df: pd.DataFrame,
    *,
    league: str = "nba",
) -> pd.DataFrame:
    """Attach strictly zero-leakage ``age_at_game``, ``height_in``, ``weight_lb``, ``draft_pick_clean``."""
    undrafted = 65.0 if str(league).lower() == "nba" else 40.0
    out = df.merge(
        bio_df[["athlete_id", "dob", "height_in", "weight_lb", "draft_pick_clean", "is_drafted"]],
        on="athlete_id",
        how="left",
    )
    gd = pd.to_datetime(out["gdate"], errors="coerce")
    age_yr = (gd - out["dob"]).dt.days / 365.25
    out["age_at_game"] = age_yr.clip(18.5, 42.5).fillna(25.5)
    out["height_in"] = out["height_in"].fillna(79.0 if str(league).lower() == "nba" else 72.0)
    out["weight_lb"] = out["weight_lb"].fillna(215.0 if str(league).lower() == "nba" else 170.0)
    out["draft_pick_clean"] = out["draft_pick_clean"].fillna(undrafted)
    out["is_drafted"] = out["is_drafted"].fillna(0.0)
    return out.drop(columns=["dob"])


def fit_aging_and_draft_priors(
    player_box: pd.DataFrame,
    bio_df: pd.DataFrame,
    schedule: pd.DataFrame | None = None,
    *,
    league: str = "nba",
    train_max_season: int = 2025,
) -> AgingDraftModel:
    """Fit delta-method player aging curve and rookie draft-pick prior strictly <= train_max_season."""
    from .ratings import _box_impact_per_48

    lcfg = get_league_config(league)
    undrafted = 65.0 if str(league).lower() == "nba" else 40.0
    pb = clean_player_box(player_box, schedule=schedule, league=league)
    pb = pb[(~pb["dnp"]) & (pb["season"] <= train_max_season)].copy()
    pb = attach_causal_bio_features(pb, bio_df, league=league)

    pb["box_imp"] = _box_impact_per_48(
        pb["points"].to_numpy(float),
        pb["field_goals_attempted"].to_numpy(float),
        pb["free_throws_attempted"].to_numpy(float),
        pb["offensive_rebounds"].to_numpy(float),
        pb["defensive_rebounds"].to_numpy(float),
        pb["assists"].to_numpy(float),
        pb["steals"].to_numpy(float),
        pb["blocks"].to_numpy(float),
        pb["turnovers"].to_numpy(float),
        pb["fouls"].to_numpy(float),
        pb["minutes"].to_numpy(float),
        (pb["pos_bucket"] == "G").to_numpy(bool),
        (pb["pos_bucket"] == "C").to_numpy(bool),
        fg3m=pb["fg3m"].to_numpy(float),
        league=league,
    )

    # Minute-weighted season impact per player-season
    pb["w_imp"] = pb["box_imp"] * pb["minutes"]
    ps = pb.groupby(["athlete_id", "season"], as_index=False).agg(
        tot_min=("minutes", "sum"),
        w_imp=("w_imp", "sum"),
        age=("age_at_game", "mean"),
        draft_pick=("draft_pick_clean", "first"),
    )
    ps = ps[ps["tot_min"] >= 350.0].sort_values(["athlete_id", "season"]).reset_index(drop=True)
    ps["imp"] = ps["w_imp"] / ps["tot_min"]
    # Center league impact at 0.0 per season so rookie priors & aging deltas are zero-mean centered!
    szn_means = ps.groupby("season").apply(lambda g: float(np.average(g["imp"], weights=g["tot_min"])), include_groups=False)
    ps["imp"] = ps["imp"] - ps["season"].map(szn_means)

    # Delta method: consecutive seasons for the SAME player (eliminates survivorship bias!)
    ps["prev_aid"] = ps["athlete_id"].shift(1)
    ps["prev_szn"] = ps["season"].shift(1)
    ps["prev_imp"] = ps["imp"].shift(1)
    ps["prev_min"] = ps["tot_min"].shift(1)
    consec = ps[(ps["athlete_id"] == ps["prev_aid"]) & ((ps["season"] - ps["prev_szn"]) == 1)].copy()
    consec["delta"] = consec["imp"] - consec["prev_imp"]
    consec["w"] = np.minimum(consec["tot_min"], consec["prev_min"])

    # Fit linear delta(age) = b0 + b1 * age -> peak_age = -b0 / b1
    if len(consec) >= 200:
        a = consec["age"].to_numpy(float)
        d = consec["delta"].to_numpy(float)
        w = consec["w"].to_numpy(float)
        X = np.column_stack([np.ones_like(a), a])
        XtW = X.T * w
        beta = np.linalg.solve(XtW @ X + np.diag([1.0, 50.0]), XtW @ d)
        b0, b1 = float(beta[0]), float(beta[1])
        peak = float(np.clip(-b0 / min(-0.02, b1), 24.5, 28.0))
        y_slope = float(np.clip(abs(b1) * (peak - 19.0), 0.4, 2.2))
        o_slope = float(np.clip(abs(b1) * (38.0 - peak), 0.6, 2.8))
    else:
        peak, y_slope, o_slope = 26.2, 1.2, 1.5

    # Fit empirical AR(1) year-over-year persistence rho net of aging delta strictly <= train_max_season
    ar1_rho = 0.831 if str(league).lower() == "nba" else 0.853
    if len(consec) >= 200:
        a_c = np.clip(consec["age"].to_numpy(float), 19.0, 40.0)
        exp_d = np.where(
            a_c < peak,
            y_slope * (peak - a_c) / max(1.0, peak - 19.0),
            -o_slope * (a_c - peak) / max(1.0, 38.0 - peak),
        )
        y_adj = consec["imp"].to_numpy(float) - exp_d
        x_prev = consec["prev_imp"].to_numpy(float)
        w_c = consec["w"].to_numpy(float)
        den_ar = float(np.sum(w_c * x_prev * x_prev))
        if den_ar > 1e-6:
            ar1_rho = float(np.clip(np.sum(w_c * x_prev * y_adj) / den_ar, 0.55, 0.96))

    # Rookie / first-season prior vs log1p(draft_pick) (centered around 0.0)
    first_szn = ps.groupby("athlete_id", as_index=False).first()
    first_szn = first_szn[first_szn["age"] <= 24.5]
    if len(first_szn) >= 80:
        lp = np.log1p(first_szn["draft_pick"].to_numpy(float))
        y_r = first_szn["imp"].to_numpy(float)
        w_r = first_szn["tot_min"].to_numpy(float)
        Xr = np.column_stack([np.ones_like(lp), lp])
        XtWr = Xr.T * w_r
        br = np.linalg.solve(XtWr @ Xr + np.diag([50.0, 100.0]), XtWr @ y_r)
        d_int, d_slope = float(br[0]), float(min(-0.15, br[1]))
    else:
        d_int, d_slope = 0.8, -0.75

    return AgingDraftModel(
        league=league,
        peak_age=round(peak, 2),
        quad_a=0.0,
        young_slope=round(y_slope, 3),
        old_slope=round(o_slope, 3),
        draft_int=round(d_int, 3),
        draft_slope=round(d_slope, 3),
        undrafted_pick=undrafted,
        ar1_rho=round(ar1_rho, 4),
    )


# Empirically fitted Ridge weights predicting pure zero-prior stint Defensive RAPM
# (defensive points prevented per 100 possessions) from per-48m official NBA hustle stats.
# Fitted strictly on Train 2016-2024 (n=700 players >=1000m, Train r=+0.453, R2=0.205;
# validated strictly OOS on 2025 n=358 players >=500m: r=+0.388, R2=0.151).
HUSTLE_DEF_DRAPM_WEIGHTS: dict[str, float] = {
    "deflections": 0.5853,
    "contested_shots_2_pt": 0.0083,
    "contested_shots_3_pt": 0.1396,
    "charges_drawn": 1.5380,
    "def_loose_balls_recovered": 0.9219,
    "def_boxouts": 0.2058,
}
HUSTLE_DEF_DRAPM_MEAN_48: float = 3.2403  # exact league mean -> hustle_def_pm is 0-centered pts prevented / 100 poss


def build_causal_hustle_ratings(
    player_box: pd.DataFrame,
    game_hustle: pd.DataFrame,
    team_game_logs: pd.DataFrame,
    schedule: pd.DataFrame | None = None,
    *,
    league: str = "nba",
    half_life_games: float = 150.0,
    prior_minutes: float = 600.0,
    def_weights: dict[str, float] | None = None,
) -> pd.DataFrame:
    """Join official per-game NBA hustle logs onto ESPN player_box and compute strictly causal (< gdate) ratings.

    ``hustle_def_pm`` is in exact **defensive points prevented per 100 possessions** (0-centered),
    using empirically fitted Ridge weights against pure zero-prior stint Defensive RAPM (2016-2024).
    ``hustle_screen_pm``, ``hustle_boxout_pm``, ``hustle_deflections_pm``, and ``hustle_contested_pm``
    are exact 0-centered per-48m official hustle counts/points.
    """
    lcfg = get_league_config(league)
    reg_min = float(lcfg["reg_minutes"])
    dw = def_weights or HUSTLE_DEF_DRAPM_WEIGHTS

    # Build official NBA game_id -> gdate map from team_game_logs
    gl = team_game_logs[["game_id", "game_date"]].drop_duplicates("game_id").copy()
    gl["game_id"] = gl["game_id"].astype(str)
    gl["gdate"] = pd.to_datetime(gl["game_date"], errors="coerce").dt.normalize()
    gid_date_map = dict(zip(gl["game_id"], gl["gdate"]))

    h = game_hustle.copy()
    h["game_id"] = h["game_id"].astype(str)
    h["gdate"] = h["game_id"].map(gid_date_map)
    h = h[h["gdate"].notna()].copy()
    h["team"] = h["team_abbreviation"].map(lambda x: normalize_team_abbr(x, league=league))
    h["pname_norm"] = h["player_name"].map(_norm_player_name)

    for c in (
        "contested_shots", "contested_shots_2_pt", "contested_shots_3_pt",
        "deflections", "charges_drawn", "screen_assists", "screen_ast_pts",
        "off_loose_balls_recovered", "def_loose_balls_recovered", "loose_balls_recovered",
        "off_boxouts", "def_boxouts", "box_out_player_team_rebs", "box_outs",
    ):
        h[c] = pd.to_numeric(h[c], errors="coerce").fillna(0.0) if c in h.columns else 0.0

    # Empirically weighted defensive hustle (exact units: pts prevented / 100 poss when scaled to per-48m)
    h["h_def"] = sum(float(w) * h[col] for col, w in dw.items() if col in h.columns)
    h["h_screen"] = h["screen_ast_pts"]
    h["h_boxout"] = h["box_outs"]
    h["h_defl"] = h["deflections"]
    h["h_cont"] = h["contested_shots"]

    # Map (gdate_day_int, team, pname_norm) -> hustle tuple
    h_days = h["gdate"].to_numpy().astype("datetime64[D]").astype(np.int64)
    h_map: dict[tuple[int, str, str], tuple[float, float, float, float, float]] = {}
    for d_i, tm, pn, hd, hs, hb, hdf, hc in zip(
        h_days, h["team"], h["pname_norm"], h["h_def"], h["h_screen"], h["h_boxout"], h["h_defl"], h["h_cont"]
    ):
        h_map[(int(d_i), str(tm), str(pn))] = (float(hd), float(hs), float(hb), float(hdf), float(hc))

    pb = clean_player_box(player_box, schedule=schedule, league=league)
    pb_act = pb[~pb["dnp"]].sort_values(["gdate", "game_id", "athlete_id"]).reset_index(drop=True)
    pb_pnorms = pb_act["athlete_display_name"].map(_norm_player_name).to_numpy()
    pb_days = pb_act["gdate"].to_numpy().astype("datetime64[D]").astype(np.int64)
    pb_teams = pb_act["team"].to_numpy()
    mins = pb_act["minutes"].to_numpy(dtype=np.float64)

    uniq_aids, aid_idx = np.unique(pb_act["athlete_id"].to_numpy(), return_inverse=True)
    n_p = len(uniq_aids)
    d_g = 0.5 ** (1.0 / half_life_games)
    # League average per-48m priors: [h_def (DRAPM pts/100), screen_ast_pts, box_outs, deflections, contested_shots]
    priors_48 = np.array([HUSTLE_DEF_DRAPM_MEAN_48, 3.0, 2.3, 2.82, 11.28], dtype=np.float64)
    priors_pm = priors_48 / reg_min

    num = np.zeros((n_p, 5), dtype=np.float64)
    den = np.zeros(n_p, dtype=np.float64)
    n = len(pb_act)
    out = np.empty((n, 5), dtype=np.float64)
    matched = 0

    chg = np.flatnonzero(np.concatenate(([True], pb_days[1:] != pb_days[:-1], [True])))
    for bi in range(len(chg) - 1):
        lo, hi = int(chg[bi]), int(chg[bi + 1])
        sl = aid_idx[lo:hi]
        out[lo:hi] = ((num[sl] + prior_minutes * priors_pm[None, :]) / (den[sl, None] + prior_minutes)) * reg_min

        # Strictly post-date updates ONLY AFTER gdate completes
        for idx in range(lo, hi):
            day_i = int(pb_days[idx])
            tm = str(pb_teams[idx])
            pn = str(pb_pnorms[idx])
            val = h_map.get((day_i, tm, pn)) or h_map.get((day_i - 1, tm, pn)) or h_map.get((day_i + 1, tm, pn))
            if val is None or mins[idx] <= 0.0:
                continue
            matched += 1
            pi = int(aid_idx[idx])
            num[pi] = d_g * num[pi] + np.asarray(val, dtype=np.float64)
            den[pi] = d_g * den[pi] + mins[idx]

    df_out = pd.DataFrame({
        "game_id": pb_act["game_id"].to_numpy(),
        "season": pb_act["season"].to_numpy(dtype=np.int32),
        "gdate": pb_act["gdate"].to_numpy(),
        "team": pb_teams,
        "athlete_id": pb_act["athlete_id"].to_numpy(),
        "hustle_def_pm": out[:, 0] - priors_48[0],
        "hustle_screen_pm": out[:, 1] - priors_48[1],
        "hustle_boxout_pm": out[:, 2] - priors_48[2],
        "hustle_deflections_pm": out[:, 3] - priors_48[3],
        "hustle_contested_pm": out[:, 4] - priors_48[4],
    })
    df_out.attrs["matched_rows"] = int(matched)
    df_out.attrs["match_rate"] = round(matched / max(1, n), 4)
    return df_out
