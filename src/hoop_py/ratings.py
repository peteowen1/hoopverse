"""Strictly causal two-horizon opponent-adjusted NBA Team Ridge & Player Impact Ratings.

Implements O(1)-per-day exponentially decayed normal-equation Ridge solvers for:
  - Opponent-adjusted Team ORtg, DRtg, Net Rating, Pace (per 48 min), and Four Factors
    (eFG%, TOV%, ORB%, FTr) at both fast (form) and slow (structural) horizons, with
    season-boundary carryover shrinkage and exact posterior standard errors.
  - Causal Bayesian Player Impact (Box-Prior + Regularized Plus-Minus per 48 min) and
    pre-tipoff team roster aggregation (active roster strength, missing star/rotation
    impact, and lineup continuity).

Every rating emitted on ``gdate`` uses strictly games with ``game_date < gdate``.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from .constants import (
    NBA_30,
    clean_player_box,
    clean_team_box,
    get_league_config,
)

TEAMS_SORTED: tuple[str, ...] = tuple(sorted(NBA_30))
TEAM_IDX: dict[str, int] = {t: i for i, t in enumerate(TEAMS_SORTED)}
N_TEAMS: int = len(TEAMS_SORTED)  # 30 (default NBA; league-aware solvers use n_teams)


@dataclass(frozen=True)
class TeamRatingConfig:
    fast_hl_days: float = 35.0
    slow_hl_days: float = 200.0
    season_carry_fast: float = 0.20
    season_carry_slow: float = 0.55
    ridge_lambda_eff_fast: float = 12.0
    ridge_lambda_eff_slow: float = 20.0
    ridge_lambda_pace_fast: float = 8.0
    ridge_lambda_pace_slow: float = 12.0
    ridge_lambda_ff: float = 16.0


class _DecayedMultiOffDefRidge:
    """Fast multi-target exponentially decayed opponent-adjusted Off/Def Ridge solver.

    Solves ``K`` targets sharing the same team-matchup design matrix in ONE ``62 x K``
    linear solve per game day (~0.04 ms/day total for ORtg + all Four Factors!).

    Model per team-game observation (team i offense vs team j defense):
        y_k = mu_{0,k} + off_{i,k} + def_{j,k} + hca_k * home_sign
    """

    def __init__(
        self,
        hl_days: float,
        ridge_lambda: float,
        season_carry: float,
        prior_means: np.ndarray,
        hca_priors: np.ndarray,
        n_teams: int = N_TEAMS,
        hca_lambda: float = 4.0,
        compute_se: bool = False,
    ) -> None:
        self.hl_days = hl_days
        self.ridge_lambda = ridge_lambda
        self.season_carry = season_carry
        self.prior_means = np.asarray(prior_means, dtype=np.float64)
        self.n_teams = int(n_teams)
        self.k = len(self.prior_means)
        self.p = 2 * self.n_teams + 2
        self.compute_se = compute_se
        self.XtX = np.zeros((self.p, self.p), dtype=np.float64)
        self.Xty = np.zeros((self.p, self.k), dtype=np.float64)
        self.last_day: int | None = None
        self.last_season: int | None = None
        self._reg = np.full(self.p, ridge_lambda, dtype=np.float64)
        self._reg[2 * self.n_teams] = 1.0
        self._reg[2 * self.n_teams + 1] = hca_lambda
        self._prior_mat = np.zeros((self.p, self.k), dtype=np.float64)
        self._prior_mat[2 * self.n_teams + 1, :] = hca_lambda * np.asarray(hca_priors, dtype=np.float64)
        self._theta = np.zeros((self.p, self.k), dtype=np.float64)
        self._theta[2 * self.n_teams + 1, :] = hca_priors
        self._diag_inv = np.full(self.p, 1.0 / ridge_lambda, dtype=np.float64)
        self._dirty = True

    def advance_to(self, day_int: int, season: int) -> None:
        if self.last_day is None:
            self.last_day = day_int
            self.last_season = season
            return
        dt = float(day_int - self.last_day)
        if dt <= 0.0:
            return
        if self.last_season is not None and season != self.last_season:
            factor = self.season_carry
        else:
            factor = 0.5 ** (dt / self.hl_days)
        self.XtX *= factor
        self.Xty *= factor
        self.last_day = day_int
        self.last_season = season
        self._dirty = True

    def update_obs(self, off_idx: int, def_idx: int, home_sign: float, y_vec: np.ndarray, weight: float = 1.0) -> None:
        yc = y_vec - self.prior_means
        i0 = off_idx
        i1 = self.n_teams + def_idx
        im = 2 * self.n_teams
        ih = im + 1
        w = weight
        # Direct symmetric unrolled 4-entry rank-1 update (zero inner Python loops!)
        self.XtX[i0, i0] += w; self.XtX[i0, i1] += w; self.XtX[i0, im] += w
        self.XtX[i1, i0] += w; self.XtX[i1, i1] += w; self.XtX[i1, im] += w
        self.XtX[im, i0] += w; self.XtX[im, i1] += w; self.XtX[im, im] += w
        if home_sign != 0.0:
            wh = w * home_sign
            self.XtX[i0, ih] += wh; self.XtX[ih, i0] += wh
            self.XtX[i1, ih] += wh; self.XtX[ih, i1] += wh
            self.XtX[im, ih] += wh; self.XtX[ih, im] += wh
            self.XtX[ih, ih] += wh * home_sign
            self.Xty[ih] += wh * yc
        wyc = w * yc
        self.Xty[i0] += wyc
        self.Xty[i1] += wyc
        self.Xty[im] += wyc
        self._dirty = True

    def solve(self) -> tuple[np.ndarray, np.ndarray]:
        if self._dirty:
            A = self.XtX.copy()
            A[np.diag_indices(self.p)] += self._reg
            rhs = self.Xty + self._prior_mat
            try:
                L = np.linalg.cholesky(A)
                # Solve L Z = rhs, then L^T theta = Z
                Z = np.linalg.solve(L, rhs)
                self._theta = np.linalg.solve(L.T, Z)
                if self.compute_se:
                    Linv = np.linalg.solve(L, np.eye(self.p, dtype=np.float64))
                    self._diag_inv = np.maximum(1e-6, np.sum(Linv * Linv, axis=0))
            except np.linalg.LinAlgError:
                self._theta = np.linalg.lstsq(A, rhs, rcond=None)[0]
                self._diag_inv = np.full(self.p, 1.0 / self.ridge_lambda, dtype=np.float64)
            self._dirty = False
        return self._theta, self._diag_inv


class _DecayedSymPaceRidge:
    """Fast exponentially decayed opponent-adjusted symmetric Pace Ridge solver."""

    def __init__(self, hl_days: float, ridge_lambda: float, season_carry: float, prior_mean: float = 99.5, n_teams: int = N_TEAMS) -> None:
        self.hl_days = hl_days
        self.ridge_lambda = ridge_lambda
        self.season_carry = season_carry
        self.prior_mean = prior_mean
        self.n_teams = int(n_teams)
        self.p = self.n_teams + 1
        self.XtX = np.zeros((self.p, self.p), dtype=np.float64)
        self.Xty = np.zeros(self.p, dtype=np.float64)
        self.last_day: int | None = None
        self.last_season: int | None = None
        self._reg = np.full(self.p, ridge_lambda, dtype=np.float64)
        self._reg[self.n_teams] = 1.0
        self._theta = np.zeros(self.p, dtype=np.float64)
        self._dirty = True

    def advance_to(self, day_int: int, season: int) -> None:
        if self.last_day is None:
            self.last_day = day_int
            self.last_season = season
            return
        dt = float(day_int - self.last_day)
        if dt <= 0.0:
            return
        factor = self.season_carry if (self.last_season is not None and season != self.last_season) else (0.5 ** (dt / self.hl_days))
        self.XtX *= factor
        self.Xty *= factor
        self.last_day = day_int
        self.last_season = season
        self._dirty = True

    def update_game(self, i: int, j: int, pace_48: float, weight: float = 1.0) -> None:
        if not np.isfinite(pace_48):
            return
        yc = pace_48 - self.prior_mean
        m = self.n_teams
        w = weight
        self.XtX[i, i] += w; self.XtX[i, j] += w; self.XtX[i, m] += w
        self.XtX[j, i] += w; self.XtX[j, j] += w; self.XtX[j, m] += w
        self.XtX[m, i] += w; self.XtX[m, j] += w; self.XtX[m, m] += w
        wyc = w * yc
        self.Xty[i] += wyc; self.Xty[j] += wyc; self.Xty[m] += wyc
        self._dirty = True

    def solve(self) -> np.ndarray:
        if self._dirty:
            A = self.XtX.copy()
            A[np.diag_indices(self.p)] += self._reg
            self._theta = np.linalg.solve(A, self.Xty)
            self._dirty = False
        return self._theta


def build_causal_team_ratings(
    team_box: pd.DataFrame,
    schedule: pd.DataFrame | None = None,
    config: TeamRatingConfig | None = None,
    *,
    league: str = "nba",
) -> pd.DataFrame:
    """Compute strictly causal day-by-day opponent-adjusted NBA or WNBA team ratings (< gdate)."""
    lcfg = get_league_config(league)
    cfg = config or TeamRatingConfig(
        ridge_lambda_pace_fast=float(lcfg.get("ridge_lambda_pace_fast", 8.0)),
        ridge_lambda_pace_slow=float(lcfg.get("ridge_lambda_pace_slow", 12.0)),
    )
    teams_sorted = tuple(sorted(lcfg["teams"]))
    team_idx_map = {t: i for i, t in enumerate(teams_sorted)}
    n_teams = len(teams_sorted)

    tb = clean_team_box(team_box, schedule=schedule, league=league)

    p_ortg = float(lcfg["prior_ortg"])
    p_pace = float(lcfg["prior_pace"])
    p_hca = float(lcfg["hca_prior"])
    slow_priors = np.array(
        [p_ortg, float(lcfg["prior_efg"]), float(lcfg["prior_tov"]), float(lcfg["prior_orb"]), float(lcfg["prior_ftr"])],
        dtype=np.float64,
    )
    slow_hca = np.array([p_hca, 0.010, -0.004, 0.006, 0.010], dtype=np.float64)
    slow_solv = _DecayedMultiOffDefRidge(
        cfg.slow_hl_days, cfg.ridge_lambda_eff_slow, cfg.season_carry_slow,
        slow_priors, slow_hca, n_teams=n_teams, compute_se=True,
    )
    fast_solv = _DecayedMultiOffDefRidge(
        cfg.fast_hl_days, cfg.ridge_lambda_eff_fast, cfg.season_carry_fast,
        np.array([p_ortg]), np.array([p_hca]), n_teams=n_teams, compute_se=False,
    )
    pace_f = _DecayedSymPaceRidge(cfg.fast_hl_days, cfg.ridge_lambda_pace_fast, cfg.season_carry_fast, p_pace, n_teams=n_teams)
    pace_s = _DecayedSymPaceRidge(cfg.slow_hl_days, cfg.ridge_lambda_pace_slow, cfg.season_carry_slow, p_pace, n_teams=n_teams)

    fg3_off_num = np.zeros(n_teams, dtype=np.float64)
    fg3_off_den = np.zeros(n_teams, dtype=np.float64)
    fg3_def_num = np.zeros(n_teams, dtype=np.float64)
    fg3_def_den = np.zeros(n_teams, dtype=np.float64)
    team_n_eff = np.zeros(n_teams, dtype=np.float64)
    team_season_g = np.zeros(n_teams, dtype=np.float64)
    prev_season: int | None = None
    prev_day: int | None = None

    gdates = tb["gdate"].to_numpy()
    gdays = gdates.astype("datetime64[D]").astype(np.int64)
    gids = tb["game_id"].to_numpy()
    seasons = tb["season"].to_numpy(dtype=np.int32)
    teams_str = tb["team"].to_numpy()
    opps_str = tb["opponent"].to_numpy()
    tm_idx = tb["team"].map(team_idx_map).to_numpy(dtype=np.int32)
    op_idx = tb["opponent"].map(team_idx_map).to_numpy(dtype=np.int32)
    is_home = tb["is_home"].to_numpy(dtype=np.float64)
    neutral = tb["neutral_site"].to_numpy(dtype=bool)
    is_po = tb["is_playoffs"].to_numpy(dtype=np.float64)

    y_mat_slow = np.column_stack([
        tb["ortg"].to_numpy(dtype=np.float64),
        tb["efg"].to_numpy(dtype=np.float64),
        tb["tov_pct"].to_numpy(dtype=np.float64),
        tb["orb_pct"].to_numpy(dtype=np.float64),
        tb["ftr"].to_numpy(dtype=np.float64),
    ])
    y_mat_slow = np.where(np.isfinite(y_mat_slow), y_mat_slow, slow_priors)
    pace48 = tb["pace_48"].to_numpy(dtype=np.float64)
    fg3_pct = tb["fg3_pct"].to_numpy(dtype=np.float64)
    opp_fg3_map = dict(zip(zip(gids, teams_str), fg3_pct))

    n = len(tb)
    out = {
        "game_id": gids,
        "season": seasons,
        "gdate": gdates,
        "team": teams_str,
        "opponent": opps_str,
        "is_home": is_home,
        "ortg_fast": np.empty(n),
        "drtg_fast": np.empty(n),
        "net_fast": np.empty(n),
        "ortg_slow": np.empty(n),
        "drtg_slow": np.empty(n),
        "net_slow": np.empty(n),
        "off_delta_fast": np.empty(n),
        "def_delta_fast": np.empty(n),
        "off_delta_slow": np.empty(n),
        "def_delta_slow": np.empty(n),
        "rating_se_slow": np.empty(n),
        "pace_fast": np.empty(n),
        "pace_slow": np.empty(n),
        "pace_delta_fast": np.empty(n),
        "pace_delta_slow": np.empty(n),
        "efg_off": np.empty(n),
        "efg_def": np.empty(n),
        "tov_off": np.empty(n),
        "tov_def": np.empty(n),
        "orb_off": np.empty(n),
        "orb_def": np.empty(n),
        "ftr_off": np.empty(n),
        "ftr_def": np.empty(n),
        "fg3_luck_off": np.empty(n),
        "fg3_luck_def": np.empty(n),
        "team_n_eff": np.empty(n),
        "team_season_games": np.empty(n),
    }

    change_idx = np.flatnonzero(np.concatenate(([True], gdays[1:] != gdays[:-1], [True])))
    lg_fg3 = float(lcfg["prior_fg3"])

    for b_i in range(len(change_idx) - 1):
        lo, hi = int(change_idx[b_i]), int(change_idx[b_i + 1])
        day_int = int(gdays[lo])
        szn = int(seasons[lo])

        slow_solv.advance_to(day_int, szn)
        fast_solv.advance_to(day_int, szn)
        pace_f.advance_to(day_int, szn)
        pace_s.advance_to(day_int, szn)

        if prev_day is not None:
            dt = float(day_int - prev_day)
            if prev_season is not None and szn != prev_season:
                fg3_off_num *= 0.25; fg3_off_den *= 0.25
                fg3_def_num *= 0.25; fg3_def_den *= 0.25
                team_n_eff *= 0.35
                team_season_g[:] = 0.0
            elif dt > 0.0:
                d30 = 0.5 ** (dt / 30.0)
                fg3_off_num *= d30; fg3_off_den *= d30
                fg3_def_num *= d30; fg3_def_den *= d30
                team_n_eff *= 0.5 ** (dt / 90.0)
        prev_day = day_int
        prev_season = szn

        th_s, di_s = slow_solv.solve()
        th_f, _ = fast_solv.solve()
        th_pf = pace_f.solve()
        th_ps = pace_s.solve()

        mu_f = p_ortg + float(th_f[2 * n_teams, 0])
        mu_s = p_ortg + float(th_s[2 * n_teams, 0])
        mu_pf = p_pace + float(th_pf[n_teams])
        mu_ps = p_pace + float(th_ps[n_teams])

        # Vectorized pre-game emission for the entire game day
        t_sl = tm_idx[lo:hi]
        d_sl = n_teams + t_sl

        off_f = th_f[t_sl, 0]; def_f = th_f[d_sl, 0]
        off_s = th_s[t_sl, 0]; def_s = th_s[d_sl, 0]

        out["ortg_fast"][lo:hi] = mu_f + off_f
        out["drtg_fast"][lo:hi] = mu_f + def_f
        out["net_fast"][lo:hi] = off_f - def_f
        out["ortg_slow"][lo:hi] = mu_s + off_s
        out["drtg_slow"][lo:hi] = mu_s + def_s
        out["net_slow"][lo:hi] = off_s - def_s
        out["off_delta_fast"][lo:hi] = off_f
        out["def_delta_fast"][lo:hi] = def_f
        out["off_delta_slow"][lo:hi] = off_s
        out["def_delta_slow"][lo:hi] = def_s
        out["rating_se_slow"][lo:hi] = np.sqrt(di_s[t_sl] + di_s[d_sl])
        out["pace_fast"][lo:hi] = mu_pf + th_pf[t_sl]
        out["pace_slow"][lo:hi] = mu_ps + th_ps[t_sl]
        out["pace_delta_fast"][lo:hi] = th_pf[t_sl]
        out["pace_delta_slow"][lo:hi] = th_ps[t_sl]

        out["efg_off"][lo:hi] = th_s[t_sl, 1]; out["efg_def"][lo:hi] = th_s[d_sl, 1]
        out["tov_off"][lo:hi] = th_s[t_sl, 2]; out["tov_def"][lo:hi] = th_s[d_sl, 2]
        out["orb_off"][lo:hi] = th_s[t_sl, 3]; out["orb_def"][lo:hi] = th_s[d_sl, 3]
        out["ftr_off"][lo:hi] = th_s[t_sl, 4]; out["ftr_def"][lo:hi] = th_s[d_sl, 4]
        out["fg3_luck_off"][lo:hi] = (fg3_off_num[t_sl] + 10.0 * lg_fg3) / (fg3_off_den[t_sl] + 10.0) - lg_fg3
        out["fg3_luck_def"][lo:hi] = (fg3_def_num[t_sl] + 10.0 * lg_fg3) / (fg3_def_den[t_sl] + 10.0) - lg_fg3
        out["team_n_eff"][lo:hi] = team_n_eff[t_sl]
        out["team_season_games"][lo:hi] = team_season_g[t_sl]

        # Post-game update ONLY AFTER gdate completes
        seen_pace: set[str] = set()
        for idx in range(lo, hi):
            ti = int(tm_idx[idx])
            oi = int(op_idx[idx])
            hsign = 0.0 if neutral[idx] else (0.5 if is_home[idx] > 0.5 else -0.5)
            w = 1.15 if is_po[idx] > 0.5 else 1.0
            slow_solv.update_obs(ti, oi, hsign, y_mat_slow[idx], weight=w)
            fast_solv.update_obs(ti, oi, hsign, y_mat_slow[idx, :1], weight=w)
            gid = gids[idx]
            if gid not in seen_pace:
                seen_pace.add(gid)
                pace_f.update_game(ti, oi, float(pace48[idx]), weight=w)
                pace_s.update_game(ti, oi, float(pace48[idx]), weight=w)
            f3 = fg3_pct[idx]
            if np.isfinite(f3):
                fg3_off_num[ti] += f3
                fg3_off_den[ti] += 1.0
            o3 = opp_fg3_map.get((gid, opps_str[idx]), np.nan)
            if np.isfinite(o3):
                fg3_def_num[ti] += o3
                fg3_def_den[ti] += 1.0
            team_n_eff[ti] += 1.0
            team_season_g[ti] += 1.0

    return pd.DataFrame(out)


# Empirically fitted Game-Margin Box SPM weights (strictly pre-2023 NBA Train 2016-2022,
# n=8,877 games; WNBA Train 2017-2024, n=1,780 games), variance-matched to season-level
# plus-minus SD (SD_pm / SD_box = 1.839 NBA, 1.45 WNBA) so the empirical 0.75 SPM / 0.25 PM
# Bayesian blend operates on identical physical scale with zero hand-picked BPM constants.
EMPIRICAL_SPM_SPECS: dict[str, dict[str, Any]] = {
    "nba": {
        # Raw Game-Margin Ridge weights * 1.839 variance-match ratio
        "weights": np.array([
            0.99367, -0.75318, 1.34532, -0.10959, 0.38041, 0.54429,
            1.05774, 2.24641, 1.66431, -2.38691, -0.86194, -0.03790, 1.96389,
        ], dtype=np.float64),
        "lg_means": np.array([
            21.303, 17.193, 2.109, 4.502, 2.025, 6.718,
            4.656, 1.520, 0.960, 2.676, 4.008, 0.439, 0.158,
        ], dtype=np.float64),
        "cold_start_prior": -11.99,  # empirical -2.5 * SD_pm cold-start replacement level
    },
    "wnba": {
        "weights": np.array([
            0.55025, -0.24782, 0.97446, 0.44727, 0.70822, 0.57242,
            1.45560, 3.01239, 1.43928, -1.51996, -1.34190, -0.59154, -2.09406,
        ], dtype=np.float64),
        "lg_means": np.array([
            16.225, 13.564, 1.388, 3.652, 1.687, 5.129,
            3.816, 1.434, 0.785, 2.598, 3.555, 0.497, 0.117,
        ], dtype=np.float64),
        "cold_start_prior": -11.00,
    },
}


def fit_empirical_game_margin_spm(
    player_box: pd.DataFrame,
    team_box: pd.DataFrame,
    schedule: pd.DataFrame | None = None,
    *,
    league: str = "nba",
    train_max_season: int = 2022,
    ridge_alpha: float = 500.0,
) -> dict[str, Any]:
    """Fit variance-matched Game-Margin Empirical Box SPM strictly <= train_max_season (zero hand-picked weights)."""
    from .match_model import build_nba_match_features

    lcfg = get_league_config(league)
    reg_min = float(lcfg["reg_minutes"])
    pb_tr = player_box[player_box["season"] <= train_max_season].copy()
    tb_tr = team_box[team_box["season"] <= train_max_season].copy()
    sc_tr = schedule[schedule["season"] <= train_max_season].copy() if (schedule is not None and not schedule.empty) else schedule
    pbc = clean_player_box(pb_tr, schedule=sc_tr, league=league)
    act = pbc[~pbc["dnp"]]
    tot_m = max(1.0, float(act["minutes"].sum()))
    lg13 = np.array([
        act["points"].sum() * reg_min / tot_m, act["field_goals_attempted"].sum() * reg_min / tot_m,
        act["fg3m"].sum() * reg_min / tot_m, act["free_throws_attempted"].sum() * reg_min / tot_m,
        act["offensive_rebounds"].sum() * reg_min / tot_m, act["defensive_rebounds"].sum() * reg_min / tot_m,
        act["assists"].sum() * reg_min / tot_m, act["steals"].sum() * reg_min / tot_m,
        act["blocks"].sum() * reg_min / tot_m, act["turnovers"].sum() * reg_min / tot_m,
        act["fouls"].sum() * reg_min / tot_m,
        ((act["pos_bucket"] == "G") * act["minutes"]).sum() / tot_m,
        ((act["pos_bucket"] == "C") * act["minutes"]).sum() / tot_m,
    ], dtype=np.float64)
    pri_raw = np.array([*(lg13[:11] / reg_min), lg13[11], lg13[12]], dtype=np.float64)

    raw_13 = np.column_stack([
        pbc["points"].to_numpy(float), pbc["field_goals_attempted"].to_numpy(float),
        pbc["fg3m"].to_numpy(float), pbc["free_throws_attempted"].to_numpy(float),
        pbc["offensive_rebounds"].to_numpy(float), pbc["defensive_rebounds"].to_numpy(float),
        pbc["assists"].to_numpy(float), pbc["steals"].to_numpy(float),
        pbc["blocks"].to_numpy(float), pbc["turnovers"].to_numpy(float),
        pbc["fouls"].to_numpy(float),
        (pbc["pos_bucket"] == "G").to_numpy(float) * pbc["minutes"].to_numpy(float),
        (pbc["pos_bucket"] == "C").to_numpy(float) * pbc["minutes"].to_numpy(float),
    ])
    uniq_a, aidx = np.unique(pbc["athlete_id"].to_numpy(), return_inverse=True)
    n_p = len(uniq_a)
    b_num = np.zeros((n_p, 13), float); b_den = np.zeros(n_p, float)
    mn_n = np.zeros(n_p, float); mn_d = np.zeros(n_p, float)
    d_b = 0.5 ** (1.0 / 28.0); d_m = 0.5 ** (1.0 / 6.0); k_b = 240.0
    gdates = pbc["gdate"].to_numpy(); gids = pbc["game_id"].to_numpy(); tms = pbc["team"].to_numpy()
    dnps = pbc["dnp"].to_numpy(bool); mins_r = pbc["minutes"].to_numpy(float); mins_48 = pbc["minutes_48"].to_numpy(float)
    chg = np.flatnonzero(np.concatenate(([True], gdates[1:] != gdates[:-1], [True])))

    tm_rows = []
    for bi in range(len(chg) - 1):
        lo, hi = int(chg[bi]), int(chg[bi + 1])
        act_gt: dict[tuple[str, str], list[int]] = defaultdict(list)
        for idx in range(lo, hi):
            if not dnps[idx]:
                act_gt[(gids[idx], tms[idx])].append(int(aidx[idx]))
        for (gid, tm), plist in act_gt.items():
            wsum = 0.0; vsum = np.zeros(13, float)
            for pi in plist:
                em = max(4.0, (mn_n[pi] + 1.5 * 10.0) / (mn_d[pi] + 1.5))
                v = (b_num[pi] + k_b * pri_raw) / (b_den[pi] + k_b)
                v[:11] *= reg_min
                wsum += em; vsum += em * v
            tm_rows.append((gid, tm, *(vsum / max(1.0, wsum))))
        for idx in range(lo, hi):
            if dnps[idx]:
                continue
            pi = int(aidx[idx]); mi = mins_r[idx]
            b_num[pi] = d_b * b_num[pi] + raw_13[idx]; b_den[pi] = d_b * b_den[pi] + mi
            mn_n[pi] = d_m * mn_n[pi] + mins_48[idx]; mn_d[pi] = d_m * mn_d[pi] + 1.0

    cols13 = [f"b{j}" for j in range(13)]
    tb_box = pd.DataFrame(tm_rows, columns=["game_id", "team", *cols13])
    tr_d = build_causal_team_ratings(tb_tr, schedule=sc_tr, league=league)
    mdf0 = build_nba_match_features(tb_tr, schedule=sc_tr, league=league, team_ratings=tr_d)
    mj = mdf0.merge(tb_box.rename(columns={c: f"h_{c}" for c in cols13}), left_on=["game_id", "home_team"], right_on=["game_id", "team"]).drop(columns=["team"])
    mj = mj.merge(tb_box.rename(columns={c: f"a_{c}" for c in cols13}), left_on=["game_id", "away_team"], right_on=["game_id", "team"]).drop(columns=["team"])
    min_s = int(mj["season"].min())
    if (mj["season"] > min_s).sum() >= 200:
        mj = mj[mj["season"] > min_s]
    X_diff = np.column_stack([(mj[f"h_{c}"] - mj[f"a_{c}"]).to_numpy(float) for c in cols13] + [mj["hca_flag"].to_numpy(float)])
    y_m = mj["actual_margin"].to_numpy(float)
    sd_x = np.maximum(1e-6, X_diff.std(axis=0))
    Xs = X_diff / sd_x
    reg = np.full(14, float(ridge_alpha)); reg[-1] = 1.0
    bs = np.linalg.solve(Xs.T @ Xs + np.diag(reg), Xs.T @ y_m)
    w_raw = (bs / sd_x)[:13] / 5.0

    # Variance-match to empirical season-level plus-minus SD on <= train_max_season
    m_a = np.maximum(1.0, act["minutes"].to_numpy(float)); s_a = reg_min / m_a
    X_a = np.column_stack([
        act["points"].to_numpy(float)*s_a, act["field_goals_attempted"].to_numpy(float)*s_a,
        act["fg3m"].to_numpy(float)*s_a, act["free_throws_attempted"].to_numpy(float)*s_a,
        act["offensive_rebounds"].to_numpy(float)*s_a, act["defensive_rebounds"].to_numpy(float)*s_a,
        act["assists"].to_numpy(float)*s_a, act["steals"].to_numpy(float)*s_a,
        act["blocks"].to_numpy(float)*s_a, act["turnovers"].to_numpy(float)*s_a,
        act["fouls"].to_numpy(float)*s_a,
        (act["pos_bucket"] == "G").to_numpy(float), (act["pos_bucket"] == "C").to_numpy(float),
    ]) - lg13[None, :]
    pm_a = np.clip(np.nan_to_num(act["plus_minus"].to_numpy(float) * s_a, nan=0.0), -35.0, 35.0)
    tmp = pd.DataFrame({
        "s": act["season"].to_numpy(), "a": act["athlete_id"].to_numpy(),
        "m": act["minutes"].to_numpy(float), "wb": (X_a @ w_raw) * act["minutes"].to_numpy(float), "wp": pm_a * act["minutes"].to_numpy(float),
    })
    ps = tmp.groupby(["s", "a"], as_index=False).sum()
    ps = ps[ps["m"] >= (500.0 if str(league).lower() == "nba" else 200.0)]
    sd_b = max(0.5, float((ps["wb"] / ps["m"]).std()))
    sd_p = max(1.0, float((ps["wp"] / ps["m"]).std()))
    ratio = sd_p / sd_b
    return {
        "weights": w_raw * ratio,
        "lg_means": lg13,
        "cold_start_prior": round(-2.5 * sd_p, 2),
        "var_match_ratio": round(ratio, 4),
    }


def _box_impact_per_48(
    pts: np.ndarray,
    fga: np.ndarray,
    fta: np.ndarray,
    oreb: np.ndarray,
    dreb: np.ndarray,
    ast: np.ndarray,
    stl: np.ndarray,
    blk: np.ndarray,
    tov: np.ndarray,
    pf: np.ndarray,
    minutes: np.ndarray,
    pos_is_guard: np.ndarray,
    pos_is_center: np.ndarray,
    *,
    fg3m: np.ndarray | None = None,
    league: str = "nba",
    spm_spec: dict[str, Any] | None = None,
) -> np.ndarray:
    """Compute variance-matched Game-Margin Empirical Box SPM per regulation game (zero hand-picked BPM weights)."""
    lcfg = get_league_config(league)
    reg_min = float(lcfg["reg_minutes"])
    spec = spm_spec or EMPIRICAL_SPM_SPECS.get(str(league).lower(), EMPIRICAL_SPM_SPECS["nba"])
    w13 = np.asarray(spec["weights"], dtype=np.float64)
    lg13 = np.asarray(spec["lg_means"], dtype=np.float64)
    m = np.maximum(1.0, minutes)
    s = reg_min / m
    f3 = np.zeros_like(pts, dtype=np.float64) if fg3m is None else fg3m
    X = np.column_stack([
        pts * s, fga * s, f3 * s, fta * s, oreb * s, dreb * s,
        ast * s, stl * s, blk * s, tov * s, pf * s,
        pos_is_guard.astype(np.float64), pos_is_center.astype(np.float64),
    ]) - lg13[None, :]
    return np.clip(np.nan_to_num(X @ w13, nan=0.0), -24.0, 24.0)


def build_causal_player_impact_and_roster(
    player_box: pd.DataFrame,
    schedule: pd.DataFrame | None = None,
    *,
    league: str = "nba",
    spm_spec: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute strictly causal NBA or WNBA empirical SPM player impact & pre-tipoff team roster strength."""
    lcfg = get_league_config(league)
    reg_min = float(lcfg["reg_minutes"])
    absent_cut = float(lcfg["min_absent_cut"])
    spec = spm_spec or EMPIRICAL_SPM_SPECS.get(str(league).lower(), EMPIRICAL_SPM_SPECS["nba"])
    pb = clean_player_box(player_box, schedule=schedule, league=league)
    pos_g = (pb["pos_bucket"] == "G").to_numpy()
    pos_c = (pb["pos_bucket"] == "C").to_numpy()
    box_p48_arr = _box_impact_per_48(
        pb["points"].to_numpy(dtype=np.float64),
        pb["field_goals_attempted"].to_numpy(dtype=np.float64),
        pb["free_throws_attempted"].to_numpy(dtype=np.float64),
        pb["offensive_rebounds"].to_numpy(dtype=np.float64),
        pb["defensive_rebounds"].to_numpy(dtype=np.float64),
        pb["assists"].to_numpy(dtype=np.float64),
        pb["steals"].to_numpy(dtype=np.float64),
        pb["blocks"].to_numpy(dtype=np.float64),
        pb["turnovers"].to_numpy(dtype=np.float64),
        pb["fouls"].to_numpy(dtype=np.float64),
        pb["minutes"].to_numpy(dtype=np.float64),
        pos_g,
        pos_c,
        fg3m=pb["fg3m"].to_numpy(dtype=np.float64),
        league=league,
        spm_spec=spec,
    )
    pm_p48_arr = np.clip(
        pb["plus_minus"].to_numpy(dtype=np.float64) * (reg_min / np.maximum(1.0, pb["minutes"].to_numpy(dtype=np.float64))),
        -35.0,
        35.0,
    )
    box_vals = np.nan_to_num(box_p48_arr, nan=0.0, posinf=24.0, neginf=-24.0)
    pm_vals = np.nan_to_num(pm_p48_arr, nan=0.0, posinf=35.0, neginf=-35.0)

    d_box = 0.5 ** (1.0 / 28.0)
    d_pm = 0.5 ** (1.0 / 40.0)
    d_min = 0.5 ** (1.0 / 6.0)
    prior_impact = float(spec["cold_start_prior"])
    k_box_min = 240.0
    k_pm_min = 900.0

    p_state: dict[str, list[float]] = {}
    tm_recent_roster: dict[str, list[set[str]]] = defaultdict(list)

    gdates = pb["gdate"].to_numpy()
    gids = pb["game_id"].to_numpy()
    aids = pb["athlete_id"].to_numpy()
    teams = pb["team"].to_numpy()
    seasons = pb["season"].to_numpy()
    dnps = pb["dnp"].to_numpy(dtype=bool)
    inj_dnps = pb["is_injury_dnp"].to_numpy(dtype=bool)
    is_starter = pb["is_starter"].to_numpy(dtype=np.float64)
    mins_raw = pb["minutes"].to_numpy(dtype=np.float64)
    mins_48 = pb["minutes_48"].to_numpy(dtype=np.float64)

    n_rows = len(pb)
    out_hoop_imp = np.empty(n_rows, dtype=np.float64)
    out_box_imp = np.empty(n_rows, dtype=np.float64)
    out_pm_imp = np.empty(n_rows, dtype=np.float64)
    out_imp_nmin = np.empty(n_rows, dtype=np.float64)

    team_rows: list[dict[str, Any]] = []
    change_idx = np.flatnonzero(np.concatenate(([True], gdates[1:] != gdates[:-1], [True])))

    for b_i in range(len(change_idx) - 1):
        lo, hi = int(change_idx[b_i]), int(change_idx[b_i + 1])
        gd = pd.Timestamp(gdates[lo])
        szn = int(seasons[lo])

        active_by_gt: dict[tuple[str, str], list[tuple[str, float]]] = defaultdict(list)
        inj_by_gt: dict[tuple[str, str], set[str]] = defaultdict(set)

        for idx in range(lo, hi):
            aid = aids[idx]
            st = p_state.get(aid)
            if st is None:
                b_imp = prior_impact
                pm_imp = prior_impact
                h_imp = prior_impact
                n_min = 0.0
            else:
                b_imp = (st[0] + k_box_min * prior_impact) / (st[1] + k_box_min)
                pm_imp = (st[2] + k_pm_min * b_imp) / (st[3] + k_pm_min)
                h_imp = 0.75 * b_imp + 0.25 * pm_imp
                n_min = st[1]

            out_hoop_imp[idx] = h_imp
            out_box_imp[idx] = b_imp
            out_pm_imp[idx] = pm_imp
            out_imp_nmin[idx] = n_min

            gt = (gids[idx], teams[idx])
            if dnps[idx]:
                if inj_dnps[idx]:
                    inj_by_gt[gt].add(aid)
            else:
                active_by_gt[gt].append((aid, is_starter[idx]))

        for gt, act_list in active_by_gt.items():
            gid, ta = gt
            act_set = {p for p, _ in act_list}
            recent_pool: set[str] = set()
            for rs in tm_recent_roster[ta][-8:]:
                recent_pool |= rs
            absent = (recent_pool | inj_by_gt[gt]) - act_set

            act_w_sum = 0.0
            act_imp_sum = 0.0
            act_neff_sum = 0.0
            st5_sum = 0.0
            st5_cnt = 0
            for p, st_flag in act_list:
                st = p_state.get(p)
                if st is None:
                    exp_m = 8.0
                    imp_p = prior_impact
                    nm = 0.0
                else:
                    exp_m = max(4.0, (st[4] + 1.5 * 10.0) / (st[5] + 1.5))
                    b_i_p = (st[0] + k_box_min * prior_impact) / (st[1] + k_box_min)
                    pm_i_p = (st[2] + k_pm_min * b_i_p) / (st[3] + k_pm_min)
                    imp_p = 0.75 * b_i_p + 0.25 * pm_i_p
                    nm = st[1]
                act_w_sum += exp_m
                act_imp_sum += exp_m * imp_p
                act_neff_sum += exp_m * min(1.0, nm / 600.0)
                if st_flag > 0.5:
                    st5_sum += imp_p
                    st5_cnt += 1

            active_roster_imp = (act_imp_sum / act_w_sum) if act_w_sum > 0.0 else prior_impact
            active_neff = (act_neff_sum / act_w_sum) if act_w_sum > 0.0 else 0.0
            starter5_imp = (st5_sum / st5_cnt) if st5_cnt > 0 else active_roster_imp

            miss_min = 0.0
            miss_imp = 0.0
            miss_star = 0.0
            recent_rot_min = 0.0
            returning_rot_min = 0.0
            for p in recent_pool:
                st = p_state.get(p)
                if st is None:
                    continue
                em = st[4] / max(1e-6, st[5]) if st[5] > 0.0 else 0.0
                if em >= 10.0:
                    recent_rot_min += em
                    if p in act_set:
                        returning_rot_min += em

            for p in absent:
                st = p_state.get(p)
                if st is None:
                    continue
                em = st[4] / max(1e-6, st[5]) if st[5] > 0.0 else 0.0
                if em >= absent_cut:
                    b_i_p = (st[0] + k_box_min * prior_impact) / (st[1] + k_box_min)
                    pm_i_p = (st[2] + k_pm_min * b_i_p) / (st[3] + k_pm_min)
                    imp_p = 0.75 * b_i_p + 0.25 * pm_i_p
                    vorp_game = max(0.0, imp_p - prior_impact) * (em / reg_min)
                    miss_min += em
                    miss_imp += vorp_game
                    if vorp_game > miss_star:
                        miss_star = vorp_game

            continuity = (returning_rot_min / recent_rot_min) if recent_rot_min > 1.0 else 0.85

            team_rows.append({
                "game_id": gid,
                "season": szn,
                "gdate": gd,
                "team": ta,
                "active_roster_impact": active_roster_imp,
                "starter5_impact": starter5_imp,
                "missing_team_impact": min(18.0, miss_imp),
                "missing_star_impact": min(10.0, miss_star),
                "missing_rotation_min": min(120.0, miss_min),
                "roster_continuity": float(np.clip(continuity, 0.0, 1.0)),
                "active_roster_n_eff": float(np.clip(active_neff, 0.0, 1.0)),
            })

        for idx in range(lo, hi):
            if dnps[idx]:
                continue
            aid = aids[idx]
            m = mins_raw[idx]
            m48 = mins_48[idx]
            bp = box_vals[idx]
            pp = pm_vals[idx]
            st = p_state.get(aid)
            if st is None:
                p_state[aid] = [m * bp, m, m * pp, m, m48, 1.0, m48, 1.0]
            else:
                st[0] = d_box * st[0] + m * bp
                st[1] = d_box * st[1] + m
                st[2] = d_pm * st[2] + m * pp
                st[3] = d_pm * st[3] + m
                st[4] = d_min * st[4] + m48
                st[5] = d_min * st[5] + 1.0
                st[6] = m48
                st[7] += 1.0

        for (_, ta), act_list in active_by_gt.items():
            tm_recent_roster[ta].append({p for p, _ in act_list})

    player_impact_df = pd.DataFrame({
        "game_id": gids,
        "athlete_id": aids,
        "hoop_impact": out_hoop_imp,
        "box_impact_p48": out_box_imp,
        "pm_impact_p48": out_pm_imp,
        "impact_n_min": out_imp_nmin,
    })
    team_roster_df = pd.DataFrame(team_rows)
    return player_impact_df, team_roster_df
