"""Dual-Track Structural Win Probability (WP) & Fair Clutch WPA Ledger for NBA & WNBA.

Directly implements MODELING-PLAYBOOK.md Section 11 (mirroring torp/R/wp_structural.R and
panna/R/wp_dual_track.R):
  - Track A (``wp_neutral``, ``wpa_neutral``): 100% team-agnostic scoreboard + clock + live
    EPV possession threat, trained with exact mirror augmentation and monotonicity
    constraints. Mathematically guarantees ``wp_neutral == 0.5000`` at neutral ``0-0`` and
    fair clutch WPA attribution regardless of pre-match favourite/underdog status.
  - Track B (``wp_full``, ``wpa_full``): incorporates strictly causal, 100% market-free
    pre-match team strength (``pred_margin``, ``pred_margin_sd`` from ``match_model.py``)
    decaying smoothly with remaining game clock, for sharper Q1-Q4 live probabilities.
  - Exact telescoping conservation per game: ``sum(delta_wp) == home_win - wp_opening``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import lightgbm as lgb

from .constants import get_league_config
from .epv import EPVModel

WP_NEUTRAL_SIGN_FLIP_IDX: tuple[int, ...] = (0, 1, 4, 6, 7)
WP_FULL_SIGN_FLIP_IDX: tuple[int, ...] = (0, 1, 4, 6, 7, 8, 9, 10, 11)


def _wp_neutral_matrix(
    m_home: np.ndarray,
    t_rem_eff: np.ndarray,
    is_ot: np.ndarray,
    home_poss_sign: np.ndarray,
    epv_geo: np.ndarray,
    *,
    reg_sec: float,
    sigma_game: float,
) -> np.ndarray:
    # Alternating-possession physics: holding possession is worth 0.5 * EPV (~0.55 pts)
    # so a made 1-pt FT (+1.0 - 0.5*opp_epv - 0.5*own_epv > 0) is strictly positive!
    epv_shift = 0.5 * home_poss_sign * epv_geo
    m_eff = m_home + epv_shift
    t_frac = np.clip(t_rem_eff / reg_sec, 0.0, 1.0)
    # In OT, remaining variance scales with OT clock fraction (300 / reg_sec)
    sqrt_t = np.sqrt(np.maximum(6.0, t_rem_eff) / reg_sec)
    z_neut = np.clip(m_eff / (sigma_game * sqrt_t), -8.0, 8.0)
    return np.column_stack([
        m_home,
        m_eff,
        t_rem_eff,
        sqrt_t,
        z_neut,
        is_ot,
        home_poss_sign,
        epv_shift,
    ])


def _wp_full_matrix(
    X_neut: np.ndarray,
    pred_margin: np.ndarray,
    pred_margin_sd: np.ndarray,
    t_rem_eff: np.ndarray,
    *,
    reg_sec: float,
) -> np.ndarray:
    m_eff = X_neut[:, 1]
    t_frac = np.clip(t_rem_eff / reg_sec, 0.0, 1.0)
    sqrt_t = np.sqrt(np.maximum(6.0, t_rem_eff) / reg_sec)
    pm_rem = pred_margin * t_frac
    exp_final = m_eff + pm_rem
    sd_eff = np.maximum(8.0, pred_margin_sd) * sqrt_t
    z_full = np.clip(exp_final / sd_eff, -8.0, 8.0)
    return np.column_stack([
        X_neut,
        pred_margin,
        pm_rem,
        exp_final,
        z_full,
    ])


def _mirror_flip(X: np.ndarray, flip_idx: tuple[int, ...]) -> np.ndarray:
    Xf = X.copy()
    Xf[:, list(flip_idx)] *= -1.0
    return Xf


@dataclass
class DualTrackWPModel:
    league: str
    reg_sec: float
    sigma_game: float
    neutral_model: Any
    full_model: Any
    baseline_swing: float = 0.035

    def predict_neutral(
        self,
        pbp_df: pd.DataFrame,
        epv_geo: np.ndarray,
    ) -> np.ndarray:
        """Predict strictly symmetric, monotone Track A ``wp_neutral`` (100% team-agnostic)."""
        Xn = _wp_neutral_matrix(
            pbp_df["pre_margin_home"].to_numpy(dtype=np.float64),
            pbp_df["t_rem_eff"].to_numpy(dtype=np.float64),
            pbp_df["is_ot"].to_numpy(dtype=np.float64),
            pbp_df["home_poss_sign"].to_numpy(dtype=np.float64),
            epv_geo,
            reg_sec=self.reg_sec,
            sigma_game=self.sigma_game,
        )
        p1 = self.neutral_model.predict_proba(Xn)[:, 1]
        p2 = 1.0 - self.neutral_model.predict_proba(_mirror_flip(Xn, WP_NEUTRAL_SIGN_FLIP_IDX))[:, 1]
        return np.clip(0.5 * (p1 + p2), 0.001, 0.999)

    def predict_full(
        self,
        pbp_df: pd.DataFrame,
        epv_geo: np.ndarray,
        pred_margin: np.ndarray,
        pred_margin_sd: np.ndarray,
    ) -> np.ndarray:
        """Predict strictly symmetric, monotone Track B ``wp_full`` (pre-match strength + live EPV)."""
        t_rem = pbp_df["t_rem_eff"].to_numpy(dtype=np.float64)
        Xn = _wp_neutral_matrix(
            pbp_df["pre_margin_home"].to_numpy(dtype=np.float64),
            t_rem,
            pbp_df["is_ot"].to_numpy(dtype=np.float64),
            pbp_df["home_poss_sign"].to_numpy(dtype=np.float64),
            epv_geo,
            reg_sec=self.reg_sec,
            sigma_game=self.sigma_game,
        )
        Xf = _wp_full_matrix(Xn, pred_margin, pred_margin_sd, t_rem, reg_sec=self.reg_sec)
        p1 = self.full_model.predict_proba(Xf)[:, 1]
        p2 = 1.0 - self.full_model.predict_proba(_mirror_flip(Xf, WP_FULL_SIGN_FLIP_IDX))[:, 1]
        return np.clip(0.5 * (p1 + p2), 0.001, 0.999)

    def compute_leverage_index(self, pbp_df: pd.DataFrame, epv_geo: np.ndarray) -> np.ndarray:
        """Compute exact play Leverage Index = |WP_neutral(m+2) - WP_neutral(m-2)| / baseline_swing."""
        m = pbp_df["pre_margin_home"].to_numpy(dtype=np.float64)
        t_rem = pbp_df["t_rem_eff"].to_numpy(dtype=np.float64)
        is_ot = pbp_df["is_ot"].to_numpy(dtype=np.float64)
        hps = pbp_df["home_poss_sign"].to_numpy(dtype=np.float64)

        Xp = _wp_neutral_matrix(m + 2.0, t_rem, is_ot, hps, epv_geo, reg_sec=self.reg_sec, sigma_game=self.sigma_game)
        Xm = _wp_neutral_matrix(m - 2.0, t_rem, is_ot, hps, epv_geo, reg_sec=self.reg_sec, sigma_game=self.sigma_game)
        pp = 0.5 * (
            self.neutral_model.predict_proba(Xp)[:, 1]
            + (1.0 - self.neutral_model.predict_proba(_mirror_flip(Xp, WP_NEUTRAL_SIGN_FLIP_IDX))[:, 1])
        )
        pm = 0.5 * (
            self.neutral_model.predict_proba(Xm)[:, 1]
            + (1.0 - self.neutral_model.predict_proba(_mirror_flip(Xm, WP_NEUTRAL_SIGN_FLIP_IDX))[:, 1])
        )
        swing = np.abs(pp - pm)
        return np.clip(swing / max(1e-4, self.baseline_swing), 0.0, 12.0)


def attach_prematch_strength_to_pbp(
    pbp_df: pd.DataFrame,
    match_preds: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Join strictly causal OOF ``pred_margin`` & ``pred_margin_sd`` onto PBP rows by ``game_id``."""
    mp = match_preds.drop_duplicates("game_id").copy()
    mp["game_id"] = mp["game_id"].astype(str)
    pm_map = dict(zip(mp["game_id"], pd.to_numeric(mp["pred_margin"], errors="coerce")))
    sd_map = dict(zip(mp["game_id"], pd.to_numeric(mp["pred_margin_sd"], errors="coerce")))

    gids = pbp_df["game_id"].astype(str)
    pm = gids.map(pm_map).to_numpy(dtype=np.float64)
    sd = gids.map(sd_map).to_numpy(dtype=np.float64)
    cov = float(np.isfinite(pm).mean())
    pm = np.where(np.isfinite(pm), pm, 0.0)
    sd = np.where(np.isfinite(sd), sd, 13.8)
    return pm, sd, cov


def fit_dual_track_wp_model(
    pbp_df: pd.DataFrame,
    epv_model: EPVModel,
    match_preds: pd.DataFrame,
    *,
    league: str = "nba",
    train_max_season: int = 2025,
    max_train_rows: int = 600_000,
) -> DualTrackWPModel:
    """Fit Track A (``wp_neutral``) and Track B (``wp_full``) strictly on seasons <= train_max_season."""
    lcfg = get_league_config(league)
    reg_sec = float(lcfg["reg_sec"])
    sigma_game = float(lcfg["sigma_game"])

    tr_mask = pbp_df["season"].to_numpy() <= train_max_season
    tr = pbp_df[tr_mask].copy()
    # Deterministic uniform stride subsample if > max_train_rows (preserves every game & clock slice)
    if len(tr) > max_train_rows:
        step = max(1, len(tr) // max_train_rows)
        tr = tr.iloc[::step].copy()

    epv_tr = epv_model.predict_epv(tr)
    pm_tr, sd_tr, _ = attach_prematch_strength_to_pbp(tr, match_preds)
    y_tr = tr["home_win"].to_numpy(dtype=np.float64)
    t_rem_tr = tr["t_rem_eff"].to_numpy(dtype=np.float64)

    Xn = _wp_neutral_matrix(
        tr["pre_margin_home"].to_numpy(dtype=np.float64),
        t_rem_tr,
        tr["is_ot"].to_numpy(dtype=np.float64),
        tr["home_poss_sign"].to_numpy(dtype=np.float64),
        epv_tr,
        reg_sec=reg_sec,
        sigma_game=sigma_game,
    )
    Xf = _wp_full_matrix(Xn, pm_tr, sd_tr, t_rem_tr, reg_sec=reg_sec)

    # Mirror augment both tracks for exact mathematical symmetry!
    Xn_aug = np.vstack([Xn, _mirror_flip(Xn, WP_NEUTRAL_SIGN_FLIP_IDX)])
    Xf_aug = np.vstack([Xf, _mirror_flip(Xf, WP_FULL_SIGN_FLIP_IDX)])
    y_aug = np.concatenate([y_tr, 1.0 - y_tr])

    neutral_clf = lgb.LGBMClassifier(
        n_estimators=220,
        learning_rate=0.04,
        num_leaves=31,
        min_child_samples=300,
        subsample=0.8,
        colsample_bytree=0.9,
        reg_alpha=3.0,
        reg_lambda=25.0,
        monotone_constraints=[1, 1, 0, 0, 1, 0, 1, 1],
        n_jobs=4,
        random_state=42,
        verbose=-1,
    )
    neutral_clf.fit(Xn_aug, y_aug)

    full_clf = lgb.LGBMClassifier(
        n_estimators=240,
        learning_rate=0.04,
        num_leaves=31,
        min_child_samples=300,
        subsample=0.8,
        colsample_bytree=0.9,
        reg_alpha=3.0,
        reg_lambda=25.0,
        monotone_constraints=[1, 1, 0, 0, 1, 0, 1, 1, 1, 1, 1, 1],
        n_jobs=4,
        random_state=42,
        verbose=-1,
    )
    full_clf.fit(Xf_aug, y_aug)

    # Calibrate mean +/-2pt swing for Leverage Index = 1.0 average
    mdl_tmp = DualTrackWPModel(
        league=league, reg_sec=reg_sec, sigma_game=sigma_game,
        neutral_model=neutral_clf, full_model=full_clf, baseline_swing=1.0,
    )
    sub_li = tr.iloc[::max(1, len(tr) // 30_000)]
    raw_swings = mdl_tmp.compute_leverage_index(sub_li, epv_model.predict_epv(sub_li))
    base_swing = max(0.015, float(np.mean(raw_swings)))

    return DualTrackWPModel(
        league=league,
        reg_sec=reg_sec,
        sigma_game=sigma_game,
        neutral_model=neutral_clf,
        full_model=full_clf,
        baseline_swing=base_swing,
    )


def evaluate_dual_track_wp_oos(
    wp_model: DualTrackWPModel,
    epv_model: EPVModel,
    pbp_df: pd.DataFrame,
    match_preds: pd.DataFrame,
    *,
    test_min_season: int = 2026,
    test_max_season: int | None = None,
) -> dict[str, Any]:
    """Evaluate Track A (``wp_neutral``) vs Track B (``wp_full``) strictly OOS overall, by quarter, and in clutch."""
    msk = pbp_df["season"].to_numpy() >= test_min_season
    if test_max_season is not None:
        msk &= pbp_df["season"].to_numpy() <= test_max_season
    te = pbp_df[msk].copy()
    epv_te = epv_model.predict_epv(te)
    pm_te, sd_te, cov = attach_prematch_strength_to_pbp(te, match_preds)

    p_neut = wp_model.predict_neutral(te, epv_te)
    p_full = wp_model.predict_full(te, epv_te, pm_te, sd_te)
    y = te["home_win"].to_numpy(dtype=np.float64)

    def _metrics(p: np.ndarray, y_s: np.ndarray) -> tuple[float, float, float]:
        pc = np.clip(p, 1e-4, 1.0 - 1e-4)
        ll = -float(np.mean(y_s * np.log(pc) + (1.0 - y_s) * np.log(1.0 - pc)))
        br = float(np.mean((y_s - pc) ** 2))
        bins = np.linspace(0.0, 1.0, 11)
        ece = 0.0
        for i in range(10):
            m = (pc >= bins[i]) & (pc < bins[i + 1])
            if m.sum() >= 30:
                ece += (m.sum() / len(pc)) * abs(float(np.mean(y_s[m])) - float(np.mean(pc[m])))
        return ll, br, ece

    ll_n, br_n, ece_n = _metrics(p_neut, y)
    ll_f, br_f, ece_f = _metrics(p_full, y)

    # Quarter & Clutch cuts
    per = te["period_num"].to_numpy()
    sec_q = te["sec_rem_period"].to_numpy()
    m_abs = np.abs(te["pre_margin_home"].to_numpy())
    cuts: dict[str, dict[str, Any]] = {}
    for lbl, cm in (
        ("Q1", per == 1),
        ("Q2", per == 2),
        ("Q3", per == 3),
        ("Q4", per == 4),
        ("OT", per > 4),
        ("Clutch_2m_5pt", (per >= 4) & (sec_q <= 120.0) & (m_abs <= 5.0)),
    ):
        if int(cm.sum()) < 50:
            continue
        cn_ll, cn_br, cn_ece = _metrics(p_neut[cm], y[cm])
        cf_ll, cf_br, cf_ece = _metrics(p_full[cm], y[cm])
        cuts[lbl] = {
            "n": int(cm.sum()),
            "neutral_ll": round(cn_ll, 4),
            "full_ll": round(cf_ll, 4),
            "delta_ll": round(cf_ll - cn_ll, 4),
            "full_ece": round(cf_ece, 4),
        }

    # Opening-play leakage sanity check (row 0 of each game must have pre_margin=0 and wp_neutral ~ 0.50!)
    gids = te["game_id"].to_numpy()
    first_m = np.concatenate(([True], gids[1:] != gids[:-1]))
    open_neut_max_dev = float(np.max(np.abs(p_neut[first_m] - 0.5))) if first_m.any() else 0.0

    return {
        "n_plays": int(len(te)),
        "n_games": int(te["game_id"].nunique()),
        "prematch_coverage": round(cov, 4),
        "neutral_logloss": round(ll_n, 4),
        "full_logloss": round(ll_f, 4),
        "delta_logloss": round(ll_f - ll_n, 4),
        "neutral_brier": round(br_n, 4),
        "full_brier": round(br_f, 4),
        "neutral_ece": round(ece_n, 4),
        "full_ece": round(ece_f, 4),
        "opening_neutral_max_dev_from_05": round(open_neut_max_dev, 4),
        "cuts": cuts,
    }


def compute_player_wpa_ledger(
    pbp_df: pd.DataFrame,
    wp_model: DualTrackWPModel,
    epv_model: EPVModel,
    match_preds: pd.DataFrame,
) -> pd.DataFrame:
    """Compute fair clutch Player WPA Ledger (``wpa_neutral``, ``wpa_full``, ``wpa_clutch``, ``avg_li``).

    Guarantees exact telescoping conservation: within every game, ``sum(delta_wp) == home_win - wp_0``.
    """
    df = pbp_df.sort_values(["gdate", "game_id", "order_index"]).reset_index(drop=True)
    epv_v = epv_model.predict_epv(df)
    pm_v, sd_v, _ = attach_prematch_strength_to_pbp(df, match_preds)

    wp_n = wp_model.predict_neutral(df, epv_v)
    wp_f = wp_model.predict_full(df, epv_v, pm_v, sd_v)
    li = wp_model.compute_leverage_index(df, epv_v)

    gids = df["game_id"].to_numpy()
    hw = df["home_win"].to_numpy(dtype=np.float64)
    same_next = np.concatenate((gids[:-1] == gids[1:], [False]))

    wp_n_after = np.where(same_next, np.concatenate((wp_n[1:], [0.5])), hw)
    wp_f_after = np.where(same_next, np.concatenate((wp_f[1:], [0.5])), hw)
    d_wp_n_home = wp_n_after - wp_n
    d_wp_f_home = wp_f_after - wp_f

    # Determine actor team sign (+1 if play's team is home, -1 if away)
    ht_id = pd.to_numeric(df["home_team_id"], errors="coerce").fillna(-1).to_numpy(dtype=np.float64)
    at_id = pd.to_numeric(df["away_team_id"], errors="coerce").fillna(-2).to_numpy(dtype=np.float64)
    tm_id = pd.to_numeric(df["team_id"], errors="coerce").fillna(-9).to_numpy(dtype=np.float64)
    act_sign = np.where(tm_id == ht_id, 1.0, np.where(tm_id == at_id, -1.0, df["home_poss_sign"].to_numpy()))

    seasons = df["season"].to_numpy(dtype=np.int32)
    is_fg = df["is_field_goal"].to_numpy() > 0.5
    is_ft = df["is_free_throw"].to_numpy() > 0.5
    is_tov = df["is_turnover"].to_numpy() > 0.5
    is_reb = df["is_rebound"].to_numpy() > 0.5
    is_ast = df["is_assisted"].to_numpy() > 0.5
    is_blk = df["is_blocked"].to_numpy() > 0.5

    sh_id = df["shooter_player_id"].to_numpy(); sh_nm = df["shooter_player_name"].fillna("").astype(str).to_numpy()
    as_id = df["assist_player_id"].to_numpy();  as_nm = df["assist_player_name"].fillna("").astype(str).to_numpy()
    bk_id = df["block_player_id"].to_numpy();   bk_nm = df["block_player_name"].fillna("").astype(str).to_numpy()
    st_id = df["steal_player_id"].to_numpy();   st_nm = df["steal_player_name"].fillna("").astype(str).to_numpy()
    tv_id = df["turnover_player_id"].to_numpy(); tv_nm = df["turnover_player_name"].fillna("").astype(str).to_numpy()
    rb_id = df["rebound_player_id"].to_numpy(); rb_nm = df["rebound_player_name"].fillna("").astype(str).to_numpy()

    # [wpa_neutral, wpa_full, wpa_clutch_neutral, li_sum, n_plays]
    acc: dict[tuple[int, str], list[float]] = {}
    games_seen: dict[tuple[int, str], set[str]] = {}
    names: dict[str, str] = {}

    def _credit(szn: int, pid: str, pname: str, gid: str, wn: float, wf: float, li_v: float) -> None:
        if not pid or pid == "nan":
            return
        k = (szn, pid)
        arr = acc.get(k)
        if arr is None:
            arr = [0.0, 0.0, 0.0, 0.0, 0.0]
            acc[k] = arr
            games_seen[k] = set()
        arr[0] += wn
        arr[1] += wf
        if li_v >= 2.0:
            arr[2] += wn
        arr[3] += li_v
        arr[4] += 1.0
        games_seen[k].add(gid)
        if pname and pid not in names:
            names[pid] = pname

    for i in range(len(df)):
        sgn = float(act_sign[i])
        if sgn == 0.0:
            continue
        szn = int(seasons[i])
        gid = str(gids[i])
        # Actor's own team WPA swing
        wn = sgn * float(d_wp_n_home[i])
        wf = sgn * float(d_wp_f_home[i])
        li_v = float(li[i])

        if is_fg[i]:
            if is_ast[i] and as_id[i]:
                _credit(szn, sh_id[i], sh_nm[i], gid, 0.65 * wn, 0.65 * wf, li_v)
                _credit(szn, as_id[i], as_nm[i], gid, 0.35 * wn, 0.35 * wf, li_v)
            else:
                _credit(szn, sh_id[i], sh_nm[i], gid, wn, wf, li_v)
            if is_blk[i] and bk_id[i]:
                # Blocker is on defending team -> opposite sign of shooter swing!
                _credit(szn, bk_id[i], bk_nm[i], gid, -0.60 * wn, -0.60 * wf, li_v)
        elif is_ft[i]:
            _credit(szn, sh_id[i], sh_nm[i], gid, wn, wf, li_v)
        elif is_tov[i]:
            _credit(szn, tv_id[i], tv_nm[i], gid, wn, wf, li_v)
            if st_id[i]:
                _credit(szn, st_id[i], st_nm[i], gid, -wn, -wf, li_v)
        elif is_reb[i]:
            _credit(szn, rb_id[i], rb_nm[i], gid, wn, wf, li_v)

    rows: list[dict[str, Any]] = []
    for (szn, pid), arr in acc.items():
        ng = max(1, len(games_seen[(szn, pid)]))
        np_ = max(1.0, arr[4])
        rows.append({
            "season": szn,
            "athlete_id": pid,
            "player_name": names.get(pid, pid),
            "games": ng,
            "n_plays": int(arr[4]),
            "wpa_neutral": round(arr[0], 3),
            "wpa_full": round(arr[1], 3),
            "wpa_clutch": round(arr[2], 3),
            "wpa_per_game": round(arr[0] / ng, 4),
            "avg_li": round(arr[3] / np_, 3),
        })
    return pd.DataFrame(rows).sort_values(["season", "wpa_neutral"], ascending=[True, False]).reset_index(drop=True)
