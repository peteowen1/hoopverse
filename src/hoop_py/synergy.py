"""Player-Pair Teammate-Out Elasticity & Non-Additive 2-Man Lineup Synergy (NBA & WNBA).

Two strictly causal (< game_date) modules:
  1. ``build_causal_teammate_out_elasticity``: learns player-specific minutes, points, assists,
     and rebounds spillover when a specific teammate ``j`` sits OUT (shrunk via Empirical Bayes
     so small pair samples smoothly shrink to 0.0, complementing coarse G/F/C buckets!).
  2. ``fit_two_man_lineup_synergy``: measures non-additive 2-man teammate chemistry on 5v5 PBP
     stints (actual shared stint net/xPts minus additive individual xRAPM/Gravity), shrunk via
     DerSimonian-Laird Empirical Bayes.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np
import pandas as pd

from .constants import clean_player_box, get_league_config
from .skill_models import estimate_eb_k_prior


def build_causal_teammate_out_elasticity(
    player_box: pd.DataFrame,
    schedule: pd.DataFrame | None = None,
    *,
    league: str = "nba",
    k_games_min: float = 8.0,
    k_games_stat: float = 10.0,
    min_absent_cut: float = 16.0,
    decay_hl: float = 60.0,
) -> pd.DataFrame:
    """Compute strictly causal (< gdate) player-pair spillover when specific teammates are OUT.

    For every active player ``i`` on game date ``d``, looks at every rotation teammate ``j`` who
    is OUT (``is_injury_dnp`` or absent from recent 5-game rotation with ``ewma_min >= min_absent_cut``)
    and aggregates player ``i``'s strictly historical ``(without j) - (overall)`` delta in minutes,
    points, assists, and rebounds — shrunk by ``n_without / (n_without + k)``.

    Zero leakage: all accumulators update strictly AFTER each game date finishes.
    """
    pb = clean_player_box(player_box, schedule=schedule, league=league)
    pb = pb.sort_values(["gdate", "game_id", "athlete_id"]).reset_index(drop=True)

    uniq_aids, aid_idx = np.unique(pb["athlete_id"].to_numpy(), return_inverse=True)
    n_pl = len(uniq_aids)
    gdays = pb["gdate"].to_numpy().astype("datetime64[D]").astype(np.int64)
    gids = pb["game_id"].to_numpy()
    teams = pb["team"].to_numpy()
    dnps = pb["dnp"].to_numpy(dtype=bool)
    inj_dnps = pb["is_injury_dnp"].to_numpy(dtype=bool)
    mins = pb["minutes"].to_numpy(dtype=np.float64)
    pts = pb["points"].to_numpy(dtype=np.float64)
    ast = pb["assists"].to_numpy(dtype=np.float64)
    reb = pb["rebounds"].to_numpy(dtype=np.float64)

    d_g = 0.5 ** (1.0 / decay_hl)
    # Player overall EWMA baseline: [min, pts, ast, reb] + weight denom
    p_sum = np.zeros((n_pl, 4), dtype=np.float64)
    p_den = np.zeros(n_pl, dtype=np.float64)

    # Pair without-teammate accumulators: (player_i, absent_j) -> [n_eff, d_min, d_pts, d_ast, d_reb]
    pair_acc: dict[tuple[int, int], list[float]] = {}
    # Recent team rotation roster (last 5 games per team)
    tm_recent: dict[str, list[set[int]]] = defaultdict(list)

    n_rows = len(pb)
    out_gid: list[str] = []
    out_aid: list[str] = []
    out_vals = np.zeros((n_rows, 5), dtype=np.float64)  # min, pts, ast, reb, n_pairs_eff
    cursor = 0

    change_idx = np.flatnonzero(np.concatenate(([True], gdays[1:] != gdays[:-1], [True])))
    for b_i in range(len(change_idx) - 1):
        lo, hi = int(change_idx[b_i]), int(change_idx[b_i + 1])

        # Group active & absent rotation players per (game_id, team) on this date
        act_by_gt: dict[tuple[str, str], set[int]] = defaultdict(set)
        inj_by_gt: dict[tuple[str, str], set[int]] = defaultdict(set)
        for idx in range(lo, hi):
            gt = (str(gids[idx]), str(teams[idx]))
            pi = int(aid_idx[idx])
            if dnps[idx]:
                if inj_dnps[idx]:
                    inj_by_gt[gt].add(pi)
            else:
                act_by_gt[gt].add(pi)

        # Determine absent core teammates per (gid, team) using ONLY strictly prior states
        absent_by_gt: dict[tuple[str, str], list[int]] = {}
        for gt, act_set in act_by_gt.items():
            _, tm = gt
            rec_sets = tm_recent.get(tm, [])[-5:]
            recent_union = set().union(*rec_sets) if rec_sets else set()
            cand_out = (recent_union | inj_by_gt.get(gt, set())) - act_set
            core_out = [
                pj for pj in cand_out
                if p_den[pj] >= 3.0 and (p_sum[pj, 0] / max(1e-6, p_den[pj])) >= min_absent_cut
            ]
            absent_by_gt[gt] = core_out

        # Emit strictly pre-game pair elasticity features
        for idx in range(lo, hi):
            if dnps[idx]:
                continue
            gt = (str(gids[idx]), str(teams[idx]))
            pi = int(aid_idx[idx])
            out_list = absent_by_gt.get(gt, [])
            b_m = b_p = b_a = b_r = n_ef = 0.0
            for pj in out_list:
                rec = pair_acc.get((pi, pj))
                if rec is None or rec[0] < 0.5:
                    continue
                nw = rec[0]
                sh_m = nw / (nw + k_games_min)
                sh_s = nw / (nw + k_games_stat)
                b_m += sh_m * (rec[1] / nw)
                b_p += sh_s * (rec[2] / nw)
                b_a += sh_s * (rec[3] / nw)
                b_r += sh_s * (rec[4] / nw)
                n_ef += nw
            out_gid.append(str(gids[idx]))
            out_aid.append(str(uniq_aids[pi]))
            out_vals[cursor, 0] = float(np.clip(b_m, -8.0, 10.0))
            out_vals[cursor, 1] = float(np.clip(b_p, -10.0, 12.0))
            out_vals[cursor, 2] = float(np.clip(b_a, -4.0, 5.0))
            out_vals[cursor, 3] = float(np.clip(b_r, -4.0, 5.0))
            out_vals[cursor, 4] = float(n_ef)
            cursor += 1

        # Strictly post-game updates AFTER gdate finishes
        for idx in range(lo, hi):
            if dnps[idx]:
                continue
            gt = (str(gids[idx]), str(teams[idx]))
            pi = int(aid_idx[idx])
            obs = np.array([mins[idx], pts[idx], ast[idx], reb[idx]], dtype=np.float64)
            if p_den[pi] >= 3.0:
                base_i = p_sum[pi] / p_den[pi]
                delta = obs - base_i
                for pj in absent_by_gt.get(gt, []):
                    key = (pi, pj)
                    rec = pair_acc.get(key)
                    if rec is None:
                        pair_acc[key] = [1.0, float(delta[0]), float(delta[1]), float(delta[2]), float(delta[3])]
                    else:
                        rec[0] = d_g * rec[0] + 1.0
                        rec[1] = d_g * rec[1] + float(delta[0])
                        rec[2] = d_g * rec[2] + float(delta[1])
                        rec[3] = d_g * rec[3] + float(delta[2])
                        rec[4] = d_g * rec[4] + float(delta[3])
            p_sum[pi] = d_g * p_sum[pi] + obs
            p_den[pi] = d_g * p_den[pi] + 1.0

        for (_, tm), act_set in act_by_gt.items():
            tm_recent[tm].append(act_set)

    vals = out_vals[:cursor]
    return pd.DataFrame({
        "game_id": out_gid,
        "athlete_id": out_aid,
        "pair_out_min_boost": vals[:, 0],
        "pair_out_pts_boost": vals[:, 1],
        "pair_out_ast_boost": vals[:, 2],
        "pair_out_reb_boost": vals[:, 3],
        "pair_out_n_eff": vals[:, 4],
    })


def fit_two_man_lineup_synergy(
    stints_df: pd.DataFrame,
    player_xrapm_latest: pd.DataFrame,
    *,
    player_box: pd.DataFrame | None = None,
    league: str = "nba",
    seasons: list[int] | None = None,
    min_shared_poss: float = 400.0,
    require_both_rated: bool = True,
) -> pd.DataFrame:
    """Measure non-additive 2-man lineup chemistry on 5v5 PBP stints via DerSimonian-Laird EB.

    For each stint, computes residual net rating = actual stint net/100 minus the additive sum
    of the 5 home players' xRAPM minus the 5 away players' xRAPM, then aggregates by teammate
    pair ``(p_a, p_b)`` and shrinks via data-driven DerSimonian-Laird ``k_prior``.
    """
    st = stints_df.copy()
    if seasons is not None:
        st = st[st["season"].isin(seasons)].copy()
    st = st[(st["home_poss"] > 0.25) & (st["away_poss"] > 0.25)].copy()
    if st.empty or player_xrapm_latest.empty:
        return pd.DataFrame()

    xr = player_xrapm_latest.copy()
    xr["athlete_id"] = xr["athlete_id"].astype(str).str.replace(r"\.0$", "", regex=True)
    if "gdate" in xr.columns:
        xr = xr.sort_values("gdate").groupby("athlete_id", as_index=False).tail(1)
    else:
        xr = xr.drop_duplicates("athlete_id", keep="last")
    off_map = dict(zip(xr["athlete_id"], pd.to_numeric(xr["xrapm_off"], errors="coerce").fillna(0.0)))
    def_map = dict(zip(xr["athlete_id"], pd.to_numeric(xr["xrapm_def"], errors="coerce").fillna(0.0)))
    name_map = dict(zip(xr["athlete_id"], xr.get("player_name", xr["athlete_id"]).astype(str)))
    team_map = dict(zip(xr["athlete_id"], xr.get("team", "").astype(str)))

    if player_box is not None and not player_box.empty:
        pb_c = clean_player_box(player_box, league=league)
        pb_lat = pb_c.sort_values("gdate").groupby("athlete_id", as_index=False).tail(1)
        for aid_v, nm_v, tm_v in zip(pb_lat["athlete_id"], pb_lat["athlete_display_name"], pb_lat["team"]):
            aid_s = str(aid_v)
            if nm_v and str(nm_v).strip():
                name_map[aid_s] = str(nm_v).strip()
            if tm_v and str(tm_v).strip():
                team_map[aid_s] = str(tm_v).strip()

    h_cols = ["h1", "h2", "h3", "h4", "h5"]
    a_cols = ["a1", "a2", "a3", "a4", "a5"]
    h_ids = np.column_stack([st[c].astype(str).str.replace(r"\.0$", "", regex=True).to_numpy() for c in h_cols])
    a_ids = np.column_stack([st[c].astype(str).str.replace(r"\.0$", "", regex=True).to_numpy() for c in a_cols])

    # Expected additive net rating (pts/100 poss) from individual xRAPM
    h_off = np.sum([[off_map.get(p, 0.0) for p in row] for row in h_ids], axis=1)
    h_def = np.sum([[def_map.get(p, 0.0) for p in row] for row in h_ids], axis=1)
    a_off = np.sum([[off_map.get(p, 0.0) for p in row] for row in a_ids], axis=1)
    a_def = np.sum([[def_map.get(p, 0.0) for p in row] for row in a_ids], axis=1)

    hp = st["home_poss"].to_numpy(float)
    ap = st["away_poss"].to_numpy(float)
    poss = 0.5 * (hp + ap)
    # Use 25% xPts luck-adjusted stint net rating when available
    if "home_xpts" in st.columns and "away_xpts" in st.columns:
        h_pts = 0.75 * st["home_pts"].to_numpy(float) + 0.25 * st["home_xpts"].to_numpy(float)
        a_pts = 0.75 * st["away_pts"].to_numpy(float) + 0.25 * st["away_xpts"].to_numpy(float)
    else:
        h_pts = st["home_pts"].to_numpy(float)
        a_pts = st["away_pts"].to_numpy(float)

    h_net_obs = 100.0 * (h_pts / hp - a_pts / ap)
    h_add_net = (h_off - a_def) - (a_off - h_def)
    non_neut = ~st["neutral_site"].astype(bool).to_numpy()
    if non_neut.any():
        emp_hca = float(np.average((h_net_obs - h_add_net)[non_neut], weights=poss[non_neut]))
    else:
        emp_hca = 0.0
    h_net_exp = h_add_net + np.where(non_neut, emp_hca, 0.0)
    h_resid = h_net_obs - h_net_exp

    # Accumulate pair sums across all 10 unordered pairs per 5-man lineup
    pair_poss: dict[tuple[str, str], float] = defaultdict(float)
    pair_wsum: dict[tuple[str, str], float] = defaultdict(float)
    pair_raw: dict[tuple[str, str], float] = defaultdict(float)

    for i in range(len(st)):
        w = float(poss[i])
        r_h = float(h_resid[i])
        o_h = float(h_net_obs[i])
        row_h = sorted(h_ids[i])
        row_a = sorted(a_ids[i])
        for u in range(5):
            for v in range(u + 1, 5):
                kh = (row_h[u], row_h[v])
                pair_poss[kh] += w
                pair_wsum[kh] += w * r_h
                pair_raw[kh] += w * o_h
                ka = (row_a[u], row_a[v])
                pair_poss[ka] += w
                pair_wsum[ka] -= w * r_h
                pair_raw[ka] -= w * o_h

    rows = []
    for (pa, pb_id), pw in pair_poss.items():
        if pw < min_shared_poss:
            continue
        if require_both_rated and (pa not in off_map or pb_id not in off_map):
            continue
        rows.append({
            "athlete_id_1": pa,
            "athlete_id_2": pb_id,
            "player_1": name_map.get(pa, pa),
            "player_2": name_map.get(pb_id, pb_id),
            "team_1": team_map.get(pa, ""),
            "team_2": team_map.get(pb_id, ""),
            "shared_poss": pw,
            "raw_net_100": pair_raw[(pa, pb_id)] / pw,
            "synergy_raw": pair_wsum[(pa, pb_id)] / pw,
        })
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    # Within-stint per-possession variance ~ 22000 -> variance of 100-poss avg = 22000 / poss
    # Use stint empirical per-possession variance directly!
    sigma_w2 = float(np.average((h_resid ** 2) * poss, weights=poss))
    eb = estimate_eb_k_prior(df["synergy_raw"].to_numpy(float), df["shared_poss"].to_numpy(float), sigma_w2, min_k=400.0, max_k=15000.0)
    k_p = eb["k_prior"]
    g_mean = eb["grand_mean"]
    df["synergy_eb_100"] = np.round((df["synergy_raw"] * df["shared_poss"] + k_p * g_mean) / (df["shared_poss"] + k_p), 2)
    df["raw_net_100"] = np.round(df["raw_net_100"], 2)
    df["synergy_raw"] = np.round(df["synergy_raw"], 2)
    df["shared_poss"] = np.round(df["shared_poss"], 0)
    df["eb_k_poss"] = round(k_p, 1)
    return df.sort_values("synergy_eb_100", ascending=False).reset_index(drop=True)
