"""Run and print locked 2026-2027 NBA Player Props & Pace/Rest/Altitude Match OOS scorecard."""
from __future__ import annotations

import pathlib
import sys
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from hoop_py import (
    NBA_CACHE_DIR,
    build_causal_nba_player_features,
    build_nba_match_features,
    evaluate_nba_match_oos,
    evaluate_nba_player_props_oos,
    fit_nba_match_model,
    fit_nba_player_prop_models,
)


def main() -> None:
    pb = pd.read_parquet(NBA_CACHE_DIR / "nba_player_box_all.parquet")
    tb = pd.read_parquet(NBA_CACHE_DIR / "nba_team_box_all.parquet")

    feat = build_causal_nba_player_features(pb, team_box=tb)
    models = fit_nba_player_prop_models(feat, train_max_season=2025)
    ev = evaluate_nba_player_props_oos(models, feat, test_min_season=2026)
    print("=== LOCKED 2026-2027 NBA PLAYER PROPS OOS (Train <= 2025) ===")
    print(ev.to_string(index=False))

    # Teammate-out injury redistribution slice (missing_team_min >= 30)
    te_inj = feat[(feat["season"] >= 2026) & (feat["n_prev_games"] >= 5) & (feat["min_ewma_slow"] >= 14.0) & (feat["missing_team_min"] >= 30.0)]
    if len(te_inj) >= 200:
        ev_inj = evaluate_nba_player_props_oos(models, te_inj, test_min_season=2026)
        print(f"\n=== INJURY-REDISTRIBUTION SLICE (missing_team_min >= 30, n={len(te_inj):,}) ===")
        print(ev_inj.to_string(index=False))

    mdf = build_nba_match_features(tb)
    mm = fit_nba_match_model(mdf, train_max_season=2025)
    mev = evaluate_nba_match_oos(mm, mdf, test_min_season=2026)
    print("\n=== LOCKED 2026-2027 NBA MATCH MODEL (Pace + Rest/B2B + Altitude) ===")
    for k, v in mev.items():
        print(f"  {k:24s}: {v}")


if __name__ == "__main__":
    main()
