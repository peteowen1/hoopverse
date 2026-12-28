"""hoop_py: Strictly causal NBA player-level prop, injury-redistribution, and match modeling."""
from .ingest import NBA_CACHE_DIR, sync_nba_data
from .match_model import (
    NBAMatchModel,
    build_nba_match_features,
    evaluate_nba_match_oos,
    fit_nba_match_model,
)
from .player_props import (
    NBAPropConfig,
    NBAPropModels,
    build_causal_nba_player_features,
    evaluate_nba_player_props_oos,
    fit_nba_player_prop_models,
    predict_over_prob,
)

__all__ = [
    "NBA_CACHE_DIR",
    "sync_nba_data",
    "NBAPropConfig",
    "NBAPropModels",
    "build_causal_nba_player_features",
    "fit_nba_player_prop_models",
    "evaluate_nba_player_props_oos",
    "predict_over_prob",
    "NBAMatchModel",
    "build_nba_match_features",
    "fit_nba_match_model",
    "evaluate_nba_match_oos",
]
