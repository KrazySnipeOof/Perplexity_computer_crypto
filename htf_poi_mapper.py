"""
htf_poi_mapper.py — Higher-timeframe POI zones & sweep detection.
"""
from __future__ import annotations
import pandas as pd
from indicators import map_htf_poi, detect_htf_poi_sweep


def build_poi_map(df_1d: pd.DataFrame, df_4h: pd.DataFrame,
                  df_1h: pd.DataFrame) -> pd.DataFrame:
    return map_htf_poi(df_1d, df_4h, df_1h)


def detect_poi_sweeps(df_entry_tf: pd.DataFrame, poi_df: pd.DataFrame,
                      symbol: str = "") -> pd.DataFrame:
    return detect_htf_poi_sweep(df_entry_tf, poi_df, symbol=symbol)
