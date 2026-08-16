"""
Фаза 1б - фічі для LTR.

Важливий момент, який легко пропустити: LGBMRanker (lambdarank) порівнює
кандидатів ТІЛЬКИ всередині одного query group (одного прильоту). Фіча, яка
константна всередині групи, не впливає на ранжування взагалі - тому
aircraft_type і airline_group НЕ включені як фічі: вони однакові для всіх
кандидатів одного прильоту за побудовою (це фільтр генерації кандидатів, а
не сигнал для ранжування).

min_turn/median-по-клітинці для фіч рахуються ОКРЕМО від retrieval-вікна
(яке лишається на глобальній статистиці Фази 0) - див. src/stats.py.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import config as cfg

FEATURE_COLUMNS = [
    "turn_min",
    # log_turn_min навмисно ВИКЛЮЧЕНА зі списку: перевірка feature importance
    # (Фаза 1в) показала gain=0 - монотонне перетворення turn_min не додає
    # дереву нічого нового. Лишаємо колонку в таблиці (для прозорості), але не
    # передаємо в модель.
    "diff_from_min_turn",
    "diff_from_median",
    "abs_diff_from_median",
    "rank_by_turn_min",
    "rank_by_closeness",
    "n_candidates",
    "same_airline_code",
    "same_flight_type",
    "crosses_night",
    "same_day_of_week",
    "hour_arr",
    "hour_dep",
    "gap_prev_turn_min",
    "gap_next_turn_min",
]


def add_features(cands: pd.DataFrame, train_stats: dict) -> pd.DataFrame:
    df = cands.copy()

    # --- min_turn / медіана "своєї клітинки" (train-only статистика, див. src/stats.py) ---
    min_turn_map = pd.Series(train_stats["min_turn_lookup"])
    median_map = pd.Series(train_stats["median_lookup"])
    idx = pd.MultiIndex.from_arrays([df["aircraft_type"], df["airline_group"]])
    df["_min_turn_feat"] = min_turn_map.reindex(idx).to_numpy()
    df["_median_feat"] = median_map.reindex(idx).to_numpy()
    missing_mt = df["_min_turn_feat"].isna()
    if missing_mt.any():
        df.loc[missing_mt, "_min_turn_feat"] = df.loc[missing_mt, "aircraft_type"].map(
            train_stats["min_turn_fallback"]
        )
    missing_md = df["_median_feat"].isna()
    if missing_md.any():
        df.loc[missing_md, "_median_feat"] = df.loc[missing_md, "aircraft_type"].map(
            train_stats["median_fallback"]
        )

    df["log_turn_min"] = np.log1p(df["turn_min"])
    df["diff_from_min_turn"] = df["turn_min"] - df["_min_turn_feat"]
    df["diff_from_median"] = df["turn_min"] - df["_median_feat"]
    df["abs_diff_from_median"] = df["diff_from_median"].abs()

    df["same_airline_code"] = (df["airline_arr"] == df["airline_dep"]).astype(int)
    df["same_flight_type"] = (df["flight_type_arr"] == df["flight_type_dep"]).astype(int)
    df["hour_arr"] = df["arr_time"].dt.hour
    df["hour_dep"] = df["dep_time"].dt.hour
    df["same_day_of_week"] = (
        df["arr_time"].dt.dayofweek == df["dep_time"].dt.dayofweek
    ).astype(int)

    df["crosses_night"] = [
        int(cfg.crosses_night(a, d)) for a, d in zip(df["arr_time"], df["dep_time"])
    ]

    # --- рангові / щільнісні фічі всередині query group (arrival_flight_id) ---
    df = df.sort_values(["arrival_flight_id", "turn_min"]).reset_index(drop=True)
    grp_turn = df.groupby("arrival_flight_id")["turn_min"]
    df["rank_by_turn_min"] = grp_turn.rank(method="first").astype(int) - 1
    # NaN для першого/останнього в групі лишаємо як є (без штучного sentinel-значення
    # типу 9999, яке спотворило б масштаб фічі) - LightGBM рахує пропуски нативно.
    df["gap_prev_turn_min"] = grp_turn.diff()
    df["gap_next_turn_min"] = -grp_turn.diff(-1)

    grp_close = df.groupby("arrival_flight_id")["abs_diff_from_median"]
    df["rank_by_closeness"] = grp_close.rank(method="first").astype(int) - 1

    df = df.drop(columns=["_min_turn_feat", "_median_feat"])
    return df
