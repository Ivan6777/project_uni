"""
Повний inference-пайплайн Фази 1: від сирого розкладу (історичний test-період
АБО майбутній fut.csv) до фінальних turnaround-зв'язків для КОЖНОГО прильоту.

На відміну від train_phase1.py (де query groups будуються лише для "прильотів
в межах охоплення" - для чесного навчання/оцінки), тут обробляються geть ВСІ
прильоти, як і буде в реальному використанні на невідомому майбутньому
розкладі: частина не отримає жодного кандидата (long-haul cargo, нові коди
авіакомпаній поза довідником груп) - для них є другий прохід + фінальний
fallback "без пари".
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import assignment as asg
from src import features as ft
from src import linking as lk


def predict_links(schedule_df: pd.DataFrame, ranker, feature_stats: dict) -> pd.DataFrame:
    """
    schedule_df: результат dp.load_hist()/dp.load_fut() (або зріз по датах).
    Повертає таблицю на кожен приліт: arrival_flight_id, departure_flight_id
    (NaN якщо не знайдено), source ('ltr' | 'cargo_fallback' | 'unmatched').
    """
    arr, dep = lk.prep_arr_dep(schedule_df)

    cands = lk.build_candidates(schedule_df, arrival_ids=None)
    links_parts = []

    if len(cands) > 0:
        feats = ft.add_features(cands, feature_stats)
        feats["score"] = ranker.predict(feats[ft.FEATURE_COLUMNS])
        # tau=-inf: для оцінки СУКУПНОГО попиту на стенди (Фаза 2-3) важливіше
        # максимальне покриття правдоподібними тривалостями обороту, ніж
        # відмова від невпевнених пар (це дало б значно гіршу, штучно занижену
        # оцінку зайнятості - див. обґрунтування в phase_1_flight_linking.ipynb)
        assigned = asg.hungarian_assign(feats, tau=-1e18)
        assigned["source"] = "ltr"
        links_parts.append(assigned[["arrival_flight_id", "departure_flight_id", "source"]])

    matched_arr_ids = set(links_parts[0]["arrival_flight_id"]) if links_parts else set()
    matched_dep_ids = set(links_parts[0]["departure_flight_id"]) if links_parts else set()

    leftover_arr = arr[~arr["flight_id"].isin(matched_arr_ids)]
    leftover_dep = dep[~dep["flight_id"].isin(matched_dep_ids)]
    cargo_links = lk.second_pass_cargo_link(leftover_arr, leftover_dep)
    if len(cargo_links) > 0:
        cargo_links = cargo_links.copy()
        cargo_links["source"] = "cargo_fallback"
        links_parts.append(cargo_links)

    linked = pd.concat(links_parts, ignore_index=True) if links_parts else pd.DataFrame(
        columns=["arrival_flight_id", "departure_flight_id", "source"]
    )

    linked_arr_ids = set(linked["arrival_flight_id"])
    unmatched_ids = set(arr["flight_id"]) - linked_arr_ids
    unmatched = pd.DataFrame({
        "arrival_flight_id": list(unmatched_ids),
        "departure_flight_id": np.nan,
        "source": "unmatched",
    })

    result = pd.concat([linked, unmatched], ignore_index=True)
    result = arr[["flight_id", "date_time", "aircraft_type", "airline_group", "flight_type"]].rename(
        columns={"flight_id": "arrival_flight_id", "date_time": "arr_time"}
    ).merge(result, on="arrival_flight_id", how="left")
    return result


def build_flight_intervals(links_df: pd.DataFrame, dep_df: pd.DataFrame) -> pd.DataFrame:
    """
    Перетворює таблицю призначених зв'язків (результат predict_links) на
    інтервали зайнятості стенду для Фази 2: планова тривалість обороту
    (duration_min). Прильоти без пари (source='unmatched') займають стенд до
    кінця доби прильоту (Фаза 2, п.1 AI_Agent_Instructions.md).
    """
    df = links_df.copy()
    dep_time_map = dict(zip(dep_df["flight_id"], dep_df["date_time"]))
    df["dep_time"] = df["departure_flight_id"].map(dep_time_map)
    end_of_day = df["arr_time"].dt.normalize() + pd.Timedelta(days=1)
    df["planned_release_time"] = df["dep_time"].fillna(end_of_day)
    df["duration_min"] = (df["planned_release_time"] - df["arr_time"]).dt.total_seconds() / 60
    return df[["arrival_flight_id", "arr_time", "duration_min", "aircraft_type", "flight_type", "source"]]
