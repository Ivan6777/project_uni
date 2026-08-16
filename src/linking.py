"""
Фаза 1а — побудова Query Groups для LTR: для кожного "прильоту в межах охоплення"
(є істинна пара в межах max_turn) генеруємо всіх кандидатів-вильотів, що
проходять фільтри Фази 1 (та сама група авіакомпаній, той самий клас ВС, час
вильоту у вікні [приліт + min_turn_applicable; приліт + max_turn]).

Одна група кандидатів (query group) = один приліт. Позитивний кандидат (label=1)
- істинний виліт з tables/valid_pairs_final.csv (тільки якщо turn_min <= max_turn,
інакше цей приліт взагалі не входить у навчальну вибірку LTR - обробляється
окремим правилом другого проходу для cargo, п.6 AI_Agent_Instructions.md).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import config as cfg
from src import data_prep as dp


def load_ground_truth_pairs() -> pd.DataFrame:
    """Валідні історичні пари (Фаза 0), обмежені вікном max_turn - це те, що LTR має навчитись відтворювати."""
    vpf = pd.read_csv(cfg.TAB_DIR / "valid_pairs_final.csv")
    vpf["date_time_arr"] = pd.to_datetime(vpf["date_time_arr"])
    vpf["date_time_dep"] = pd.to_datetime(vpf["date_time_dep"])
    in_scope = vpf[vpf["turn_min"] <= cfg.MAX_TURN_HOURS * 60].copy()
    return in_scope


def prep_arr_dep(hist: pd.DataFrame):
    arr, dep = dp.split_arr_dep(hist)
    arr["airline_group"] = arr["airline"].map(cfg.airline_group)
    dep["airline_group"] = dep["airline"].map(cfg.airline_group)
    return arr, dep


def build_candidates(hist: pd.DataFrame, arrival_ids: set[int] | None = None) -> pd.DataFrame:
    """
    Повертає таблицю кандидатів (по рядку на пару arrival x candidate departure)
    з мінімальним набором "сирих" полів - фічі рахуються окремим кроком (Фаза 1б).

    arrival_ids: якщо задано - обмежити прильоти цим набором flight_id
    (використовується, щоб будувати query groups лише для прильотів "в межах
    охоплення", тобто тих, для яких відома істинна пара - п. Фази 1).
    """
    arr, dep = prep_arr_dep(hist)
    if arrival_ids is not None:
        arr = arr[arr["flight_id"].isin(arrival_ids)].reset_index(drop=True)

    max_turn_min = cfg.MAX_TURN_HOURS * 60
    rows = []

    for (ac_type, group), dep_grp in dep.groupby(["aircraft_type", "airline_group"]):
        arr_grp = arr[(arr["aircraft_type"] == ac_type) & (arr["airline_group"] == group)]
        if arr_grp.empty:
            continue

        dep_grp = dep_grp.sort_values("date_time")
        dep_times = dep_grp["date_time"].values  # datetime64[ns], sorted
        dep_ids = dep_grp["flight_id"].values
        dep_time_col = dep_grp["date_time"].values
        dep_flight_type = dep_grp["flight_type"].values
        dep_dest = dep_grp["dest"].values
        dep_airline = dep_grp["airline"].values

        min_turn = cfg.min_turn_applicable(ac_type, group)
        lo_offset = np.timedelta64(int(min_turn), "m")
        hi_offset = np.timedelta64(max_turn_min, "m")

        arr_times = arr_grp["date_time"].values
        lo_bounds = arr_times + lo_offset
        hi_bounds = arr_times + hi_offset

        lo_idx = np.searchsorted(dep_times, lo_bounds, side="left")
        hi_idx = np.searchsorted(dep_times, hi_bounds, side="right")

        for a_id, a_time, a_flight_type, a_origin, a_airline, lo, hi in zip(
            arr_grp["flight_id"].values,
            arr_times,
            arr_grp["flight_type"].values,
            arr_grp["origin"].values,
            arr_grp["airline"].values,
            lo_idx,
            hi_idx,
        ):
            if hi <= lo:
                continue
            n_cand = hi - lo
            for j in range(lo, hi):
                rows.append((
                    a_id, a_time, a_flight_type, a_origin, a_airline,
                    dep_ids[j], dep_time_col[j], dep_flight_type[j], dep_dest[j], dep_airline[j],
                    ac_type, group, min_turn, n_cand,
                ))

    cols = [
        "arrival_flight_id", "arr_time", "flight_type_arr", "origin", "airline_arr",
        "departure_flight_id", "dep_time", "flight_type_dep", "dest", "airline_dep",
        "aircraft_type", "airline_group", "window_min_turn", "n_candidates",
    ]
    candidates = pd.DataFrame.from_records(rows, columns=cols)
    candidates["turn_min"] = (candidates["dep_time"] - candidates["arr_time"]).dt.total_seconds() / 60
    return candidates


def second_pass_cargo_link(unmatched_arr: pd.DataFrame, unmatched_dep: pd.DataFrame) -> pd.DataFrame:
    """
    Другий прохід (AI_Agent_Instructions.md, Фаза 1, п.6): звʼязати "безхазяйні"
    вантажні прильоти й вильоти тієї ж групи авіакомпаній - БЕЗ обмеження за
    max_turn (вантажні борти законно стоять 24-72+ год, це не помилка даних,
    див. Фазу 0). Тут це трапляється з рейсами, для яких LTR взагалі не
    згенерував жодного кандидата (вихід за межі 30-годинного вікна), тому
    оптимізація тут не потрібна - достатньо жадібно з'єднати найближчі за
    часом приліт/виліт у межах категорії ВС і групи.
    """
    arr = unmatched_arr[unmatched_arr["flight_type"] == "Cargo"]
    dep = unmatched_dep[unmatched_dep["flight_type"] == "Cargo"]
    rows = []
    for (ac_type, group), arr_grp in arr.groupby(["aircraft_type", "airline_group"]):
        dep_grp = dep[(dep["aircraft_type"] == ac_type) & (dep["airline_group"] == group)]
        if dep_grp.empty:
            continue
        dep_times = dep_grp.sort_values("date_time")
        dep_ids = dep_times["flight_id"].tolist()
        dep_ts = dep_times["date_time"].tolist()
        used = set()
        for a_id, a_time in sorted(zip(arr_grp["flight_id"], arr_grp["date_time"]), key=lambda x: x[1]):
            best_j, best_gap = None, None
            for j, d_time in enumerate(dep_ts):
                if j in used or d_time <= a_time:
                    continue
                gap = d_time - a_time
                if best_gap is None or gap < best_gap:
                    best_gap, best_j = gap, j
            if best_j is not None:
                used.add(best_j)
                rows.append((a_id, dep_ids[best_j]))
    return pd.DataFrame(rows, columns=["arrival_flight_id", "departure_flight_id"])


def attach_labels(candidates: pd.DataFrame, ground_truth: pd.DataFrame) -> pd.DataFrame:
    truth_map = dict(zip(ground_truth["flight_id_arr"], ground_truth["flight_id_dep"]))
    true_dep = candidates["arrival_flight_id"].map(truth_map)
    candidates = candidates.copy()
    candidates["label"] = (candidates["departure_flight_id"] == true_dep).astype(int)
    return candidates
