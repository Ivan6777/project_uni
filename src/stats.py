"""
Перерахунок статистик "група x категорія" (min_turn P1-квантиль, медіана) на
довільній підмножині пар - потрібно, щоб ФІЧІ моделі (наскільки оборот
довший за мінімум/типовий) рахувались лише зі статистики TRAIN-періоду, а не
з усіх 3 років одразу (де Фаза 0 порахувала ці цифри для EDA - це прийнятно
для розвідувального аналізу, але для фіч моделі це витік інформації з
val/test у train). Вікно кандидатів (retrieval) як і раніше використовує
глобальний tables/min_turn_table.csv - це інженерний параметр пошуку, а не
значення, яке модель бачить як фічу.
"""
from __future__ import annotations

import pandas as pd


def compute_min_turn_stats(quick_df: pd.DataFrame, min_n_cell: int = 100) -> dict:
    fallback_p1 = quick_df.groupby("aircraft_type_arr")["turn_min"].quantile(0.01)
    fallback_median = quick_df.groupby("aircraft_type_arr")["turn_min"].median()

    grp = quick_df.groupby(["aircraft_type_arr", "airline_group_arr"])["turn_min"]
    cell_n = grp.size()
    cell_p1 = grp.quantile(0.01)
    cell_median = grp.median()

    min_turn_lookup, median_lookup = {}, {}
    for key, n in cell_n.items():
        cat, _group = key
        if n >= min_n_cell:
            min_turn_lookup[key] = float(cell_p1[key])
            median_lookup[key] = float(cell_median[key])
        else:
            min_turn_lookup[key] = float(fallback_p1.get(cat, 15.0))
            median_lookup[key] = float(fallback_median.get(cat, 45.0))

    return {
        "min_turn_lookup": min_turn_lookup,
        "min_turn_fallback": fallback_p1.astype(float).to_dict(),
        "median_lookup": median_lookup,
        "median_fallback": fallback_median.astype(float).to_dict(),
        "cell_n": cell_n.to_dict(),
    }


def min_turn_applicable(stats: dict, aircraft_type: str, group: str) -> float:
    key = (aircraft_type, group)
    if key in stats["min_turn_lookup"]:
        return stats["min_turn_lookup"][key]
    return stats["min_turn_fallback"].get(aircraft_type, 15.0)


def median_turn(stats: dict, aircraft_type: str, group: str) -> float:
    key = (aircraft_type, group)
    if key in stats["median_lookup"]:
        return stats["median_lookup"][key]
    return stats["median_fallback"].get(aircraft_type, 45.0)
