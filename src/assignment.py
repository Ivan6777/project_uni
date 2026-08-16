"""
Фаза 1г - розподіл (assignment): перетворення оцінок LTR (score на пару
"приліт-кандидат") на остаточні зв'язки 1-до-1.

Поріг впевненості tau реалізований як "dummy"-вузол відмови: кожен приліт
може або взяти реального кандидата (вартість = -score), або свій власний
"немає пари" (вартість = -tau). Це дозволяє і жадібному, і Угорському
алгоритму приймати рішення "краще лишити приліт без пари" узгоджено, в
одному й тому ж критерії, а не як окремий post-hoc фільтр.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import min_weight_full_bipartite_matching


def greedy_assign(scored: pd.DataFrame, tau: float, score_col: str = "score") -> pd.DataFrame:
    """Жадібний розподіл: сортуємо усі пари за score, забираємо перші придатні."""
    order = scored.sort_values(score_col, ascending=False)
    used_arr, used_dep = set(), set()
    assigned = []
    for arr_id, dep_id, score in zip(
        order["arrival_flight_id"].values, order["departure_flight_id"].values, order[score_col].values
    ):
        if score <= tau:
            break  # далі йдуть лише гірші за поріг - решта прильотів лишаються без пари
        if arr_id in used_arr or dep_id in used_dep:
            continue
        used_arr.add(arr_id)
        used_dep.add(dep_id)
        assigned.append((arr_id, dep_id, score))
    return pd.DataFrame(assigned, columns=["arrival_flight_id", "departure_flight_id", score_col])


def _hungarian_one_bucket(bucket_df: pd.DataFrame, tau: float, score_col: str) -> pd.DataFrame:
    arr_ids = bucket_df["arrival_flight_id"].unique()
    dep_ids = bucket_df["departure_flight_id"].unique()
    n_a, n_d = len(arr_ids), len(dep_ids)
    arr_idx = {a: i for i, a in enumerate(arr_ids)}
    dep_idx = {d: j for j, d in enumerate(dep_ids)}

    rows = bucket_df["arrival_flight_id"].map(arr_idx).to_numpy()
    cols = bucket_df["departure_flight_id"].map(dep_idx).to_numpy()
    costs = -bucket_df[score_col].to_numpy()

    # dummy-стовпці "немає пари", по одному на кожен приліт (гарантує існування
    # повного паросполучення - завжди можна відмовитись від пари за ціною -tau)
    dummy_rows = np.arange(n_a)
    dummy_cols = n_d + np.arange(n_a)
    dummy_costs = np.full(n_a, -tau)

    all_rows = np.concatenate([rows, dummy_rows])
    all_cols = np.concatenate([cols, dummy_cols])
    all_costs = np.concatenate([costs, dummy_costs])

    mat = csr_matrix((all_costs, (all_rows, all_cols)), shape=(n_a, n_d + n_a))
    row_ind, col_ind = min_weight_full_bipartite_matching(mat, maximize=False)

    assigned = []
    for r, c in zip(row_ind, col_ind):
        if c < n_d:  # реальний кандидат обраний (не dummy "немає пари")
            assigned.append((arr_ids[r], dep_ids[c], -mat[r, c]))
    return pd.DataFrame(assigned, columns=["arrival_flight_id", "departure_flight_id", score_col])


def hungarian_assign(
    scored: pd.DataFrame, tau: float, bucket_cols=("aircraft_type", "airline_group"), score_col: str = "score"
) -> pd.DataFrame:
    """Угорський алгоритм, розв'язується окремо для кожного (категорія, група) -
    кандидати різних buckets ніколи не перетинаються (Фаза 1а), тож це точний,
    а не наближений розв'язок."""
    parts = [
        _hungarian_one_bucket(g, tau, score_col)
        for _, g in scored.groupby(list(bucket_cols))
        if len(g) > 0
    ]
    parts = [p for p in parts if len(p) > 0]
    if not parts:
        return pd.DataFrame(columns=["arrival_flight_id", "departure_flight_id", score_col])
    return pd.concat(parts, ignore_index=True)


def calibrate_threshold(val_scored: pd.DataFrame, score_col: str = "score") -> pd.DataFrame:
    """
    Валідація порогу tau (без урахування конфліктів assignment - лише "чи
    правильний топ-1 кандидат кожного прильоту"): для набору порогів рахуємо
    precision = частка "прийнятих" прильотів, де топ-1 кандидат дійсно
    правильний, і coverage = частка прильотів, які взагалі прийняті (score
    топ-1 > tau). Дає криву precision/coverage для обґрунтованого вибору tau.
    """
    top1 = (
        val_scored.sort_values(score_col, ascending=False)
        .groupby("arrival_flight_id", sort=False)
        .first()
    )
    thresholds = np.quantile(top1[score_col], np.linspace(0, 0.99, 100))
    rows = []
    n_total = len(top1)
    for tau in thresholds:
        accepted = top1[top1[score_col] > tau]
        coverage = len(accepted) / n_total
        precision = accepted["label"].mean() if len(accepted) else np.nan
        rows.append({"tau": tau, "coverage": coverage, "precision": precision})
    return pd.DataFrame(rows)
