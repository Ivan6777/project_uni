"""Фаза 1в - навчання LGBMRanker, baseline-класифікатори, метрики ранжування.

Порівняння методів за таксономією LTR: pointwise (кожен кандидат оцінюється
незалежно) / pairwise (модель вчиться на різницях ознак пари кандидатів) /
listwise (LGBMRanker, оптимізує порядок усієї групи одразу)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def group_sizes(df: pd.DataFrame, group_col: str = "arrival_flight_id") -> np.ndarray:
    """Розміри query groups у ПОРЯДКУ РЯДКІВ df (df має бути відсортований так,
    щоб рядки одного прильоту йшли підряд - інакше LightGBM невірно розріже групи)."""
    keys = df[group_col].to_numpy()
    change = np.concatenate(([True], keys[1:] != keys[:-1]))
    starts = np.where(change)[0]
    return np.diff(np.append(starts, len(keys)))


def rank_metrics(
    df: pd.DataFrame, score_col: str, label_col: str = "label", group_col: str = "arrival_flight_id"
) -> dict:
    """hit@1, hit@3, MRR - усереднені по query groups, де є істинний кандидат (label=1)."""

    def _one_group(g: pd.DataFrame) -> pd.Series:
        order = g[score_col].rank(ascending=False, method="first")
        true_rank = order[g[label_col] == 1]
        if len(true_rank) == 0:
            return pd.Series({"hit1": np.nan, "hit3": np.nan, "rr": np.nan})
        r = true_rank.iloc[0]
        return pd.Series({"hit1": float(r == 1), "hit3": float(r <= 3), "rr": 1.0 / r})

    per_group = df.groupby(group_col, sort=False)[[score_col, label_col]].apply(_one_group)
    return {
        "hit@1": per_group["hit1"].mean(),
        "hit@3": per_group["hit3"].mean(),
        "MRR": per_group["rr"].mean(),
        "n_groups": len(per_group),
    }


def rank_distribution(df: pd.DataFrame, score_col: str, label_col: str = "label",
                       group_col: str = "arrival_flight_id") -> pd.Series:
    """Розподіл місця (рангу) істинного кандидата в кожній групі за цим score - для
    візуалізації "де саме помиляється модель" (не лише агреговані hit@1/hit@3)."""
    def _rank(g):
        order = g[score_col].rank(ascending=False, method="first")
        true_rank = order[g[label_col] == 1]
        return true_rank.iloc[0] if len(true_rank) else np.nan
    return df.groupby(group_col, sort=False)[[score_col, label_col]].apply(_rank).dropna()


class PairwiseRanker:
    """
    Pairwise LTR (класичний RankSVM-трюк): для кожної query group будуємо
    приклади "різниця ознак (позитив - негатив)" з міткою +1 і симетрично
    (негатив - позитив) з міткою -1, і навчаємо звичайний лінійний класифікатор
    без intercept. Для ЛІНІЙНОЇ моделі це еквівалентно навчанню функції
    оцінки w*x для кожного кандидата окремо (якщо w*(x_i-x_j)>0 означає
    "i кращий за j", то ранжування за w*x_i дає той самий порядок) - тому score
    для нового кандидата рахується просто як w * x, без потреби порівнювати
    його з кимось явно.
    """

    def __init__(self):
        self.scaler = StandardScaler()
        self.model = LogisticRegression(fit_intercept=False, max_iter=2000)

    def fit(self, df: pd.DataFrame, feature_cols: list[str], group_col: str = "arrival_flight_id",
            label_col: str = "label"):
        X = df[feature_cols].fillna(df[feature_cols].median())
        Xs = self.scaler.fit_transform(X)
        diffs, ys = [], []
        arr = df[group_col].to_numpy()
        labels = df[label_col].to_numpy()
        change = np.concatenate(([True], arr[1:] != arr[:-1]))
        starts = np.where(change)[0]
        ends = np.append(starts[1:], len(arr))
        for s, e in zip(starts, ends):
            lab = labels[s:e]
            pos_mask = lab == 1
            if not pos_mask.any() or pos_mask.all():
                continue
            p = Xs[s:e][pos_mask][0]
            negs = Xs[s:e][~pos_mask]
            diff = p - negs
            diffs.append(diff)
            ys.append(np.ones(len(negs)))
            diffs.append(-diff)
            ys.append(-np.ones(len(negs)))
        X_pw = np.vstack(diffs)
        y_pw = np.concatenate(ys)
        self.model.fit(X_pw, y_pw)
        self._feature_cols = feature_cols
        self._fill = df[feature_cols].median()
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        X = df[self._feature_cols].fillna(self._fill)
        Xs = self.scaler.transform(X)
        return Xs @ self.model.coef_[0]
