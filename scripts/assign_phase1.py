"""Фаза 1г: калібрування порогу tau на val, порівняння greedy vs Hungarian на test."""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from scripts.train_phase1 import main as train_phase1
from src import assignment as asg
from src import features as ft

pd.set_option("display.width", 200)


def evaluate_assignment(assigned: pd.DataFrame, true_dep_map: dict, n_arrivals_total: int) -> dict:
    if len(assigned) == 0:
        return {"n_matched": 0, "coverage": 0.0, "precision": np.nan}
    correct = (assigned["departure_flight_id"] == assigned["arrival_flight_id"].map(true_dep_map)).mean()
    return {
        "n_matched": len(assigned),
        "coverage": round(len(assigned) / n_arrivals_total, 4),
        "precision": round(float(correct), 4),
    }


if __name__ == "__main__":
    out = train_phase1()
    val, test, ranker = out["val"].copy(), out["test"].copy(), out["ranker"]

    val["score"] = ranker.predict(val[ft.FEATURE_COLUMNS])
    test["score"] = ranker.predict(test[ft.FEATURE_COLUMNS])

    curve = asg.calibrate_threshold(val)
    print(curve.iloc[::10].to_string(index=False))

    # обираємо tau з кривої val: найкраще покриття серед порогів з precision >= 0.9
    ok = curve[curve["precision"] >= 0.90]
    tau = ok["tau"].min() if len(ok) else curve["tau"].median()
    print(f"\nОбраний tau (precision>=0.90 на val): {tau:.4f}")
    curve.to_csv(Path(__file__).resolve().parent.parent / "tables" / "phase1_threshold_calibration.csv", index=False)

    true_dep_map = test[test["label"] == 1].set_index("arrival_flight_id")["departure_flight_id"].to_dict()
    n_arrivals = test["arrival_flight_id"].nunique()

    t0 = time.time()
    greedy_res = asg.greedy_assign(test, tau)
    t_greedy = time.time() - t0
    print(f"\nGreedy: {t_greedy:.2f}s, {evaluate_assignment(greedy_res, true_dep_map, n_arrivals)}")

    t0 = time.time()
    hung_res = asg.hungarian_assign(test, tau)
    t_hung = time.time() - t0
    print(f"Hungarian: {t_hung:.2f}s, {evaluate_assignment(hung_res, true_dep_map, n_arrivals)}")

    # без порогу взагалі (tau=-inf) - верхня межа якості самого assignment,
    # незалежно від відмов через впевненість
    t0 = time.time()
    hung_res_notau = asg.hungarian_assign(test, tau=-1e18)
    t_hung2 = time.time() - t0
    print(f"Hungarian (tau=-inf): {t_hung2:.2f}s, {evaluate_assignment(hung_res_notau, true_dep_map, n_arrivals)}")
