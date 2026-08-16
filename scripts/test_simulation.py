"""Перевірка Фази 2 (DES) на реальних даних 2025: спочатку на ІСТИННИХ зв'язках (санчек), потім на передбачених LTR."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from src import config as cfg
from src import data_prep as dp
from src import linking as lk
from src import pipeline as ppl
from src import simulation as sim

pd.set_option("display.width", 200)

if __name__ == "__main__":
    hist = dp.load_hist()
    arr, dep = lk.prep_arr_dep(hist)

    # --- 1) Санчек: симуляція на ІСТИННИХ зв'язках з усієї історії (Фаза 0) ---
    vpf = pd.read_csv(cfg.TAB_DIR / "valid_pairs_final.csv", parse_dates=["date_time_arr", "date_time_dep"])
    true_links = vpf[["flight_id_arr", "flight_id_dep", "aircraft_type_arr", "flight_type_arr", "date_time_arr"]].rename(
        columns={"flight_id_arr": "arrival_flight_id", "flight_id_dep": "departure_flight_id",
                 "aircraft_type_arr": "aircraft_type", "flight_type_arr": "flight_type", "date_time_arr": "arr_time"}
    )
    # прильоти, яких немає серед valid_pairs_final (немає точної пари) - unmatched, до кінця доби
    all_arr = arr[["flight_id", "date_time", "aircraft_type", "flight_type"]].rename(
        columns={"flight_id": "arrival_flight_id", "date_time": "arr_time"}
    )
    true_links_full = all_arr.merge(true_links[["arrival_flight_id", "departure_flight_id"]], on="arrival_flight_id", how="left")
    true_links_full["source"] = "ltr"

    intervals_true = ppl.build_flight_intervals(true_links_full, dep)
    print(f"Санчек на ІСТИННИХ зв'язках, вся історія 2023-2025: {len(intervals_true)} прильотів")
    log_true, waiting_true = sim.run_simulation(intervals_true)
    print(f"Середня затримка (усі): {log_true['delay_min'].mean():.2f} хв, "
          f"частка з delay>0: {(log_true['delay_min']>0).mean():.4f}, "
          f"макс затримка: {log_true['delay_min'].max():.1f} хв, "
          f"незадоволених у черзі на кінець періоду: {len(waiting_true)}")
    print(log_true['stand_pool'].value_counts())

    # --- 2) На передбачених LTR зв'язках (тестовий період 2025) ---
    test_links = pd.read_csv(cfg.TAB_DIR / "phase1_test_links.csv", parse_dates=["arr_time"])
    intervals_pred = ppl.build_flight_intervals(test_links, dep)
    print(f"\nПередбачені зв'язки (LTR), тест-2025: {len(intervals_pred)} прильотів")
    log_pred, waiting_pred = sim.run_simulation(intervals_pred)
    print(f"Середня затримка (усі): {log_pred['delay_min'].mean():.2f} хв, "
          f"частка з delay>0: {(log_pred['delay_min']>0).mean():.4f}, "
          f"макс затримка: {log_pred['delay_min'].max():.1f} хв, "
          f"незадоволених у черзі на кінець періоду: {len(waiting_pred)}")
    print(log_pred['stand_pool'].value_counts())
