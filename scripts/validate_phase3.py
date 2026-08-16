"""Фаза 3, п.1: downstream-валідація на 2025 - симуляція на істинних vs передбачених зв'язках."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from src import analysis as an
from src import config as cfg
from src import data_prep as dp
from src import linking as lk
from src import pipeline as ppl
from src import simulation as sim
from src import splits as sp

pd.set_option("display.width", 220)

if __name__ == "__main__":
    hist = dp.load_hist()
    arr, dep = lk.prep_arr_dep(hist)

    vpf = pd.read_csv(cfg.TAB_DIR / "valid_pairs_final.csv", parse_dates=["date_time_arr", "date_time_dep"])
    true_links = vpf[["flight_id_arr", "flight_id_dep"]].rename(
        columns={"flight_id_arr": "arrival_flight_id", "flight_id_dep": "departure_flight_id"}
    )
    all_arr = arr[["flight_id", "date_time", "aircraft_type", "flight_type"]].rename(
        columns={"flight_id": "arrival_flight_id", "date_time": "arr_time"}
    )
    true_links_full = all_arr.merge(true_links, on="arrival_flight_id", how="left")
    true_links_full["source"] = "ltr"
    true_links_test = true_links_full[true_links_full["arr_time"] > sp.VAL_END].reset_index(drop=True)

    pred_links_test = pd.read_csv(cfg.TAB_DIR / "phase1_test_links.csv", parse_dates=["arr_time"])

    print(f"Test-2025: {len(true_links_test)} прильотів (істинні), {len(pred_links_test)} (передбачені LTR)")

    intervals_true = ppl.build_flight_intervals(true_links_test, dep)
    intervals_pred = ppl.build_flight_intervals(pred_links_test, dep)

    log_true, wt = sim.run_simulation(intervals_true)
    log_pred, wp = sim.run_simulation(intervals_pred)

    summary = an.compare_simulations(log_true, log_pred)
    print()
    print(summary.to_string(index=False))
    print()
    print(f"Сумарна затримка (істина): {summary.attrs['total_delay_true_min']:.1f} хв")
    print(f"Сумарна затримка (передбачення): {summary.attrs['total_delay_pred_min']:.1f} хв")
    print(f"Різниця: {summary.attrs['delay_diff_min']:.1f} хв")

    summary.to_csv(cfg.TAB_DIR / "phase3_downstream_validation.csv", index=False)
    with open(cfg.TAB_DIR / "phase3_downstream_validation_delay.txt", "w") as f:
        f.write(f"total_delay_true_min={summary.attrs['total_delay_true_min']}\n")
        f.write(f"total_delay_pred_min={summary.attrs['total_delay_pred_min']}\n")
        f.write(f"delay_diff_min={summary.attrs['delay_diff_min']}\n")
