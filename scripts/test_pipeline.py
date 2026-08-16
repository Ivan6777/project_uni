"""Наскрізна перевірка src/pipeline.predict_links на тестовому періоді (літо 2025)."""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from scripts.train_phase1 import main as train_phase1
from src import data_prep as dp
from src import pipeline as ppl
from src import splits as sp

pd.set_option("display.width", 200)

if __name__ == "__main__":
    out = train_phase1()
    ranker, train_stats = out["ranker"], out["train_stats"]

    hist = dp.load_hist()
    test_hist = hist[hist["date_time"] > sp.VAL_END].reset_index(drop=True)
    print(f"тестовий період (2025): {len(test_hist)} рядків розкладу")

    t0 = time.time()
    result = ppl.predict_links(test_hist, ranker, train_stats)
    print(f"predict_links: {time.time()-t0:.1f}s, {len(result)} прильотів")

    print(result["source"].value_counts())
    print(result["source"].value_counts(normalize=True).round(4))

    # звіряємо з повною історичною правдою (усі режими: quick/night/long/multiday)
    vpf_all = pd.read_csv("tables/valid_pairs_final.csv", parse_dates=["date_time_arr"])
    truth = dict(zip(vpf_all["flight_id_arr"], vpf_all["flight_id_dep"]))

    result["true_dep"] = result["arrival_flight_id"].map(truth)
    has_truth = result["true_dep"].notna()
    print(f"\nПрильотів 2025 з відомою істинною парою (є в історії Фази 0): {has_truth.sum()} з {len(result)}")

    for src in ["ltr", "cargo_fallback"]:
        sub = result[(result["source"] == src) & has_truth]
        if len(sub):
            acc = (sub["departure_flight_id"] == sub["true_dep"]).mean()
            print(f"  {src}: n={len(sub)}, точність (проти істинної пари, де вона відома) = {acc:.3f}")

    unmatched_with_truth = result[(result["source"] == "unmatched") & has_truth]
    print(f"  unmatched, хоча істинна пара існує: {len(unmatched_with_truth)}")
    print(unmatched_with_truth["flight_type"].value_counts())
