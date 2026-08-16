"""
Фіналізація Фази 1: зберігає на диск усе, що потрібно Фазам 2-3:
  - models/ranker_dev.txt   - навчений лише на TRAIN (чесна оцінка на 2025, Фаза 3 downstream-валідація)
  - models/ranker_prod.txt  - перенавчений на ВСІЙ історії 2023-2025 (для прогнозу на 2026)
  - tables/phase1_test_links.csv - призначені зв'язки для літа 2025 (ranker_dev) - для валідації DES
  - tables/phase1_fut_links.csv  - призначені зв'язки для літа 2026 (ranker_prod) - для прогнозу DES
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import lightgbm as lgb
import pandas as pd

from scripts.train_phase1 import main as train_phase1
from src import config as cfg
from src import data_prep as dp
from src import features as ft
from src import linking as lk
from src import modeling as md
from src import pipeline as ppl
from src import splits as sp
from src import stats as st

MODELS_DIR = cfg.ROOT / "models"
MODELS_DIR.mkdir(exist_ok=True)


def build_production_model(dev_ranker):
    """Перенавчання на ВСІХ 2023-2025 (train+val+test) in-scope query groups -
    для прогнозу 2026, коли весь цей період вже легітимно є 'минулим'."""
    hist = dp.load_hist()
    gt = lk.load_ground_truth_pairs()
    arrival_ids = set(gt["flight_id_arr"])
    cands = lk.build_candidates(hist, arrival_ids=arrival_ids)
    cands = lk.attach_labels(cands, gt)

    vpf = pd.read_csv(cfg.TAB_DIR / "valid_pairs_final.csv")
    vpf["date_time_arr"] = pd.to_datetime(vpf["date_time_arr"])
    all_quick = vpf[vpf["mode"] == "quick"]
    prod_stats = st.compute_min_turn_stats(all_quick)

    df = ft.add_features(cands, prod_stats)
    df = df.sort_values("arrival_flight_id").reset_index(drop=True)
    X, y = df[ft.FEATURE_COLUMNS], df["label"]
    g = md.group_sizes(df)

    # без early stopping (немає окремого held-out) - фіксуємо к-сть ітерацій
    # з dev-запуску (early stopping на val вже підказав добре число раундів)
    n_estimators = dev_ranker.best_iteration_ or dev_ranker.n_estimators
    prod_ranker = lgb.LGBMRanker(
        objective="lambdarank", metric="ndcg", n_estimators=n_estimators, num_leaves=31,
        learning_rate=0.05, min_child_samples=20, random_state=42, verbosity=-1,
    )
    prod_ranker.fit(X, y, group=g)
    return prod_ranker, prod_stats


if __name__ == "__main__":
    dev_out = train_phase1()
    dev_ranker, dev_stats = dev_out["ranker"], dev_out["train_stats"]
    dev_ranker.booster_.save_model(str(MODELS_DIR / "ranker_dev.txt"))
    print("Збережено models/ranker_dev.txt")

    prod_ranker, prod_stats = build_production_model(dev_ranker)
    prod_ranker.booster_.save_model(str(MODELS_DIR / "ranker_prod.txt"))
    print("Збережено models/ranker_prod.txt")

    hist = dp.load_hist()
    test_hist = hist[hist["date_time"] > sp.VAL_END].reset_index(drop=True)
    test_links = ppl.predict_links(test_hist, dev_ranker, dev_stats)
    test_links.to_csv(cfg.TAB_DIR / "phase1_test_links.csv", index=False)
    print(f"Збережено tables/phase1_test_links.csv ({len(test_links)} прильотів)")
    print(test_links["source"].value_counts())

    fut = dp.load_fut()
    fut_links = ppl.predict_links(fut, prod_ranker, prod_stats)
    fut_links.to_csv(cfg.TAB_DIR / "phase1_fut_links.csv", index=False)
    print(f"\nЗбережено tables/phase1_fut_links.csv ({len(fut_links)} прильотів)")
    print(fut_links["source"].value_counts())
