"""
Фаза 1 (end-to-end, для розробки/дебагу поза ноутбуком):
candidate generation -> feature engineering -> LGBMRanker vs baseline-класифікатор
-> метрики hit@1/hit@3/MRR на train/val/test.

Фінальний, оформлений виклад цього ж коду - у phase_1_flight_linking.ipynb.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import lightgbm as lgb
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src import config as cfg
from src import data_prep as dp
from src import features as ft
from src import linking as lk
from src import modeling as md
from src import splits as sp
from src import stats as st

pd.set_option("display.width", 200)


def main():
    hist = dp.load_hist()
    gt = lk.load_ground_truth_pairs()
    arrival_ids = set(gt["flight_id_arr"])
    cands = lk.build_candidates(hist, arrival_ids=arrival_ids)
    cands = lk.attach_labels(cands, gt)
    cands["split"] = sp.split_of(cands["arr_time"])

    vpf = pd.read_csv(cfg.TAB_DIR / "valid_pairs_final.csv")
    vpf["date_time_arr"] = pd.to_datetime(vpf["date_time_arr"])
    train_quick = vpf[(vpf["mode"] == "quick") & (vpf["date_time_arr"] <= sp.TRAIN_END)]
    print(f"[stats] train-only quick pairs used for min_turn/median feature stats: {len(train_quick)}")
    train_stats = st.compute_min_turn_stats(train_quick)

    df = ft.add_features(cands, train_stats)

    train = df[df["split"] == "train"].sort_values("arrival_flight_id").reset_index(drop=True)
    val = df[df["split"] == "val"].sort_values("arrival_flight_id").reset_index(drop=True)
    test = df[df["split"] == "test"].sort_values("arrival_flight_id").reset_index(drop=True)
    print(f"[split] rows train/val/test = {len(train)}/{len(val)}/{len(test)}")
    print(f"[split] groups train/val/test = {train['arrival_flight_id'].nunique()}/"
          f"{val['arrival_flight_id'].nunique()}/{test['arrival_flight_id'].nunique()}")

    Xtr, ytr = train[ft.FEATURE_COLUMNS], train["label"]
    Xva, yva = val[ft.FEATURE_COLUMNS], val["label"]
    Xte, yte = test[ft.FEATURE_COLUMNS], test["label"]
    gtr, gva, gte = md.group_sizes(train), md.group_sizes(val), md.group_sizes(test)

    # --- 1) LGBMRanker (lambdarank) ---
    ranker = lgb.LGBMRanker(
        objective="lambdarank", metric="ndcg", n_estimators=300, num_leaves=31,
        learning_rate=0.05, min_child_samples=20, random_state=42, verbosity=-1,
    )
    ranker.fit(Xtr, ytr, group=gtr, eval_set=[(Xva, yva)], eval_group=[gva],
               eval_at=[1, 3], callbacks=[lgb.early_stopping(30, verbose=False)])

    # --- 2) Baseline: pointwise-класифікатор (не бачить query-group структуру) ---
    # gap_prev/gap_next_turn_min мають NaN для першого/останнього кандидата в
    # групі (навмисно, див. src/features.py) - LogReg, на відміну від LightGBM,
    # не приймає NaN нативно, тому імпутуємо медіаною лише для цієї моделі.
    logreg = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(max_iter=2000, class_weight="balanced"),
    )
    logreg.fit(Xtr, ytr)

    hgb = HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
        class_weight="balanced", random_state=42,
    )
    hgb.fit(Xtr, ytr)

    # --- 3) Ще один pointwise-метод іншого сімейства (bagging, не boosting/лінійна) ---
    rf = RandomForestClassifier(
        n_estimators=300, max_depth=12, min_samples_leaf=5,
        class_weight="balanced", random_state=42, n_jobs=-1,
    )
    rf_imputer = SimpleImputer(strategy="median").fit(Xtr)
    rf.fit(rf_imputer.transform(Xtr), ytr)

    # --- 4) Pairwise-метод (RankSVM-трюк на різницях ознак, src/modeling.PairwiseRanker) ---
    pairwise = md.PairwiseRanker().fit(train, ft.FEATURE_COLUMNS)

    results = []
    for split_name, (X, split_df) in [("train", (Xtr, train)), ("val", (Xva, val)), ("test", (Xte, test))]:
        split_df = split_df.copy()
        split_df["score_ranker"] = ranker.predict(X)
        split_df["score_logreg"] = logreg.predict_proba(X)[:, 1]
        split_df["score_hgb"] = hgb.predict_proba(X)[:, 1]
        split_df["score_rf"] = rf.predict_proba(rf_imputer.transform(X))[:, 1]
        split_df["score_pairwise"] = pairwise.predict(split_df)
        split_df["score_naive"] = -split_df["abs_diff_from_median"]  # naive: найближче до типового обороту

        for model_name, score_col, family in [
            ("LGBMRanker (lambdarank)", "score_ranker", "listwise"),
            ("Pairwise LogReg (RankSVM)", "score_pairwise", "pairwise"),
            ("LogisticRegression", "score_logreg", "pointwise"),
            ("RandomForest", "score_rf", "pointwise"),
            ("HistGradientBoosting", "score_hgb", "pointwise"),
            ("naive (closest-to-median)", "score_naive", "naive"),
        ]:
            m = md.rank_metrics(split_df, score_col)
            results.append({"split": split_name, "model": model_name, "family": family, **m})

    res_df = pd.DataFrame(results)
    print()
    print(res_df.to_string(index=False))
    res_df.to_csv(Path(__file__).resolve().parent.parent / "tables" / "phase1_model_comparison.csv", index=False)

    imp = pd.Series(
        ranker.booster_.feature_importance(importance_type="gain"), index=ft.FEATURE_COLUMNS
    ).sort_values(ascending=False)
    print()
    print("Feature importance (gain), LGBMRanker:")
    print(imp)
    imp.rename("gain").reset_index().rename(columns={"index": "feature"}).to_csv(
        Path(__file__).resolve().parent.parent / "tables" / "phase1_feature_importance.csv", index=False
    )

    return {
        "df": df, "train": train, "val": val, "test": test,
        "ranker": ranker, "logreg": logreg, "hgb": hgb, "rf": rf, "rf_imputer": rf_imputer, "pairwise": pairwise,
        "train_stats": train_stats, "results": res_df, "importance": imp,
    }


if __name__ == "__main__":
    main()
