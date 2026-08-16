"""Фаза 2-3: occupancy-часові ряди з логу симуляції + сценарії чутливості по кількості стендів."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import config as cfg
from src import simulation as sim


def occupancy_series(log_df: pd.DataFrame, freq_min: int = 15) -> pd.DataFrame:
    """
    Часовий ряд зайнятості стендів (кількість бортів одночасно на землі),
    окремо по категоріях стенду (C/D/E) і типу рейсу (Commercial/Cargo/Positioning) -
    вимога Фази 2, п.4 AI_Agent_Instructions.md.
    """
    if log_df.empty:
        return pd.DataFrame()
    t0 = log_df["actual_park_time"].min().floor("D")
    tmax = log_df["actual_release_time"].max().ceil("D")
    n_bins = int((tmax - t0).total_seconds() // 60 // freq_min) + 2
    grid = pd.date_range(t0, periods=n_bins, freq=f"{freq_min}min")

    def series_for(mask):
        sub = log_df[mask]
        delta = np.zeros(n_bins + 1)
        starts = ((sub["actual_park_time"] - t0).dt.total_seconds() // 60 // freq_min).astype(int).values
        ends = ((sub["actual_release_time"] - t0).dt.total_seconds() // 60 // freq_min).astype(int).values
        np.add.at(delta, np.clip(starts, 0, n_bins), 1)
        np.add.at(delta, np.clip(ends, 0, n_bins), -1)
        return np.cumsum(delta[:-1])

    out = pd.DataFrame({"time": grid})
    for pool in ["C", "D", "E"]:
        out[f"{pool}_total"] = series_for(log_df["stand_pool"] == pool)
        for ftype in ["Commercial", "Cargo", "Positioning"]:
            out[f"{pool}_{ftype}"] = series_for((log_df["stand_pool"] == pool) & (log_df["flight_type"] == ftype))
    return out


def run_scenario(intervals: pd.DataFrame, capacity: dict) -> dict:
    log_df, waiting = sim.run_simulation(intervals, stand_capacity=capacity)
    total_delay_min = log_df["delay_min"].sum()
    return {
        "C": capacity["C"], "D": capacity["D"], "E": capacity["E"],
        "n_flights": len(log_df),
        "n_delayed": int((log_df["delay_min"] > 0).sum()),
        "share_delayed": float((log_df["delay_min"] > 0).mean()),
        "mean_delay_min": float(log_df["delay_min"].mean()),
        "max_delay_min": float(log_df["delay_min"].max()),
        "total_delay_min": float(total_delay_min),
        "total_delay_hours": float(total_delay_min / 60),
        "n_never_served": len(waiting),
    }


def compare_simulations(log_true: pd.DataFrame, log_pred: pd.DataFrame, capacity: dict | None = None,
                         freq_min: int = 15, overload_frac: float = 0.9) -> pd.DataFrame:
    """
    Downstream-валідація (Фаза 3, п.1): порівнює симуляцію на ІСТИННИХ зв'язках
    (проксі "факту") із симуляцією на ПЕРЕДБАЧЕНИХ LTR-зв'язках за той самий
    період - MAE зайнятості, помилка піку, IoU вікон перевантаження (>90%),
    різниця сумарної затримки.
    """
    cap = capacity or cfg.STAND_CAPACITY
    s_true = occupancy_series(log_true, freq_min)
    s_pred = occupancy_series(log_pred, freq_min)
    merged = s_true.merge(s_pred, on="time", how="outer", suffixes=("_true", "_pred")).fillna(0).sort_values("time")

    rows = []
    for pool in ["C", "D", "E"]:
        t = merged[f"{pool}_total_true"].to_numpy()
        p = merged[f"{pool}_total_pred"].to_numpy()
        mae = float(np.mean(np.abs(t - p)))
        peak_err = float(abs(p.max() - t.max()))
        thr = overload_frac * cap[pool]
        overload_t = t > thr
        overload_p = p > thr
        union = np.logical_or(overload_t, overload_p).sum()
        inter = np.logical_and(overload_t, overload_p).sum()
        iou = float(inter / union) if union > 0 else float("nan")
        rows.append({
            "stand_pool": pool, "MAE_occupancy": mae, "peak_true": float(t.max()), "peak_pred": float(p.max()),
            "peak_error": peak_err, "overload_windows_true": int(overload_t.sum()),
            "overload_windows_pred": int(overload_p.sum()), "IoU_overload": iou,
        })

    delay_true = float(log_true["delay_min"].sum())
    delay_pred = float(log_pred["delay_min"].sum())
    summary = pd.DataFrame(rows)
    summary.attrs["total_delay_true_min"] = delay_true
    summary.attrs["total_delay_pred_min"] = delay_pred
    summary.attrs["delay_diff_min"] = delay_pred - delay_true
    return summary


def stand_sensitivity(intervals: pd.DataFrame, base_capacity: dict | None = None, deltas=(-2, -1, 0, 1, 2)) -> pd.DataFrame:
    """Прогонка сценаріїв +-1/2 стенди НЕЗАЛЕЖНО по кожній категорії (інші лишаються базовими)."""
    base = dict(base_capacity or cfg.STAND_CAPACITY)
    rows = []
    for cat in ["C", "D", "E"]:
        for d in deltas:
            cap = dict(base)
            cap[cat] = max(0, base[cat] + d)
            res = run_scenario(intervals, cap)
            res["varied_category"] = cat
            res["delta"] = d
            rows.append(res)
    return pd.DataFrame(rows)
