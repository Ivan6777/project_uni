"""Завантаження і базова чистка сирих розкладів (hist/fut) - те саме, що Крок 1 Фази 0."""
from pathlib import Path

import pandas as pd

from src import config as cfg

_RENAME = {
    "Date and Time": "date_time",
    "Passenger/Cargo": "flight_type",
    "Flight ID": "flight_id",
    "Turnaround Flight ID": "turnaround_flight_id",
    "Arrival / Departure": "arr_dep",
    "Aircraft Type": "aircraft_type",
    "Airline": "airline",
    "Origin / Destination": "origin_dest",
}


def _load_raw(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, skiprows=4)
    df = df.dropna(how="all").reset_index(drop=True)  # fut-файл має ~57.6k повністю порожніх хвостових рядків
    df = df.rename(columns=_RENAME)
    df["date_time"] = pd.to_datetime(df["date_time"], format="%d/%m/%Y %H:%M")
    return df


def load_hist() -> pd.DataFrame:
    return _load_raw(cfg.DATA_DIR / "EAL_Greenwich_Data_hist.csv")


def load_fut() -> pd.DataFrame:
    return _load_raw(cfg.DATA_DIR / "EAL_Greenwich_Data_fut.csv")


def split_arr_dep(df: pd.DataFrame):
    """Розбиває розклад на прильоти (з колонкою origin) і вильоти (з колонкою dest)."""
    arr = (
        df[df["arr_dep"] == "A"]
        .drop(columns=["arr_dep"])
        .rename(columns={"origin_dest": "origin"})
        .reset_index(drop=True)
    )
    dep = (
        df[df["arr_dep"] == "D"]
        .drop(columns=["arr_dep"])
        .rename(columns={"origin_dest": "dest"})
        .reset_index(drop=True)
    )
    return arr, dep
