"""
Спільні константи та довідники, зафіксовані у Фазі 0 (EDA, phase_0_EDA_V4.ipynb).

Нічого тут не підбирається "на око" — кожне значення відповідає рядку в
tables/parameter_passport.csv і графіку, яким воно обґрунтоване. Цей модуль
лише завантажує вже прийняті рішення Фази 0, щоб Фаза 1-3 не дублювали і не
розходились з ними.
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
TAB_DIR = ROOT / "tables"
FIG_DIR = ROOT / "figures"

# --- Межі оборту (parameter_passport.csv) ---
SHORT_LONG_THRESHOLD = 210          # межа quick/long обороту, хв (02_threshold_search.png)
MAX_TURN_HOURS = 30                 # верхня межа обороту, покриває >=99.5% пар (03_max_turn_coverage.png)
MIN_N_CELL = 100                    # поріг "досить спостережень для своєї групи" (Фаза 0, Крок 6)

# --- Нічне вікно (01_night_window.png): 03:00-05:45 ---
NIGHT_START_H, NIGHT_START_M = 3, 0
NIGHT_END_H, NIGHT_END_M = 5, 45

# --- Стенди: доведений мінімум по категоріях (parameter_passport.csv) ---
# E - доведений факт (макс. одночасних ВС Cat E за 3 роки, борт E влазить лише
# на E-стенд); D = макс(D+E) мінус E-стенди; C = залишок з 62 (найгнучкіша
# категорія: летить на C, D або E). Обрано свідомо замість P95-based оцінки
# (є і такий чорновий варіант в tables/stand_allocation_historical.csv) - бо
# лише proven-minimum гарантує 0 "хибних" перевантажень при реплеї історії
# реальними зв'язками (потрібно для downstream-валідації у Фазі 3).
STAND_CAPACITY = {"C": 53, "D": 5, "E": 4}
TOTAL_STANDS = 62

IATA_REF = {"B": 20, "C": 25, "D": 45, "E": 60}

# Категорії ВС, сумісні з кожним типом стенду (від найгнучкішого до найвужчого)
STAND_COMPATIBLE_AIRCRAFT = {
    "C": {"A", "B", "C"},
    "D": {"A", "B", "C", "D"},
    "E": {"A", "B", "C", "D", "E"},  # E-стенд ділиться на 2 малих місця для A/B/C, або 1 місце D/E
}


def load_airline_groups() -> dict:
    df = pd.read_csv(TAB_DIR / "airline_groups.csv")
    return dict(zip(df["airline_code"], df["group"]))


GROUPS = load_airline_groups()


def airline_group(code: str) -> str:
    """Група авіакомпанії за довідником Фази 0; невідомий код лишається собою."""
    return GROUPS.get(code, code)


def load_min_turn_lookup():
    """
    Повертає (lookup, fallback):
    - lookup[(категорія, група)] -> min_turn у хвилинах (P1 по своїй групі,
      якщо n>=MIN_N_CELL, інакше вже підставлений P1 по категорії - Фаза 0).
    - fallback[категорія] -> P1 по категорії цілком, для пар (категорія,
      група), яких не було в історії взагалі (нові коди авіакомпаній 2026).
    """
    df = pd.read_csv(TAB_DIR / "min_turn_table.csv")
    lookup = {
        (row["категория"], row["группа"]): float(row["min_turn_мин"])
        for _, row in df.iterrows()
    }
    fallback = (
        df[df["источник"].str.startswith("P1 по категории")]
        .groupby("категория")["min_turn_мин"]
        .first()
        .astype(float)
        .to_dict()
    )
    return lookup, fallback


MIN_TURN_LOOKUP, MIN_TURN_FALLBACK = load_min_turn_lookup()


def min_turn_applicable(aircraft_type: str, group: str) -> float:
    if (aircraft_type, group) in MIN_TURN_LOOKUP:
        return MIN_TURN_LOOKUP[(aircraft_type, group)]
    return MIN_TURN_FALLBACK.get(aircraft_type, 15.0)


def crosses_night(start: pd.Timestamp, end: pd.Timestamp) -> bool:
    """Чи перетинає інтервал [start, end] нічне вікно NIGHT_START-NIGHT_END хоч в один з днів."""
    day = start.normalize()
    last_day = end.normalize()
    while day <= last_day:
        night_start = day + pd.Timedelta(hours=NIGHT_START_H, minutes=NIGHT_START_M)
        night_end = day + pd.Timedelta(hours=NIGHT_END_H, minutes=NIGHT_END_M)
        if NIGHT_START_H > NIGHT_END_H:
            night_end += pd.Timedelta(days=1)
        if start < night_end and end > night_start:
            return True
        day += pd.Timedelta(days=1)
    return False
