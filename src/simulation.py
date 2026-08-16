"""
Фаза 2 - DES (discrete event simulation) зайнятості стендів.

Чому не бібліотека simpy: стенд категорії E - складений ресурс (або 1 велике
місце для D/E, або 2 малих для A/B/C, і стенд не можна "розділити" заднім
числом, коли він уже наполовину зайнятий малим бортом) - це не мапиться на
стандартний simpy.Resource. Замість цього - невеликий власний event-driven
рушій на heapq (класична архітектура DES: черга подій за часом, обробка по
одній, породження нових подій) - full control над цією логікою.

Ключова причина, чому потрібна саме симуляція, а не статичний підрахунок
перетинів інтервалів: затримка КАСКАДНО зсуває фактичний час звільнення
стенду (борт займає стенд стільки ж хвилин, скільки планувалось, але
починає пізніше - тому й звільняє пізніше), що може створювати чергу для
наступних бортів. Статичний підрахунок за розкладом цього не відтворює.
"""
from __future__ import annotations

import heapq
import itertools

import numpy as np
import pandas as pd

from src import config as cfg


def _is_small(aircraft_type: str) -> bool:
    return aircraft_type in ("A", "B", "C")


def run_simulation(flights: pd.DataFrame, stand_capacity: dict | None = None) -> pd.DataFrame:
    """
    flights: колонки arrival_flight_id, arr_time, duration_min, aircraft_type, flight_type.
    Повертає лог по кожному прильоту: actual_park_time, actual_release_time,
    delay_min, stand_type_used ('C'/'D'/'E_big'/'E_small').
    """
    cap = stand_capacity or cfg.STAND_CAPACITY
    c_free, d_free, e_free, e_half = cap["C"], cap["D"], cap["E"], 0

    seq = itertools.count()
    flights = flights.sort_values("arr_time").reset_index(drop=True)

    events = []
    for r in flights.itertuples(index=False):
        heapq.heappush(events, (r.arr_time, next(seq), "arrival", r))

    waiting = []
    log = []

    def try_allocate(aircraft_type: str):
        nonlocal c_free, d_free, e_free, e_half
        if _is_small(aircraft_type):
            if c_free > 0:
                c_free -= 1
                return "C"
            if d_free > 0:
                d_free -= 1
                return "D"
            if e_half > 0:
                e_half -= 1
                return "E_small_fill"  # займає 2-й (останній вільний) слот наполовину зайнятого стенду
            if e_free > 0:
                e_free -= 1
                e_half += 1
                return "E_small_open"  # відкриває новий стенд як "наполовину зайнятий"
            return None
        # D або E - потрібне ціле місце
        if aircraft_type == "D" and d_free > 0:
            d_free -= 1
            return "D"
        if e_free > 0:
            e_free -= 1
            return "E_big"
        return None

    def release(stand_type: str):
        nonlocal c_free, d_free, e_free, e_half
        if stand_type == "C":
            c_free += 1
        elif stand_type == "D":
            d_free += 1
        elif stand_type == "E_big":
            e_free += 1
        elif stand_type == "E_small_fill":
            e_half += 1  # 2 occ -> 1 occ: стенд знов "наполовину"
        elif stand_type == "E_small_open":
            e_free += 1  # 1 occ -> 0 occ: стенд знов повністю вільний

    def serve(r, current_time, stand_type):
        delay_min = (current_time - r.arr_time).total_seconds() / 60
        release_time = current_time + pd.Timedelta(minutes=float(r.duration_min))
        heapq.heappush(events, (release_time, next(seq), "release", stand_type))
        log.append({
            "arrival_flight_id": r.arrival_flight_id,
            "arr_time": r.arr_time,
            "aircraft_type": r.aircraft_type,
            "flight_type": r.flight_type,
            "stand_type_used": stand_type[:1] if stand_type.startswith("E") else stand_type,
            "stand_pool": "E" if stand_type.startswith("E") else stand_type,
            "actual_park_time": current_time,
            "actual_release_time": release_time,
            "delay_min": delay_min,
        })

    def drain_queue(current_time):
        nonlocal waiting
        still = []
        for w in waiting:
            stand = try_allocate(w.aircraft_type)
            if stand:
                serve(w, current_time, stand)
            else:
                still.append(w)
        waiting = still

    while events:
        time, _, kind, payload = heapq.heappop(events)
        if kind == "arrival":
            r = payload
            stand = try_allocate(r.aircraft_type)
            if stand:
                serve(r, time, stand)
            else:
                waiting.append(r)
        else:  # "release"
            release(payload)
            drain_queue(time)

    log_df = pd.DataFrame(log)
    if waiting:
        # лишились у черзі до кінця періоду симуляції - недостатньо ємності,
        # рахуємо як "не обслуговано" (нескінченна затримка) і повідомляємо явно
        print(f"[simulation] УВАГА: {len(waiting)} бортів так і не отримали стенд до кінця періоду.")
    return log_df, waiting
