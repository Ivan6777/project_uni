"""
Хронологічний спліт (AI_Agent_Instructions.md, Фаза 1, п.1). Дані - три літніх
сезони (червень-серпень 2023/2024/2025), спліт робиться суворо по часу
прильоту, без випадкового перемішування:

  Train = Літо 2023 (повністю) + 1-а половина Літа 2024 (01.06-15.07)
  Val   = 2-а половина Літа 2024 (16.07-31.08)
  Test  = Літо 2025 (повністю)
"""
import pandas as pd

TRAIN_END = pd.Timestamp("2024-07-15 23:59:59")
VAL_END = pd.Timestamp("2024-08-31 23:59:59")


def split_of(date_time_arr: pd.Series) -> pd.Series:
    out = pd.Series("test", index=date_time_arr.index)
    out[date_time_arr <= VAL_END] = "val"
    out[date_time_arr <= TRAIN_END] = "train"
    return out
