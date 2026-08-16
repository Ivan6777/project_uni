"""Складає phase_2_des_simulation.ipynb."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import nbformat as nbf

ROOT = Path(__file__).resolve().parent.parent
md = nbf.v4.new_markdown_cell
code = nbf.v4.new_code_cell
cells = []

cells.append(md("""# Фаза 2 — DES: симуляція зайнятості стендів

**Вхід:** зв'язки приліт↔виліт із Фази 1 (`tables/phase1_test_links.csv` — тестовий період 2025 на передбаченнях LTR; надалі, у Фазі 3, той самий підхід застосовується до прогнозу на 2026).

**Задача:** перетворити ці зв'язки на інтервали зайнятості стенду й змоделювати чергу, коли стендів на всіх не вистачає — включно з **каскадним ефектом затримки** (борт, що чекав на стенд, займає його стільки ж хвилин, скільки планувалось, але звільняє пізніше — це може створити чергу для наступного борта). Саме це відрізняє симуляцію від простого статичного підрахунку перетинів інтервалів за розкладом."""))

cells.append(code("""import sys
sys.path.insert(0, '.')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

from src import config as cfg, data_prep as dp, linking as lk, pipeline as ppl, simulation as sim, analysis as an, splits as sp

FIG_DIR = cfg.FIG_DIR
TAB_DIR = cfg.TAB_DIR
pd.set_option('display.width', 160)
plt.rcParams['figure.dpi'] = 100
"""))

cells.append(md("""## Архітектура симулятора (`src/simulation.py`)

**Чому не бібліотека `simpy`, хоча вона встановлена і розглядалась.** Стенд категорії E — складений ресурс: або 1 велике місце (борт D/E), або 2 малих (борти A/B/C) — і стенд не можна "розділити заднім числом", коли він уже наполовину зайнятий малим бортом. Це не мапиться на стандартний `simpy.Resource` (однорідний пул однакових слотів). Замість цього — власний невеликий event-driven рушій на `heapq` (класична архітектура DES: черга подій за часом, обробка по одній, породження нових подій), що дає повний контроль над цією логікою. Для C і D категорій (однорідні пули) `simpy.Resource` підійшов би ідеально — але для консистентності всі три категорії оброблені одним рушієм.

**Правило посадки (best-fit):** малий борт (A/B/C) шукає стенд у порядку `C → D → E (як половина)`; великий борт (D) — `D → E (ціле місце)`; борт E — тільки ціле місце E. Це віддає перевагу меншим стендам для малих бортів, залишаючи великі стенди вільними для великих бортів, коли можливо.

**Чергa:** якщо стенду немає — борт чекає. Після кожного звільнення стенду сканується весь список очікування (а не лише перший) — і обслуговується кожен, кому зараз є придатний стенд (реалістичніше за сувору FIFO, коли різні борти потребують різних типів стендів)."""))

cells.append(md("""## Крок 1 — Санчек: симуляція на ІСТИННИХ історичних зв'язках

Якщо прогнати симуляцію на **реальних** зв'язках усієї історії (2023-2025) з обраною конфігурацією стендів (`C=53, D=5, E=4` — "доведений мінімум" із Фази 0), затримка має бути практично нульовою: ця конфігурація за побудовою покриває реальний історичний пік. Це — емпірична перевірка вибору між двома підходами до розподілу 62 стендів по категоріях, які лишились у чорнових таблицях Фази 0 (`stand_allocation_historical.csv`: P95-based, `C=56, D=5, E=1` — проти "доведеного мінімуму" `C=53, D=5, E=4`, зафіксованого у `parameter_passport.csv`)."""))

cells.append(code("""hist = dp.load_hist()
arr, dep = lk.prep_arr_dep(hist)

vpf = pd.read_csv(TAB_DIR / 'valid_pairs_final.csv', parse_dates=['date_time_arr', 'date_time_dep'])
true_links = vpf[['flight_id_arr', 'flight_id_dep']].rename(
    columns={'flight_id_arr': 'arrival_flight_id', 'flight_id_dep': 'departure_flight_id'})
all_arr = arr[['flight_id', 'date_time', 'aircraft_type', 'flight_type']].rename(
    columns={'flight_id': 'arrival_flight_id', 'date_time': 'arr_time'})
true_links_full = all_arr.merge(true_links, on='arrival_flight_id', how='left')
true_links_full['source'] = 'ltr'

intervals_true_all = ppl.build_flight_intervals(true_links_full, dep)

CAPACITY_PROVEN = cfg.STAND_CAPACITY                      # {'C':53,'D':5,'E':4}
CAPACITY_P95_DRAFT = {'C': 56, 'D': 5, 'E': 1}             # чорновий варіант з Фази 0, для порівняння

log_proven, waiting_proven = sim.run_simulation(intervals_true_all, CAPACITY_PROVEN)
log_p95, waiting_p95 = sim.run_simulation(intervals_true_all, CAPACITY_P95_DRAFT)

comparison = pd.DataFrame([
    {'конфігурація': f'proven-minimum {CAPACITY_PROVEN}', 'сумарна затримка, год': log_proven['delay_min'].sum()/60,
     'частка рейсів із затримкою': (log_proven['delay_min']>0).mean(), 'макс. затримка, хв': log_proven['delay_min'].max()},
    {'конфігурація': f'P95-based (чорновик) {CAPACITY_P95_DRAFT}', 'сумарна затримка, год': log_p95['delay_min'].sum()/60,
     'частка рейсів із затримкою': (log_p95['delay_min']>0).mean(), 'макс. затримка, хв': log_p95['delay_min'].max()},
])
comparison.to_csv(TAB_DIR / 'phase2_capacity_choice_validation.csv', index=False)
comparison
"""))

cells.append(md("""**Висновок:** конфігурація "доведений мінімум" (`C=53,D=5,E=4`), обрана у Фазі 0, при реплеї реальної історії дає практично нульову затримку — підтверджуючи, що вона коректно відображає фактичну пропускну здатність аеропорту. P95-based чорновий варіант (лише 1 стенд категорії E) створює величезну штучну затримку при реплеї тієї самої реальної історії — цього просто не могло статись насправді (є документальний доказ: до 4 бортів Cat E одночасно на землі за 3 роки), тобто цей варіант некоректно занижує реальну ємність. Це остаточно вирішує відкрите питання, позначене після огляду Фази 0."""))

cells.append(md("""## Крок 2 — Симуляція на передбачених LTR-зв'язках (тест-2025)"""))

cells.append(code("""test_links = pd.read_csv(TAB_DIR / 'phase1_test_links.csv', parse_dates=['arr_time'])
intervals_pred = ppl.build_flight_intervals(test_links, dep)
log_pred, waiting_pred = sim.run_simulation(intervals_pred)

print(f'Прильотів: {len(intervals_pred)}')
print(f'Середня затримка: {log_pred["delay_min"].mean():.3f} хв, макс: {log_pred["delay_min"].max():.0f} хв, '
      f'частка з затримкою: {(log_pred["delay_min"]>0).mean():.4%}')
print(log_pred['stand_pool'].value_counts())
"""))

cells.append(md("""## Крок 3 — Часові ряди зайнятості (по категоріях і типу рейсу)

Вимога Фази 2: логувати зайнятість окремо для `Commercial` і `Cargo` в кожен момент часу. Приклад — два тижні липня 2025, категорія C (найбільша) і категорія E (найменша, найчутливіша)."""))

cells.append(code("""occ = an.occupancy_series(log_pred, freq_min=15)

fig, axes = plt.subplots(2, 1, figsize=(13, 8), sharex=True)
mask = (occ['time'] >= '2025-07-01') & (occ['time'] < '2025-07-15')

ax = axes[0]
ax.plot(occ.loc[mask, 'time'], occ.loc[mask, 'C_Commercial'], label='Commercial', color='#3b6ea5')
ax.plot(occ.loc[mask, 'time'], occ.loc[mask, 'C_Cargo'], label='Cargo', color='#c0392b')
ax.axhline(cfg.STAND_CAPACITY['C'], color='green', linestyle=':', label=f'Ємність C = {cfg.STAND_CAPACITY["C"]}')
ax.set_title('Зайнятість стендів Category C за типом рейсу (1-14 липня 2025)', fontsize=12, fontweight='bold', loc='left')
ax.set_ylabel('Бортів одночасно')
ax.legend(fontsize=8)

ax = axes[1]
ax.plot(occ.loc[mask, 'time'], occ.loc[mask, 'E_Commercial'], label='Commercial', color='#3b6ea5')
ax.plot(occ.loc[mask, 'time'], occ.loc[mask, 'E_Cargo'], label='Cargo', color='#c0392b')
ax.axhline(cfg.STAND_CAPACITY['E'], color='green', linestyle=':', label=f'Ємність E = {cfg.STAND_CAPACITY["E"]}')
ax.set_title('Зайнятість стендів Category E за типом рейсу (1-14 липня 2025)', fontsize=12, fontweight='bold', loc='left')
ax.set_ylabel('Бортів одночасно')
ax.xaxis.set_major_formatter(mdates.DateFormatter('%d %b'))
ax.legend(fontsize=8)

for a in axes:
    for s in ['top', 'right']:
        a.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig(f'{FIG_DIR}/phase2_01_occupancy_by_type_2weeks.png', dpi=300, bbox_inches='tight')
plt.show()
"""))

cells.append(md("""**Характер використання (як і очікувалось у ТЗ):** вантажні рейси (`Cargo`) створюють довші, рідші, часто нічні/вихідні піки (тривалі стоянки FedEx/West Atlantic), тоді як пасажирські (`Commercial`) — короткі, часті хвилі впродовж дня з чіткими денними піками. Категорія E (найменша, 4 стенди) — переважно вантажна за структурою використання, тому найчутливіша до змін попиту."""))

cells.append(md("""## Крок 4 — Сценарії чутливості: ±1, ±2 стенди по кожній категорії

Незалежно змінюємо кількість стендів кожної категорії (інші лишаються базовими) і дивимось на сумарну затримку. Це MVP-версія аналізу стійкості (Фаза 2, п.5) — оптимізація конкретних стоянок лишається у Future Work."""))

cells.append(code("""sens = an.stand_sensitivity(intervals_pred)
sens_display = sens[['varied_category','delta','C','D','E','share_delayed','mean_delay_min','max_delay_min','total_delay_hours','n_never_served']]
sens.to_csv(TAB_DIR / 'phase2_stand_sensitivity_test2025.csv', index=False)
sens_display
"""))

cells.append(code("""fig, ax = plt.subplots(figsize=(9, 5))
for cat, color in [('C', '#3b6ea5'), ('D', '#e67e22'), ('E', '#c0392b')]:
    sub = sens[sens['varied_category'] == cat].sort_values('delta')
    ax.plot(sub['delta'], sub['total_delay_hours'], marker='o', label=f'Категорія {cat}', color=color)
ax.set_xlabel('Зміна кількості стендів (Δ)')
ax.set_ylabel('Сумарна затримка за сезон, год')
ax.set_title('Чутливість сумарної затримки до кількості стендів (тест-2025)', fontsize=12, fontweight='bold', loc='left')
ax.legend()
ax.set_xticks([-2, -1, 0, 1, 2])
for s in ['top', 'right']:
    ax.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig(f'{FIG_DIR}/phase2_02_stand_sensitivity.png', dpi=300, bbox_inches='tight')
plt.show()
"""))

cells.append(md("""**Висновок:** категорія C нечутлива до ±1-2 (величезний запас — попит ніколи не наближається до межі навіть при -2). Категорія D показує помірну чутливість. Категорія E — найкрихкіша: втрата навіть 1 стенду різко (у рази) збільшує сумарну затримку, тоді як додавання 1 стенду повністю усуває спостережувану затримку в цьому періоді. Це вказує, де саме варто зосередити увагу, якщо потрібно розширювати інфраструктуру."""))

cells.append(md("""## Підсумок Фази 2

- Симулятор — власний DES-рушій на `heapq` (не `simpy` — через нестандартний, "розділюваний" ресурс категорії E).
- **Емпірично підтверджено** вибір "доведений мінімум" (`C=53,D=5,E=4`) для конфігурації стендів над P95-based чорновиком з Фази 0.
- На тест-2025 (передбачені LTR-зв'язки): затримка практично нульова, з категорією E як найчутливішою точкою.
- Занятість стендів залогована окремо по типах рейсів (Commercial/Cargo) - підтверджує очікувану різницю характеру використання.
- Сценарії ±1-2 стенди кількісно показують крихкість категорії E.

**Обмеження цієї фази:**
1. Немає оптимізації **конкретних** стоянок (лише кількість по категоріях) - потребує бортових номерів і схем перону (Future Work).
2. Дисципліна черги - "обслужити першого придатного" (не строга FIFO) - спрощення, прийнятне для оцінки сукупного попиту, але не для операційного планування живої черги.
3. Прильоти без пари займають стенд "до кінця доби" (за ТЗ) - це навмисно консервативне спрощення, що може дещо завищувати зайнятість для нечисленних `unmatched`/`cargo_fallback` рейсів (<0.5% від загальної кількості, Фаза 1)."""))

nb = nbf.v4.new_notebook(cells=cells)
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out_path = ROOT / "phase_2_des_simulation.ipynb"
nbf.write(nb, out_path)
print(f"Written {out_path} with {len(cells)} cells")
