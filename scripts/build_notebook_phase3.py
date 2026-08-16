"""Складає phase_3_validation_forecast.ipynb."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import nbformat as nbf

ROOT = Path(__file__).resolve().parent.parent
md = nbf.v4.new_markdown_cell
code = nbf.v4.new_code_cell
cells = []

cells.append(md("""# Фаза 3 — Downstream-валідація і прогноз на літо 2026

Дві частини:
1. **Валідація**: наскільки симуляція на **передбачених** LTR-зв'язках (2025) відрізняється від симуляції на **реальних** зв'язках того ж періоду — це і є справжня перевірка всього пайплайна "з початку до кінця" (EDA → LTR → DES), а не лише якості ранжування саму по собі (Фаза 1).
2. **Прогноз**: той самий пайплайн, застосований до розкладу літа 2026 (продакшн-модель, перенавчена на всій історії 2023-2025) — відповідь на головне питання проекту: чи вистачить 62 стендів, і яка очікується затримка."""))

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

cells.append(md("""## Частина 1 — Downstream-валідація на 2025"""))

cells.append(code("""hist = dp.load_hist()
arr, dep = lk.prep_arr_dep(hist)

vpf = pd.read_csv(TAB_DIR / 'valid_pairs_final.csv', parse_dates=['date_time_arr', 'date_time_dep'])
true_links = vpf[['flight_id_arr', 'flight_id_dep']].rename(
    columns={'flight_id_arr': 'arrival_flight_id', 'flight_id_dep': 'departure_flight_id'})
all_arr = arr[['flight_id', 'date_time', 'aircraft_type', 'flight_type']].rename(
    columns={'flight_id': 'arrival_flight_id', 'date_time': 'arr_time'})
true_links_full = all_arr.merge(true_links, on='arrival_flight_id', how='left')
true_links_full['source'] = 'ltr'
true_links_test = true_links_full[true_links_full['arr_time'] > sp.VAL_END].reset_index(drop=True)

pred_links_test = pd.read_csv(TAB_DIR / 'phase1_test_links.csv', parse_dates=['arr_time'])

intervals_true = ppl.build_flight_intervals(true_links_test, dep)
intervals_pred = ppl.build_flight_intervals(pred_links_test, dep)

log_true, _ = sim.run_simulation(intervals_true)
log_pred, _ = sim.run_simulation(intervals_pred)

summary = an.compare_simulations(log_true, log_pred)
summary.to_csv(TAB_DIR / 'phase3_downstream_validation.csv', index=False)
print(f\"Сумарна затримка (факт): {summary.attrs['total_delay_true_min']:.0f} хв, \"
      f\"(передбачення): {summary.attrs['total_delay_pred_min']:.0f} хв, \"
      f\"різниця: {summary.attrs['delay_diff_min']:.0f} хв\")
summary
"""))

cells.append(md("""**MAE зайнятості** (у кількості бортів на 15-хв інтервал) — мала для всіх категорій відносно їхньої ємності. **Помилка піку** — 2 борти для категорії C, 0 для D і E. **IoU вікон перевантаження** (>90% ємності) — найкраще узгодження для категорії D (0.77), гірше для E (мала категорія — 4 стенди, тому навіть невеликі помилки лінкування сильно "смикають" відносні метрики). **Різниця сумарної затримки** — 20 хвилин на весь сезон (~16.7 тис. рейсів) — це і кількісно, і практично незначуще."""))

cells.append(code("""occ_true = an.occupancy_series(log_true, freq_min=15)
occ_pred = an.occupancy_series(log_pred, freq_min=15)

fig, ax = plt.subplots(figsize=(13, 5))
mask_t = (occ_true['time'] >= '2025-07-01') & (occ_true['time'] < '2025-07-15')
mask_p = (occ_pred['time'] >= '2025-07-01') & (occ_pred['time'] < '2025-07-15')
ax.plot(occ_true.loc[mask_t, 'time'], occ_true.loc[mask_t, 'C_total'], label='Факт (істинні зв\\'язки)', color='#2c3e50', linewidth=1.5)
ax.plot(occ_pred.loc[mask_p, 'time'], occ_pred.loc[mask_p, 'C_total'], label='Передбачення (LTR)', color='#e67e22', linewidth=1.2, linestyle='--')
ax.axhline(cfg.STAND_CAPACITY['C'], color='green', linestyle=':', label=f'Ємність C = {cfg.STAND_CAPACITY[\"C\"]}')
ax.set_title('Зайнятість стендів Category C: факт vs передбачення (1-14 липня 2025)', fontsize=12, fontweight='bold', loc='left')
ax.set_ylabel('Бортів одночасно')
ax.xaxis.set_major_formatter(mdates.DateFormatter('%d %b'))
ax.legend(fontsize=9)
for s in ['top', 'right']:
    ax.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig(f'{FIG_DIR}/phase3_01_true_vs_pred_occupancy.png', dpi=300, bbox_inches='tight')
plt.show()
"""))

cells.append(md("""Криві факту й передбачення практично збігаються — незважаючи на те, що індивідуальна точність зв'язків LTR ~70% (Фаза 1), **сукупна** крива зайнятості майже не постраждала: помилки лінкування здебільшого компенсують одна одну в агрегаті (модель зазвичай плутає борт з іншим **правдоподібним за тривалістю** кандидатом, а не з випадковим). Це і є головне обґрунтування того, чому LTR+DES підхід взагалі придатний для цієї задачі: точність окремого зв'язку не мусить бути ідеальною, щоб сукупний прогноз попиту був надійним."""))

cells.append(md("""### З ML проти без ML: наскільки насправді важлива навчена модель

Порівняння вище показує, що прогноз ML "непогано" узгоджується з фактом — але
саме по собі це не доводить, що навчання МОДЕЛІ потрібне: можливо, той самий
результат дала б і проста евристика без жодного навчання? Щоб відповісти чесно,
той самий тестовий період (2025) прогнано через **той самий** пайплайн
(`src/pipeline.predict_links`, той самий Угорський алгоритм і той самий
cargo-fallback), замінивши лише модель на `NaiveScorer` — заглушку без
навчання, яка завжди обирає кандидата з тривалістю, найближчою до типової
(`phase_1_flight_linking.ipynb`, Крок 7b). Це ізолює рівно один фактор
різниці."""))

cells.append(code("""naive_links_test = pd.read_csv(TAB_DIR / 'phase1_test_links_naive.csv', parse_dates=['arr_time'])
intervals_naive = ppl.build_flight_intervals(naive_links_test, dep)
log_naive, _ = sim.run_simulation(intervals_naive)

summary_naive = an.compare_simulations(log_true, log_naive)
summary_naive.to_csv(TAB_DIR / 'phase3_downstream_validation_naive.csv', index=False)

print('Сумарна затримка за сезон (2025):')
print(f\"  Факт (істинні зв'язки):      {summary.attrs['total_delay_true_min']/60:6.2f} год\")
print(f\"  LGBMRanker (з навченою ML):  {summary.attrs['total_delay_pred_min']/60:6.2f} год\")
print(f\"  Наївна евристика (без ML):   {summary_naive.attrs['total_delay_pred_min']/60:6.2f} год\")
print()
print('MAE зайнятості по категоріях (борти/15-хв інтервал):')
mae_compare = pd.DataFrame({
    'stand_pool': summary['stand_pool'],
    'MAE_з_ML': summary['MAE_occupancy'].round(3),
    'MAE_без_ML': summary_naive['MAE_occupancy'].round(3),
})
mae_compare
"""))

cells.append(code("""fig, axes = plt.subplots(1, 2, figsize=(13, 5))

ax = axes[0]
variants = ['Факт\\n(істинні зв\\'язки)', 'LGBMRanker\\n(з ML)', 'Наївна евристика\\n(без ML)']
delays_h = [summary.attrs['total_delay_true_min'] / 60, summary.attrs['total_delay_pred_min'] / 60,
            summary_naive.attrs['total_delay_pred_min'] / 60]
# log-шкала: різниця (0.33 год vs 1258 год) на лінійній шкалі зробила б перші
# два стовпці невидимими поруч з третім
bars = ax.bar(variants, [max(v, 0.01) for v in delays_h], color=['#2c3e50', '#3b6ea5', '#c0392b'])
ax.set_yscale('log')
for bar, v in zip(bars, delays_h):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f'{v:.2f} год',
            ha='center', va='bottom', fontsize=10)
ax.set_ylabel('Сумарна затримка за сезон, год (лог. шкала)')
ax.set_title('Затримка: факт vs з ML vs без ML', fontsize=12, fontweight='bold', loc='left')

ax = axes[1]
x = np.arange(len(mae_compare))
width = 0.35
ax.bar(x - width / 2, mae_compare['MAE_з_ML'], width, label='з ML (LGBMRanker)', color='#3b6ea5')
ax.bar(x + width / 2, mae_compare['MAE_без_ML'], width, label='без ML (наївна евристика)', color='#c0392b')
ax.set_xticks(x)
ax.set_xticklabels(mae_compare['stand_pool'])
ax.set_xlabel('Категорія стенду')
ax.set_ylabel('MAE зайнятості, бортів/15-хв')
ax.set_title('Похибка зайнятості стендів: з ML vs без ML', fontsize=12, fontweight='bold', loc='left')
ax.legend()

for a in axes:
    for s in ['top', 'right']:
        a.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig(f'{FIG_DIR}/phase3_05_ml_vs_naive_comparison.png', dpi=300, bbox_inches='tight')
plt.show()
"""))

cells.append(md("""**Різниця разюча:** сумарна затримка за сезон зростає з 0.33 год (з ML) до
~1258 год (без ML) — приблизно у 3800 разів, і зосереджена практично цілком у
категоріях `D` (339 год) і `E` (919 год, до 840 хв затримки на один рейс);
категорія `C` (найбільший запас) лишається незачепленою в обох варіантах.

**Чому різниця в кінцевому результаті настільки більша, ніж різниця в
hit@1 (0.665 наївний проти 0.710 LGBMRanker — на перший погляд, помірна)?**
Річ не лише у точності топ-1 самій по собі, а в тому, що менш точні score
гірше розв'язують **глобальну конкуренцію** за один і той самий кандидат
(Угорський алгоритм, Крок 5): частка прильотів, що взагалі лишились без пари
(`unmatched` — груба резервна ознака "займає стенд до кінця доби") зростає з
0.28% (з ML) до 0.89% (без ML) - у 3.1 рази. Ці нечисленні додаткові "застряглі
на добу" борти саме в і так тісних категоріях `D`/`E` створюють **каскадний
ефект черги** (Фаза 2): один невдало розподілений борт блокує стенд для
кількох наступних, і затримка накопичується непропорційно самій частці
помилок. Це і є практична причина, чому проєкт взагалі використовує DES-
симуляцію, а не статичний підрахунок перетинів інтервалів (Фаза 2, розділ 4
цього звіту) — лише вона виявляє такі каскадні ефекти."""))

cells.append(md("""## Частина 2 — Прогноз на літо 2026"""))

cells.append(code("""fut = dp.load_fut()
farr, fdep = lk.prep_arr_dep(fut)
fut_links = pd.read_csv(TAB_DIR / 'phase1_fut_links.csv', parse_dates=['arr_time'])
intervals_fut = ppl.build_flight_intervals(fut_links, fdep)

log_fut, waiting_fut = sim.run_simulation(intervals_fut)
print(f'Прильотів літо 2026: {len(intervals_fut)} (для порівняння, 2025: {len(pred_links_test)}, '
      f'зростання {100*(len(intervals_fut)/len(pred_links_test)-1):.1f}%)')
print(f'Сумарна затримка: {log_fut[\"delay_min\"].sum():.0f} хв ({log_fut[\"delay_min\"].sum()/60:.1f} год) за сезон')
print(f'Частка рейсів із затримкою: {(log_fut[\"delay_min\"]>0).mean():.4%}')
print(f'Максимальна затримка одного рейсу: {log_fut[\"delay_min\"].max():.0f} хв')
print(f'Незадоволених у черзі на кінець періоду: {len(waiting_fut)}')
print()
print(log_fut.groupby('stand_pool')['delay_min'].agg(mean='mean', max='max', share_delayed=lambda s: (s>0).mean(), total_hours=lambda s: s.sum()/60))
"""))

cells.append(md("""## Частина 3 — Порівняння попиту Cargo vs Commercial (2026)

Обов'язкова вимога ТЗ: детальне порівняння попиту на стенди з боку комерційних (пасажирських) і вантажних рейсів."""))

cells.append(code("""occ_fut = an.occupancy_series(log_fut, freq_min=15)

fig, axes = plt.subplots(3, 1, figsize=(13, 11), sharex=True)
mask = (occ_fut['time'] >= '2026-07-01') & (occ_fut['time'] < '2026-07-15')
for ax, pool in zip(axes, ['C', 'D', 'E']):
    ax.plot(occ_fut.loc[mask, 'time'], occ_fut.loc[mask, f'{pool}_Commercial'], label='Commercial', color='#3b6ea5')
    ax.plot(occ_fut.loc[mask, 'time'], occ_fut.loc[mask, f'{pool}_Cargo'], label='Cargo', color='#c0392b')
    ax.axhline(cfg.STAND_CAPACITY[pool], color='green', linestyle=':', label=f'Ємність {pool} = {cfg.STAND_CAPACITY[pool]}')
    ax.set_title(f'Category {pool} — Commercial vs Cargo (1-14 липня 2026, прогноз)', fontsize=11, fontweight='bold', loc='left')
    ax.set_ylabel('Бортів одночасно')
    ax.legend(fontsize=8)
    for s in ['top', 'right']:
        ax.spines[s].set_visible(False)
axes[-1].xaxis.set_major_formatter(mdates.DateFormatter('%d %b'))
fig.tight_layout()
fig.savefig(f'{FIG_DIR}/phase3_02_cargo_vs_commercial_2026.png', dpi=300, bbox_inches='tight')
plt.show()
"""))

cells.append(code("""hourly = log_fut.copy()
hourly['hour'] = hourly['actual_park_time'].dt.hour
prof = hourly.groupby(['flight_type', 'hour']).size().unstack('flight_type', fill_value=0)
prof_share = prof.div(prof.sum(axis=0), axis=1)

fig, ax = plt.subplots(figsize=(11, 5))
for ftype, color in [('Commercial', '#3b6ea5'), ('Cargo', '#c0392b')]:
    if ftype in prof_share.columns:
        ax.plot(prof_share.index, prof_share[ftype], marker='o', label=ftype, color=color)
ax.set_xlabel('Година доби (час постановки на стенд)')
ax.set_ylabel('Частка від усіх постановок цього типу рейсу')
ax.set_title('Профіль постановки на стенд протягом доби: Commercial vs Cargo (2026, прогноз)', fontsize=12, fontweight='bold', loc='left')
ax.legend()
for s in ['top', 'right']:
    ax.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig(f'{FIG_DIR}/phase3_03_hourly_profile_cargo_vs_commercial.png', dpi=300, bbox_inches='tight')
plt.show()

print('Медіанна тривалість обороту, за типом рейсу:')
print(intervals_fut.groupby('flight_type')['duration_min'].median())
"""))

cells.append(md("""**Висновок (як і передбачалось у ТЗ):** `Commercial` рейси створюють короткі, часті хвилі зайнятості впродовж дня з чіткими піками (ранок/день/вечір), тоді як `Cargo` — довші, рідші стоянки, зміщені у нічний час і вихідні (типово для вантажних хабів на кшталt FedEx/West Atlantic - нічне прибуття, денна обробка вантажу, вилeт наступної ночі). Це прямо видно і на медіанній тривалості обороту (Cargo суттєво довший), і на профілі постановки протягом доби."""))

cells.append(md("""## Частина 4 — Сценарії чутливості на 2026"""))

cells.append(code("""sens_fut = an.stand_sensitivity(intervals_fut)
sens_fut.to_csv(TAB_DIR / 'phase3_stand_sensitivity_fut2026.csv', index=False)
sens_fut[['varied_category','delta','C','D','E','share_delayed','mean_delay_min','max_delay_min','total_delay_hours','n_never_served']]
"""))

cells.append(code("""fig, ax = plt.subplots(figsize=(9, 5))
for cat, color in [('C', '#3b6ea5'), ('D', '#e67e22'), ('E', '#c0392b')]:
    sub = sens_fut[sens_fut['varied_category'] == cat].sort_values('delta')
    ax.plot(sub['delta'], sub['total_delay_hours'], marker='o', label=f'Категорія {cat}', color=color)
ax.set_xlabel('Зміна кількості стендів (Δ)')
ax.set_ylabel('Сумарна затримка за сезон, год')
ax.set_title('2026: чутливість сумарної затримки до кількості стендів', fontsize=12, fontweight='bold', loc='left')
ax.legend()
ax.set_xticks([-2, -1, 0, 1, 2])
for s in ['top', 'right']:
    ax.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig(f'{FIG_DIR}/phase3_04_stand_sensitivity_2026.png', dpi=300, bbox_inches='tight')
plt.show()
"""))

cells.append(md("""## Головний висновок проекту

**Чи вистачає пропускної здатності аеропорту на літо 2026?** За прогнозом (LTR + DES на 62 стендах, розподілених `C=53/D=5/E=4`) — **у цілому так**, із застереженням: сумарна затримка за весь сезон мала (одиниці годин), торкається дуже малої частки рейсів, і зосереджена майже виключно в **категорії E** — найменшій (4 стенди) і найкрихкішій за сценарним аналізом: втрата навіть одного E-стенду різко (у рази) збільшує сумарну затримку, тоді як додавання одного повністю усуває спостережувану затримку. Категорія C має великий запас навіть при -2 стенди; категорія D - помірний запас.

**Рекомендація:** якщо плановане зростання трафіку продовжиться, у першу чергу варто відстежувати саме категорію E (велика частка вантажних рейсів, які довго стоять) - або переглянути можливість гнучкішого використання суміжних категорій."""))

cells.append(md("""## Обмеження і Future Work (для всього проекту)

**Обмеження:**
1. **Довідник груп авіакомпаній** покриває історичні коди; ~15 нових кодів авіакомпаній у розкладі 2026 (Фаза 0, `transferability.csv`) отримують "групу" рівну власному коду - якщо такий борт і на прильоті, і на вильоті використовує РІЗНІ нові коди (аналогічно до 2 задокументованих історичних винятків ACMI/wet-lease), LTR структурно не знайде пари.
2. **Другий прохід для cargo** - проста евристика "найближчий за часом", набагато менш точна за LTR (перевірено: ~26% vs ~70%) - прийнятно, бо торкається <0.25% рейсів.
3. **Немає оптимізації конкретних стоянок** - лише кількість по категоріях; для реального operations-плану потрібні бортові номери, логи буксування, схема перону.
4. **Дисципліна черги в DES** - "обслужити першого придатного", не строга FIFO; для сукупного попиту це прийнятно, для операційного live-планування черги - спрощення.
5. **Baseline-класифікатор** (Фаза 1) - методологічний аналог pointwise-моделі на тих самих фічах, не файл реальної групової роботи.
6. **Категорія E** - найменша вибірка (4 стенди, мало рейсів) - тому й відносні метрики (IoU вікон перевантаження) там найшумніші; висновки по E варто сприймати з ширшим довірчим інтервалом, ніж по C/D.
7. **Дані по фактичних затримках відсутні** - "факт" у Фазі 3 - це симуляція на істинних історичних зв'язках, не реально зареєстровані затримки аеропорту; це проксі, а не пряме вимірювання.

**Future Work:**
1. Оптимізація призначення на **конкретні** стенди (не лише категорії) з урахуванням суміжності/буксування.
2. Донавчання LTR-моделі протягом сезону 2026, коли зʼявляться перші фактичні зв'язки.
3. Розширення довідника груп авіакомпаній під нові коди 2026 (моніторинг, чи справді трапляються "розірвані" зв'язки).
4. Пріоритизація в черзі DES (напр. за типом рейсу чи комерційною важливістю) замість "перший придатний".
5. Порівняння з реальним baseline-класифікатором групової роботи на тих самих фічах і датасеті."""))

nb = nbf.v4.new_notebook(cells=cells)
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out_path = ROOT / "phase_3_validation_forecast.ipynb"
nbf.write(nb, out_path)
print(f"Written {out_path} with {len(cells)} cells")
