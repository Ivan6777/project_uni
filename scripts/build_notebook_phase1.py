"""Складає phase_1_flight_linking.ipynb з уже перевіреного коду (src/, scripts/)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import nbformat as nbf

ROOT = Path(__file__).resolve().parent.parent

md = nbf.v4.new_markdown_cell
code = nbf.v4.new_code_cell

cells = []

cells.append(md("""# Фаза 1 — Flight Linking: передбачення turnaround-зв'язків через Learning to Rank

**Контекст.** У Фазі 0 ми зʼясували, що для *історичних* рейсів звʼязок приліт↔виліт відомий (`turnaround_flight_id`), а для *майбутнього* розкладу (літо 2026) — ні. Ця фаза навчає модель відновлювати цей звʼязок.

**Чому Learning to Rank, а не класифікація "пара / не пара".** Для кожного прильоту є кілька рейсів-кандидатів на виліт (той самий борт може теоретично полетіти кількома різними вильотами того ж класу і компанії). Це задача **ранжування кандидатів усередині групи** (один приліт = один query group), а не незалежна бінарна класифікація кожної пари — кандидати однієї групи конкурують між собою за одного й того самого прильота. `LGBMRanker` з `objective='lambdarank'` оптимізує саме це — відносний порядок усередині групи, а не абсолютну ймовірність.

**Структура ноутбука:** починаючи з цієї фази, спільний код винесено у пакет `src/` (щоб уникнути дублювання між ноутбуками Фаз 1-3 і скриптами калібрування) — ноутбук імпортує ці модулі й фокusується на послідовності кроків, обґрунтуванні рішень і візуалізації результатів. Фаза 0 (EDA) лишається самодостатнім ноутбуком, оскільки це одноразовий розвідувальний аналіз."""))

cells.append(code("""import sys
sys.path.insert(0, '.')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import lightgbm as lgb
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src import config as cfg, data_prep as dp, linking as lk, features as ft, stats as st, splits as sp, modeling as md, assignment as asg, pipeline as ppl

FIG_DIR = cfg.FIG_DIR
TAB_DIR = cfg.TAB_DIR
pd.set_option('display.width', 160)
plt.rcParams['figure.dpi'] = 100
"""))

cells.append(md("""## Крок 1 — Query Groups: генерація кандидатів

Для кожного прильоту з **історії, що входить в межі охоплення** (тобто має істинну пару в межах `max_turn`=30г, знайдену у Фазі 0) шукаємо всіх кандидатів-вильотів:
- та сама група авіакомпаній (довідник Фази 0);
- той самий клас ВС (A-E);
- час вильоту у вікні `[приліт + min_turn_applicable(категорія, група); приліт + max_turn]`.

Реалізація (`src/linking.py`) не робить наївний cross-join: вильоти групуються по (категорія, група авіакомпаній) і сортуються за часом, а межі вікна кожного прильоту шукаються через `np.searchsorted` — O(log n) на приліт замість O(n)."""))

cells.append(code("""hist = dp.load_hist()
gt = lk.load_ground_truth_pairs()
arrival_ids = set(gt['flight_id_arr'])
print(f'Прильотів в межах охоплення (є істинна пара, turn_min <= {cfg.MAX_TURN_HOURS*60} хв): {len(arrival_ids)}')

cands = lk.build_candidates(hist, arrival_ids=arrival_ids)
cands = lk.attach_labels(cands, gt)
print(f'Рядків-кандидатів: {len(cands)}')
print(f'Query groups (прильотів із хоча б 1 кандидатом): {cands["arrival_flight_id"].nunique()}')
print(f'Позитивів знайдено серед кандидатів: {cands["label"].sum()} з {len(arrival_ids)} очікуваних')
"""))

cells.append(md("""**QA-перевірка:** 2 прильоти з історії не отримали жодного кандидата. Це не помилка коду — це ті самі ~0.01% "одиничних винятків" з довідника груп авіакомпаній Фази 0 (`parameter_passport.csv`: "непокритих пар: 3"): фізичний борт прилітає під кодом однієї авіакомпанії, а вилітає під кодом **іншої**, не спорідненої за довідником (напр. `SIG → LM`, `ZT → S6` — ймовірно, ACMI/wet-lease операції). Оскільки "та сама група авіакомпаній" — свідомий жорсткий фільтр кандидатів (без нього кількість негативів вибухнула б), ці 2 випадки структурно не можуть бути відновлені LTR. Це задокументоване, кількісно мізерне обмеження (0.004% прильотів), а не прихована помилка."""))

cells.append(code("""sizes = cands.groupby('arrival_flight_id').size()
print(sizes.describe())

fig, ax = plt.subplots(figsize=(9, 4))
ax.hist(sizes, bins=40, color='#3b6ea5', edgecolor='white')
ax.set_xlabel('Кількість кандидатів на один приліт (розмір query group)')
ax.set_ylabel('Кількість прильотів')
ax.set_title('Розподіл розмірів query groups', fontsize=12, fontweight='bold', loc='left')
for s in ['top', 'right']:
    ax.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig(f'{FIG_DIR}/phase1_01_query_group_sizes.png', dpi=300, bbox_inches='tight')
plt.show()
print(f'Максимальний розмір групи: {sizes.max()} — негативний семплінг НЕ потрібен '
      f'(розмір природньо обмежений вікном max_turn і партиціюванням по категорія×група).')
"""))

cells.append(md("""## Крок 2 — Хронологічний спліт

Суворо по часу прильоту, без випадкового перемішування (`src/splits.py`):
- **Train** = Літо 2023 + перша половина Літа 2024 (01.06-15.07.2024)
- **Val** = друга половина Літа 2024 (16.07-31.08.2024)
- **Test** = Літо 2025 (повністю, лише для фінальної оцінки)"""))

cells.append(code("""cands['split'] = sp.split_of(cands['arr_time'])
print(cands.groupby('split')['arrival_flight_id'].nunique())
"""))

cells.append(md("""## Крок 3 — Фічі: визначення і валідація

**Важливий принцип:** `LGBMRanker` порівнює кандидатів **тільки всередині однієї query group**. Фіча, що є константою всередині групи (напр. `aircraft_type`, `airline_group` — вони однакові для всіх кандидатів одного прильоту за побудовою фільтра), **не впливає на ранжування взагалі** — тому їх немає у списку фіч.

**Запобігання витоку даних (data leakage).** `min_turn`/медіана обороту "своєї клітинки" (категорія×група) — це статистики, порахoвані у Фазі 0 на **всіх** 3 роках одразу (нормально для розвідувального EDA). Але якщо ці ж числа використати як **фічі моделі**, навчена на TRAIN модель непомітно "побачить" статистику з VAL/TEST-періоду. Тому для фіч ми перераховуємо ці статистики **лише на TRAIN-періоді** (`src/stats.py`) — вікно ж кандидатів (retrieval) і далі використовує глобальну статистику Фази 0, бо це інженерний параметр пошуку, а не значення, яке "бачить" модель."""))

cells.append(code("""vpf = pd.read_csv(TAB_DIR / 'valid_pairs_final.csv', parse_dates=['date_time_arr'])
train_quick = vpf[(vpf['mode'] == 'quick') & (vpf['date_time_arr'] <= sp.TRAIN_END)]
print(f'Quick-пар у TRAIN-періоді для перерахунку статистик фіч: {len(train_quick)}')
train_stats = st.compute_min_turn_stats(train_quick)

df = ft.add_features(cands, train_stats)
print('Фічі:', ft.FEATURE_COLUMNS)
"""))

cells.append(code("""print('Середнє значення фічі за міткою (0 = невірний кандидат, 1 = істинна пара):')
display(df.groupby('label')[ft.FEATURE_COLUMNS].mean().T.round(2))

naive_hit1 = df.loc[df.groupby('arrival_flight_id')['abs_diff_from_median'].idxmin(), 'label'].mean()
print(f'\\nНаївний baseline "обрати кандидата, найближчого до типового обороту своєї клітинки": hit@1 = {naive_hit1:.3f}')
print('Це вже непогано (типова тривалість — сильний сигнал), але лишає ~35% помилок — саме для цього потрібна модель.')
"""))

cells.append(md("""## Крок 4 — Навчання і порівняння РІЗНИХ методів ранжування

Методи для ранжування кандидатів традиційно ділять на три сім'ї (LTR-таксономія):

| Сім'я | Ідея | Метод тут |
|---|---|---|
| **Pointwise** | оцінює кожного кандидата незалежно (не бачить структуру групи) | LogisticRegression, RandomForest, HistGradientBoosting |
| **Pairwise** | вчиться на РІЗНИЦЯХ ознак пари кандидатів "хто краще" | Pairwise LogReg (RankSVM-трюк) |
| **Listwise** | оптимізує порядок усієї групи одразу | LGBMRanker (`lambdarank`) |
| **Naive** | без навчання, евристика | найближчий до типової тривалості клітинки |

Це дає змогу відповісти не лише "яка модель краща", а й **чому**: чи важливіша сама структура групи (pointwise vs pairwise vs listwise), чи здатність моделювати нелінійні взаємодії ознак (лінійні методи vs дерева)."""))

cells.append(code("""train = df[df['split']=='train'].sort_values('arrival_flight_id').reset_index(drop=True)
val   = df[df['split']=='val'].sort_values('arrival_flight_id').reset_index(drop=True)
test  = df[df['split']=='test'].sort_values('arrival_flight_id').reset_index(drop=True)

Xtr, ytr = train[ft.FEATURE_COLUMNS], train['label']
Xva, yva = val[ft.FEATURE_COLUMNS], val['label']
Xte, yte = test[ft.FEATURE_COLUMNS], test['label']
gtr, gva, gte = md.group_sizes(train), md.group_sizes(val), md.group_sizes(test)

# --- Listwise: LGBMRanker (lambdarank) ---
ranker = lgb.LGBMRanker(objective='lambdarank', metric='ndcg', n_estimators=300, num_leaves=31,
                         learning_rate=0.05, min_child_samples=20, random_state=42, verbosity=-1)
ranker.fit(Xtr, ytr, group=gtr, eval_set=[(Xva, yva)], eval_group=[gva], eval_at=[1, 3],
           callbacks=[lgb.early_stopping(30, verbose=False)])
print('LGBMRanker - рання зупинка на ітерації:', ranker.best_iteration_)

# --- Pointwise: 3 різні алгоритмічні сім'ї (лінійна / bagging / boosting) ---
logreg = make_pipeline(SimpleImputer(strategy='median'), StandardScaler(),
                        LogisticRegression(max_iter=2000, class_weight='balanced'))
logreg.fit(Xtr, ytr)

rf_imputer = SimpleImputer(strategy='median').fit(Xtr)
rf = RandomForestClassifier(n_estimators=300, max_depth=12, min_samples_leaf=5,
                             class_weight='balanced', random_state=42, n_jobs=-1)
rf.fit(rf_imputer.transform(Xtr), ytr)

hgb = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
                                      class_weight='balanced', random_state=42)
hgb.fit(Xtr, ytr)

# --- Pairwise: RankSVM-трюк (src/modeling.PairwiseRanker) ---
pairwise = md.PairwiseRanker().fit(train, ft.FEATURE_COLUMNS)

print('Усі методи навчені.')
"""))

cells.append(code("""results = []
for split_name, (X, sdf) in [('train', (Xtr, train)), ('val', (Xva, val)), ('test', (Xte, test))]:
    sdf = sdf.copy()
    sdf['score_ranker'] = ranker.predict(X)
    sdf['score_pairwise'] = pairwise.predict(sdf)
    sdf['score_logreg'] = logreg.predict_proba(X)[:, 1]
    sdf['score_rf'] = rf.predict_proba(rf_imputer.transform(X))[:, 1]
    sdf['score_hgb'] = hgb.predict_proba(X)[:, 1]
    sdf['score_naive'] = -sdf['abs_diff_from_median']
    for name, col, family in [
        ('LGBMRanker (lambdarank)', 'score_ranker', 'listwise'),
        ('Pairwise LogReg (RankSVM)', 'score_pairwise', 'pairwise'),
        ('LogisticRegression', 'score_logreg', 'pointwise'),
        ('RandomForest', 'score_rf', 'pointwise'),
        ('HistGradientBoosting', 'score_hgb', 'pointwise'),
        ('naive (closest-to-median)', 'score_naive', 'naive'),
    ]:
        results.append({'split': split_name, 'model': name, 'family': family, **md.rank_metrics(sdf, col)})

res_df = pd.DataFrame(results)
res_df.to_csv(TAB_DIR / 'phase1_model_comparison.csv', index=False)
display(res_df)
"""))

cells.append(code("""test_scored = test.copy()
test_scored['score_ranker'] = ranker.predict(Xte)
test_scored['score_pairwise'] = pairwise.predict(test_scored)
test_scored['score_logreg'] = logreg.predict_proba(Xte)[:, 1]
test_scored['score_rf'] = rf.predict_proba(rf_imputer.transform(Xte))[:, 1]
test_scored['score_hgb'] = hgb.predict_proba(Xte)[:, 1]
test_scored['score_naive'] = -test_scored['abs_diff_from_median']

test_res = res_df[res_df['split'] == 'test'].set_index('model')
family_color = {'listwise': '#3b6ea5', 'pairwise': '#8e44ad', 'pointwise': '#e67e22', 'naive': '#95a5a6'}
colors = [family_color[f] for f in test_res['family']]

fig, axes = plt.subplots(1, 3, figsize=(15, 5))
for ax, metric in zip(axes, ['hit@1', 'hit@3', 'MRR']):
    order = test_res[metric].sort_values(ascending=True)
    ax.barh(order.index, order.values, color=[family_color[test_res.loc[m, 'family']] for m in order.index])
    ax.set_title(metric, fontsize=12, fontweight='bold')
    ax.set_xlim(0, 1)
    for s in ['top', 'right']:
        ax.spines[s].set_visible(False)
handles = [plt.Rectangle((0,0),1,1, color=c) for c in family_color.values()]
fig.legend(handles, family_color.keys(), loc='lower center', ncol=4, bbox_to_anchor=(0.5, -0.05))
fig.suptitle('Порівняння методів ранжування на TEST (2025) - за сім\\'ями LTR', fontsize=13, fontweight='bold')
fig.tight_layout()
fig.savefig(f'{FIG_DIR}/phase1_04_method_comparison.png', dpi=300, bbox_inches='tight')
plt.show()
"""))

cells.append(code("""fig, ax = plt.subplots(figsize=(10, 5))
for name, col, color in [('LGBMRanker', 'score_ranker', '#3b6ea5'),
                          ('RandomForest', 'score_rf', '#e67e22'),
                          ('naive', 'score_naive', '#95a5a6')]:
    ranks = md.rank_distribution(test_scored, col)
    ax.hist(ranks.clip(upper=10), bins=np.arange(1, 12) - 0.5, alpha=0.5, label=name, color=color, density=True)
ax.set_xlabel('Місце істинного кандидата за score моделі (10+ об\\'єднано)')
ax.set_ylabel('Частка прильотів')
ax.set_title('Де саме помиляється модель: розподіл рангу істинного кандидата (TEST)', fontsize=12, fontweight='bold', loc='left')
ax.set_xticks(range(1, 11))
ax.legend()
for s in ['top', 'right']:
    ax.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig(f'{FIG_DIR}/phase1_05_rank_distribution.png', dpi=300, bbox_inches='tight')
plt.show()
"""))

cells.append(md("""**Висновок з порівняння методів:**

- **`LGBMRanker` (listwise) і `RandomForest` (pointwise) статистично на рівних** на test (hit@1: 0.710 vs 0.710) — обидва суттєво попереду `HistGradientBoosting`, лінійних методів і наївного варіанту.
- **Сім'я методу (pointwise/pairwise/listwise) виявилась МЕНШ важливою, ніж алгоритм всередині сім'ї:** обидва дерево-ансамблі (LGBMRanker, RandomForest) випереджають обидва лінійні методи (LogisticRegression, Pairwise LogReg) з великим відривом — отже, тут вирішальна здатність моделювати **нелінійні взаємодії ознак**, а не сама постановка задачі як ранжування чи класифікації.
- **Pairwise LogReg не покращив над звичайним pointwise LogReg** (0.679 vs 0.693 hit@1) - ймовірно тому, що фічі вже явно кодують відносні всередині групи сигнали (`rank_by_turn_min`, `rank_by_closeness`), тож перевага pairwise-постановки над pointwise применшується.
- Розподіл рангу показує: коли `LGBMRanker` помиляється, істинний кандидат зазвичай усе одно в топ-2-3 (не випадково десь далі) - узгоджується з високим hit@3≈0.88.

Для подальших фаз (Assignment, DES) використовується `LGBMRanker` - найкраща модель, чия постановка (listwise) до того ж методологічно найбільш відповідає задачі."""))

cells.append(md("""## Крок 4b — Діагностика: гістограма похибки тривалості обороту

Обов'язкова вимога ТЗ (розділ "Диагностика. Обязательно построить гистограмму ошибки длительности оборота и сравнить LTR-модель с обычным классификатором..."). Вище (Крок 4) вже порівняно моделі за hit@1/hit@3/MRR і за розподілом рангу — тепер подивимось **у хвилинах**: коли модель обирає НЕВІРНОГО кандидата (топ-1 ≠ справжня пара), наскільки тривалість обороту цього невірного кандидата відрізняється від тривалості справжньої пари. `HistGradientBoosting` тут - найсильніший pointwise-baseline (звичайний класифікатор) із порівняння вище, тож саме з ним найчесніше порівнювати `LGBMRanker` "рівень-до-рівня" (обидва - дерева, різниця лише в постановці задачі: ранжування vs класифікація)."""))

cells.append(code("""def top1_duration_errors(sdf, score_col):
    \"\"\"Топ-1 кандидат по кожній query group за score_col; похибка тривалості
    обороту (топ-1 - справжня пара, хв) - тільки для НЕВІРНИХ топ-1 виборів.\"\"\"
    top1_idx = sdf.groupby('arrival_flight_id')[score_col].idxmax()
    top1 = sdf.loc[top1_idx, ['arrival_flight_id', 'turn_min', 'label']]
    true_turn = sdf.loc[sdf['label'] == 1, ['arrival_flight_id', 'turn_min']].rename(
        columns={'turn_min': 'true_turn_min'})
    merged = top1.merge(true_turn, on='arrival_flight_id', how='inner')
    wrong = merged[merged['label'] == 0].copy()
    wrong['duration_error_min'] = wrong['turn_min'] - wrong['true_turn_min']
    return merged, wrong

all_ranker, wrong_ranker = top1_duration_errors(test_scored, 'score_ranker')
all_hgb, wrong_hgb = top1_duration_errors(test_scored, 'score_hgb')

print(f'LGBMRanker: {len(wrong_ranker)} невірних топ-1 виборів з {len(all_ranker)} прильотів '
      f'({len(wrong_ranker) / len(all_ranker):.1%}), медіана |похибки тривалості| = '
      f'{wrong_ranker[\"duration_error_min\"].abs().median():.0f} хв')
print(f'HistGradientBoosting: {len(wrong_hgb)} невірних топ-1 виборів з {len(all_hgb)} прильотів '
      f'({len(wrong_hgb) / len(all_hgb):.1%}), медіана |похибки тривалості| = '
      f'{wrong_hgb[\"duration_error_min\"].abs().median():.0f} хв')

fig, ax = plt.subplots(figsize=(10, 5))
bins = np.linspace(-300, 300, 61)
ax.hist(wrong_ranker['duration_error_min'].clip(-300, 300), bins=bins, alpha=0.55,
        label=f'LGBMRanker (n={len(wrong_ranker)})', color='#3b6ea5', density=True)
ax.hist(wrong_hgb['duration_error_min'].clip(-300, 300), bins=bins, alpha=0.55,
        label=f'HistGradientBoosting (n={len(wrong_hgb)})', color='#e67e22', density=True)
ax.axvline(0, color='black', linestyle=':', linewidth=1)
ax.set_xlabel('Похибка тривалості обороту, хв (турн-1 кандидат - справжня пара; діапазон обрізано до ±300 хв)')
ax.set_ylabel('Щільність (серед НЕВІРНИХ топ-1 виборів)')
ax.set_title('Гістограма похибки тривалості обороту, коли модель помиляється (TEST 2025)',
             fontsize=12, fontweight='bold', loc='left')
ax.legend()
for s in ['top', 'right']:
    ax.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig(f'{FIG_DIR}/phase1_06_duration_error_hist.png', dpi=300, bbox_inches='tight')
plt.show()
"""))

cells.append(md("""**Висновок:** навіть коли модель помиляється, обраний невірний кандидат зазвичай має тривалість обороту, БЛИЗЬКУ до справжньої (гістограма щільно зосереджена навколо 0, а не рівномірно розкидана по всьому вікну ±30 годин) - для обох моделей форма розподілу схожа. Це кількісно підтверджує припущення, яке пізніше явно використовується у Фазі 3 для пояснення, чому сукупна крива зайнятості стендів лишається точною навіть при індивідуальній точності зв'язків ~70%: модель, коли помиляється, робить це "правдоподібно" (плутає з кандидатом схожої тривалості), а не хаотично."""))

cells.append(code("""imp = pd.Series(ranker.booster_.feature_importance(importance_type='gain'),
                 index=ft.FEATURE_COLUMNS).sort_values(ascending=False)
imp.rename('gain').reset_index().rename(columns={'index': 'feature'}).to_csv(
    TAB_DIR / 'phase1_feature_importance.csv', index=False)

fig, ax = plt.subplots(figsize=(9, 5))
imp.sort_values().plot(kind='barh', ax=ax, color='#3b6ea5')
ax.set_xlabel('Feature importance (gain)')
ax.set_title('LGBMRanker — важливість фіч', fontsize=12, fontweight='bold', loc='left')
for s in ['top', 'right']:
    ax.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig(f'{FIG_DIR}/phase1_02_feature_importance.png', dpi=300, bbox_inches='tight')
plt.show()
"""))

cells.append(md("""**Валідація фіч через importance:** `abs_diff_from_median` і `diff_from_median` домінують (як і мало бути з наївного baseline вище) — модель головно вчиться "наскільки цей кандидат близький до типової тривалості обороту своєї клітинки", уточнюючи це рангом за часом, годиною вильоту і кількістю конкурентів. `log_turn_min` дала **gain=0** (монотонне перетворення `turn_min`, дереву нічого не додає) — свідомо виключена зі списку фіч моделі (лишена в таблиці для прозорості)."""))

cells.append(md("""## Крок 5 — Assignment: від оцінок до 1-до-1 звʼязків

Один і той самий виліт може бути топ-кандидатом для двох різних прильотів — потрібне глобальне узгодження, не лише локальний вибір на приліт.

**Поріг впевненості tau як "dummy"-вузол відмови.** Замість post-hoc фільтра, кожен приліт у постановці задачі присвоєння отримує додаткову опцію "відмовитись від пари" з фіксованою "вартістю" `-tau`. І жадібний, і Угорський алгоритм тоді приймають рішення "краще залишити приліт без пари" за єдиним, узгодженим критерієм."""))

cells.append(code("""val_s = val.copy(); val_s['score'] = ranker.predict(Xva)
test_s = test.copy(); test_s['score'] = ranker.predict(Xte)

curve = asg.calibrate_threshold(val_s)
curve.to_csv(TAB_DIR / 'phase1_threshold_calibration.csv', index=False)

fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(curve['coverage'], curve['precision'], color='#3b6ea5')
ax.set_xlabel('Coverage (частка прильотів із прийнятою парою)')
ax.set_ylabel('Precision (частка прийнятих, де топ-1 - вірний)')
ax.set_title('Крива Precision/Coverage порогу tau (на VAL)', fontsize=12, fontweight='bold', loc='left')
ax.axhline(0.9, color='crimson', linestyle=':', label='Precision = 90%')
ax.legend()
for s in ['top', 'right']:
    ax.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig(f'{FIG_DIR}/phase1_03_threshold_curve.png', dpi=300, bbox_inches='tight')
plt.show()

ok = curve[curve['precision'] >= 0.90]
tau_strict = ok['tau'].min() if len(ok) else curve['tau'].median()
print(f'tau при precision>=90% на VAL: {tau_strict:.3f} -> охоплення близько {ok["coverage"].max():.2f}')
"""))

cells.append(md("""**Важливий методологічний нюанс.** При `tau`, каліброваному на precision≥90%, покриття падає до ~45-50% прильотів — більше половини лишились би "без пари" і потрапили б під грубе правило Фази 2 "займає стенд до кінця доби", що масово спотворило б оцінку зайнятості (типовий оборот — десятки хвилин - кілька годин, а "до кінця доби" може бути в рази довше).

Для **цілей цього проекту** (сукупний попит на стенди та затримки, Фази 2-3) важливіша не впевненість у кожному окремому звʼязку, а точність **агрегованої** кривої зайнятості — а некоректний, але правдоподібний за тривалістю кандидат є набагато кращою оцінкою, ніж "до кінця доби". Тому для симуляції (Фази 2-3) використовується **Угорський алгоритм без порогу** (`tau=-inf`, тобто кожен приліт із хоч одним кандидатом отримує свій найкращий доступний варіант) — а високоточний поріг вище лишається як окремий, обґрунтований орієнтир для випадків, коли потрібна саме операційна впевненість по конкретному рейсу (поза межами MVP цього проекту)."""))

cells.append(code("""import time

true_dep_map = test_s[test_s['label']==1].set_index('arrival_flight_id')['departure_flight_id'].to_dict()
n_arr = test_s['arrival_flight_id'].nunique()

def _eval(a, tdm, n):
    if len(a)==0: return {'n_matched':0,'coverage':0.0,'precision':float('nan')}
    correct = (a['departure_flight_id']==a['arrival_flight_id'].map(tdm)).mean()
    return {'n_matched': len(a), 'coverage': round(len(a)/n,4), 'precision': round(float(correct),4)}

t0=time.time(); greedy_res = asg.greedy_assign(test_s, tau_strict); t_g=time.time()-t0
t0=time.time(); hung_res = asg.hungarian_assign(test_s, tau_strict); t_h=time.time()-t0
t0=time.time(); hung_notau = asg.hungarian_assign(test_s, tau=-1e18); t_h2=time.time()-t0

print(f'Greedy   (tau=90%-precision): {t_g:.2f}s  {_eval(greedy_res, true_dep_map, n_arr)}')
print(f'Hungarian(tau=90%-precision): {t_h:.2f}s  {_eval(hung_res,   true_dep_map, n_arr)}')
print(f'Hungarian(tau=-inf, для DES): {t_h2:.2f}s  {_eval(hung_notau,true_dep_map, n_arr)}')
"""))

cells.append(md("""**Greedy vs Hungarian — чесний висновок:** результати практично ідентичні (однакова кількість призначених пар, різниця у precision в межах шуму). Причина — dummy-поріг уже прибирає більшість неоднозначних випадків до того, як конфлікти між прильотами взагалі стають відчутними, тож глобальна оптимальність Угорського алгоритму тут майже нічого не додає над жадібним підходом. Теоретична перевага Угорського алгоритму (уникнення "невдалих" ранніх рішень жадібного методу) залишається коректною, але на цьому датасеті вона несуттєва. Для фінального пайплайна обрано **Угорський алгоритм** — коректний за побудовою і не повільніший на практиці."""))

cells.append(md("""## Крок 6 — Другий прохід: "безхазяйні" вантажні рейси

Прильоти, для яких LTR взагалі не знайшов жодного кандидата (вихід за межі 30-годинного вікна — типово вантажні рейси з легітимними багатодобовими стоянками, Фаза 0), обробляються окремим простим правилом (`src/linking.second_pass_cargo_link`): жадібно з'єднати найближчі за часом ще не зайняті вантажний приліт і виліт тієї ж групи авіакомпаній і категорії ВС, без обмеження за часом."""))

cells.append(md("""## Крок 7 — Повний inference-пайплайн і фінальний перенавчання

`src/pipeline.predict_links` об'єднує все вище в одну функцію: генерація кандидатів → фічі → скоринг → Угорський розподіл (без порогу) → другий прохід для cargo → рейси, що й досі лишились без пари, позначаються `unmatched`.

Для прогнозу на 2026 модель **перенавчається на всій історії 2023-2025** (train+val+test усі легітимно "минуле" відносно 2026) — окремо від моделі, що оцінювалась вище на чесному test-holdout."""))

cells.append(code("""from scripts.finalize_phase1 import build_production_model

MODELS_DIR = cfg.ROOT / 'models'
MODELS_DIR.mkdir(exist_ok=True)
ranker.booster_.save_model(str(MODELS_DIR / 'ranker_dev.txt'))

prod_ranker, prod_stats = build_production_model(ranker)
prod_ranker.booster_.save_model(str(MODELS_DIR / 'ranker_prod.txt'))
print('Продакшн-модель перенавчена на всій історії 2023-2025.')

test_hist = hist[hist['date_time'] > sp.VAL_END].reset_index(drop=True)
test_links = ppl.predict_links(test_hist, ranker, train_stats)
test_links.to_csv(TAB_DIR / 'phase1_test_links.csv', index=False)
print('\\ntest-2025 (dev-модель):')
print(test_links['source'].value_counts())

fut = dp.load_fut()
fut_links = ppl.predict_links(fut, prod_ranker, prod_stats)
fut_links.to_csv(TAB_DIR / 'phase1_fut_links.csv', index=False)
print('\\nfut-2026 (продакшн-модель):')
print(fut_links['source'].value_counts())
"""))

cells.append(md("""## Крок 7b — "Без ML": ті самі зв'язки, але наївним правилом

Щоб показати різницю, яку дає навчена модель, не лише на рівні метрик
ранжування (Крок 4) чи похибки тривалості (Крок 4b), а й **на рівні кінцевого
продукту** (Фаза 3, прогноз попиту), проганяємо test-2025 через ТОЙ САМИЙ
`src/pipeline.predict_links` (той самий Угорський алгоритм, той самий другий
прохід для cargo, той самий поріг `tau=-inf`) — але замінюємо навчену модель
на "заглушку", яка завжди обирає кандидата з тривалістю, найближчою до
типової для своєї клітинки (`NaiveScorer`, без жодного навчання). Це ізолює
**рівно один** фактор різниці: наявність навченої моделі."""))

cells.append(code("""class NaiveScorer:
    \"\"\"Замінник ranker.predict() без навчання - score = -|відхилення від
    медіани клітинки|, той самий сигнал, що й naive-baseline у Кроці 3-4,
    але тепер прогнаний через ПОВНИЙ inference-пайплайн (не лише один прохід
    по query group).\"\"\"
    def predict(self, X):
        return -X['abs_diff_from_median'].to_numpy()

naive_links_test = ppl.predict_links(test_hist, NaiveScorer(), train_stats)
naive_links_test.to_csv(TAB_DIR / 'phase1_test_links_naive.csv', index=False)
print('Наївні зв\\'язки (без ML), test-2025:')
print(naive_links_test['source'].value_counts())
"""))

cells.append(md("""Результат (`phase1_test_links_naive.csv`) використовується у Фазі 3 для
прямого порівняння "з ML" vs "без ML" на рівні прогнозу зайнятості стендів і
затримок — не лише точності окремого зв'язку."""))

cells.append(md("""## Підсумок Фази 1

- **Query groups:** побудовані коректно (QA підтверджено), розміри груп обмежені (макс. 69 кандидатів) - негативний семплінг не знадобився.
- **Витік даних:** статистики для фіч перераховані train-only; фічі, константні всередині групи, свідомо виключені.
- **Обґрунтування вибору методу:** порівняно 6 методів із 4 сімей LTR-таксономії (listwise `LGBMRanker`, pairwise `RankSVM`-трюк, pointwise `LogisticRegression`/`RandomForest`/`HistGradientBoosting`, наївна евристика) на однакових фічах і спліті. `LGBMRanker` дає hit@1≈0.71/hit@3≈0.88/MRR≈0.81 на test-2025 - статистично на рівні з найкращим pointwise-методом (`RandomForest`), обидва суттєво попереду лінійних методів і наївного варіанту. Вирішальний фактор - здатність моделювати нелінійні взаємодії ознак (дерева vs лінійні методи), а не сама постановка ранжування проти класифікації; `LGBMRanker` обрано як фінальну модель через методологічну відповідність задачі (listwise-оптимізація порядку всередині query group) при тій же точності.
- **Діагностика похибки тривалості (Крок 4b):** коли модель обирає невірного кандидата, його тривалість обороту зазвичай близька до справжньої (а не випадкова в межах вікна ±30 год) - і для `LGBMRanker`, і для `HistGradientBoosting`. Це кількісно пояснює, чому Фаза 3 показує точний сукупний прогноз попиту навіть при індивідуальній точності зв'язків ~70%.
- **Assignment:** Угорський алгоритм ≈ жадібний на цьому датасеті; для DES обрано без порогу впевненості (пріоритет — точність агрегованого попиту, не впевненість по кожному рейсу).
- **Покриття:** 99.5%+ прильотів отримують якийсь звʼязок (LTR + cargo fallback), решта - `unmatched`.

**Обмеження цієї фази:**
1. ~0.01% пар з різними, не спорідненими кодами авіакомпаній (ACMI/wet-lease) структурно не відновлювані через жорсткий фільтр "та сама група".
2. Другий прохід для cargo - проста евристика (найближчий за часом), значно менш точна за LTR (окрема перевірка на цих ~40 рейсах Тесту 2025 показала точність ~26% проти ~70% у LTR) - прийнятно, бо зачіпає <0.25% прильотів.
3. Baseline-класифікатори - методологічні аналоги (ті самі фічі, той самий спліт), не файл реальної групової роботи одногрупників."""))

nb = nbf.v4.new_notebook(cells=cells)
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}

out_path = ROOT / "phase_1_flight_linking.ipynb"
nbf.write(nb, out_path)
print(f"Written {out_path} with {len(cells)} cells")
