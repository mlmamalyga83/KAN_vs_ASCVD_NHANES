import sys, os
sys.path.insert(0, 'C:\\Users\\User\\Yandex.Disk\\Идеи телеметрии\\проект NHANES\\notebooks')
os.chdir('C:\\Users\\User\\Yandex.Disk\\Идеи телеметрии\\проект NHANES')
# Импорт библиотек
import sys, os, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
import joblib

# Подключаем проект
proj = r'C:\Users\User\Yandex.Disk\Идеи телеметрии\проект NHANES'
sys.path.insert(0, os.path.join(proj, 'notebooks'))

# Импорт наших функций
from utils import (
    load_cycle, rename_nhanes_columns, prepare_features,
    compute_prevent_series, compute_egfr_2021,
)
import traceback

warnings.filterwarnings('ignore')
np.random.seed(42)
print('OK: библиотеки загружены')

# Спецификация файлов для загрузки
# Формат: (имя_модуля, [список колонок])
file_specs = [
    ('DEMO', ['RIDAGEYR', 'RIAGENDR', 'RIDRETH3', 'DMDEDUC2', 'INDFMPIR',
              'WTMEC2YR', 'SDMVSTRA', 'SDMVPSU']),
    ('BPX', ['BPXSY1', 'BPXSY2', 'BPXSY3', 'BPXSY4',
             'BPXDI1', 'BPXDI2', 'BPXDI3', 'BPXDI4']),
    ('BMX', ['BMXHT', 'BMXWT', 'BMXBMI', 'BMXWAIST']),
    ('TCHOL', ['LBXTC']),
    ('HDL', ['LBDHDD']),
    ('TRIGLY', ['LBXTR']),
    ('GLU', ['LBXGLU']),
    ('GHB', ['LBXGH']),
    ('BPQ', ['BPQ020', 'BPQ050A']),
    ('SMQ', ['SMQ020']),
    ('DIQ', ['DIQ010']),
    ('MCQ', ['MCQ160B', 'MCQ160C', 'MCQ160D', 'MCQ160E', 'MCQ160F']),
    ('ALQ', ['ALQ111', 'ALQ121']),
    ('BIOPRO', ['LBXSCR']),
]

print('Спецификация загрузки:')
for fname, cols in file_specs:
    print(f'  {fname}: {len(cols)} колонок')

# Загрузка цикла 2017-2018
print('Загрузка NHANES 2017-2018...')
df_2017 = load_cycle('2017', file_specs)
print(f'  2017-2018: {df_2017.shape[0]} записей, {df_2017.shape[1]} колонок')

# Загрузка цикла 2015-2016
print('Загрузка NHANES 2015-2016...')
df_2015 = load_cycle('2015', file_specs)
print(f'  2015-2016: {df_2015.shape[0]} записей, {df_2015.shape[1]} колонок')

# Объединение циклов
df = pd.concat([df_2017, df_2015], ignore_index=True)
print(f'Всего: {df.shape[0]} записей, {df.shape[1]} колонок')
print(f'Колонки: {list(df.columns[:10])}...')
df.head(3)

# Переименование колонок
df = rename_nhanes_columns(df)
# Добавляем креатинин из BIOPRO
if 'LBXSCR' in df.columns:
    df['creatinine'] = df['LBXSCR']
    print(f'  creatinine: пропусков={df["creatinine"].isna().sum()}, '
          f'mean={df["creatinine"].mean():.2f} мг/дл')
print('После rename:')
print(list(df.columns[:15]))

# Вычисление производных признаков
df = prepare_features(df)
print('После prepare_features:')
print(f'  bp_sys: пропусков={df["bp_sys"].isna().sum()}, среднее={df["bp_sys"].mean():.1f}')
print(f'  treated_htn: 1={sum(df["treated_htn"]==1)}, 0={sum(df["treated_htn"]==0)}')
print(f'  race_white_black: White/Other={sum(df["race_white_black"]==0)}, Black={sum(df["race_white_black"]==1)}')

# Вычисление eGFR (CKD-EPI 2021, race-free)
if 'creatinine' in df.columns:
    df['egfr'] = compute_egfr_2021(
        df['creatinine'].values,
        df['age'].values,
        df['gender'].values == 1  # is_male
    )
    print(f'  eGFR: пропусков={df["egfr"].isna().sum()}, mean={df["egfr"].mean():.1f}')
else:
    print('  WARNING: creatinine not found, eGFR not computed')

# Создание целевой переменной CVD
# CVD = ИСТИНА если хотя бы один из 5 диагнозов
cvd_cols = ['chf', 'chd', 'angina', 'heart_attack', 'stroke']
existing_cvd = [c for c in cvd_cols if c in df.columns]
df['cvd'] = (df[existing_cvd] == 1).any(axis=1).astype(int)

print(f'CVD prevalence: 0={sum(df["cvd"]==0)}, 1={sum(df["cvd"]==1)} ({sum(df["cvd"]==1)/len(df)*100:.1f}%)')
print(f'Общий размер: {len(df)} записей')

# Сохраняем сырые merged данные
df.to_csv(os.path.join(proj, 'data', 'NHANES_raw_merged.csv'), index=False)
print(f'OK: NHANES_raw_merged.csv сохранён ({df.shape[0]} записей)')

print(f'До фильтрации: {len(df)} записей')
print(f'  age < 40: {sum(df["age"] < 40)}')
print(f'  age > 79: {sum(df["age"] > 79)}')

df = df[(df['age'] >= 40) & (df['age'] <= 79)].copy()

print(f'После фильтрации: {len(df)} записей')
print(f'Возраст: min={df["age"].min():.0f}, max={df["age"].max():.0f}, mean={df["age"].mean():.1f}')

# Распределение возраста
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
ax[0].hist(df['age'], bins=40, edgecolor='black', alpha=0.7)
ax[0].set_xlabel('Возраст (лет)'); ax[0].set_ylabel('Количество')
ax[0].set_title('Распределение возраста')
ax[1].hist(df['age'][df['cvd']==1], bins=40, alpha=0.5, label='CVD', color='red')
ax[1].hist(df['age'][df['cvd']==0], bins=40, alpha=0.5, label='No CVD', color='blue')
ax[1].set_xlabel('Возраст (лет)'); ax[1].set_ylabel('Количество')
ax[1].set_title('Возраст по группам CVD'); ax[1].legend()
plt.tight_layout(); plt.show()

# Вычисление PREVENT для всех пациентов
print('Вычисление PREVENT Risk Score...')
df['prevent_risk'] = compute_prevent_series(df)
print('PREVENT вычислен для всех пациентов')
print(df['prevent_risk'].describe())

# Распределение PREVENT риска
fig, ax = plt.subplots(figsize=(10, 4))
ax.hist(df['prevent_risk'], bins=50, edgecolor='black', alpha=0.7)
ax.axvline(0.075, color='orange', linestyle='--', label='Порог 7.5%')
ax.axvline(0.20, color='red', linestyle='--', label='Порог 20%')
ax.set_xlabel('10-летний PREVENT Total CVD риск'); ax.set_ylabel('Количество')
ax.set_title('Распределение PREVENT Risk Score'); ax.legend()
plt.show()

low = sum(df['prevent_risk'] < 0.075)
border = sum((df['prevent_risk'] >= 0.075) & (df['prevent_risk'] < 0.20))
high = sum(df['prevent_risk'] >= 0.20)
print(f'Низкий риск (<7.5%): {low} ({low/len(df)*100:.1f}%)')
print(f'Пограничный (7.5-20%): {border} ({border/len(df)*100:.1f}%)')
print(f'Высокий риск (>20%): {high} ({high/len(df)*100:.1f}%)')

# Сохраняем с PREVENT
df.to_csv(os.path.join(proj, 'data', 'NHANES_with_PREVENT.csv'), index=False)
print(f'OK: NHANES_with_PREVENT.csv сохранён ({df.shape[0]} записей)')

# Определяем признаки для ML-моделей
predictors = [
    'age', 'gender', 'race_white_black', 'poverty_ratio', 'education',
    'bp_sys', 'height_cm', 'weight_kg', 'bmi', 'waist_cm',
    'chol_total', 'chol_hdl', 'triglycerides', 'glucose', 'hba1c',
    'smoking_100', 'diabetes',
    'alcohol_ever', 'alcohol_days_per_month'
]

# Только существующие колонки
predictors = [c for c in predictors if c in df.columns]
print(f'Признаки для ML ({len(predictors)}): {predictors}')

X = df[predictors].copy()
y = df['cvd'].copy()
prevent = df['prevent_risk'].copy()

# Пропуски в признаках
missing = X.isna().sum()
missing = missing[missing > 0].sort_values(ascending=False)
if len(missing) > 0:
    print('Пропуски в признаках:')
    for col, n in missing.items():
        print(f'  {col:30s}: {n:4d} ({n/len(X)*100:4.1f}%)')
else:
    print('Пропусков в признаках нет')

# Stratified split
X_train, X_test, y_train, y_test, prevent_train, prevent_test = train_test_split(
    X, y, prevent, test_size=0.2, stratify=y, random_state=42
)

print(f'Train: {X_train.shape[0]} записей, CVD={y_train.mean()*100:.1f}%')
print(f'Test:  {X_test.shape[0]} записей, CVD={y_test.mean()*100:.1f}%')
print(f'PREVENT train: mean={prevent_train.mean()*100:.1f}%')
print(f'PREVENT test:  mean={prevent_test.mean()*100:.1f}%')

# Feature engineering на TRAIN
X_train['age_sq'] = X_train['age'] ** 2
X_train['bmi_sq'] = X_train['bmi'] ** 2
X_train['age_bp'] = X_train['age'] * X_train['bp_sys']
X_train['chol_hdl_ratio'] = X_train['chol_total'] / (X_train['chol_hdl'] + 1e-10)

# То же на TEST (чтобы колонки совпадали)
X_test['age_sq'] = X_test['age'] ** 2
X_test['bmi_sq'] = X_test['bmi'] ** 2
X_test['age_bp'] = X_test['age'] * X_test['bp_sys']
X_test['chol_hdl_ratio'] = X_test['chol_total'] / (X_test['chol_hdl'] + 1e-10)

print(f'Добавлено 4 признака. Всего: {X_train.shape[1]}')

# Определяем числовые колонки
num_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()

# Median imputation
imputer = SimpleImputer(strategy='median')
imputer.fit(X_train[num_cols])

X_train[num_cols] = imputer.transform(X_train[num_cols])
X_test[num_cols] = imputer.transform(X_test[num_cols])

# Проверка
train_missing = X_train.isna().sum().sum()
test_missing = X_test.isna().sum().sum()
print(f'Пропуски после импутации: Train={train_missing}, Test={test_missing}')
assert train_missing == 0, f'Train still has {train_missing} missing values'

scaler = StandardScaler()
scaler.fit(X_train[num_cols])

X_train_scaled = pd.DataFrame(
    scaler.transform(X_train[num_cols]),
    columns=num_cols, index=X_train.index
)
X_test_scaled = pd.DataFrame(
    scaler.transform(X_test[num_cols]),
    columns=num_cols, index=X_test.index
)

print(f'Train scaled: mean~{X_train_scaled.values.mean():.4f}, std~{X_train_scaled.values.std():.2f}')
print(f'Test scaled:  mean~{X_test_scaled.values.mean():.4f}, std~{X_test_scaled.values.std():.2f}')

# Сохраняем все предобработанные данные
joblib.dump({
    'X_train': X_train, 'X_test': X_test,
    'X_train_scaled': X_train_scaled, 'X_test_scaled': X_test_scaled,
    'y_train': y_train, 'y_test': y_test,
    'prevent_train': prevent_train, 'prevent_test': prevent_test,
    'scaler': scaler, 'imputer': imputer,
    'predictors': predictors, 'num_cols': num_cols
}, os.path.join(proj, 'data', 'preprocessed_data.pkl'))
print('OK: preprocessed_data.pkl сохранён')

# Сохраняем CSV для просмотра
X_train_scaled.to_csv(os.path.join(proj, 'data', 'NHANES_clean_train.csv'), index=False)
X_test_scaled.to_csv(os.path.join(proj, 'data', 'NHANES_clean_test.csv'), index=False)
print('OK: NHANES_clean_train.csv и NHANES_clean_test.csv сохранены')