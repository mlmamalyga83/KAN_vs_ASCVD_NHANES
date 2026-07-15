# KAN vs ASCVD Risk Score на NHANES

**Краткое описание:** Сравнительное исследование Kolmogorov-Arnold Networks (KAN)
и ASCVD Risk Score (AHA/ACC 2013) для предикции сердечно-сосудистых заболеваний
на данных NHANES (CDC, США).

**Автор:** Врач-кардиолог

**Статус:** Подготовка данных

**Целевой журнал:** Computers in Biology and Medicine (Elsevier, IF ~6.7) или
JMIR Medical Informatics (IF ~5.5)

## Структура проекта

```
├── TZ_KAN_vs_ASCVD.md          # Техническое задание (v2.1)
├── README.md                    # Этот файл
├── .gitignore
├── data/                        # Данные NHANES
├── notebooks/                   # Jupyter Notebooks (.ipynb)
├── models/                      # Сохранённые модели
├── results/                     # Результаты (таблицы + графики)
└── paper/                       # Черновик статьи
```

## Этапы выполнения

1. **День 1:** Предобработка NHANES (8 ч)
2. **День 2:** Baseline модели (LogReg + XGBoost) (6 ч)
3. **День 3:** MLP (6 ч)
4. **День 4:** KAN + phi(x) + H-статистика (6 ч)
5. **День 5:** Статистика (DeLong + IDI + NRI + DCA + Symbolic) (6 ч)
6. **День 6:** Визуализация (6 ч)
7. **День 7:** Документация (8 ч)
8. **День 8:** Буфер (4 ч)

## Установка

```bash
pip install -r requirements.txt
```

## Требования

- Python ≥ 3.11
- PyTorch ≥ 2.0
- scikit-learn ≥ 1.2
- xgboost ≥ 1.7
- pandas ≥ 1.5
- numpy ≥ 1.24
- matplotlib ≥ 3.7
- seaborn ≥ 0.12
- scipy ≥ 1.10
