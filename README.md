# KAN vs ASCVD Risk Score на NHANES

Сравнение Kolmogorov-Arnold Networks (KAN) и клинического стандарта ASCVD
для предикции сердечно-сосудистых заболеваний на данных NHANES (CDC, США).

## Результаты

| Модель | AUC | Brier | AUPRC |
|:-------|:---:|:-----:|:-----:|
| Logistic Regression | 0.779 | 0.110 | 0.343 |
| XGBoost | 0.779 | 0.186 | 0.356 |
| **KAN (Kolmogorov-Arnold Network)** | **0.772** | **0.110** | **0.361** |
| MLP | 0.764 | 0.190 | 0.348 |
| ASCVD Risk Score | 0.764 | 0.111 | 0.344 |

**Вывод:** KAN статистически неотличим от LogReg (p=0.507), имеет лучшую калибровку и лучший AUPRC.

## Структура проекта

```
├── TZ_KAN_vs_ASCVD.md        # Техническое задание (v2.3)
├── README.md                  # Этот файл
├── .gitignore
├── data/                      # Данные NHANES + предсказания
│   ├── NHANES_cardio.csv
│   ├── NHANES_with_ASCVD.csv
│   ├── NHANES_clean_train.csv / NHANES_clean_test.csv
│   ├── preprocessed_data.pkl
│   └── pred_*.npy (7 файлов предсказаний)
├── notebooks/                 # Jupyter Notebooks + код
│   ├── 01_Preprocessing.ipynb
│   ├── 02_Baselines.ipynb
│   ├── 03_MLP.ipynb
│   ├── 04_KAN.ipynb
│   ├── 05_Analysis.ipynb
│   ├── 06_Visualization.ipynb
│   ├── utils.py (6 функций)
│   ├── kan_model.py (KAN реализация)
│   └── mlp_model.py (MLP реализация)
├── models/                    # Сохранённые модели
│   ├── logreg.pkl, xgboost.pkl, mlp.pth
│   ├── kan.pth, kan_improved.pth, kan_ensemble.pkl
│   └── kan_best.pth, kan_improved_full.pkl
├── results/
│   ├── tables/                # CSV-таблицы метрик
│   │   ├── table_baselines.csv, table_mlp.csv, table_final.csv
│   │   ├── table_delong.csv, table_idi_nri.csv, table_subgroup.csv
│   │   └── dca_data.csv
│   └── figures/               # 10 PNG-графиков (300 DPI)
│       ├── figure_roc.png, figure_calibration.png
│       ├── figure_phi.png, figure_pruning.png
│       ├── figure_hstat.png, figure_dca.png
│       ├── figure_forest.png, figure_cm.png
│       └── figure_boxplot.png, figure_auc_comparison.png
└── paper/
    └── draft.md               # Черновик статьи (~3500 слов)
```

## Установка

```bash
pip install numpy pandas scikit-learn xgboost torch matplotlib seaborn scipy joblib
```

## Требования

- Python >= 3.11
- PyTorch >= 2.0
- scikit-learn >= 1.2
- xgboost >= 1.7

