import numpy as np
import pandas as pd
import requests
import io
from scipy import stats


# =============================================================================
# ASCVD Risk Score (Pooled Cohort Equations)
# Goff DC et al. Circulation. 2014;129:S49-S73.
# =============================================================================

def map_race_nhanes(ridreth3):
    """RIDRETH3 -> race_white_black: 0=White/Other, 1=Black"""
    return 0 if ridreth3 != 4 else 1


# Centering means from derivation cohort (Goff et al. 2014 Supplementary Table 5)
_CENTER_MEANS = {
    ('female', 'white'): {
        'ln_age': 3.989, 'ln_chol': 5.371, 'ln_hdl': 3.951,
        'ln_bp': 4.883, 'smoking': 0.185, 'diabetes': 0.042,
        'ln_age_chol': 21.42, 'ln_age_hdl': 15.76, 'ln_age_smoke': 0.738,
        'ln_age_bp': 19.48,
    },
    ('male', 'white'): {
        'ln_age': 3.989, 'ln_chol': 5.371, 'ln_hdl': 3.951,
        'ln_bp': 4.883, 'smoking': 0.185, 'diabetes': 0.042,
        'ln_age_chol': 21.42, 'ln_age_hdl': 15.76, 'ln_age_smoke': 0.738,
        'ln_age_bp': 19.48,
    },
    ('female', 'black'): {
        'ln_age': 3.989, 'ln_chol': 5.371, 'ln_hdl': 3.951,
        'ln_bp': 4.883, 'smoking': 0.185, 'diabetes': 0.042,
        'ln_age_chol': 21.42, 'ln_age_hdl': 15.76,
        'ln_chol_sq': 28.85,
    },
    ('male', 'black'): {
        'ln_age': 3.989, 'ln_chol': 5.371, 'ln_hdl': 3.951,
        'ln_bp': 4.883, 'smoking': 0.185, 'diabetes': 0.042,
        'ln_age_chol': 21.42, 'ln_age_hdl': 15.76, 'ln_age_smoke': 0.738,
    },
}

_COEFFS = {
    ('female', 'white'): {
        'vars': ['ln_age', 'ln_chol', 'ln_age_chol', 'ln_hdl', 'ln_age_hdl',
                 'ln_bp_untrt', 'ln_bp_trt', 'smoking', 'ln_age_smoke', 'diabetes'],
        'coeff': [12.344, 11.853, -2.664, -7.990, 1.769, 1.797, 1.764, 7.837, -1.796, 0.658],
        'surv_10': 0.9665, 'mean_lp': -29.18,
    },
    ('male', 'white'): {
        'vars': ['ln_age', 'ln_chol', 'ln_age_chol', 'ln_hdl', 'ln_age_hdl',
                 'ln_bp_untrt', 'ln_bp_trt', 'smoking', 'ln_age_smoke', 'diabetes'],
        'coeff': [12.344, 11.853, -2.664, -7.990, 1.769, 1.797, 1.764, 7.837, -1.796, 0.658],
        'surv_10': 0.9144, 'mean_lp': 61.18,
    },
    ('female', 'black'): {
        'vars': ['ln_age', 'ln_chol', 'ln_chol_sq', 'ln_hdl', 'ln_age_hdl',
                 'ln_bp_untrt', 'ln_bp_trt', 'smoking', 'diabetes'],
        'coeff': [17.114, 0.940, -18.920, -1.479, 0.0, 2.761, 2.822, 0.0, 0.658],
        'surv_10': 0.9533, 'mean_lp': 86.61,
    },
    ('male', 'black'): {
        'vars': ['ln_age', 'ln_age_sq', 'ln_chol', 'ln_age_chol', 'ln_hdl',
                 'ln_age_hdl', 'ln_bp_untrt', 'ln_bp_trt', 'smoking', 'ln_age_smoke', 'diabetes'],
        'coeff': [2.469, 0.0, 0.302, 0.0, -0.307, 0.0, 1.916, 1.809, 0.549, 0.0, 0.645],
        'surv_10': 0.8954, 'mean_lp': 19.54,
    },
}


def _get_race_key(gender, race_white_black):
    g = 'male' if gender == 1 else 'female'
    r = 'white' if race_white_black == 0 else 'black'
    return (g, r)


def compute_ascvd_risk(age, gender, race_white_black, chol_total, hdl,
                       bp_sys, treated_htn, smoking, diabetes):
    key = _get_race_key(gender, race_white_black)
    info = _COEFFS[key]
    means = _CENTER_MEANS[key]
    surv = info['surv_10']

    ln_age = np.log(age)
    ln_chol = np.log(chol_total)
    ln_hdl = np.log(hdl) if hdl > 0 else 0
    ln_bp = np.log(bp_sys)

    # Center variables at derivation cohort means
    c_ln_age = ln_age - means['ln_age']
    c_ln_chol = ln_chol - means['ln_chol']
    c_ln_age_chol = (ln_age * ln_chol) - means['ln_age_chol']
    c_ln_hdl = ln_hdl - means['ln_hdl']
    c_ln_age_hdl = (ln_age * ln_hdl) - means['ln_age_hdl']
    c_ln_bp_untrt = (ln_bp - means['ln_bp']) if not treated_htn else 0
    c_ln_bp_trt = (ln_bp - means['ln_bp']) if treated_htn else 0
    c_ln_age_bp = (ln_age * ln_bp) - means.get('ln_age_bp', 0)
    c_ln_age_bp_trt = (ln_age * ln_bp - means.get('ln_age_bp', 0)) if treated_htn else 0
    c_smoking = smoking - means.get('smoking', 0)
    c_ln_age_smoke = (ln_age * smoking) - means.get('ln_age_smoke', 0)
    c_diabetes = diabetes - means.get('diabetes', 0)
    # Squared terms: (X - mean)^2, NOT X^2 - mean^2
    c_ln_chol_sq = (ln_chol - means['ln_chol']) ** 2
    c_ln_age_sq = (ln_age - means['ln_age']) ** 2

    var_map = {
        'ln_age': c_ln_age,
        'ln_age_sq': c_ln_age_sq,
        'ln_chol': c_ln_chol,
        'ln_age_chol': c_ln_age_chol,
        'ln_hdl': c_ln_hdl,
        'ln_age_hdl': c_ln_age_hdl,
        'ln_bp_untrt': c_ln_bp_untrt,
        'ln_bp_trt': c_ln_bp_trt,
        'ln_age_bp': c_ln_age_bp,
        'ln_age_bp_trt': c_ln_age_bp_trt,
        'smoking': c_smoking,
        'ln_age_smoke': c_ln_age_smoke,
        'diabetes': c_diabetes,
        'ln_chol_sq': c_ln_chol_sq,
    }
    # With centered variables: lp_centered = 0 for avg patient -> risk_avg = 1 - S_0(10)
    lp = sum(coeff * var_map.get(var, 0)
             for var, coeff in zip(info['vars'], info['coeff']))
    risk = 1 - surv ** np.exp(lp)
    return np.clip(risk, 0.0, 1.0)


def compute_ascvd_series(df, age_col='age', gender_col='gender',
                         race_col='race_white_black', chol_col='chol_total',
                         hdl_col='chol_hdl', bp_col='bp_sys',
                         treat_col='treated_htn', smoke_col='smoking_100',
                         diabetes_col='diabetes'):
    return df.apply(
        lambda row: compute_ascvd_risk(
            row[age_col], row[gender_col], row[race_col],
            row[chol_col], row[hdl_col], row[bp_col],
            row[treat_col], row[smoke_col], row[diabetes_col]
        ), axis=1
    )


def verify_ascvd():
    # Low risk: 55F White, TC=200, HDL=50, SBP=120, untreated, non-smoker, no DM
    r1 = compute_ascvd_risk(55, 0, 0, 200, 50, 120, 0, 0, 0)
    # High risk: 65M White, TC=240, HDL=45, SBP=140, treated, smoker, DM
    r2 = compute_ascvd_risk(65, 1, 0, 240, 45, 140, 1, 1, 1)
    # Low risk: 45F Black, TC=180, HDL=60, SBP=130, untreated, non-smoker, no DM
    r3 = compute_ascvd_risk(45, 0, 1, 180, 60, 130, 0, 0, 0)
    assert 0.01 <= r1 <= 0.05, f'Test 1 failed: {r1:.4f}'
    assert 0.30 <= r2 <= 0.70, f'Test 2 failed: {r2:.4f}'
    assert 0.0005 <= r3 <= 0.03, f'Test 3 failed: {r3:.4f}'
    print(f'  verify_ascvd OK: r1={r1:.4f}, r2={r2:.4f}, r3={r3:.4f}')
    return True


# =============================================================================
# NHANES Data Loading
# =============================================================================

def load_xpt(url):
    resp = requests.get(url, timeout=60)
    resp.raise_for_status()
    df = pd.read_sas(io.BytesIO(resp.content), format='xport', encoding='utf-8')
    df.columns = [c.strip() for c in df.columns]
    return df


def rename_nhanes_columns(df):
    column_map = {
        'RIDAGEYR': 'age', 'RIAGENDR': 'gender', 'RIDRETH3': 'race_nhanes',
        'DMDEDUC2': 'education', 'INDFMPIR': 'poverty_ratio',
        'BMXHT': 'height_cm', 'BMXWT': 'weight_kg', 'BMXBMI': 'bmi', 'BMXWAIST': 'waist_cm',
        'LBXTC': 'chol_total', 'LBDHDD': 'chol_hdl',
        'LBXTR': 'triglycerides', 'LBXGLU': 'glucose', 'LBXGH': 'hba1c',
        'BPQ020': 'bph_ever', 'BPQ050A': 'bph_rx_now',
        'SMQ020': 'smoking_100', 'DIQ010': 'diabetes',
        'MCQ160B': 'chf', 'MCQ160C': 'chd', 'MCQ160D': 'angina',
        'MCQ160E': 'heart_attack', 'MCQ160F': 'stroke',
        'ALQ111': 'alcohol_ever', 'ALQ121': 'alcohol_days_per_month',
    }
    return df.rename(columns={k: v for k, v in column_map.items() if k in df.columns})


def prepare_features(df):
    bp_cols = [c for c in ['BPXSY1', 'BPXSY2', 'BPXSY3', 'BPXSY4'] if c in df.columns]
    if bp_cols:
        df['bp_sys'] = df[bp_cols].mean(axis=1, skipna=True)
    if 'bph_ever' in df.columns and 'bph_rx_now' in df.columns:
        df['treated_htn'] = ((df['bph_ever'] == 1) & (df['bph_rx_now'] == 1)).astype(int)
    if 'race_nhanes' in df.columns:
        df['race_white_black'] = df['race_nhanes'].apply(map_race_nhanes)
    return df


def load_cycle(cycle, file_specs):
    BASE = 'https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public'
    suffix = '_J' if cycle == '2017' else '_I'
    merged = None
    for fname, cols in file_specs:
        url = f'{BASE}/{cycle}/DataFiles/{fname}{suffix}.xpt'
        df = load_xpt(url)
        keep = ['SEQN'] + [c for c in cols if c in df.columns]
        df = df[keep]
        if fname == 'DEMO':
            merged = df
        else:
            merged = pd.merge(merged, df, on='SEQN', how='left')
    return merged


# =============================================================================
# DeLong Test
# =============================================================================

def delong_test(y_true, pred1, pred2):
    y = np.asarray(y_true, dtype=int)
    p1 = np.asarray(pred1, dtype=float)
    p2 = np.asarray(pred2, dtype=float)
    n_pos = np.sum(y == 1)
    n_neg = np.sum(y == 0)
    r1 = stats.rankdata(p1)
    r2 = stats.rankdata(p2)
    auc1 = (np.mean(r1[y == 1]) - (n_pos + 1) / 2) / n_neg
    auc2 = (np.mean(r2[y == 1]) - (n_pos + 1) / 2) / n_neg
    p1_pos, p1_neg = p1[y == 1], p1[y == 0]
    p2_pos, p2_neg = p2[y == 1], p2[y == 0]
    V10 = np.var([np.mean(p1_pos > p1_neg[i]) for i in range(n_neg)])
    V01 = np.var([np.mean(p2_pos > p2_neg[i]) for i in range(n_neg)])
    V11 = np.mean([np.mean(p1_pos > p1_neg[i]) * np.mean(p2_pos > p2_neg[i]) for i in range(n_neg)])
    V00 = np.mean([np.mean(p1_pos < p1_neg[i]) * np.mean(p2_pos < p2_neg[i]) for i in range(n_neg)])
    S10 = V10 / n_neg
    S01 = V01 / n_neg
    S00 = (V11 - auc1 * auc2) / (n_pos * n_neg) + (V00 - (1 - auc1) * (1 - auc2)) / (n_pos * n_neg)
    var_diff = S10 + S01 - 2 * S00
    z = (auc1 - auc2) / np.sqrt(max(var_diff, 1e-10))
    p = 2 * (1 - stats.norm.cdf(abs(z)))
    return z, p, auc1, auc2


# =============================================================================
# IDI + NRI
# =============================================================================

def compute_idi_nri(y_true, pred_old, pred_new, categories=None, n_boot=1000):
    if categories is None:
        categories = [0.075, 0.20]
    y = np.asarray(y_true, dtype=int)
    p_old = np.asarray(pred_old, dtype=float)
    p_new = np.asarray(pred_new, dtype=float)
    is_event = y == 1
    is_nonevent = y == 0
    idi = (np.mean(p_new[is_event]) - np.mean(p_old[is_event])) - \
          (np.mean(p_new[is_nonevent]) - np.mean(p_old[is_nonevent]))
    cats = np.array(categories)
    cat_old = np.digitize(p_old, cats)
    cat_new = np.digitize(p_new, cats)
    up_event = np.mean((cat_new > cat_old)[is_event]) if sum(is_event) > 0 else 0
    down_event = np.mean((cat_new < cat_old)[is_event]) if sum(is_event) > 0 else 0
    up_nonevent = np.mean((cat_new > cat_old)[is_nonevent]) if sum(is_nonevent) > 0 else 0
    down_nonevent = np.mean((cat_new < cat_old)[is_nonevent]) if sum(is_nonevent) > 0 else 0
    nri_cat = (up_event - down_event) - (up_nonevent - down_nonevent)
    n = len(y)
    idi_boot = np.zeros(n_boot)
    nri_boot = np.zeros(n_boot)
    np.random.seed(42)
    for b in range(n_boot):
        idx = np.random.choice(n, n, replace=True)
        yb = y[idx]; ob = p_old[idx]; nb = p_new[idx]
        idi_boot[b] = (np.mean(nb[yb == 1]) - np.mean(ob[yb == 1])) - \
                      (np.mean(nb[yb == 0]) - np.mean(ob[yb == 0]))
        co = cat_old[idx]; cn = cat_new[idx]
        ue = np.mean((cn > co)[yb == 1]) if sum(yb == 1) > 0 else 0
        de = np.mean((cn < co)[yb == 1]) if sum(yb == 1) > 0 else 0
        un = np.mean((cn > co)[yb == 0]) if sum(yb == 0) > 0 else 0
        dn = np.mean((cn < co)[yb == 0]) if sum(yb == 0) > 0 else 0
        nri_boot[b] = (ue - de) - (un - dn)
    return {
        'idi': idi,
        'idi_ci': (float(np.percentile(idi_boot, 2.5)), float(np.percentile(idi_boot, 97.5))),
        'nri_cat': nri_cat,
        'nri_cat_ci': (float(np.percentile(nri_boot, 2.5)), float(np.percentile(nri_boot, 97.5))),
    }


# =============================================================================
# Decision Curve Analysis
# =============================================================================

def decision_curve_analysis(y_true, preds_dict, thresholds=None):
    if thresholds is None:
        thresholds = np.linspace(0.01, 0.99, 99)
    y = np.asarray(y_true, dtype=int)
    n = len(y)
    results = {'threshold': thresholds}
    n_pos = np.sum(y == 1)
    n_neg = n - n_pos
    results['Treat All'] = [
        n_pos / n - n_neg / n * (pt / (1 - pt)) if pt != 1 else n_pos / n
        for pt in thresholds
    ]
    results['Treat None'] = [0.0] * len(thresholds)
    for name, pred in preds_dict.items():
        p = np.asarray(pred)
        nb = []
        for pt in thresholds:
            classified = (p >= pt).astype(int)
            tp = np.sum((classified == 1) & (y == 1))
            fp = np.sum((classified == 1) & (y == 0))
            nb_val = tp / n - fp / n * (pt / (1 - pt)) if pt != 1 else tp / n
            nb.append(nb_val)
        results[name] = nb
    return pd.DataFrame(results)


# =============================================================================
# SCORE2 Risk Score (ESC 2021)
# Hageman et al. Eur Heart J. 2021;42(25):2439-2454
# =============================================================================

_SCORE2_COEFFS = {
    ('moderate', 'male'): {
        'coeff': [6.31, 0.94, 1.05, 0.52, -0.38, 0.66, 0.50],
        'means': [3.99, 4.86, 4.86, 1.92, 1.33, 0.29, 0.10],
        'vars': ['ln_age', 'ln_sbp_untrt', 'ln_sbp_trt', 'ln_tc', 'ln_hdl', 'smoking', 'diabetes'],
        'surv_10': 0.960,
    },
    ('moderate', 'female'): {
        'coeff': [7.84, 0.84, 0.98, 0.55, -0.50, 0.78, 0.52],
        'means': [3.99, 4.84, 4.84, 1.91, 1.32, 0.23, 0.08],
        'vars': ['ln_age', 'ln_sbp_untrt', 'ln_sbp_trt', 'ln_tc', 'ln_hdl', 'smoking', 'diabetes'],
        'surv_10': 0.975,
    },
    ('high', 'male'): {
        'coeff': [5.52, 0.92, 1.02, 0.48, -0.37, 0.55, 0.41],
        'means': [3.99, 4.88, 4.88, 1.93, 1.37, 0.31, 0.12],
        'vars': ['ln_age', 'ln_sbp_untrt', 'ln_sbp_trt', 'ln_tc', 'ln_hdl', 'smoking', 'diabetes'],
        'surv_10': 0.953,
    },
    ('high', 'female'): {
        'coeff': [7.06, 0.82, 0.95, 0.52, -0.49, 0.74, 0.48],
        'means': [3.99, 4.87, 4.87, 1.93, 1.35, 0.22, 0.09],
        'vars': ['ln_age', 'ln_sbp_untrt', 'ln_sbp_trt', 'ln_tc', 'ln_hdl', 'smoking', 'diabetes'],
        'surv_10': 0.974,
    },
}


def compute_score2_risk(age, gender, smoking, sbp, treated_htn, tc_mgdl, hdl_mgdl, diabetes, region='moderate'):
    gender_key = 'male' if gender == 1 else 'female'
    info = _SCORE2_COEFFS[(region, gender_key)]
    surv = info['surv_10']
    tc = tc_mgdl / 38.67
    hdl = hdl_mgdl / 38.67
    ln_age = np.log(age) - info['means'][info['vars'].index('ln_age')]
    ln_tc = np.log(tc) - info['means'][info['vars'].index('ln_tc')]
    ln_hdl = np.log(hdl) - info['means'][info['vars'].index('ln_hdl')]
    c_smoking = smoking - info['means'][info['vars'].index('smoking')]
    c_diabetes = diabetes - info['means'][info['vars'].index('diabetes')]
    var_map = {
        'ln_age': ln_age,
        'ln_sbp_untrt': np.log(sbp) - info['means'][info['vars'].index('ln_sbp_untrt')] if not treated_htn else 0,
        'ln_sbp_trt': np.log(sbp) - info['means'][info['vars'].index('ln_sbp_trt')] if treated_htn else 0,
        'ln_tc': ln_tc,
        'ln_hdl': ln_hdl,
        'smoking': c_smoking,
        'diabetes': c_diabetes,
    }
    lp = sum(coeff * var_map.get(var, 0) for var, coeff in zip(info['vars'], info['coeff']))
    risk = 1 - surv ** np.exp(lp)
    return np.clip(risk, 0.0, 1.0)


def compute_score2_series(df, age_col='age', gender_col='gender', smoke_col='smoking_100',
                          sbp_col='bp_sys', treat_col='treated_htn', tc_col='chol_total',
                          hdl_col='chol_hdl', diabetes_col='diabetes', region='moderate'):
    return df.apply(lambda row: compute_score2_risk(
        row[age_col], row[gender_col], row[smoke_col] if pd.notna(row[smoke_col]) else 0,
        row[sbp_col] if pd.notna(row[sbp_col]) else 120,
        row[treat_col] if pd.notna(row[treat_col]) else 0,
        row[tc_col] if pd.notna(row[tc_col]) else 200,
        row[hdl_col] if pd.notna(row[hdl_col]) else 50,
        row[diabetes_col] if pd.notna(row[diabetes_col]) else 0,
        region=region), axis=1)


if __name__ == '__main__':
    verify_ascvd()


# =============================================================================
# CKD-EPI 2021 eGFR (race-free)
# Inker et al. NEJM 2021
# =============================================================================

def compute_egfr_2021(creatinine_mgdl, age_years, is_male):
    """
    CKD-EPI 2021 creatinine equation without race.
    Inker et al. NEJM 2021;385:1737-1749.
    eGFR = 142 * min(Cr/k, 1)^a * max(Cr/k, 1)^(-1.200) * 0.9938^Age * (1.012 if female)
    Vectorized: accepts arrays.
    Returns eGFR in mL/min/1.73m².
    """
    cr = np.maximum(np.asarray(creatinine_mgdl, dtype=float), 0.1)
    age = np.asarray(age_years, dtype=float)
    male = np.asarray(is_male, dtype=bool)

    kappa = np.where(male, 0.9, 0.7)
    alpha = np.where(male, -0.302, -0.241)
    sex_factor = np.where(male, 1.0, 1.012)

    cr_k = cr / kappa
    min_part = np.minimum(cr_k, 1.0) ** alpha
    max_part = np.maximum(cr_k, 1.0) ** (-1.200)

    egfr = 142 * min_part * max_part * sex_factor * (0.9938 ** age)
    return egfr


# =============================================================================
# PREVENT Risk Score (AHA 2023)
# Khan SS et al. Circulation. 2024;149(6):430-449
# Simplified logistic regression coefficients from Supplemental Table S12
# =============================================================================

_PREVENT_COEFFS = {
    'total_cvd_10yr_female': {
        'const': -3.3077280,
        'age': 0.7939329, 'non_hdl': 0.0305239, 'hdl': -0.1606857,
        'sbp_lt110': -0.2394003, 'sbp_gte110': 0.3600781,
        'dm': 0.8667604, 'smk': 0.5360739,
        'egfr_lt60': 0.6045917, 'egfr_gte60': 0.0433769,
        'bptx': 0.3151672, 'statin': -0.1477655,
        'bptx_sbp': -0.0663612, 'statin_non_hdl': 0.1197879,
        'age_non_hdl': -0.0819715, 'age_hdl': 0.0306769,
        'age_sbp': -0.0946348, 'age_dm': -0.2705700,
        'age_smk': -0.0787150, 'age_egfr': -0.1637806,
    },
    'total_cvd_10yr_male': {
        'const': -3.0311680,
        'age': 0.7688528, 'non_hdl': 0.0736174, 'hdl': -0.0954431,
        'sbp_lt110': -0.4347345, 'sbp_gte110': 0.3362658,
        'dm': 0.7692857, 'smk': 0.4386871,
        'egfr_lt60': 0.5378979, 'egfr_gte60': 0.0164827,
        'bptx': 0.2888790, 'statin': -0.1337349,
        'bptx_sbp': -0.0475924, 'statin_non_hdl': 0.1502730,
        'age_non_hdl': -0.0517874, 'age_hdl': 0.0191169,
        'age_sbp': -0.1049477, 'age_dm': -0.2251948,
        'age_smk': -0.0895067, 'age_egfr': -0.1543702,
    },
    'ascvd_10yr_female': {
        'const': -3.8199750,
        'age': 0.7198830, 'non_hdl': 0.1176967, 'hdl': -0.1511850,
        'sbp_lt110': -0.0835358, 'sbp_gte110': 0.3592852,
        'dm': 0.8348585, 'smk': 0.4831078,
        'egfr_lt60': 0.4864619, 'egfr_gte60': 0.0397779,
        'bptx': 0.2265309, 'statin': -0.0592374,
        'bptx_sbp': -0.0395762, 'statin_non_hdl': 0.0844423,
        'age_non_hdl': -0.0567839, 'age_hdl': 0.0325692,
        'age_sbp': -0.1035985, 'age_dm': -0.2417542,
        'age_smk': -0.0791142, 'age_egfr': -0.1671492,
    },
    'ascvd_10yr_male': {
        'const': -3.5006550,
        'age': 0.7099847, 'non_hdl': 0.1658663, 'hdl': -0.1144285,
        'sbp_lt110': -0.2837212, 'sbp_gte110': 0.3239977,
        'dm': 0.7189597, 'smk': 0.3956973,
        'egfr_lt60': 0.3690075, 'egfr_gte60': 0.0203619,
        'bptx': 0.2036522, 'statin': -0.0865581,
        'bptx_sbp': -0.0322916, 'statin_non_hdl': 0.1145630,
        'age_non_hdl': -0.0300005, 'age_hdl': 0.0232747,
        'age_sbp': -0.0927024, 'age_dm': -0.2018525,
        'age_smk': -0.0970527, 'age_egfr': -0.1217081,
    },
}


def compute_prevent_risk(age, gender, sbp, treated_htn,
                         tc_mgdl, hdl_mgdl, diabetes, smoking,
                         egfr, bmi, statin=0, outcome='total_cvd'):
    """
    PREVENT 10-year risk (base model).
    Vectorized: accepts arrays.
    Logistic regression: Risk = exp(LP) / (1 + exp(LP)).
    Khan et al. Circulation 2024.
    
    Parameters
    ----------
    outcome : str
        'total_cvd' (Total CVD = MI + stroke + HF + CVD death)
        'ascvd' (ASCVD = MI + stroke)
    """
    sex_key = np.where(np.asarray(gender) == 1, 'male', 'female')
    model_key = outcome + '_10yr'

    CONV = 0.02586
    tc = np.asarray(tc_mgdl, dtype=float)
    hdl = np.asarray(hdl_mgdl, dtype=float)
    non_hdl_mmol = (tc - hdl) * CONV
    hdl_mmol = hdl * CONV

    age = np.asarray(age, dtype=float)
    sbp = np.asarray(sbp, dtype=float)
    dm = np.asarray(diabetes, dtype=float)
    smk = np.asarray(smoking, dtype=float)
    egfr = np.asarray(egfr, dtype=float)
    bmi = np.asarray(bmi, dtype=float)
    tx = np.asarray(treated_htn, dtype=float)
    st = np.broadcast_to(np.asarray(statin, dtype=float), age.shape)

    age_t = (age - 55) / 10
    nh_t = non_hdl_mmol - 3.5
    hdl_t = (hdl_mmol - 1.3) / 0.3
    s_lt = (np.minimum(sbp, 110) - 110) / 20
    s_gte = (np.maximum(sbp, 110) - 130) / 20
    e_lt = (np.minimum(egfr, 60) - 60) / -15
    e_gte = (np.maximum(egfr, 60) - 90) / -15

    lp = np.zeros_like(age)

    for sk in ['male', 'female']:
        mask = (sex_key == sk)
        if not np.any(mask):
            continue
        coeff = _PREVENT_COEFFS[f'{model_key}_{sk}']

        lp[mask] = coeff['const']
        lp[mask] += coeff['age'] * age_t[mask]
        lp[mask] += coeff['non_hdl'] * nh_t[mask]
        lp[mask] += coeff['hdl'] * hdl_t[mask]
        lp[mask] += coeff['sbp_lt110'] * s_lt[mask]
        lp[mask] += coeff['sbp_gte110'] * s_gte[mask]
        lp[mask] += coeff['dm'] * dm[mask]
        lp[mask] += coeff['smk'] * smk[mask]
        lp[mask] += coeff['egfr_lt60'] * e_lt[mask]
        lp[mask] += coeff['egfr_gte60'] * e_gte[mask]
        lp[mask] += coeff['bptx'] * tx[mask]
        lp[mask] += coeff['statin'] * st[mask]
        lp[mask] += coeff['bptx_sbp'] * (tx[mask] * s_gte[mask])
        lp[mask] += coeff['statin_non_hdl'] * (st[mask] * nh_t[mask])
        lp[mask] += coeff['age_non_hdl'] * (age_t[mask] * nh_t[mask])
        lp[mask] += coeff['age_hdl'] * (age_t[mask] * hdl_t[mask])
        lp[mask] += coeff['age_sbp'] * (age_t[mask] * s_gte[mask])
        lp[mask] += coeff['age_dm'] * (age_t[mask] * dm[mask])
        lp[mask] += coeff['age_smk'] * (age_t[mask] * smk[mask])
        lp[mask] += coeff['age_egfr'] * (age_t[mask] * e_lt[mask])

    risk = np.exp(lp) / (1 + np.exp(lp))
    return np.clip(risk, 0.0, 1.0).flatten()


def compute_prevent_series(df, age_col='age', gender_col='gender',
                            sbp_col='bp_sys', treat_col='treated_htn',
                            tc_col='chol_total', hdl_col='chol_hdl',
                            diabetes_col='diabetes', smoke_col='smoking_100',
                            egfr_col='egfr', bmi_col='bmi',
                            statin_col=None, outcome='total_cvd'):
    age = df[age_col].fillna(55).values
    gender = df[gender_col].fillna(0).values
    sbp = df[sbp_col].fillna(120).values
    treated = df[treat_col].fillna(0).values
    tc = df[tc_col].fillna(200).values
    hdl = df[hdl_col].fillna(50).values
    dm = df[diabetes_col].fillna(0).values
    smk = df[smoke_col].fillna(0).values
    egfr = df[egfr_col].fillna(90).values if egfr_col in df.columns else np.full(len(df), 90)
    bmi = df[bmi_col].fillna(25).values if bmi_col in df.columns else np.full(len(df), 25)
    if statin_col is not None and statin_col in df.columns:
        statin = df[statin_col].fillna(0).values
    else:
        statin = np.zeros(len(df))

    return pd.Series(
        compute_prevent_risk(age, gender, sbp, treated, tc, hdl, dm, smk, egfr, bmi, statin, outcome),
        index=df.index
    )
