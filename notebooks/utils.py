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


if __name__ == '__main__':
    verify_ascvd()
