import sys, os, numpy as np, pandas as pd, joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_auc_score, brier_score_loss, average_precision_score, roc_curve, confusion_matrix
from sklearn.calibration import calibration_curve
import warnings
warnings.filterwarnings('ignore')
sys.stdout.reconfigure(encoding='utf-8')

proj = r'C:\Users\User\Yandex.Disk\Идеи телеметрии\проект NHANES'
sys.path.insert(0, os.path.join(proj, 'notebooks'))
fig_dir = os.path.join(proj, 'results', 'figures')
os.makedirs(fig_dir, exist_ok=True)

data = joblib.load(os.path.join(proj, 'data', 'preprocessed_data.pkl'))
y_test = data['y_test'].values

# 6 models: ML models + SCORE2 + ASCVD
preds = {
    'LogReg': np.load(os.path.join(proj, 'data', 'pred_lr.npy')),
    'XGBoost': np.load(os.path.join(proj, 'data', 'pred_xgb.npy')),
    'MLP': np.load(os.path.join(proj, 'data', 'pred_mlp.npy')),
    'KAN': np.load(os.path.join(proj, 'data', 'pred_kan_improved.npy')),
    'SCORE2': np.load(os.path.join(proj, 'data', 'pred_score2.npy')),
    'ASCVD': np.load(os.path.join(proj, 'data', 'pred_ascvd.npy')),
}
colors = {'LogReg':'#1565C0','XGBoost':'#2E7D32','MLP':'#F57F17','KAN':'#BF360C','SCORE2':'#6A1B9A','ASCVD':'#E65100'}
models = ['LogReg','XGBoost','MLP','KAN','SCORE2','ASCVD']
plt.rcParams.update({'figure.dpi':200,'savefig.dpi':300,'font.size':10})

print('Regenerating 8 figures (6 models: +ASCVD)...')

# 1. ROC
fig, ax = plt.subplots(figsize=(8,6))
for n in models:
    fpr, tpr, _ = roc_curve(y_test, preds[n])
    auc = roc_auc_score(y_test, preds[n])
    ax.plot(fpr, tpr, color=colors[n], lw=2, label=f'{n} (AUC={auc:.3f})')
ax.plot([0,1],[0,1],'k--',alpha=0.3,label='Случайная')
ax.set_xlabel('1 - Специфичность'); ax.set_ylabel('Чувствительность')
ax.legend(loc='lower right',fontsize=8); ax.grid(True,alpha=0.3)
plt.tight_layout(); plt.savefig(os.path.join(fig_dir,'figure_roc.png'),dpi=300)
print('  ROC done')

# 2. Calibration
fig, ax = plt.subplots(figsize=(8,6))
for n in models:
    pt, pp = calibration_curve(y_test, preds[n], n_bins=5)
    ax.plot(pp, pt, marker='o', color=colors[n], lw=2, label=n)
ax.plot([0,1],[0,1],'k--',label='Perfect')
ax.set_xlabel('Mean predicted risk'); ax.set_ylabel('Observed rate')
ax.set_title('Calibration Curves'); ax.legend(fontsize=8,loc='lower right'); ax.grid(True,alpha=0.3)
plt.tight_layout(); plt.savefig(os.path.join(fig_dir,'figure_calibration.png'),dpi=300)
print('  Calibration done')

# 3. Heatmap
hm = []
for n in models:
    hm.append({'Model':n,'AUC':roc_auc_score(y_test,preds[n]),
        'AUPRC':average_precision_score(y_test,preds[n]),'Brier':brier_score_loss(y_test,preds[n])})
df_hm = pd.DataFrame(hm).set_index('Model')
fig, ax = plt.subplots(figsize=(8,5))
sns.heatmap(df_hm.T, annot=True, fmt='.3f', cmap='YlOrRd', ax=ax, vmin=0, vmax=1, cbar_kws={'label':'Value'})
ax.set_title('Model Metrics Heatmap'); plt.yticks(rotation=0)
plt.tight_layout(); plt.savefig(os.path.join(fig_dir,'figure_heatmap_metrics.png'),dpi=300)
print('  Heatmap done')

# 4. DCA
from utils import decision_curve_analysis
dca_preds = {n:p for n,p in preds.items()}
dca = decision_curve_analysis(y_test, dca_preds)
dca.to_csv(os.path.join(proj,'results','tables','dca_data.csv'), index=False)
fig, ax = plt.subplots(figsize=(8,6))
for col in dca.columns:
    if col=='threshold': continue
    c = colors.get(col,'#999999')
    ax.plot(dca['threshold'], dca[col], lw=2, label=col, color=c)
ax.set_xlabel('Threshold prob.'); ax.set_ylabel('Net benefit')
ax.set_title('Decision Curve Analysis'); ax.legend(fontsize=8); ax.grid(True,alpha=0.3)
plt.tight_layout(); plt.savefig(os.path.join(fig_dir,'figure_dca.png'),dpi=300)
print('  DCA done')

# 5. AUC comparison bar
aucs = [roc_auc_score(y_test,preds[m]) for m in models]
fig, ax = plt.subplots(figsize=(10,6))
bars = ax.bar(models, aucs, color=[colors[m] for m in models], width=0.6)
for bar, a in zip(bars, aucs):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.005, f'{a:.3f}',
            ha='center', fontsize=11, fontweight='bold')
ax.set_ylabel('AUC'); ax.set_ylim(0.6,0.85)
ax.set_title('AUC Comparison'); ax.grid(True,alpha=0.3,axis='y')
plt.tight_layout(); plt.savefig(os.path.join(fig_dir,'figure_auc_comparison.png'),dpi=300)
print('  AUC bar done')

# 6. Brier comparison
briers = [brier_score_loss(y_test,preds[m]) for m in models]
fig, ax = plt.subplots(figsize=(10,6))
bars = ax.bar(models, briers, color=[colors[m] for m in models], width=0.6)
for bar, b in zip(bars, briers):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.005, f'{b:.4f}',
            ha='center', fontsize=11, fontweight='bold')
ax.set_ylabel('Brier Score'); ax.set_title('Calibration'); ax.grid(True,alpha=0.3,axis='y')
plt.tight_layout(); plt.savefig(os.path.join(fig_dir,'figure_brier_comparison.png'),dpi=300)
print('  Brier bar done')

# 7. Radar
metrics = ['AUC','AUPRC','Sensitivity','Specificity','F1']
rd = {}
for n in models:
    p = preds[n]
    auc = roc_auc_score(y_test,p)
    auprc = average_precision_score(y_test,p)
    fpr, tpr, th = roc_curve(y_test,p)
    opt = np.argmax(tpr-fpr)
    pb = (p >= th[opt]).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test,pb).ravel()
    se = tp/(tp+fn) if (tp+fn)>0 else 0
    sp = tn/(tn+fp) if (tn+fp)>0 else 0
    ppv = tp/(tp+fp) if (tp+fp)>0 else 0
    f1 = 2*ppv*se/(ppv+se) if (ppv+se)>0 else 0
    rd[n] = [auc, auprc, se, sp, f1]

rdf = pd.DataFrame(rd, index=metrics)
rn = (rdf-rdf.min())/(rdf.max()-rdf.min()+1e-10)
fig, ax = plt.subplots(figsize=(8,8), subplot_kw=dict(polar=True))
angles = np.linspace(0, 2*np.pi, len(metrics), endpoint=False).tolist() + [0]
for n in models:
    vals = rn[n].tolist() + [rn[n].tolist()[0]]
    ax.plot(angles, vals, color=colors[n], lw=2, label=n)
    ax.fill(angles, vals, color=colors[n], alpha=0.05)
ax.set_xticks(angles[:-1]); ax.set_xticklabels(metrics)
ax.set_title('Model Comparison Radar', pad=20)
ax.legend(loc='upper right', bbox_to_anchor=(1.3,1.1))
plt.tight_layout(); plt.savefig(os.path.join(fig_dir,'figure_radar_metrics.png'),dpi=300)
print('  Radar done')

# 8. Threshold metrics
ths = np.linspace(0.01, 0.50, 100)
def cm(y,p,t):
    pb=(p>=t).astype(int); tn,fp,fn,tp=confusion_matrix(y,pb).ravel()
    return tp/(tp+fn) if (tp+fn)>0 else 0, tn/(tn+fp) if (tn+fp)>0 else 0, \
           tp/(tp+fp) if (tp+fp)>0 else 0, tn/(tn+fn) if (tn+fn)>0 else 0

linestyles = {'LogReg':'-','XGBoost':'--','MLP':'-.','KAN':'-','SCORE2':':','ASCVD':(0,(5,2))}

fig, axes = plt.subplots(2,2,figsize=(14,10))
for ax, (met, midx) in zip(axes.flat, [
    ('Чувствительность',0),
    ('Специфичность',1),
    ('Прогностическая ценность\nположительного результата',2),
    ('Прогностическая ценность\nотрицательного результата',3),
]):
    for n in models:
        vals = [cm(y_test,preds[n],t)[midx] for t in ths]
        lw = 3 if n == 'KAN' else 2
        ax.plot(ths, vals, color=colors[n], ls=linestyles[n], lw=lw, label=n)
    ax.axvline(x=0.075,color='gray',ls='--',alpha=0.5)
    ax.axvline(x=0.20,color='gray',ls=':',alpha=0.5)
    ax.text(0.075, 0.01, '7,5%', fontsize=7, color='gray', ha='center')
    ax.text(0.20, 0.01, '20%', fontsize=7, color='gray', ha='center')
    ax.set_xlabel('Порог риска')
    ax.set_title(met, fontsize=9)
    ax.legend(fontsize=7, loc='center left', bbox_to_anchor=(1.0, 0.5))
    ax.grid(True,alpha=0.3); ax.set_xlim(0,0.5)
plt.suptitle('Классификационные метрики в зависимости от порога риска', fontsize=14)
plt.tight_layout(); plt.savefig(os.path.join(fig_dir,'figure_threshold_metrics.png'),dpi=300)
print('  Threshold done')

print('\nAll 8 figures regenerated with 6 models (+ASCVD)')
