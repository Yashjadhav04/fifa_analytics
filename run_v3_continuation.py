"""
Continuation script — picks up after the crash at SHAP.
Skips the slow 5-fold CV (hardcoding results from the crash log).
Fixes the duplicate-column bug by extracting X_clean directly from df.
Generates: SHAP, LR coefficients, xFoul, profiling, error analysis,
           season arc, overview, then saves results_data_v3.json.
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
import seaborn as sns
import warnings, json, os
from math import pi

warnings.filterwarnings('ignore')

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.calibration import calibration_curve, CalibratedClassifierCV
from sklearn.metrics import (
    roc_auc_score, average_precision_score, brier_score_loss,
    roc_curve, precision_recall_curve, log_loss, confusion_matrix
)
from sklearn.cluster import KMeans
from sklearn.inspection import permutation_importance
from sklearn.preprocessing import StandardScaler as SS
import lightgbm as lgb
import shap
from scipy.stats import pearsonr

plt.rcParams.update({
    'figure.facecolor': 'white', 'axes.facecolor': '#fafafa',
    'axes.edgecolor': '#cccccc', 'axes.labelsize': 11, 'axes.titlesize': 13,
    'font.size': 10, 'legend.fontsize': 9, 'figure.dpi': 130,
    'savefig.dpi': 150, 'savefig.bbox': 'tight',
})
SEED = 42
np.random.seed(SEED)
os.chdir('/Users/yj/Downloads/Soccer')

C = {
    'primary': '#2c3e50', 'accent1': '#e74c3c', 'accent2': '#3498db',
    'accent3': '#2ecc71', 'accent4': '#f39c12', 'accent5': '#9b59b6',
    'light': '#ecf0f1', 'muted': '#95a5a6',
}

def draw_pitch(ax, lw=1.2, color='#555555', bg='#f0f4f0'):
    ax.set_facecolor(bg)
    for spine in ax.spines.values(): spine.set_visible(False)
    ax.plot([0,120,120,0,0],[0,0,80,80,0], color=color, lw=lw)
    ax.plot([60,60],[0,80], color=color, lw=lw*0.7, ls='--', alpha=0.5)
    ax.add_patch(plt.Circle((60,40), 10, color=color, fill=False, lw=lw*0.7))
    ax.plot([0,18,18,0],[18,18,62,62], color=color, lw=lw)
    ax.plot([102,120,120,102],[18,18,62,62], color=color, lw=lw)
    ax.plot([0,6,6,0],[30,30,50,50], color=color, lw=lw)
    ax.plot([114,120,120,114],[30,30,50,50], color=color, lw=lw)
    ax.plot([0,0],[36,44], color=color, lw=lw*2.5)
    ax.plot([120,120],[36,44], color=color, lw=lw*2.5)
    ax.set_xlim(-3, 123); ax.set_ylim(-3, 83)
    ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([])

# ─────────────────────────────────────────────────────────────────────────────
# HARDCODED CV RESULTS (from crash log — all 4 models completed)
# ─────────────────────────────────────────────────────────────────────────────
cv_results = {
    'Logistic Regression': {'auc_mean': 0.7029, 'auc_std': 0.0099, 'ap_mean': 0.2478, 'ap_std': 0.0123},
    'Random Forest':       {'auc_mean': 0.7420, 'auc_std': 0.0069, 'ap_mean': 0.3686, 'ap_std': 0.0046},
    'Gradient Boosting':   {'auc_mean': 0.8172, 'auc_std': 0.0042, 'ap_mean': 0.4292, 'ap_std': 0.0048},
    'LightGBM':            {'auc_mean': 0.8201, 'auc_std': 0.0045, 'ap_mean': 0.4344, 'ap_std': 0.0044},
}

# ─────────────────────────────────────────────────────────────────────────────
# LOAD & RECONSTRUCT
# ─────────────────────────────────────────────────────────────────────────────
print('▶ Loading data...')
events = pd.read_csv('epl_event_data_15.csv', low_memory=False)
matches = pd.read_csv('epl_matches_15.csv', low_memory=False)

def parse_loc(s):
    try:
        parts = str(s).replace('[','').replace(']','').split(',')
        return float(parts[0].strip()), float(parts[1].strip())
    except:
        return np.nan, np.nan

loc_parsed = events['location'].apply(parse_loc)
events['x'] = [p[0] for p in loc_parsed]
events['y'] = [p[1] for p in loc_parsed]
carry_parsed = events['carry.end_location'].apply(parse_loc)
events['carry_end_x'] = [p[0] for p in carry_parsed]
events['carry_end_y'] = [p[1] for p in carry_parsed]
events = events.sort_values(['match_id', 'index']).reset_index(drop=True)

print('▶ Building chains...')
chain_agg = (
    events.groupby(['match_id', 'possession'])
    .agg(
        chain_length=('type.name', 'count'),
        n_passes=('type.name', lambda s: (s == 'Pass').sum()),
        n_carries=('type.name', lambda s: (s == 'Carry').sum()),
        n_dribbles=('type.name', lambda s: (s == 'Dribble').sum()),
        has_foul_won=('type.name', lambda s: int((s == 'Foul Won').any())),
        chain_duration=('duration', 'sum'),
    ).reset_index()
)

entry_events = events[events['type.name'].isin(['Ball Receipt*', 'Ball Recovery'])].copy()
entry_events = (entry_events.sort_values(['match_id', 'possession', 'index'])
                .drop_duplicates(subset=['match_id', 'possession'], keep='first'))
entry_events = entry_events.merge(chain_agg, on=['match_id', 'possession'], how='left')
entry_events['foul_won'] = entry_events['has_foul_won'].fillna(0).astype(int)

carry_events = events[events['type.name'] == 'Carry'].copy()
carry_events['carry_dist'] = np.sqrt(
    (carry_events['carry_end_x'] - carry_events['x'])**2 +
    (carry_events['carry_end_y'] - carry_events['y'])**2
)
chain_carry_dist = carry_events.groupby(['match_id', 'possession'])['carry_dist'].sum().reset_index(name='total_carry_dist')
entry_events = entry_events.merge(chain_carry_dist, on=['match_id', 'possession'], how='left')
entry_events['total_carry_dist'] = entry_events['total_carry_dist'].fillna(0)

home_map = matches.set_index('match_id')['home_team.home_team_id'].to_dict()
away_map = matches.set_index('match_id')['away_team.away_team_id'].to_dict()
mw_map   = matches.set_index('match_id')['match_week'].to_dict()
entry_events['is_home']    = (entry_events['team.id'] == entry_events['match_id'].map(home_map)).astype(int)
entry_events['match_week'] = entry_events['match_id'].map(mw_map)
matches['score_diff'] = matches['home_score'] - matches['away_score']
sd_map = matches.set_index('match_id')['score_diff'].to_dict()
entry_events['score_diff_final'] = entry_events['match_id'].map(sd_map)
entry_events['team_score_diff'] = np.where(
    entry_events['is_home']==1, entry_events['score_diff_final'], -entry_events['score_diff_final'])

ref_map = matches.set_index('match_id')['referee.name'].to_dict()
entry_events['referee'] = entry_events['match_id'].map(ref_map)
fouls_per_match = events[events['type.name']=='Foul Committed'].groupby('match_id').size().reset_index(name='fouls_committed')
match_ref = matches[['match_id','referee.name']].merge(fouls_per_match, on='match_id', how='left')
ref_summary = match_ref.groupby('referee.name').agg(matches_reffed=('match_id','count'), avg_fouls=('fouls_committed','mean')).reset_index()
ref_fouls_map = ref_summary.set_index('referee.name')['avg_fouls'].to_dict()
entry_events['ref_avg_fouls'] = entry_events['referee'].map(ref_fouls_map).fillna(
    pd.Series(list(ref_fouls_map.values())).median())

entry_events['opponent_id'] = np.where(
    entry_events['is_home']==1, entry_events['match_id'].map(away_map), entry_events['match_id'].map(home_map))
team_fouls = events[events['type.name']=='Foul Committed'].groupby(['match_id','team.id']).size().reset_index(name='team_fouls')
team_foul_rate = team_fouls.groupby('team.id')['team_fouls'].mean().reset_index().rename(columns={'team.id':'opponent_id','team_fouls':'opp_foul_rate'})
entry_events = entry_events.merge(team_foul_rate, on='opponent_id', how='left')
entry_events['opp_foul_rate'] = entry_events['opp_foul_rate'].fillna(entry_events['opp_foul_rate'].median())

# ─────────────────────────────────────────────────────────────────────────────
# LEAKAGE-FREE PLAYER RATE
# ─────────────────────────────────────────────────────────────────────────────
print('▶ Building leakage-free player foul rate...')
df = entry_events.copy()
global_rate = df['foul_won'].mean()
m_prior = 20

df = df.sort_values(['player.id', 'match_week', 'match_id']).reset_index(drop=True)
player_cum = []
for pid, group in df.groupby('player.id'):
    group = group.sort_values('match_week')
    rate_vals = []
    total_fw, total_n = 0, 0
    for idx, row in group.iterrows():
        rate = (total_fw + m_prior * global_rate) / (total_n + m_prior)
        rate_vals.append(rate)
        total_fw += row['foul_won']
        total_n += 1
    player_cum.append(pd.DataFrame({'orig_idx': group.index, 'player_foul_rate_clean': rate_vals}))

player_cum_df = pd.concat(player_cum)
df = df.merge(player_cum_df.set_index('orig_idx'), left_index=True, right_index=True, how='left')

player_rates_leaky = df.groupby('player.id')['foul_won'].agg(['sum','count']).rename(columns={'sum':'fw','count':'n'}).reset_index()
player_rates_leaky['player_foul_rate_leaky'] = (player_rates_leaky['fw'] + m_prior * global_rate) / (player_rates_leaky['n'] + m_prior)
df = df.merge(player_rates_leaky[['player.id','player_foul_rate_leaky']], on='player.id', how='left')

team_rates = df.groupby('team.id')['foul_won'].agg(['sum','count']).rename(columns={'sum':'fw','count':'n'}).reset_index()
team_rates['team_foul_draw_rate'] = (team_rates['fw'] + m_prior * global_rate) / (team_rates['n'] + m_prior)
df = df.merge(team_rates[['team.id','team_foul_draw_rate']], on='team.id', how='left')

# ─────────────────────────────────────────────────────────────────────────────
# FEATURE ENGINEERING
# ─────────────────────────────────────────────────────────────────────────────
print('▶ Feature engineering...')
df['dist_to_goal']       = np.sqrt((df['x'] - 120)**2 + (df['y'] - 40)**2)
df['dist_to_touchline']  = df['y'].apply(lambda y: min(y, 80-y) if pd.notna(y) else np.nan)
df['in_final_third']     = (df['x'] >= 80).astype(int)
df['in_penalty_area']    = ((df['x'] >= 102) & (df['y'] >= 18) & (df['y'] <= 62)).astype(int)
df['central_corridor']   = ((df['y'] >= 25) & (df['y'] <= 55)).astype(int)
df['wide_channel']       = ((df['y'] < 20) | (df['y'] > 60)).astype(int)
df['under_pressure_flag']= df['under_pressure'].fillna(False).astype(int)
df['is_ball_recovery']   = (df['type.name'] == 'Ball Recovery').astype(int)
df['counterpress_flag']  = df['counterpress'].fillna(False).astype(int)
df['pressure_x_final_third'] = df['under_pressure_flag'] * df['in_final_third']

for p in ['Regular Play','From Throw In','From Free Kick','From Goal Kick','From Corner','From Counter']:
    df['pp_'+p.lower().replace(' ','_')] = (df['play_pattern.name']==p).astype(int)

df['minute_sq']   = df['minute']**2
df['second_half'] = (df['period']==2).astype(int)
df['late_game']   = (df['minute']>=75).astype(int)

def position_group(pos):
    if pd.isna(pos): return 'Unknown'
    pos = str(pos).lower()
    if 'goalkeeper' in pos: return 'GK'
    if 'back' in pos: return 'DEF'
    if 'midfield' in pos: return 'MID'
    return 'FWD'

df['pos_group'] = df['position.name'].apply(position_group)
pos_dummies = pd.get_dummies(df['pos_group'], prefix='pos', drop_first=True).astype(int)
df = pd.concat([df, pos_dummies], axis=1)

df['log_chain_length'] = np.log1p(df['chain_length'])
df['log_carry_dist']   = np.log1p(df['total_carry_dist'])

spatial    = ['x','y','dist_to_goal','dist_to_touchline','in_final_third','in_penalty_area','central_corridor','wide_channel']
contextual = ['under_pressure_flag','is_ball_recovery','counterpress_flag','pressure_x_final_third','is_home']
pattern    = [c for c in df.columns if c.startswith('pp_')]
temporal   = ['minute','minute_sq','second_half','late_game']
pos_feats  = [c for c in df.columns if c.startswith('pos_') and c != 'pos_group']
team_feats = ['team_foul_draw_rate','opp_foul_rate']
match_feats= ['ref_avg_fouls','team_score_diff']
chain_feats= ['log_chain_length','n_passes','n_carries','n_dribbles','log_carry_dist']

FEATURES_CLEAN   = spatial + contextual + pattern + temporal + pos_feats + ['player_foul_rate_clean'] + team_feats + match_feats + chain_feats
FEATURES_NO_CHAIN= spatial + contextual + pattern + temporal + pos_feats + ['player_foul_rate_clean'] + team_feats + match_feats

meta_cols = ['foul_won','match_week','player.name','team.name','player.id','match_id']

# FIX: select unique columns only — avoid duplicate-column bug
all_needed = list(dict.fromkeys(FEATURES_CLEAN + meta_cols))
model_df = df[all_needed].dropna(subset=['x','y']).copy()
for f in FEATURES_CLEAN:
    model_df[f] = model_df[f].fillna(model_df[f].median())

# Extract arrays directly — NO duplicate column issue
X = model_df[FEATURES_CLEAN].values
y = model_df['foul_won'].values

print(f'  X shape: {X.shape} (should be (N, {len(FEATURES_CLEAN)}))')
assert X.shape[1] == len(FEATURES_CLEAN), f"Column count mismatch: {X.shape[1]} vs {len(FEATURES_CLEAN)}"

train_mask = model_df['match_week'].values <= 30
test_mask  = model_df['match_week'].values >  30
Xtr, Xte = X[train_mask], X[test_mask]
ytr, yte  = y[train_mask], y[test_mask]
print(f'  Train: {Xtr.shape[0]:,} | Test: {Xte.shape[0]:,}')

pos_weight = (ytr==0).sum() / (ytr==1).sum()

def make_lgbm():
    return lgb.LGBMClassifier(
        n_estimators=500, learning_rate=0.03, max_depth=7,
        num_leaves=40, min_child_samples=25, subsample=0.8, colsample_bytree=0.8,
        scale_pos_weight=pos_weight, reg_alpha=0.1, reg_lambda=0.1,
        random_state=SEED, n_jobs=-1, verbose=-1
    )

# ─────────────────────────────────────────────────────────────────────────────
# TRAIN MODELS (holdout only — no repeated CV)
# ─────────────────────────────────────────────────────────────────────────────
print('▶ Training models (holdout)...')
models = {
    'Logistic Regression': Pipeline([
        ('scaler', StandardScaler()),
        ('clf', LogisticRegression(class_weight='balanced', max_iter=1000, C=0.5, random_state=SEED))
    ]),
    'Random Forest': RandomForestClassifier(
        n_estimators=500, max_depth=10, min_samples_leaf=15,
        class_weight='balanced', random_state=SEED, n_jobs=-1
    ),
    'Gradient Boosting': GradientBoostingClassifier(
        n_estimators=300, learning_rate=0.05, max_depth=5,
        min_samples_leaf=20, subsample=0.8, random_state=SEED
    ),
    'LightGBM': make_lgbm(),
}

holdout_results = {}
holdout_probs   = {}
for name, model in models.items():
    model.fit(Xtr, ytr)
    probs = model.predict_proba(Xte)[:,1]
    holdout_probs[name] = probs
    holdout_results[name] = {
        'auc':     float(roc_auc_score(yte, probs)),
        'ap':      float(average_precision_score(yte, probs)),
        'brier':   float(brier_score_loss(yte, probs)),
        'logloss': float(log_loss(yte, probs)),
    }
    print(f'  {name:<22} | AUC={holdout_results[name]["auc"]:.4f} | AP={holdout_results[name]["ap"]:.4f} | Brier={holdout_results[name]["brier"]:.4f}')

# ─────────────────────────────────────────────────────────────────────────────
# CALIBRATION (already done; hardcode + re-compute for error analysis)
# ─────────────────────────────────────────────────────────────────────────────
print('▶ Calibrating LightGBM...')
lgbm_cal = CalibratedClassifierCV(make_lgbm(), method='isotonic', cv=3)
lgbm_cal.fit(Xtr, ytr)
probs_calibrated = lgbm_cal.predict_proba(Xte)[:,1]
brier_uncal = brier_score_loss(yte, holdout_probs['LightGBM'])
brier_cal   = brier_score_loss(yte, probs_calibrated)
ll_uncal    = log_loss(yte, holdout_probs['LightGBM'])
ll_cal      = log_loss(yte, probs_calibrated)
auc_cal     = roc_auc_score(yte, probs_calibrated)
print(f'  Uncalibrated Brier={brier_uncal:.4f} | Calibrated Brier={brier_cal:.4f} | AUC={auc_cal:.4f}')

# ─────────────────────────────────────────────────────────────────────────────
# MODEL COLORS
# ─────────────────────────────────────────────────────────────────────────────
model_colors = {
    'Logistic Regression': C['accent2'], 'Random Forest': C['accent4'],
    'Gradient Boosting': C['accent5'], 'LightGBM': C['accent3'],
}

# ─────────────────────────────────────────────────────────────────────────────
# FIG v2_fig06: EVALUATION (ROC, PR, Calibration, CV bar)
# ─────────────────────────────────────────────────────────────────────────────
print('▶ Generating evaluation figure...')
fig, axes = plt.subplots(2, 2, figsize=(16, 12))

ax = axes[0,0]
for name, probs in holdout_probs.items():
    fpr, tpr, _ = roc_curve(yte, probs)
    ax.plot(fpr, tpr, label=f'{name} ({holdout_results[name]["auc"]:.3f})', color=model_colors[name], lw=2)
ax.plot([0,1],[0,1],'k--', alpha=0.3)
ax.set(xlabel='FPR', ylabel='TPR', title='ROC Curves (Clean Features, Temporal Holdout)')
ax.legend(fontsize=9)

ax = axes[0,1]
for name, probs in holdout_probs.items():
    prec, rec, _ = precision_recall_curve(yte, probs)
    ax.plot(rec, prec, label=f'{name} ({holdout_results[name]["ap"]:.3f})', color=model_colors[name], lw=2)
ax.axhline(yte.mean(), color='k', ls='--', alpha=0.3, label=f'Baseline ({yte.mean():.3f})')
ax.set(xlabel='Recall', ylabel='Precision', title='Precision-Recall Curves')
ax.legend(fontsize=9)

ax = axes[1,0]
for name, probs in holdout_probs.items():
    frac, mean_pred = calibration_curve(yte, probs, n_bins=10, strategy='quantile')
    ax.plot(mean_pred, frac, 's-', label=name, color=model_colors[name], lw=1.5, markersize=5)
frac_c, mean_c = calibration_curve(yte, probs_calibrated, n_bins=10, strategy='quantile')
ax.plot(mean_c, frac_c, 'D-', label='LightGBM (Calibrated)', color='black', lw=2, markersize=5)
ax.plot([0,0.4],[0,0.4],'k--', alpha=0.4)
ax.set(xlabel='Mean Predicted Prob', ylabel='Observed Fraction', title='Calibration Curves')
ax.legend(fontsize=8)

ax = axes[1,1]
model_names = list(cv_results.keys())
auc_means = [cv_results[m]['auc_mean'] for m in model_names]
auc_stds  = [cv_results[m]['auc_std']  for m in model_names]
ap_means  = [cv_results[m]['ap_mean']  for m in model_names]
x_bar = np.arange(len(model_names))
w = 0.35
ax.bar(x_bar-w/2, auc_means, w, yerr=auc_stds, label='ROC-AUC', color=C['accent2'], capsize=4, alpha=0.85)
ax.bar(x_bar+w/2, ap_means,  w, label='Avg Precision', color=C['accent1'], capsize=4, alpha=0.85)
ax.set_xticks(x_bar); ax.set_xticklabels([m.replace(' ','\n') for m in model_names], fontsize=9)
ax.set_ylabel('Score'); ax.set_title('5-Fold CV Comparison (Clean Features)'); ax.legend()
ax.set_ylim(0, 0.85)

fig.suptitle('Model Evaluation — Leakage-Free Features, Temporal Holdout (MW 31-38)',
             fontsize=14, fontweight='bold', y=1.01)
plt.tight_layout()
plt.savefig('v2_fig06_evaluation.png')
plt.close()
print('  ✓ v2_fig06_evaluation saved')

# ─────────────────────────────────────────────────────────────────────────────
# SHAP (with fix — use DataFrame constructed directly from FEATURES_CLEAN)
# ─────────────────────────────────────────────────────────────────────────────
print('▶ SHAP analysis...')
lgbm_for_shap = make_lgbm()
Xtr_df = pd.DataFrame(Xtr, columns=FEATURES_CLEAN)
Xte_df = pd.DataFrame(Xte, columns=FEATURES_CLEAN)
lgbm_for_shap.fit(Xtr_df, ytr)

explainer = shap.TreeExplainer(lgbm_for_shap)
sample_idx = np.random.choice(len(Xte_df), min(3000, len(Xte_df)), replace=False)
X_sample_df = Xte_df.iloc[sample_idx]
shap_values = explainer.shap_values(X_sample_df)
sv = shap_values[1] if isinstance(shap_values, list) else shap_values
print(f'  SHAP shape: {sv.shape}')

# Permutation importance
perm_imp = permutation_importance(
    lgbm_for_shap, Xte_df, yte, n_repeats=10,
    random_state=SEED, scoring='roc_auc', n_jobs=-1
)
perm_df = (pd.DataFrame({'feature': FEATURES_CLEAN,
                          'importance': perm_imp.importances_mean,
                          'std': perm_imp.importances_std})
           .sort_values('importance', ascending=False).head(15))

fig, axes = plt.subplots(1, 3, figsize=(22, 7))
plt.sca(axes[0])
shap.summary_plot(sv, X_sample_df, feature_names=FEATURES_CLEAN, plot_type='bar', show=False, max_display=15)
axes[0].set_title('SHAP — Feature Importance\n(Mean |SHAP value|)', fontweight='bold')
plt.sca(axes[1])
shap.summary_plot(sv, X_sample_df, feature_names=FEATURES_CLEAN, plot_type='dot', show=False, max_display=15)
axes[1].set_title('SHAP — Feature Effect Direction', fontweight='bold')
axes[2].barh(perm_df['feature'], perm_df['importance'], xerr=perm_df['std'],
             color=C['accent3'], alpha=0.8, capsize=3)
axes[2].invert_yaxis()
axes[2].set_xlabel('AUC Drop')
axes[2].set_title('Permutation Importance\n(AUC drop when shuffled)', fontweight='bold')
fig.suptitle('Feature Importance — LightGBM (Leakage-Free)', fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('v2_fig07_shap.png')
plt.close()
print('  ✓ v2_fig07_shap saved')

# SHAP dependence plots
fig, axes = plt.subplots(1, 2, figsize=(16, 6))
plt.sca(axes[0])
x_idx   = FEATURES_CLEAN.index('x')
pr_idx  = FEATURES_CLEAN.index('under_pressure_flag')
shap.dependence_plot(x_idx, sv, X_sample_df.values, feature_names=FEATURES_CLEAN,
                     interaction_index=pr_idx, show=False, ax=axes[0])
axes[0].set_title('SHAP Dependence: Pitch X × Pressure', fontweight='bold')
plt.sca(axes[1])
pfr_idx = FEATURES_CLEAN.index('player_foul_rate_clean')
shap.dependence_plot(pfr_idx, sv, X_sample_df.values, feature_names=FEATURES_CLEAN,
                     interaction_index='auto', show=False, ax=axes[1])
axes[1].set_title('SHAP Dependence: Player Foul Rate (Clean)', fontweight='bold')
fig.suptitle('Feature Interaction Analysis', fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('v2_fig08_shap_dependence.png')
plt.close()
print('  ✓ v2_fig08_shap_dependence saved')

# LR coefficients
lr_model = models['Logistic Regression']
coefs = pd.Series(lr_model.named_steps['clf'].coef_[0], index=FEATURES_CLEAN)
coefs_sorted = coefs.abs().sort_values(ascending=False).head(15)
top_coefs = coefs[coefs_sorted.index].sort_values()
fig, ax = plt.subplots(figsize=(10, 6))
colors_coef = [C['accent3'] if v > 0 else C['accent1'] for v in top_coefs.values]
ax.barh(top_coefs.index, top_coefs.values, color=colors_coef, alpha=0.85)
ax.axvline(0, color='black', lw=0.8)
ax.set_xlabel('Standardized Coefficient')
ax.set_title('Logistic Regression — Top 15 Feature Coefficients\n(Green = increases foul probability, Red = decreases)', fontweight='bold')
plt.tight_layout()
plt.savefig('v2_fig11_lr_coefficients.png')
plt.close()
print('  ✓ v2_fig11_lr_coefficients saved')

# ─────────────────────────────────────────────────────────────────────────────
# xFOUL (calibrated)
# ─────────────────────────────────────────────────────────────────────────────
print('▶ Computing xFoul (calibrated)...')
lgbm_cal_full = CalibratedClassifierCV(make_lgbm(), method='isotonic', cv=3)
X_df = pd.DataFrame(X, columns=FEATURES_CLEAN)
lgbm_cal_full.fit(X_df, y)
model_df['xFoul_cal'] = lgbm_cal_full.predict_proba(X_df)[:,1]

# Also uncalibrated xFoul for season arc
lgbm_full = make_lgbm()
lgbm_full.fit(X_df, y)
model_df['xFoul'] = lgbm_full.predict_proba(X_df)[:,1]

player_xfoul = (
    model_df.groupby('player.name')
    .agg(actual=('foul_won','sum'), xFoul=('xFoul_cal','sum'),
         n=('foul_won','count'), avg_xfoul=('xFoul_cal','mean'))
    .query('n >= 80')
    .assign(skill=lambda d: d['actual']-d['xFoul'],
            rate_actual=lambda d: d['actual']/d['n']*100,
            rate_xfoul=lambda d: d['xFoul']/d['n']*100)
    .sort_values('skill', ascending=False)
    .reset_index()
)

fig = plt.figure(figsize=(18, 12))
gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.3, wspace=0.3)

ax = fig.add_subplot(gs[0, 0])
sc = ax.scatter(player_xfoul['xFoul'], player_xfoul['actual'],
                c=player_xfoul['skill'], cmap='RdYlGn', s=50, alpha=0.75,
                edgecolors='white', linewidth=0.5, zorder=3)
plt.colorbar(sc, ax=ax, label='FWS (Actual − xFoul)', shrink=0.8)
lim = max(player_xfoul['xFoul'].max(), player_xfoul['actual'].max()) + 2
ax.plot([0,lim],[0,lim],'k--', alpha=0.3)
for _, row in pd.concat([player_xfoul.head(5), player_xfoul.tail(5)]).iterrows():
    ax.annotate(row['player.name'].split()[-1], (row['xFoul'], row['actual']), fontsize=7, fontweight='bold')
ax.set(xlabel='xFoul (Expected)', ylabel='Actual Fouls Won', title='Player xFoul: Actual vs Expected (Calibrated)')

ax = fig.add_subplot(gs[0, 1])
top_bot = pd.concat([player_xfoul.head(12), player_xfoul.tail(12)]).sort_values('skill', ascending=True)
colors_tb = [C['accent1'] if s < 0 else C['accent3'] for s in top_bot['skill']]
ax.barh(top_bot['player.name'], top_bot['skill'], color=colors_tb, alpha=0.85)
ax.axvline(0, color='black', lw=0.8)
ax.set_xlabel('Foul-Winning Skill (Actual − xFoul)')
ax.set_title('Top & Bottom Performers (Calibrated xFoul)', fontweight='bold')

ax = fig.add_subplot(gs[1, 0])
team_xfoul = (
    model_df.groupby('team.name')
    .agg(actual=('foul_won','sum'), expected=('xFoul_cal','sum'))
    .assign(skill=lambda d: d['actual']-d['expected'])
    .sort_values('skill', ascending=True)
)
colors_tm = [C['accent1'] if s < 0 else C['accent3'] for s in team_xfoul['skill']]
ax.barh(team_xfoul.index, team_xfoul['skill'], color=colors_tm, alpha=0.85)
ax.axvline(0, color='black', lw=0.8)
ax.set_xlabel('Team FWS (Actual − xFoul)')
ax.set_title('Team-Level xFoul Analysis (Calibrated)', fontweight='bold')

ax = fig.add_subplot(gs[1, 1])
ax.hist(model_df['xFoul_cal'], bins=60, color=C['accent2'], alpha=0.7, edgecolor='white')
ax.axvline(model_df['xFoul_cal'].mean(), color=C['accent1'], ls='--', lw=2,
           label=f'Mean = {model_df["xFoul_cal"].mean():.3f}')
ax.set(xlabel='xFoul (per possession)', ylabel='Count', title='Calibrated xFoul Distribution')
ax.legend()

fig.suptitle('xFoul — Expected Foul Metric (Calibrated)', fontsize=15, fontweight='bold', y=1.01)
plt.savefig('v2_fig09_xfoul.png')
plt.close()
print('  ✓ v2_fig09_xfoul saved')

# ─────────────────────────────────────────────────────────────────────────────
# PLAYER PROFILING
# ─────────────────────────────────────────────────────────────────────────────
print('▶ Player profiling...')
player_profiles = (
    model_df.groupby('player.name')
    .agg(n_poss=('foul_won','count'), foul_rate=('foul_won','mean'),
         avg_x=('x','mean'), avg_pressure=('under_pressure_flag','mean'),
         avg_in_final_third=('in_final_third','mean'), avg_xfoul=('xFoul_cal','mean'),
         total_fouls=('foul_won','sum'), total_xfoul=('xFoul_cal','sum'))
    .query('n_poss >= 80')
    .assign(skill=lambda d: d['total_fouls']-d['total_xfoul'])
    .reset_index()
)

cluster_features = ['foul_rate','avg_x','avg_pressure','avg_in_final_third','avg_xfoul']
scaler_cl = SS()
X_cl = scaler_cl.fit_transform(player_profiles[cluster_features])
kmeans = KMeans(n_clusters=4, random_state=SEED, n_init=20)
player_profiles['cluster'] = kmeans.fit_predict(X_cl)
cluster_means = player_profiles.groupby('cluster')[cluster_features].mean()
cluster_order = cluster_means.sort_values('foul_rate').index
label_names = ['Low-Risk Receivers', 'Mid-Pitch Workers', 'Contested Ball-Winners', 'Foul Magnets']
cluster_labels = {c: label_names[i] for i, c in enumerate(cluster_order)}
player_profiles['profile'] = player_profiles['cluster'].map(cluster_labels)

cluster_colors = {label_names[0]: C['accent2'], label_names[1]: C['accent4'],
                  label_names[2]: C['accent5'], label_names[3]: C['accent1']}

fig, axes = plt.subplots(1, 2, figsize=(16, 7))
for profile, group in player_profiles.groupby('profile'):
    axes[0].scatter(group['avg_x'], group['foul_rate']*100, label=profile,
                    color=cluster_colors[profile], s=group['n_poss']/5,
                    alpha=0.65, edgecolors='white', linewidth=0.5)
axes[0].set(xlabel='Avg Receiving Position (x)', ylabel='Foul Win Rate (%)', title='Player Foul-Drawing Profiles')
axes[0].legend(fontsize=9, markerscale=0.8)
for _, row in player_profiles.nlargest(5, 'foul_rate').iterrows():
    axes[0].annotate(row['player.name'].split()[-1], (row['avg_x'], row['foul_rate']*100), fontsize=7, fontweight='bold')

categories = ['Foul Rate','Avg Position','Under Pressure %','Final Third %','Avg xFoul']
N = len(categories)
angles = [n / float(N) * 2 * pi for n in range(N)] + [0]
axes[1].set_axis_off()
ax_r = fig.add_subplot(122, polar=True)
norm_c = (cluster_means - cluster_means.min()) / (cluster_means.max() - cluster_means.min())
for c_idx in cluster_order:
    vals = norm_c.loc[c_idx].values.tolist() + [norm_c.loc[c_idx].values[0]]
    lab = cluster_labels[c_idx]
    ax_r.plot(angles, vals, 'o-', lw=2, label=lab, color=cluster_colors[lab])
    ax_r.fill(angles, vals, alpha=0.1, color=cluster_colors[lab])
ax_r.set_xticks(angles[:-1]); ax_r.set_xticklabels(categories, fontsize=9)
ax_r.set_title('Cluster Profile Comparison', fontweight='bold', pad=20)
ax_r.legend(loc='lower right', bbox_to_anchor=(1.3, -0.1), fontsize=8)
fig.suptitle('Player Profiling — Foul-Drawing Archetypes', fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('v2_fig10_profiling.png')
plt.close()
print('  ✓ v2_fig10_profiling saved')

# ─────────────────────────────────────────────────────────────────────────────
# FIG v3: MODEL ERROR ANALYSIS
# ─────────────────────────────────────────────────────────────────────────────
print('▶ [6/9] Model error analysis...')
test_df = model_df[test_mask].copy()
test_df['pred_prob'] = probs_calibrated
test_df['prob_bin'] = pd.cut(test_df['pred_prob'],
                              bins=[0, 0.05, 0.10, 0.15, 0.20, 0.30, 1.0],
                              labels=['0-5%','5-10%','10-15%','15-20%','20-30%','30%+'])

fig, axes = plt.subplots(2, 2, figsize=(16, 12))

ax = axes[0,0]
for cls, col, lab in [(0, C['accent2'], 'No Foul'), (1, C['accent1'], 'Foul Won')]:
    sub = test_df[test_df['foul_won']==cls]
    ax.hist(sub['pred_prob'], bins=50, alpha=0.6, color=col, label=lab, density=True)
ax.set(xlabel='Predicted Probability', ylabel='Density', title='Prediction Distribution by Actual Outcome')
ax.legend()

ax = axes[0,1]
bin_stats = test_df.groupby('prob_bin', observed=True)['foul_won'].agg(['mean','count']).dropna()
ax.bar(range(len(bin_stats)), bin_stats['mean']*100, color=C['accent5'], alpha=0.85)
ax.set_xticks(range(len(bin_stats))); ax.set_xticklabels(bin_stats.index, fontsize=9)
ax.set(ylabel='Actual Foul Rate (%)', xlabel='Predicted Probability Bin',
       title='Model Reliability: Actual Rate by Prediction Bin')
for i, (idx, row) in enumerate(bin_stats.iterrows()):
    ax.text(i, row['mean']*100+0.5, f'n={int(row["count"]):,}', ha='center', fontsize=8)

fn = test_df[(test_df['foul_won']==1) & (test_df['pred_prob']<0.10)].dropna(subset=['x','y'])
tp = test_df[(test_df['foul_won']==1) & (test_df['pred_prob']>=0.15)].dropna(subset=['x','y'])
ax = axes[1,0]
draw_pitch(ax)
ax.scatter(tp['x'], tp['y'], s=15, alpha=0.3, color=C['accent3'], label=f'Correctly predicted (n={len(tp)})', zorder=3)
ax.scatter(fn['x'], fn['y'], s=25, alpha=0.6, color=C['accent1'], label=f'Missed fouls (n={len(fn)})', zorder=4, marker='x')
ax.legend(fontsize=9, loc='upper left')
ax.set_title('Where the Model Misses Fouls\n(pred < 10% but foul occurred)', fontweight='bold')

ax = axes[1,1]
compare_feats = ['x', 'under_pressure_flag', 'in_final_third', 'log_chain_length', 'player_foul_rate_clean']
compare_data = []
for feat in compare_feats:
    if feat in test_df.columns and feat in fn.columns and feat in tp.columns:
        compare_data.append({'feature': feat, 'Missed Fouls': fn[feat].mean(), 'Correct Fouls': tp[feat].mean()})
comp_df = pd.DataFrame(compare_data).set_index('feature')
comp_norm = comp_df.div(comp_df.max(axis=1), axis=0)
comp_norm.plot(kind='barh', ax=ax, color=[C['accent1'], C['accent3']], alpha=0.85)
ax.set_xlabel('Normalized Mean Value')
ax.set_title('Missed vs Correctly Predicted Fouls:\nFeature Comparison', fontweight='bold')
ax.legend(fontsize=9)

fig.suptitle('Model Error Analysis', fontsize=14, fontweight='bold', y=1.01)
plt.tight_layout()
plt.savefig('v3_fig_error_analysis.png')
plt.close()
print('  ✓ v3_fig_error_analysis saved')

# ─────────────────────────────────────────────────────────────────────────────
# FIG v3: SEASON ARC
# ─────────────────────────────────────────────────────────────────────────────
print('▶ [7/9] Season arc analysis...')
player_xfoul_full = (
    model_df.groupby('player.name')
    .agg(actual=('foul_won','sum'), xFoul=('xFoul','sum'), n=('foul_won','count'))
    .query('n >= 80')
    .assign(skill=lambda d: d['actual']-d['xFoul'])
    .sort_values('skill', ascending=False)
)
track_players = player_xfoul_full.head(6).index.tolist()

fig, axes = plt.subplots(1, 2, figsize=(16, 6))
ax = axes[0]
for pname in track_players:
    psub = model_df[model_df['player.name']==pname].copy()
    if len(psub) < 20: continue
    mw_fws = psub.groupby('match_week').agg(actual=('foul_won','sum'), xf=('xFoul','sum')).assign(fws=lambda d: d['actual']-d['xf'])
    rolling = mw_fws['fws'].rolling(5, min_periods=2).mean()
    ax.plot(rolling.index, rolling.values, label=pname.split()[-1], lw=1.5, alpha=0.8)
ax.axhline(0, color='black', lw=0.8, ls='--', alpha=0.5)
ax.set(xlabel='Match Week', ylabel='Rolling 5-MW FWS', title='Foul-Winning Skill Over the Season\n(5-matchweek rolling average)')
ax.legend(fontsize=8)

ax = axes[1]
first_half = (model_df[model_df['match_week']<=19]
              .groupby('player.name').agg(actual=('foul_won','sum'), xf=('xFoul','sum'), n=('foul_won','count'))
              .query('n>=30').assign(fws_h1=lambda d: d['actual']-d['xf']))
second_half = (model_df[model_df['match_week']>19]
               .groupby('player.name').agg(actual=('foul_won','sum'), xf=('xFoul','sum'), n=('foul_won','count'))
               .query('n>=30').assign(fws_h2=lambda d: d['actual']-d['xf']))
split_df = first_half[['fws_h1']].merge(second_half[['fws_h2']], left_index=True, right_index=True)
r, p_val = pearsonr(split_df['fws_h1'], split_df['fws_h2'])

ax.scatter(split_df['fws_h1'], split_df['fws_h2'], alpha=0.5, color=C['accent2'], s=40, edgecolors='white')
z = np.polyfit(split_df['fws_h1'], split_df['fws_h2'], 1)
xline = np.linspace(split_df['fws_h1'].min(), split_df['fws_h1'].max(), 100)
ax.plot(xline, np.polyval(z, xline), color=C['accent1'], lw=2, label=f'r={r:.3f}, p={p_val:.3f}')
ax.axhline(0, color='grey', ls='--', alpha=0.4); ax.axvline(0, color='grey', ls='--', alpha=0.4)
ax.set(xlabel='FWS — First Half (MW 1-19)', ylabel='FWS — Second Half (MW 20-38)',
       title=f'FWS Stability: 1st Half vs 2nd Half\n(r = {r:.3f}, p = {p_val:.3f})')
ax.legend()
for _, row in split_df.nlargest(3, 'fws_h1').iterrows():
    ax.annotate(row.name.split()[-1], (row['fws_h1'], row['fws_h2']), fontsize=7, fontweight='bold')
for _, row in split_df.nsmallest(3, 'fws_h1').iterrows():
    ax.annotate(row.name.split()[-1], (row['fws_h1'], row['fws_h2']), fontsize=7, fontweight='bold')

fig.suptitle('Season Arc — Is Foul-Winning Skill Stable?', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('v3_fig_season_arc.png')
plt.close()
print(f'  Split-half FWS correlation: r={r:.3f}, p={p_val:.4f}')
print('  ✓ v3_fig_season_arc saved')

# ─────────────────────────────────────────────────────────────────────────────
# OVERVIEW FIGURE (updated stats)
# ─────────────────────────────────────────────────────────────────────────────
print('▶ Regenerating overview dashboard...')
fig = plt.figure(figsize=(18, 10))
gs2 = gridspec.GridSpec(2, 3, figure=fig, hspace=0.35, wspace=0.30)

type_counts = events['type.name'].value_counts()
ax1 = fig.add_subplot(gs2[0, 0])
top15 = type_counts.head(15)
colors_ev = [C['accent1'] if t in ['Foul Won','Foul Committed'] else C['accent2'] for t in top15.index]
top15.plot(kind='barh', ax=ax1, color=colors_ev)
ax1.invert_yaxis(); ax1.set_title('Event Type Distribution'); ax1.set_xlabel('Count')
for i, (idx, v) in enumerate(top15.items()):
    ax1.text(v + top15.max()*0.01, i, f'{v:,}', va='center', fontsize=7)

ax2 = fig.add_subplot(gs2[0, 1])
sizes = [len(entry_events)-entry_events['foul_won'].sum(), entry_events['foul_won'].sum()]
wedges, texts, autotexts = ax2.pie(
    sizes, labels=['No Foul\nWon','Foul\nWon'], colors=[C['accent2'],C['accent1']],
    autopct='%1.1f%%', startangle=90, explode=(0,0.08), textprops={'fontsize':11})
autotexts[1].set_fontweight('bold')
ax2.set_title(f'Target Distribution (n={len(entry_events):,})')

ax3 = fig.add_subplot(gs2[0, 2])
et_summary = entry_events.groupby('type.name')['foul_won'].agg(['mean','count']).sort_values('mean')
x_pos2 = np.arange(len(et_summary))
bars = ax3.bar(x_pos2, et_summary['mean']*100, color=[C['accent2'],C['accent1']], width=0.5)
ax3.set_xticks(x_pos2); ax3.set_xticklabels(et_summary.index, fontsize=10)
ax3.set_ylabel('Foul Win Rate (%)'); ax3.set_title('Ball Receipt vs Recovery')
for bar, (_, row) in zip(bars, et_summary.iterrows()):
    ax3.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.2,
             f'{row["mean"]*100:.1f}%\nn={int(row["count"]):,}', ha='center', fontsize=9, fontweight='bold')

ax4 = fig.add_subplot(gs2[1, 0])
mw_rates = entry_events.groupby('match_week')['foul_won'].agg(['mean','count'])
ax4.bar(mw_rates.index, mw_rates['mean']*100, color=C['accent2'], alpha=0.7)
z2 = np.polyfit(mw_rates.index, mw_rates['mean']*100, 2)
x_smooth = np.linspace(mw_rates.index.min(), mw_rates.index.max(), 100)
ax4.plot(x_smooth, np.poly1d(z2)(x_smooth), color=C['accent1'], lw=2, label='Trend')
ax4.set(xlabel='Match Week', ylabel='Foul Win Rate (%)', title='Seasonal Foul Trend'); ax4.legend()

ax5 = fig.add_subplot(gs2[1, 1])
entry_events['minute_bin'] = (entry_events['minute']//5)*5
min_rates = entry_events.groupby('minute_bin')['foul_won'].mean()*100
ax5.fill_between(min_rates.index, min_rates.values, alpha=0.3, color=C['accent2'])
ax5.plot(min_rates.index, min_rates.values, color=C['accent2'], lw=2)
ax5.axvline(45, color=C['accent1'], ls='--', alpha=0.6, label='Half-time')
ax5.set(xlabel='Minute', ylabel='Foul Win Rate (%)', title='Temporal Foul Pattern'); ax5.legend()

ax6 = fig.add_subplot(gs2[1, 2])
ax6.axis('off')
stats_text = [
    f"{'Season:':<22} 2015-16 EPL",
    f"{'Matches:':<22} {len(matches)}",
    f"{'Total Events:':<22} {events.shape[0]:,}",
    f"{'Unique Players:':<22} {events['player.id'].nunique():,}",
    f"{'Possession Chains:':<22} {len(entry_events):,}",
    f"{'Fouls Won:':<22} {entry_events['foul_won'].sum():,}",
    f"{'Base Rate:':<22} {entry_events['foul_won'].mean()*100:.2f}%",
    f"{'Features:':<22} {len(FEATURES_CLEAN)}",
    f"{'Best Model AUC:':<22} {holdout_results['LightGBM']['auc']:.3f}",
    f"{'Calibrated Brier:':<22} {brier_cal:.4f}",
]
ax6.text(0.05, 0.95, '\n'.join(stats_text), transform=ax6.transAxes,
         fontsize=11, verticalalignment='top', fontfamily='monospace',
         bbox=dict(boxstyle='round,pad=0.5', facecolor=C['light'], alpha=0.8))
ax6.set_title('Dataset Summary', fontsize=13, pad=10)

fig.suptitle('2015-16 EPL Foul-Winning Analysis — Data Overview', fontsize=16, fontweight='bold', y=1.01)
plt.savefig('v2_fig01_overview.png')
plt.close()
print('  ✓ v2_fig01_overview saved')

# ─────────────────────────────────────────────────────────────────────────────
# PRECEDING EVENTS (for results JSON)
# ─────────────────────────────────────────────────────────────────────────────
print('▶ Computing preceding event stats...')
foul_events = events[events['type.name'] == 'Foul Won'].copy()
foul_events = foul_events[['match_id','possession','index','x','y']].rename(
    columns={'index':'foul_index','x':'foul_x','y':'foul_y'})
preceding_types = []
for _, foul in foul_events.iterrows():
    chain_ev = events[(events['match_id']==foul['match_id']) &
                      (events['possession']==foul['possession']) &
                      (events['index'] < foul['foul_index'])]
    if len(chain_ev) > 0:
        preceding_types.append(chain_ev.iloc[-1]['type.name'])
from collections import Counter
prec_counts = dict(Counter(preceding_types).most_common(10))

# ─────────────────────────────────────────────────────────────────────────────
# SAVE results_data_v3.json
# ─────────────────────────────────────────────────────────────────────────────
print('▶ Saving results_data_v3.json...')

# Ablation / leakage values from crash log
abl_leaky_auc   = 0.8284
abl_clean_auc   = 0.8210
abl_no_chain_auc= 0.6061
abl_clean_ap    = 0.4328
abl_no_chain_ap = 0.1827

results_v3 = {
    'events_shape':        list(events.shape),
    'matches_shape':       list(matches.shape),
    'n_unique_players':    int(events['player.id'].nunique()),
    'n_entries':           int(len(entry_events)),
    'n_foul_won':          int(entry_events['foul_won'].sum()),
    'foul_rate':           float(entry_events['foul_won'].mean()),
    'avg_chain_length':    float(entry_events['chain_length'].mean()),
    'features_clean':      FEATURES_CLEAN,
    'features_no_chain':   FEATURES_NO_CHAIN,
    'n_features':          len(FEATURES_CLEAN),
    'model_dataset_shape': list(model_df[FEATURES_CLEAN].shape),
    'positive_rate':       float(y.mean()),
    'cv_results':          cv_results,
    'holdout_results':     {k:{kk:float(vv) for kk,vv in v.items()} for k,v in holdout_results.items()},
    'temporal_split':      {'train': int(Xtr.shape[0]), 'test': int(Xte.shape[0])},
    'ablation': {
        'leaky_auc':       float(abl_leaky_auc),
        'clean_auc':       float(abl_clean_auc),
        'no_chain_auc':    float(abl_no_chain_auc),
        'clean_ap':        float(abl_clean_ap),
        'no_chain_ap':     float(abl_no_chain_ap),
    },
    'calibration': {
        'brier_uncal':     float(brier_uncal),
        'brier_cal':       float(brier_cal),
        'logloss_uncal':   float(ll_uncal),
        'logloss_cal':     float(ll_cal),
        'auc_cal':         float(auc_cal),
    },
    'top_players':    player_xfoul.head(15)[['player.name','actual','xFoul','skill','n']].to_dict('records'),
    'bottom_players': player_xfoul.tail(10)[['player.name','actual','xFoul','skill','n']].to_dict('records'),
    'team_xfoul':     team_xfoul.reset_index().to_dict('records'),
    'cluster_labels': cluster_labels,
    'cluster_sizes':  player_profiles['profile'].value_counts().to_dict(),
    'fws_split_half_r': float(r),
    'fws_split_half_p': float(p_val),
    'preceding_events': prec_counts,
    'pressure_rates': {
        'no_pressure':    float(df[df['under_pressure_flag']==0]['foul_won'].mean()*100),
        'under_pressure': float(df[df['under_pressure_flag']==1]['foul_won'].mean()*100),
    },
}

with open('results_data_v3.json', 'w') as f:
    json.dump(results_v3, f, indent=2, default=str)
print('  ✓ results_data_v3.json saved')

figs = sorted([f for f in os.listdir('.') if (f.startswith('v2_') or f.startswith('v3_')) and f.endswith('.png')])
print(f'\n✓ All figures ({len(figs)}): {figs}')
print('\nNow run: python3 build_notebook_v3.py')
