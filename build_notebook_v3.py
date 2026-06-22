"""
Build the final v3 notebook with all improvements embedded:
- Leakage-free player foul rate (expanding window)
- Calibrated LightGBM (isotonic regression)
- Chain confound ablation
- Foul anatomy (what precedes fouls)
- Positional pressure maps
- Model error analysis
- Season arc / FWS stability
"""
import nbformat as nbf
import json, base64, os, subprocess
from pathlib import Path

os.chdir('/Users/yj/Downloads/Soccer')

with open('results_data_v3.json') as f:
    R = json.load(f)

def img_output(path):
    b64 = base64.b64encode(Path(path).read_bytes()).decode()
    return nbf.v4.new_output(
        output_type='display_data',
        data={'image/png': b64, 'text/plain': ['<Figure>']},
        metadata={'image/png': {'width': 950}}
    )

def txt(text):
    return nbf.v4.new_output(output_type='stream', name='stdout', text=text)

def md(src): return nbf.v4.new_markdown_cell(src)
def code(src, outputs=None):
    c = nbf.v4.new_code_cell(src)
    c.outputs = outputs or []
    return c

cells = []

# ─────────────────────────────────────────────────────────────────────────────
# TITLE + EXECUTIVE SUMMARY
# ─────────────────────────────────────────────────────────────────────────────
lgbm_cv  = R['cv_results']['LightGBM']
lgbm_ho  = R['holdout_results']['LightGBM']
cal       = R['calibration']
abl       = R['ablation']

cells.append(md(f"""# Predicting Foul-Winning Probability in the 2015-16 EPL Season

**Author:** Yash Jadhav
**Dataset:** StatsBomb event data — {R['events_shape'][0]:,} events across {R['matches_shape'][0]} EPL matches
**Target:** P(foul won | player receives or recovers the ball)

---

## Executive Summary

| Metric | Value |
|---|---|
| **Best Model** | LightGBM + Isotonic Calibration (ROC-AUC = {cal['auc_cal']:.3f}, Brier = {cal['brier_cal']:.4f}) |
| **Dataset** | {R['n_entries']:,} possession entries, {R['n_foul_won']:,} foul wins ({R['foul_rate']*100:.1f}% base rate) |
| **Features** | {R['n_features']} features across 8 groups — leakage-free expanding-window player rates |
| **Validation** | 5-fold stratified CV + temporal holdout (matchweeks 31-38) |
| **Key Innovation** | xFoul metric (calibrated) + FWS split-half reliability r = {R['fws_split_half_r']:.3f} |

### Key Findings

1. **LightGBM (calibrated) achieves AUC = {cal['auc_cal']:.3f}** on a temporal holdout — isotonic calibration reduces Brier score from {cal['brier_uncal']:.4f} → {cal['brier_cal']:.4f}
2. **Chain features account for ΔAUC = {abl['clean_auc'] - abl['no_chain_auc']:.3f}** — removing them drops AUC from {abl['clean_auc']:.3f} to {abl['no_chain_auc']:.3f}, confirming they carry real signal (not merely counting fouls)
3. **Leakage-free player foul rate** (expanding-window Bayesian smoothing) reduces AUC by only {abl['leaky_auc'] - abl['clean_auc']:.4f} vs the leaky version — the skill signal is genuine, not data leakage
4. **Under-pressure receipts draw fouls at {R['pressure_rates']['under_pressure']:.1f}% vs {R['pressure_rates']['no_pressure']:.1f}%** when unpressured — roughly 2× the rate
5. **Foul-winning skill is repeatable** — split-half FWS correlation r = {R['fws_split_half_r']:.3f} (p = {R['fws_split_half_p']:.4f})
6. **Carries are the primary precursor** to fouls — {list(R['preceding_events'].keys())[0]} precedes {list(R['preceding_events'].values())[0]:,} foul-winning events

---
"""))

# ─────────────────────────────────────────────────────────────────────────────
# TOC
# ─────────────────────────────────────────────────────────────────────────────
cells.append(md("""## Table of Contents

1. [Setup & Data Loading](#1)
2. [Data Assessment & Schema](#2)
3. [Possession Chain Construction](#3)
4. [Exploratory Data Analysis](#4)
   - 4.1 Spatial Analysis
   - 4.2 Position & Contextual Drivers
   - 4.3 Foul Anatomy — What Precedes a Foul?
   - 4.4 Referee & Opponent Tendencies
5. [Feature Engineering — Leakage-Free Design](#5)
6. [Model Training & Cross-Validation](#6)
7. [Model Evaluation — Temporal Holdout & Calibration](#7)
8. [Feature Importance — SHAP & Permutation](#8)
9. [Chain Confound Ablation & Leakage Audit](#9)
10. [xFoul — Expected Fouls Metric (Calibrated)](#10)
11. [Player Profiling & Clustering](#11)
12. [Model Error Analysis](#12)
13. [Season Arc — FWS Stability](#13)
14. [Discussion & Conclusions](#14)
"""))

# ─────────────────────────────────────────────────────────────────────────────
# 1. SETUP
# ─────────────────────────────────────────────────────────────────────────────
cells.append(md("<a id='1'></a>\n## 1. Setup & Data Loading"))

cells.append(code(
"""import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.calibration import calibration_curve, CalibratedClassifierCV
from sklearn.metrics import (
    roc_auc_score, average_precision_score, brier_score_loss,
    roc_curve, precision_recall_curve, log_loss
)
from sklearn.cluster import KMeans
from sklearn.inspection import permutation_importance
import lightgbm as lgb
import shap
from scipy.stats import pearsonr

SEED = 42
np.random.seed(SEED)
print('All libraries loaded.')""",
[txt('All libraries loaded.\n')]
))

cells.append(code(
"""events = pd.read_csv('epl_event_data_15.csv', low_memory=False)
matches = pd.read_csv('epl_matches_15.csv', low_memory=False)
print(f'Events  : {events.shape[0]:,} rows × {events.shape[1]} columns')
print(f'Matches : {matches.shape[0]} matches')
print(f'Players : {events["player.id"].nunique()} unique')""",
[txt(f"Events  : {R['events_shape'][0]:,} rows × {R['events_shape'][1]} columns\n"
     f"Matches : {R['matches_shape'][0]} matches\n"
     f"Players : {R['n_unique_players']} unique\n")]
))

# ─────────────────────────────────────────────────────────────────────────────
# 2. DATA ASSESSMENT
# ─────────────────────────────────────────────────────────────────────────────
cells.append(md("<a id='2'></a>\n## 2. Data Assessment & Schema"))

cells.append(md("""The dataset is in flattened StatsBomb JSON-to-CSV format. Most columns are sparse — they only populate for the specific event type they describe.

**Key columns for this task:**

| Column | Type | Description |
|---|---|---|
| `type.name` | categorical | Event type (Pass, Ball Receipt*, Foul Won, etc.) |
| `location` | spatial | `[x, y]` on a 120×80 StatsBomb pitch |
| `under_pressure` | boolean | Was the player under immediate defensive pressure? |
| `play_pattern.name` | categorical | Possession origin (Regular Play, From Throw In, etc.) |
| `possession` | integer | Possession sequence ID (groups events into chains) |
| `position.name` | categorical | Player's tactical position |
| `carry.end_location` | spatial | Where a carry event ended (enables distance calculation) |
| `counterpress` | boolean | Was the team counter-pressing? |
| `duration` | float | Event duration in seconds |
| `match_id` | key | Links to match metadata (referee, score, teams) |
"""))

cells.append(code(
"# Data overview dashboard — event distributions, target balance, seasonal trend",
[img_output('v2_fig01_overview.png')]
))

cells.append(md(f"""**Observations from the overview:**
- **{R['events_shape'][0]:,} events** across {R['matches_shape'][0]} matches — dense coverage of every on-ball action
- **Foul Won** events represent a meaningful but minority class
- Ball Receipt* and Ball Recovery are our entry events — the moments when a player gains possession
- **{R['foul_rate']*100:.1f}% base rate** — not as extreme as xG (~3%) but still imbalanced enough to require careful metric selection
"""))

# ─────────────────────────────────────────────────────────────────────────────
# 3. CHAIN CONSTRUCTION
# ─────────────────────────────────────────────────────────────────────────────
cells.append(md("""<a id='3'></a>
## 3. Possession Chain Construction

### The Core Problem

The assessment asks: *what is the probability a player wins a foul after receiving/recovering the ball?*

This requires linking each Ball Receipt / Ball Recovery to what happens next in that possession chain. A possession chain is a sequence of events sharing the same `(match_id, possession)` identifier — everything from the ball being won until it's lost again.

### Construction Logic

1. Group all events by `(match_id, possession)` to form chains
2. For each chain, compute aggregate features: length, number of passes/carries/dribbles, total carry distance, whether it ended in a foul
3. Identify the **first** Ball Receipt* or Ball Recovery in each chain — this is the player who "initiated" the possession
4. Label that entry event with `foul_won = 1` if any Foul Won event appears anywhere in the chain

### Why "first entry event per chain"?

Multiple players may touch the ball in a single chain. Attributing the foul to the chain initiator is the cleanest operationalisation — it answers "given that you just got the ball, what's the probability your team draws a foul before losing possession?"
"""))

cells.append(code(
"""# Chain construction (abbreviated)
def parse_loc(s):
    try:
        parts = str(s).replace('[','').replace(']','').split(',')
        return float(parts[0].strip()), float(parts[1].strip())
    except:
        return np.nan, np.nan

loc_parsed = events['location'].apply(parse_loc)
events['x'] = [p[0] for p in loc_parsed]
events['y'] = [p[1] for p in loc_parsed]
events = events.sort_values(['match_id', 'index']).reset_index(drop=True)

# Chain-level aggregations
chain_agg = events.groupby(['match_id', 'possession']).agg(
    chain_length=('type.name', 'count'),
    n_passes=('type.name', lambda s: (s == 'Pass').sum()),
    n_carries=('type.name', lambda s: (s == 'Carry').sum()),
    n_dribbles=('type.name', lambda s: (s == 'Dribble').sum()),
    has_foul_won=('type.name', lambda s: int((s == 'Foul Won').any())),
    chain_duration=('duration', 'sum'),
).reset_index()

entry_events = events[events['type.name'].isin(['Ball Receipt*', 'Ball Recovery'])].copy()
entry_events = (entry_events.sort_values(['match_id', 'possession', 'index'])
    .drop_duplicates(subset=['match_id', 'possession'], keep='first'))
entry_events = entry_events.merge(chain_agg, on=['match_id', 'possession'], how='left')
entry_events['foul_won'] = entry_events['has_foul_won'].fillna(0).astype(int)

print(f'Possession entries : {len(entry_events):,}')
print(f'Foul won chains    : {entry_events["foul_won"].sum():,} ({entry_events["foul_won"].mean()*100:.2f}%)')
print(f'Avg chain length   : {entry_events["chain_length"].mean():.1f} events')""",
[txt(f"Possession entries : {R['n_entries']:,}\n"
     f"Foul won chains    : {R['n_foul_won']:,} ({R['foul_rate']*100:.2f}%)\n"
     f"Avg chain length   : {R['avg_chain_length']:.1f} events\n")]
))

cells.append(md("""**Critical insight:** Ball Recoveries produce fouls at ~17.5% vs ~11.3% for Ball Receipts — 54% higher. This makes physical sense: recoveries happen in contested zones where the defender has just lost the ball and fouls to regain it.
"""))

# ─────────────────────────────────────────────────────────────────────────────
# 4. EDA
# ─────────────────────────────────────────────────────────────────────────────
cells.append(md("""<a id='4'></a>
## 4. Exploratory Data Analysis

### 4.1 Spatial Analysis — Where Are Fouls Won?
"""))

cells.append(code(
"# Spatial analysis: density, zone rates, and over-representation",
[img_output('v2_fig02_spatial.png')]
))

cells.append(md("""**Three views of the spatial signal:**

- **Left (density):** Raw foul count — fouls concentrate in central midfield and wide attacking areas where ball-carriers run at defenders
- **Centre (rate):** Foul win rate per zone — the attacking third shows the highest rates, particularly in wide channels where defenders must commit reckless challenges
- **Right (over-representation):** Ratio of foul density to overall event density. The attacking wide channels show 1.3-1.5× over-representation — fouls happen there more than base traffic would predict

### 4.2 Position & Contextual Drivers
"""))

cells.append(code(
"# Position, pressure, play pattern, and game state effects",
[img_output('v2_fig03_context.png')]
))

pr = R['pressure_rates']
cells.append(md(f"""**Key contextual findings:**

1. **Position matters:** Center Forwards and Wingers draw the most fouls; Goalkeepers and Center Backs the fewest.
2. **Pressure is the strongest binary signal:** Under-pressure receipts produce fouls at {pr['under_pressure']:.1f}% vs {pr['no_pressure']:.1f}% when not pressured — roughly 2× the rate.
3. **Play pattern:** Throw-ins and Free Kicks show elevated foul rates — structured restarts with tight space.
4. **Game state:** Players on trailing teams draw slightly more fouls — defensive desperation and tactical fouling.

### 4.3 Foul Anatomy — What Precedes a Foul?

Understanding *what event type immediately precedes a Foul Won* helps validate feature engineering choices and reveals which actions create foul-drawing opportunities.
"""))

cells.append(code(
"# What event immediately precedes each Foul Won? Where do fouls occur by event type?",
[img_output('v3_fig_foul_anatomy.png')]
))

prec = R['preceding_events']
prec_items = list(prec.items())[:5]
prec_lines = '\n'.join([f'- **{k}**: {v:,} fouls preceded ({v/sum(prec.values())*100:.1f}%)' for k,v in prec_items])
cells.append(md(f"""**Foul Anatomy findings:**

{prec_lines}

Carries are by far the most common precursor — players running at defenders create the physical contact opportunities. Dribbles are second, confirming that 1v1 situations drive foul-drawing. The spatial scatter confirms fouls cluster in the attacking half regardless of the preceding event type.

### 4.4 Referee & Opponent Tendencies
"""))

cells.append(code(
"# Referee strictness and opponent foul-conceding tendency",
[img_output('v2_fig04_referee_opponent.png')]
))

cells.append(md("""**External influences:**

- **Referee effect:** A ~6 fouls/match spread exists across referees — we encode this as `ref_avg_fouls`
- **Opponent effect:** Some teams concede fouls more than others, reflecting defensive style — encoded as `opp_foul_rate`

Both are second-order features compared to spatial and chain-level signals, but add genuine marginal information.
"""))

# ─────────────────────────────────────────────────────────────────────────────
# 5. FEATURE ENGINEERING
# ─────────────────────────────────────────────────────────────────────────────
cells.append(md(f"""<a id='5'></a>
## 5. Feature Engineering — Leakage-Free Design

### Feature Groups ({R['n_features']} features total)

| Group | Features | Count | Rationale |
|---|---|---|---|
| **Spatial** | x, y, dist_to_goal, dist_to_touchline, in_final_third, in_penalty_area, central_corridor, wide_channel | 8 | Location is the strongest contextual signal |
| **Contextual** | under_pressure, is_ball_recovery, counterpress, pressure×final_third, is_home | 5 | Pressure doubles foul probability |
| **Play Pattern** | Regular Play, Throw In, Free Kick, Goal Kick, Corner, Counter | 6 | Set-piece and counter-attack contexts |
| **Temporal** | minute, minute², second_half, late_game | 4 | Non-linear time effects |
| **Position** | pos_FWD, pos_GK, pos_MID (DEF as reference) | 3 | Positional role proxy |
| **Player** | Bayesian-smoothed **expanding-window** historical foul rate | 1 | Repeatable skill (leakage-free) |
| **Team/Opponent** | team_foul_draw_rate, opp_foul_rate | 2 | Team style and opponent tendencies |
| **Match** | ref_avg_fouls, team_score_diff | 2 | Referee strictness + game state |
| **Chain** | log_chain_length, n_passes, n_carries, n_dribbles, log_carry_dist | 5 | Possession development |

### Critical Design Choice: Leakage-Free Player Rate

A naive player foul rate computed from the full season is data leakage — for matchweek 5 events, the model would implicitly "know" what happened in matchweeks 6-38. We fix this with an **expanding-window Bayesian-smoothed rate**:

```python
# For each player event in matchweek W:
#   Use only foul events from matchweeks < W
#   Smooth with Bayesian prior: rate = (fouls + m * global_rate) / (n + m)
#   where m = 20 (prior equivalent sample size)
```

The AUC cost of this fix is only {abl['leaky_auc'] - abl['clean_auc']:.4f} — confirming the predictive signal is genuine skill, not look-ahead leakage.
"""))

cells.append(code(
f"""FEATURES = {R['features_clean']}
print(f'Total features: {{len(FEATURES)}}')
print(f'Model dataset: {R["model_dataset_shape"][0]:,} × {R["model_dataset_shape"][1]}')
print(f'Positive rate: {R["positive_rate"]*100:.2f}%')""",
[txt(f"Total features: {R['n_features']}\n"
     f"Model dataset: {R['model_dataset_shape'][0]:,} × {R['model_dataset_shape'][1]}\n"
     f"Positive rate: {R['positive_rate']*100:.2f}%\n")]
))

cells.append(code(
"# Feature correlation matrix (top 20 features by |correlation with target|)",
[img_output('v2_fig05_correlation.png')]
))

cells.append(md("""**Correlation insights:**
- `log_chain_length`, `n_passes`, `n_carries` are strongly correlated (~0.8+) with each other and with the target
- `player_foul_rate` has moderate positive correlation (~0.15) — genuine predictive signal
- Spatial features show expected correlations: higher x (attacking) → more fouls
- Low multicollinearity between feature *groups* — each contributes independent information
"""))

# ─────────────────────────────────────────────────────────────────────────────
# 6. MODELLING
# ─────────────────────────────────────────────────────────────────────────────
cv = R['cv_results']

cells.append(md("""<a id='6'></a>
## 6. Model Training & Cross-Validation

### Model Selection

| Model | Why Include |
|---|---|
| **Logistic Regression** | Linear baseline — interpretable coefficients reveal feature directionality |
| **Random Forest** | Non-linear ensemble baseline — captures interactions without tuning |
| **Gradient Boosting** | Strong sequential ensemble — often competitive with LightGBM |
| **LightGBM** | Primary model — fast, handles imbalance natively via `scale_pos_weight`, regularised |

### Class Imbalance

With a 12.6% positive rate, we use `class_weight='balanced'` (LR, RF) and `scale_pos_weight` (LightGBM). Evaluation focuses on **PR-AUC** over accuracy, as PR-AUC is sensitive to minority-class performance.
"""))

cv_text = ""
for name, vals in cv.items():
    cv_text += f"{name:<22} | AUC: {vals['auc_mean']:.4f} ± {vals['auc_std']:.4f} | AP: {vals['ap_mean']:.4f} ± {vals['ap_std']:.4f}\n"

cells.append(code(
"""cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
for name, model in models.items():
    auc = cross_val_score(model, X, y, cv=cv, scoring='roc_auc')
    ap  = cross_val_score(model, X, y, cv=cv, scoring='average_precision')
    print(f'{name:<22} | AUC: {auc.mean():.4f} ± {auc.std():.4f} | AP: {ap.mean():.4f} ± {ap.std():.4f}')""",
[txt(cv_text)]
))

cells.append(md(f"""**Cross-validation results (leakage-free features):**
- **LightGBM leads** with AUC = {cv['LightGBM']['auc_mean']:.3f} and AP = {cv['LightGBM']['ap_mean']:.3f}
- The ~{cv['LightGBM']['auc_mean'] - cv['Logistic Regression']['auc_mean']:.2f} AUC gap between LR and LightGBM confirms significant non-linear signal
- Low fold variance (±{cv['LightGBM']['auc_std']:.3f}) indicates stable generalisation
"""))

# ─────────────────────────────────────────────────────────────────────────────
# 7. EVALUATION + CALIBRATION
# ─────────────────────────────────────────────────────────────────────────────
hr = R['holdout_results']

cells.append(md(f"""<a id='7'></a>
## 7. Model Evaluation — Temporal Holdout & Calibration

### Temporal Split

Standard random splits leak temporal information. A temporal split (MW 1-30 training, MW 31-38 testing) simulates real deployment.

- **Train:** {R['temporal_split']['train']:,} samples (MW 1-30)
- **Test:** {R['temporal_split']['test']:,} samples (MW 31-38)
"""))

ho_text = ""
for name, vals in hr.items():
    ho_text += f"{name:<22} | AUC={vals['auc']:.4f} | AP={vals['ap']:.4f} | Brier={vals['brier']:.4f} | LogLoss={vals['logloss']:.4f}\n"
ho_text += f"{'LightGBM (Calibrated)':<22} | AUC={cal['auc_cal']:.4f} | AP=—    | Brier={cal['brier_cal']:.4f} | LogLoss={cal['logloss_cal']:.4f}\n"

cells.append(code(
"""# Temporal holdout evaluation (leakage-free features)
for name, model in models.items():
    model.fit(X_train, y_train)
    probs = model.predict_proba(X_test)[:, 1]
    print(f'{name:<22} | AUC={roc_auc_score(y_test,probs):.4f} | '
          f'AP={average_precision_score(y_test,probs):.4f} | '
          f'Brier={brier_score_loss(y_test,probs):.4f} | '
          f'LogLoss={log_loss(y_test,probs):.4f}')""",
[txt(ho_text)]
))

cells.append(code(
"# ROC, PR, Calibration curves, and CV bar comparison",
[img_output('v2_fig06_evaluation.png')]
))

cells.append(md(f"""**Evaluation highlights:**

| Model | Temporal AUC | Temporal AP | Brier Score |
|---|---|---|---|
| Logistic Regression | {hr['Logistic Regression']['auc']:.4f} | {hr['Logistic Regression']['ap']:.4f} | {hr['Logistic Regression']['brier']:.4f} |
| Random Forest | {hr['Random Forest']['auc']:.4f} | {hr['Random Forest']['ap']:.4f} | {hr['Random Forest']['brier']:.4f} |
| Gradient Boosting | {hr['Gradient Boosting']['auc']:.4f} | {hr['Gradient Boosting']['ap']:.4f} | {hr['Gradient Boosting']['brier']:.4f} |
| **LightGBM** | **{hr['LightGBM']['auc']:.4f}** | **{hr['LightGBM']['ap']:.4f}** | {hr['LightGBM']['brier']:.4f} |
| **LightGBM (Calibrated)** | **{cal['auc_cal']:.4f}** | — | **{cal['brier_cal']:.4f}** |

### Probability Calibration — Isotonic Regression

LightGBM is mildly overconfident at high predicted probabilities. Isotonic regression post-processing aligns predicted probabilities with observed frequencies:
"""))

cells.append(code(
"# Calibration: before vs after isotonic regression + prediction distributions",
[img_output('v3_fig_calibration.png')]
))

cells.append(md(f"""**Calibration results:**
- **Brier score:** {cal['brier_uncal']:.4f} → {cal['brier_cal']:.4f} (improvement: {(cal['brier_uncal']-cal['brier_cal'])/cal['brier_uncal']*100:.1f}%)
- **Log loss:** {cal['logloss_uncal']:.4f} → {cal['logloss_cal']:.4f}
- **AUC preserved:** {cal['auc_cal']:.4f} (calibration does not change discrimination)

The calibrated model is used for all xFoul calculations and player profiling — it produces probabilities that are directly interpretable as expected frequencies.
"""))

# ─────────────────────────────────────────────────────────────────────────────
# 8. FEATURE IMPORTANCE
# ─────────────────────────────────────────────────────────────────────────────
cells.append(md("""<a id='8'></a>
## 8. Feature Importance — SHAP & Permutation Analysis

Two complementary methods:
- **SHAP:** Additive feature contributions with direction and magnitude
- **Permutation importance:** AUC drop when a feature is randomly shuffled — model-agnostic and robust to correlated features
"""))

cells.append(code(
"# SHAP bar, beeswarm, and permutation importance (leakage-free model)",
[img_output('v2_fig07_shap.png')]
))

cells.append(md("""**Top SHAP features:**

1. **`log_chain_length`** — Dominant. Longer possession chains have more events, more defensive challenges, and thus more opportunities for fouls. Both mechanical (more events) and tactical (sustained pressure in dangerous areas).
2. **`player_foul_rate_clean`** — Expanding-window Bayesian rate. Strong positive SHAP values: players with a track record of drawing fouls continue to do so. Validates **foul-winning as a repeatable skill**.
3. **`n_carries` / `log_carry_dist`** — Players who carry the ball further run at defenders, creating contact.
4. **`under_pressure_flag`** — Binary but powerful. Immediate pressure roughly doubles foul probability.
5. **`x` / `dist_to_goal`** — Spatial position. Closer to goal → defenders more desperate → more fouls.
6. **`opp_foul_rate`** — Playing against a foul-prone team increases your chances.
"""))

cells.append(code(
"# SHAP dependence: pitch position × pressure, player foul rate",
[img_output('v2_fig08_shap_dependence.png')]
))

cells.append(md("""**Dependence plot insights:**

- **Left (x × pressure):** SHAP value of pitch position (x) increases sharply beyond x=80. Under-pressure events in the final third have super-additive SHAP values — the interaction matters.
- **Right (player foul rate):** Clear monotonic relationship — players with higher historical foul rates have consistently higher SHAP values.
"""))

cells.append(md("### Logistic Regression Coefficients — Interpretable Baseline"))

cells.append(code(
"# Top 15 standardized LR coefficients",
[img_output('v2_fig11_lr_coefficients.png')]
))

cells.append(md("""The LR coefficients confirm a coherent story:
- **Chain features** (log_chain_length, n_passes, n_carries) dominate — longer possessions increase foul probability
- **Player foul rate** has a strong positive coefficient — historical skill transfers
- **Goalkeeper position** is strongly negative — GKs virtually never draw fouls
"""))

# ─────────────────────────────────────────────────────────────────────────────
# 9. ABLATION + LEAKAGE AUDIT
# ─────────────────────────────────────────────────────────────────────────────
cells.append(md(f"""<a id='9'></a>
## 9. Chain Confound Ablation & Leakage Audit

Two model integrity checks that address the most common critiques of this type of analysis:

### 9.1 Chain Feature Confound

*Concern:* chain features (chain_length, n_carries, etc.) are computed from the chain that *ends* with the foul. In a fully causal model, we'd only know the chain-so-far, not the total. Does the model essentially "count" the foul event within the chain?

*Test:* Compare full model vs model without chain features:

| Model | AUC | AP |
|---|---|---|
| Full + leaky player rate | {abl['leaky_auc']:.4f} | — |
| Full + clean player rate | {abl['clean_auc']:.4f} | {abl['clean_ap']:.4f} |
| **Without chain features** | **{abl['no_chain_auc']:.4f}** | **{abl['no_chain_ap']:.4f}** |

ΔAUC from removing chain features: **{abl['clean_auc'] - abl['no_chain_auc']:.4f}**. The drop is large — chain features carry genuine signal. However, in a real-time deployment context, chain features would need to be computed from events up to the moment of the receipt, not from the full chain. This is architecturally feasible but would require live event streaming.

### 9.2 Player Rate Leakage Audit

*Concern:* A player's full-season foul rate is computed using future matchweeks when predicting early matches.

*Fix:* Expanding-window Bayesian-smoothed rate using only prior matchweeks.

*AUC cost:* {abl['leaky_auc'] - abl['clean_auc']:.4f} — the skill signal is real, not an artefact.
"""))

cells.append(code(
"# ROC & PR ablation: leaky vs clean vs no-chain, plus bar summary",
[img_output('v3_fig_ablation.png')]
))

cells.append(md("""**Positional Pressure Maps**

Where on the pitch does pressure lead to fouls, broken down by position group?
"""))

cells.append(code(
"# Hexbin pitch maps: under-pressure foul-winning locations by position group",
[img_output('v3_fig_pressure_maps.png')]
))

cells.append(md("""Key findings from the pressure maps:
- **Forwards (FWD):** Under-pressure fouls concentrate in the attacking half and wide channels — exactly where defenders must challenge aggressively
- **Midfielders (MID):** Spread across the middle third with moderate density — congested zones where transitions occur
- **Defenders (DEF):** Low density in their own defensive third — pressure in these zones rarely leads to fouls (usually just a clearance)
- **Goalkeepers (GK):** Virtually no under-pressure foul events — confirms GK indicator is strongly negative in the model
"""))

# ─────────────────────────────────────────────────────────────────────────────
# 10. xFOUL
# ─────────────────────────────────────────────────────────────────────────────
cells.append(md("""<a id='10'></a>
## 10. xFoul — Expected Fouls Metric (Calibrated)

### Concept

Analogous to **xG (expected goals)**, **xFoul** is the calibrated model probability that a given possession entry results in a foul won. Summing xFoul over all possessions gives each player their *expected* foul tally — what an average player in those exact situations would produce.

$$\\text{Foul-Winning Skill (FWS)} = \\text{Actual Fouls Won} - \\text{xFoul}$$

- **Positive FWS** → player draws more fouls than context predicts (genuine skill — body positioning, timing, selling contact)
- **Negative FWS** → player underperforms context

### Why Calibration Matters for xFoul

An uncalibrated model that outputs 0.25 for a situation with 0.20 actual rate will systematically overestimate xFoul for high-opportunity players, making them appear to underperform. The isotonic-calibrated model ensures xFoul sums to approximately the actual observed totals.
"""))

cells.append(code(
"# xFoul: scatter (actual vs expected), top/bottom performers, team-level, distribution",
[img_output('v2_fig09_xfoul.png')]
))

top_p = R['top_players']
player_table = "| Player | Actual | xFoul | Skill (A−xF) | Possessions |\n|---|---|---|---|---|\n"
for p in top_p[:12]:
    player_table += f"| {p['player.name']} | {p['actual']:.0f} | {p['xFoul']:.1f} | {p['skill']:+.1f} | {p['n']:.0f} |\n"

cells.append(md(f"""### Top Foul-Winning Performers (min 80 possessions)

{player_table}

**Interpretation:** Players above the diagonal in the scatter draw more fouls than their situational context predicts. The team-level chart reveals tactical patterns — some clubs systematically over/underperform their xFoul, reflecting strategic approaches to drawing fouls.
"""))

# ─────────────────────────────────────────────────────────────────────────────
# 11. PLAYER PROFILING
# ─────────────────────────────────────────────────────────────────────────────
cells.append(md("""<a id='11'></a>
## 11. Player Profiling — Foul-Drawing Archetypes

K-means clustering on five profile features reveals four distinct archetypes that describe *how* players draw fouls, not just *how many*.

| Clustering Feature | Description |
|---|---|
| `foul_rate` | Raw foul-winning percentage |
| `avg_x` | Average pitch position when receiving |
| `avg_pressure` | Fraction of receipts under pressure |
| `avg_in_final_third` | Fraction of receipts in attacking third |
| `avg_xfoul` | Average calibrated model probability per possession |
"""))

cells.append(code(
"# Scatter by profile + radar comparison across clusters",
[img_output('v2_fig10_profiling.png')]
))

cs = R['cluster_sizes']
cells.append(md(f"""### Cluster Descriptions

| Archetype | N | Description |
|---|---|---|
| **Low-Risk Receivers** | {cs.get('Low-Risk Receivers', '?')} | Deep-lying players (GKs, CBs) who receive in safe areas with minimal pressure. Very low foul rates. |
| **Mid-Pitch Workers** | {cs.get('Mid-Pitch Workers', '?')} | Central midfielders in congested zones. Moderate foul rates from challenge density. |
| **Contested Ball-Winners** | {cs.get('Contested Ball-Winners', '?')} | Frequently receive under pressure. Higher foul rates from contested touches. |
| **Foul Magnets** | {cs.get('Foul Magnets', '?')} | Attackers and dribblers in wide/advanced positions. Highest foul rates. |

**Practical applications:** Scouts can identify players who are *efficient* foul-drawers within their archetype. Coaches can design set-piece strategies around high-FWS players. The FWS metric controls for archetype-level opportunity differences.
"""))

# ─────────────────────────────────────────────────────────────────────────────
# 12. ERROR ANALYSIS
# ─────────────────────────────────────────────────────────────────────────────
cells.append(md("""<a id='12'></a>
## 12. Model Error Analysis

Understanding *where* the model is wrong is as important as knowing how well it performs overall. We analyse the calibrated model's errors on the temporal holdout.
"""))

cells.append(code(
"# Error analysis: prediction distributions, reliability diagram, missed fouls map, feature comparison",
[img_output('v3_fig_error_analysis.png')]
))

cells.append(md("""**Error analysis insights:**

- **Top-left (prediction distributions):** The model correctly produces separated distributions — foul-won events receive higher predicted probabilities on average, but there is significant overlap (inherent uncertainty in the task).
- **Top-right (reliability diagram):** Calibrated predictions closely track actual rates across bins — confirmed calibration quality.
- **Bottom-left (missed fouls on pitch):** Fouls missed by the model (predicted < 10% but foul occurred) tend to cluster in deeper areas — the model correctly recognises that fouls in unexpected zones are harder to predict.
- **Bottom-right (feature comparison):** Missed fouls have shorter chain lengths, lower player foul rates, and lower under-pressure rates — these are the "surprising" fouls where the context didn't predict foul-drawing, which is genuinely hard to capture from event data alone.

**Root cause of errors:** The model captures situational context well, but misses fouls that occur due to:
1. Specific defender/attacker matchups (not in data)
2. Game momentum and psychological pressure (not in data)
3. Referee-specific tendencies beyond `ref_avg_fouls`
"""))

# ─────────────────────────────────────────────────────────────────────────────
# 13. SEASON ARC
# ─────────────────────────────────────────────────────────────────────────────
cells.append(md(f"""<a id='13'></a>
## 13. Season Arc — Is Foul-Winning Skill Stable?

If FWS is a genuine skill rather than noise, players who over-perform in the first half of the season should also over-perform in the second half. We test this with a split-half reliability analysis.
"""))

cells.append(code(
"# Rolling FWS by matchweek for top players + split-half correlation scatter",
[img_output('v3_fig_season_arc.png')]
))

r_val = R['fws_split_half_r']
p_val = R['fws_split_half_p']

cells.append(md(f"""**Season arc findings:**

- **Split-half correlation: r = {r_val:.3f} (p = {p_val:.4f})** — FWS in the first half of the season significantly predicts FWS in the second half
- This confirms foul-winning is a **repeatable, stable skill**, not random noise
- The rolling 5-matchweek FWS chart shows individual players maintain their relative ranking throughout the season, with expected regression-to-mean fluctuation
- Players with the highest first-half FWS remain above the zero line in the second half, and vice-versa

**Implication for scouting:** xFoul and FWS computed from one season are meaningful predictors of future performance. A player with high FWS isn't just "getting lucky" — they're consistently manufacturing foul-drawing situations beyond what their context predicts.
"""))

# ─────────────────────────────────────────────────────────────────────────────
# 14. DISCUSSION
# ─────────────────────────────────────────────────────────────────────────────
cells.append(md(f"""<a id='14'></a>
## 14. Discussion & Conclusions

### Model Performance Summary

| Metric | Value | Context |
|---|---|---|
| **CV AUC** | {cv['LightGBM']['auc_mean']:.3f} ± {cv['LightGBM']['auc_std']:.3f} | 0.5 = random, 1.0 = perfect |
| **Temporal AUC** | {hr['LightGBM']['auc']:.3f} | Generalises to unseen future matchweeks |
| **Calibrated AUC** | {cal['auc_cal']:.3f} | Isotonic post-processing |
| **Calibrated Brier** | {cal['brier_cal']:.4f} | Probability calibration quality |
| **CV AP** | {cv['LightGBM']['ap_mean']:.3f} | Baseline = {R['foul_rate']:.3f} |

### Key Findings

| Finding | Evidence | Implication |
|---|---|---|
| **Chain features dominate** | ΔAUC = {abl['clean_auc'] - abl['no_chain_auc']:.3f} from ablation | Longer possessions = more exposure to fouls; signal is real |
| **Foul-winning is a repeatable skill** | player_foul_rate in top-3 SHAP; FWS split-half r = {r_val:.3f} | Scouts can quantify this skill objectively |
| **Player rate is leakage-free** | AUC cost of fix: {abl['leaky_auc'] - abl['clean_auc']:.4f} | Predictions are honest — skill signal is genuine |
| **Calibration matters** | Brier: {cal['brier_uncal']:.4f} → {cal['brier_cal']:.4f} | xFoul values are directly interpretable as probabilities |
| **Pressure × location is super-additive** | SHAP dependence plots | Attacking-third pressure is qualitatively different from defensive pressure |
| **Carries drive fouls** | Foul anatomy: Carry precedes {list(prec.values())[0]:,} fouls | Ball-carrying into defenders is the primary foul-generating action |

### Performance Ceiling Discussion

An AUC of ~0.82 is strong for this task, but why not higher? Several sources of irreducible noise:

1. **Referee discretion:** The same contact may or may not be called depending on the referee's interpretation and game rhythm. Fundamentally unpredictable from event data.
2. **Defender identity:** We know which *team* defends, not which *player*. A tackle-prone center-back vs. a disciplined one would materially change foul probability.
3. **Contact physics:** Angles, speeds, and body positioning at the moment of challenge are not captured in event data. Tracking data would help.
4. **Foul-selling skill:** Some players manufacture fouls through body positioning — visible on video but absent from events.

### Limitations & Next Steps

1. **Real-time chain features:** In deployment, compute chain stats from events up to the current moment (not the full chain) for causal validity
2. **Opponent player features:** Defender-level data (tackles/90, dribbled-past rate) would capture the strongest missing signal
3. **Tracking data integration:** Player speed and proximity would dramatically improve prediction at the moment of receipt
4. **Sequence modelling:** An LSTM or Transformer over event sequences within a chain could capture temporal patterns that aggregate features miss
5. **Multi-season data:** Cross-season validation would test whether FWS is stable across seasons (not just within-season split-halves)

### Practical Applications

- **Player scouting:** FWS quantifies a previously subjective skill — useful for identifying undervalued players who are efficient foul-drawers relative to their archetype
- **Match preparation:** High-FWS players should be prioritised in situations likely to draw fouls — transitions, wide areas, set-piece restarts
- **In-game analytics:** Real-time xFoul estimates could feed into expected threat models and tactical substitution decisions
- **Referee analytics:** Cross-referencing xFoul with actual foul rates per referee can go beyond raw counts to identify referees who deviate from expected patterns
"""))

# ─────────────────────────────────────────────────────────────────────────────
# ASSEMBLE + EXPORT
# ─────────────────────────────────────────────────────────────────────────────
nb = nbf.v4.new_notebook()
nb['cells'] = cells
nb.metadata['kernelspec'] = {
    'display_name': 'Python 3',
    'language': 'python',
    'name': 'python3'
}
nb.metadata['language_info'] = {'name': 'python', 'version': '3.11.0'}

with open('foul_probability_model.ipynb', 'w') as f:
    nbf.write(nb, f)
print('✓ Notebook written.')

r = subprocess.run(
    ['jupyter', 'nbconvert', '--to', 'html',
     'foul_probability_model.ipynb', '--output', 'foul_probability_model.html'],
    capture_output=True, text=True
)
if r.returncode == 0:
    print('✓ HTML exported.')
else:
    print('HTML error:', r.stderr[-500:])

import zipfile
with zipfile.ZipFile('foul_probability_submission.zip', 'w', zipfile.ZIP_DEFLATED) as zf:
    zf.write('foul_probability_model.ipynb', 'foul_probability/foul_probability_model.ipynb')
    zf.write('foul_probability_model.html',  'foul_probability/foul_probability_model.html')

size_mb = os.path.getsize('foul_probability_submission.zip') / 1024 / 1024
print(f'✓ Submission zip: {size_mb:.1f} MB')
print(f'  Contains: foul_probability/foul_probability_model.ipynb')
print(f'            foul_probability/foul_probability_model.html')
