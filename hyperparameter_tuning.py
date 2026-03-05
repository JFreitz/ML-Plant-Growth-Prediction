import pandas as pd
import numpy as np
from sklearn.model_selection import KFold, cross_val_score, GridSearchCV
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor
import warnings
warnings.filterwarnings('ignore')

print("=" * 70)
print("     RANDOM FOREST HYPERPARAMETER TUNING")
print("=" * 70)

# =============================================================================
# LOAD DATA
# =============================================================================
df = pd.read_csv('DAILY_AVERAGED_SENSOR_DATA_FINAL.csv')

for col in df.columns:
    if df[col].dtype == 'object':
        df[col] = df[col].str.strip()

numeric_cols = ['ave_ph', 'ave_do', 'ave_tds', 'ave_temp', 'ave_humidity']
for col in numeric_cols:
    df[col] = pd.to_numeric(df[col], errors='coerce')

le = LabelEncoder()
df['plant_system_encoded'] = le.fit_transform(df['plant_system'])

feature_cols = ['day', 'plant_system_encoded', 'ave_ph', 'ave_do', 'ave_tds', 
                'ave_temp', 'ave_humidity', 'plant no.']
target_cols = ['height', 'lenght', 'weight', 'leaves', 'branches']

X = df[feature_cols].values
y = df[target_cols].values

# =============================================================================
# SHOW WHY SENSORS HAVE LOW IMPORTANCE
# =============================================================================
print("\n" + "=" * 70)
print("WHY ENVIRONMENTAL SENSORS HAVE LOW IMPORTANCE:")
print("=" * 70)
print("\nSensor value ranges in your data:")
print("-" * 50)
for col in ['ave_ph', 'ave_do', 'ave_tds', 'ave_temp', 'ave_humidity']:
    min_val = df[col].min()
    max_val = df[col].max()
    std_val = df[col].std()
    print(f"  {col:<15}: {min_val:.2f} - {max_val:.2f}  (std: {std_val:.2f})")

print("""
The sensors barely vary! Your controlled experiment means:
- Good for plant growth (stable conditions)
- Bad for ML (can't learn from constant features)

In real-world with varying conditions, sensors would be more important.
""")

# =============================================================================
# BASELINE (DEFAULT PARAMETERS)
# =============================================================================
print("=" * 70)
print("BASELINE: DEFAULT RF PARAMETERS")
print("=" * 70)

kf = KFold(n_splits=5, shuffle=True, random_state=42)

baseline_scores = {}
for i, target in enumerate(target_cols):
    rf = RandomForestRegressor(n_estimators=100, random_state=42)
    scores = cross_val_score(rf, X, y[:, i], cv=kf, scoring='r2')
    baseline_scores[target] = scores.mean()
    print(f"  {target:<12}: R² = {scores.mean():.4f}")

baseline_avg = np.mean(list(baseline_scores.values()))
print(f"  {'AVERAGE':<12}: R² = {baseline_avg:.4f}")

# =============================================================================
# HYPERPARAMETER TUNING
# =============================================================================
print("\n" + "=" * 70)
print("HYPERPARAMETER TUNING (GridSearchCV)")
print("=" * 70)

# Parameter grid (reduced for faster tuning)
param_grid = {
    'n_estimators': [100, 200],
    'max_depth': [None, 20],
    'min_samples_split': [2, 5],
    'min_samples_leaf': [1, 2]
}

print(f"\nParameter grid:")
for k, v in param_grid.items():
    print(f"  {k}: {v}")

total_combinations = 2 * 2 * 2 * 2  # 16 combinations
print(f"\nTotal combinations: {total_combinations}")
print(f"With 5-fold CV: {total_combinations * 5} model fits per target")
print("\nRunning tuning...\n")

# Tune for each target
best_params = {}
tuned_scores = {}

for i, target in enumerate(target_cols):
    print(f"Tuning for '{target}'...", end=" ")
    
    rf = RandomForestRegressor(random_state=42)
    
    grid_search = GridSearchCV(
        rf, 
        param_grid, 
        cv=kf, 
        scoring='r2',
        n_jobs=1,
        verbose=0
    )
    
    grid_search.fit(X, y[:, i])
    
    best_params[target] = grid_search.best_params_
    tuned_scores[target] = grid_search.best_score_
    
    improvement = tuned_scores[target] - baseline_scores[target]
    print(f"R² = {tuned_scores[target]:.4f} ({'+' if improvement >= 0 else ''}{improvement:.4f})")

tuned_avg = np.mean(list(tuned_scores.values()))

# =============================================================================
# COMPARISON
# =============================================================================
print("\n" + "=" * 70)
print("COMPARISON: BASELINE vs TUNED")
print("=" * 70)

print(f"\n{'Target':<12} {'Baseline':>12} {'Tuned':>12} {'Change':>12}")
print("-" * 50)

for target in target_cols:
    base = baseline_scores[target]
    tuned = tuned_scores[target]
    change = tuned - base
    sign = "+" if change >= 0 else ""
    print(f"{target:<12} {base:>12.4f} {tuned:>12.4f} {sign}{change:>11.4f}")

print("-" * 50)
change = tuned_avg - baseline_avg
sign = "+" if change >= 0 else ""
print(f"{'AVERAGE':<12} {baseline_avg:>12.4f} {tuned_avg:>12.4f} {sign}{change:>11.4f}")

# =============================================================================
# BEST PARAMETERS
# =============================================================================
print("\n" + "=" * 70)
print("BEST PARAMETERS FOR EACH TARGET")
print("=" * 70)

for target in target_cols:
    print(f"\n{target}:")
    for param, value in best_params[target].items():
        print(f"  {param}: {value}")

# =============================================================================
# SAVE TUNED MODELS
# =============================================================================
print("\n" + "=" * 70)
print("SAVING TUNED MODELS")
print("=" * 70)

import joblib

for i, target in enumerate(target_cols):
    # Train with best parameters
    rf = RandomForestRegressor(**best_params[target], random_state=42)
    rf.fit(X, y[:, i])
    
    # Save
    joblib.dump(rf, f'rf_model_{target}_tuned.joblib')
    print(f"  ✓ Saved rf_model_{target}_tuned.joblib")

# Save best params info
joblib.dump(best_params, 'best_params.joblib')
print(f"  ✓ Saved best_params.joblib")

# =============================================================================
# CONCLUSION
# =============================================================================
print("\n" + "=" * 70)
print("CONCLUSION")
print("=" * 70)

improvement_pct = ((tuned_avg - baseline_avg) / baseline_avg) * 100

if improvement_pct > 5:
    verdict = "SIGNIFICANT improvement! Use tuned models."
elif improvement_pct > 0:
    verdict = "MARGINAL improvement. Tuned models slightly better."
else:
    verdict = "NO improvement. Default parameters were already optimal."

print(f"""
Overall improvement: {improvement_pct:.2f}%

{verdict}

Baseline Average R²: {baseline_avg:.4f}
Tuned Average R²:    {tuned_avg:.4f}
""")
print("=" * 70)
