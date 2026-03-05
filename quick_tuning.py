import pandas as pd
import numpy as np
from sklearn.model_selection import KFold, cross_val_score
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor
import joblib
import warnings
warnings.filterwarnings('ignore')

print("=" * 70)
print("     QUICK HYPERPARAMETER TEST")
print("=" * 70)

# Load data
df = pd.read_csv('DAILY_AVERAGED_SENSOR_DATA_FINAL.csv')
for col in df.columns:
    if df[col].dtype == 'object':
        df[col] = df[col].str.strip()
for col in ['ave_ph', 'ave_do', 'ave_tds', 'ave_temp', 'ave_humidity']:
    df[col] = pd.to_numeric(df[col], errors='coerce')

le = LabelEncoder()
df['plant_system_encoded'] = le.fit_transform(df['plant_system'])

feature_cols = ['day', 'plant_system_encoded', 'ave_ph', 'ave_do', 'ave_tds', 
                'ave_temp', 'ave_humidity', 'plant no.']
target_cols = ['height', 'lenght', 'weight', 'leaves', 'branches']

X = df[feature_cols].values
y = df[target_cols].values

kf = KFold(n_splits=5, shuffle=True, random_state=42)

# Show sensor variability
print("\n--- SENSOR VARIABILITY (why low importance) ---")
for col in ['ave_ph', 'ave_do', 'ave_tds', 'ave_temp', 'ave_humidity']:
    print(f"  {col:<15}: {df[col].min():.2f} - {df[col].max():.2f} (std: {df[col].std():.2f})")

# Test configurations
configs = [
    ('Default (n=100)', {'n_estimators': 100, 'random_state': 42}),
    ('More trees (n=200)', {'n_estimators': 200, 'random_state': 42}),
    ('Deeper (depth=30)', {'n_estimators': 100, 'max_depth': 30, 'random_state': 42}),
    ('Tuned', {'n_estimators': 200, 'max_depth': 20, 'min_samples_split': 5, 'random_state': 42}),
]

print("\n" + "=" * 70)
print("TESTING CONFIGURATIONS")
print("=" * 70)

results = {}
for name, params in configs:
    print(f"\n{name}:")
    scores = {}
    for i, target in enumerate(target_cols):
        rf = RandomForestRegressor(**params)
        cv_scores = cross_val_score(rf, X, y[:, i], cv=kf, scoring='r2')
        scores[target] = cv_scores.mean()
        print(f"  {target:<12}: R² = {cv_scores.mean():.4f}")
    
    avg = np.mean(list(scores.values()))
    print(f"  {'AVERAGE':<12}: R² = {avg:.4f}")
    results[name] = {'scores': scores, 'avg': avg, 'params': params}

# Compare
print("\n" + "=" * 70)
print("COMPARISON SUMMARY")
print("=" * 70)
print(f"\n{'Configuration':<25} {'Avg R²':>10}")
print("-" * 37)
for name, data in results.items():
    print(f"{name:<25} {data['avg']:>10.4f}")

# Best config
best_name = max(results.keys(), key=lambda x: results[x]['avg'])
best_params = results[best_name]['params']

print(f"\n✓ Best: {best_name} (R² = {results[best_name]['avg']:.4f})")

# Train and save best models
print("\n" + "=" * 70)
print("SAVING BEST MODELS")
print("=" * 70)

for i, target in enumerate(target_cols):
    rf = RandomForestRegressor(**best_params)
    rf.fit(X, y[:, i])
    joblib.dump(rf, f'rf_model_{target}_tuned.joblib')
    print(f"  ✓ rf_model_{target}_tuned.joblib")

print("\n" + "=" * 70)
print("CONCLUSION")
print("=" * 70)

default_avg = results['Default (n=100)']['avg']
best_avg = results[best_name]['avg']
improvement = ((best_avg - default_avg) / default_avg) * 100

print(f"""
Default R²: {default_avg:.4f}
Best R²:    {best_avg:.4f}
Improvement: {improvement:.2f}%

{'Tuning helps!' if improvement > 1 else 'Default parameters are already near-optimal.'}

The environmental sensors have low importance because they barely vary
in your controlled experiment (see ranges above). This is expected!
""")
