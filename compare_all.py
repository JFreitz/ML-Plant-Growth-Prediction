import pandas as pd
import numpy as np
from sklearn.model_selection import KFold, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.svm import SVR
from sklearn.multioutput import MultiOutputRegressor
import warnings
warnings.filterwarnings('ignore')

print("=" * 70)
print("  MODEL COMPARISON: ORIGINAL vs AUGMENTED DATA")
print("=" * 70)

# =============================================================================
# 1. LOAD AND PREPARE ORIGINAL DATA
# =============================================================================
df_orig = pd.read_csv('DAILY_AVERAGED_SENSOR_DATA_FINAL.csv')
for col in df_orig.columns:
    if df_orig[col].dtype == 'object':
        df_orig[col] = df_orig[col].str.strip()
for col in ['ave_ph', 'ave_do', 'ave_tds', 'ave_temp', 'ave_humidity']:
    df_orig[col] = pd.to_numeric(df_orig[col], errors='coerce')

le = LabelEncoder()
df_orig['plant_system_encoded'] = le.fit_transform(df_orig['plant_system'])

# =============================================================================
# 2. CREATE AUGMENTED DATA
# =============================================================================
sensor_variations = {
    'ave_ph': [5.5, 5.8, 6.0, 6.2, 6.5, 7.0],
    'ave_do': [5.0, 6.0, 7.0, 7.5, 8.0, 9.0],
    'ave_tds': [500, 600, 700, 800, 900, 1000],
    'ave_temp': [18, 20, 22, 24, 26, 28, 30],
    'ave_humidity': [40, 50, 55, 60, 70, 80],
}

growth_effects = {
    'ave_ph': {5.5: 0.85, 5.8: 0.95, 6.0: 1.0, 6.2: 1.0, 6.5: 0.95, 7.0: 0.80},
    'ave_do': {5.0: 0.80, 6.0: 0.90, 7.0: 0.98, 7.5: 1.0, 8.0: 1.0, 9.0: 0.95},
    'ave_tds': {500: 0.85, 600: 0.92, 700: 1.0, 800: 1.0, 900: 0.95, 1000: 0.85},
    'ave_temp': {18: 0.70, 20: 0.85, 22: 0.95, 24: 1.0, 26: 1.0, 28: 0.90, 30: 0.75},
    'ave_humidity': {40: 0.80, 50: 0.90, 55: 1.0, 60: 1.0, 70: 0.95, 80: 0.85},
}

np.random.seed(42)
synthetic_rows = []
for _, row in df_orig.iterrows():
    for _ in range(5):
        new_row = row.copy()
        growth_mult = 1.0
        for sensor in ['ave_ph', 'ave_do', 'ave_tds', 'ave_temp', 'ave_humidity']:
            new_val = np.random.choice(sensor_variations[sensor])
            new_row[sensor] = new_val
            growth_mult *= growth_effects[sensor].get(new_val, 1.0)
        noise = np.random.uniform(0.9, 1.1)
        growth_mult *= noise
        new_row['height'] = max(1, row['height'] * growth_mult)
        new_row['lenght'] = max(1, row['lenght'] * growth_mult)
        new_row['weight'] = max(1, row['weight'] * growth_mult)
        new_row['leaves'] = max(1, int(row['leaves'] * growth_mult))
        new_row['branches'] = max(1, int(row['branches'] * growth_mult))
        synthetic_rows.append(new_row)

synthetic_df = pd.DataFrame(synthetic_rows)
df_aug = pd.concat([df_orig, synthetic_df], ignore_index=True)

print(f"\nOriginal Data: {len(df_orig)} samples")
print(f"Augmented Data: {len(df_aug)} samples")

# =============================================================================
# 3. PREPARE FEATURES AND TARGETS
# =============================================================================
feature_cols = ['day', 'plant_system_encoded', 'ave_ph', 'ave_do', 'ave_tds', 
                'ave_temp', 'ave_humidity', 'plant no.']
target_cols = ['height', 'lenght', 'weight', 'leaves', 'branches']

X_orig = df_orig[feature_cols].values
y_orig = df_orig[target_cols].values

X_aug = df_aug[feature_cols].values
y_aug = df_aug[target_cols].values

# =============================================================================
# 4. RUN COMPARISON
# =============================================================================
def evaluate_models(X, y, dataset_name):
    print(f"\n{'=' * 70}")
    print(f"  {dataset_name}")
    print(f"{'=' * 70}")
    
    kfold = KFold(n_splits=5, shuffle=True, random_state=42)
    
    models = {
        'MLR': MultiOutputRegressor(LinearRegression()),
        'RF': RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
        'SVR': MultiOutputRegressor(SVR(kernel='rbf', C=1.0, epsilon=0.1))
    }
    
    results = {}
    
    for name, model in models.items():
        r2_scores = []
        mae_scores = []
        rmse_scores = []
        
        for train_idx, test_idx in kfold.split(X):
            X_train, X_test = X[train_idx], X[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]
            
            # Scale for SVR
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)
            
            if name == 'SVR':
                model.fit(X_train_scaled, y_train)
                y_pred = model.predict(X_test_scaled)
            else:
                model.fit(X_train, y_train)
                y_pred = model.predict(X_test)
            
            # Calculate metrics
            from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
            r2_scores.append(r2_score(y_test, y_pred))
            mae_scores.append(mean_absolute_error(y_test, y_pred))
            rmse_scores.append(np.sqrt(mean_squared_error(y_test, y_pred)))
        
        results[name] = {
            'R2': np.mean(r2_scores),
            'MAE': np.mean(mae_scores),
            'RMSE': np.mean(rmse_scores)
        }
    
    print(f"\n{'Model':<10} {'R²':>12} {'MAE':>12} {'RMSE':>12}")
    print("-" * 48)
    
    best_r2 = max(results.values(), key=lambda x: x['R2'])['R2']
    
    for name, metrics in results.items():
        marker = " <-- BEST" if metrics['R2'] == best_r2 else ""
        print(f"{name:<10} {metrics['R2']:>12.4f} {metrics['MAE']:>12.4f} {metrics['RMSE']:>12.4f}{marker}")
    
    return results

# Run on both datasets
results_orig = evaluate_models(X_orig, y_orig, "ORIGINAL DATA (132 samples)")
results_aug = evaluate_models(X_aug, y_aug, "AUGMENTED DATA (792 samples)")

# =============================================================================
# 5. SUMMARY COMPARISON
# =============================================================================
print(f"\n{'=' * 70}")
print("  SUMMARY: BEST MODEL COMPARISON")
print(f"{'=' * 70}")
print(f"\n{'Dataset':<20} {'Best Model':<12} {'R²':>10} {'MAE':>10} {'RMSE':>10}")
print("-" * 64)

best_orig = max(results_orig.items(), key=lambda x: x[1]['R2'])
best_aug = max(results_aug.items(), key=lambda x: x[1]['R2'])

print(f"{'Original (132)':<20} {best_orig[0]:<12} {best_orig[1]['R2']:>10.4f} {best_orig[1]['MAE']:>10.4f} {best_orig[1]['RMSE']:>10.4f}")
print(f"{'Augmented (792)':<20} {best_aug[0]:<12} {best_aug[1]['R2']:>10.4f} {best_aug[1]['MAE']:>10.4f} {best_aug[1]['RMSE']:>10.4f}")

print(f"\n{'=' * 70}")
print("  CONCLUSION")
print(f"{'=' * 70}")
print(f"\nBest Overall: {best_aug[0]} on Augmented Data")
print(f"  R² = {best_aug[1]['R2']:.4f}")
print(f"  MAE = {best_aug[1]['MAE']:.4f}")
print(f"  RMSE = {best_aug[1]['RMSE']:.4f}")
