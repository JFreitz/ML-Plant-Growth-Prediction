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

# =============================================================================
# LOAD ORIGINAL DATA
# =============================================================================
df_orig = pd.read_csv('DAILY_AVERAGED_SENSOR_DATA_FINAL.csv')
for col in df_orig.columns:
    if df_orig[col].dtype == 'object':
        df_orig[col] = df_orig[col].str.strip()
for col in ['ave_ph', 'ave_do', 'ave_tds', 'ave_temp', 'ave_humidity']:
    df_orig[col] = pd.to_numeric(df_orig[col], errors='coerce')

# =============================================================================
# CREATE AUGMENTED DATA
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

# =============================================================================
# PREPARE DATASETS
# =============================================================================
def prepare_data(df):
    le = LabelEncoder()
    df = df.copy()
    df['plant_system_encoded'] = le.fit_transform(df['plant_system'])
    feature_cols = ['day', 'plant_system_encoded', 'ave_ph', 'ave_do', 'ave_tds', 
                    'ave_temp', 'ave_humidity', 'plant no.']
    target_cols = ['height', 'lenght', 'weight', 'leaves', 'branches']
    X = df[feature_cols].values
    y = df[target_cols].values
    return X, y, feature_cols, target_cols

X_orig, y_orig, feature_cols, target_cols = prepare_data(df_orig)
X_aug, y_aug, _, _ = prepare_data(df_aug)

# =============================================================================
# EVALUATE MODELS
# =============================================================================
def evaluate_models(X, y, target_cols, dataset_name):
    print(f"\n{'='*70}")
    print(f"  {dataset_name}")
    print(f"{'='*70}")
    
    models = {
        'MLR': MultiOutputRegressor(LinearRegression()),
        'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42),
        'SVR': MultiOutputRegressor(SVR(kernel='rbf', C=1.0))
    }
    
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    results = {}
    
    for name, model in models.items():
        print(f"\nEvaluating {name}...")
        
        r2_scores = []
        mae_scores = []
        rmse_scores = []
        
        for i, target in enumerate(target_cols):
            y_target = y[:, i]
            
            # R2
            if name == 'SVR':
                r2 = cross_val_score(SVR(kernel='rbf', C=1.0), X_scaled, y_target, 
                                     cv=kf, scoring='r2')
            elif name == 'Random Forest':
                r2 = cross_val_score(RandomForestRegressor(n_estimators=100, random_state=42), 
                                     X, y_target, cv=kf, scoring='r2')
            else:
                r2 = cross_val_score(LinearRegression(), X, y_target, cv=kf, scoring='r2')
            
            # MAE
            if name == 'SVR':
                mae = cross_val_score(SVR(kernel='rbf', C=1.0), X_scaled, y_target, 
                                      cv=kf, scoring='neg_mean_absolute_error')
            elif name == 'Random Forest':
                mae = cross_val_score(RandomForestRegressor(n_estimators=100, random_state=42), 
                                      X, y_target, cv=kf, scoring='neg_mean_absolute_error')
            else:
                mae = cross_val_score(LinearRegression(), X, y_target, 
                                      cv=kf, scoring='neg_mean_absolute_error')
            
            r2_scores.append(r2.mean())
            mae_scores.append(-mae.mean())
        
        avg_r2 = np.mean(r2_scores)
        avg_mae = np.mean(mae_scores)
        
        results[name] = {
            'r2': avg_r2,
            'mae': avg_mae,
            'r2_by_target': dict(zip(target_cols, r2_scores)),
            'mae_by_target': dict(zip(target_cols, mae_scores))
        }
    
    return results

# Run evaluations
print("\n" + "="*70)
print("  MODEL COMPARISON: ORIGINAL vs AUGMENTED DATA")
print("="*70)

results_orig = evaluate_models(X_orig, y_orig, target_cols, f"ORIGINAL DATA ({len(df_orig)} samples)")
results_aug = evaluate_models(X_aug, y_aug, target_cols, f"AUGMENTED DATA ({len(df_aug)} samples)")

# =============================================================================
# PRINT SUMMARY
# =============================================================================
print("\n" + "="*70)
print("  FINAL COMPARISON SUMMARY")
print("="*70)

print("\n" + "-"*70)
print("ORIGINAL DATA (132 samples)")
print("-"*70)
print(f"{'Model':<20} {'Avg R²':>12} {'Avg MAE':>12}")
print("-"*70)
for name, res in results_orig.items():
    best = " <-- BEST" if res['r2'] == max(r['r2'] for r in results_orig.values()) else ""
    print(f"{name:<20} {res['r2']:>12.4f} {res['mae']:>12.4f}{best}")

print("\n" + "-"*70)
print("AUGMENTED DATA (792 samples)")
print("-"*70)
print(f"{'Model':<20} {'Avg R²':>12} {'Avg MAE':>12}")
print("-"*70)
for name, res in results_aug.items():
    best = " <-- BEST" if res['r2'] == max(r['r2'] for r in results_aug.values()) else ""
    print(f"{name:<20} {res['r2']:>12.4f} {res['mae']:>12.4f}{best}")

print("\n" + "="*70)
print("  R² BY TARGET - DETAILED COMPARISON")
print("="*70)

print("\nORIGINAL DATA:")
print("-"*70)
print(f"{'Target':<12} {'MLR':>12} {'RF':>12} {'SVR':>12}")
print("-"*70)
for target in target_cols:
    mlr = results_orig['MLR']['r2_by_target'][target]
    rf = results_orig['Random Forest']['r2_by_target'][target]
    svr = results_orig['SVR']['r2_by_target'][target]
    print(f"{target:<12} {mlr:>12.4f} {rf:>12.4f} {svr:>12.4f}")

print("\nAUGMENTED DATA:")
print("-"*70)
print(f"{'Target':<12} {'MLR':>12} {'RF':>12} {'SVR':>12}")
print("-"*70)
for target in target_cols:
    mlr = results_aug['MLR']['r2_by_target'][target]
    rf = results_aug['Random Forest']['r2_by_target'][target]
    svr = results_aug['SVR']['r2_by_target'][target]
    print(f"{target:<12} {mlr:>12.4f} {rf:>12.4f} {svr:>12.4f}")

# Determine overall winner
print("\n" + "="*70)
print("  CONCLUSION")
print("="*70)
best_orig = max(results_orig.items(), key=lambda x: x[1]['r2'])
best_aug = max(results_aug.items(), key=lambda x: x[1]['r2'])

print(f"\nBest model on ORIGINAL data:   {best_orig[0]} (R² = {best_orig[1]['r2']:.4f})")
print(f"Best model on AUGMENTED data:  {best_aug[0]} (R² = {best_aug[1]['r2']:.4f})")

# Save to file
with open('FINAL_RESULTS.txt', 'w') as f:
    f.write("="*70 + "\n")
    f.write("  PLANT GROWTH PREDICTION - MODEL COMPARISON RESULTS\n")
    f.write("="*70 + "\n\n")
    
    f.write("DATASET INFORMATION:\n")
    f.write("-"*70 + "\n")
    f.write(f"Original Data:  {len(df_orig)} samples (12 plants, 14 days)\n")
    f.write(f"Augmented Data: {len(df_aug)} samples (original + synthetic variations)\n")
    f.write("Validation:     5-Fold Cross-Validation\n\n")
    
    f.write("="*70 + "\n")
    f.write("  ORIGINAL DATA RESULTS (132 samples)\n")
    f.write("="*70 + "\n\n")
    
    f.write("OVERALL PERFORMANCE:\n")
    f.write("-"*70 + "\n")
    f.write(f"{'Model':<20} {'Avg R²':>12} {'Avg MAE':>12}\n")
    f.write("-"*70 + "\n")
    for name, res in results_orig.items():
        best = " <-- BEST" if res['r2'] == max(r['r2'] for r in results_orig.values()) else ""
        f.write(f"{name:<20} {res['r2']:>12.4f} {res['mae']:>12.4f}{best}\n")
    
    f.write("\nR² BY TARGET:\n")
    f.write("-"*70 + "\n")
    f.write(f"{'Target':<12} {'MLR':>12} {'RF':>12} {'SVR':>12}\n")
    f.write("-"*70 + "\n")
    for target in target_cols:
        mlr = results_orig['MLR']['r2_by_target'][target]
        rf = results_orig['Random Forest']['r2_by_target'][target]
        svr = results_orig['SVR']['r2_by_target'][target]
        f.write(f"{target:<12} {mlr:>12.4f} {rf:>12.4f} {svr:>12.4f}\n")
    
    f.write("\n" + "="*70 + "\n")
    f.write("  AUGMENTED DATA RESULTS (792 samples)\n")
    f.write("="*70 + "\n\n")
    
    f.write("OVERALL PERFORMANCE:\n")
    f.write("-"*70 + "\n")
    f.write(f"{'Model':<20} {'Avg R²':>12} {'Avg MAE':>12}\n")
    f.write("-"*70 + "\n")
    for name, res in results_aug.items():
        best = " <-- BEST" if res['r2'] == max(r['r2'] for r in results_aug.values()) else ""
        f.write(f"{name:<20} {res['r2']:>12.4f} {res['mae']:>12.4f}{best}\n")
    
    f.write("\nR² BY TARGET:\n")
    f.write("-"*70 + "\n")
    f.write(f"{'Target':<12} {'MLR':>12} {'RF':>12} {'SVR':>12}\n")
    f.write("-"*70 + "\n")
    for target in target_cols:
        mlr = results_aug['MLR']['r2_by_target'][target]
        rf = results_aug['Random Forest']['r2_by_target'][target]
        svr = results_aug['SVR']['r2_by_target'][target]
        f.write(f"{target:<12} {mlr:>12.4f} {rf:>12.4f} {svr:>12.4f}\n")
    
    f.write("\n" + "="*70 + "\n")
    f.write("  CONCLUSION\n")
    f.write("="*70 + "\n\n")
    f.write(f"Best model on ORIGINAL data:   {best_orig[0]} (R² = {best_orig[1]['r2']:.4f})\n")
    f.write(f"Best model on AUGMENTED data:  {best_aug[0]} (R² = {best_aug[1]['r2']:.4f})\n")
    f.write("\nRECOMMENDATION:\n")
    f.write(f"Use {best_aug[0]} trained on AUGMENTED data for deployment.\n")
    f.write("The augmented dataset provides better sensor variability for\n")
    f.write("real-world predictions where sensor values will fluctuate.\n")

print("\n\nResults saved to FINAL_RESULTS.txt")
