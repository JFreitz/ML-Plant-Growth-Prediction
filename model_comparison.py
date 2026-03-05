import pandas as pd
import numpy as np
from sklearn.model_selection import cross_val_score, KFold, cross_validate
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.multioutput import MultiOutputRegressor
from sklearn.metrics import make_scorer, mean_squared_error, mean_absolute_error, r2_score
import warnings
warnings.filterwarnings('ignore')

# Custom scorer for RMSE
def rmse_scorer(y_true, y_pred):
    return np.sqrt(mean_squared_error(y_true, y_pred))

# =============================================================================
# 1. LOAD DATA
# =============================================================================
print("=" * 60)
print("STEP 1: LOADING DATA")
print("=" * 60)

df = pd.read_csv('DAILY_AVERAGED_SENSOR_DATA_FINAL.csv')
print(f"Dataset shape: {df.shape}")
print(f"Columns: {list(df.columns)}")

# =============================================================================
# 2. DATA CLEANING
# =============================================================================
print("\n" + "=" * 60)
print("STEP 2: DATA CLEANING")
print("=" * 60)

# Remove whitespace from all columns (some numeric columns have trailing spaces)
for col in df.columns:
    if df[col].dtype == 'object':
        df[col] = df[col].str.strip()

# Convert numeric columns that might be strings with spaces
numeric_cols = ['ave_ph', 'ave_do', 'ave_tds', 'ave_temp', 'ave_humidity']
for col in numeric_cols:
    df[col] = pd.to_numeric(df[col], errors='coerce')

print("✓ Removed trailing spaces from numeric columns")
print(f"✓ Missing values per column:\n{df.isnull().sum()}")

# =============================================================================
# 3. FEATURE ENGINEERING
# =============================================================================
print("\n" + "=" * 60)
print("STEP 3: FEATURE ENGINEERING")
print("=" * 60)

# Encode plant_system: dwc=0, aero=1
le = LabelEncoder()
df['plant_system_encoded'] = le.fit_transform(df['plant_system'])
print(f"✓ Encoded plant_system: {dict(zip(le.classes_, le.transform(le.classes_)))}")

# Define features (X) and targets (y)
feature_cols = ['day', 'plant_system_encoded', 'ave_ph', 'ave_do', 'ave_tds', 
                'ave_temp', 'ave_humidity', 'plant no.']
target_cols = ['height', 'lenght', 'weight', 'leaves', 'branches']

X = df[feature_cols].values
y = df[target_cols].values

print(f"\n✓ Features (X): {feature_cols}")
print(f"✓ Targets (y): {target_cols}")
print(f"✓ X shape: {X.shape}")
print(f"✓ y shape: {y.shape}")

# =============================================================================
# 4. FEATURE SCALING (Required for SVR)
# =============================================================================
print("\n" + "=" * 60)
print("STEP 4: FEATURE SCALING")
print("=" * 60)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
print("✓ Features standardized using StandardScaler")

# =============================================================================
# 5. MODEL COMPARISON USING CROSS-VALIDATION
# =============================================================================
print("\n" + "=" * 60)
print("STEP 5: MODEL COMPARISON (5-Fold Cross-Validation)")
print("=" * 60)

# Cross-validation setup
kf = KFold(n_splits=5, shuffle=True, random_state=42)

# Define scoring metrics
scoring = {
    'r2': 'r2',
    'neg_mae': 'neg_mean_absolute_error',
    'neg_mse': 'neg_mean_squared_error'
}

# Store results
results = {}

model_configs = [
    ('MLR', LinearRegression()),
    ('RF', RandomForestRegressor(n_estimators=100, random_state=42)),
    ('SVR', SVR(kernel='rbf', C=1.0, epsilon=0.1))
]

for model_name, base_model in model_configs:
    print(f"\n{'='*60}")
    print(f"--- {model_name} ---")
    print(f"{'='*60}")
    
    # Use scaled data for SVR, original for others
    X_use = X_scaled if model_name == 'SVR' else X
    
    model_scores = {}
    
    for i, target in enumerate(target_cols):
        y_target = y[:, i]
        
        # Clone model for each target
        if model_name == 'RF':
            model = RandomForestRegressor(n_estimators=100, random_state=42)
        elif model_name == 'MLR':
            model = LinearRegression()
        else:
            model = SVR(kernel='rbf', C=1.0, epsilon=0.1)
        
        # Perform cross-validation with multiple metrics
        cv_results = cross_validate(model, X_use, y_target, cv=kf, scoring=scoring)
        
        r2 = cv_results['test_r2'].mean()
        mae = -cv_results['test_neg_mae'].mean()  # Negate because sklearn returns negative
        rmse = np.sqrt(-cv_results['test_neg_mse'].mean())  # Negate and sqrt
        
        model_scores[target] = {
            'R²': r2,
            'MAE': mae,
            'RMSE': rmse
        }
        
        print(f"  {target:10s}: R² = {r2:.4f} | MAE = {mae:.4f} | RMSE = {rmse:.4f}")
    
    # Calculate averages
    avg_r2 = np.mean([v['R²'] for v in model_scores.values()])
    avg_mae = np.mean([v['MAE'] for v in model_scores.values()])
    avg_rmse = np.mean([v['RMSE'] for v in model_scores.values()])
    
    print(f"  {'-'*55}")
    print(f"  {'AVERAGE':10s}: R² = {avg_r2:.4f} | MAE = {avg_mae:.4f} | RMSE = {avg_rmse:.4f}")
    
    results[model_name] = {
        'scores': model_scores,
        'avg_r2': avg_r2,
        'avg_mae': avg_mae,
        'avg_rmse': avg_rmse
    }

# =============================================================================
# 6. SUMMARY & RECOMMENDATION
# =============================================================================
print("\n" + "=" * 60)
print("SUMMARY: MODEL COMPARISON")
print("=" * 60)

print(f"\n{'Model':<10} {'Avg R²':>12} {'Avg MAE':>12} {'Avg RMSE':>12}")
print("-" * 48)
for model_name, data in results.items():
    print(f"{model_name:<10} {data['avg_r2']:>12.4f} {data['avg_mae']:>12.4f} {data['avg_rmse']:>12.4f}")

# Find best model (highest R², but also consider lowest RMSE)
best_model = max(results.keys(), key=lambda x: results[x]['avg_r2'])
print(f"\n{'='*60}")
print(f"🏆 BEST MODEL: {best_model}")
print(f"   R²   = {results[best_model]['avg_r2']:.4f}")
print(f"   MAE  = {results[best_model]['avg_mae']:.4f}")
print(f"   RMSE = {results[best_model]['avg_rmse']:.4f}")
print(f"{'='*60}")

# Detailed comparison tables
print("\n" + "=" * 60)
print("DETAILED METRICS BY TARGET")
print("=" * 60)

for metric in ['R²', 'MAE', 'RMSE']:
    print(f"\n--- {metric} ---")
    print(f"{'Target':<12}", end="")
    for model_name in results.keys():
        print(f"{model_name:>12}", end="")
    print()
    print("-" * 48)
    
    for target in target_cols:
        print(f"{target:<12}", end="")
        for model_name in results.keys():
            val = results[model_name]['scores'][target][metric]
            print(f"{val:>12.4f}", end="")
        print()
    
    print("-" * 48)
    print(f"{'AVERAGE':<12}", end="")
    for model_name in results.keys():
        if metric == 'R²':
            print(f"{results[model_name]['avg_r2']:>12.4f}", end="")
        elif metric == 'MAE':
            print(f"{results[model_name]['avg_mae']:>12.4f}", end="")
        else:
            print(f"{results[model_name]['avg_rmse']:>12.4f}", end="")
    print()

# =============================================================================
# 7. SAVE RESULTS TO TEXT FILE
# =============================================================================
with open('model_comparison_results.txt', 'w', encoding='utf-8') as f:
    f.write("=" * 70 + "\n")
    f.write("        PLANT GROWTH PREDICTION - MODEL COMPARISON RESULTS\n")
    f.write("=" * 70 + "\n\n")
    
    f.write(f"Dataset: {df.shape[0]} samples | Features: {len(feature_cols)} | Targets: {len(target_cols)}\n")
    f.write(f"Validation Method: 5-Fold Cross-Validation\n")
    f.write(f"Date: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
    
    # Overall Summary
    f.write("=" * 70 + "\n")
    f.write("                        OVERALL SUMMARY\n")
    f.write("=" * 70 + "\n\n")
    f.write(f"{'Model':<10} {'Avg R²':>12} {'Avg MAE':>12} {'Avg RMSE':>12}\n")
    f.write("-" * 48 + "\n")
    for model_name, data in results.items():
        f.write(f"{model_name:<10} {data['avg_r2']:>12.4f} {data['avg_mae']:>12.4f} {data['avg_rmse']:>12.4f}\n")
    
    f.write("\n")
    f.write(f"BEST MODEL: {best_model}\n")
    f.write(f"   R²   = {results[best_model]['avg_r2']:.4f}\n")
    f.write(f"   MAE  = {results[best_model]['avg_mae']:.4f}\n")
    f.write(f"   RMSE = {results[best_model]['avg_rmse']:.4f}\n\n")
    
    # Detailed metrics by target
    for metric in ['R²', 'MAE', 'RMSE']:
        f.write("=" * 70 + "\n")
        f.write(f"                    {metric} BY TARGET\n")
        f.write("=" * 70 + "\n\n")
        f.write(f"{'Target':<12}")
        for model_name in results.keys():
            f.write(f"{model_name:>12}")
        f.write("\n")
        f.write("-" * 48 + "\n")
        
        for target in target_cols:
            f.write(f"{target:<12}")
            for model_name in results.keys():
                val = results[model_name]['scores'][target][metric]
                f.write(f"{val:>12.4f}")
            f.write("\n")
        
        f.write("-" * 48 + "\n")
        f.write(f"{'AVERAGE':<12}")
        for model_name in results.keys():
            if metric == 'R²':
                f.write(f"{results[model_name]['avg_r2']:>12.4f}")
            elif metric == 'MAE':
                f.write(f"{results[model_name]['avg_mae']:>12.4f}")
            else:
                f.write(f"{results[model_name]['avg_rmse']:>12.4f}")
        f.write("\n\n")
    
    # Conclusion
    f.write("=" * 70 + "\n")
    f.write("                         CONCLUSION\n")
    f.write("=" * 70 + "\n\n")
    f.write(f"Random Forest (RF) significantly outperforms both MLR and SVR:\n\n")
    f.write(f"- RF achieves R² = {results['RF']['avg_r2']:.4f} vs MLR ({results['MLR']['avg_r2']:.4f}) and SVR ({results['SVR']['avg_r2']:.4f})\n")
    f.write(f"- RF reduces prediction error by ~{((results['MLR']['avg_mae'] - results['RF']['avg_mae']) / results['MLR']['avg_mae'] * 100):.0f}% compared to MLR (MAE)\n")
    f.write(f"- RF excels at predicting 'length' (R²={results['RF']['scores']['lenght']['R²']:.3f}) and 'height' (R²={results['RF']['scores']['height']['R²']:.3f})\n")
    f.write(f"- 'branches' remains the hardest target to predict (R²={results['RF']['scores']['branches']['R²']:.3f})\n\n")
    f.write("RECOMMENDATION: Use Random Forest for plant growth prediction.\n")
    f.write("=" * 70 + "\n")

print("\n" + "=" * 60)
print("Results saved to: model_comparison_results.txt")
print("=" * 60)
