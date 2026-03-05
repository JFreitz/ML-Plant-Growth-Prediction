import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestRegressor
import joblib
import warnings
warnings.filterwarnings('ignore')

print("=" * 70)
print("       RANDOM FOREST - FINAL MODEL TRAINING & ANALYSIS")
print("=" * 70)

# =============================================================================
# 1. LOAD AND PREPROCESS DATA
# =============================================================================
print("\n[1/5] Loading and preprocessing data...")

df = pd.read_csv('DAILY_AVERAGED_SENSOR_DATA_FINAL.csv')

# Clean data
for col in df.columns:
    if df[col].dtype == 'object':
        df[col] = df[col].str.strip()

numeric_cols = ['ave_ph', 'ave_do', 'ave_tds', 'ave_temp', 'ave_humidity']
for col in numeric_cols:
    df[col] = pd.to_numeric(df[col], errors='coerce')

# Encode plant_system
le = LabelEncoder()
df['plant_system_encoded'] = le.fit_transform(df['plant_system'])

# Define features and targets
feature_cols = ['day', 'plant_system_encoded', 'ave_ph', 'ave_do', 'ave_tds', 
                'ave_temp', 'ave_humidity', 'plant no.']
target_cols = ['height', 'lenght', 'weight', 'leaves', 'branches']

X = df[feature_cols].values
y = df[target_cols].values

print(f"   ✓ Loaded {len(df)} samples")
print(f"   ✓ Features: {feature_cols}")
print(f"   ✓ Targets: {target_cols}")

# =============================================================================
# 2. TRAIN FINAL RANDOM FOREST MODELS
# =============================================================================
print("\n[2/5] Training Random Forest models for each target...")

models = {}
for i, target in enumerate(target_cols):
    rf = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    rf.fit(X, y[:, i])
    models[target] = rf
    print(f"   ✓ Trained model for '{target}'")

# =============================================================================
# 3. FEATURE IMPORTANCE ANALYSIS
# =============================================================================
print("\n[3/5] Analyzing feature importance...")

# Get feature importance for each target
importance_data = []
for target, model in models.items():
    for feat, imp in zip(feature_cols, model.feature_importances_):
        importance_data.append({
            'Target': target,
            'Feature': feat,
            'Importance': imp
        })

importance_df = pd.DataFrame(importance_data)

# Average importance across all targets
avg_importance = importance_df.groupby('Feature')['Importance'].mean().sort_values(ascending=False)

print("\n   AVERAGE FEATURE IMPORTANCE (across all targets):")
print("   " + "-" * 45)
for feat, imp in avg_importance.items():
    bar = "█" * int(imp * 50)
    print(f"   {feat:<25} {imp:.4f} {bar}")

# Feature importance per target
print("\n   FEATURE IMPORTANCE BY TARGET:")
print("   " + "-" * 70)
pivot_importance = importance_df.pivot(index='Feature', columns='Target', values='Importance')
pivot_importance = pivot_importance.reindex(avg_importance.index)
print(pivot_importance.round(4).to_string())

# =============================================================================
# 4. SAVE MODELS AND PREPROCESSORS
# =============================================================================
print("\n[4/5] Saving models and preprocessors...")

# Save each model
for target, model in models.items():
    joblib.dump(model, f'rf_model_{target}.joblib')
    print(f"   ✓ Saved rf_model_{target}.joblib")

# Save label encoder and feature columns info
model_info = {
    'feature_cols': feature_cols,
    'target_cols': target_cols,
    'label_encoder_classes': list(le.classes_),
    'label_encoder_mapping': dict(zip(le.classes_, le.transform(le.classes_)))
}
joblib.dump(model_info, 'model_info.joblib')
print(f"   ✓ Saved model_info.joblib")

# =============================================================================
# 5. SAVE FEATURE IMPORTANCE REPORT
# =============================================================================
print("\n[5/5] Saving feature importance report...")

with open('feature_importance_report.txt', 'w', encoding='utf-8') as f:
    f.write("=" * 70 + "\n")
    f.write("              FEATURE IMPORTANCE ANALYSIS REPORT\n")
    f.write("=" * 70 + "\n\n")
    
    f.write("AVERAGE FEATURE IMPORTANCE (across all targets):\n")
    f.write("-" * 50 + "\n")
    for feat, imp in avg_importance.items():
        bar = "█" * int(imp * 40)
        f.write(f"{feat:<25} {imp:.4f} {bar}\n")
    
    f.write("\n" + "=" * 70 + "\n")
    f.write("FEATURE IMPORTANCE BY TARGET:\n")
    f.write("=" * 70 + "\n\n")
    f.write(pivot_importance.round(4).to_string())
    
    f.write("\n\n" + "=" * 70 + "\n")
    f.write("KEY INSIGHTS:\n")
    f.write("=" * 70 + "\n\n")
    
    top_feature = avg_importance.index[0]
    f.write(f"1. Most important feature overall: '{top_feature}' ({avg_importance[top_feature]:.4f})\n")
    
    for target in target_cols:
        target_imp = importance_df[importance_df['Target'] == target].sort_values('Importance', ascending=False)
        top_feat = target_imp.iloc[0]['Feature']
        top_val = target_imp.iloc[0]['Importance']
        f.write(f"2. Most important for '{target}': '{top_feat}' ({top_val:.4f})\n")

print("   ✓ Saved feature_importance_report.txt")

# =============================================================================
# SUMMARY
# =============================================================================
print("\n" + "=" * 70)
print("                         COMPLETE!")
print("=" * 70)
print("""
Files created:
  • rf_model_height.joblib    - Trained model for height prediction
  • rf_model_lenght.joblib    - Trained model for length prediction
  • rf_model_weight.joblib    - Trained model for weight prediction
  • rf_model_leaves.joblib    - Trained model for leaves prediction
  • rf_model_branches.joblib  - Trained model for branches prediction
  • model_info.joblib         - Feature columns and encoder info
  • feature_importance_report.txt - Feature importance analysis

Next: Run 'python predict.py' to make predictions with new data!
""")
print("=" * 70)
