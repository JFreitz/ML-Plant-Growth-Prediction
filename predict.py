import pandas as pd
import numpy as np
import joblib
import warnings
warnings.filterwarnings('ignore')

print("=" * 70)
print("           PLANT GROWTH PREDICTION SYSTEM")
print("=" * 70)

# =============================================================================
# LOAD MODELS AND INFO
# =============================================================================
print("\nLoading trained models...")

# Load model info
model_info = joblib.load('model_info.joblib')
feature_cols = model_info['feature_cols']
target_cols = model_info['target_cols']
le_mapping = model_info['label_encoder_mapping']

# Load all models
models = {}
for target in target_cols:
    models[target] = joblib.load(f'rf_model_{target}.joblib')

print("✓ All models loaded successfully!\n")

# =============================================================================
# PREDICTION FUNCTIONS
# =============================================================================
def predict_single(day, plant_system, ave_ph, ave_do, ave_tds, ave_temp, ave_humidity, plant_no):
    """Make prediction for a single plant"""
    
    # Encode plant_system
    plant_system_encoded = le_mapping.get(plant_system.lower(), 0)
    
    # Create feature array
    X = np.array([[day, plant_system_encoded, ave_ph, ave_do, ave_tds, 
                   ave_temp, ave_humidity, plant_no]])
    
    # Make predictions
    predictions = {}
    for target, model in models.items():
        predictions[target] = model.predict(X)[0]
    
    return predictions

def predict_from_csv(input_file, output_file='predictions_output.csv'):
    """Make predictions from a CSV file"""
    
    df = pd.read_csv(input_file)
    
    # Clean data
    for col in df.columns:
        if df[col].dtype == 'object':
            df[col] = df[col].str.strip()
    
    # Encode plant_system
    df['plant_system_encoded'] = df['plant_system'].str.lower().map(le_mapping)
    
    # Get features
    X = df[feature_cols].values
    
    # Make predictions for each target
    for target, model in models.items():
        df[f'predicted_{target}'] = model.predict(X)
    
    # Save results
    df.to_csv(output_file, index=False)
    return df

# =============================================================================
# INTERACTIVE MODE
# =============================================================================
def interactive_mode():
    """Interactive prediction mode"""
    
    print("=" * 70)
    print("                    INTERACTIVE PREDICTION MODE")
    print("=" * 70)
    print("\nEnter sensor data to predict plant growth metrics.")
    print("Type 'quit' to exit.\n")
    
    while True:
        print("-" * 50)
        try:
            user_input = input("\nEnter 'predict' for new prediction or 'quit' to exit: ").strip().lower()
            
            if user_input == 'quit':
                print("\nGoodbye!")
                break
            
            if user_input != 'predict':
                continue
            
            print("\nEnter the following values:")
            
            day = int(input("  Day (e.g., 1, 7, 14): "))
            plant_system = input("  Plant system (dwc/aero): ").strip()
            ave_ph = float(input("  Average pH (e.g., 6.0): "))
            ave_do = float(input("  Average DO (e.g., 7.5): "))
            ave_tds = float(input("  Average TDS (e.g., 700): "))
            ave_temp = float(input("  Average Temperature (e.g., 25.0): "))
            ave_humidity = float(input("  Average Humidity (e.g., 60.0): "))
            plant_no = int(input("  Plant number (1-6): "))
            
            # Make prediction
            predictions = predict_single(day, plant_system, ave_ph, ave_do, ave_tds, 
                                        ave_temp, ave_humidity, plant_no)
            
            print("\n" + "=" * 50)
            print("         PREDICTED PLANT GROWTH METRICS")
            print("=" * 50)
            print(f"\n  Height:   {predictions['height']:.2f} cm")
            print(f"  Length:   {predictions['lenght']:.2f} cm")
            print(f"  Weight:   {predictions['weight']:.2f} g")
            print(f"  Leaves:   {predictions['leaves']:.0f}")
            print(f"  Branches: {predictions['branches']:.0f}")
            print("=" * 50)
            
        except ValueError as e:
            print(f"\n❌ Invalid input. Please enter numeric values correctly.")
        except Exception as e:
            print(f"\n❌ Error: {e}")

# =============================================================================
# MAIN
# =============================================================================
if __name__ == "__main__":
    print("""
Choose prediction mode:
  1. Interactive mode (enter values manually)
  2. Batch mode (predict from CSV file)
  3. Single prediction example
    """)
    
    choice = input("Enter choice (1/2/3): ").strip()
    
    if choice == '1':
        interactive_mode()
    
    elif choice == '2':
        input_file = input("\nEnter input CSV filename: ").strip()
        output_file = input("Enter output filename (default: predictions_output.csv): ").strip()
        if not output_file:
            output_file = 'predictions_output.csv'
        
        print(f"\nProcessing {input_file}...")
        result_df = predict_from_csv(input_file, output_file)
        print(f"✓ Predictions saved to {output_file}")
        print(f"✓ Processed {len(result_df)} samples")
    
    elif choice == '3':
        # Example prediction
        print("\n" + "=" * 50)
        print("         EXAMPLE PREDICTION")
        print("=" * 50)
        
        example_inputs = {
            'day': 7,
            'plant_system': 'aero',
            'ave_ph': 6.0,
            'ave_do': 7.5,
            'ave_tds': 700,
            'ave_temp': 25.0,
            'ave_humidity': 60.0,
            'plant_no': 1
        }
        
        print("\nInput values:")
        for k, v in example_inputs.items():
            print(f"  {k}: {v}")
        
        predictions = predict_single(**example_inputs)
        
        print("\nPredicted growth:")
        print(f"  Height:   {predictions['height']:.2f} cm")
        print(f"  Length:   {predictions['lenght']:.2f} cm")
        print(f"  Weight:   {predictions['weight']:.2f} g")
        print(f"  Leaves:   {predictions['leaves']:.0f}")
        print(f"  Branches: {predictions['branches']:.0f}")
        print("=" * 50)
    
    else:
        print("Invalid choice. Exiting.")
