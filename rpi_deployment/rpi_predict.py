"""
Plant Growth Prediction Module for Raspberry Pi
================================================
Copy this file along with all *_augmented.joblib files to your RPi.

Usage:
    from rpi_predict import predict, load_models
    
    load_models()  # Call once at startup
    
    result = predict(day=7, plant_system='aero', ave_ph=6.0, ave_do=7.5,
                     ave_tds=700, ave_temp=25.0, ave_humidity=60.0, plant_no=1)
"""

import numpy as np
import joblib
import os

# Global variables for models
_models = None
_model_info = None
_models_loaded = False

def load_models(model_dir=None):
    """
    Load all trained models. Call this ONCE at startup.
    
    Args:
        model_dir: Directory containing .joblib files. 
                   If None, uses the same directory as this script.
    """
    global _models, _model_info, _models_loaded
    
    if model_dir is None:
        model_dir = os.path.dirname(os.path.abspath(__file__))
    
    # Load model info
    _model_info = joblib.load(os.path.join(model_dir, 'model_info_augmented.joblib'))
    
    # Load all models
    _models = {}
    for target in _model_info['target_cols']:
        model_path = os.path.join(model_dir, f'rf_model_{target}_augmented.joblib')
        _models[target] = joblib.load(model_path)
    
    _models_loaded = True
    print("Models loaded successfully!")
    return True


def predict(day, plant_system, ave_ph, ave_do, ave_tds, ave_temp, ave_humidity, plant_no):
    """
    Predict plant growth metrics.
    
    Args:
        day: Growth day (1, 2, 3, etc.)
        plant_system: 'aero' or 'dwc'
        ave_ph: Average pH (5.5 - 7.0)
        ave_do: Average dissolved oxygen (5.0 - 9.0)
        ave_tds: Average TDS (500 - 1000)
        ave_temp: Average temperature in °C (18 - 30)
        ave_humidity: Average humidity in % (40 - 80)
        plant_no: Plant number (1-6)
    
    Returns:
        dict with predictions: height, lenght, weight, leaves, branches
    """
    global _models, _model_info, _models_loaded
    
    if not _models_loaded:
        raise RuntimeError("Models not loaded! Call load_models() first.")
    
    # Encode plant system
    le_map = _model_info['label_encoder_mapping']
    plant_system_encoded = le_map.get(plant_system.lower(), 0)
    
    # Create feature array (must match training order)
    # ['day', 'plant_system_encoded', 'ave_ph', 'ave_do', 'ave_tds', 
    #  'ave_temp', 'ave_humidity', 'plant no.']
    X = np.array([[day, plant_system_encoded, ave_ph, ave_do, ave_tds, 
                   ave_temp, ave_humidity, plant_no]])
    
    # Make predictions
    predictions = {}
    for target in _model_info['target_cols']:
        pred = _models[target].predict(X)[0]
        # Round appropriately
        if target in ['leaves', 'branches']:
            predictions[target] = int(round(pred))
        else:
            predictions[target] = round(pred, 2)
    
    return predictions


def predict_batch(data_list):
    """
    Predict for multiple samples at once.
    
    Args:
        data_list: List of dicts, each with keys:
                   day, plant_system, ave_ph, ave_do, ave_tds, 
                   ave_temp, ave_humidity, plant_no
    
    Returns:
        List of prediction dicts
    """
    return [predict(**data) for data in data_list]


def check_sensor_range(ave_ph, ave_do, ave_tds, ave_temp, ave_humidity):
    """
    Check if sensor values are within training range.
    Returns list of warnings if out of range.
    """
    warnings = []
    ranges = {
        'ave_ph': (5.5, 7.0),
        'ave_do': (5.0, 9.0),
        'ave_tds': (500, 1000),
        'ave_temp': (18, 30),
        'ave_humidity': (40, 80)
    }
    
    values = {
        'ave_ph': ave_ph,
        'ave_do': ave_do,
        'ave_tds': ave_tds,
        'ave_temp': ave_temp,
        'ave_humidity': ave_humidity
    }
    
    for sensor, (min_val, max_val) in ranges.items():
        val = values[sensor]
        if val < min_val or val > max_val:
            warnings.append(f"{sensor}={val} is outside training range ({min_val}-{max_val})")
    
    return warnings


# =============================================================================
# EXAMPLE USAGE (runs when script is executed directly)
# =============================================================================
if __name__ == "__main__":
    print("=" * 50)
    print("  Plant Growth Prediction - Test")
    print("=" * 50)
    
    # Load models
    load_models()
    
    # Example prediction
    result = predict(
        day=7,
        plant_system='aero',
        ave_ph=6.0,
        ave_do=7.5,
        ave_tds=700,
        ave_temp=25.0,
        ave_humidity=60.0,
        plant_no=1
    )
    
    print("\nInput:")
    print("  day=7, plant_system='aero', plant_no=1")
    print("  pH=6.0, DO=7.5, TDS=700, Temp=25°C, Humidity=60%")
    
    print("\nPredicted Growth:")
    print(f"  Height:   {result['height']} cm")
    print(f"  Length:   {result['lenght']} cm")
    print(f"  Weight:   {result['weight']} g")
    print(f"  Leaves:   {result['leaves']}")
    print(f"  Branches: {result['branches']}")
    
    # Test out-of-range warning
    print("\nRange check example (bad conditions):")
    warnings = check_sensor_range(5.0, 4.0, 400, 35, 90)
    for w in warnings:
        print(f"  WARNING: {w}")
    
    print("\n" + "=" * 50)
