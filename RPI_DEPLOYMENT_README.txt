======================================================================
           RASPBERRY PI DEPLOYMENT - PLANT GROWTH PREDICTION
======================================================================

FILES TO COPY TO YOUR RASPBERRY PI:
======================================================================

1. Model Files (REQUIRED - copy all 6):
   - rf_model_height_augmented.joblib
   - rf_model_lenght_augmented.joblib
   - rf_model_weight_augmented.joblib
   - rf_model_leaves_augmented.joblib
   - rf_model_branches_augmented.joblib
   - model_info_augmented.joblib

2. Prediction Script (copy this file too):
   - rpi_predict.py


INSTALL ON RASPBERRY PI:
======================================================================

Run these commands on your RPi:

    sudo apt update
    sudo apt install python3-pip
    pip3 install numpy scikit-learn joblib


FOLDER STRUCTURE ON RPI:
======================================================================

/home/pi/plant_prediction/
    ├── rf_model_height_augmented.joblib
    ├── rf_model_lenght_augmented.joblib
    ├── rf_model_weight_augmented.joblib
    ├── rf_model_leaves_augmented.joblib
    ├── rf_model_branches_augmented.joblib
    ├── model_info_augmented.joblib
    └── rpi_predict.py


HOW TO USE:
======================================================================

In your RPi Python code, import and use like this:

    from rpi_predict import predict, load_models
    
    # Load models once at startup
    load_models()
    
    # Make predictions with your sensor data
    result = predict(
        day=7,
        plant_system='aero',  # or 'dwc'
        ave_ph=6.0,
        ave_do=7.5,
        ave_tds=700,
        ave_temp=25.0,
        ave_humidity=60.0,
        plant_no=1
    )
    
    print(result)
    # Output: {'height': 21.5, 'lenght': 36.2, 'weight': 9.1, 'leaves': 95, 'branches': 8}


VALID SENSOR RANGES (model trained on these):
======================================================================

    ave_ph:       5.5 - 7.0
    ave_do:       5.0 - 9.0
    ave_tds:      500 - 1000
    ave_temp:     18 - 30 °C
    ave_humidity: 40 - 80 %


NOTES:
======================================================================

- Load models ONCE at startup (not every prediction)
- plant_system must be 'aero' or 'dwc' (lowercase)
- plant_no is 1-6 (individual plant identifier)
- day is the growth day (1, 2, 3, etc.)

======================================================================
