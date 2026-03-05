# Raspberry Pi Deployment
Plant Growth Prediction using Random Forest

## Setup
```bash
pip install -r requirements.txt
```

## Usage
```bash
python rpi_predict.py
```

## Files
- `rf_model_height_augmented.joblib` - Height prediction model
- `rf_model_lenght_augmented.joblib` - Length prediction model
- `rf_model_weight_augmented.joblib` - Weight prediction model
- `rf_model_leaves_augmented.joblib` - Leaves prediction model
- `rf_model_branches_augmented.joblib` - Branches prediction model
- `model_info_augmented.joblib` - Feature columns and encoding info
- `rpi_predict.py` - Prediction script
- `requirements.txt` - Python dependencies

## Input Features
- day (1-14)
- plant_system (aero=0, dwc=1)
- ave_ph (5.5-7.0)
- ave_do (5-9 mg/L)
- ave_tds (600-900 ppm)
- ave_temp (20-30°C)
- ave_humidity (40-70%)
- plant_no (1-6)
