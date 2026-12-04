"""
J&K Transformer Overload Predictor - Flask app (self-contained).
Needs in the same folder: classifier.keras, regressor.keras,
preprocessor.pkl, y_scaler.pkl, label_encoders.pkl, templates/index.html
"""
import os
import pickle

import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request
from tensorflow import keras

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ---------------------------------------------------------------- features
# Must stay identical to the feature code used in the training notebook.
RAW_NUM = ['transformer_capacity_kva', 'connected_consumers', 'unregistered_heating_load_est_pct',
           'month', 'hour_of_day', 'ambient_temp_c', 'snowfall_active_flag', 'current_draw_amps',
           'voltage_kv', 'oil_top_temp_c', 'historical_burnout_count', 'ambient_humidity_pct']
RAW_CAT = ['utility_corp', 'division', 'metering_type', 'season_regime']
REQUIRED_FIELDS = RAW_NUM + RAW_CAT
ENGINEERED = ['apparent_kva', 'loading_ratio', 'amps_per_consumer', 'consumers_per_kva',
              'oil_minus_ambient', 'cold_x_heating', 'hour_sin', 'hour_cos', 'month_sin', 'month_cos']
NUM_FEATURES = RAW_NUM + ENGINEERED
CAT_FEATURES = RAW_CAT


def engineer(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    for c in RAW_NUM:
        d[c] = pd.to_numeric(d[c])
    d['apparent_kva'] = np.sqrt(3) * d['voltage_kv'] * d['current_draw_amps']
    d['loading_ratio'] = d['apparent_kva'] / d['transformer_capacity_kva']
    d['amps_per_consumer'] = d['current_draw_amps'] / d['connected_consumers'].clip(lower=1)
    d['consumers_per_kva'] = d['connected_consumers'] / d['transformer_capacity_kva']
    d['oil_minus_ambient'] = d['oil_top_temp_c'] - d['ambient_temp_c']
    d['cold_x_heating'] = np.clip(10 - d['ambient_temp_c'], 0, None) * d['unregistered_heating_load_est_pct'] / 100
    d['hour_sin'] = np.sin(2 * np.pi * d['hour_of_day'] / 24)
    d['hour_cos'] = np.cos(2 * np.pi * d['hour_of_day'] / 24)
    d['month_sin'] = np.sin(2 * np.pi * d['month'] / 12)
    d['month_cos'] = np.cos(2 * np.pi * d['month'] / 12)
    return d[NUM_FEATURES + CAT_FEATURES]


# ------------------------------------------------------------ load artifacts
def _pkl(name):
    with open(os.path.join(BASE_DIR, name), 'rb') as f:
        return pickle.load(f)


preprocessor = _pkl('preprocessor.pkl')
y_scaler = _pkl('y_scaler.pkl')
encoders = _pkl('label_encoders.pkl')
regressor = keras.models.load_model(os.path.join(BASE_DIR, 'regressor.keras'))
classifier = keras.models.load_model(os.path.join(BASE_DIR, 'classifier.keras'))

RISK_CLASSES = list(encoders['risk'].classes_)
ACTION_CLASSES = list(encoders['action'].classes_)

# dropdown options come straight from the fitted one-hot encoder
_ohe = preprocessor.named_transformers_['cat']
CATEGORY_OPTIONS = {col: [str(v) for v in cats] for col, cats in zip(RAW_CAT, _ohe.categories_)}

app = Flask(__name__)


def predict_records(records):
    df = pd.DataFrame(records)
    missing = [c for c in REQUIRED_FIELDS if c not in df.columns]
    if missing:
        raise ValueError(f'Missing required fields: {missing}')
    if df[REQUIRED_FIELDS].isna().any().any() or (df[REQUIRED_FIELDS].astype(str) == '').any().any():
        raise ValueError('All fields must be filled in.')

    X = preprocessor.transform(engineer(df)).astype('float32')
    reg = y_scaler.inverse_transform(regressor.predict(X, verbose=0))
    p_risk, p_alert, p_action = classifier.predict(X, verbose=0)

    out = []
    for i in range(len(df)):
        ri, ai = int(p_risk[i].argmax()), int(p_action[i].argmax())
        out.append({
            'predicted_peak_demand_kw': round(float(reg[i, 0]), 2),
            'predicted_transformer_load_pct': round(float(reg[i, 1]), 2),
            'predicted_transformer_failure_risk': RISK_CLASSES[ri],
            'failure_risk_confidence': round(float(p_risk[i][ri]), 4),
            'is_overload_alert': int(p_alert[i, 0] > 0.5),
            'overload_alert_probability': round(float(p_alert[i, 0]), 4),
            'predicted_recommended_grid_action': ACTION_CLASSES[ai],
            'grid_action_confidence': round(float(p_action[i][ai]), 4),
        })
    return out


@app.get('/')
def home():
    return render_template('index.html', options=CATEGORY_OPTIONS)


@app.get('/health')
def health():
    return jsonify(status='ok', required_fields=REQUIRED_FIELDS)


@app.post('/predict')
def predict():
    payload = request.get_json(silent=True)
    if payload is None:
        return jsonify(error='Send a JSON body (one object or a list of objects).'), 400
    records = payload if isinstance(payload, list) else [payload]
    try:
        results = predict_records(records)
    except (ValueError, KeyError, TypeError) as e:
        return jsonify(error=str(e)), 400
    return jsonify(results if isinstance(payload, list) else results[0])


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=int(os.environ.get('PORT', 5000)), debug=False)