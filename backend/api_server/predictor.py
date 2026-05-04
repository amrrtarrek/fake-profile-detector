import os
import sys
import joblib
import pandas as pd
from typing import Tuple

# Setup paths to import from ml_pipeline
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
BACKEND_DIR = os.path.abspath(os.path.join(BASE_DIR, ".."))
sys.path.insert(0, BACKEND_DIR)

# Import the feature engineering logic used during training
from ml_pipeline.features import engineer_features, get_feature_columns

# Load the model globally at startup
MODEL_PATH = os.path.join(BACKEND_DIR, "ml_pipeline", "model.pkl")
try:
    model = joblib.load(MODEL_PATH)
    print(f"Successfully loaded model from {MODEL_PATH}")
except Exception as e:
    print(f"Warning: Failed to load model from {MODEL_PATH}. Error: {e}")
    model = None

def make_prediction(username: str, bio_length: int, follower_count: int, following_count: int) -> Tuple[str, float]:
    """
    Takes the 4 raw features, imputes defaults for the missing base features,
    applies the ML pipeline feature engineering, and makes a prediction using the trained model.
    """
    if model is None:
        raise RuntimeError("ML model is not loaded. Cannot make prediction.")

    # 1. Feature Pre-processing
    # Calculate digit ratio in username
    nums_in_user = sum(c.isdigit() for c in username)
    nums_ratio_username = nums_in_user / len(username) if len(username) > 0 else 0.0

    # Build a single-row DataFrame with our known inputs + sensible defaults for unknown features
    data = {
        "profile_pic": 1,              # Default: has profile pic
        "nums_ratio_username": nums_ratio_username,
        "fullname_words": 2,           # Default: 2 words in full name
        "nums_ratio_fullname": 0.0,    # Default: 0 digits in full name
        "name_eq_username": 0,         # Default: name does not perfectly match username
        "description_length": bio_length,
        "external_url": 0,             # Default: no external URL in bio
        "private": 0,                  # Default: public profile
        "num_posts": 10,               # Default: sensible number to avoid edge cases
        "num_followers": follower_count,
        "num_follows": following_count,
    }
    
    df = pd.DataFrame([data])
    
    # Temporarily suppress print statements from engineer_features so we don't spam the console on every request
    original_stdout = sys.stdout
    sys.stdout = open(os.devnull, 'w')
    try:
        # Apply the exact same feature engineering pipeline used during training
        df_engineered = engineer_features(df)
    finally:
        sys.stdout.close()
        sys.stdout = original_stdout
    
    # Extract only the exact columns the model was trained on
    feature_cols = get_feature_columns()
    X = df_engineered[feature_cols].values
    
    # 2. Prediction
    pred = model.predict(X)[0]
    confidence = model.predict_proba(X).max()
    
    # Based on train_model.py, 0 = Real, 1 = Fake
    prediction_str = "Fake" if pred == 1 else "Real"
    
    return prediction_str, float(confidence)
