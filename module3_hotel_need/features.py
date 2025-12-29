"""
Modül 3: Hotel Need Prediction
Feature engineering modülü
"""
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler


def encode_features(df):
    """Kategorik ve numerik özellikleri encode eder."""
    df = df.copy()
    encoders = {}
    
    # Categorical encoding
    categorical_cols = ["segment", "city"]
    for col in categorical_cols:
        le = LabelEncoder()
        df[f"{col}_encoded"] = le.fit_transform(df[col].astype(str))
        encoders[col] = le
    
    # Numerical scaling
    numerical_cols = ["rooms", "stars", "active_months"]
    scaler = StandardScaler()
    df[numerical_cols] = scaler.fit_transform(df[numerical_cols])
    
    return df, encoders, scaler


def get_feature_columns():
    """Feature kolon isimlerini döndürür."""
    return ["segment_encoded", "city_encoded", "rooms", "stars", "active_months"]


def get_target_columns():
    """Target kolon isimlerini döndürür."""
    return ["need_mutfak", "need_mobilya", "need_oda", "need_diger"]


def prepare_xy(df):
    """DataFrame'den X ve y ayırır."""
    df_encoded, encoders, scaler = encode_features(df)
    
    X = df_encoded[get_feature_columns()]
    y = df_encoded[get_target_columns()]
    
    return X, y, encoders, scaler


if __name__ == "__main__":
    df = pd.read_csv("data/hotel_need_data.csv")
    X, y, encoders, scaler = prepare_xy(df)
    print(f"X shape: {X.shape}")
    print(f"y shape: {y.shape}")
    print(f"Features: {list(X.columns)}")
    print(f"Targets: {list(y.columns)}")
