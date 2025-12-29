"""
Modül 1: Email Engagement Prediction
Feature engineering modülü
"""
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler


def encode_categorical(df, columns):
    """Kategorik kolonları encode eder."""
    encoders = {}
    df_encoded = df.copy()
    
    for col in columns:
        le = LabelEncoder()
        df_encoded[col] = le.fit_transform(df_encoded[col].astype(str))
        encoders[col] = le
    
    return df_encoded, encoders


def scale_numerical(df, columns):
    """Numerik kolonları scale eder."""
    scaler = StandardScaler()
    df_scaled = df.copy()
    df_scaled[columns] = scaler.fit_transform(df[columns])
    return df_scaled, scaler


def prepare_features(df):
    """
    Ham dataframe'i model-ready hale getirir.
    Returns: X, y, encoders, scaler
    """
    categorical_cols = ["city", "segment", "season", "campaign_type"]
    numerical_cols = ["rooms", "stars", "month", "day_of_week", "hour"]
    
    # Encode categorical
    df_encoded, encoders = encode_categorical(df, categorical_cols)
    
    # Scale numerical
    df_scaled, scaler = scale_numerical(df_encoded, numerical_cols)
    
    # X ve y ayır
    feature_cols = categorical_cols + numerical_cols
    X = df_scaled[feature_cols]
    y = df_scaled["clicked"]
    
    return X, y, encoders, scaler


def get_feature_names():
    """Feature isimlerini döndürür."""
    return [
        "city", "segment", "season", "campaign_type",
        "rooms", "stars", "month", "day_of_week", "hour"
    ]


if __name__ == "__main__":
    # Test
    df = pd.read_csv("data/dataset.csv")
    X, y, encoders, scaler = prepare_features(df)
    print(f"X shape: {X.shape}")
    print(f"y shape: {y.shape}")
    print(f"Features: {list(X.columns)}")
