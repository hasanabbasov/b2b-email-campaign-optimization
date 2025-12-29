"""
Modül 2: Seasonal Product Demand
Model eğitimi modülü
"""
import sys
sys.path.append("..")

import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split, TimeSeriesSplit
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from config import RANDOM_STATE


def prepare_time_features(df):
    """Zaman serisi özellikleri hazırlar."""
    df = df.copy()
    
    # Encode categorical
    le_season = LabelEncoder()
    le_category = LabelEncoder()
    
    df["season_encoded"] = le_season.fit_transform(df["season"])
    df["category_encoded"] = le_category.fit_transform(df["category"])
    
    encoders = {"season": le_season, "category": le_category}
    
    return df, encoders


def create_lag_features(df, target_col="engagement_count", lags=[1, 2, 3]):
    """Lag features oluşturur."""
    df = df.copy().sort_values("year_month")
    
    for lag in lags:
        df[f"lag_{lag}"] = df.groupby("category")[target_col].shift(lag)
    
    return df.dropna()


def get_models():
    """Regresyon modelleri."""
    return {
        "linear_regression": LinearRegression(),
        "random_forest": RandomForestRegressor(
            n_estimators=50, max_depth=5, random_state=RANDOM_STATE
        ),
        "gradient_boosting": GradientBoostingRegressor(
            n_estimators=50, max_depth=3, random_state=RANDOM_STATE
        )
    }


def train_and_evaluate(models, X_train, X_test, y_train, y_test):
    """Modelleri eğitir ve değerlendirir."""
    results = {}
    trained_models = {}
    
    for name, model in models.items():
        print(f"Training {name}...")
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        
        results[name] = {
            "mse": mean_squared_error(y_test, y_pred),
            "rmse": np.sqrt(mean_squared_error(y_test, y_pred)),
            "mae": mean_absolute_error(y_test, y_pred),
            "r2": r2_score(y_test, y_pred)
        }
        trained_models[name] = model
    
    return trained_models, results


def main():
    import os
    os.makedirs("models", exist_ok=True)
    
    print("Veri yükleniyor...")
    df = pd.read_csv("data/seasonal_data.csv")
    
    print("Feature engineering...")
    df, encoders = prepare_time_features(df)
    df = create_lag_features(df)
    
    feature_cols = ["month", "season_encoded", "category_encoded", "lag_1", "lag_2", "lag_3"]
    target_col = "engagement_count"
    
    X = df[feature_cols]
    y = df[target_col]
    
    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )
    print(f"Train: {len(X_train)}, Test: {len(X_test)}")
    
    # Train
    models = get_models()
    trained, results = train_and_evaluate(models, X_train, X_test, y_train, y_test)
    
    # Results
    print("\n=== Model Sonuçları ===")
    for name, metrics in results.items():
        print(f"\n{name}:")
        print(f"  RMSE: {metrics['rmse']:.4f}")
        print(f"  MAE: {metrics['mae']:.4f}")
        print(f"  R²: {metrics['r2']:.4f}")
    
    # Save
    for name, model in trained.items():
        joblib.dump(model, f"models/{name}.pkl")
    joblib.dump(encoders, "models/encoders.pkl")
    
    # Save results
    pd.DataFrame(results).T.to_csv("models/results.csv")
    
    print("\nModeller kaydedildi: models/")
    return trained, results


if __name__ == "__main__":
    main()
