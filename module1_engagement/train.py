"""
Modül 1: Email Engagement Prediction
Model eğitimi modülü
"""
import sys
sys.path.append("..")

import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neural_network import MLPClassifier

from features import prepare_features
from config import RANDOM_STATE, TEST_SIZE


def get_models():
    """Eğitilecek modelleri döndürür."""
    return {
        "logistic_regression": LogisticRegression(
            max_iter=1000, 
            random_state=RANDOM_STATE
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=100, 
            max_depth=10, 
            random_state=RANDOM_STATE
        ),
        "gradient_boosting": GradientBoostingClassifier(
            n_estimators=100, 
            learning_rate=0.1, 
            max_depth=6,
            random_state=RANDOM_STATE
        ),
        "mlp": MLPClassifier(
            hidden_layer_sizes=(64, 32), 
            max_iter=500,
            random_state=RANDOM_STATE
        )
    }


def train_model(model, X_train, y_train):
    """Tek bir modeli eğitir."""
    model.fit(X_train, y_train)
    return model


def train_all_models(X_train, y_train):
    """Tüm modelleri eğitir."""
    models = get_models()
    trained = {}
    
    for name, model in models.items():
        print(f"Training {name}...")
        trained[name] = train_model(model, X_train, y_train)
    
    return trained


def save_models(trained_models, encoders, scaler):
    """Modelleri ve preprocessing objelerini kaydeder."""
    for name, model in trained_models.items():
        joblib.dump(model, f"models/{name}.pkl")
    
    joblib.dump(encoders, "models/encoders.pkl")
    joblib.dump(scaler, "models/scaler.pkl")
    print("Modeller kaydedildi: models/")


def main():
    import os
    os.makedirs("models", exist_ok=True)
    
    # Gerçekçi veri yükle (realistic_dataset.csv kullanılıyor)
    print("Veri yükleniyor...")
    df = pd.read_csv("data/realistic_dataset.csv")
    
    print(f"Dataset shape: {df.shape}")
    print(f"Sınıf dağılımı:\n{df['clicked'].value_counts()}")
    
    # Feature hazırla
    print("\nFeatures hazırlanıyor...")
    X, y, encoders, scaler = prepare_features(df)
    
    # Train/test split (stratified)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    print(f"Train: {len(X_train)}, Test: {len(X_test)}")
    print(f"Train sınıf dağılımı: {dict(pd.Series(y_train).value_counts())}")
    
    # Test verisini kaydet
    test_data = pd.DataFrame(X_test)
    test_data["clicked"] = y_test.values
    test_data.to_csv("data/test_data.csv", index=False)
    
    # Modelleri eğit
    print("\n=== Model Eğitimi ===")
    trained = train_all_models(X_train, y_train)
    
    # Kaydet
    save_models(trained, encoders, scaler)
    
    print("\nEğitim tamamlandı!")
    return trained


if __name__ == "__main__":
    main()
