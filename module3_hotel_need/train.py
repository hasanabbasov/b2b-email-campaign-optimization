"""
Modül 3: Hotel Need Prediction
Model eğitimi modülü - Multi-label Classification
"""
import sys
sys.path.append("..")

import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.multioutput import MultiOutputClassifier
from sklearn.neural_network import MLPClassifier

from features import prepare_xy, get_target_columns
from config import RANDOM_STATE, TEST_SIZE


def get_models():
    """Multi-output modelleri döndürür."""
    base_rf = RandomForestClassifier(
        n_estimators=100, max_depth=10, random_state=RANDOM_STATE
    )
    base_mlp = MLPClassifier(
        hidden_layer_sizes=(64, 32), max_iter=500, random_state=RANDOM_STATE
    )
    
    return {
        "random_forest": MultiOutputClassifier(base_rf),
        "mlp": MultiOutputClassifier(base_mlp)
    }


def evaluate_multilabel(y_true, y_pred, target_names):
    """Multi-label metrics hesaplar."""
    from sklearn.metrics import accuracy_score, f1_score, hamming_loss
    
    results = {
        "hamming_loss": hamming_loss(y_true, y_pred),
        "subset_accuracy": accuracy_score(y_true, y_pred),  # Exact match
        "f1_micro": f1_score(y_true, y_pred, average="micro"),
        "f1_macro": f1_score(y_true, y_pred, average="macro")
    }
    
    # Per-label metrics
    for i, name in enumerate(target_names):
        results[f"{name}_f1"] = f1_score(y_true[:, i], y_pred[:, i])
    
    return results


def train_and_evaluate(models, X_train, X_test, y_train, y_test, target_names):
    """Tüm modelleri eğitir ve değerlendirir."""
    results = {}
    trained_models = {}
    
    for name, model in models.items():
        print(f"Training {name}...")
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        
        results[name] = evaluate_multilabel(y_test.values, y_pred, target_names)
        trained_models[name] = model
    
    return trained_models, results


def main():
    import os
    os.makedirs("models", exist_ok=True)
    os.makedirs("results", exist_ok=True)
    
    print("Veri yükleniyor...")
    df = pd.read_csv("data/hotel_need_data.csv")
    
    print("Features hazırlanıyor...")
    X, y, encoders, scaler = prepare_xy(df)
    target_names = get_target_columns()
    
    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    print(f"Train: {len(X_train)}, Test: {len(X_test)}")
    
    # Train
    print("\n=== Model Eğitimi ===")
    models = get_models()
    trained, results = train_and_evaluate(
        models, X_train, X_test, y_train, y_test, target_names
    )
    
    # Print results
    print("\n=== Sonuçlar ===")
    for name, metrics in results.items():
        print(f"\n{name}:")
        print(f"  Hamming Loss: {metrics['hamming_loss']:.4f}")
        print(f"  Subset Accuracy: {metrics['subset_accuracy']:.4f}")
        print(f"  F1 Micro: {metrics['f1_micro']:.4f}")
        print(f"  F1 Macro: {metrics['f1_macro']:.4f}")
    
    # Save
    for name, model in trained.items():
        joblib.dump(model, f"models/{name}.pkl")
    joblib.dump(encoders, "models/encoders.pkl")
    joblib.dump(scaler, "models/scaler.pkl")
    
    # Save results
    results_df = pd.DataFrame(results).T
    results_df.to_csv("results/model_comparison.csv")
    
    print("\nModeller ve sonuçlar kaydedildi!")
    return trained, results


if __name__ == "__main__":
    main()
