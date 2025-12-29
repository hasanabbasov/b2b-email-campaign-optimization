"""
Modül 1: Email Engagement Prediction
Veri Dengeleme Deneyleri - SMOTE, Class Weighting, Undersampling
"""
import sys
sys.path.append("..")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                           f1_score, roc_auc_score, confusion_matrix)
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from imblearn.combine import SMOTETomek

from features import prepare_features
from config import RANDOM_STATE, TEST_SIZE


def get_models(class_weight=None):
    """Modelleri döndürür (opsiyonel class weight ile)."""
    return {
        "logistic_regression": LogisticRegression(
            max_iter=1000, 
            random_state=RANDOM_STATE,
            class_weight=class_weight
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=100, 
            max_depth=10, 
            random_state=RANDOM_STATE,
            class_weight=class_weight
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


def evaluate_model(model, X_test, y_test):
    """Model metriklerini hesaplar."""
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    
    return {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1": f1_score(y_test, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_test, y_proba)
    }


def run_experiment(X_train, X_test, y_train, y_test, experiment_name, class_weight=None):
    """Tek bir deney çalıştırır."""
    print(f"\n{'='*50}")
    print(f"Deney: {experiment_name}")
    print(f"Train dağılımı: {dict(pd.Series(y_train).value_counts())}")
    print(f"{'='*50}")
    
    models = get_models(class_weight)
    results = {}
    
    for name, model in models.items():
        print(f"  Training {name}...")
        model.fit(X_train, y_train)
        results[name] = evaluate_model(model, X_test, y_test)
    
    return results


def main():
    import os
    os.makedirs("results", exist_ok=True)
    
    # Veri yükle
    print("Veri yükleniyor...")
    df = pd.read_csv("data/realistic_dataset.csv")
    X, y, encoders, scaler = prepare_features(df)
    
    # Train/test split (stratified)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    
    print(f"\nOrijinal dağılım:")
    print(f"  Train: {dict(pd.Series(y_train).value_counts())}")
    print(f"  Test: {dict(pd.Series(y_test).value_counts())}")
    
    all_results = {}
    
    # ========================================
    # DENEY 1: Baseline (Dengesiz veri)
    # ========================================
    all_results["1_Baseline"] = run_experiment(
        X_train, X_test, y_train, y_test, 
        "Baseline (Dengesiz Veri)"
    )
    
    # ========================================
    # DENEY 2: Class Weight = 'balanced'
    # ========================================
    all_results["2_ClassWeight"] = run_experiment(
        X_train, X_test, y_train, y_test, 
        "Class Weight (balanced)",
        class_weight='balanced'
    )
    
    # ========================================
    # DENEY 3: SMOTE (Oversampling)
    # ========================================
    print("\n" + "="*50)
    print("SMOTE uygulanıyor...")
    smote = SMOTE(random_state=RANDOM_STATE)
    X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)
    print(f"SMOTE sonrası dağılım: {dict(pd.Series(y_train_smote).value_counts())}")
    
    all_results["3_SMOTE"] = run_experiment(
        X_train_smote, X_test, y_train_smote, y_test, 
        "SMOTE (Oversampling)"
    )
    
    # ========================================
    # DENEY 4: Random Undersampling
    # ========================================
    print("\n" + "="*50)
    print("Random Undersampling uygulanıyor...")
    rus = RandomUnderSampler(random_state=RANDOM_STATE)
    X_train_rus, y_train_rus = rus.fit_resample(X_train, y_train)
    print(f"Undersampling sonrası dağılım: {dict(pd.Series(y_train_rus).value_counts())}")
    
    all_results["4_Undersampling"] = run_experiment(
        X_train_rus, X_test, y_train_rus, y_test, 
        "Random Undersampling"
    )
    
    # ========================================
    # DENEY 5: SMOTE + Tomek Links
    # ========================================
    print("\n" + "="*50)
    print("SMOTE-Tomek uygulanıyor...")
    smotetomek = SMOTETomek(random_state=RANDOM_STATE)
    X_train_st, y_train_st = smotetomek.fit_resample(X_train, y_train)
    print(f"SMOTE-Tomek sonrası dağılım: {dict(pd.Series(y_train_st).value_counts())}")
    
    all_results["5_SMOTETomek"] = run_experiment(
        X_train_st, X_test, y_train_st, y_test, 
        "SMOTE + Tomek Links"
    )
    
    # ========================================
    # SONUÇLARI KAYDET VE GÖRSELLEŞTİR
    # ========================================
    
    # DataFrame oluştur
    rows = []
    for exp_name, models in all_results.items():
        for model_name, metrics in models.items():
            rows.append({
                "Experiment": exp_name,
                "Model": model_name,
                **metrics
            })
    
    results_df = pd.DataFrame(rows)
    results_df.to_csv("results/balancing_experiments.csv", index=False)
    
    # ========================================
    # ÖZET TABLO
    # ========================================
    print("\n" + "="*70)
    print("DENEY SONUÇLARI ÖZET")
    print("="*70)
    
    # Her deney için en iyi F1 skorunu bul
    summary = results_df.groupby("Experiment").agg({
        "accuracy": "max",
        "precision": "max",
        "recall": "max",
        "f1": "max",
        "roc_auc": "max"
    }).round(4)
    
    print(summary)
    
    # ========================================
    # GÖRSELLEŞTİRME 1: F1 Karşılaştırması
    # ========================================
    plt.figure(figsize=(14, 6))
    
    experiments = results_df["Experiment"].unique()
    models = results_df["Model"].unique()
    x = np.arange(len(experiments))
    width = 0.2
    
    for i, model in enumerate(models):
        model_data = results_df[results_df["Model"] == model]
        f1_scores = [model_data[model_data["Experiment"] == exp]["f1"].values[0] 
                    for exp in experiments]
        plt.bar(x + i*width, f1_scores, width, label=model)
    
    plt.xlabel("Deney", fontsize=12)
    plt.ylabel("F1-Score", fontsize=12)
    plt.title("Veri Dengeleme Yöntemlerinin F1-Score Karşılaştırması", fontsize=14)
    plt.xticks(x + width*1.5, [e.split("_")[1] for e in experiments], rotation=15)
    plt.legend(loc="upper right")
    plt.ylim(0, 1.1)
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig("results/balancing_f1_comparison.png", dpi=150)
    plt.close()
    print("\nGrafik kaydedildi: results/balancing_f1_comparison.png")
    
    # ========================================
    # GÖRSELLEŞTİRME 2: Precision vs Recall
    # ========================================
    fig, axes = plt.subplots(1, 5, figsize=(20, 4))
    
    for idx, exp in enumerate(experiments):
        exp_data = results_df[results_df["Experiment"] == exp]
        
        ax = axes[idx]
        x_pos = np.arange(len(models))
        
        ax.bar(x_pos - 0.2, exp_data["precision"], 0.4, label="Precision", color="steelblue")
        ax.bar(x_pos + 0.2, exp_data["recall"], 0.4, label="Recall", color="coral")
        
        ax.set_title(exp.split("_")[1], fontsize=11)
        ax.set_xticks(x_pos)
        ax.set_xticklabels(["LR", "RF", "GB", "MLP"], fontsize=9)
        ax.set_ylim(0, 1.1)
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=0.3)
    
    plt.suptitle("Precision vs Recall - Her Deneme İçin", fontsize=14)
    plt.tight_layout()
    plt.savefig("results/precision_recall_comparison.png", dpi=150)
    plt.close()
    print("Grafik kaydedildi: results/precision_recall_comparison.png")
    
    # ========================================
    # GÖRSELLEŞTİRME 3: ROC-AUC Heatmap
    # ========================================
    pivot = results_df.pivot(index="Model", columns="Experiment", values="roc_auc")
    pivot.columns = [c.split("_")[1] for c in pivot.columns]
    
    plt.figure(figsize=(10, 5))
    sns.heatmap(pivot, annot=True, fmt=".3f", cmap="RdYlGn", 
                vmin=0.5, vmax=1.0, linewidths=0.5)
    plt.title("ROC-AUC Skorları - Model vs Deney Heatmap", fontsize=14)
    plt.tight_layout()
    plt.savefig("results/roc_auc_heatmap.png", dpi=150)
    plt.close()
    print("Grafik kaydedildi: results/roc_auc_heatmap.png")
    
    # ========================================
    # EN İYİ SONUÇ
    # ========================================
    best_row = results_df.loc[results_df["f1"].idxmax()]
    print(f"\n{'='*70}")
    print(f"EN İYİ SONUÇ")
    print(f"{'='*70}")
    print(f"Deney: {best_row['Experiment']}")
    print(f"Model: {best_row['Model']}")
    print(f"F1-Score: {best_row['f1']:.4f}")
    print(f"Precision: {best_row['precision']:.4f}")
    print(f"Recall: {best_row['recall']:.4f}")
    print(f"ROC-AUC: {best_row['roc_auc']:.4f}")
    
    return all_results, results_df


if __name__ == "__main__":
    all_results, results_df = main()
