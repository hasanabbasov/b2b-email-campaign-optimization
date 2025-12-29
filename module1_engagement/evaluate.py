"""
Modül 1: Email Engagement Prediction
Model değerlendirme modülü
"""
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report
)


def load_models():
    """Kayıtlı modelleri yükler."""
    model_names = ["logistic_regression", "random_forest", "gradient_boosting", "mlp"]
    return {name: joblib.load(f"models/{name}.pkl") for name in model_names}


def evaluate_model(model, X_test, y_test):
    """Tek bir modeli değerlendirir."""
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    
    return {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_proba),
        "confusion_matrix": confusion_matrix(y_test, y_pred)
    }


def evaluate_all(models, X_test, y_test):
    """Tüm modelleri değerlendirir."""
    results = {}
    for name, model in models.items():
        print(f"Evaluating {name}...")
        results[name] = evaluate_model(model, X_test, y_test)
    return results


def create_comparison_table(results):
    """Karşılaştırma tablosu oluşturur."""
    rows = []
    for name, metrics in results.items():
        rows.append({
            "Model": name,
            "Accuracy": f"{metrics['accuracy']:.4f}",
            "Precision": f"{metrics['precision']:.4f}",
            "Recall": f"{metrics['recall']:.4f}",
            "F1-Score": f"{metrics['f1']:.4f}",
            "ROC-AUC": f"{metrics['roc_auc']:.4f}"
        })
    return pd.DataFrame(rows)


def plot_confusion_matrices(results):
    """Confusion matrix'leri görselleştirir."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.flatten()
    
    for idx, (name, metrics) in enumerate(results.items()):
        cm = metrics["confusion_matrix"]
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=axes[idx])
        axes[idx].set_title(f"{name}")
        axes[idx].set_xlabel("Predicted")
        axes[idx].set_ylabel("Actual")
    
    plt.tight_layout()
    plt.savefig("results/confusion_matrices.png", dpi=150)
    plt.close()
    print("Confusion matrices kaydedildi: results/confusion_matrices.png")


def plot_metrics_comparison(results):
    """Metrik karşılaştırma grafiği."""
    metrics = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    models = list(results.keys())
    
    data = {m: [results[model][m] for model in models] for m in metrics}
    
    x = np.arange(len(models))
    width = 0.15
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    for i, metric in enumerate(metrics):
        ax.bar(x + i * width, data[metric], width, label=metric)
    
    ax.set_ylabel("Score")
    ax.set_title("Model Comparison")
    ax.set_xticks(x + width * 2)
    ax.set_xticklabels(models, rotation=45)
    ax.legend()
    ax.set_ylim(0, 1)
    
    plt.tight_layout()
    plt.savefig("results/metrics_comparison.png", dpi=150)
    plt.close()
    print("Metrics comparison kaydedildi: results/metrics_comparison.png")


def main():
    import os
    os.makedirs("results", exist_ok=True)
    
    # Veri yükle
    print("Test verisi yükleniyor...")
    test_df = pd.read_csv("data/test_data.csv")
    X_test = test_df.drop("clicked", axis=1)
    y_test = test_df["clicked"]
    
    # Modelleri yükle ve değerlendir
    print("\nModeller yükleniyor...")
    models = load_models()
    
    print("\n=== Model Değerlendirmesi ===")
    results = evaluate_all(models, X_test, y_test)
    
    # Karşılaştırma tablosu
    comparison = create_comparison_table(results)
    print("\n" + "=" * 60)
    print(comparison.to_string(index=False))
    print("=" * 60)
    
    # CSV olarak kaydet
    comparison.to_csv("results/model_comparison.csv", index=False)
    
    # Görselleştirmeler
    print("\nGörseller oluşturuluyor...")
    plot_confusion_matrices(results)
    plot_metrics_comparison(results)
    
    # En iyi model
    best_model = max(results.items(), key=lambda x: x[1]["f1"])[0]
    print(f"\nEn iyi model (F1-Score): {best_model}")
    
    return results


if __name__ == "__main__":
    main()
