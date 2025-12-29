"""
Modül 2: Seasonal Product Demand
Analiz modülü
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


def load_data():
    """Veriyi yükler."""
    return pd.read_csv("data/seasonal_data.csv")


def analyze_seasonal_trends(df):
    """Mevsimsel trendleri analiz eder."""
    seasonal = df.groupby(["season", "category"])["engagement_count"].sum().reset_index()
    pivot = seasonal.pivot(index="category", columns="season", values="engagement_count")
    return pivot.fillna(0)


def analyze_monthly_trends(df):
    """Aylık trendleri analiz eder."""
    monthly = df.groupby(["month", "category"])["engagement_count"].sum().reset_index()
    pivot = monthly.pivot(index="category", columns="month", values="engagement_count")
    return pivot.fillna(0)


def find_peak_seasons(df):
    """Her kategori için peak sezonu bulur."""
    seasonal = df.groupby(["season", "category"])["engagement_count"].sum().reset_index()
    
    peaks = {}
    for category in df["category"].unique():
        cat_data = seasonal[seasonal["category"] == category]
        if not cat_data.empty:
            peak_row = cat_data.loc[cat_data["engagement_count"].idxmax()]
            peaks[category] = {
                "peak_season": peak_row["season"],
                "engagement": peak_row["engagement_count"]
            }
    return peaks


def plot_seasonal_heatmap(seasonal_pivot):
    """Mevsimsel engagement heatmap."""
    plt.figure(figsize=(10, 6))
    sns.heatmap(seasonal_pivot, annot=True, fmt=".0f", cmap="YlOrRd")
    plt.title("Kategori x Mevsim Engagement Heatmap")
    plt.tight_layout()
    plt.savefig("results/seasonal_heatmap.png", dpi=150)
    plt.close()
    print("Kaydedildi: results/seasonal_heatmap.png")


def plot_monthly_trends(monthly_pivot):
    """Aylık trend çizgi grafiği."""
    plt.figure(figsize=(12, 6))
    
    for category in monthly_pivot.index:
        plt.plot(monthly_pivot.columns, monthly_pivot.loc[category], 
                marker='o', label=category[:20])
    
    plt.xlabel("Ay")
    plt.ylabel("Engagement Sayısı")
    plt.title("Kategorilere Göre Aylık Engagement Trendi")
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.savefig("results/monthly_trends.png", dpi=150)
    plt.close()
    print("Kaydedildi: results/monthly_trends.png")


def main():
    import os
    os.makedirs("results", exist_ok=True)
    
    print("Veri yükleniyor...")
    df = load_data()
    
    print("\n=== Mevsimsel Analiz ===")
    seasonal = analyze_seasonal_trends(df)
    print(seasonal)
    
    print("\n=== Aylık Analiz ===")
    monthly = analyze_monthly_trends(df)
    print(monthly)
    
    print("\n=== Peak Sezonlar ===")
    peaks = find_peak_seasons(df)
    for cat, info in peaks.items():
        print(f"  {cat}: {info['peak_season']} ({info['engagement']} engagement)")
    
    print("\nGörseller oluşturuluyor...")
    plot_seasonal_heatmap(seasonal)
    plot_monthly_trends(monthly)
    
    return seasonal, monthly, peaks


if __name__ == "__main__":
    main()
