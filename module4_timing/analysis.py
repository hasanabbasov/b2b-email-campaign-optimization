"""
Modül 4: Optimal Campaign Timing
Analiz modülü
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats


def load_data():
    """Veri yükler."""
    return pd.read_csv("data/timing_data.csv")


def load_aggregations():
    """Agregasyon verilerini yükler."""
    return {
        "hourly": pd.read_csv("data/agg_hourly.csv"),
        "daily": pd.read_csv("data/agg_daily.csv"),
        "monthly": pd.read_csv("data/agg_monthly.csv"),
        "time_slot": pd.read_csv("data/agg_time_slot.csv")
    }


def chi_square_test(df, col1, col2):
    """Ki-kare bağımsızlık testi."""
    contingency = pd.crosstab(df[col1], df[col2])
    chi2, p_value, dof, expected = stats.chi2_contingency(contingency)
    return {"chi2": chi2, "p_value": p_value, "dof": dof}


def find_optimal_hours(hourly_df):
    """En iyi saatleri bulur."""
    sorted_df = hourly_df.sort_values("count", ascending=False)
    
    # Top 3 saat
    top_hours = sorted_df.head(3)["hourly"].tolist()
    
    # Bottom 3 saat (kaçınılacak)
    bottom_hours = sorted_df.tail(3)["hourly"].tolist()
    
    return {"optimal": top_hours, "avoid": bottom_hours}


def find_optimal_days(daily_df):
    """En iyi günleri bulur."""
    sorted_df = daily_df.sort_values("count", ascending=False)
    
    top_days = sorted_df.head(3)["daily"].tolist()
    bottom_days = sorted_df.tail(3)["daily"].tolist()
    
    return {"optimal": top_days, "avoid": bottom_days}


def analyze_time_slots(time_slot_df):
    """Zaman dilimlerini analiz eder."""
    sorted_df = time_slot_df.sort_values("count", ascending=False)
    return sorted_df.set_index("time_slot")["count"].to_dict()


def plot_hourly_distribution(hourly_df):
    """Saatlik dağılım grafiği."""
    plt.figure(figsize=(12, 5))
    
    hours = list(range(24))
    counts = [hourly_df[hourly_df["hourly"] == h]["count"].values[0] 
              if h in hourly_df["hourly"].values else 0 
              for h in hours]
    
    plt.bar(hours, counts, color="steelblue")
    plt.xlabel("Saat")
    plt.ylabel("Engagement Sayısı")
    plt.title("Saatlik Email Engagement Dağılımı")
    plt.xticks(hours)
    
    plt.tight_layout()
    plt.savefig("results/hourly_distribution.png", dpi=150)
    plt.close()
    print("Kaydedildi: results/hourly_distribution.png")


def plot_daily_distribution(daily_df):
    """Günlük dağılım grafiği."""
    day_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    
    daily_df = daily_df.set_index("daily").reindex(day_order).reset_index()
    
    plt.figure(figsize=(10, 5))
    plt.bar(daily_df["daily"], daily_df["count"], color="coral")
    plt.xlabel("Gün")
    plt.ylabel("Engagement Sayısı")
    plt.title("Haftanın Gününe Göre Engagement Dağılımı")
    plt.xticks(rotation=45)
    
    plt.tight_layout()
    plt.savefig("results/daily_distribution.png", dpi=150)
    plt.close()
    print("Kaydedildi: results/daily_distribution.png")


def plot_time_slot_pie(time_slot_df):
    """Zaman dilimi pasta grafiği."""
    plt.figure(figsize=(8, 8))
    
    plt.pie(time_slot_df["count"], labels=time_slot_df["time_slot"], 
            autopct="%1.1f%%", colors=["#FFD700", "#FF6347", "#4169E1", "#2F4F4F"])
    plt.title("Zaman Dilimine Göre Engagement Dağılımı")
    
    plt.tight_layout()
    plt.savefig("results/time_slot_distribution.png", dpi=150)
    plt.close()
    print("Kaydedildi: results/time_slot_distribution.png")


def generate_recommendations(optimal_hours, optimal_days, time_slots):
    """Nihai önerileri oluşturur."""
    recommendations = {
        "best_hours": optimal_hours["optimal"],
        "avoid_hours": optimal_hours["avoid"],
        "best_days": optimal_days["optimal"],
        "avoid_days": optimal_days["avoid"],
        "best_time_slot": max(time_slots.items(), key=lambda x: x[1])[0],
        "summary": ""
    }
    
    summary = f"""
📧 EMAIL KAMPANYA ZAMANLAMA ÖNERİLERİ
=====================================

✅ EN İYİ SAATLER: {', '.join(map(str, optimal_hours['optimal']))}:00
❌ KAÇINILACAK SAATLER: {', '.join(map(str, optimal_hours['avoid']))}:00

✅ EN İYİ GÜNLER: {', '.join(optimal_days['optimal'])}
❌ KAÇINILACAK GÜNLER: {', '.join(optimal_days['avoid'])}

🕐 EN ETKİLİ ZAMAN DİLİMİ: {recommendations['best_time_slot']}
"""
    
    recommendations["summary"] = summary
    return recommendations


def main():
    import os
    os.makedirs("results", exist_ok=True)
    
    print("Veriler yükleniyor...")
    df = load_data()
    aggs = load_aggregations()
    
    print("\n=== İstatistiksel Analizler ===")
    
    # Chi-square test
    chi_result = chi_square_test(df, "time_slot", "is_weekend")
    print(f"Time Slot vs Weekend Chi-Square: χ²={chi_result['chi2']:.2f}, p={chi_result['p_value']:.4f}")
    
    # Optimal zamanlar
    print("\n=== Optimal Zamanlar ===")
    optimal_hours = find_optimal_hours(aggs["hourly"])
    optimal_days = find_optimal_days(aggs["daily"])
    time_slots = analyze_time_slots(aggs["time_slot"])
    
    print(f"En iyi saatler: {optimal_hours['optimal']}")
    print(f"En iyi günler: {optimal_days['optimal']}")
    print(f"Zaman dilimleri: {time_slots}")
    
    # Görselleştirmeler
    print("\nGörseller oluşturuluyor...")
    plot_hourly_distribution(aggs["hourly"])
    plot_daily_distribution(aggs["daily"])
    plot_time_slot_pie(aggs["time_slot"])
    
    # Öneriler
    recommendations = generate_recommendations(optimal_hours, optimal_days, time_slots)
    print(recommendations["summary"])
    
    # Kaydet
    with open("results/recommendations.txt", "w") as f:
        f.write(recommendations["summary"])
    
    return recommendations


if __name__ == "__main__":
    main()
