"""
Modül 4: Optimal Campaign Timing
Veri hazırlama modülü
"""
import sys
sys.path.append("..")

import pandas as pd
from collections import defaultdict
from db import fetch_engagements
from config import SEASONS


def extract_timing_features(dt):
    """Datetime'dan zamanlama özellikleri çıkarır."""
    return {
        "hour": dt.hour,
        "day_of_week": dt.weekday(),
        "day_name": dt.strftime("%A"),
        "month": dt.month,
        "season": SEASONS.get(dt.month, "Unknown"),
        "is_weekend": dt.weekday() >= 5,
        "time_slot": categorize_time_slot(dt.hour)
    }


def categorize_time_slot(hour):
    """Saati zaman dilimine kategorize eder."""
    if 6 <= hour < 12:
        return "Morning"
    elif 12 <= hour < 18:
        return "Afternoon"
    elif 18 <= hour < 22:
        return "Evening"
    else:
        return "Night"


def aggregate_by_timing(engagements):
    """Engagement verilerini zamanlama boyutlarında gruplar."""
    hourly = defaultdict(int)
    daily = defaultdict(int)
    monthly = defaultdict(int)
    time_slot = defaultdict(int)
    
    records = []
    
    for e in engagements:
        enter_time = e.get("enterTime")
        if not enter_time:
            continue
        
        features = extract_timing_features(enter_time)
        
        hourly[features["hour"]] += 1
        daily[features["day_name"]] += 1
        monthly[features["month"]] += 1
        time_slot[features["time_slot"]] += 1
        
        records.append(features)
    
    aggregations = {
        "hourly": dict(hourly),
        "daily": dict(daily),
        "monthly": dict(monthly),
        "time_slot": dict(time_slot)
    }
    
    return pd.DataFrame(records), aggregations


def prepare_dataset():
    """Ana veri hazırlama fonksiyonu."""
    print("Engagement verileri çekiliyor...")
    engagements = fetch_engagements()
    print(f"  Toplam engagement: {len(engagements)}")
    
    print("Zamanlama verileri aggregate ediliyor...")
    df, aggregations = aggregate_by_timing(engagements)
    
    print(f"  Processed records: {len(df)}")
    
    # Kaydet
    df.to_csv("data/timing_data.csv", index=False)
    print("Dataset kaydedildi: data/timing_data.csv")
    
    # Aggregations kaydet
    for name, data in aggregations.items():
        pd.DataFrame(list(data.items()), columns=[name, "count"]).to_csv(
            f"data/agg_{name}.csv", index=False
        )
    
    return df, aggregations


if __name__ == "__main__":
    import os
    os.makedirs("data", exist_ok=True)
    df, aggs = prepare_dataset()
    
    print("\n=== Agregasyon Özeti ===")
    for name, data in aggs.items():
        print(f"\n{name}:")
        sorted_data = sorted(data.items(), key=lambda x: x[1], reverse=True)
        for k, v in sorted_data[:5]:
            print(f"  {k}: {v}")
