"""
Modül 1: Email Engagement Prediction
Veri hazırlama modülü
"""
import sys
sys.path.append("..")

import pandas as pd
from db import fetch_hotels, fetch_engagements
from config import SEASONS


def safe_int(value, default=0):
    """Değeri güvenli şekilde int'e çevirir."""
    if value is None or value == "N/A" or value == "":
        return default
    return int(value) if str(value).isdigit() else default


def extract_hotel_features(hotel):
    """Otel verisinden feature dict çıkarır."""
    return {
        "rooms": safe_int(hotel.get("rooms")),
        "stars": safe_int(hotel.get("stars")),
        "city": hotel.get("city", "Unknown"),
        "segment": hotel.get("segment", "Unknown")
    }


def extract_time_features(dt):
    """Datetime'dan zaman özellikleri çıkarır."""
    return {
        "month": dt.month,
        "day_of_week": dt.weekday(),
        "hour": dt.hour,
        "season": SEASONS.get(dt.month, "Unknown")
    }


def build_hotel_map(hotels):
    """Email -> hotel özellikler map'i oluşturur."""
    return {
        h["email_main"]: extract_hotel_features(h)
        for h in hotels
        if h.get("email_main")
    }


def create_positive_samples(engagements, hotel_map):
    """Tıklama yapan kayıtları oluşturur (positive samples)."""
    samples = []
    for e in engagements:
        email = e.get("email")
        enter_time = e.get("enterTime")
        
        if email not in hotel_map or not enter_time:
            continue
        
        hotel_features = hotel_map[email]
        time_features = extract_time_features(enter_time)
        
        samples.append({
            **hotel_features,
            **time_features,
            "campaign_type": e.get("emailCampaignType", "Unknown"),
            "clicked": 1
        })
    
    return samples


def create_negative_samples(hotels, engagements, hotel_map):
    """Tıklama yapmayan kayıtları oluşturur (negative samples)."""
    engaged_emails = {e.get("email") for e in engagements}
    
    non_engaged = [
        h for h in hotels 
        if h.get("email_main") and h["email_main"] not in engaged_emails
    ]
    
    # Negatif sampleleri oluştururken çeşitli zaman özellikleri kullan
    import random
    random.seed(42)
    samples = []
    
    # Tüm positive sample sayısı kadar negative üret
    target_count = len(engaged_emails) if len(engaged_emails) else 5000
    
    for i, h in enumerate(non_engaged * 3):  # Döngüleyerek yeterli sayıya ulaş
        if len(samples) >= target_count:
            break
        features = extract_hotel_features(h)
        samples.append({
            **features,
            "month": 6,  # Ortalama değerler
            "day_of_week": 2,
            "hour": 12,
            "season": "Summer",
            "campaign_type": "CUSTOM_EMAIL",
            "clicked": 0
        })
    
    return samples


def prepare_dataset():
    """Ana veri seti hazırlama fonksiyonu."""
    print("Veri çekiliyor...")
    hotels = fetch_hotels()
    engagements = fetch_engagements()
    
    print(f"  Hotels: {len(hotels)}, Engagements: {len(engagements)}")
    
    hotel_map = build_hotel_map(hotels)
    
    print("Positive samples oluşturuluyor...")
    positive = create_positive_samples(engagements, hotel_map)
    
    print("Negative samples oluşturuluyor...")
    negative = create_negative_samples(hotels, engagements, hotel_map)
    
    print(f"  Positive: {len(positive)}, Negative: {len(negative)}")
    
    all_samples = positive + negative
    df = pd.DataFrame(all_samples)
    
    # Kaydet
    output_path = "data/dataset.csv"
    df.to_csv(output_path, index=False)
    print(f"Dataset kaydedildi: {output_path}")
    
    return df


if __name__ == "__main__":
    import os
    os.makedirs("data", exist_ok=True)
    df = prepare_dataset()
    print(f"\nDataset shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    print(f"\nTarget distribution:\n{df['clicked'].value_counts()}")
