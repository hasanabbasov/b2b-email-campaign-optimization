"""
Modül 1: Email Engagement Prediction
Gerçekçi Veri Oluşturma - Daha zorlu sınıflandırma problemi
"""
import sys
sys.path.append("..")

import pandas as pd
import numpy as np
from db import fetch_hotels, fetch_engagements
from config import SEASONS, RANDOM_STATE


np.random.seed(RANDOM_STATE)


def safe_int(value, default=0):
    if value is None or value == "N/A" or value == "":
        return default
    return int(value) if str(value).isdigit() else default


def extract_hotel_features(hotel):
    return {
        "rooms": safe_int(hotel.get("rooms")),
        "stars": safe_int(hotel.get("stars")),
        "city": hotel.get("city", "Unknown"),
        "segment": hotel.get("segment", "Unknown")
    }


def extract_time_features(dt):
    return {
        "month": dt.month,
        "day_of_week": dt.weekday(),
        "hour": dt.hour,
        "season": SEASONS.get(dt.month, "Unknown")
    }


def build_hotel_map(hotels):
    return {
        h["email_main"]: extract_hotel_features(h)
        for h in hotels
        if h.get("email_main")
    }


def create_realistic_dataset():
    """
    Gerçekçi bir dataset oluşturur:
    - Positive: Gerçek engagement kayıtları
    - Negative: Benzer özelliklere sahip oteller için simüle edilmiş "no-click"
    """
    print("Veri çekiliyor...")
    hotels = fetch_hotels()
    engagements = fetch_engagements()
    
    print(f"  Hotels: {len(hotels)}, Engagements: {len(engagements)}")
    
    hotel_map = build_hotel_map(hotels)
    
    # Positive samples - gerçek engagement
    positive_samples = []
    engaged_hotel_features = []
    
    for e in engagements:
        email = e.get("email")
        enter_time = e.get("enterTime")
        
        if email not in hotel_map or not enter_time:
            continue
        
        hotel_features = hotel_map[email]
        time_features = extract_time_features(enter_time)
        
        sample = {
            **hotel_features,
            **time_features,
            "campaign_type": e.get("emailCampaignType", "Unknown"),
            "clicked": 1
        }
        positive_samples.append(sample)
        engaged_hotel_features.append(hotel_features)
    
    print(f"  Positive samples: {len(positive_samples)}")
    
    # Negative samples - benzer ama engage etmemiş oteller için
    # Aynı segment, benzer oda sayısı ama farklı sonuç
    negative_samples = []
    engaged_emails = {e.get("email") for e in engagements}
    
    # Segment bazlı grupla
    segment_hotels = {}
    for h in hotels:
        if h.get("email_main") and h["email_main"] not in engaged_emails:
            seg = h.get("segment", "Unknown")
            if seg not in segment_hotels:
                segment_hotels[seg] = []
            segment_hotels[seg].append(h)
    
    # Her positive sample için benzer bir negative oluştur
    campaign_types = ["CUSTOM_EMAIL", "SECOND_HAND_MULTIPLE_ADS", "SHOPIFY_MULTIPLE_ADS", 
                     "SECOND_HAND_SINGLE_AD", "SHOPIFY_SINGLE_AD"]
    
    for pos in positive_samples[:5000]:  # Maksimum 5000 negative
        segment = pos["segment"]
        candidates = segment_hotels.get(segment, [])
        
        if not candidates:
            continue
        
        # Rastgele bir otel seç
        hotel = np.random.choice(candidates)
        hotel_features = extract_hotel_features(hotel)
        
        # Benzer zaman özellikleri (ama biraz farklı)
        month = pos["month"]
        day = (pos["day_of_week"] + np.random.randint(-1, 2)) % 7
        hour = max(0, min(23, pos["hour"] + np.random.randint(-3, 4)))
        
        sample = {
            **hotel_features,
            "month": month,
            "day_of_week": day,
            "hour": hour,
            "season": SEASONS.get(month, "Unknown"),
            "campaign_type": np.random.choice(campaign_types),
            "clicked": 0
        }
        negative_samples.append(sample)
    
    print(f"  Negative samples: {len(negative_samples)}")
    
    # Birleştir ve karıştır
    all_samples = positive_samples + negative_samples
    np.random.shuffle(all_samples)
    
    df = pd.DataFrame(all_samples)
    
    # Kaydet
    output_path = "data/realistic_dataset.csv"
    df.to_csv(output_path, index=False)
    print(f"Dataset kaydedildi: {output_path}")
    
    return df


if __name__ == "__main__":
    import os
    os.makedirs("data", exist_ok=True)
    df = create_realistic_dataset()
    print(f"\nDataset shape: {df.shape}")
    print(f"\nTarget distribution:\n{df['clicked'].value_counts()}")
    print(f"\nSegment distribution:\n{df['segment'].value_counts().head(10)}")
