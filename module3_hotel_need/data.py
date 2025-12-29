"""
Modül 3: Hotel Need Prediction
Veri hazırlama modülü
"""
import sys
sys.path.append("..")

import pandas as pd
from collections import defaultdict
from db import fetch_hotels, fetch_engagements
from config import SEASONS, CATEGORIES


def safe_int(value, default=0):
    """Değeri güvenli şekilde int'e çevirir."""
    if value is None or value == "N/A" or value == "":
        return default
    return int(value) if str(value).isdigit() else default


def get_email_to_hotel_map(hotels):
    """Email -> hotel bilgileri map."""
    return {
        h["email_main"]: {
            "hotel_id": str(h.get("_id", "")),
            "segment": h.get("segment", "Unknown"),
            "rooms": safe_int(h.get("rooms")),
            "city": h.get("city", "Unknown"),
            "stars": safe_int(h.get("stars"))
        }
        for h in hotels
        if h.get("email_main")
    }


def extract_category_from_campaign(campaign_type):
    """Kampanya tipinden kategori çıkarır."""
    if "SHOPIFY" in campaign_type:
        return "MUTFAK MAKINA VE EKIPMANLARI"
    elif "SECOND_HAND" in campaign_type:
        return "MOBILYALAR"
    return "DIGER URUNLER"


def build_hotel_category_matrix(engagements, hotel_map):
    """Her otel için kategori engagement matrix'i oluşturur."""
    hotel_categories = defaultdict(lambda: defaultdict(int))
    hotel_months = defaultdict(set)
    
    for e in engagements:
        email = e.get("email")
        enter_time = e.get("enterTime")
        campaign_type = e.get("emailCampaignType", "Unknown")
        
        if email not in hotel_map or not enter_time:
            continue
        
        category = extract_category_from_campaign(campaign_type)
        hotel_categories[email][category] += 1
        hotel_months[email].add(enter_time.month)
    
    return hotel_categories, hotel_months


def create_dataset(hotels, hotel_categories, hotel_months, hotel_map):
    """Multi-label dataset oluşturur."""
    records = []
    
    # Engagement olan oteller
    for email, categories in hotel_categories.items():
        hotel_info = hotel_map.get(email, {})
        
        # Dominant category
        dominant = max(categories.items(), key=lambda x: x[1])[0]
        
        record = {
            "segment": hotel_info.get("segment", "Unknown"),
            "rooms": hotel_info.get("rooms", 0),
            "city": hotel_info.get("city", "Unknown"),
            "stars": hotel_info.get("stars", 0),
            "active_months": len(hotel_months.get(email, set())),
            # Multi-label targets
            "need_mutfak": 1 if "MUTFAK" in str(categories) else 0,
            "need_mobilya": 1 if "MOBILYA" in str(categories) else 0,
            "need_oda": 1 if "ODA" in str(categories) else 0,
            "need_diger": 1 if "DIGER" in str(categories) else 0,
            # Single label (dominant)
            "primary_need": dominant
        }
        records.append(record)
    
    # Engagement olmayan oteller (negative samples - bazıları)
    engaged_emails = set(hotel_categories.keys())
    non_engaged = [h for h in hotels if h.get("email_main") not in engaged_emails]
    
    for h in non_engaged[:len(records)]:  # Balance
        record = {
            "segment": h.get("segment", "Unknown"),
            "rooms": safe_int(h.get("rooms")),
            "city": h.get("city", "Unknown"),
            "stars": safe_int(h.get("stars")),
            "active_months": 0,
            "need_mutfak": 0,
            "need_mobilya": 0,
            "need_oda": 0,
            "need_diger": 0,
            "primary_need": "NONE"
        }
        records.append(record)
    
    return pd.DataFrame(records)


def prepare_dataset():
    """Ana veri hazırlama fonksiyonu."""
    print("Veri çekiliyor...")
    hotels = fetch_hotels()
    engagements = fetch_engagements()
    
    print(f"  Hotels: {len(hotels)}, Engagements: {len(engagements)}")
    
    print("Hotel map oluşturuluyor...")
    hotel_map = get_email_to_hotel_map(hotels)
    
    print("Kategori matrix oluşturuluyor...")
    hotel_categories, hotel_months = build_hotel_category_matrix(engagements, hotel_map)
    
    print(f"  Aktif otel sayısı: {len(hotel_categories)}")
    
    print("Dataset oluşturuluyor...")
    df = create_dataset(hotels, hotel_categories, hotel_months, hotel_map)
    
    # Kaydet
    output_path = "data/hotel_need_data.csv"
    df.to_csv(output_path, index=False)
    print(f"Dataset kaydedildi: {output_path}")
    
    return df


if __name__ == "__main__":
    import os
    os.makedirs("data", exist_ok=True)
    df = prepare_dataset()
    print(f"\nDataset shape: {df.shape}")
    print(f"\nPrimary need dağılımı:\n{df['primary_need'].value_counts()}")
    print(f"\nMulti-label summary:")
    for col in ["need_mutfak", "need_mobilya", "need_oda", "need_diger"]:
        print(f"  {col}: {df[col].sum()}")
