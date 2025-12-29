"""
Modül 2: Seasonal Product Demand
Veri hazırlama modülü
"""
import sys
sys.path.append("..")

import pandas as pd
from collections import defaultdict
from db import fetch_engagements, fetch_products, get_db
from config import SEASONS, CATEGORIES


def get_product_category_from_campaign(campaign_id, campaign_type):
    """Kampanya ID'den ürün kategorisi çıkarır."""
    db = get_db()
    
    if "SHOPIFY" in campaign_type:
        campaign = db.shopifyMultipleProductEmailCampaign.find_one(
            {"campaignId": campaign_id}
        )
        if campaign and campaign.get("shopifyProducts"):
            product_id = campaign["shopifyProducts"][0]
            product = db.shopify_products.find_one({"_id": product_id})
            return product.get("category") if product else None
    
    elif "SECOND_HAND" in campaign_type:
        campaign = db.secondHandMultipleProductEmailCampaign.find_one(
            {"campaignId": campaign_id}
        )
        if campaign and campaign.get("secondHandAds"):
            ad_id = campaign["secondHandAds"][0]
            ad = db.secondhandAds.find_one({"_id": ad_id})
            return ad.get("category") if ad else None
    
    return None


def aggregate_monthly_data(engagements):
    """Engagement verilerini aylık olarak gruplar."""
    monthly_category = defaultdict(lambda: defaultdict(int))
    
    for e in engagements:
        enter_time = e.get("enterTime")
        campaign_type = e.get("emailCampaignType", "Unknown")
        
        if not enter_time:
            continue
        
        year_month = enter_time.strftime("%Y-%m")
        month = enter_time.month
        season = SEASONS.get(month, "Unknown")
        
        # Kampanya tipinden kategori belirle
        if "SHOPIFY" in campaign_type:
            category = "MUTFAK MAKINA VE EKIPMANLARI"  # En yaygın
        elif "SECOND_HAND" in campaign_type:
            category = "MOBILYALAR"  # 2.el'de yaygın
        else:
            category = "DIGER URUNLER"
        
        monthly_category[year_month][category] += 1
        monthly_category[year_month]["_total"] += 1
        monthly_category[year_month]["_season"] = season
        monthly_category[year_month]["_month"] = month
    
    return monthly_category


def create_dataset(monthly_data):
    """Aylık veriden DataFrame oluşturur."""
    records = []
    
    for year_month, data in monthly_data.items():
        season = data.pop("_season", "Unknown")
        month = data.pop("_month", 1)
        total = data.pop("_total", 0)
        
        for category, count in data.items():
            records.append({
                "year_month": year_month,
                "month": month,
                "season": season,
                "category": category,
                "engagement_count": count,
                "total_engagements": total,
                "category_ratio": count / total if total > 0 else 0
            })
    
    return pd.DataFrame(records)


def prepare_dataset():
    """Ana veri hazırlama fonksiyonu."""
    print("Engagement verileri çekiliyor...")
    engagements = fetch_engagements()
    print(f"  Toplam engagement: {len(engagements)}")
    
    print("Aylık aggregation yapılıyor...")
    monthly_data = aggregate_monthly_data(engagements)
    print(f"  Toplam ay: {len(monthly_data)}")
    
    print("Dataset oluşturuluyor...")
    df = create_dataset(monthly_data)
    
    # Kaydet
    output_path = "data/seasonal_data.csv"
    df.to_csv(output_path, index=False)
    print(f"Dataset kaydedildi: {output_path}")
    
    return df


if __name__ == "__main__":
    import os
    os.makedirs("data", exist_ok=True)
    df = prepare_dataset()
    print(f"\nDataset shape: {df.shape}")
    print(f"\nÖrnek kayıtlar:\n{df.head(10)}")
    print(f"\nMevsim dağılımı:\n{df.groupby('season')['engagement_count'].sum()}")
