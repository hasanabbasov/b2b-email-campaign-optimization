from pymongo import MongoClient
from config import MONGO_URI, DB_NAME

_client = None


def get_client():
    global _client
    if _client is None:
        _client = MongoClient(MONGO_URI)
    return _client


def get_db():
    return get_client()[DB_NAME]


def fetch_all(collection_name, query=None, projection=None):
    """Koleksiyondan tüm dökümanları çeker."""
    query = query or {}
    return list(get_db()[collection_name].find(query, projection))


def fetch_hotels():
    """Otel verilerini çeker."""
    return fetch_all("hotel_data", projection={
        "email_main": 1, "city": 1, "rooms": 1, 
        "stars": 1, "segment": 1, "unsubscribed": 1
    })


def fetch_engagements():
    """Email engagement verilerini çeker."""
    return fetch_all("email_engagement", projection={
        "email": 1, "emailCampaignType": 1, 
        "enterTime": 1, "entityClass": 1
    })


def fetch_lead_scores():
    """Campaign lead score verilerini çeker."""
    return fetch_all("campaign_lead_score", projection={
        "hotelEmail": 1, "campaignType": 1, 
        "score": 1, "createdAt": 1
    })


def fetch_products():
    """Tüm ürünleri çeker (shopify + secondhand)."""
    shopify = fetch_all("shopify_products", projection={
        "title": 1, "category": 1, "price": 1
    })
    secondhand = fetch_all("secondhandAds", projection={
        "name": 1, "category": 1, "price": 1
    })
    return {"shopify": shopify, "secondhand": secondhand}
