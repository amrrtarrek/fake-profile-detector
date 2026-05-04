from pydantic import BaseModel
from typing import Dict, Any

# Request schema for manual profile data entry
class DataEntryRequest(BaseModel):
    username: str
    bio_text: str
    follower_count: int
    following_count: int

# Request schema for scraping a profile URL
class UrlScraperRequest(BaseModel):
    url: str

# Response schema for the prediction result
class AnalysisResult(BaseModel):
    prediction: str # "Real" or "Fake"
    confidence_score: float
    raw_features: Dict[str, Any]
