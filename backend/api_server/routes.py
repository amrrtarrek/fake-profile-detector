from fastapi import APIRouter, HTTPException
from schemas import DataEntryRequest, UrlScraperRequest, AnalysisResult
from predictor import make_prediction
from scraper import scrape_profile_data

router = APIRouter()

@router.post("/predict_data", response_model=AnalysisResult)
async def predict_data(request: DataEntryRequest):
    """
    Endpoint for manual data entry prediction.
    Calculates bio length and passes features to predictor.
    """
    try:
        bio_length = len(request.bio_text)
        prediction, confidence = make_prediction(
            username=request.username,
            bio_length=bio_length,
            follower_count=request.follower_count,
            following_count=request.following_count
        )
        return AnalysisResult(
            prediction=prediction,
            confidence_score=confidence,
            raw_features=request.dict()
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

@router.post("/predict_url", response_model=AnalysisResult)
async def predict_url(request: UrlScraperRequest):
    """
    Endpoint for URL scraper prediction.
    Awaits the scraper to extract features, then predicts.
    """
    try:
        scraped_data = await scrape_profile_data(request.url)
        bio_length = len(scraped_data["bio_text"])
        
        prediction, confidence = make_prediction(
            username=scraped_data["username"],
            bio_length=bio_length,
            follower_count=scraped_data["follower_count"],
            following_count=scraped_data["following_count"]
        )
        
        return AnalysisResult(
            prediction=prediction,
            confidence_score=confidence,
            raw_features=scraped_data
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"URL scraping or prediction failed: {str(e)}")
