import re
import httpx
import logging

logger = logging.getLogger(__name__)

async def scrape_profile_data(url: str) -> dict:
    """
    Scrapes an Instagram profile URL to extract basic features using a RapidAPI endpoint via httpx.
    """
    # 1. URL Parsing to extract username
    username = "unknown_user"
    match = re.search(r'instagram\.com/([^/?#]+)', url)
    if match:
        username = match.group(1)
    else:
        # Fallback if it's just a generic URL or username
        parts = url.rstrip('/').split('/')
        if parts:
            username = parts[-1]

    # 2. RapidAPI Integration Setup
    # PLACEHOLDER: Replace these with your actual RapidAPI Key, Host, and Endpoint URL
    RAPIDAPI_KEY = "e8b1c0f5c0msh3a05dc177db33e5p178bd0jsneac66363530"
    RAPIDAPI_HOST = "instagram-scraper-stable-api.p.rapidapi.com"
    
    # Assume a generic API endpoint from the RapidAPI provider that accepts ?username=...
    api_url = f"https://{RAPIDAPI_HOST}/profile"
    
    headers = {
        "X-RapidAPI-Key": RAPIDAPI_KEY,
        "X-RapidAPI-Host": RAPIDAPI_HOST
    }
    
    params = {
        "username": username
    }

    try:
        # 3. Async HTTP Request
        async with httpx.AsyncClient() as client:
            response = await client.get(
                api_url, 
                headers=headers, 
                params=params, 
                timeout=15.0
            )
            # Raise an exception for HTTP errors (e.g., 404 Not Found, 401 Unauthorized)
            response.raise_for_status() 
            
            data = response.json()
            
            # 4. Data Formatting
            # Adjust these dictionary keys if the actual RapidAPI response differs slightly
            bio_text = data.get("biography", "")
            follower_count = data.get("follower_count", 0)
            following_count = data.get("following_count", 0)
            
            return {
                "username": username,
                "bio_text": str(bio_text) if bio_text else "",
                "follower_count": int(follower_count) if follower_count else 0,
                "following_count": int(following_count) if following_count else 0
            }
            
    except httpx.HTTPStatusError as e:
        logger.error(f"HTTP error occurred while scraping {username}: {e.response.status_code} - {e.response.text}")
    except httpx.RequestError as e:
        logger.error(f"Request error occurred while scraping {username}: {e}")
    except Exception as e:
        logger.error(f"Unexpected error scraping {username}: {e}")

    # 5. Error Handling: Return safe default values if the request fails
    return {
        "username": username,
        "bio_text": "",
        "follower_count": 0,
        "following_count": 0
    }
