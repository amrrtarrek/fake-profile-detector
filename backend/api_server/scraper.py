import os
import re
import logging
from apify_client import ApifyClientAsync

logger = logging.getLogger(__name__)

async def scrape_profile_data(url: str) -> dict:
    """
    Scrapes an Instagram profile URL to extract basic features using an Apify Actor.
    """
    # 1. URL Parsing to extract username (still useful as a fallback and input for Apify)
    username = "unknown_user"
    match = re.search(r'instagram\.com/([^/?#]+)', url)
    if match:
        username = match.group(1)
    else:
        # Fallback if it's just a generic URL or username
        parts = url.rstrip('/').split('/')
        if parts:
            username = parts[-1]

    # 2. Apify Integration Setup
    # Use environment variables for security. Never hardcode API keys!
    APIFY_TOKEN = os.getenv("APIFY_TOKEN", "YOUR_APIFY_TOKEN_HERE")
    
    # Initialize the asynchronous Apify client
    client = ApifyClientAsync(APIFY_TOKEN)

    try:
        # 3. Call the Apify Actor
        # We are using the popular 'apify/instagram-profile-scraper' actor.
        # It typically accepts an array of usernames.
        run_input = {
            "usernames": [username]
        }
        
        # Start the actor run and wait for it to finish
        run = await client.actor("apify/instagram-profile-scraper").call(run_input=run_input)
        
        # Fetch the data from the actor's default dataset
        dataset_id = run["defaultDatasetId"]
        dataset_items = (await client.dataset(dataset_id).list_items()).items
        
        if not dataset_items:
            raise ValueError(f"No data returned from Apify for username '{username}'.")
            
        data = dataset_items[0]
        
        # 4. Data Formatting
        # Extract fields safely using .get() to prevent KeyErrors, with robust type casting.
        # Note: The exact keys might vary slightly based on the specific Apify actor used,
        # but 'biography', 'followersCount', and 'followsCount' are standard for this actor.
        bio_text = data.get("biography")
        follower_count = data.get("followersCount")
        following_count = data.get("followsCount")
        fetched_username = data.get("username")
        
        return {
            "username": str(fetched_username) if fetched_username else username,
            "bio_text": str(bio_text) if bio_text is not None else "",
            "follower_count": int(follower_count) if follower_count is not None else 0,
            "following_count": int(following_count) if following_count is not None else 0
        }
            
    except Exception as e:
        # 5. Error Handling: Log the error and fall through to the safe fallback
        logger.error(f"Unexpected error scraping {username} via Apify: {e}")

    # Safe fallback dictionary if an exception occurred
    return {
        "username": username,
        "bio_text": "",
        "follower_count": 0,
        "following_count": 0
    }
