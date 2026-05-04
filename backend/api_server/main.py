from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from routes import router as predict_router

# Initialize the FastAPI application
app = FastAPI(title="Fake Profile Detector API")

# Set up CORS middleware to allow all origins
# This ensures the frontend team is not blocked by CORS errors during local development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include the prediction endpoints
app.include_router(predict_router)

# Simple health-check endpoint
@app.get("/")
async def health_check():
    """
    Root endpoint to verify the API server is running.
    """
    return {"status": "API is running"}

# Command to run the server:
# uvicorn backend.api_server.main:app --reload
