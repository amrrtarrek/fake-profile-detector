/**
 * API Client for Fake Profile Detector
 * Handles communication with the FastAPI backend.
 */

const API_BASE_URL = 'http://localhost:8000';

/**
 * Internal helper to perform fetch requests with error handling.
 */
async function performFetch(endpoint, payload) {
    try {
        const response = await fetch(`${API_BASE_URL}${endpoint}`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
                'Accept': 'application/json'
            },
            body: JSON.stringify(payload)
        });

        if (!response.ok) {
            let errorMessage = `HTTP error! status: ${response.status}`;
            try {
                const errorData = await response.json();
                if (errorData.detail) {
                    errorMessage = typeof errorData.detail === 'string' 
                        ? errorData.detail 
                        : JSON.stringify(errorData.detail);
                }
            } catch (e) {
                // Ignore parsing errors
            }
            throw new Error(errorMessage);
        }

        return await response.json();

    } catch (error) {
        console.error(`Error calling ${endpoint}:`, error);
        throw error;
    }
}

/**
 * Sends manually entered profile data to the backend.
 * @param {Object} manualProfileData 
 */
async function analyzeData(manualProfileData) {
    return performFetch('/predict_data', manualProfileData);
}

/**
 * Sends a URL to the backend for scraping and analysis.
 * @param {string} profileUrl 
 */
async function analyzeUrl(profileUrl) {
    return performFetch('/predict_url', { url: profileUrl });
}
