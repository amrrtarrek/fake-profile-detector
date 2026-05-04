/**
 * UI Logic for Fake Profile Detector
 * Handles DOM events, state management, and updates the interface based on API responses.
 */

document.addEventListener('DOMContentLoaded', () => {
    // 1. Element Caching
    const tabManual = document.getElementById('tab-manual');
    const tabUrl = document.getElementById('tab-url');
    const formManual = document.getElementById('form-manual');
    const formUrl = document.getElementById('form-url');
    
    const bioText = document.getElementById('bio_text');
    const charCounter = document.getElementById('char-counter');
    
    const loadingSpinner = document.getElementById('loading-spinner');
    const resultsContainer = document.getElementById('results-container');
    const predictionResult = document.getElementById('prediction-result');
    const confidenceScore = document.getElementById('confidence-score');
    
    const rawFeaturesContainer = document.getElementById('raw-features-container');
    const rawFeaturesText = document.getElementById('raw-features');
    
    const btnSubmitManual = document.getElementById('btn-submit-manual');
    const btnSubmitUrl = document.getElementById('btn-submit-url');

    let currentMode = 'manual'; // 'manual' or 'url'
    const MAX_BIO_LENGTH = 150;

    // 2. Tab Switching Logic
    tabManual.addEventListener('click', () => {
        if (currentMode === 'manual') return;
        currentMode = 'manual';
        
        tabManual.classList.add('active');
        tabUrl.classList.remove('active');
        
        formManual.classList.remove('hidden');
        formUrl.classList.add('hidden');
        
        hideResults();
    });

    tabUrl.addEventListener('click', () => {
        if (currentMode === 'url') return;
        currentMode = 'url';
        
        tabUrl.classList.add('active');
        tabManual.classList.remove('active');
        
        formUrl.classList.remove('hidden');
        formManual.classList.add('hidden');
        
        hideResults();
    });

    // 3. Smart Bio Logic (Character Counter)
    bioText.addEventListener('input', () => {
        const length = bioText.value.length;
        charCounter.textContent = `Characters: ${length} / ${MAX_BIO_LENGTH}`;
        
        if (length > MAX_BIO_LENGTH) {
            charCounter.classList.add('text-warning');
        } else {
            charCounter.classList.remove('text-warning');
        }
    });

    // 4. Form Submission Logic
    formManual.addEventListener('submit', async (e) => {
        e.preventDefault();
        
        const profileData = {
            username: document.getElementById('username').value.trim(),
            bio_text: bioText.value, // keep raw spacing/newlines
            follower_count: parseInt(document.getElementById('follower_count').value, 10),
            following_count: parseInt(document.getElementById('following_count').value, 10)
        };

        await processSubmission(() => analyzeData(profileData), btnSubmitManual);
    });

    formUrl.addEventListener('submit', async (e) => {
        e.preventDefault();
        const url = document.getElementById('profile_url').value.trim();
        await processSubmission(() => analyzeUrl(url), btnSubmitUrl);
    });

    // Centralized submission handler to reduce duplicated code
    async function processSubmission(apiCallFn, activeBtn) {
        setLoadingState(activeBtn, true);

        try {
            const responseData = await apiCallFn();
            displayResult(responseData);
        } catch (error) {
            displayError(error.message);
        } finally {
            setLoadingState(activeBtn, false);
        }
    }

    // 5. State Management & Rendering
    function setLoadingState(btn, isLoading) {
        if (isLoading) {
            btn.disabled = true;
            btn.textContent = 'Analyzing...';
            hideResults();
            loadingSpinner.classList.remove('hidden');
        } else {
            loadingSpinner.classList.add('hidden');
            btn.disabled = false;
            btn.textContent = currentMode === 'manual' ? 'Analyze Profile' : 'Analyze URL';
        }
    }

    function hideResults() {
        resultsContainer.classList.add('hidden');
        resultsContainer.classList.remove('glow-green', 'glow-red');
        rawFeaturesContainer.classList.add('hidden');
    }

    function displayResult(data) {
        const isFake = data.prediction.toLowerCase() === 'fake';
        
        // Render prediction text
        predictionResult.textContent = isFake ? 'Fake Profile Detected' : 'Real Profile';
        
        // Render percentage confidence
        const percentage = (data.confidence_score * 100).toFixed(1);
        confidenceScore.textContent = `${percentage}%`;

        // Apply dynamic glowing border and shadow
        if (isFake) {
            resultsContainer.classList.add('glow-red');
        } else {
            resultsContainer.classList.add('glow-green');
        }

        // Render Raw Features block so the user can see what was scraped or entered
        if (data.raw_features) {
            rawFeaturesText.textContent = JSON.stringify(data.raw_features, null, 2);
            rawFeaturesContainer.classList.remove('hidden');
        }

        // Reveal the main container
        resultsContainer.classList.remove('hidden');
    }

    function displayError(message) {
        predictionResult.textContent = 'Analysis Failed';
        confidenceScore.textContent = message;
        resultsContainer.classList.add('glow-red');
        rawFeaturesContainer.classList.add('hidden');
        resultsContainer.classList.remove('hidden');
    }
});
