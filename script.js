document.addEventListener('DOMContentLoaded', function () {
    const form = document.getElementById('analyzerForm');
    const resultsDiv = document.getElementById('results');
    const loadingDiv = document.getElementById('loading');
    const errorDiv = document.getElementById('error');
    const analyzeBtn = document.getElementById('analyzeBtn');

    form.addEventListener('submit', async function (e) {
        e.preventDefault();

        const newsText = document.getElementById('newsText').value.trim();

        // Validate input
        if (!newsText) {
            showError('Please enter some news text to analyze.');
            return;
        }

        if (newsText.length < 20) {
            showError('Please enter at least 20 characters for analysis.');
            return;
        }

        // Hide previous results and error
        resultsDiv.classList.add('hidden');
        errorDiv.classList.add('hidden');

        // Show loading
        loadingDiv.classList.remove('hidden');
        analyzeBtn.disabled = true;
        analyzeBtn.textContent = 'Analyzing...';

        try {
            // Call the Flask backend API
            const response = await fetch('http://localhost:5000/api/predict', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                },
                body: JSON.stringify({ text: newsText })
            });

            if (!response.ok) {
                const errorData = await response.json();
                throw new Error(errorData.error || 'API request failed');
            }

            const result = await response.json();

            // Process response
            displayResults(result.prediction, result.confidence);

        } catch (error) {
            console.error('Error:', error);
            showError('Unable to connect to the backend. Make sure Flask server is running. Error: ' + error.message);
        } finally {
            loadingDiv.classList.add('hidden');
            analyzeBtn.disabled = false;
            analyzeBtn.textContent = 'Analyze News';
        }
    });

    function displayResults(prediction, confidence) {
        const predictionDiv = document.getElementById('prediction');
        const confidenceDiv = document.getElementById('confidence');

        // Set prediction with appropriate class
        if (prediction === 'True') {
            predictionDiv.textContent = '✓ Verified News';
            predictionDiv.className = 'prediction true';
        } else {
            predictionDiv.textContent = '✗ Likely Fake News';
            predictionDiv.className = 'prediction fake';
        }

        // Set confidence
        confidenceDiv.textContent = `Confidence: ${(confidence * 100).toFixed(2)}%`;

        // Show results
        resultsDiv.classList.remove('hidden');
    }

    function showError(message) {
        const errorMessage = document.getElementById('errorMessage');
        errorMessage.textContent = message;
        errorDiv.classList.remove('hidden');
    }
});
