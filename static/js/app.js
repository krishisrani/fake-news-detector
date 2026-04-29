/**
 * Fake News Detector
 * Frontend Logic
 */

const sampleTexts = {
    real: `WASHINGTON (Reuters) - The head of a conservative Republican faction in the U.S. Congress, who voted this month for a huge expansion of the national debt to pay for tax cuts, called himself a "fiscal conservative" on Sunday and urged budget restraint in 2018. In keeping with a sharp pivot under way among Republicans, U.S. Representative Mark Meadows, speaking on CBS' "Face the Nation," drew a hard line on federal spending, which lawmakers are bracing to do battle over in January.`,

    fake: `BREAKING: Scientists have discovered that drinking lemon juice mixed with baking soda can cure all forms of cancer within just 48 hours!! The government has been hiding this miracle cure for decades. A whistleblower leaked documents showing that hospitals know about this but refuse to tell patients. Share this before they delete it!!!`
};

function clearInput() {
    const input = document.getElementById('news-input');
    if (input) {
        input.value = '';
        input.focus();
    }
}

function loadSample(type) {
    const input = document.getElementById('news-input');
    if (input && sampleTexts[type]) {
        input.value = sampleTexts[type];
    }
}

async function analyzeNews() {
    const input = document.getElementById('news-input');
    const btn = document.getElementById('btn-analyze');
    const resultCard = document.getElementById('result-card');
    const errorCard = document.getElementById('error-card');

    if (!input || !btn) return;

    const text = input.value.trim();

    if (text.length < 20) {
        showError('Please enter at least 20 characters of text to analyze.');
        return;
    }

    // Processing state
    btn.innerText = 'Analyzing...';
    btn.disabled = true;
    if (resultCard) resultCard.classList.add('hidden');
    if (errorCard) errorCard.classList.add('hidden');

    try {
        const response = await fetch('/predict', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({ text: text })
        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.error || 'Server error during prediction.');
        }

        displayResult(data);

    } catch (error) {
        showError(error.message);
    } finally {
        btn.innerText = 'Analyze Content';
        btn.disabled = false;
    }
}

function displayResult(data) {
    const resultCard = document.getElementById('result-card');
    const resultLabel = document.getElementById('result-label');
    const confidenceValue = document.getElementById('confidence-value');
    const explanationText = document.getElementById('explanation-text');

    if (!resultCard) return;

    const isReal = data.prediction === 'Real News';
    
    // Set classes and content
    resultCard.className = `result-box ${isReal ? 'result-real' : 'result-fake'}`;
    resultLabel.innerText = data.prediction;
    confidenceValue.innerText = `${data.confidence}%`;
    explanationText.innerText = data.explanation;

    resultCard.classList.remove('hidden');
}

function showError(message) {
    const errorCard = document.getElementById('error-card');
    const errorText = document.getElementById('error-text');
    
    if (errorCard && errorText) {
        errorText.innerText = message;
        errorCard.classList.remove('hidden');
    }
}
