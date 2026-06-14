/**
 * Results.js - Handle results page interactions and dynamic data fetching
 * 
 * CRITICAL FIX: This fetches prediction data via API instead of relying on
 * server-side rendering, preventing stale prediction caching issues.
 */

let probabilityChart = null;
let currentPrediction = null;

document.addEventListener('DOMContentLoaded', async function() {
    await fetchAndDisplayPrediction();
    setupEventListeners();
});

/**
 * Fetch prediction data from API to ensure fresh data
 * This solves the caching problem where old predictions were displayed
 */
async function fetchAndDisplayPrediction() {
    try {
        // Get prediction ID from URL parameter if available
        const urlParams = new URLSearchParams(window.location.search);
        const predictionId = urlParams.get('prediction_id');
        
        // Determine which endpoint to use
        let apiUrl = '/api/latest-prediction';
        if (predictionId) {
            apiUrl = `/api/prediction/${encodeURIComponent(predictionId)}`;
        }
        
        console.log(`[Results] Fetching prediction from: ${apiUrl}`);
        console.log(`[Results] Prediction ID from URL: ${predictionId || 'none'}`);
        
        const response = await fetch(apiUrl, {
            method: 'GET',
            headers: {
                'Cache-Control': 'no-cache'
            }
        });
        
        console.log(`[Results] API Response status: ${response.status}`);
        console.log(`[Results] Response headers:`, {
            'Content-Type': response.headers.get('Content-Type'),
            'Cache-Control': response.headers.get('Cache-Control')
        });
        
        if (!response.ok) {
            const errorData = await response.json();
            console.error(`[Results] API Error (${response.status}):`, errorData);
            
            if (response.status === 404) {
                console.warn('[Results] No predictions found (404)');
                showNoPredictionMessage('No predictions found. Upload an image first.');
                return;
            }
            throw new Error(`Failed to fetch prediction: ${response.statusText}`);
        }
        
        currentPrediction = await response.json();
        console.log(`[Results] Received prediction:`, currentPrediction);
        console.log(`[Results] Prediction keys:`, Object.keys(currentPrediction));
        
        // Validate prediction has required fields
        if (!currentPrediction || typeof currentPrediction !== 'object') {
            console.error('[Results] Invalid prediction data:', currentPrediction);
            showNoPredictionMessage('Prediction data is invalid or empty');
            return;
        }
        
        // Render the prediction data on the page
        renderPredictionResults(currentPrediction);
        
    } catch (error) {
        console.error('[Results] Error fetching prediction:', error);
        console.error('[Results] Error stack:', error.stack);
        showNoPredictionMessage(`Error loading prediction: ${error.message}`);
    }
}

/**
 * Dynamically render prediction results on the page
 */
function renderPredictionResults(prediction) {
    const mainContent = document.querySelector('.container.py-5');
    
    // Validate minimum required fields
    if (!prediction || !prediction.predicted_disease) {
        console.error('[Results] Missing required prediction fields:', prediction);
        showNoPredictionMessage('Prediction data is incomplete or missing required fields');
        return;
    }
    
    // Verify essential properties exist and have safe values
    try {
        // These validations prevent "split of undefined" errors
        const timestamp = prediction.timestamp || new Date().toISOString();
        const predictionId = prediction.prediction_id || 'unknown-' + Date.now();
        const imageName = prediction.image_name || 'unknown.jpg';
        const originalFilename = prediction.original_filename || 'unknown';
        const disease = prediction.predicted_disease || 'Unknown Disease';
        const confidence = prediction.confidence !== undefined ? prediction.confidence : 0;
        const confidencePercentage = prediction.confidence_percentage || '0.0%';
        const severity = prediction.severity_level || 'Unknown';
        const severityPercentage = prediction.severity_percentage || 0;
        
        console.log('[Results] Validated prediction data successfully');
    } catch (error) {
        console.error('[Results] Error validating prediction:', error);
        showNoPredictionMessage('Error validating prediction data');
        return;
    }
    
    // Clear existing content (keep the class for styling)
    mainContent.innerHTML = '';
    
    // Safe accessor functions for potentially undefined properties
    const getSafeDate = (isoString) => {
        if (!isoString || typeof isoString !== 'string') {
            return new Date().toISOString().split('T')[0];
        }
        try {
            return isoString.split('T')[0];
        } catch {
            return 'Unknown date';
        }
    };
    
    const getSafeId = (isoString) => {
        if (!isoString || typeof isoString !== 'string') {
            return 'unknown';
        }
        try {
            return isoString.split('T')[0];
        } catch {
            return 'unknown-id';
        }
    };
    
    // Build HTML for results
    let html = `
        <!-- Header -->
        <div class="row mb-4">
            <div class="col-lg-10 mx-auto">
                <h1 class="display-5 fw-bold text-success mb-2">
                    <i class="fas fa-check-circle"></i> Prediction Results
                </h1>
                <p class="text-muted">Detailed analysis of your wheat leaf image</p>
            </div>
        </div>

        <div class="row">
            <div class="col-lg-10 mx-auto">
                
                <!-- Main Results Card -->
                <div class="card shadow-lg border-0 mb-4 results-card">
                    <div class="card-body p-4">
                        <div class="row align-items-center">
                            <div class="col-md-8">
                                <h3 class="card-title mb-3">
                                    Detection Result
                                </h3>
                                <div class="result-item mb-3">
                                    <label class="result-label">Predicted Disease:</label>
                                    <div class="result-value">
                                        <span class="badge bg-danger" style="font-size: 18px; padding: 10px 15px; font-weight: bold;">
                                            ${escapeHtml(prediction.predicted_disease || 'Unknown')}
                                        </span>
                                    </div>
                                </div>
                                <div class="result-item mb-3">
                                    <label class="result-label">Confidence Score:</label>
                                    <div class="result-value">
                                        <strong>${prediction.confidence_percentage || '0.0%'}</strong>
                                        <div class="progress mt-2" style="height: 20px;">
                                            <div class="progress-bar bg-success" style="width: ${(prediction.confidence || 0) * 100}%;">
                                                ${Math.round((prediction.confidence || 0) * 100)}%
                                            </div>
                                        </div>
                                    </div>
                                </div>
                                <div class="result-item mb-3">
                                    <label class="result-label">Severity Level:</label>
                                    <div class="result-value">
                                        <span class="badge bg-warning text-dark">
                                            ${escapeHtml(prediction.severity_level || 'Unknown')}
                                        </span>
                                    </div>
                                </div>
                                <div class="result-item">
                                    <label class="result-label">Infected Leaf Area:</label>
                                    <div class="result-value">
                                        <strong>${prediction.severity_percentage || 0}%</strong>
                                    </div>
                                </div>
                            </div>
                            <div class="col-md-4">
                                <div class="alert alert-info">
                                    <i class="fas fa-info-circle"></i>
                                    <small>
                                        <strong>File:</strong> ${escapeHtml(prediction.original_filename || 'unknown')}<br>
                                        <strong>Time:</strong> ${getSafeDate(prediction.timestamp)}<br>
                                        <strong>ID:</strong> <code style="font-size: 10px;">${getSafeId(prediction.prediction_id)}</code>
                                    </small>
                                </div>
                            </div>
                        </div>
                    </div>
                </div>

                <!-- Images Section -->
                <div class="card shadow-lg border-0 mb-4">
                    <div class="card-header bg-success text-white">
                        <h5 class="mb-0"><i class="fas fa-images"></i> Image Analysis</h5>
                    </div>
                    <div class="card-body p-4">
                        <div class="row">
                            <div class="col-md-6">
                                <div class="analysis-image-container mb-3">
                                    <img src="${generateImageUrl(prediction.image_name || 'unknown.jpg')}" 
                                         alt="Original Image" class="img-fluid rounded border" 
                                         style="max-height: 400px; object-fit: cover; width: 100%;"
                                         onerror="this.src='data:image/svg+xml,%3Csvg xmlns=%22http://www.w3.org/2000/svg%22 width=%22400%22 height=%22400%22%3E%3Ctext x=%2250%25%22 y=%2250%25%22 text-anchor=%22middle%22 dy=%22.3em%22%3EImage Not Found%3C/text%3E%3C/svg%3E'">
                                    <p class="text-muted small mt-2 text-center">
                                        <strong>Original Image</strong>
                                    </p>
                                </div>
                            </div>
                            <div class="col-md-6">
                                ${prediction.heatmap_image ? `
                                <div class="analysis-image-container mb-3">
                                    <img src="${generateResultsImageUrl(prediction.heatmap_image)}" 
                                         alt="Infected Area Heatmap" class="img-fluid rounded border" 
                                         style="max-height: 400px; object-fit: cover; width: 100%;"
                                         onerror="this.src='data:image/svg+xml,%3Csvg xmlns=%22http://www.w3.org/2000/svg%22 width=%22400%22 height=%22400%22%3E%3Ctext x=%2250%25%22 y=%2250%25%22 text-anchor=%22middle%22 dy=%22.3em%22%3EHeatmap Not Found%3C/text%3E%3C/svg%3E'">
                                    <p class="text-muted small mt-2 text-center">
                                        <strong>Infected Area Heatmap</strong><br>
                                        <small>Red/yellow areas indicate higher intensity regions</small>
                                    </p>
                                </div>
                                ` : `
                                <div class="analysis-image-container mb-3 bg-light border rounded p-5 text-center d-flex align-items-center justify-content-center" style="height: 400px;">
                                    <div>
                                        <i class="fas fa-image text-muted" style="font-size: 3rem; opacity: 0.5;"></i>
                                        <p class="text-muted mt-3">
                                            <small>Heatmap visualization will be generated during analysis</small>
                                        </p>
                                    </div>
                                </div>
                                `}
                            </div>
                        </div>
                    </div>
                </div>

                <!-- Probability Distribution -->
                <div class="row mb-4">
                    <div class="col-md-6">
                        <div class="card shadow-lg border-0">
                            <div class="card-header bg-success text-white">
                                <h5 class="mb-0"><i class="fas fa-chart-bar"></i> Probability Distribution</h5>
                            </div>
                            <div class="card-body p-4">
                                <div id="probabilityChart-container">
                                    <canvas id="probabilityChart"></canvas>
                                </div>
                            </div>
                        </div>
                    </div>

                    <div class="col-md-6">
                        <div class="card shadow-lg border-0">
                            <div class="card-header bg-success text-white">
                                <h5 class="mb-0"><i class="fas fa-list"></i> Prediction Details</h5>
                            </div>
                            <div class="card-body p-4">
                                <div class="list-group list-group-flush">
                                    ${renderPredictionDetails(prediction['all_predictions'])}
                                </div>
                            </div>
                        </div>
                    </div>
                </div>

                <!-- Model Evaluation: Test Confusion Matrix -->
                ${prediction.test_confusion_matrix ? `
                <div class="row mb-4">
                    <div class="col-12">
                        <div class="card shadow-lg border-0">
                            <div class="card-header bg-warning text-dark">
                                <h5 class="mb-0"><i class="fas fa-chart-bar"></i> Model Evaluation - Test Confusion Matrix</h5>
                            </div>
                            <div class="card-body p-4">
                                <div class="text-center">
                                    <img src="${generateResultsImageUrl(prediction.test_confusion_matrix)}" 
                                         alt="Test Confusion Matrix" class="img-fluid rounded border" 
                                         style="max-height: 400px; object-fit: contain;"
                                         onerror="this.src='data:image/svg+xml,%3Csvg xmlns=%22http://www.w3.org/2000/svg%22 width=%22400%22 height=%22400%22%3E%3Ctext x=%2250%25%22 y=%2250%25%22 text-anchor=%22middle%22 dy=%22.3em%22%3EConfusion Matrix Not Found%3C/text%3E%3C/svg%3E'">
                                </div>
                                <p class="text-muted small mt-3 text-center">
                                    <small><strong>Model Performance on Test Dataset</strong><br>
                                    This matrix shows how many test images were correctly classified for each disease class. Diagonal values represent correct predictions.</small>
                                </p>
                                <hr>
                                <p class="text-muted small mb-0 text-center">
                                    <small><em>Note: This is a pre-generated evaluation metric based on the entire test dataset, not specific to this prediction.</em></small>
                                </p>
                            </div>
                        </div>
                    </div>
                </div>
                ` : `
                <div class="row mb-4">
                    <div class="col-12">
                        <div class="card shadow-lg border-0 bg-light">
                            <div class="card-header bg-warning text-dark">
                                <h5 class="mb-0"><i class="fas fa-chart-bar"></i> Model Evaluation - Test Confusion Matrix</h5>
                            </div>
                            <div class="card-body p-4 text-center">
                                <div class="alert alert-info mb-3" role="alert">
                                    <i class="fas fa-spinner fa-spin"></i> <strong>Confusion Matrix is Being Generated...</strong>
                                </div>
                                <p class="text-muted">
                                    The system is evaluating the model on the entire test dataset and generating the confusion matrix. This may take a few moments upon first app startup.
                                </p>
                                <p class="text-muted small mt-3">
                                    Please refresh this page in a moment if the matrix doesn't appear, or try running the manual generation script:<br>
                                    <code>python generate_test_confusion_matrix.py</code>
                                </p>
                            </div>
                        </div>
                    </div>
                </div>
                `}

                <!-- Disease Information -->
                ${renderDiseaseInfo(prediction)}

                <!-- Treatment Recommendations -->
                ${renderTreatmentRecommendations(prediction['treatment_recommendations'])}

                <!-- Action Buttons -->
                <div class="row mb-4">
                    <div class="col-12 text-center">
                        <button class="btn btn-lg btn-success me-2" id="downloadReportBtn">
                            <i class="fas fa-file-pdf"></i> Download PDF Report
                        </button>
                        <a href="/" class="btn btn-lg btn-outline-secondary">
                            <i class="fas fa-plus"></i> Upload Another Image
                        </a>
                    </div>
                </div>

            </div>
        </div>
    `;
    
    mainContent.innerHTML = html;
    
    // Initialize charts after DOM is updated
    initializeProbabilityChart(prediction['all_predictions']);
}

/**
 * Render prediction details as HTML with safe undefined checks
 */
function renderPredictionDetails(allPredictions) {
    // Safely handle undefined predictions
    if (!allPredictions || typeof allPredictions !== 'object') {
        console.warn('[Results] No all_predictions data provided');
        return '<p class="text-muted">Prediction data not available</p>';
    }
    
    // Sort by probability descending
    const sorted = Object.entries(allPredictions)
        .sort((a, b) => b[1] - a[1]);
    
    if (sorted.length === 0) {
        return '<p class="text-muted">No prediction probabilities available</p>';
    }
    
    return sorted.map(([disease, prob]) => `
        <div class="list-group-item px-0 py-3 border-0">
            <div class="d-flex justify-content-between align-items-center">
                <span>${escapeHtml(disease)}</span>
                <span class="badge bg-info">${((prob || 0) * 100).toFixed(1)}%</span>
            </div>
            <div class="progress mt-2" style="height: 8px;">
                <div class="progress-bar bg-info" style="width: ${(prob || 0) * 100}%;"></div>
            </div>
        </div>
    `).join('');
}

/**
 * Render disease information with safe undefined checks
 */
function renderDiseaseInfo(prediction) {
    const diseaseInfo = prediction.disease_info || {};
    
    // If no disease info available, return empty string
    if (!diseaseInfo || !diseaseInfo.scientific_name) {
        console.warn('[Results] No disease information available');
        return '';
    }
    
    const symptomsHtml = diseaseInfo.symptoms && Array.isArray(diseaseInfo.symptoms) && diseaseInfo.symptoms.length > 0 ? `
        <h6 class="fw-bold mt-3 mb-2"><i class="fas fa-stethoscope"></i> Symptoms:</h6>
        <ul>
            ${diseaseInfo.symptoms.map(s => `<li>${escapeHtml(s || 'Unknown symptom')}</li>`).join('')}
        </ul>
    ` : '';
    
    const causesHtml = diseaseInfo.causes && Array.isArray(diseaseInfo.causes) && diseaseInfo.causes.length > 0 ? `
        <h6 class="fw-bold mt-3 mb-2"><i class="fas fa-virus"></i> Causes:</h6>
        <ul>
            ${diseaseInfo.causes.map(c => `<li>${escapeHtml(c || 'Unknown cause')}</li>`).join('')}
        </ul>
    ` : '';
    
    return `
        <div class="card shadow-lg border-0 mb-4">
            <div class="card-header bg-success text-white">
                <h5 class="mb-0"><i class="fas fa-book"></i> Disease Information</h5>
            </div>
            <div class="card-body p-4">
                <h6 class="fw-bold mb-2">${escapeHtml(diseaseInfo.scientific_name || 'Unknown disease')}</h6>
                <p>${escapeHtml(diseaseInfo.description || 'No description available')}</p>
                ${symptomsHtml}
                ${causesHtml}
            </div>
        </div>
    `;
}

/**
 * Render treatment recommendations with safe undefined checks
 */
function renderTreatmentRecommendations(recommendations) {
    if (!recommendations || !Array.isArray(recommendations) || recommendations.length === 0) {
        console.warn('[Results] No treatment recommendations available');
        return '';
    }
    
    const recsHtml = recommendations.map((rec, idx) => `
        <div class="recommendation-item mb-3 pb-3 border-bottom">
            <div class="d-flex">
                <div class="recommendation-number">
                    <span class="badge bg-success">${idx + 1}</span>
                </div>
                <div class="ms-3 flex-grow-1">
                    <p class="mb-0">${escapeHtml(rec || 'No recommendation available')}</p>
                </div>
            </div>
        </div>
    `).join('');
    
    return `
        <div class="card shadow-lg border-0 mb-4">
            <div class="card-header bg-success text-white">
                <h5 class="mb-0"><i class="fas fa-prescription-bottle"></i> Treatment & Prevention</h5>
            </div>
            <div class="card-body p-4">
                <div class="recommendations-list">
                    ${recsHtml}
                </div>
            </div>
        </div>
    `;
}

/**
 * Display no prediction message with safe DOM manipulation
 */
function showNoPredictionMessage(message = null) {
    const mainContent = document.querySelector('.container.py-5');
    
    if (!mainContent) {
        console.error('[Results] Could not find main content container');
        return;
    }
    
    mainContent.innerHTML = `
        <div class="row">
            <div class="col-lg-8 mx-auto">
                <div class="card shadow-lg border-0 text-center py-5">
                    <div class="card-body">
                        <i class="fas fa-search display-1 text-muted mb-3"></i>
                        <h3 class="mb-3">No Predictions Yet</h3>
                        <p class="text-muted">${escapeHtml(message || 'Upload an image to see prediction results here.')}</p>
                        <a href="/" class="btn btn-lg btn-success">
                            <i class="fas fa-upload"></i> Go to Upload Page
                        </a>
                    </div>
                </div>
            </div>
        </div>
    `;
}

/**
 * HTML escape function to prevent XSS - safely handles undefined/null
 */
function escapeHtml(text) {
    if (!text || typeof text !== 'string') {
        return '';
    }
    const map = {
        '&': '&amp;',
        '<': '&lt;',
        '>': '&gt;',
        '"': '&quot;',
        "'": '&#039;'
    };
    return text.replace(/[&<>"']/g, m => map[m]);
}

/**
 * Generate correct image URL for uploaded images
 */
function generateImageUrl(imageName) {
    return `/static/uploads/${encodeURIComponent(imageName)}?t=${Date.now()}`;
}

/**
 * Generate correct image URL for results images (Grad-CAM heatmaps)
 */
function generateResultsImageUrl(imageName) {
    return `/static/results/${encodeURIComponent(imageName)}?t=${Date.now()}`;
}

function setupEventListeners() {
    const downloadBtn = document.getElementById('downloadReportBtn');
    if (downloadBtn) {
        downloadBtn.addEventListener('click', downloadReport);
    }
}

function initializeProbabilityChart(allPredictions) {
    const ctx = document.getElementById('probabilityChart');
    if (!ctx) return;

    // Use passed prediction data directly instead of parsing DOM
    if (!allPredictions || typeof allPredictions !== 'object') {
        console.warn('No prediction data provided for chart');
        return;
    }

    const labels = [];
    const data = [];
    const colors = [
        '#28a745', // Green
        '#fd7e14', // Orange
        '#dc3545'  // Red
    ];

    // Parse predictions from the provided data object
    Object.entries(allPredictions)
        .sort((a, b) => b[1] - a[1])  // Sort by probability descending
        .forEach(([disease, prob]) => {
            labels.push(disease);
            data.push(prob);
        });

    if (labels.length === 0) {
        console.warn('No disease predictions to chart');
        return;
    }

    // Create chart
    probabilityChart = new Chart(ctx, {
        type: 'bar',
        data: {
            labels: labels,
            datasets: [{
                label: 'Prediction Probability',
                data: data,
                backgroundColor: colors.slice(0, data.length),
                borderColor: colors.slice(0, data.length),
                borderWidth: 2,
                borderRadius: 8,
                hoverBackgroundColor: '#2d7f4e',
                hoverBorderColor: '#1d5f2e'
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: true,
            indexAxis: 'y',
            plugins: {
                legend: {
                    display: true,
                    position: 'top',
                    labels: {
                        font: { size: 12, weight: '600' },
                        color: '#212529',
                        padding: 15
                    }
                },
                tooltip: {
                    backgroundColor: 'rgba(0, 0, 0, 0.8)',
                    padding: 12,
                    borderRadius: 8,
                    titleFont: { size: 13, weight: 'bold' },
                    bodyFont: { size: 12 },
                    callbacks: {
                        label: function(context) {
                            return (context.parsed.x * 100).toFixed(1) + '%';
                        }
                    }
                }
            },
            scales: {
                x: {
                    beginAtZero: true,
                    max: 1,
                    ticks: {
                        callback: function(value) {
                            return (value * 100).toFixed(0) + '%';
                        },
                        font: { size: 11 }
                    },
                    grid: {
                        color: 'rgba(0, 0, 0, 0.05)',
                        drawBorder: false
                    }
                },
                y: {
                    ticks: { font: { size: 11, weight: '600' } },
                    grid: { display: false }
                }
            }
        }
    });
}

async function downloadReport() {
    const btn = document.getElementById('downloadReportBtn');
    const originalText = btn.innerHTML;
    
    try {
        btn.disabled = true;
        btn.innerHTML = '<i class="fas fa-spinner fa-spin"></i> Generating...';

        const response = await fetch('/api/download-report', {
            method: 'POST'
        });

        if (!response.ok) {
            const errorData = await response.json();
            throw new Error(errorData.error || 'Failed to generate report');
        }

        // Get the PDF blob
        const blob = await response.blob();
        
        // Create a temporary URL for the blob
        const downloadUrl = window.URL.createObjectURL(blob);
        
        // Create a temporary link and trigger download
        const link = document.createElement('a');
        link.href = downloadUrl;
        link.download = `wheat_disease_report_${new Date().toISOString().slice(0,10)}.pdf`;
        document.body.appendChild(link);
        link.click();
        document.body.removeChild(link);
        
        // Clean up
        window.URL.revokeObjectURL(downloadUrl);

        // Show success message
        showDownloadSuccess();

    } catch (error) {
        console.error('Download error:', error);
        alert('Error generating report: ' + error.message);
    } finally {
        btn.disabled = false;
        btn.innerHTML = originalText;
    }
}

function showDownloadSuccess() {
    const messageDiv = document.createElement('div');
    messageDiv.className = 'alert alert-success alert-dismissible fade show';
    messageDiv.innerHTML = `
        <i class="fas fa-check-circle"></i>
        <strong>Success!</strong> Report downloaded successfully.
        <button type="button" class="btn-close" data-bs-dismiss="alert"></button>
    `;
    
    const container = document.querySelector('.container');
    container.insertBefore(messageDiv, container.firstChild);
    
    // Auto-dismiss after 5 seconds
    setTimeout(() => {
        messageDiv.remove();
    }, 5000);
}

// Export data as CSV (optional feature)
function exportDataAsCSV() {
    const prediction = getPredictionData();
    if (!prediction) return;

    const csv = [
        ['Wheat Disease Detection Report'],
        ['Date', new Date().toLocaleDateString()],
        [],
        ['Prediction Results'],
        ['Disease', prediction.disease],
        ['Confidence', prediction.confidence],
        ['Severity Level', prediction.severity],
        ['Infected Area %', prediction.infectedArea],
        [],
        ['Disease Probabilities'],
    ];

    // Add probabilities
    Object.entries(prediction.allPredictions || {}).forEach(([disease, prob]) => {
        csv.push([disease, (prob * 100).toFixed(1) + '%']);
    });

    // Convert to CSV string
    const csvString = csv.map(row => row.join(',')).join('\n');
    
    // Trigger download
    const blob = new Blob([csvString], { type: 'text/csv' });
    const url = window.URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = `prediction_${new Date().toISOString().slice(0, 10)}.csv`;
    link.click();
    window.URL.revokeObjectURL(url);
}

function getPredictionData() {
    // Extract prediction data from page
    return {
        disease: document.querySelector('.result-badge')?.textContent || 'Unknown',
        confidence: document.querySelector('.confidence-value')?.textContent || 'N/A',
        severity: document.querySelector('.severity-badge')?.textContent || 'N/A',
        infectedArea: document.querySelector('.infected-area-value')?.textContent || 'N/A'
    };
}

// Add print functionality
function printResults() {
    window.print();
}

// Share results (if available)
function shareResults() {
    const shareData = {
        title: 'Wheat Disease Detection Results',
        text: 'Check out my wheat disease detection results!',
        url: window.location.href
    };

    if (navigator.share) {
        navigator.share(shareData).catch(err => console.log('Share failed:', err));
    } else {
        // Fallback - copy URL to clipboard
        navigator.clipboard.writeText(window.location.href).then(() => {
            alert('Results link copied to clipboard!');
        });
    }
}
