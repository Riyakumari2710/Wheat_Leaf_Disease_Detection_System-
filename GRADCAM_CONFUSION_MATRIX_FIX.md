# Wheat Disease Detection - Grad-CAM & Confusion Matrix Fix

## Overview

This document explains the fixes for:
1. **Grad-CAM Heatmap Generation** - Now generates and overlays heatmap on original image
2. **Confusion Matrix** - Now displays real confusion matrix from test dataset (not per-prediction probabilities)

## What's Been Fixed

### 1. Grad-CAM Heatmap (Per Prediction)

**Problem**: Heatmap was not generating or displaying
**Solution**: 
- Improved error handling and logging in GradCAM class
- Enhanced heatmap visualization and overlay
- Better normalization and resizing
- Falls back gracefully to simple overlay if matplotlib fails

**How it works**:
1. When you upload an image, the Flask backend runs Grad-CAM analysis
2. The heatmap is overlaid on the original image with 50% opacity
3. A 3-panel visualization is created showing: Original | Heatmap | Overlay
4. Saved with unique filename: `gradcam_YYYYMMDD_HHMMSS_UUID_imagename.png`
5. Displayed on results page under "Grad-CAM Heatmap Analysis"

### 2. Confusion Matrix (Model Evaluation)

**Problem**: Was showing per-prediction probability distribution instead of real confusion matrix
**Solution**:
- Created separate `generate_test_confusion_matrix.py` script
- Generates confusion matrix from entire test dataset
- Shows true vs predicted classification for all test images
- Pre-generated and stored as static `confusion_matrix_test.png`
- Displayed in results under "Model Evaluation" section

---

## Step-by-Step Usage

### Step 1: Generate Test Confusion Matrix

Run this command **once** to generate the test dataset confusion matrix:

```bash
python generate_test_confusion_matrix.py
```

**What this does**:
- Loads your trained model from `wheat-disease-detection/results/wheat_disease_model.h5`
- Processes all images in test dataset: `wheat-disease-detection/dataset/test/`
- For each test image:
  - Loads and preprocesses the image
  - Runs model prediction
  - Collects predictions and true labels
- Generates confusion matrix showing:
  - Rows = True disease class
  - Columns = Predicted disease class
  - Diagonal values = Correct classifications
- Saves visualization to `static/results/confusion_matrix_test.png`

**Output Example**:
```
Confusion Matrix:
Brown_rust    Healthy    Yellow_rust
[120, 5,      10]        ← Brown_rust (true)
[3,   95,     2]         ← Healthy (true)
[8,   2,      105]       ← Yellow_rust (true)

Test Dataset Statistics:
  Total images: 435  
  Correct predictions: 320
  Overall Accuracy: 73.56%
```

### Step 2: Upload Images for Per-Prediction Grad-CAM

Once the script runs:

1. Open webpage: `http://localhost:5000`
2. Click "Upload Image" and select a wheat leaf image
3. The Flask backend will:
   - Save the uploaded image with timestamp
   - Load the model if needed
   - Generate Grad-CAM heatmap analysis
   - Create 3-panel visualization (Original | Heatmap | Overlay)
   - Save visualization with unique filename
4. Results page displays:
   - **Original image** on the left
   - **Grad-CAM heatmap** on the right (showing red/yellow areas of disease detection)
   - **Disease prediction** with confidence percentage
   - **Test confusion matrix** (pre-generated) showing overall model performance
   - **Classification details** with per-class probabilities

---

## File Locations

```
project-WDD-front/
├── generate_test_confusion_matrix.py      [NEW - Run once to generate test CM]
├── app.py                                   [MODIFIED - Fixed Grad-CAM & CM handling]
├── static/results/
│   ├── confusion_matrix_test.png           [GENERATED - Run script above]
│   ├── gradcam_20260401_143022_abc123_leaf.png  [Per-prediction heatmaps]
│   └── ...
├── static/js/results.js                    [MODIFIED - Display both visualizations]
├── wheat-disease-detection/utils/
│   ├── gradcam.py                          [IMPROVED - Better error handling]
│   └── visualize.py                        [IMPROVED - Better overlay & logging]
└── templates/results.html
```

---

## Troubleshooting

### Grad-CAM not showing on results page

**Check 1**: Look at Flask console output
```
[Grad-CAM Generation]
  ✓ Heatmap generated successfully
  ✓ Heatmap saved successfully to /path/to/static/results/gradcam_...png
```

If you see `✗` errors, the heatmap generation failed. Check:
- Is model loaded? Look for `[Model Loading]` section
- Is image preprocessed? Look for `[Prediction Pipeline]` section  
- Are there TensorFlow errors? Check Python terminal for exceptions

**Check 2**: Browser network tab (Press F12)
- Go to Network tab
- Submit image prediction
- Look for requests to `/api/predict` 
- Check response JSON:
  - Should have `"gradcam_image": "gradcam_20260401_...png"`
  - Should NOT be null

**Check 3**: File system
- Check if file exists: `static/results/gradcam_*.png`
- Check file size - should be > 50KB for 128x128 image
- Try opening it directly: `http://localhost:5000/static/results/gradcam_20260401_...png`

### Test Confusion Matrix not showing

**Check 1**: Has the script been run?
```bash
python generate_test_confusion_matrix.py
```
This must be run **before** uploading images. It takes 5-10 minutes for typical dataset.

**Check 2**: File exists?
```
static/results/confusion_matrix_test.png
```
Should be about 50-100KB

**Check 3**: Results page shows alternative message?
If confusion matrix image doesn't exist, you'll see:
```
Confusion Matrix Not Generated Yet

To generate the test confusion matrix, run:
python generate_test_confusion_matrix.py
```

### "Heatmap visualization will be generated during analysis" placeholder

This means `prediction.gradcam_image` is null in JavaScript. 

**Debugging steps**:

1. **Check Flask logs** during prediction:
```
[Grad-CAM Generation]
  ✓ Successfully saved 3-panel visualization to /path/to/static/results/gradcam_...
  ✓ Heatmap saved successfully (12345 bytes)
```

2. **Check API response**:
```javascript
// In browser console
fetch('/api/latest-prediction')
  .then(r => r.json())
  .then(p => console.log(p.gradcam_image))
  // Should print: "gradcam_20260401_...png" (not null)
```

3. **Check file creation**:
```bash
# In terminal
ls -la static/results/gradcam_*.png  # Should show files
```

4. **If everything looks good**, restart Flask server:
```bash
# Stop: Ctrl+C in terminal running app.py
# Start: python app.py
```

---

## Technical Details

### Grad-CAM Workflow

```
Upload Image
    ↓
Preprocess (128x128, normalize)
    ↓
Model Prediction
    ↓
Get Last Conv Layer (e.g., 'conv_layer_128')
    ↓
Create Grad Model (outputs: conv_output, predictions)
    ↓
Compute Gradients (∂predictions/∂conv_output)
    ↓
Pool Gradients (average across spatial dims)
    ↓
Weight Conv Outputs (element-wise multiply)
    ↓
Create Heatmap (reduce across channels, ReLU)
    ↓
Normalize [0, 1]
    ↓
Resize to Original Image Size
    ↓
Apply Jet Colormap
    ↓
Overlay on Original (50% alpha)
    ↓
Create 3-Panel Vis (Matplotlib)
    ↓
Save to /static/results/
    ↓
Return Filename in JSON
    ↓
Display on Results Page
```

### Confusion Matrix Workflow

```
Run: python generate_test_confusion_matrix.py
    ↓
Load Model & Class Names
    ↓
For Each Test Image:
    ├─ Load & Preprocess
    ├─ Model Predict
    ├─ Collect: (true_label, predicted_label)
    ↓
Generate Confusion Matrix (sklearn)
    ├─ Rows = True Classes
    ├─ Cols = Predicted Classes
    ├─ Cells = Count of Predictions
    ↓
Create Heatmap Visualization (seaborn)
    ├─ Annotate with counts
    ├─ Blue colormap (lighter = fewer)
    ↓
Save → /static/results/confusion_matrix_test.png
    ↓
Display on All Results Pages (Pre-generated)
```

---

## Code Changes Summary

### app.py
- Lines 482-488: Check for existing test confusion matrix instead of generating per-prediction
- Lines 569-574: Updated result dictionary to include `test_confusion_matrix` field
- Removed: Per-prediction confusion matrix generation code

### results.js  
- Lines 283-318: Replaced "Model Confidence Heatmap" section
- Now displays test confusion matrix with explanation
- Shows instructions if confusion matrix not yet generated

### gradcam.py
- Enhanced `__init__` with logging
- Improved `generate_heatmap` method with detailed logging at each step
- Better error messages and fallback mechanisms

### visualize.py
- Improved `save_heatmap_visualization` with better error handling
- Added detailed logging
- Proper heatmap normalization and resizing
- Better fallback to OpenCV if matplotlib fails

---

## Expected Results

### After running generate_test_confusion_matrix.py:
✓ `static/results/confusion_matrix_test.png` created
✓ Console shows confusion matrix values and accuracy
✓ Script completes in 5-10 minutes

### After uploading image:
✓ Grad-CAM heatmap generated and saved
✓ Results page shows:
  - Original image (left)
  - Grad-CAM heatmap overlay (right)
  - 3-panel comparison in results folder
  - Test confusion matrix below (pre-generated)

### Results page displays:
```
[Uploaded Image] [Grad-CAM Heatmap with Overlay]

Disease Prediction: Brown_rust (85.3% confidence)
Severity Level: Moderate Infection

Model Evaluation - Test Confusion Matrix
[Pre-generated confusion matrix image]
Overall Accuracy: 73.56% on test dataset
```

---

## Performance Tips

- **First prediction**: Takes 2-3 seconds (model loading)
- **Subsequent predictions**: Takes 1-2 seconds (model cached)
- **Test CMscript**: Takes 5-10 minutes for 400+ test images
  - Shows progress every 10 images per class
  - Can close and restart safely (reads from directory)

---

## Next Steps

1. **Run the confusion matrix generation script** (one time):
   ```bash
   python generate_test_confusion_matrix.py
   ```

2. **Test with an image upload**:
   - Open http://localhost:5000
   - Upload a wheat leaf image
   - Check that Grad-CAM heatmap appears
   - Check that test confusion matrix appears

3. **Verify files**:
   - Check `static/results/` folder for generated images
   - Check file sizes and timestamps

4. **If issues occur**:
   - Check Flask console output (detailed logging)
   - Check browser F12 network tab
   - Refer to troubleshooting section above
