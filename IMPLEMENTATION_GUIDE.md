# Grad-CAM & Confusion Matrix Implementation Guide

## Current Status

✅ **Grad-CAM Heatmap** - READY for testing
- Flask backend generates heatmap after each prediction
- Saves with unique filename: `gradcam_YYYYMMDD_HHMMSS_UUID_imagename.png`
- Overlays heatmap on original image with 50% opacity
- Creates 3-panel visualization

⚠️ **Confusion Matrix** - REQUIRES test dataset
- Script exists: `generate_test_confusion_matrix.py`
- Test dataset directory is EMPTY - needs to be populated
- Currently shows "Confusion Matrix Not Generated Yet"

---

## Quick Start (Test Grad-CAM)

### 1. Ensure Flask is Running

**In PowerShell terminal:**
```powershell
cd C:\Users\riyak\OneDrive\Desktop\project-WDD-front
& ".\.venv1\Scripts\Activate.ps1"
python app.py
```

You should see:
```
✓ Model loaded successfully
✓ Grad-CAM utilities loaded successfully
Running on http://localhost:5000
```

### 2. Open Browser

Visit: `http://localhost:5000`

### 3. Upload a Wheat Leaf Image

- Click "Upload Image"
- Select any `.jpg`, `.png`, or `.jpeg` file
- Click "Analyze"

### 4. Check Results Page

You should see:
- **Original image** on the left
- **Grad-CAM heatmap overlay** on the right (shows disease areas in red/yellow)
- **Disease prediction** with confidence percentage
- **(If test images exist)** Confusion matrix below

---

## Grad-CAM Heatmap Details

### What Gets Generated

When you upload an image, Flask creates:

```
static/results/gradcam_20260401_143022_abc123_imagename.png
```

This image contains:
- **Panel 1**: Original image
- **Panel 2**: Pure heatmap (Grad-CAM gradient)
- **Panel 3**: Heatmap overlaid on original (50% opacity)

### How It Works

1. **Load image** → Preprocess to 128×128
2. **Model prediction** → Get disease class & confidence
3. **Detect last conv layer** → Automatically find the layer to visualize
4. **Compute gradients** → TensorFlow calculates gradients with respect to conv outputs
5. **Weight activations** → Overlay gradients on feature maps
6. **Create heatmap** → Normalize and apply Jet colormap
7. **Save visualization** → 3-panel figure to static/results/
8. **Return filename** → Include in JSON response to frontend
9. **Display in UI** → JavaScript renders the image with cache-busting timestamp

---

## Confusion Matrix Details

### What Needs to Happen

To generate the confusion matrix, you need test images in:

```
wheat-disease-detection/dataset/test/
├── Brown_rust/
│   ├── image1.jpg
│   ├── image2.jpg
│   └── ... (dozens more)
├── Healthy/
│   ├── image1.jpg
│   └── ...
└── Yellow_rust/
    ├── image1.jpg
    └── ...
```

### Option A: Use Training Images as Test Set (Quick)

If you don't have test images, you can use training images:

```powershell
# In PowerShell
$source = "C:\Users\riyak\OneDrive\Desktop\project-WDD-front\wheat-disease-detection\dataset\train"
$dest = "C:\Users\riyak\OneDrive\Desktop\project-WDD-front\wheat-disease-detection\dataset\test"

# Copy first 20 images from each class
Get-ChildItem "$source\Brown_rust" -File | Select-Object -First 20 | ForEach-Object { Copy-Item $_.FullName "$dest\Brown_rust\" }
Get-ChildItem "$source\Healthy" -File | Select-Object -First 20 | ForEach-Object { Copy-Item $_.FullName "$dest\Healthy\" }
Get-ChildItem "$source\Yellow_rust" -File | Select-Object -First 20 | ForEach-Object { Copy-Item $_.FullName "$dest\Yellow_rust\" }
```

### Option B: Download/Create Test Dataset

Get test images from:
- Kaggle Wheat Disease dataset
- Your own collected images
- Split your training data

Place them in `wheat-disease-detection/dataset/test/` by class

### Generate Confusion Matrix

Once test images are in place:

```powershell
& ".\.venv1\Scripts\Activate.ps1"
python generate_test_confusion_matrix.py
```

This will:
- Process all test images (~5-10 minutes for 400+ images)
- Generate predictions for each
- Create confusion matrix heatmap
- Save `static/results/confusion_matrix_test.png`
- Show accuracy metrics in console

---

## Troubleshooting

### Grad-CAM not showing

**Check 1: Flask console**
Look for this after uploading:
```
[Grad-CAM Generation]
  ✓ Heatmap generated successfully
  ✓ Heatmap saved successfully
```

If you see errors, check:
- Model loaded? (`✓ Model loaded successfully` in startup)
- TensorFlow available? (`✓ Grad-CAM utilities loaded` in startup)
- Image saved? Check `static/uploads/`
- File created? Check `static/results/`

**Check 2: Browser Console (F12)**

Open browser DevTools → Network tab:
- Upload image
- Look for `/api/predict` request
- Check response JSON
- Should have `"gradcam_image": "gradcam_...png"`

**Check 3: Check files manually**

```powershell
# List recently modified files in results folder
Get-ChildItem static/results/ -File | Sort-Object LastWriteTime -Descending | Select-Object -First 5
```

### "Heatmap not found" on page

Heatmap was generated but image failed to load:
- File might not exist (check step above)
- Wrong permissions
- Browser cache (hard refresh: Ctrl+Shift+R)
- Try different image

### Flask won't start

**Error: "No module named 'tensorflow.python'"**
```powershell
# Activate venv first!
& ".\.venv1\Scripts\Activate.ps1"
python app.py
```

**Error: "Address already in use"**
```powershell
# Kill process using port 5000
Get-Process | Where-Object { ... } | Stop-Process
# OR change port in Flask
python app.py --port 5001
```

### Confusion matrix not showing

**Step 1: Do you have test images?**
```powershell
(Get-ChildItem -Recurse "wheat-disease-detection/dataset/test" -File).Count
# Should be > 0
```

**Step 2: Generate the matrix**
```powershell
& ".\.venv1\Scripts\Activate.ps1"
python generate_test_confusion_matrix.py
```

**Step 3: Check output file**
```powershell
ls static/results/confusion_matrix_test.png
# Should exist and be > 50KB
```

---

## File References

### Backend Files

| File | Purpose | Status |
|------|---------|--------|
| `app.py` | Flask API with Grad-CAM generation | ✅ Fixed |
| `wheat-disease-detection/utils/gradcam.py` | GradCAM class | ✅ Enhanced |
| `wheat-disease-detection/utils/visualize.py` | Heatmap visualization | ✅ Enhanced |
| `generate_test_confusion_matrix.py` | CM generation script | ✅ Created |

### Frontend Files

| File | Purpose | Status |
|------|---------|--------|
| `static/js/results.js` | Display Grad-CAM & CM images | ✅ Updated |
| `templates/results.html` | Results page template | ✓ Works |

### Generated Files

| File | When Created | Purpose |
|------|------|---------|
| `static/results/gradcam_*.png` | Each prediction | Per-prediction heatmap |
| `static/results/confusion_matrix_test.png` | Once (script run) | Model evaluation |

---

## Next Steps

### Immediate (Test Grad-CAM)
1. ✅ Flask running with TensorFlow
2. ⏳ Upload image to `http://localhost:5000`
3. ⏳ Check Grad-CAM heatmap appears

### Short-term (Set up Confusion Matrix)
1. Copy 20-50 images from training to test/ folder per class
2. Run `python generate_test_confusion_matrix.py`
3. Test image upload again to see confusion matrix

### Long-term (Production)
1. Collect proper test dataset (different from training)
2. Re-run confusion matrix generation
3. Document model performance metrics
4. Deploy to production with both visualizations

---

## Technical Notes

### Grad-CAM Implementation
- Uses TensorFlow's GradientTape for automatic differentiation
- Last convolutional layer is detected automatically
- Handles both 2D and 3D heatmaps
- Falls back to simpler method if gradient computation fails
- Output normalized to [0, 1] for proper visualization
- Overlayed with 50% alpha blending for clarity

### Confusion Matrix Generation
- Processes all test images sequentially
- Predicts each image to get true vs predicted labels
- Uses sklearn's confusion_matrix() and seaborn heatmap
- Shows classification breakdown by disease class
- Calculates overall accuracy

### File Naming Strategy
- Grad-CAM: `gradcam_YYYYMMDD_HHMMSS_XXXXXXXX_original.png`
  - Timestamp prevents overwrites
  - UUID adds uniqueness within same second
  - Original filename for traceability

- Confusion Matrix: `confusion_matrix_test.png`
  - Static name (overwritten on regeneration)
  - Same path for easy reference

---

## API Responses

### /api/predict (After Grad-CAM Fix)

```json
{
  "image_name": "20260401_143022_wheat_leaf.jpg",
  "predicted_disease": "Brown_rust",
  "confidence": 0.943,
  "confidence_percentage": "94.3%",
  "gradcam_image": "gradcam_20260401_143022_abc123_leaf.png",
  "test_confusion_matrix": "confusion_matrix_test.png",
  "severity_level": "Moderate Infection",
  "all_predictions": {
    "Brown_rust": 0.943,
    "Healthy": 0.041,
    "Yellow_rust": 0.016
  },
  "disease_info": { ... },
  "treatment_recommendations": [ ... ]
}
```

### Key Fields
- `gradcam_image`: Filename of the generated heatmap (null if generation failed)
- `test_confusion_matrix`: Filename of pre-generated confusion matrix (null if not run)

---

## Environment

- **Python**: 3.11.9
- **TensorFlow**: 2.21.0
- **scikit-learn**: 1.8.0
- **matplotlib**: (specified in requirements)
- **seaborn**: (specified in requirements)
- **Flask**: (specified in requirements)

All installed in: `C:\Users\riyak\OneDrive\Desktop\project-WDD-front\.venv1\`

---

## Support

For issues:

1. Check Flask console output (most informative)
2. Check browser console (F12)
3. Check file system (static/results/, static/uploads/)
4. Run diagnostic script: `python diagnostic.py`
5. Check terminal output for import errors

Ask for help with specific error messages from console output.
