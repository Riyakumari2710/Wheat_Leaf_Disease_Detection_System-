# Simple Leaf Heatmap Generation - Quick Reference

## Overview
This generates colorful heatmaps from leaf images using basic image processing **without** Grad-CAM or deep learning.

## Key Concept
**JET Colormap**: Blue (low intensity) → Green (medium) → Red/Yellow (high intensity/infection)

## Complete Working Code

### Full Production Version (~300 lines)
**File:** `simple_leaf_heatmap.py`

Features:
- Complete error handling
- Multiple colormaps comparison
- Batch processing
- Detailed logging
- Professional visualization

```bash
python simple_leaf_heatmap.py
```

### Minimal Version (~30 lines)
**File:** `simple_heatmap_minimal.py`

Just the essentials:
```python
import cv2
import numpy as np
import matplotlib.pyplot as plt

# 1. Load image
img = cv2.imread('image.jpg')
img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

# 2. Convert to grayscale
img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# 3. Apply Gaussian blur
img_blurred = cv2.GaussianBlur(img_gray, (15, 15), 0)

# 4. Normalize to 8-bit
img_normalized = cv2.normalize(img_blurred, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)

# 5. Create heatmap
heatmap = cv2.applyColorMap(img_normalized, cv2.COLORMAP_JET)
heatmap_rgb = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)

# 6. Create overlay
overlay = cv2.addWeighted(img, 0.5, heatmap, 0.5, 0)
overlay_rgb = cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)

# 7. Display
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
axes[0].imshow(img_rgb)
axes[1].imshow(heatmap_rgb)
axes[2].imshow(overlay_rgb)
plt.show()
```

## Step-by-Step Explanation

### Step 1: Load Image
```python
img = cv2.imread('image.jpg')
```
- Loads image in BGR format (OpenCV default)
- Returns numpy array: shape (height, width, 3)

### Step 2: Convert Color Spaces
```python
img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # For display
img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)  # For intensity
```
- BGR → RGB: OpenCV uses BGR, but matplotlib uses RGB
- BGR → GRAY: Single channel intensity (0-255 for each pixel)

### Step 3: Apply Gaussian Blur
```python
img_blurred = cv2.GaussianBlur(img_gray, (15, 15), 0)
```
- Smooths image using Gaussian kernel
- (15, 15) = kernel size (must be odd)
- Reduces noise and artifacts
- 0 = sigma (auto-calculated from kernel size)

### Step 4: Normalize to 8-bit
```python
img_normalized = cv2.normalize(img_blurred, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
```
- Ensures values are in 0-255 range (required for colormaps)
- cv2.NORM_MINMAX: scales to [0, 255]
- cv2.CV_8U: 8-bit unsigned integer

### Step 5: Apply JET Colormap
```python
heatmap = cv2.applyColorMap(img_normalized, cv2.COLORMAP_JET)
```
- Maps grayscale (0-255) to colors
- JET: Blue (0) → Green (128) → Red (255)
- Output is BGR colored image

### Step 6: Create Overlay
```python
overlay = cv2.addWeighted(img, 0.5, heatmap, 0.5, 0)
```
- Blends two images: 50% original + 50% heatmap
- Formula: `dst = src1 * alpha + src2 * beta + gamma`
- Shows both original and heatmap information

### Step 7: Display with Matplotlib
```python
plt.imshow(img_rgb)  # Display numpy array as image
plt.show()           # Show the figure window
```

## Color Interpretation

### JET Colormap Meaning
```
Dark Blue    → Low intensity (healthy leaf)
Light Blue   → Lower-medium intensity
Cyan/Green   → Medium intensity (possible disease)
Yellow       → High intensity (likely disease)
Red          → Very high intensity (severe disease)
Dark Red     → Maximum intensity (most infected)
```

### What Causes High Intensity?
- **Leaf defects** (cracks, holes)
- **Disease symptoms** (spots, lesions, rust)
- **Strong shadows** (shaded areas)
- **Surface texture** (bumpy/rough areas)

## Different Colormaps

OpenCV supports multiple colormaps:

```python
cv2.COLORMAP_JET        # Blue-Green-Red (most common)
cv2.COLORMAP_HOT        # Black-Red-Yellow-White
cv2.COLORMAP_VIRIDIS    # Purple-Green-Yellow
cv2.COLORMAP_PLASMA     # Purple-Pink-Yellow
cv2.COLORMAP_INFERNO    # Black-Purple-Yellow
cv2.COLORMAP_TWILIGHT   # Purple-Red-Blue (cyclic)
```

### Compare Colormaps
```python
# See all colormaps on same image
colormaps = [
    ('JET', cv2.COLORMAP_JET),
    ('HOT', cv2.COLORMAP_HOT),
    ('VIRIDIS', cv2.COLORMAP_VIRIDIS),
]

for name, cmap in colormaps:
    heatmap = cv2.applyColorMap(img_normalized, cmap)
    # Display...
```

## Usage Examples

### Example 1: Single Image
```bash
python simple_leaf_heatmap.py
```
Automatically finds first image in dataset and generates heatmap.

### Example 2: Specific Image
```python
from simple_leaf_heatmap import create_simple_heatmap

result = create_simple_heatmap(
    'path/to/image.jpg',
    'output/heatmap.png',
    target_size=(224, 224)
)
```

### Example 3: Batch Processing
```python
from simple_leaf_heatmap import batch_heatmap_generation

results = batch_heatmap_generation(
    'path/to/images/',
    'output/heatmaps/'
)
```

### Example 4: Compare Colormaps
```python
from simple_leaf_heatmap import compare_colormaps

compare_colormaps('image.jpg')
```

## Output Files

### Each run generates:
1. **heatmap.png** - Combined 4-panel figure
   - Panel 1: Original image
   - Panel 2: Grayscale
   - Panel 3: Heatmap
   - Panel 4: Overlay

2. **heatmap_heatmap_only.png** - Just the colored heatmap

3. **heatmap_overlay.png** - Just the blended overlay

## Customization

### Change Gaussian Blur Strength
```python
# Less blur (sharper)
img_blurred = cv2.GaussianBlur(img_gray, (5, 5), 0)

# More blur (smoother)
img_blurred = cv2.GaussianBlur(img_gray, (25, 25), 0)

# Much more blur (heavily smoothed)
img_blurred = cv2.GaussianBlur(img_gray, (51, 51), 0)
```

### Change Overlay Opacity
```python
# More original, less heatmap
overlay = cv2.addWeighted(img, 0.7, heatmap, 0.3, 0)

# Less original, more heatmap
overlay = cv2.addWeighted(img, 0.2, heatmap, 0.8, 0)

# Pure heatmap (no original)
overlay = heatmap
```

### Change Image Size
```python
# Larger image
result = create_simple_heatmap(img_path, output_path, target_size=(448, 448))

# Smaller image
result = create_simple_heatmap(img_path, output_path, target_size=(112, 112))
```

## Advantages vs Grad-CAM

| Feature | Simple Heatmap | Grad-CAM |
|---------|---|---|
| Computational Cost | ⚡ Very fast | 🐢 Slower |
| Requires GPU | ❌ No | ✅ Yes (optional) |
| Interpretability | 🟢 Simple | 🔴 Complex |
| Accuracy | ⚠ Basic intensity-based | ✅ Deep learning-based |
| Setup Time | ⚡ Minutes | ⏱️ Hours |
| Code Complexity | 📝 ~50 lines | 📚 ~500 lines |

**Use Simple Heatmap When:**
- You want quick visualization
- You don't need ML-based analysis
- You want to see intensity/texture patterns
- You're experimenting with parameters

**Use Grad-CAM When:**
- You need ML model predictions
- You want to understand model decisions
- You need high accuracy explanation
- You have trained a deep learning model

## Troubleshooting

| Problem | Cause | Solution |
|---------|-------|----------|
| All black heatmap | Image is too dark | Increase brightness or blur less |
| All white heatmap | Image is too bright | Decrease brightness or blur more |
| No variation in heatmap | Image is uniform | Try normalizing differently or adjusting contrast |
| Slow performance | Large image size | Reduce target_size parameter |
| plt.show() doesn't display | Jupyter/headless environment | Save to file instead: plt.savefig() |

## Files Provided

1. **simple_leaf_heatmap.py** (Production)
   - Full-featured version
   - ~300 lines with comments
   - Error handling
   - Multiple functions
   - Batch processing

2. **simple_heatmap_minimal.py** (Quick Version)
   - Minimal version
   - ~60 lines
   - Just the essentials
   - Great for learning

3. **SIMPLE_HEATMAP_QUICK_REFERENCE.md** (This File)
   - Quick reference guide
   - Usage examples
   - Customization tips
   - Troubleshooting

## Next Steps

1. ✅ **Run the basic example:**
   ```bash
   python simple_heatmap_minimal.py
   ```

2. ✅ **Try the full version:**
   ```bash
   python simple_leaf_heatmap.py
   ```

3. ✅ **Integrate into your app:**
   ```python
   from simple_leaf_heatmap import create_simple_heatmap
   # Use in Flask app or other projects
   ```

4. ✅ **Experiment with parameters:**
   - Different blur kernels
   - Different colormaps
   - Different opacity levels

---

**Status:** ✅ Simple heatmap generation ready to use!
