"""
MINIMAL Simple Heatmap Generator
Quick reference with just the essentials - ~60 lines of code
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt


def simple_heatmap_minimal(image_path):
    """
    Minimal version: Create heatmap in just a few steps.
    """
    
    # 1. Load image
    img = cv2.imread(image_path)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # 2. Convert to grayscale
    img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # 3. Apply Gaussian blur for smoothing
    img_blurred = cv2.GaussianBlur(img_gray, (15, 15), 0)
    
    # 4. Normalize to 8-bit (required for colormap)
    img_normalized = cv2.normalize(img_blurred, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
    
    # 5. Apply JET colormap (Red=High intensity, Blue=Low intensity)
    heatmap = cv2.applyColorMap(img_normalized, cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    
    # 6. Create overlay (50% heatmap + 50% original)
    img_resized = cv2.resize(img, (img_normalized.shape[1], img_normalized.shape[0]))
    overlay = cv2.addWeighted(img_resized, 0.5, heatmap, 0.5, 0)
    overlay_rgb = cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)
    
    # 7. Display results
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    axes[0].imshow(img_rgb)
    axes[0].set_title('Original Image', fontsize=12, fontweight='bold')
    axes[0].axis('off')
    
    axes[1].imshow(heatmap_rgb)
    axes[1].set_title('Heatmap (Red=High, Blue=Low)', fontsize=12, fontweight='bold')
    axes[1].axis('off')
    
    axes[2].imshow(overlay_rgb)
    axes[2].set_title('Overlay', fontsize=12, fontweight='bold')
    axes[2].axis('off')
    
    plt.tight_layout()
    plt.show()
    
    return heatmap, overlay


if __name__ == "__main__":
    # Example usage
    image_path = 'test_image.jpg'  # Change to your image path
    
    try:
        heatmap, overlay = simple_heatmap_minimal(image_path)
        print("✓ Heatmap generated and displayed successfully!")
    except Exception as e:
        print(f"Error: {e}")
        print("\nUsage: python simple_heatmap_minimal.py")
        print("Then update image_path to your image file")
