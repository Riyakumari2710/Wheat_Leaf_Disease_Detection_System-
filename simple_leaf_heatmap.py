"""
Simple Heatmap Generation for Leaf Images
Without Grad-CAM or Deep Learning Methods

This script demonstrates basic image processing to create heatmaps:
1. Load image with OpenCV
2. Convert color spaces
3. Apply Gaussian blur
4. Generate heatmap with colormap
5. Overlay on original image
6. Display with matplotlib
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
import os
from pathlib import Path


def load_image(image_path, target_size=(224, 224)):
    """
    Load and resize image from file.
    
    Args:
        image_path: Path to image file
        target_size: Tuple (height, width) for resizing
        
    Returns:
        BGR image as numpy array
    """
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")
    
    # Load image in BGR format (OpenCV default)
    img_bgr = cv2.imread(image_path)
    
    if img_bgr is None:
        raise ValueError(f"Could not read image: {image_path}")
    
    # Resize to target size
    img_resized = cv2.resize(img_bgr, target_size)
    
    return img_resized


def create_simple_heatmap(image_path, output_path='heatmap_output.png', target_size=(224, 224)):
    """
    Create a simple heatmap from a leaf image using image intensity.
    
    Red/Yellow regions indicate high-intensity (potentially infected) areas.
    Blue regions indicate low-intensity areas.
    
    Args:
        image_path: Path to input image
        output_path: Path to save output visualization
        target_size: Image size (height, width)
    """
    
    print("\n" + "="*70)
    print("SIMPLE HEATMAP GENERATION")
    print("="*70)
    
    # ========================================================================
    # STEP 1: Load Image
    # ========================================================================
    print("\n[Step 1] Loading Image")
    
    img_bgr = load_image(image_path, target_size)
    print(f"  ✓ Image loaded: {img_bgr.shape}")
    print(f"    - Shape: (height={img_bgr.shape[0]}, width={img_bgr.shape[1]}, channels={img_bgr.shape[2]})")
    print(f"    - Data type: {img_bgr.dtype}")
    
    # ========================================================================
    # STEP 2: Convert to RGB and Grayscale
    # ========================================================================
    print("\n[Step 2] Color Space Conversion")
    
    # Convert BGR to RGB for display
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    print(f"  ✓ Converted BGR to RGB")
    
    # Convert to Grayscale (single channel intensity image)
    img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    print(f"  ✓ Converted to Grayscale")
    print(f"    - Grayscale shape: {img_gray.shape}")
    print(f"    - Intensity range: [{img_gray.min()}, {img_gray.max()}]")
    
    # ========================================================================
    # STEP 3: Apply Gaussian Blur for Smoothing
    # ========================================================================
    print("\n[Step 3] Gaussian Blur for Smoothing")
    
    # Apply Gaussian blur to smooth the image
    # kernel_size must be odd numbers
    kernel_size = 15  # Can be 5, 7, 9, 11, 13, 15, etc.
    img_blurred = cv2.GaussianBlur(img_gray, (kernel_size, kernel_size), 0)
    
    print(f"  ✓ Applied Gaussian blur (kernel size: {kernel_size}x{kernel_size})")
    print(f"    - Smoothed intensity range: [{img_blurred.min()}, {img_blurred.max()}]")
    
    # ========================================================================
    # STEP 4: Normalize to 8-bit for Colormap
    # ========================================================================
    print("\n[Step 4] Normalizing for Colormap")
    
    # Ensure image is 8-bit (0-255) for cv2.applyColorMap
    if img_blurred.dtype != np.uint8:
        # Normalize to 0-255 range
        img_normalized = cv2.normalize(img_blurred, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
    else:
        img_normalized = img_blurred
    
    print(f"  ✓ Normalized to 8-bit (0-255)")
    print(f"    - Range: [{img_normalized.min()}, {img_normalized.max()}]")
    
    # ========================================================================
    # STEP 5: Apply JET Colormap (Red=High, Blue=Low)
    # ========================================================================
    print("\n[Step 5] Applying JET Colormap")
    
    # Apply JET colormap
    # JET: Blue (low) -> Green (medium) -> Red (high)
    heatmap_colored = cv2.applyColorMap(img_normalized, cv2.COLORMAP_JET)
    
    print(f"  ✓ Applied JET colormap")
    print(f"    - Blue regions: Low intensity")
    print(f"    - Green regions: Medium intensity")
    print(f"    - Red/Yellow regions: High intensity (potentially infected)")
    print(f"    - Colored heatmap shape: {heatmap_colored.shape}")
    
    # ========================================================================
    # STEP 6: Create Overlay with Original Image
    # ========================================================================
    print("\n[Step 6] Creating Overlay")
    
    # Blend heatmap with original image
    alpha = 0.5  # 50% heatmap, 50% original
    overlay = cv2.addWeighted(img_bgr, 1 - alpha, heatmap_colored, alpha, 0)
    
    print(f"  ✓ Created overlay with {alpha*100:.0f}% opacity")
    print(f"    - Overlay shape: {overlay.shape}")
    
    # Convert overlay to RGB for display
    overlay_rgb = cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)
    
    # ========================================================================
    # STEP 7: Prepare for Display
    # ========================================================================
    print("\n[Step 7] Preparing Visualization")
    
    # Convert heatmap to RGB for display
    heatmap_rgb = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
    
    print(f"  ✓ Converted all images to RGB for matplotlib display")
    
    # ========================================================================
    # STEP 8: Display Using Matplotlib
    # ========================================================================
    print("\n[Step 8] Displaying Results")
    
    # Create figure with 4 subplots
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    fig.suptitle('Leaf Disease Heatmap Analysis (Simple Image Processing)', 
                 fontsize=16, fontweight='bold', y=0.995)
    
    # Subplot 1: Original Image
    axes[0, 0].imshow(img_rgb)
    axes[0, 0].set_title('Original Image (RGB)', fontsize=12, fontweight='bold')
    axes[0, 0].axis('off')
    
    # Subplot 2: Grayscale
    axes[0, 1].imshow(img_gray, cmap='gray')
    axes[0, 1].set_title('Grayscale (Intensity)', fontsize=12, fontweight='bold')
    axes[0, 1].axis('off')
    
    # Subplot 3: Heatmap with Colorbar
    im = axes[1, 0].imshow(heatmap_rgb)
    axes[1, 0].set_title('Heatmap (JET Colormap)', fontsize=12, fontweight='bold')
    axes[1, 0].axis('off')
    cbar = plt.colorbar(im, ax=axes[1, 0], fraction=0.046, pad=0.04, label='Intensity')
    
    # Subplot 4: Overlay
    axes[1, 1].imshow(overlay_rgb)
    axes[1, 1].set_title('Overlay (50% Heatmap + 50% Original)', fontsize=12, fontweight='bold')
    axes[1, 1].axis('off')
    
    # Tight layout
    plt.tight_layout()
    
    print(f"  ✓ Visualization prepared")
    
    # ========================================================================
    # STEP 9: Save Output
    # ========================================================================
    print("\n[Step 9] Saving Output")
    
    # Save the figure
    plt.savefig(output_path, dpi=100, bbox_inches='tight', facecolor='white')
    print(f"  ✓ Saved figure to: {output_path}")
    
    # Save individual heatmap image
    heatmap_image_path = output_path.replace('.png', '_heatmap_only.png')
    cv2.imwrite(heatmap_image_path, heatmap_colored)
    print(f"  ✓ Saved heatmap image to: {heatmap_image_path}")
    
    # Save overlay image
    overlay_image_path = output_path.replace('.png', '_overlay.png')
    cv2.imwrite(overlay_image_path, overlay)
    print(f"  ✓ Saved overlay image to: {overlay_image_path}")
    
    # ========================================================================
    # STEP 10: Display
    # ========================================================================
    print("\n[Step 10] Displaying Results")
    plt.show()
    
    print(f"\n" + "="*70)
    print("✅ HEATMAP GENERATION COMPLETE")
    print("="*70)
    
    return {
        'original': img_rgb,
        'grayscale': img_gray,
        'heatmap': heatmap_rgb,
        'overlay': overlay_rgb,
        'figure_path': output_path,
        'heatmap_path': heatmap_image_path,
        'overlay_path': overlay_image_path
    }


def compare_colormaps(image_path, target_size=(224, 224)):
    """
    Compare different colormaps on the same image.
    
    Args:
        image_path: Path to input image
        target_size: Image size (height, width)
    """
    
    print("\n" + "="*70)
    print("COMPARING DIFFERENT COLORMAPS")
    print("="*70)
    
    # Load and preprocess
    img_bgr = load_image(image_path, target_size)
    img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    img_blurred = cv2.GaussianBlur(img_gray, (15, 15), 0)
    img_normalized = cv2.normalize(img_blurred, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
    
    # Available colormaps
    colormaps = [
        ('JET', cv2.COLORMAP_JET),
        ('HOT', cv2.COLORMAP_HOT),
        ('VIRIDIS', cv2.COLORMAP_VIRIDIS),
        ('PLASMA', cv2.COLORMAP_PLASMA),
        ('INFERNO', cv2.COLORMAP_INFERNO),
        ('TWILIGHT', cv2.COLORMAP_TWILIGHT),
    ]
    
    # Create figure with subplots
    fig, axes = plt.subplots(2, 3, figsize=(16, 8))
    fig.suptitle('Comparing Different Colormaps for Disease Detection', 
                 fontsize=14, fontweight='bold')
    
    for idx, (name, colormap) in enumerate(colormaps):
        row = idx // 3
        col = idx % 3
        
        # Apply colormap
        heatmap = cv2.applyColorMap(img_normalized, colormap)
        heatmap_rgb = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
        
        # Display
        axes[row, col].imshow(heatmap_rgb)
        axes[row, col].set_title(f'{name} Colormap', fontsize=12, fontweight='bold')
        axes[row, col].axis('off')
        
        print(f"  ✓ {name} colormap applied")
    
    plt.tight_layout()
    plt.show()
    
    print(f"\n✅ Colormap comparison complete")


def batch_heatmap_generation(image_dir, output_dir='heatmap_results'):
    """
    Generate heatmaps for multiple images in a directory.
    
    Args:
        image_dir: Directory containing images
        output_dir: Directory to save results
    """
    
    print("\n" + "="*70)
    print("BATCH HEATMAP GENERATION")
    print("="*70)
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Find all image files
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']
    image_files = []
    
    for ext in image_extensions:
        image_files.extend(Path(image_dir).glob(f'*{ext}'))
        image_files.extend(Path(image_dir).glob(f'*{ext.upper()}'))
    
    print(f"\nFound {len(image_files)} images in {image_dir}")
    
    results = []
    
    for idx, image_path in enumerate(image_files, 1):
        try:
            print(f"\n[{idx}/{len(image_files)}] Processing {image_path.name}...")
            
            # Generate heatmap
            output_file = os.path.join(output_dir, f"heatmap_{image_path.stem}.png")
            result = create_simple_heatmap(str(image_path), output_file)
            
            results.append({
                'input': str(image_path),
                'output': output_file,
                'status': 'success'
            })
            
            print(f"  ✓ Saved to {output_file}")
            
        except Exception as e:
            print(f"  ✗ Error: {str(e)}")
            results.append({
                'input': str(image_path),
                'status': 'failed',
                'error': str(e)
            })
    
    print(f"\n" + "="*70)
    print(f"Batch processing complete")
    print(f"  Total images: {len(image_files)}")
    print(f"  Successful: {sum(1 for r in results if r['status'] == 'success')}")
    print(f"  Failed: {sum(1 for r in results if r['status'] == 'failed')}")
    print(f"  Output directory: {output_dir}")
    print("="*70)
    
    return results


# ============================================================================
# USAGE EXAMPLES
# ============================================================================

if __name__ == "__main__":
    
    print("\n🍃 LEAF DISEASE HEATMAP GENERATOR 🍃")
    print("Simple Image Processing (No Deep Learning)\n")
    
    # ========================================================================
    # Example 1: Single Image Heatmap
    # ========================================================================
    
    # Find a test image
    possible_paths = [
        'wheat-disease-detection/dataset/train/Brown_rust',
        'wheat-disease-detection/dataset/train/Healthy',
        'wheat-disease-detection/dataset/train/Yellow_rust',
        'uploads',
        '.'
    ]
    
    test_image = None
    for directory in possible_paths:
        if os.path.exists(directory):
            images = list(Path(directory).glob('*.jpg')) + list(Path(directory).glob('*.png'))
            if images:
                test_image = str(images[0])
                break
    
    if test_image:
        print(f"✓ Found test image: {test_image}\n")
        
        # Generate heatmap
        try:
            result = create_simple_heatmap(test_image, 'results/simple_heatmap.png')
            print(f"\n✅ Output saved!")
            print(f"   Figure: results/simple_heatmap.png")
            print(f"   Heatmap: results/simple_heatmap_heatmap_only.png")
            print(f"   Overlay: results/simple_heatmap_overlay.png")
        except Exception as e:
            print(f"❌ Error: {e}")
    else:
        print("❌ No test image found")
        print("\nUsage:")
        print("  result = create_simple_heatmap('path/to/image.jpg', 'output.png')")
        print("\nOr:")
        print("  results = batch_heatmap_generation('path/to/image/directory')")
    
    # ========================================================================
    # Example 2: Compare Different Colormaps
    # ========================================================================
    
    # Uncomment to compare colormaps
    # if test_image:
    #     compare_colormaps(test_image)
    
    # ========================================================================
    # Example 3: Batch Processing
    # ========================================================================
    
    # Uncomment to process multiple images
    # results = batch_heatmap_generation('uploads', 'heatmap_results')
    
    print("\n✅ Script ready to use!")
