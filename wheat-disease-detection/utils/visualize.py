import os
os.environ['MPLBACKEND'] = 'Agg'  # Use non-interactive backend

import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Set non-interactive backend
import matplotlib.pyplot as plt
from PIL import Image
import warnings
warnings.filterwarnings('ignore')


def save_heatmap_visualization(original_image, heatmap, disease_class, confidence, output_path):
    """
    Save heatmap visualization with original image and overlayed heatmap.
    Generates a 3-panel figure: [Original | Raw Heatmap | Overlay]
    
    Args:
        original_image: Original image as numpy array (BGR format from OpenCV)
        heatmap: Grad-CAM heatmap (2D array with values in [0, 1])
        disease_class: Predicted disease class name
        confidence: Prediction confidence score
        output_path: Path to save the combined visualization
        
    Returns:
        overlayed: The overlayed image as numpy array
    """
    print(f"[Heatmap Visualization]")
    
    try:
        # Validate inputs
        if original_image is None:
            raise ValueError("Original image is None")
        
        if heatmap is None:
            raise ValueError("Heatmap is None")
        
        print(f"  Input image shape: {original_image.shape}")
        print(f"  Input heatmap shape: {heatmap.shape}")
        print(f"  Heatmap range: [{heatmap.min():.4f}, {heatmap.max():.4f}]")
        
        # Ensure heatmap is 2D
        if len(heatmap.shape) == 3:
            heatmap_2d = np.mean(heatmap, axis=-1)
            print(f"  Converted 3D heatmap to 2D: {heatmap_2d.shape}")
        else:
            heatmap_2d = heatmap.astype(np.float32)
        
        # Ensure heatmap is normalized to [0, 1]
        heatmap_min = heatmap_2d.min()
        heatmap_max = heatmap_2d.max()
        
        if heatmap_max > heatmap_min:
            heatmap_normalized = (heatmap_2d - heatmap_min) / (heatmap_max - heatmap_min)
        else:
            print(f"  ⚠ Warning: Heatmap range is empty, using as-is")
            heatmap_normalized = heatmap_2d
        
        print(f"  ✓ Heatmap normalized to [0, 1]")
        
        # Resize heatmap to match original image dimensions
        target_height, target_width = original_image.shape[:2]
        heatmap_resized = cv2.resize(heatmap_normalized, (target_width, target_height))
        print(f"  ✓ Heatmap resized to: {heatmap_resized.shape}")
        
        # Convert heatmap to 8-bit for colormap
        heatmap_uint8 = np.uint8(255 * heatmap_resized)
        
        # Apply jet colormap
        heatmap_colored = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
        print(f"  ✓ Applied JET colormap")
        
        # Create overlay with alpha blending
        alpha = 0.5
        overlayed = cv2.addWeighted(original_image, 1 - alpha, heatmap_colored, alpha, 0)
        print(f"  ✓ Created overlay with {alpha*100:.0f}% opacity")
        
        # Ensure output directory exists
        output_dir = os.path.dirname(output_path)
        os.makedirs(output_dir, exist_ok=True)
        
        # Create 3-panel matplotlib figure
        try:
            print(f"  Creating 3-panel visualization...")
            fig, axes = plt.subplots(1, 3, figsize=(18, 6))
            fig.suptitle(f'{disease_class.upper()} - Confidence: {confidence*100:.1f}%', 
                        fontsize=16, fontweight='bold', y=0.98)
            
            # Panel 1: Original Image (convert BGR to RGB for display)
            axes[0].imshow(cv2.cvtColor(original_image, cv2.COLOR_BGR2RGB))
            axes[0].set_title('Original Image', fontsize=14, fontweight='bold')
            axes[0].axis('off')
            
            # Panel 2: Raw Heatmap with jet colormap
            im_heat = axes[1].imshow(heatmap_resized, cmap='jet', vmin=0, vmax=1)
            axes[1].set_title('Grad-CAM Heatmap', fontsize=14, fontweight='bold')
            axes[1].axis('off')
            plt.colorbar(im_heat, ax=axes[1], fraction=0.046, pad=0.04, label='Activation')
            
            # Panel 3: Overlay
            axes[2].imshow(cv2.cvtColor(overlayed, cv2.COLOR_BGR2RGB))
            axes[2].set_title(f'Prediction: {disease_class}\n{confidence*100:.1f}% Confidence', 
                             fontsize=14, fontweight='bold')
            axes[2].axis('off')
            
            plt.tight_layout()
            plt.savefig(output_path, dpi=100, bbox_inches='tight', facecolor='white')
            plt.close()
            
            if os.path.exists(output_path):
                file_size = os.path.getsize(output_path)
                print(f"  ✓ Saved 3-panel visualization")
                print(f"    Path: {output_path}")
                print(f"    Size: {file_size} bytes")
                return overlayed
            else:
                print(f"  ✗ File was not created by matplotlib")
                raise Exception("matplotlib.savefig did not create file")
                
        except Exception as plt_error:
            print(f"  ⚠ Matplotlib visualization failed: {plt_error}")
            print(f"    Attempting fallback: save overlay with cv2.imwrite...")
            
            # Fallback: Save simple overlay image
            success = cv2.imwrite(output_path, overlayed)
            if success:
                print(f"  ✓ Saved fallback overlay image")
                print(f"    Path: {output_path}")
                return overlayed
            else:
                raise Exception(f"cv2.imwrite failed for {output_path}")
    
    except Exception as e:
        print(f"  ✗ Heatmap visualization failed: {e}")
        import traceback
        traceback.print_exc()
        raise


def overlay_heatmap(image_path, heatmap, output_path, alpha=0.4):
    """
    Create and save a heatmap overlay from an image file path.
    
    Args:
        image_path: Path to the original image
        heatmap: Grad-CAM heatmap (2D array normalized to [0, 1])
        output_path: Path to save the visualization
        alpha: Overlay opacity (0-1)
    
    Returns:
        overlayed: The overlayed image as numpy array
    """
    try:
        print(f"[Overlay Heatmap]")
        
        # Read original image
        original_image = cv2.imread(image_path)
        if original_image is None:
            raise ValueError(f"Could not read image from {image_path}")
        
        print(f"  Loaded image: {original_image.shape}")
        
        # Resize heatmap to match image
        target_height, target_width = original_image.shape[:2]
        heatmap_resized = cv2.resize(heatmap, (target_width, target_height))
        
        # Normalize heatmap
        heatmap_normalized = np.uint8(255 * np.clip(heatmap_resized, 0, 1))
        
        # Apply colormap
        heatmap_colored = cv2.applyColorMap(heatmap_normalized, cv2.COLORMAP_JET)
        
        # Create overlay
        overlayed = cv2.addWeighted(original_image, 1 - alpha, heatmap_colored, alpha, 0)
        
        # Create figure
        fig, axes = plt.subplots(1, 3, figsize=(16, 5))
        
        # Original
        axes[0].imshow(cv2.cvtColor(original_image, cv2.COLOR_BGR2RGB))
        axes[0].set_title('Original Image', fontsize=12, fontweight='bold')
        axes[0].axis('off')
        
        # Heatmap
        axes[1].imshow(heatmap_resized, cmap='jet')
        axes[1].set_title('Grad-CAM Heatmap', fontsize=12, fontweight='bold')
        axes[1].axis('off')
        
        # Overlay
        axes[2].imshow(cv2.cvtColor(overlayed, cv2.COLOR_BGR2RGB))
        axes[2].set_title('Overlay', fontsize=12, fontweight='bold')
        axes[2].axis('off')
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=100, bbox_inches='tight')
        plt.close()
        
        print(f"  ✓ Overlay saved to {output_path}")
        return overlayed
        
    except Exception as e:
        print(f"  ✗ Overlay creation failed: {e}")
        raise
