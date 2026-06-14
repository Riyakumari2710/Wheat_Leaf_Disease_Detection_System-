#!/usr/bin/env python3
"""
Setup test dataset from training data.
This script copies a subset of training images to the test folder.
Useful for initial testing of confusion matrix generation.

Usage:
    python setup_test_dataset.py [NUM_PER_CLASS]
    
Example:
    python setup_test_dataset.py 20  # Copy 20 images per class
"""

import os
import sys
import shutil
from pathlib import Path
import random

def copy_images(source_dir, dest_dir, num_images=20, seed=42):
    """
    Copy random images from source to destination directory.
    
    Args:
        source_dir: Source directory with images
        dest_dir: Destination directory
        num_images: Number of images to copy
        seed: Random seed for reproducibility
    
    Returns:
        Number of images copied
    """
    random.seed(seed)
    
    # Create destination if it doesn't exist
    os.makedirs(dest_dir, exist_ok=True)
    
    # Get all image files
    image_extensions = ('.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG')
    images = [f for f in os.listdir(source_dir) if f.lower().endswith(image_extensions)]
    
    # If we have fewer images than requested, use all of them
    images_to_copy = random.sample(images, min(num_images, len(images)))
    
    copied = 0
    for img in images_to_copy:
        src = os.path.join(source_dir, img)
        dst = os.path.join(dest_dir, img)
        
        # Skip if already exists
        if os.path.exists(dst):
            print(f"  ⊘ {img} (already exists)")
            continue
        
        try:
            shutil.copy2(src, dst)
            copied += 1
            print(f"  ✓ {img} ({os.path.getsize(dst) / 1024:.1f} KB)")
        except Exception as e:
            print(f"  ✗ {img} - {e}")
    
    return copied

def main():
    """Setup test dataset"""
    print("\n" + "="*70)
    print("TEST DATASET SETUP")
    print("="*70)
    
    # Parse arguments
    if len(sys.argv) > 1:
        try:
            num_per_class = int(sys.argv[1])
        except ValueError:
            print("Invalid argument. Usage: python setup_test_dataset.py [NUM_PER_CLASS]")
            return False
    else:
        num_per_class = 20  # Default
    
    print(f"\nCopying {num_per_class} images per class to test set...\n")
    
    # Paths
    base_dir = os.path.dirname(os.path.abspath(__file__))
    train_dir = os.path.join(base_dir, 'wheat-disease-detection', 'dataset', 'train')
    test_dir = os.path.join(base_dir, 'wheat-disease-detection', 'dataset', 'test')
    
    # Check if train directory exists
    if not os.path.exists(train_dir):
        print(f"✗ Training directory not found: {train_dir}")
        return False
    
    print(f"Source: {train_dir}")
    print(f"Destination: {test_dir}\n")
    
    # Copy images for each class
    class_names = ['Brown_rust', 'Healthy', 'Yellow_rust']
    total_copied = 0
    
    for class_name in class_names:
        source_class_dir = os.path.join(train_dir, class_name)
        dest_class_dir = os.path.join(test_dir, class_name)
        
        if not os.path.exists(source_class_dir):
            print(f"⚠ {class_name}: Source directory not found")
            continue
        
        print(f"[{class_name}]")
        copied = copy_images(source_class_dir, dest_class_dir, num_per_class)
        total_copied += copied
        print(f"  → Copied {copied} images\n")
    
    # Summary
    print("="*70)
    print(f"Total images copied: {total_copied}")
    print("="*70)
    
    if total_copied > 0:
        print(f"""
✓ Test dataset setup complete!

Next steps:
  1. Generate confusion matrix:
     python generate_test_confusion_matrix.py
     
  2. Upload images to test Grad-CAM:
     http://localhost:5000
     
  3. You should now see both:
     - Grad-CAM heatmap
     - Confusion matrix visualization
""")
        return True
    else:
        print("\n✗ No images were copied. Check that:")
        print("  - Training images exist in wheat-disease-detection/dataset/train/")
        print("  - Class directories exist: Brown_rust/, Healthy/, Yellow_rust/")
        return False

if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1)
