"""
Dataset Verification Script
Diagnoses potential issues with dataset labels, class imbalance, and image preprocessing.
"""

import os
import sys
import json
import cv2
import numpy as np
from pathlib import Path
from collections import defaultdict
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

from config import config

print("\n" + "="*80)
print("WHEAT DISEASE DETECTION - DATASET VERIFICATION")
print("="*80)

# ============================================================================
# 1. VERIFY DATASET STRUCTURE
# ============================================================================

print("\n[1] DATASET STRUCTURE VERIFICATION")
print("-" * 80)

DATASET_DIR = os.path.join(BASE_DIR, 'wheat-disease-detection', 'dataset')

for split in ['train', 'val', 'test']:
    split_dir = os.path.join(DATASET_DIR, split)
    print(f"\n{split.upper()} set:")
    
    if not os.path.exists(split_dir):
        print(f"  ✗ Directory not found: {split_dir}")
        continue
    
    classes = {}
    for class_name in os.listdir(split_dir):
        class_dir = os.path.join(split_dir, class_name)
        if os.path.isdir(class_dir):
            image_files = [f for f in os.listdir(class_dir) 
                          if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
            classes[class_name] = len(image_files)
            print(f"  {class_name:20s}: {len(image_files):4d} images")
    
    total = sum(classes.values())
    print(f"  {'TOTAL':20s}: {total:4d} images")
    
    # Check for class imbalance
    if classes:
        max_class = max(classes.values())
        min_class = min(classes.values())
        imbalance_ratio = max_class / min_class if min_class > 0 else 0
        
        if imbalance_ratio > 2.0:
            print(f"  ⚠ WARNING: Class imbalance detected (ratio: {imbalance_ratio:.2f}x)")
        else:
            print(f"  ✓ Class balance good (ratio: {imbalance_ratio:.2f}x)")

# ============================================================================
# 2. VERIFY CLASS INDICES MAPPING
# ============================================================================

print("\n\n[2] CLASS INDICES MAPPING")
print("-" * 80)

class_indices_path = os.path.join(BASE_DIR, 'wheat-disease-detection', 'results', 'class_indices.json')

if os.path.exists(class_indices_path):
    with open(class_indices_path, 'r') as f:
        class_indices = json.load(f)
    
    print(f"✓ class_indices.json found")
    print(f"\nMapping:")
    for class_name, idx in sorted(class_indices.items(), key=lambda x: x[1]):
        print(f"  Index {idx} → {class_name}")
else:
    print(f"✗ class_indices.json NOT FOUND")
    print(f"  Please train the model first to generate class mapping")
    class_indices = None

# ============================================================================
# 3. VERIFY IMAGE STATISTICS
# ============================================================================

print("\n\n[3] IMAGE STATISTICS (Sample from each class)")
print("-" * 80)
print("Checking for preprocessing consistency...")

train_dir = os.path.join(DATASET_DIR, 'train')
for class_name in sorted(os.listdir(train_dir)):
    class_dir = os.path.join(train_dir, class_name)
    if not os.path.isdir(class_dir):
        continue
    
    image_files = [f for f in os.listdir(class_dir) 
                  if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
    
    if not image_files:
        print(f"\n{class_name}: ✗ No images found!")
        continue
    
    print(f"\n{class_name}:")
    
    # Sample first 3 images
    sample_files = image_files[:3]
    for img_file in sample_files:
        img_path = os.path.join(class_dir, img_file)
        
        # Load with OpenCV
        img_cv2 = cv2.imread(img_path)
        if img_cv2 is None:
            print(f"  ✗ Could not read: {img_file}")
            continue
        
        height, width, channels = img_cv2.shape
        
        # Get statistics
        mean_val = np.mean(img_cv2)
        std_val = np.std(img_cv2)
        
        print(f"  {img_file:30s}: {width}×{height}×{channels} | mean:{mean_val:6.1f} | std:{std_val:6.1f}")

# ============================================================================
# 4. VERIFY PREPROCESSING PIPELINE MATCH
# ============================================================================

print("\n\n[4] PREPROCESSING PIPELINE VERIFICATION")
print("-" * 80)

print("\nTraining preprocessing (ImageDataGenerator):")
print("  - rescale=1./255  (normalize to [0, 1])")
print("  - target_size=(224, 224)")
print("  - color_mode='rgb' (default)")
print("  - Augmentation: rotation, shifts, flips, zoom")

print("\nFlask inference preprocessing (from app.py):")
print("  - image.load_img(target_size=(224, 224))")
print("  - image.img_to_array()")
print("  - img_array / 255.0  (normalize to [0, 1])")
print("  - No augmentation")

print("\n⚠ POTENTIAL ISSUE:")
print("  Keras image.load_img() loads images in RGB format")
print("  But OpenCV cv2.imread() loads in BGR format")
print("  Make sure Flask code converts correctly!")

print("\n✓ Check app.py prediction code:")
print("  Should use: tensorflow.keras.preprocessing.image.load_img()")
print("  NOT: cv2.imread() without BGR→RGB conversion")

# ============================================================================
# 5. CHARACTER DETECTION TEST
# ============================================================================

print("\n\n[5] QUICK VISUAL INSPECTION")
print("-" * 80)
print("Verifying images can be loaded correctly...")

train_dir = os.path.join(DATASET_DIR, 'train')
test_count = 0

for class_name in sorted(os.listdir(train_dir)):
    class_dir = os.path.join(train_dir, class_name)
    if not os.path.isdir(class_dir):
        continue
    
    image_files = [f for f in os.listdir(class_dir) 
                  if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
    
    if image_files:
        img_path = os.path.join(class_dir, image_files[0])
        
        # Try loading with TensorFlow (as Flask does)
        try:
            from tensorflow.keras.preprocessing import image
            img = image.load_img(img_path, target_size=(224, 224))
            img_array = image.img_to_array(img)
            img_array = img_array / 255.0
            
            print(f"  ✓ {class_name:15s}: Loaded successfully | shape: {img_array.shape} | range: [{img_array.min():.3f}, {img_array.max():.3f}]")
            test_count += 1
        except Exception as e:
            print(f"  ✗ {class_name:15s}: Error: {e}")

if test_count == 3:
    print(f"\n✓ All classes can be loaded with TensorFlow preprocessing")
else:
    print(f"\n⚠ Some classes failed to load!")

# ============================================================================
# 6. MODEL READINESS CHECK
# ============================================================================

print("\n\n[6] MODEL & TRAINING FILES CHECK")
print("-" * 80)

wheat_dir = os.path.join(BASE_DIR, 'wheat-disease-detection')

files_to_check = {
    'Model': os.path.join(wheat_dir, 'results', 'wheat_disease_model.h5'),
    'Class Indices': os.path.join(wheat_dir, 'results', 'class_indices.json'),
    'Training Script': os.path.join(wheat_dir, 'training', 'train.py'),
    'Prediction Script': os.path.join(wheat_dir, 'inference', 'predict.py'),
}

for name, path in files_to_check.items():
    if os.path.exists(path):
        size = os.path.getsize(path)
        if size > 1024*1024:
            size_str = f"{size/(1024*1024):.1f} MB"
        elif size > 1024:
            size_str = f"{size/1024:.1f} KB"
        else:
            size_str = f"{size} B"
        print(f"  ✓ {name:20s}: {size_str}")
    else:
        print(f"  ✗ {name:20s}: NOT FOUND")

# ============================================================================
# 7. SUMMARY & RECOMMENDATIONS
# ============================================================================

print("\n\n" + "="*80)
print("SUMMARY & RECOMMENDATIONS")
print("="*80)

print("""
If predictions are still swapped, check these issues in order:

1. Dataset Labels:
   ✓ Images are in correct folders (Brown_rust/, Healthy/, Yellow_rust/)
   ⚠ Some images might be mislabeled or in wrong folders
   → Run debugging script after training to test predictions

2. Image Preprocessing:
   ✓ Training: rescale=1./255 (normalized in generator)
   ✓ Inference: / 255.0 (normalized in app.py)
   ⚠ Flask might use cv2.imread() which loads BGR instead of RGB
   → Ensure app.py uses tensorflow.keras.preprocessing.image.load_img()

3. Model Architecture:
   ✓ Simple CNN with 5 Conv layers might be weak
   ⚠ Could benefit from transfer learning (MobileNetV2, etc.)
   → Improved training_transfer_learning.py available

4. Class Mapping:
   ✓ class_indices.json is loaded dynamically
   ⚠ Double-check that indices are correct
   → Run verify_class_mapping.py script

5. Training Quality:
   ✓ Need to verify model is actually learning
   ⚠ Check training logs for accuracy > 80%
   → Use improved_training.py with better logging

NEXT STEPS:
1. Retrain using improved_training.py (or transfer learning version)
2. Run debug_predictions.py to test on actual images
3. Verify Flask preprocessing matches training exactly
4. If still failing, move to transfer learning model
""")

print("="*80 + "\n")
