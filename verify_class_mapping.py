"""
Verification script for Wheat Disease Detection class mapping.

This script helps diagnose label mapping issues by:
1. Loading class_indices.json saved during training
2. Verifying the class order matches dataset folder names
3. Showing the exact mapping used for predictions
4. Testing prediction on a sample image
"""

import os
import sys
import json
import numpy as np
from pathlib import Path

# Add wheat-disease-detection to path
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
WHEAT_DIR = os.path.join(BASE_DIR, 'wheat-disease-detection')
sys.path.insert(0, WHEAT_DIR)

from config import config

# ============================================
# 1. CHECK CLASS INDICES FILE
# ============================================

print("\n" + "="*70)
print("CLASS MAPPING VERIFICATION SCRIPT")
print("="*70)

class_indices_path = os.path.join(config.MODEL_DIR, 'class_indices.json')

print(f"\n[1] Checking class_indices.json file:")
print(f"    Expected path: {class_indices_path}")

if not os.path.exists(class_indices_path):
    print(f"    ✗ FILE NOT FOUND!")
    print(f"\n    This file is created during training.")
    print(f"    Please run training first with:")
    print(f"      python wheat-disease-detection/main.py --train")
    sys.exit(1)
else:
    print(f"    ✓ File exists")

# ============================================
# 2. LOAD AND DISPLAY CLASS INDICES
# ============================================

try:
    with open(class_indices_path, 'r') as f:
        class_indices = json.load(f)
    print(f"    ✓ Successfully loaded class_indices.json")
except Exception as e:
    print(f"    ✗ Error reading file: {e}")
    sys.exit(1)

print(f"\n[2] Class index mapping:")
print(f"    (This is the order the model outputs predictions in)")
print()

class_names_ordered = [None] * len(class_indices)
for class_name, index in class_indices.items():
    class_names_ordered[index] = class_name
    print(f"    Index {index} → Class: {class_name}")

# ============================================
# 3. VERIFY AGAINST DATASET FOLDERS
# ============================================

print(f"\n[3] Comparing with dataset folder structure:")

dataset_dir = os.path.join(BASE_DIR, 'wheat-disease-detection', 'dataset', 'train')
if os.path.exists(dataset_dir):
    folder_names = sorted([d for d in os.listdir(dataset_dir) 
                          if os.path.isdir(os.path.join(dataset_dir, d))])
    
    print(f"    Found {len(folder_names)} classes in training dataset:")
    for folder in folder_names:
        print(f"    - {folder}")
    
    # Check if they match
    if set(folder_names) == set(class_indices.keys()):
        print(f"\n    ✓ Class indices match dataset folders")
    else:
        print(f"\n    ✗ MISMATCH between indices and dataset!")
        print(f"      Dataset classes: {folder_names}")
        print(f"      Index classes:   {list(class_indices.keys())}")
        print(f"      Missing from indices: {set(folder_names) - set(class_indices.keys())}")
        print(f"      Extra in indices: {set(class_indices.keys()) - set(folder_names)}")
else:
    print(f"    ⚠ Dataset directory not found at {dataset_dir}")

# ============================================
# 4. VERIFY FLASK CONFIG MATCHES
# ============================================

print(f"\n[4] Comparing with Flask config:")
print(f"    config.CLASS_NAMES: {config.CLASS_NAMES}")
print(f"    Loaded class order: {class_names_ordered}")

if config.CLASS_NAMES == class_names_ordered:
    print(f"    ✓ Flask config matches training class order")
else:
    print(f"    ⚠ Flask config DOES NOT match training order")
    print(f"      This could cause incorrect predictions!")
    print(f"      The Flask app will load from class_indices.json, so it's OK.")

# ============================================
# 5. TEST PREDICTION LABELS
# ============================================

print(f"\n[5] Simulating prediction output:")
print(f"    When model outputs [score0, score1, score2]:")
print(f"    The arg_max determines which class is predicted.")

sample_outputs = [
    np.array([0.9, 0.05, 0.05]),  # First index highest
    np.array([0.05, 0.9, 0.05]),  # Second index highest
    np.array([0.05, 0.05, 0.9]),  # Third index highest
]

for i, output in enumerate(sample_outputs):
    predicted_idx = np.argmax(output)
    predicted_class = class_names_ordered[predicted_idx]
    print(f"\n    Output {i+1}: {output}")
    print(f"    → argmax index: {predicted_idx}")
    print(f"    → Predicted class: {predicted_class}")

# ============================================
# 6. TEST ON REAL IMAGE (if available)
# ============================================

print(f"\n[6] Testing on sample images (if available):")

try:
    from tensorflow.keras.models import load_model
    from tensorflow.keras.preprocessing import image as tf_image
    import tensorflow as tf
    
    model_path = config.get_model_path()
    
    if not os.path.exists(model_path):
        print(f"    ℹ Model file not found at {model_path}")
        print(f"      Please train the model first.")
    else:
        print(f"    Loading model from {model_path}...")
        model = load_model(model_path)
        print(f"    ✓ Model loaded successfully")
        
        # Find a test image
        test_dirs = [
            os.path.join(WHEAT_DIR, 'dataset', 'test'),
            os.path.join(WHEAT_DIR, 'dataset', 'train'),
        ]
        
        test_image_found = False
        for test_dir in test_dirs:
            if not os.path.exists(test_dir):
                continue
            
            for root, dirs, files in os.walk(test_dir):
                for file in files:
                    if file.lower().endswith(('.jpg', '.jpeg', '.png')):
                        test_image_path = os.path.join(root, file)
                        class_folder = os.path.basename(root)
                        
                        print(f"\n    Testing image: {file}")
                        print(f"    From folder: {class_folder}")
                        
                        img = tf_image.load_img(test_image_path, target_size=(224, 224))
                        img_array = tf_image.img_to_array(img)
                        img_array = np.expand_dims(img_array, axis=0)
                        img_array = img_array / 255.0
                        
                        predictions = model.predict(img_array, verbose=0)
                        predicted_idx = np.argmax(predictions[0])
                        predicted_class = class_names_ordered[predicted_idx]
                        confidence = predictions[0][predicted_idx]
                        
                        print(f"    Prediction: {predicted_class} ({confidence:.2%})")
                        
                        if predicted_class.lower() == class_folder.lower():
                            print(f"    ✓ Correct!")
                        else:
                            print(f"    ✗ Incorrect (expected {class_folder})")
                        
                        test_image_found = True
                        break
                
                if test_image_found:
                    break
            
            if test_image_found:
                break
        
        if not test_image_found:
            print(f"    ℹ No test images found")

except ImportError as e:
    print(f"    ⚠ Cannot test on real images: TensorFlow not available")
except Exception as e:
    print(f"    ⚠ Error during image test: {e}")

# ============================================
# SUMMARY
# ============================================

print(f"\n" + "="*70)
print("SUMMARY")
print("="*70)
print(f"""
The Flask app now loads CLASS_NAMES from class_indices.json dynamically.

Class prediction order:
  {class_names_ordered}

When uploading images:
  - Brown_rust images should have index {class_indices.get('Brown_rust', '?')} in model output
  - Healthy images should have index {class_indices.get('Healthy', '?')} in model output
  - Yellow_rust images should have index {class_indices.get('Yellow_rust', '?')} in model output

If predictions are still wrong:
  1. Check that training data is organized correctly in dataset/train/
  2. Re-run training to regenerate class_indices.json
  3. Check Flask logs for the loaded class order
  4. Verify image preprocessing (size, normalization)
""")

print("="*70 + "\n")
