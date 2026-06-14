"""
Prediction Debugging Script
Tests model predictions on actual dataset images to identify pattern of errors.
"""

import os
import sys
import json
import numpy as np
from pathlib import Path
from collections import defaultdict

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(BASE_DIR, 'wheat-disease-detection'))

from config import config

print("\n" + "="*80)
print("PREDICTION DEBUGGING SCRIPT")
print("="*80)

# Check for model and class indices
model_path = config.get_model_path()
class_indices_path = os.path.join(config.MODEL_DIR, 'class_indices.json')

print(f"\nModel path: {model_path}")
print(f"Exists: {'✓' if os.path.exists(model_path) else '✗'}")

print(f"\nClass indices path: {class_indices_path}")
print(f"Exists: {'✓' if os.path.exists(class_indices_path) else '✗'}")

if not os.path.exists(model_path):
    print("\n✗ Model file not found!")
    print("Please train the model first with: python wheat-disease-detection/main.py --train")
    sys.exit(1)

if not os.path.exists(class_indices_path):
    print("\n✗ Class indices file not found!")
    print("Please train the model first to generate class_indices.json")
    sys.exit(1)

# Load class indices
with open(class_indices_path, 'r') as f:
    class_indices = json.load(f)

# Create ordered class names list
class_names = [None] * len(class_indices)
for class_name, index in class_indices.items():
    class_names[index] = class_name

print(f"\n✓ Loaded class mapping:")
for i, name in enumerate(class_names):
    print(f"  Index {i} → {name}")

# Load TensorFlow and model
print("\n" + "-"*80)
print("Loading TensorFlow and model...")
print("-"*80)

try:
    import tensorflow as tf
    from tensorflow.keras.models import load_model
    from tensorflow.keras.preprocessing import image
    
    print("✓ TensorFlow imported")
    
    model = load_model(model_path)
    print(f"✓ Model loaded: {model_path}")
    print(f"  Input shape: {model.input_shape}")
    print(f"  Output shape: {model.output_shape}")
    
except Exception as e:
    print(f"✗ Error loading model: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Test predictions on dataset
print("\n" + "-"*80)
print("TESTING PREDICTIONS ON DATASET IMAGES")
print("-"*80)

DATASET_DIR = os.path.join(BASE_DIR, 'wheat-disease-detection', 'dataset')
train_dir = os.path.join(DATASET_DIR, 'train')

results_by_class = {}
confusion_matrix = np.zeros((3, 3), dtype=int)

for true_class_name in sorted(os.listdir(train_dir)):
    class_dir = os.path.join(train_dir, true_class_name)
    
    if not os.path.isdir(class_dir):
        continue
    
    true_class_idx = class_indices[true_class_name]
    results_by_class[true_class_name] = {
        'correct': 0,
        'wrong': 0,
        'predictions': defaultdict(int),
        'errors': []
    }
    
    print(f"\n{true_class_name.upper()}")
    print("="*80)
    
    image_files = [f for f in os.listdir(class_dir) 
                  if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
    
    # Test up to 10 images per class
    test_images = image_files[:10]
    
    for img_file in test_images:
        img_path = os.path.join(class_dir, img_file)
        
        try:
            # Load and preprocess exactly as Flask does
            img = image.load_img(img_path, target_size=(224, 224))
            img_array = image.img_to_array(img)
            img_array = np.expand_dims(img_array, axis=0)
            img_array = img_array / 255.0
            
            # Predict
            predictions = model.predict(img_array, verbose=0)
            predicted_idx = np.argmax(predictions[0])
            predicted_class = class_names[predicted_idx]
            confidence = predictions[0][predicted_idx]
            
            # Track results
            is_correct = (predicted_idx == true_class_idx)
            if is_correct:
                results_by_class[true_class_name]['correct'] += 1
            else:
                results_by_class[true_class_name]['wrong'] += 1
                results_by_class[true_class_name]['errors'].append({
                    'file': img_file,
                    'predicted': predicted_class,
                    'confidence': confidence
                })
            
            results_by_class[true_class_name]['predictions'][predicted_class] += 1
            confusion_matrix[true_class_idx, predicted_idx] += 1
            
            # Print result
            status = "✓" if is_correct else "✗"
            print(f"  {status} {img_file:40s} → {predicted_class:15s} ({confidence:.1%})")
            
        except Exception as e:
            print(f"  ✗ {img_file:40s} → ERROR: {e}")
    
    # Summary for this class
    total = results_by_class[true_class_name]['correct'] + results_by_class[true_class_name]['wrong']
    if total > 0:
        accuracy = results_by_class[true_class_name]['correct'] / total * 100
        print(f"\n  Accuracy for {true_class_name}: {accuracy:.1f}% ({results_by_class[true_class_name]['correct']}/{total})")

# ============================================================================
# CONFUSION MATRIX
# ============================================================================

print("\n\n" + "="*80)
print("CONFUSION MATRIX")
print("="*80)
print("\n(Rows: True Labels, Columns: Predicted Labels)\n")

print("     ", end="")
for name in class_names:
    print(f"{name:15s}", end="")
print()

for true_idx, true_name in enumerate(class_names):
    print(f"{true_name:5s}", end="")
    for pred_idx in range(len(class_names)):
        count = confusion_matrix[true_idx, pred_idx]
        print(f"{count:15d}", end="")
    print()

# ============================================================================
# ANALYSIS
# ============================================================================

print("\n\n" + "="*80)
print("ANALYSIS")
print("="*80)

print("\nPredictions by TRUE class:")
for true_class in class_names:
    print(f"\n{true_class}:")
    preds = results_by_class[true_class]['predictions']
    for pred_class, count in preds.items():
        print(f"  → {pred_class:15s}: {count} times")

print("\n" + "-"*80)
print("PATTERN DETECTION")
print("-"*80)

# Check if there's a systematic swap pattern
print("\nChecking for systematic class swaps...")

all_classes = set(class_names)

for true_class in class_names:
    preds = results_by_class[true_class]['predictions']
    
    # Check if predictions are mostly swapped to a specific class
    if preds:
        most_predicted = max(preds.items(), key=lambda x: x[1])
        if most_predicted[0] != true_class:
            percentage = (most_predicted[1] / sum(preds.values())) * 100
            if percentage > 70:
                print(f"\n⚠ {true_class} images are predicted as {most_predicted[0]} ({percentage:.0f}%)")
                print(f"  → SWAP DETECTED: {true_class} ↔ {most_predicted[0]}")

# ============================================================================
# DIAGNOSTICS
# ============================================================================

print("\n\n" + "="*80)
print("DIAGNOSTICS & RECOMMENDATIONS")
print("="*80)

print("""
If predictions show a clear pattern (e.g., all Brown_rust → Healthy):

ISSUE 1: Class Index Mismatch
  - Check class_indices.json
  - Verify Flask app loads it correctly
  - Ensure np.argmax is used correctly
  → Solution: Already fixed in app.py

ISSUE 2: Training Data Mislabeling
  - Some images might be in wrong folder
  - Check visual inspection of images in each folder
  - This script shows which images are mispredicted
  → Solution: Move mislabeled images to correct folder and retrain

ISSUE 3: Weak Model Architecture
  - Simple CNN might not learn complex features
  - Validation accuracy during training might be low
  - → Solution: Use transfer learning (MobileNetV2, ResNet50)

ISSUE 4: Preprocessing Mismatch
  - Training uses ImageDataGenerator (handles normalization)
  - Flask might use different preprocessing
  - OpenCV BGR vs Keras RGB issue
  → Solution: Use improved training with consistent preprocessing

ISSUE 5: Insufficient Training
  - Model might not have converged
  - Training accuracy > 95% but test accuracy low → overfitting
  - → Solution: More training epochs, data augmentation, regularization

NEXT STEPS:
1. Review this script's output for patterns
2. If clear mislabeling, fix dataset and retrain
3. If model is weak, use transfer learning version
4. Always verify Flask preprocessing matches training
5. Check training logs for convergence issues
""")

print("="*80 + "\n")

# Optional: Save detailed report
try:
    import json
    report_path = os.path.join(BASE_DIR, 'prediction_debug_report.json')
    report = {
        'class_indices': class_indices,
        'class_names': class_names,
        'results_by_class': results_by_class,
        'confusion_matrix': confusion_matrix.tolist()
    }
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=2)
    print(f"✓ Detailed report saved to: {report_path}")
except Exception as e:
    print(f"⚠ Could not save report: {e}")
