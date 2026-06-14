"""
Generate confusion matrix from test dataset.
Run this script once to generate the test confusion matrix visualization.
The image is saved to /static/results/confusion_matrix_test.png
"""

import os
import json
import sys
import numpy as np
import cv2
from pathlib import Path

# Add wheat-disease-detection to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'wheat-disease-detection'))

from sklearn.metrics import confusion_matrix, classification_report
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

# Suppress TensorFlow warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import tensorflow as tf
from tensorflow.keras.preprocessing import image

def load_model(model_path):
    """Load the trained model"""
    print(f"Loading model from {model_path}")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found at {model_path}")
    
    model = tf.keras.models.load_model(model_path)
    print("✓ Model loaded successfully")
    return model

def load_class_names():
    """Load class names from class_indices.json"""
    class_indices_path = 'wheat-disease-detection/results/class_indices.json'
    
    if os.path.exists(class_indices_path):
        with open(class_indices_path, 'r') as f:
            class_indices = json.load(f)
        
        # Convert {class_name: index} to [class_names ordered by index]
        class_names = [None] * len(class_indices)
        for class_name, index in class_indices.items():
            class_names[index] = class_name
        
        print(f"✓ Class names loaded: {class_names}")
        return class_names
    else:
        print(f"⚠ class_indices.json not found, using default class names")
        return ['Brown_rust', 'Healthy', 'Yellow_rust']

def generate_test_confusion_matrix():
    """
    Generate confusion matrix from test dataset and save visualization.
    """
    print("\n" + "="*70)
    print("GENERATING TEST DATASET CONFUSION MATRIX")
    print("="*70)
    
    # Configuration
    model_path = 'wheat-disease-detection/results/wheat_disease_model.h5'
    test_dir = 'wheat-disease-detection/dataset/test'
    output_dir = 'static/results'
    input_shape = (128, 128)
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    print(f"✓ Output directory ready: {output_dir}")
    
    # Load model and class names
    model = load_model(model_path)
    class_names = load_class_names()
    
    # Collect predictions and true labels
    true_labels = []
    pred_labels = []
    
    print(f"\nProcessing test images from {test_dir}")
    print("-" * 70)
    
    # Iterate through test directory
    if not os.path.exists(test_dir):
        print(f"✗ Test directory not found: {test_dir}")
        print("  Please ensure wheat-disease-detection/dataset/test exists")
        return False
    
    for class_idx, class_name in enumerate(class_names):
        class_dir = os.path.join(test_dir, class_name)
        
        if not os.path.exists(class_dir):
            print(f"⚠ Class directory not found: {class_dir}")
            continue
        
        image_files = [f for f in os.listdir(class_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        print(f"\n[{class_name}] Found {len(image_files)} images")
        
        for idx, img_file in enumerate(image_files, 1):
            img_path = os.path.join(class_dir, img_file)
            
            try:
                # Load and preprocess image
                img = image.load_img(img_path, target_size=input_shape)
                img_array = image.img_to_array(img)
                img_array = np.expand_dims(img_array, axis=0)
                img_array = img_array / 255.0
                
                # Predict
                predictions = model.predict(img_array, verbose=0)
                pred_class_idx = np.argmax(predictions[0])
                pred_confidence = predictions[0][pred_class_idx]
                
                # Store results
                true_labels.append(class_idx)
                pred_labels.append(pred_class_idx)
                
                # Print progress
                if idx % 10 == 0 or idx == len(image_files):
                    print(f"  Processed {idx}/{len(image_files)} images")
                
            except Exception as e:
                print(f"  ✗ Error processing {img_file}: {e}")
                continue
    
    # Generate and save confusion matrix
    print(f"\nGenerating confusion matrix visualization...")
    print("-" * 70)
    
    cm = confusion_matrix(true_labels, pred_labels, labels=list(range(len(class_names))))
    print(f"\nConfusion Matrix:\n{cm}")
    
    # Print classification report
    print(f"\nClassification Report:")
    print(classification_report(true_labels, pred_labels, target_names=class_names))
    
    # Create visualization
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, 
                yticklabels=class_names,
                cbar_kws={'label': 'Count'})
    
    plt.title('Test Dataset Confusion Matrix\n(True Label vs Predicted Label)', 
              fontsize=14, fontweight='bold', pad=20)
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.tight_layout()
    
    # Save
    output_path = os.path.join(output_dir, 'confusion_matrix_test.png')
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"\n✓ Confusion matrix saved to: {output_path}")
    
    # Calculate and print statistics
    correct = np.trace(cm)
    total = np.sum(cm)
    accuracy = correct / total * 100
    
    print(f"\nTest Dataset Statistics:")
    print(f"  Total images: {total}")
    print(f"  Correct predictions: {correct}")
    print(f"  Overall Accuracy: {accuracy:.2f}%")
    
    return True

if __name__ == '__main__':
    try:
        success = generate_test_confusion_matrix()
        if success:
            print("\n" + "="*70)
            print("✓ TEST CONFUSION MATRIX GENERATION COMPLETE")
            print("="*70)
        else:
            print("\n✗ Confusion matrix generation failed")
            sys.exit(1)
    except Exception as e:
        print(f"\n✗ Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
