"""
Confusion Matrix Generation Utility for Wheat Disease Detection

This module provides utilities to generate and save confusion matrix visualizations
from the test dataset using the trained model.
"""

import os
import json
import sys
import numpy as np
from pathlib import Path
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

# Suppress TensorFlow warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import tensorflow as tf
from tensorflow.keras.preprocessing import image


def load_class_names(class_indices_path=None):
    """
    Load class names from class_indices.json in the correct order.
    
    Args:
        class_indices_path: Path to class_indices.json. If None, searches common locations.
    
    Returns:
        List of class names in order [Brown_rust, Healthy, Yellow_rust, ...]
    """
    # Try provided path first
    if class_indices_path and os.path.exists(class_indices_path):
        with open(class_indices_path, 'r') as f:
            class_indices = json.load(f)
        
        # Convert {class_name: index} to [class_names ordered by index]
        class_names = [None] * len(class_indices)
        for class_name, index in class_indices.items():
            class_names[index] = class_name
        
        return class_names
    
    # Try common locations
    search_paths = [
        'wheat-disease-detection/results/class_indices.json',
        '../results/class_indices.json',
        'results/class_indices.json',
        os.path.join(os.path.dirname(__file__), '..', 'results', 'class_indices.json')
    ]
    
    for path in search_paths:
        if os.path.exists(path):
            with open(path, 'r') as f:
                class_indices = json.load(f)
            
            class_names = [None] * len(class_indices)
            for class_name, index in class_indices.items():
                class_names[index] = class_name
            
            return class_names
    
    # Fallback to default if file not found
    print("⚠ class_indices.json not found, using default class names")
    return ['Brown_rust', 'Healthy', 'Yellow_rust']


def load_model(model_path):
    """
    Load the trained TensorFlow/Keras model.
    
    Args:
        model_path: Path to the .h5 model file
    
    Returns:
        Loaded Keras model
    
    Raises:
        FileNotFoundError: If model file doesn't exist
    """
    print(f"Loading model from {model_path}")
    
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found at {model_path}")
    
    model = tf.keras.models.load_model(model_path)
    print("✓ Model loaded successfully")
    return model


def generate_confusion_matrix(
    model_path,
    test_dir,
    output_dir,
    class_names=None,
    input_shape=None,
    verbose=False
):
    """
    Generate confusion matrix from test dataset and save visualization.
    
    Args:
        model_path: Path to the trained model (.h5 file)
        test_dir: Path to test dataset directory (with class subdirectories)
        output_dir: Directory to save the confusion matrix image
        class_names: List of class names (loaded from class_indices.json if None)
        input_shape: Input image shape (height, width). If None, auto-detect from model
        verbose: Print detailed logging information
    
    Returns:
        Tuple (success: bool, output_path: str or None, stats: dict)
            - success: True if generation completed successfully
            - output_path: Path to saved confusion matrix image
            - stats: Dictionary with accuracy and other metrics
    """
    print("\n" + "="*70)
    print("GENERATING TEST DATASET CONFUSION MATRIX")
    print("="*70)
    
    try:
        # Load model first to detect input shape
        model = load_model(model_path)
        
        # Auto-detect input shape from model if not provided
        if input_shape is None:
            # Get input shape from model (excluding batch dimension)
            model_input_shape = model.input_shape
            if isinstance(model_input_shape, tuple):
                # Shape is (batch, height, width, channels)
                if len(model_input_shape) >= 3:
                    input_shape = (model_input_shape[1], model_input_shape[2])
                else:
                    input_shape = (224, 224)  # Fallback
            else:
                input_shape = (224, 224)  # Fallback
        
        if verbose:
            print(f"Input shape detected: {input_shape}")
        
        # Load class names if not provided
        if class_names is None:
            class_names = load_class_names()
        
        if verbose:
            print(f"Class names: {class_names}")
        
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
        print(f"✓ Output directory ready: {output_dir}")
        
        # Check if test directory exists
        if not os.path.exists(test_dir):
            print(f"✗ Test directory not found: {test_dir}")
            return False, None, {}
        
        # Collect predictions and true labels
        true_labels = []
        pred_labels = []
        predictions_by_class = {cn: [] for cn in class_names}
        
        print(f"\nProcessing test images from {test_dir}")
        print("-" * 70)
        
        # Iterate through test directory
        for class_idx, class_name in enumerate(class_names):
            class_dir = os.path.join(test_dir, class_name)
            
            if not os.path.exists(class_dir):
                print(f"⚠ Class directory not found: {class_dir}")
                continue
            
            image_files = [
                f for f in os.listdir(class_dir) 
                if f.lower().endswith(('.jpg', '.jpeg', '.png'))
            ]
            
            print(f"\n[{class_name}] Found {len(image_files)} images")
            
            for idx, img_file in enumerate(image_files, 1):
                img_path = os.path.join(class_dir, img_file)
                
                try:
                    # Load and preprocess image with CORRECT shape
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
                    predictions_by_class[class_name].append({
                        'file': img_file,
                        'true_idx': class_idx,
                        'pred_idx': pred_class_idx,
                        'pred_name': class_names[pred_class_idx],
                        'confidence': float(pred_confidence)
                    })
                    
                    # Print progress
                    if idx % 10 == 0 or idx == len(image_files):
                        print(f"  Processed {idx}/{len(image_files)} images")
                    
                except Exception as e:
                    print(f"  ✗ Error processing {img_file}: {e}")
                    continue
        
        # Check if we have any predictions
        if len(true_labels) == 0:
            print("\n✗ No images were processed. Check test directory structure.")
            return False, None, {}
        
        # Generate confusion matrix
        print(f"\nGenerating confusion matrix visualization...")
        print("-" * 70)
        
        cm = confusion_matrix(true_labels, pred_labels, labels=list(range(len(class_names))))
        
        if verbose:
            print(f"\nConfusion Matrix:\n{cm}")
            print(f"\nClassification Report:")
            print(classification_report(true_labels, pred_labels, target_names=class_names))
        
        # Create visualization with improved styling
        plt.figure(figsize=(12, 10))
        sns.heatmap(
            cm,
            annot=True,
            fmt='d',
            cmap='Blues',
            xticklabels=class_names,
            yticklabels=class_names,
            cbar_kws={'label': 'Count'},
            annot_kws={'size': 14, 'weight': 'bold'},
            linewidths=0.5,
            linecolor='gray',
            square=True
        )
        
        plt.title(
            'Test Dataset Confusion Matrix\n(True Label vs Predicted Label)',
            fontsize=16,
            fontweight='bold',
            pad=20
        )
        plt.ylabel('True Label', fontsize=14, fontweight='bold')
        plt.xlabel('Predicted Label', fontsize=14, fontweight='bold')
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        plt.tight_layout()
        
        # Save visualization
        output_path = os.path.join(output_dir, 'confusion_matrix_test.png')
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"\n✓ Confusion matrix saved to: {output_path}")
        
        # Calculate statistics
        correct = np.trace(cm)
        total = np.sum(cm)
        overall_accuracy = correct / total * 100
        
        # Calculate per-class metrics
        per_class_accuracy = {}
        for i, class_name in enumerate(class_names):
            class_total = np.sum(cm[i, :])
            class_correct = cm[i, i]
            class_acc = (class_correct / class_total * 100) if class_total > 0 else 0
            per_class_accuracy[class_name] = class_acc
        
        stats = {
            'total_images': total,
            'correct_predictions': correct,
            'overall_accuracy': overall_accuracy,
            'per_class_accuracy': per_class_accuracy,
            'confusion_matrix': cm.tolist()
        }
        
        print(f"\nTest Dataset Statistics:")
        print(f"  Total images: {total}")
        print(f"  Correct predictions: {correct}")
        print(f"  Overall Accuracy: {overall_accuracy:.2f}%")
        print(f"\nPer-class Accuracy:")
        for class_name, acc in per_class_accuracy.items():
            print(f"  {class_name}: {acc:.2f}%")
        
        return True, output_path, stats
        
    except Exception as e:
        print(f"\n✗ Error during confusion matrix generation: {e}")
        import traceback
        traceback.print_exc()
        return False, None, {}


def get_confusion_matrix_path(results_dir):
    """
    Get the path to the confusion matrix image.
    
    Args:
        results_dir: Path to the results directory (e.g., static/results)
    
    Returns:
        Path to confusion_matrix_test.png if it exists, None otherwise
    """
    cm_path = os.path.join(results_dir, 'confusion_matrix_test.png')
    if os.path.exists(cm_path):
        return cm_path
    return None


if __name__ == '__main__':
    """
    Standalone execution for manual confusion matrix generation
    """
    import sys
    
    # Default paths
    base_dir = os.path.join(os.path.dirname(__file__), '..', '..')
    model_path = os.path.join(base_dir, 'wheat-disease-detection', 'results', 'wheat_disease_model.h5')
    test_dir = os.path.join(base_dir, 'wheat-disease-detection', 'dataset', 'test')
    output_dir = os.path.join(base_dir, 'static', 'results')
    
    success, output_path, stats = generate_confusion_matrix(
        model_path=model_path,
        test_dir=test_dir,
        output_dir=output_dir,
        verbose=True
    )
    
    if success:
        print("\n" + "="*70)
        print("✓ CONFUSION MATRIX GENERATION COMPLETE")
        print("="*70)
        sys.exit(0)
    else:
        print("\n✗ Confusion matrix generation failed")
        sys.exit(1)
