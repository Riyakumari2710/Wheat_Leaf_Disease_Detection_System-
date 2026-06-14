"""
GRAD-CAM WORKING CODE SNIPPET - Complete Working Implementation

This snippet shows the complete, production-ready Grad-CAM pipeline
that generates and displays heatmap visualizations correctly.
"""

import os
import numpy as np
import cv2
import tensorflow as tf
from tensorflow.keras.preprocessing import image
import sys

# Add path
sys.path.insert(0, 'wheat-disease-detection')
from utils.gradcam import GradCAM
from utils.visualize import save_heatmap_visualization


# ============================================================================
# COMPLETE WORKING GRAD-CAM PIPELINE
# ============================================================================

def complete_gradcam_example(image_path, model_path):
    """
    Complete example showing working Grad-CAM implementation.
    
    Steps:
    1. Load trained model
    2. Preprocess input image (CRITICAL: normalize to [0, 1])
    3. Make prediction
    4. Initialize Grad-CAM (auto-selects last conv layer)
    5. Generate heatmap using gradient computation
    6. Visualize with 3-panel figure
    
    Args:
        image_path: Path to image file
        model_path: Path to trained .h5 model
    """
    
    print("\n" + "="*80)
    print("GRAD-CAM COMPLETE PIPELINE EXAMPLE")
    print("="*80)
    
    # ========================================================================
    # STEP 1: Load Model
    # ========================================================================
    print("\n[1/6] Loading Model")
    model = tf.keras.models.load_model(model_path)
    print(f"  ✓ Model loaded from {model_path}")
    
    # ========================================================================
    # STEP 2: Preprocess Image (CRITICAL!)
    # ========================================================================
    print("\n[2/6] Preprocessing Image")
    
    # Load image at correct size
    img = image.load_img(image_path, target_size=(224, 224))
    
    # Convert to array
    img_array = image.img_to_array(img)  # Shape: (224, 224, 3), Range: [0, 255]
    
    # Add batch dimension
    img_array = np.expand_dims(img_array, axis=0)  # Shape: (1, 224, 224, 3)
    
    # ⭐ CRITICAL: Normalize to [0, 1] ⭐
    img_array = img_array / 255.0  # Shape: (1, 224, 224, 3), Range: [0.0, 1.0]
    
    print(f"  ✓ Image preprocessed")
    print(f"    - Shape: {img_array.shape}")
    print(f"    - Range: [{img_array.min():.4f}, {img_array.max():.4f}]")
    
    # ========================================================================
    # STEP 3: Make Prediction
    # ========================================================================
    print("\n[3/6] Making Prediction")
    
    predictions = model.predict(img_array, verbose=0)
    class_idx = np.argmax(predictions[0])
    confidence = predictions[0][class_idx]
    
    class_names = ['Healthy', 'Brown_rust', 'Yellow_rust']
    predicted_class = class_names[class_idx]
    
    print(f"  ✓ Prediction: {predicted_class}")
    print(f"  ✓ Confidence: {confidence*100:.1f}%")
    
    # ========================================================================
    # STEP 4: Initialize Grad-CAM
    # ========================================================================
    print("\n[4/6] Initializing Grad-CAM")
    
    # Create GradCAM instance - it will auto-select the last convolutional layer
    gradcam = GradCAM(model)  # Leave layer_name as None for auto-selection
    
    print(f"  ✓ Grad-CAM initialized")
    
    # ========================================================================
    # STEP 5: Generate Heatmap
    # ========================================================================
    print("\n[5/6] Generating Grad-CAM Heatmap")
    
    # Generate heatmap - this returns normalized [0, 1] array
    heatmap = gradcam.generate_heatmap(img_array)
    
    if heatmap is None:
        raise Exception("Heatmap generation failed")
    
    print(f"  ✓ Heatmap generated successfully")
    print(f"    - Shape: {heatmap.shape}")
    print(f"    - Range: [{heatmap.min():.4f}, {heatmap.max():.4f}]")
    
    # ========================================================================
    # STEP 6: Visualize and Save
    # ========================================================================
    print("\n[6/6] Creating Visualization")
    
    # Read original image
    original_image = cv2.imread(image_path)
    
    # Create output path
    os.makedirs('results', exist_ok=True)
    output_path = 'results/gradcam_visualization.png'
    
    # Save 3-panel visualization
    overlayed = save_heatmap_visualization(
        original_image,
        heatmap,
        predicted_class,
        confidence,
        output_path
    )
    
    print(f"  ✓ Visualization saved to {output_path}")
    
    # ========================================================================
    # SUMMARY
    # ========================================================================
    print("\n" + "="*80)
    print("✅ GRAD-CAM PIPELINE COMPLETED SUCCESSFULLY")
    print("="*80)
    print(f"\nResults:")
    print(f"  Predicted Class: {predicted_class}")
    print(f"  Confidence: {confidence*100:.1f}%")
    print(f"  Heatmap Shape: {heatmap.shape}")
    print(f"  Visualization: {output_path}")
    print("\nThe visualization shows:")
    print("  [Panel 1] Original image")
    print("  [Panel 2] Raw Grad-CAM heatmap with color scale")
    print("  [Panel 3] Heatmap overlaid on original image")
    
    return {
        'predicted_class': predicted_class,
        'confidence': confidence,
        'heatmap': heatmap,
        'overlayed_image': overlayed,
        'output_path': output_path
    }


# ============================================================================
# MINIMAL STRIPPED-DOWN VERSION (for reference)
# ============================================================================

def minimal_gradcam_usage(image_path, model_path):
    """
    Minimal version showing only the essential steps.
    Use this if you want to see the bare minimum.
    """
    
    # Load model
    model = tf.keras.models.load_model(model_path)
    
    # Load and preprocess image
    img = image.load_img(image_path, target_size=(224, 224))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0) / 255.0  # ⭐ Normalize!
    
    # Predict
    predictions = model.predict(img_array, verbose=0)
    class_idx = np.argmax(predictions[0])
    class_names = ['Healthy', 'Brown_rust', 'Yellow_rust']
    
    # Generate Grad-CAM
    gradcam = GradCAM(model)
    heatmap = gradcam.generate_heatmap(img_array)
    
    # Visualize
    original_image = cv2.imread(image_path)
    save_heatmap_visualization(
        original_image, heatmap,
        class_names[class_idx],
        predictions[0][class_idx],
        'results/output.png'
    )
    
    print(f"✓ Done! Saved to results/output.png")


# ============================================================================
# BATCH PROCESSING VERSION
# ============================================================================

def batch_gradcam_analysis(image_dir, model_path):
    """
    Process multiple images and generate Grad-CAM for each.
    """
    
    model = tf.keras.models.load_model(model_path)
    class_names = ['Healthy', 'Brown_rust', 'Yellow_rust']
    
    results = []
    
    # Find all images
    image_files = [f for f in os.listdir(image_dir) 
                   if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
    
    for image_file in image_files:
        try:
            image_path = os.path.join(image_dir, image_file)
            
            # Process image
            img = image.load_img(image_path, target_size=(224, 224))
            img_array = image.img_to_array(img)
            img_array = np.expand_dims(img_array, axis=0) / 255.0
            
            # Predict
            predictions = model.predict(img_array, verbose=0)
            class_idx = np.argmax(predictions[0])
            confidence = predictions[0][class_idx]
            
            # Generate Grad-CAM
            gradcam = GradCAM(model)
            heatmap = gradcam.generate_heatmap(img_array)
            
            # Save
            original_image = cv2.imread(image_path)
            output_name = f"gradcam_{image_file}"
            output_path = os.path.join('results', output_name)
            
            save_heatmap_visualization(
                original_image, heatmap,
                class_names[class_idx], confidence,
                output_path
            )
            
            results.append({
                'image': image_file,
                'class': class_names[class_idx],
                'confidence': confidence,
                'output': output_path
            })
            
            print(f"✓ {image_file}: {class_names[class_idx]} ({confidence*100:.1f}%)")
            
        except Exception as e:
            print(f"✗ {image_file}: {e}")
    
    return results


# ============================================================================
# USAGE EXAMPLES
# ============================================================================

if __name__ == "__main__":
    
    # Example paths
    model_path = 'wheat-disease-detection/results/wheat_disease_model.h5'
    test_image = 'test_image.jpg'  # Replace with your image
    
    # Full example with all details
    # result = complete_gradcam_example(test_image, model_path)
    
    # Minimal version
    # minimal_gradcam_usage(test_image, model_path)
    
    # Batch processing
    # results = batch_gradcam_analysis('uploads', model_path)
    
    print("✅ Code ready to use!")
    print("\nTo test:")
    print("  1. Update paths in __main__ section")
    print("  2. Uncomment desired example")
    print("  3. Run: python GRADCAM_WORKING_CODE.py")
