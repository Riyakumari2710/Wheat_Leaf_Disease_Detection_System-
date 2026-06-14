import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
import cv2
from utils.gradcam import GradCAM
from utils.visualize import save_heatmap_visualization


def predict_disease(image_path, model_path, class_names, results_dir='results'):
    """
    Predict disease from an image using the trained model with Grad-CAM visualization.
    
    Args:
        image_path: Path to the input image
        model_path: Path to the trained model (.h5)
        class_names: List of class names
        results_dir: Directory to save results
        
    Returns:
        Dictionary containing prediction results and visualization
    """
    try:
        # Load model
        model = load_model(model_path)
        print(f"[Prediction]")
        print(f"  Model loaded from {model_path}")
        
        # Load and preprocess image
        img = image.load_img(image_path, target_size=(224, 224))
        img_array = image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0)
        img_array = img_array / 255.0  # Normalize to [0, 1]
        
        print(f"  Image preprocessed: {img_array.shape}")
        
        # Make prediction
        predictions = model.predict(img_array, verbose=0)
        predicted_class_idx = np.argmax(predictions[0])
        predicted_class = class_names[predicted_class_idx]
        confidence = predictions[0][predicted_class_idx]
        
        print(f"  Prediction: {predicted_class} ({confidence*100:.1f}%)")
        
        # Initialize Grad-CAM (auto-selects last conv layer)
        print(f"[Grad-CAM Initialization]")
        gradcam = GradCAM(model)  # Will auto-select last conv layer
        
        # Generate heatmap
        heatmap = gradcam.generate_heatmap(img_array)
        
        if heatmap is None:
            print(f"  ✗ Heatmap generation failed")
            raise Exception("Grad-CAM heatmap generation returned None")
        
        # Read original image for visualization
        original_image = cv2.imread(image_path)
        if original_image is None:
            raise ValueError(f"Could not read image from {image_path}")
        
        # Create results directory
        os.makedirs(results_dir, exist_ok=True)
        
        # Save visualization
        output_filename = f"prediction_{os.path.basename(image_path).split('.')[0]}_gradcam.png"
        output_path = os.path.join(results_dir, output_filename)
        
        print(f"[Saving Visualization]")
        print(f"  Output: {output_filename}")
        
        overlayed = save_heatmap_visualization(original_image, heatmap, predicted_class, confidence, output_path)
        
        # Get image name
        image_name = os.path.basename(image_path)
        
        result = {
            'image': image_name,
            'predicted_class': predicted_class,
            'confidence': float(confidence),
            'all_predictions': {class_names[i]: float(predictions[0][i]) for i in range(len(class_names))},
            'heatmap': heatmap,
            'overlayed_image': overlayed,
            'output_path': output_path
        }
        
        print(f"  ✓ Successfully saved visualization")
        return result
        
    except Exception as e:
        print(f"  ✗ Prediction failed: {e}")
        import traceback
        traceback.print_exc()
        raise


def batch_predict(image_dir, model_path, class_names, results_dir='results'):
    """
    Predict diseases for multiple images in a directory.
    
    Args:
        image_dir: Directory containing images
        model_path: Path to the trained model
        class_names: List of class names
        results_dir: Directory to save results
        
    Returns:
        List of prediction results
    """
    results = []
    
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
    image_files = [f for f in os.listdir(image_dir) 
                   if os.path.splitext(f)[1].lower() in image_extensions]
    
    print(f"[Batch Prediction]")
    print(f"  Found {len(image_files)} images in {image_dir}")
    
    for idx, image_file in enumerate(image_files, 1):
        image_path = os.path.join(image_dir, image_file)
        try:
            print(f"\n  [{idx}/{len(image_files)}] Processing {image_file}...")
            result = predict_disease(image_path, model_path, class_names, results_dir)
            results.append(result)
            print(f"  ✓ Completed: {result['predicted_class']} ({result['confidence']:.1%})")
        except Exception as e:
            print(f"  ✗ Error: {str(e)}")
    
    print(f"\n[Batch Processing Complete]")
    print(f"  Successfully processed: {len(results)}/{len(image_files)}")
    return results


if __name__ == "__main__":
    # Example usage
    model_path = 'results/wheat_disease_model.h5'
    class_names = ['Healthy', 'Brown_rust', 'Yellow_rust']
    test_image = 'test_image.jpg'
    
    if os.path.exists(model_path):
        try:
            result = predict_disease(test_image, model_path, class_names)
            print(f"\n[Results]")
            print(f"  Predicted: {result['predicted_class']}")
            print(f"  Confidence: {result['confidence']:.1%}")
            print(f"  Saved to: {result['output_path']}")
        except Exception as e:
            print(f"Error: {e}")
    else:
        print(f"Model not found at {model_path}")
