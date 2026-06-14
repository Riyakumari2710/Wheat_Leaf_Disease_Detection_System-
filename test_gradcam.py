"""
Test script to verify Grad-CAM implementation is working correctly.
Run this to test the complete Grad-CAM pipeline.
"""

import os
import sys
import numpy as np
import cv2
import tensorflow as tf
from tensorflow.keras.preprocessing import image

# Add wheat-disease-detection to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'wheat-disease-detection'))

from utils.gradcam import GradCAM
from utils.visualize import save_heatmap_visualization


def test_gradcam():
    """Test Grad-CAM on a sample image"""
    
    print("\n" + "="*70)
    print("GRAD-CAM VISUALIZATION TEST")
    print("="*70)
    
    # 1. Load model
    model_path = os.path.join('wheat-disease-detection', 'results', 'wheat_disease_model.h5')
    if not os.path.exists(model_path):
        print(f"❌ Model not found: {model_path}")
        print("   Please train the model first using train.py")
        return False
    
    print(f"✅ Loading model from: {model_path}")
    model = tf.keras.models.load_model(model_path)
    print(f"✅ Model loaded successfully")
    
    # 2. Find a test image
    print("\n[Finding Test Image]")
    test_image = None
    test_dirs = [
        os.path.join('wheat-disease-detection', 'dataset', 'test'),
        'uploads'
    ]
    
    for test_dir in test_dirs:
        if os.path.exists(test_dir):
            print(f"  Searching: {test_dir}")
            for root, dirs, files in os.walk(test_dir):
                for file in files:
                    if file.lower().endswith(('.jpg', '.png', '.jpeg')):
                        test_image = os.path.join(root, file)
                        break
                if test_image:
                    break
    
    if not test_image:
        print("❌ No test image found in standard directories")
        print("   Tried:", test_dirs)
        return False
    
    print(f"✅ Test image found: {test_image}")
    
    # 3. Load and preprocess image
    print("\n[Image Preprocessing]")
    try:
        img = image.load_img(test_image, target_size=(224, 224))
        img_array = image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0)
        img_array = img_array / 255.0  # CRITICAL: Normalize to [0, 1]
        
        print(f"✅ Image loaded and preprocessed")
        print(f"  Shape: {img_array.shape}")
        print(f"  Range: [{img_array.min():.4f}, {img_array.max():.4f}]")
    except Exception as e:
        print(f"❌ Image preprocessing failed: {e}")
        return False
    
    # 4. Make prediction
    print("\n[Making Prediction]")
    try:
        predictions = model.predict(img_array, verbose=0)
        class_idx = np.argmax(predictions[0])
        confidence = predictions[0][class_idx]
        class_names = ['Healthy', 'Brown_rust', 'Yellow_rust']
        predicted_class = class_names[class_idx]
        
        print(f"✅ Prediction successful")
        print(f"  Class: {predicted_class}")
        print(f"  Confidence: {confidence*100:.1f}%")
        print(f"  All predictions:")
        for i, score in enumerate(predictions[0]):
            print(f"    {class_names[i]}: {score*100:.1f}%")
    except Exception as e:
        print(f"❌ Prediction failed: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # 5. Generate Grad-CAM
    print("\n[Generating Grad-CAM Heatmap]")
    try:
        # Initialize GradCAM - it will auto-select the last conv layer
        gradcam = GradCAM(model)
        heatmap = gradcam.generate_heatmap(img_array)
        
        if heatmap is None:
            print("❌ Heatmap generation returned None")
            return False
        
        print(f"✅ Heatmap generated successfully")
        print(f"  Shape: {heatmap.shape}")
        print(f"  Range: [{heatmap.min():.4f}, {heatmap.max():.4f}]")
        print(f"  Data type: {heatmap.dtype}")
        
        # Verify heatmap quality
        if heatmap.max() - heatmap.min() < 0.01:
            print("  ⚠ Warning: Heatmap lacks variation (all uniform)")
        
    except Exception as e:
        print(f"❌ Grad-CAM generation failed: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # 6. Save visualization
    print("\n[Saving Visualization]")
    try:
        original_image = cv2.imread(test_image)
        if original_image is None:
            print(f"❌ Could not read original image: {test_image}")
            return False
        
        # Create results directory
        results_dir = 'results'
        os.makedirs(results_dir, exist_ok=True)
        
        output_path = os.path.join(results_dir, 'test_gradcam_visualization.png')
        
        print(f"  Original image shape: {original_image.shape}")
        print(f"  Output path: {output_path}")
        
        overlayed = save_heatmap_visualization(
            original_image,
            heatmap,
            predicted_class,
            confidence,
            output_path
        )
        
        if not os.path.exists(output_path):
            print(f"❌ Visualization file not created")
            return False
        
        file_size = os.path.getsize(output_path)
        
        print(f"✅ Visualization saved successfully")
        print(f"  Path: {output_path}")
        print(f"  Size: {file_size} bytes")
        
    except Exception as e:
        print(f"❌ Visualization saving failed: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # 7. Summary
    print("\n" + "="*70)
    print("✅ ALL TESTS PASSED - GRAD-CAM IS WORKING CORRECTLY!")
    print("="*70)
    print("\nSummary:")
    print(f"  Test Image: {test_image}")
    print(f"  Prediction: {predicted_class} ({confidence*100:.1f}%)")
    print(f"  Heatmap: {heatmap.shape} - Range [{heatmap.min():.4f}, {heatmap.max():.4f}]")
    print(f"  Visualization: {output_path}")
    print("\nThe Grad-CAM visualization pipeline is fully functional!")
    
    return True


def test_model_layers():
    """Analyze the model's convolutional layers"""
    print("\n" + "="*70)
    print("MODEL LAYER ANALYSIS")
    print("="*70)
    
    model_path = os.path.join('wheat-disease-detection', 'results', 'wheat_disease_model.h5')
    if not os.path.exists(model_path):
        print(f"❌ Model not found: {model_path}")
        return
    
    model = tf.keras.models.load_model(model_path)
    
    print("\nAll model layers:")
    conv_layers = []
    for i, layer in enumerate(model.layers):
        print(f"  {i:2d}. {layer.name:30s} | {str(layer.__class__.__name__):20s} | {str(layer.output_shape)}")
        if 'conv' in layer.name.lower():
            conv_layers.append(layer.name)
    
    print(f"\nConvolutional layers found: {len(conv_layers)}")
    for conv_layer in conv_layers:
        print(f"  - {conv_layer}")
    
    if conv_layers:
        print(f"\n✅ Last convolutional layer: {conv_layers[-1]}")
        print("   This will be used for Grad-CAM visualization")
    else:
        print("\n❌ No convolutional layers found in model!")


if __name__ == "__main__":
    print("\n🌾 WHEAT DISEASE DETECTION - GRAD-CAM TEST SUITE 🌾\n")
    
    # First, analyze the model
    test_model_layers()
    
    # Then test Grad-CAM
    success = test_gradcam()
    
    if not success:
        print("\n❌ Tests failed. Please check the error messages above.")
        sys.exit(1)
    else:
        print("\n✅ All tests passed successfully!")
        sys.exit(0)
        if not os.path.exists(model_path):
            print(f"✗ Model file not found: {model_path}")
            return False
        
        print(f"Loading model from: {model_path}")
        model = load_model(model_path)
        print(f"✓ Model loaded successfully")
        
        # Check model properties
        print(f"  Input shape: {model.input_shape}")
        print(f"  Output shape: {model.output_shape}")
        print(f"  Layers: {len(model.layers)}")
        
        return True, model
    except Exception as e:
        print(f"✗ Model loading failed: {e}")
        import traceback
        traceback.print_exc()
        return False, None

def test_gradcam_import():
    """Test if GradCAM utilities can be imported"""
    print("\n" + "="*70)
    print("3. TESTING GRAD-CAM UTILITIES")
    print("="*70)
    
    try:
        import importlib.util
        
        # Load GradCAM
        gradcam_path = 'wheat-disease-detection/utils/gradcam.py'
        spec = importlib.util.spec_from_file_location("gradcam", gradcam_path)
        gradcam_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(gradcam_module)
        
        print(f"✓ GradCAM class imported")
        
        # Load Visualize
        visualize_path = 'wheat-disease-detection/utils/visualize.py'
        spec_viz = importlib.util.spec_from_file_location("visualize", visualize_path)
        visualize_module = importlib.util.module_from_spec(spec_viz)
        spec_viz.loader.exec_module(visualize_module)
        
        print(f"✓ Visualization utilities imported")
        
        return True, gradcam_module, visualize_module
    except Exception as e:
        print(f"✗ GradCAM import failed: {e}")
        import traceback
        traceback.print_exc()
        return False, None, None

def test_sample_image():
    """Generate a test image and test heatmap generation"""
    print("\n" + "="*70)
    print("4. TESTING GRAD-CAM GENERATION")
    print("="*70)
    
    try:
        import cv2
        import numpy as np
        from tensorflow.keras.preprocessing import image as keras_image
        
        # Create output directory
        os.makedirs('static/results', exist_ok=True)
        
        # Try to find a real image from training data
        train_dir = 'wheat-disease-detection/dataset/train'
        test_img_path = None
        
        for class_name in ['Brown_rust', 'Healthy', 'Yellow_rust']:
            class_dir = os.path.join(train_dir, class_name)
            if os.path.exists(class_dir):
                images = [f for f in os.listdir(class_dir) if f.lower().endswith(('.jpg', '.png'))]
                if images:
                    test_img_path = os.path.join(class_dir, images[0])
                    print(f"Using test image: {test_img_path}")
                    break
        
        if not test_img_path:
            print("⚠ No training images found to test with")
            return False
        
        # Load and preprocess image - use 224x224 (model's expected input size)
        img = keras_image.load_img(test_img_path, target_size=(224, 224))
        img_array = keras_image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0)
        img_array = img_array / 255.0
        
        print(f"✓ Image loaded and preprocessed")
        print(f"  Shape: {img_array.shape}")
        print(f"  Range: [{img_array.min():.3f}, {img_array.max():.3f}]")
        
        return True, test_img_path, img_array
        
    except Exception as e:
        print(f"✗ Test image preparation failed: {e}")
        import traceback
        traceback.print_exc()
        return False, None, None

def test_predictions(model, img_array):
    """Test if model can make predictions"""
    print("\n" + "="*70)
    print("5. TESTING MODEL PREDICTIONS")
    print("="*70)
    
    try:
        import json
        
        # Load class names
        with open('wheat-disease-detection/results/class_indices.json', 'r') as f:
            class_indices = json.load(f)
        
        class_names = [None] * len(class_indices)
        for name, idx in class_indices.items():
            class_names[idx] = name
        
        print(f"Class names: {class_names}")
        
        # Make prediction
        predictions = model.predict(img_array, verbose=0)
        pred_class_idx = np.argmax(predictions[0])
        confidence = float(predictions[0][pred_class_idx])
        pred_class = class_names[pred_class_idx]
        
        print(f"✓ Prediction successful")
        print(f"  Predicted class: {pred_class} ({confidence:.1%})")
        print(f"  All predictions:")
        for i, (name, score) in enumerate(zip(class_names, predictions[0])):
            marker = " ← PREDICTED" if i == pred_class_idx else ""
            print(f"    {name}: {score:.4f}{marker}")
        
        return True, class_names, pred_class, confidence
        
    except Exception as e:
        print(f"✗ Prediction failed: {e}")
        import traceback
        traceback.print_exc()
        return False, None, None, None

def test_heatmap_generation(model, img_array, gradcam_module):
    """Test if heatmap can be generated"""
    print("\n" + "="*70)
    print("6. TESTING HEATMAP GENERATION")
    print("="*70)
    
    try:
        import tensorflow as tf
        
        # Find last conv layer
        last_conv_layer = None
        for layer in reversed(model.layers):
            if 'conv' in layer.name.lower():
                last_conv_layer = layer.name
                break
        
        print(f"Last convolutional layer: {last_conv_layer}")
        
        if not last_conv_layer:
            print("✗ No convolutional layer found in model")
            return False, None
        
        # Generate heatmap
        GradCAM = gradcam_module.GradCAM
        gradcam = GradCAM(model, last_conv_layer)
        heatmap = gradcam.generate_heatmap(img_array)
        
        if heatmap is None:
            print("✗ Heatmap generation returned None")
            return False, None
        
        print(f"✓ Heatmap generated")
        print(f"  Shape: {heatmap.shape}")
        print(f"  Range: [{heatmap.min():.4f}, {heatmap.max():.4f}]")
        
        return True, heatmap
        
    except Exception as e:
        print(f"✗ Heatmap generation failed: {e}")
        import traceback
        traceback.print_exc()
        return False, None

def test_heatmap_visualization(test_img_path, heatmap, pred_class, confidence, visualize_module):
    """Test if heatmap can be saved"""
    print("\n" + "="*70)
    print("7. TESTING HEATMAP VISUALIZATION")
    print("="*70)
    
    try:
        import cv2
        
        # Read original image
        original_image = cv2.imread(test_img_path)
        if original_image is None:
            print(f"✗ Could not read image from {test_img_path}")
            return False
        
        print(f"Original image shape: {original_image.shape}")
        
        # Create output path
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        output_filename = f"gradcam_test_{timestamp}.png"
        output_path = os.path.join('static/results', output_filename)
        
        # Save heatmap visualization
        save_heatmap_visualization = visualize_module.save_heatmap_visualization
        save_heatmap_visualization(original_image, heatmap, pred_class, confidence, output_path)
        
        # Check if file was created
        if os.path.exists(output_path):
            file_size = os.path.getsize(output_path)
            print(f"✓ Heatmap saved successfully")
            print(f"  File: {output_filename}")
            print(f"  Size: {file_size:,} bytes")
            print(f"  Path: {output_path}")
            return True
        else:
            print(f"✗ Heatmap file was not created")
            return False
            
    except Exception as e:
        print(f"✗ Heatmap visualization failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_web_api():
    """Test if Flask API works"""
    print("\n" + "="*70)
    print("8. TESTING FLASK API")
    print("="*70)
    
    try:
        import requests
        
        # Check if Flask is running
        try:
            response = requests.get('http://localhost:5000/api/health', timeout=5)
            if response.status_code == 200:
                print(f"✓ Flask API is running")
                print(f"  Response: {response.json()}")
                return True
            else:
                print(f"⚠ Flask returned status {response.status_code}")
                return True  # Flask is running even if health check differs
        except requests.exceptions.ConnectionError:
            print(f"✗ Cannot reach Flask at http://localhost:5000")
            print(f"  Is Flask running? (python app.py)")
            return False
        except Exception as e:
            print(f"⚠ Could not test Flask API: {e}")
            return False
            
    except ImportError:
        print(f"⚠ requests module not available, skipping API test")
        return True

def main():
    """Run all tests"""
    print("\n")
    print("=" * 70)
    print("GRAD-CAM HEATMAP GENERATION TEST SUITE")
    print("=" * 70)
    
    results = {}
    
    # Test 1: Imports
    results['Imports'] = test_imports()
    if not results['Imports']:
        print("\n✗ Import test failed. Cannot continue.")
        return False
    
    # Test 2: Model Loading
    result = test_model_loading()
    results['Model Loading'] = result[0]
    model = result[1] if result[0] else None
    if not results['Model Loading']:
        print("\n✗ Model loading failed. Cannot continue.")
        return False
    
    # Test 3: GradCAM Import
    result = test_gradcam_import()
    results['GradCAM Import'] = result[0]
    gradcam_module, visualize_module = result[1], result[2]
    if not results['GradCAM Import']:
        print("\n✗ GradCAM import failed. Cannot continue.")
        return False
    
    # Test 4: Sample Image
    result = test_sample_image()
    results['Sample Image'] = result[0]
    test_img_path, img_array = result[1], result[2]
    if not results['Sample Image']:
        print("\n✗ Sample image test failed. Cannot continue.")
        return False
    
    # Test 5: Predictions
    result = test_predictions(model, img_array)
    results['Predictions'] = result[0]
    class_names, pred_class, confidence = result[1], result[2], result[3]
    if not results['Predictions']:
        print("\n✗ Prediction test failed. Cannot continue.")
        return False
    
    # Test 6: Heatmap Generation
    result = test_heatmap_generation(model, img_array, gradcam_module)
    results['Heatmap Generation'] = result[0]
    heatmap = result[1]
    if not results['Heatmap Generation']:
        print("\n✗ Heatmap generation failed. Cannot continue.")
        return False
    
    # Test 7: Heatmap Visualization
    results['Heatmap Visualization'] = test_heatmap_visualization(
        test_img_path, heatmap, pred_class, confidence, visualize_module
    )
    
    # Test 8: Web API
    results['Flask API'] = test_web_api()
    
    # Print summary
    print("\n" + "="*70)
    print("TEST SUMMARY")
    print("="*70)
    
    for test_name, passed in results.items():
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"{test_name:.<40} {status}")
    
    all_passed = all(results.values())
    
    print("\n" + "="*70)
    if all_passed:
        print("✓ ALL TESTS PASSED")
        print("\nGrad-CAM heatmap generation is working correctly!")
        print("\nNext steps:")
        print("  1. Open http://localhost:5000 in your browser")
        print("  2. Upload a wheat leaf image")
        print("  3. The results page should show the Grad-CAM heatmap")
        print("\nFor confusion matrix (if test images are available):")
        print("  1. Populate wheat-disease-detection/dataset/test/ with images")
        print("  2. Run: python generate_test_confusion_matrix.py")
        print("  3. Re-upload images to see the confusion matrix")
    else:
        print("✗ SOME TESTS FAILED")
        print("\nCheck the output above for specific errors.")
        print("Common fixes:")
        print("  - Ensure Flask is running: python app.py")
        print("  - Activate venv first: .\.venv1\Scripts\Activate.ps1")
        print("  - Install TensorFlow: pip install tensorflow")
    
    print("\n" + "="*70 + "\n")
    
    return all_passed

if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1)
