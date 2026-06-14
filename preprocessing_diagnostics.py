"""
Flask Prediction Enhancement Module
Ensures preprocessing in Flask matches training exactly.

Common issues:
1. BGR vs RGB color space
2. Normalization mismatch
3. Image resize mode difference
4. EXIF rotation not handled
"""

import os
import cv2
import numpy as np
from tensorflow.keras.preprocessing import image as tf_image


def load_and_preprocess_image_correct(filepath, target_size=(224, 224)):
    """
    CORRECT way to load and preprocess images for prediction.
    
    This matches the training preprocessing:
    - Uses TensorFlow's image.load_img (loads as RGB)
    - Resizes to target_size
    - Converts to array
    - Normalizes to [0, 1]
    - Adds batch dimension
    
    Args:
        filepath: Path to image file
        target_size: Target size tuple (height, width)
    
    Returns:
        img_array: Normalized image array with shape (1, h, w, 3)
        img_rgb: RGB image for visualization
    """
    
    # CORRECT: Use TensorFlow's image loader (handles RGB correctly)
    try:
        img = tf_image.load_img(filepath, target_size=target_size)
        img_array = tf_image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0)
        img_array = img_array / 255.0
        
        return img_array, np.array(img)
    
    except Exception as e:
        print(f"Error loading image with TensorFlow: {e}")
        raise


def load_and_preprocess_image_WRONG_opencv(filepath, target_size=(224, 224)):
    """
    WRONG way to load images (using OpenCV).
    
    Why this is WRONG:
    - cv2.imread loads BGR not RGB!
    - Training used RGB, but this loads BGR
    - Colors are inverted → wrong predictions!
    
    Example: Brown rust disease looks like Brown → loads as Blue
    This causes model to misclassify!
    
    Args:
        filepath: Path to image file
        target_size: Target size tuple (height, width)
    
    Returns:
        WRONG RESULT - DO NOT USE!
    """
    
    # WRONG: cv2.imread loads BGR
    img_bgr = cv2.imread(filepath)
    
    if img_bgr is None:
        raise ValueError(f"Could not load image: {filepath}")
    
    # Resize (note: cv2.resize takes (width, height), not (height, width))
    img_resized = cv2.resize(img_bgr, target_size)  # This is also wrong!
    
    # Convert to array and normalize
    img_array = img_resized.astype('float32') / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    
    # ✗ PROBLEM: img_array is still BGR, not RGB!
    # ✗ Model was trained on RGB images
    # ✗ BGR and RGB have completely different color values
    # ✗ Brown_rust in BGR looks like Yellow, causing wrong predictions!
    
    return img_array  # RETURNS WRONG COLOR SPACE!


def load_and_preprocess_image_CORRECTED_opencv(filepath, target_size=(224, 224)):
    """
    CORRECTED way using OpenCV (if you must use it).
    
    Only use this if TensorFlow's image loader doesn't work.
    Must convert BGR to RGB!
    
    Args:
        filepath: Path to image file
        target_size: Target size tuple (height, width)
    
    Returns:
        img_array: Correctly preprocessed image with shape (1, h, w, 3)
    """
    
    # Load with OpenCV (loads as BGR)
    img_bgr = cv2.imread(filepath)
    
    if img_bgr is None:
        raise ValueError(f"Could not load image: {filepath}")
    
    # CRITICAL: Convert BGR to RGB!
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    
    # Resize (cv2.resize takes (width, height))
    img_resized = cv2.resize(img_rgb, (target_size[1], target_size[0]))
    
    # Convert to array and normalize
    img_array = img_resized.astype('float32') / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    
    return img_array


def compare_preprocessing_methods(filepath, target_size=(224, 224)):
    """
    Compare different preprocessing methods to show the difference.
    Useful for debugging preprocessing issues.
    """
    
    print("\n" + "="*80)
    print("PREPROCESSING COMPARISON")
    print("="*80)
    
    print(f"\nImage: {filepath}")
    print(f"Target size: {target_size}")
    
    # Method 1: CORRECT (TensorFlow)
    try:
        img_tf, _ = load_and_preprocess_image_correct(filepath, target_size)
        print(f"\n✓ TensorFlow method:")
        print(f"  Shape: {img_tf.shape}")
        print(f"  Range: [{img_tf.min():.3f}, {img_tf.max():.3f}]")
        print(f"  Mean: {img_tf.mean():.3f}, Std: {img_tf.std():.3f}")
        print(f"  Color space: RGB (CORRECT)")
    except Exception as e:
        print(f"\n✗ TensorFlow method: {e}")
        img_tf = None
    
    # Method 2: WRONG (OpenCV without conversion)
    try:
        img_opencv_wrong = load_and_preprocess_image_WRONG_opencv(filepath, target_size)
        print(f"\n✗ OpenCV without BGR→RGB conversion:")
        print(f"  Shape: {img_opencv_wrong.shape}")
        print(f"  Range: [{img_opencv_wrong.min():.3f}, {img_opencv_wrong.max():.3f}]")
        print(f"  Mean: {img_opencv_wrong.mean():.3f}, Std: {img_opencv_wrong.std():.3f}")
        print(f"  Color space: BGR (WRONG!)")
        print(f"  Problem: Colors are inverted → wrong predictions!")
    except Exception as e:
        print(f"\n✗ OpenCV without conversion: {e}")
        img_opencv_wrong = None
    
    # Method 3: CORRECTED (OpenCV with conversion)
    try:
        img_opencv_correct = load_and_preprocess_image_CORRECTED_opencv(filepath, target_size)
        print(f"\n✓ OpenCV with BGR→RGB conversion:")
        print(f"  Shape: {img_opencv_correct.shape}")
        print(f"  Range: [{img_opencv_correct.min():.3f}, {img_opencv_correct.max():.3f}]")
        print(f"  Mean: {img_opencv_correct.mean():.3f}, Std: {img_opencv_correct.std():.3f}")
        print(f"  Color space: RGB (CORRECT)")
    except Exception as e:
        print(f"\n✗ OpenCV with conversion: {e}")
        img_opencv_correct = None
    
    # Compare values
    if img_tf is not None and img_opencv_correct is not None:
        diff = np.abs(img_tf - img_opencv_correct).mean()
        print(f"\n[Comparison]")
        print(f"  Mean difference between TF and OpenCV(corrected): {diff:.6f}")
        if diff < 0.01:
            print(f"  ✓ Methods produce nearly identical results")
        else:
            print(f"  ⚠ Methods produce different results!")
    
    print("\n" + "="*80)
    print("RECOMMENDATION")
    print("="*80)
    print("""
For Flask app prediction:

BEST: Use TensorFlow's image.load_img()
  from tensorflow.keras.preprocessing import image
  
  img = image.load_img(filepath, target_size=(224, 224))
  img_array = image.img_to_array(img)
  img_array = np.expand_dims(img_array, axis=0)
  img_array = img_array / 255.0

ALTERNATIVE: If you must use OpenCV:
  import cv2
  import cv2
  
  img_bgr = cv2.imread(filepath)
  img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)  ← CRITICAL!
  img_resized = cv2.resize(img_rgb, (224, 224))
  img_array = img_resized.astype('float32') / 255.0
  img_array = np.expand_dims(img_array, axis=0)

AVOID: Using cv2.imread() without BGR→RGB conversion
  This will cause wrong predictions!
""")
    print("="*80 + "\n")


# Test function to validate Flask preprocessing
def validate_flask_preprocessing():
    """
    Checks if Flask app is using correct preprocessing.
    """
    
    print("\n" + "="*80)
    print("FLASK PREPROCESSING VALIDATION")
    print("="*80)
    
    print("\nChecking app.py prediction code...")
    
    try:
        # Check if app.py exists
        app_py = 'app.py'
        if not os.path.exists(app_py):
            print(f"✗ app.py not found")
            return False
        
        # Read app.py
        with open(app_py, 'r') as f:
            app_content = f.read()
        
        checks = {
            "✓ Uses image.load_img()": "image.load_img" in app_content,
            "✗ Uses cv2.imread()": "cv2.imread" in app_content,
            "✓ Uses image.img_to_array()": "image.img_to_array" in app_content,
            "✓ Uses np.expand_dims()": "np.expand_dims" in app_content,
            "✓ Divides by 255": "/ 255" in app_content,
        }
        
        for check, result in checks.items():
            symbol = "✓" if ("✓" in check and result) or ("✗" in check and not result) else "✗"
            print(f"  {symbol} {check}: {result}")
        
        if "cv2.imread" in app_content and "cv2.cvtColor" not in app_content:
            print("\n⚠ WARNING: app.py uses cv2.imread() without BGR→RGB conversion!")
            print("   This causes swapped/incorrect predictions!")
            print("   Solution: Use tensorflow.keras.preprocessing.image instead")
        
        return True
        
    except Exception as e:
        print(f"✗ Error validating: {e}")
        return False


if __name__ == "__main__":
    # Find a test image
    test_dirs = [
        'wheat-disease-detection/dataset/train',
    ]
    
    test_image = None
    for test_dir in test_dirs:
        if os.path.exists(test_dir):
            for root, dirs, files in os.walk(test_dir):
                for file in files:
                    if file.lower().endswith(('.jpg', '.jpeg', '.png')):
                        test_image = os.path.join(root, file)
                        break
                if test_image:
                    break
    
    if test_image:
        print(f"Using test image: {test_image}")
        compare_preprocessing_methods(test_image)
    else:
        print("No test image found in dataset")
    
    # Validate Flask preprocessing
    validate_flask_preprocessing()
