#!/usr/bin/env python3
"""
Diagnostic script to verify Grad-CAM and Confusion Matrix setup.
Run this to check if everything is configured correctly.
"""

import os
import sys
import json
from pathlib import Path

def check_environment():
    """Check Python environment and required packages"""
    print("=" * 70)
    print("ENVIRONMENT CHECK")
    print("=" * 70)
    
    print(f"\nPython Version: {sys.version}")
    print(f"Python Executable: {sys.executable}")
    
    packages = {
        'tensorflow': 'tensorflow',
        'cv2': 'opencv-python',
        'numpy': 'numpy',
        'flask': 'flask',
        'sklearn': 'scikit-learn',
        'matplotlib': 'matplotlib',
        'seaborn': 'seaborn',
    }
    
    print("\nRequired Packages:")
    all_ok = True
    for name, import_name in packages.items():
        try:
            __import__(name)
            print(f"  ✓ {import_name}")
        except ImportError as e:
            print(f"  ✗ {import_name} - MISSING: {e}")
            all_ok = False
    
    return all_ok

def check_directories():
    """Check if all required directories exist"""
    print("\n" + "=" * 70)
    print("DIRECTORY STRUCTURE CHECK")
    print("=" * 70)
    
    base_dir = os.path.dirname(os.path.abspath(__file__))
    dirs_to_check = {
        'wheat-disease-detection': os.path.join(base_dir, 'wheat-disease-detection'),
        'static': os.path.join(base_dir, 'static'),
        'static/results': os.path.join(base_dir, 'static', 'results'),
        'static/uploads': os.path.join(base_dir, 'static', 'uploads'),
        'templates': os.path.join(base_dir, 'templates'),
        'test dataset': os.path.join(base_dir, 'wheat-disease-detection', 'dataset', 'test'),
    }
    
    all_ok = True
    for name, path in dirs_to_check.items():
        if os.path.exists(path):
            print(f"  ✓ {name}: {path}")
        else:
            print(f"  ✗ {name}: NOT FOUND - {path}")
            all_ok = False
    
    return all_ok

def check_model():
    """Check if model file exists"""
    print("\n" + "=" * 70)
    print("MODEL CHECK")
    print("=" * 70)
    
    base_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(base_dir, 'wheat-disease-detection', 'results', 'wheat_disease_model.h5')
    class_indices_path = os.path.join(base_dir, 'wheat-disease-detection', 'results', 'class_indices.json')
    
    print(f"\nModel File: {model_path}")
    if os.path.exists(model_path):
        size_mb = os.path.getsize(model_path) / (1024*1024)
        print(f"  ✓ EXISTS - Size: {size_mb:.2f} MB")
    else:
        print(f"  ✗ NOT FOUND")
        return False
    
    print(f"\nClass Indices: {class_indices_path}")
    if os.path.exists(class_indices_path):
        try:
            with open(class_indices_path, 'r') as f:
                indices = json.load(f)
            print(f"  ✓ EXISTS")
            print(f"  Classes: {sorted(indices.keys())}")
            print(f"  Indices: {sorted((k, v) for k, v in indices.items())}")
        except Exception as e:
            print(f"  ✗ ERROR reading: {e}")
            return False
    else:
        print(f"  ✗ NOT FOUND")
        return False
    
    return True

def check_gradcam_utils():
    """Check if Grad-CAM utilities are available"""
    print("\n" + "=" * 70)
    print("GRAD-CAM UTILITIES CHECK")
    print("=" * 70)
    
    base_dir = os.path.dirname(os.path.abspath(__file__))
    
    files_to_check = {
        'gradcam.py': os.path.join(base_dir, 'wheat-disease-detection', 'utils', 'gradcam.py'),
        'visualize.py': os.path.join(base_dir, 'wheat-disease-detection', 'utils', 'visualize.py'),
    }
    
    all_ok = True
    for name, path in files_to_check.items():
        if os.path.exists(path):
            size_kb = os.path.getsize(path) / 1024
            print(f"  ✓ {name} ({size_kb:.1f} KB)")
        else:
            print(f"  ✗ {name} - NOT FOUND")
            all_ok = False
    
    return all_ok

def check_confusion_matrix_script():
    """Check if confusion matrix generation script exists"""
    print("\n" + "=" * 70)
    print("CONFUSION MATRIX SCRIPT CHECK")
    print("=" * 70)
    
    base_dir = os.path.dirname(os.path.abspath(__file__))
    script_path = os.path.join(base_dir, 'generate_test_confusion_matrix.py')
    result_path = os.path.join(base_dir, 'static', 'results', 'confusion_matrix_test.png')
    
    print(f"\nScript: {script_path}")
    if os.path.exists(script_path):
        size_kb = os.path.getsize(script_path) / 1024
        print(f"  ✓ EXISTS ({size_kb:.1f} KB)")
    else:
        print(f"  ✗ NOT FOUND")
        return False
    
    print(f"\nGenerated Matrix: {result_path}")
    if os.path.exists(result_path):
        size_kb = os.path.getsize(result_path) / 1024
        print(f"  ✓ EXISTS ({size_kb:.1f} KB)")
        print(f"  ⚠ If this file is old, regenerate with: python generate_test_confusion_matrix.py")
    else:
        print(f"  ✗ NOT FOUND - Need to run: python generate_test_confusion_matrix.py")
    
    return True

def check_test_images():
    """Check if test images exist"""
    print("\n" + "=" * 70)
    print("TEST IMAGES CHECK")
    print("=" * 70)
    
    base_dir = os.path.dirname(os.path.abspath(__file__))
    test_dir = os.path.join(base_dir, 'wheat-disease-detection', 'dataset', 'test')
    
    if not os.path.exists(test_dir):
        print(f"✗ Test directory not found: {test_dir}")
        return False
    
    class_names = ['Brown_rust', 'Healthy', 'Yellow_rust']
    total_images = 0
    
    for class_name in class_names:
        class_dir = os.path.join(test_dir, class_name)
        if os.path.exists(class_dir):
            images = [f for f in os.listdir(class_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
            count = len(images)
            total_images += count
            print(f"  {class_name}: {count} images")
        else:
            print(f"  {class_name}: ✗ DIRECTORY NOT FOUND")
    
    print(f"\nTotal test images: {total_images}")
    return total_images > 0

def check_flask_code():
    """Check if Flask code has Grad-CAM and confusion matrix handling"""
    print("\n" + "=" * 70)
    print("FLASK CODE CHECK")
    print("=" * 70)
    
    base_dir = os.path.dirname(os.path.abspath(__file__))
    app_path = os.path.join(base_dir, 'app.py')
    
    if not os.path.exists(app_path):
        print(f"✗ app.py not found")
        return False
    
    with open(app_path, 'r') as f:
        content = f.read()
    
    checks = {
        'Grad-CAM generation': 'gradcam.generate_heatmap',
        'Heatmap visualization': 'save_heatmap_visualization',
        'Test confusion matrix check': 'confusion_matrix_test.png',
        'GradCAM results field': "'gradcam_image'",
        'Test CM results field': "'test_confusion_matrix'",
    }
    
    all_ok = True
    for check_name, search_string in checks.items():
        if search_string in content:
            print(f"  ✓ {check_name}")
        else:
            print(f"  ✗ {check_name} - NOT FOUND in app.py")
            all_ok = False
    
    return all_ok

def check_frontend_code():
    """Check if frontend code displays both images"""
    print("\n" + "=" * 70)
    print("FRONTEND CODE CHECK")
    print("=" * 70)
    
    base_dir = os.path.dirname(os.path.abspath(__file__))
    js_path = os.path.join(base_dir, 'static', 'js', 'results.js')
    
    if not os.path.exists(js_path):
        print(f"✗ results.js not found")
        return False
    
    with open(js_path, 'r') as f:
        content = f.read()
    
    checks = {
        'Grad-CAM display': 'prediction.gradcam_image',
        'Test CM display': 'prediction.test_confusion_matrix',
        'Image URL generation': 'generateResultsImageUrl',
    }
    
    all_ok = True
    for check_name, search_string in checks.items():
        if search_string in content:
            print(f"  ✓ {check_name}")
        else:
            print(f"  ✗ {check_name} - NOT FOUND in results.js")
            all_ok = False
    
    return all_ok

def print_next_steps():
    """Print recommended next steps"""
    print("\n" + "=" * 70)
    print("NEXT STEPS")
    print("=" * 70)
    
    print("""
1. GENERATE TEST CONFUSION MATRIX (if not already done):
   python generate_test_confusion_matrix.py
   
   This will:
   - Load the trained model
   - Process all test images
   - Generate confusion_matrix_test.png
   - Takes 5-10 minutes depending on dataset size

2. VERIFY FLASK IS RUNNING:
   python app.py
   
   Should see output like:
   [Grad-CAM Utilities Check] ✓ ...
   [Flask Initialization] ✓ ...

3. TEST GRAD-CAM GENERATION:
   - Open http://localhost:5000
   - Upload an image
   - Check Flask console for:
     [Grad-CAM Generation]
     ✓ Heatmap generated successfully
     ✓ Heatmap saved successfully

4. VERIFY RESULTS PAGE:
   - Check that image shows "Grad-CAM Heatmap Analysis" (not placeholder)
   - Check that confusion matrix appears below
   - If not, open browser F12 > Network tab and check:
     - /api/latest-prediction response has gradcam_image field populated
     - /api/latest-prediction response has test_confusion_matrix field populated

5. TROUBLESHOOTING:
   - Check Flask console output for error messages
   - Check static/results/ folder for generated files
   - Verify class_indices.json exists in wheat-disease-detection/results/
   - Ensure model file exists and is not corrupted
""")

def main():
    """Run all checks"""
    print("\n")
    print("╔" + "=" * 68 + "╗")
    print("║" + " " * 15 + "WHEAT DISEASE DETECTION DIAGNOSTIC" + " " * 19 + "║")
    print("╚" + "=" * 68 + "╝")
    
    results = {
        'Packages': check_environment(),
        'Directories': check_directories(),
        'Model': check_model(),
        'Grad-CAM Utils': check_gradcam_utils(),
        'Confusion Matrix Script': check_confusion_matrix_script(),
        'Test Images': check_test_images(),
        'Flask Code': check_flask_code(),
        'Frontend Code': check_frontend_code(),
    }
    
    print_next_steps()
    
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    
    all_ok = all(results.values())
    
    for check, result in results.items():
        status = "✓ PASS" if result else "✗ FAIL"
        print(f"{check:.<40} {status}")
    
    print("\n")
    if all_ok:
        print("✓ All checks passed! System is ready.")
        print("\nNext: Run 'python generate_test_confusion_matrix.py' if not done yet,")
        print("      then open http://localhost:5000 and test an image upload.")
    else:
        print("✗ Some checks failed. Please fix the issues above.")
        print("\nUse the troubleshooting guide above for help.")
    
    print("\n")
    return 0 if all_ok else 1

if __name__ == '__main__':
    sys.exit(main())
