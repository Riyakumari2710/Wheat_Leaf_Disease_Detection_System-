import os
import json
import base64
import sys
import shutil
import uuid
from datetime import datetime
from pathlib import Path
import importlib.util
from typing import Tuple, Optional, Dict, Any, List
from werkzeug.utils import secure_filename
from flask import Flask, render_template, request, jsonify, send_file, session
import numpy as np
import cv2
from sklearn.metrics import confusion_matrix
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns

# Import configuration
from config import config

# ============================================
# SYSTEM INITIALIZATION & VALIDATION
# ============================================

print("\n" + "="*70)
print("🌾 WHEAT DISEASE DETECTION SYSTEM - INITIALIZING")
print("="*70)

# Check Python version
print(f"\n[Python Version Check]")
python_version = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
print(f"Python: {python_version}")
print(f"Executable: {sys.executable}")

if sys.version_info.major == 3 and 9 <= sys.version_info.minor <= 12:
    print("✓ Python version compatible with TensorFlow")
elif sys.version_info.major == 3 and sys.version_info.minor >= 13:
    print("⚠ Python 3.13+ detected - TensorFlow compatibility may vary")
else:
    print("⚠ Python < 3.9 detected - TensorFlow may not work")

# TensorFlow & Keras import with detailed error handling
print(f"\n[TensorFlow & Keras Check]")
TENSORFLOW_AVAILABLE = False
TF_ERROR = None

try:
    import tensorflow as tf
    from tensorflow.keras.models import load_model
    from tensorflow.keras.preprocessing import image
    TENSORFLOW_AVAILABLE = True
    print(f"✓ TensorFlow {tf.__version__} loaded successfully")
except ImportError as e:
    TF_ERROR = str(e)
    print(f"✗ TensorFlow import failed: {e}")
    print("  Note: TensorFlow requires Python 3.9-3.12 for wheels")
except Exception as e:
    TF_ERROR = str(e)
    print(f"✗ TensorFlow error: {e}")

# Disease utilities import (BEFORE adding wheat-disease-detection to sys.path)
print(f"\n[Disease Utilities Check]")
try:
    from utils.infection_severity import estimate_infection_severity
    from utils.pdf_generator import generate_pdf_report
    from utils.disease_knowledge import get_disease_info, get_treatment_recommendations
    print("✓ Disease utilities loaded successfully")
except ImportError as e:
    print(f"✗ Could not import disease utilities: {e}")

# Heatmap utilities availability
print(f"\n[Heatmap Utilities Check]")
HEATMAP_ENGINE_AVAILABLE = True


# Simple heatmap generator (replacement for Grad-CAM)
def create_and_save_simple_heatmap(input_image_path: str, output_image_path: str):
    """Create a simple intensity-based heatmap and save overlay image.

    Returns the normalized heatmap (2D numpy array in [0,1]) on success, or None on failure.
    """
    try:
        img_bgr = cv2.imread(input_image_path)
        if img_bgr is None:
            raise FileNotFoundError(f"Could not read image: {input_image_path}")

        # Convert to grayscale and smooth
        img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        img_blurred = cv2.GaussianBlur(img_gray, (15, 15), 0)

        # Normalize to 0-1 float
        img_norm = cv2.normalize(img_blurred.astype('float32'), None, 0.0, 1.0, cv2.NORM_MINMAX)

        # Convert to 8-bit for colormap
        img_uint8 = np.uint8(255 * img_norm)

        # Apply JET colormap (BGR output)
        heatmap_colored = cv2.applyColorMap(img_uint8, cv2.COLORMAP_JET)

        # Overlay heatmap on original image
        alpha = 0.5
        overlay = cv2.addWeighted(img_bgr, 1 - alpha, heatmap_colored, alpha, 0)

        # Ensure output directory exists
        os.makedirs(os.path.dirname(output_image_path), exist_ok=True)

        # Save overlay (BGR)
        cv2.imwrite(output_image_path, overlay)

        return img_norm  # 2D float32 heatmap in [0,1]
    except Exception as e:
        print(f"✗ Simple heatmap generation failed: {e}")
        return None

# Confusion Matrix utilities import
print(f"\n[Confusion Matrix Utilities Check]")
CONFUSION_MATRIX_AVAILABLE = False
generate_confusion_matrix = None

# Dynamically load confusion_matrix_utils module
try:
    cm_utils_path = os.path.join(os.path.dirname(__file__), 'wheat-disease-detection', 'utils', 'confusion_matrix_utils.py')
    spec_cm = importlib.util.spec_from_file_location("confusion_matrix_utils", cm_utils_path)
    cm_utils_module = importlib.util.module_from_spec(spec_cm)
    spec_cm.loader.exec_module(cm_utils_module)
    generate_confusion_matrix = cm_utils_module.generate_confusion_matrix
    
    CONFUSION_MATRIX_AVAILABLE = True
    print("✓ Confusion Matrix utilities loaded successfully")
except Exception as e:
    print(f"✗ Could not import Confusion Matrix utilities: {e}")

# ============================================
# DATABASE & PATHS
# ============================================

print(f"\n[Paths & Directories Check]")
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
WHEAT_DIR = os.path.join(BASE_DIR, 'wheat-disease-detection')
MODEL_PATH = config.get_model_path()

print(f"Base Directory: {BASE_DIR}")
print(f"Model Path: {MODEL_PATH}")

if os.path.exists(WHEAT_DIR):
    print(f"✓ Wheat disease detection directory exists")
else:
    print(f"✗ Wheat disease detection directory NOT found")

if os.path.exists(MODEL_PATH):
    model_size_mb = os.path.getsize(MODEL_PATH) / (1024 * 1024)
    print(f"✓ Model file exists ({model_size_mb:.2f} MB)")
else:
    print(f"✗ Model file NOT found at {MODEL_PATH}")

# ============================================
# FLASK APP INITIALIZATION
# ============================================

print(f"\n[Flask Initialization]")
app = Flask(__name__, static_folder='static', static_url_path='/static')
app.config.from_object(config)
app.secret_key = config.SECRET_KEY
app.config['MAX_CONTENT_LENGTH'] = config.MAX_CONTENT_LENGTH
app.config['UPLOAD_FOLDER'] = config.get_upload_folder()
app.config['RESULTS_FOLDER'] = config.get_results_folder()
app.config['ALLOWED_EXTENSIONS'] = config.ALLOWED_EXTENSIONS

# ============================================
# FLASK SESSION CONFIGURATION
# ============================================
# Configure session using Flask's default signed cookie storage
# (no flask-session dependency required)
app.config['SESSION_TYPE'] = 'filesystem'
app.config['PERMANENT_SESSION_LIFETIME'] = config.PERMANENT_SESSION_LIFETIME
app.config['SESSION_COOKIE_SECURE'] = config.SESSION_COOKIE_SECURE
app.config['SESSION_COOKIE_HTTPONLY'] = config.SESSION_COOKIE_HTTPONLY
app.config['SESSION_COOKIE_SAMESITE'] = config.SESSION_COOKIE_SAMESITE
app.config['SESSION_COOKIE_NAME'] = 'wheat_disease_session'

# Try to use Flask-Session for persistent storage, fallback to cookies if not available
try:
    from flask_session import Session
    Session(app)
    print(f"✓ Flask-Session initialized (file system storage)")
except ImportError:
    print(f"⚠ Flask-Session not available, using signed cookie storage")
    print(f"  Note: For production, install flask-session: pip install flask-session")
    # Default Flask will use signed cookies - this is fine for development

print(f"✓ Flask app configured")
print(f"✓ Upload folder: {app.config['UPLOAD_FOLDER']}")
print(f"✓ Results folder: {app.config['RESULTS_FOLDER']}")
print(f"✓ Environment: {'PRODUCTION' if not config.DEBUG else 'DEVELOPMENT'}")
print(f"✓ Session Type: {app.config.get('SESSION_TYPE', 'signed_cookies')}")
print(f"✓ Session Cookie Name: {app.config.get('SESSION_COOKIE_NAME', 'session')}")

# ============================================
# CLASS NAMES & MODEL CONFIGURATION
# ============================================

def load_class_names_from_training() -> List[str]:
    """
    Load class names from the class_indices.json file created during training.
    This ensures the class order matches the model's training order (alphabetical by folder).
    
    The ImageDataGenerator.flow_from_directory() sorts folder names alphabetically,
    which determines the class index mapping. We must use this same order for predictions.
    
    Returns:
        List[str]: Ordered list of class names matching the model's output indices
    """
    class_indices_path = os.path.join(config.MODEL_DIR, 'class_indices.json')
    
    if os.path.exists(class_indices_path):
        try:
            with open(class_indices_path, 'r') as f:
                class_indices = json.load(f)
            
            # class_indices is {class_name: index}
            # Convert to [class_names ordered by index]
            class_names = [None] * len(class_indices)
            for class_name, index in class_indices.items():
                class_names[index] = class_name
            
            print(f"✓ Loaded class names from training: {class_names}")
            return class_names
        except Exception as e:
            print(f"✗ Error loading class_indices.json: {e}")
            print(f"  Falling back to config CLASS_NAMES")
            return config.CLASS_NAMES
    else:
        print(f"✗ class_indices.json not found at {class_indices_path}")
        print(f"  Please run training first to generate class mapping.")
        print(f"  Falling back to config CLASS_NAMES: {config.CLASS_NAMES}")
        return config.CLASS_NAMES

CLASS_NAMES = load_class_names_from_training()
INPUT_SHAPE = config.INPUT_SHAPE

# ============================================
# MODEL LOADING
# ============================================

print(f"\n[Model Loading Check]")
MODEL = None
MODEL_READY = False

def validate_upload_path(upload_folder: str, filename: str) -> Optional[str]:
    """
    Validate that the file path stays within the upload folder.
    Prevents path traversal attacks.
    
    Args:
        upload_folder: The base upload directory
        filename: The filename to validate
        
    Returns:
        Safe filepath if valid, None otherwise
    """
    # Get absolute paths
    base_abs = os.path.abspath(upload_folder)
    file_abs = os.path.abspath(os.path.join(upload_folder, filename))
    
    # Ensure the file path is within the upload folder
    if not file_abs.startswith(base_abs):
        return None
    
    return file_abs

def load_model_once() -> bool:
    """Load the model once and cache in memory."""
    global MODEL, MODEL_READY
    
    if MODEL is not None:
        print("✓ Model already loaded in memory")
        return True
    
    if not TENSORFLOW_AVAILABLE:
        print("✗ Cannot load model: TensorFlow not available")
        print(f"  Error: {TF_ERROR}")
        print("  Fix: Install TensorFlow with: pip install tensorflow")
        return False
    
    if not os.path.exists(MODEL_PATH):
        print(f"✗ Model file not found: {MODEL_PATH}")
        return False
    
    try:
        print(f"Loading model from {MODEL_PATH}...")
        MODEL = load_model(MODEL_PATH)
        MODEL_READY = True
        print(f"✓ Model loaded successfully")
        print(f"  Model shape: {MODEL.input_shape}")
        return True
    except Exception as e:
        print(f"✗ Failed to load model: {e}")
        MODEL_READY = False
        return False

# Attempt initial model load
load_model_once()

# ============================================
# GLOBAL STATUS
# ============================================

print(f"\n[STARTUP STATUS SUMMARY]")
print(f"  TensorFlow Available: {'✓ YES' if TENSORFLOW_AVAILABLE else '✗ NO'}")
print(f"  Model Ready: {'✓ YES' if MODEL_READY else '✗ NO'}")
print(f"  Heatmap Engine Available: {'✓ YES' if HEATMAP_ENGINE_AVAILABLE else '✗ NO'}")
print("\n" + "="*70)
print("Initialization complete!")
print("="*70 + "\n")

# Global data
prediction_history = []

# ============================================
# SESSION MIDDLEWARE
# ============================================

@app.before_request
def make_session_permanent():
    """Ensure session persists across requests"""
    session.permanent = True
    app.permanent_session_lifetime = app.config['PERMANENT_SESSION_LIFETIME']


def ensure_upload_folders():
    """Ensure upload and results folders exist"""
    folders = [
        app.config['UPLOAD_FOLDER'],
        app.config['RESULTS_FOLDER']
    ]
    
    for folder in folders:
        try:
            os.makedirs(folder, exist_ok=True)
            if os.path.isdir(folder) and os.access(folder, os.W_OK):
                print(f"✓ Folder ready: {folder}")
            else:
                print(f"⚠ Folder exists but may not be writable: {folder}")
        except Exception as e:
            print(f"✗ Error creating folder {folder}: {e}")
    
    # Auto-generate confusion matrix if it doesn't exist
    auto_generate_confusion_matrix()


def auto_generate_confusion_matrix():
    """
    Automatically generate confusion matrix on startup if it doesn't exist.
    This ensures the confusion matrix is always available on the results page.
    Falls back to validation dataset if test dataset is empty.
    """
    if not CONFUSION_MATRIX_AVAILABLE:
        print("\n[Confusion Matrix Auto-Generation] Skipped - utilities not available")
        return
    
    results_dir = app.config['RESULTS_FOLDER']
    cm_path = os.path.join(results_dir, 'confusion_matrix_test.png')
    
    # Check if confusion matrix already exists and is recent
    if os.path.exists(cm_path):
        file_age_seconds = (datetime.now() - datetime.fromtimestamp(os.path.getmtime(cm_path))).total_seconds()
        file_age_days = file_age_seconds / (24 * 3600)
        
        # Only regenerate if older than 30 days
        if file_age_days < 30:
            print(f"\n[Confusion Matrix Auto-Generation] Found recent CM (generated {file_age_days:.1f} days ago)")
            return
        else:
            print(f"\n[Confusion Matrix Auto-Generation] Found old CM (generated {file_age_days:.1f} days ago) - regenerating...")
    else:
        print(f"\n[Confusion Matrix Auto-Generation] Starting automatic generation...")
    
    # Paths for model and datasets
    base_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(base_dir, 'wheat-disease-detection', 'results', 'wheat_disease_model.h5')
    test_dir = os.path.join(base_dir, 'wheat-disease-detection', 'dataset', 'test')
    val_dir = os.path.join(base_dir, 'wheat-disease-detection', 'dataset', 'val')
    
    # Check if model exists
    if not os.path.exists(model_path):
        print(f"⚠ Model not found at {model_path} - skipping confusion matrix generation")
        return
    
    # Use test dataset if available, otherwise use validation dataset
    dataset_to_use = None
    dataset_name = "test"
    
    if os.path.exists(test_dir) and len(os.listdir(test_dir)) > 0:
        # Check if test dir has subdirectories with images
        has_classes = any(os.path.isdir(os.path.join(test_dir, d)) for d in os.listdir(test_dir))
        if has_classes:
            dataset_to_use = test_dir
            dataset_name = "test"
    
    # Fall back to validation dataset if test is empty
    if dataset_to_use is None:
        if os.path.exists(val_dir) and len(os.listdir(val_dir)) > 0:
            has_classes = any(os.path.isdir(os.path.join(val_dir, d)) for d in os.listdir(val_dir))
            if has_classes:
                dataset_to_use = val_dir
                dataset_name = "validation"
    
    # If no dataset available, skip
    if dataset_to_use is None:
        print(f"⚠ Neither test nor validation dataset found - skipping confusion matrix generation")
        return
    
    print(f"  Using {dataset_name} dataset: {dataset_to_use}")
    
    # Generate confusion matrix
    success, output_path, stats = generate_confusion_matrix(
        model_path=model_path,
        test_dir=dataset_to_use,
        output_dir=results_dir,
        class_names=CLASS_NAMES,
        verbose=False
    )
    
    if success:
        print(f"✓ Confusion matrix auto-generated successfully from {dataset_name} dataset")
        print(f"  Accuracy: {stats.get('overall_accuracy', 0):.2f}%")
    else:
        print(f"⚠ Confusion matrix auto-generation failed - will show placeholder message")


# Ensure folders exist on startup
ensure_upload_folders()


def generate_and_save_confusion_matrix(y_true, y_pred, class_names, output_path):
    """
    Generate and save a confusion matrix visualization
    
    Args:
        y_true: True class labels (indices)
        y_pred: Predicted class labels (indices)
        class_names: List of class names
        output_path: Path to save the confusion matrix image
    """
    try:
        print(f"\n[Confusion Matrix Generation]")
        print(f"  True labels: {y_true}")
        print(f"  Predicted labels: {y_pred}")
        
        # Generate confusion matrix
        cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
        
        print(f"  Confusion matrix shape: {cm.shape}")
        print(f"  Matrix:\n{cm}")
        
        # Create visualization
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=class_names,
                    yticklabels=class_names,
                    cbar_kws={'label': 'Count'})
        plt.title('Confusion Matrix', fontsize=16, fontweight='bold')
        plt.ylabel('True Label', fontsize=12)
        plt.xlabel('Predicted Label', fontsize=12)
        plt.tight_layout()
        
        # Save figure
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        if os.path.exists(output_path):
            file_size = os.path.getsize(output_path)
            print(f"  ✓ Confusion matrix saved successfully ({file_size} bytes)")
            return True
        else:
            print(f"  ✗ Failed to save confusion matrix")
            return False
            
    except Exception as e:
        print(f"  ✗ Error generating confusion matrix: {e}")
        import traceback
        traceback.print_exc()
        return False

# ============================================
# ROUTES
# ============================================

@app.route('/')
def index() -> str:
    """Main upload page"""
    return render_template('index.html')

@app.route('/api/predict', methods=['POST'])
def predict() -> Tuple[Dict[str, Any], int]:
    """API endpoint for disease prediction"""
    try:
        # Check if TensorFlow is available
        if not TENSORFLOW_AVAILABLE:
            return jsonify({'error': 'Model service unavailable. TensorFlow not installed. Please fix environment.'}), 503
        
        # Check if model is loaded
        if MODEL is None or not MODEL_READY:
            return jsonify({'error': 'Model not loaded. Please install TensorFlow.'}), 500
        
        # Check if file is in request
        if 'file' not in request.files:
            return jsonify({'error': 'No file provided'}), 400
        
        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        # Check file extension
        allowed_extensions = {'jpg', 'jpeg', 'png'}
        if not ('.' in file.filename and file.filename.rsplit('.', 1)[1].lower() in allowed_extensions):
            return jsonify({'error': 'Invalid file type. Allowed: jpg, jpeg, png'}), 400
        
        # Save uploaded file with security validation
        filename = secure_filename(file.filename)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S_')
        filename = timestamp + filename
        
        # Validate path to prevent directory traversal
        filepath = validate_upload_path(app.config['UPLOAD_FOLDER'], filename)
        if filepath is None:
            return jsonify({'error': 'Invalid filename'}), 400
            
        file.save(filepath)
        
        # Prepare image for prediction
        print(f"\n[Prediction Pipeline]")
        print(f"  Input file: {filepath}")
        print(f"  Target size: {INPUT_SHAPE}")
        
        img = image.load_img(filepath, target_size=INPUT_SHAPE)
        img_array = image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0)
        img_array = img_array / 255.0
        
        print(f"  Image array shape: {img_array.shape}")
        print(f"  Image array range: [{img_array.min():.3f}, {img_array.max():.3f}]")
        
        # Make prediction
        predictions = MODEL.predict(img_array, verbose=0)
        predicted_class_idx = np.argmax(predictions[0])
        confidence = float(predictions[0][predicted_class_idx])
        predicted_class = CLASS_NAMES[predicted_class_idx]
        
        # Debug logging for label mapping verification
        print(f"\n  Prediction Results:")
        print(f"  CLASS_NAMES: {CLASS_NAMES}")
        for idx, (class_name, score) in enumerate(zip(CLASS_NAMES, predictions[0])):
            marker = " ← PREDICTED" if idx == predicted_class_idx else ""
            print(f"    [{idx}] {class_name:20s}: {score:.4f}{marker}")
        print(f"  Final prediction: {predicted_class} (confidence: {confidence:.2%})")
        
        # Generate simple intensity-based heatmap
        heatmap = None
        output_filename = None
        severity_percentage = 0
        severity_level = "Unknown"
        
        # Default severity based on disease type and confidence
        if predicted_class.lower() == 'healthy':
            severity_percentage = 0
            severity_level = 'Healthy'
        else:
            # Estimate severity based on confidence as a fallback
            severity_percentage = min(confidence * 100, 100)  # Use confidence as proxy
            if severity_percentage < 10:
                severity_level = 'Trace'
            elif severity_percentage < 20:
                severity_level = 'Low Infection'
            elif severity_percentage < 50:
                severity_level = 'Moderate Infection'
            else:
                severity_level = 'Severe Infection'
        
        try:
            print(f"\n[Heatmap Generation]")
            original_image = cv2.imread(filepath)
            if original_image is None:
                print(f"✗ Could not read original image from {filepath}")
            else:
                # Create unique filename using timestamp + UUID to prevent overwriting
                timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
                unique_id = str(uuid.uuid4())[:8]
                original_name = os.path.splitext(filename)[0]
                output_filename = f"heatmap_{timestamp}_{unique_id}_{original_name}.png"
                output_path = os.path.join(app.config['RESULTS_FOLDER'], output_filename)

                # Generate and save simple heatmap overlay
                heatmap = create_and_save_simple_heatmap(filepath, output_path)

                if heatmap is None:
                    print(f"✗ Simple heatmap generation failed")
                    output_filename = None
                else:
                    if os.path.exists(output_path):
                        file_size = os.path.getsize(output_path)
                        print(f"✓ Heatmap saved successfully ({file_size} bytes)")
                    else:
                        print(f"✗ Heatmap file not found after save: {output_path}")
                        output_filename = None

                    # Estimate infection severity using intensity-based heatmap
                    try:
                        severity_percentage, severity_level = estimate_infection_severity(heatmap, predicted_class)
                    except Exception:
                        # Fallback to confidence-based heuristic
                        severity_percentage = min(confidence * 100, 100)
                        if severity_percentage < 10:
                            severity_level = 'Trace'
                        elif severity_percentage < 20:
                            severity_level = 'Low Infection'
                        elif severity_percentage < 50:
                            severity_level = 'Moderate Infection'
                        else:
                            severity_level = 'Severe Infection'
        except Exception as heat_err:
            print(f"✗ Heatmap generation error: {heat_err}")
            import traceback
            traceback.print_exc()
            output_filename = None
            heatmap = None
        
        # Check if test confusion matrix exists (pre-generated from test dataset)
        test_confusion_matrix = None
        test_cm_path = os.path.join(app.config['RESULTS_FOLDER'], 'confusion_matrix_test.png')
        if os.path.exists(test_cm_path):
            test_confusion_matrix = 'confusion_matrix_test.png'
            print(f"\n[Test Confusion Matrix]")
            print(f"  ✓ Found pre-generated test confusion matrix: {test_cm_path}")
        else:
            print(f"\n[Test Confusion Matrix]")
            print(f"  ⚠ No pre-generated test confusion matrix found at {test_cm_path}")
            print(f"  To generate it, run: python generate_test_confusion_matrix.py")
        
        # Create result dictionary with ALL required fields
        # These fields are CRITICAL for the frontend to render correctly
        result = {
            'image_name': filename,
            'original_filename': file.filename,
            'predicted_disease': predicted_class,
            'confidence': confidence,
            'confidence_percentage': f"{confidence * 100:.1f}%",
            'severity_percentage': severity_percentage,
            'severity_level': severity_level,
            'all_predictions': {CLASS_NAMES[i]: float(predictions[0][i]) for i in range(len(CLASS_NAMES))},
            'heatmap_image': output_filename if output_filename else None,
            'test_confusion_matrix': test_confusion_matrix if test_confusion_matrix else None,
            'upload_path': filepath,
            'timestamp': datetime.now().isoformat(),
            'disease_info': get_disease_info(predicted_class),
            'treatment_recommendations': get_treatment_recommendations(predicted_class),
            'prediction_id': datetime.now().isoformat()  # CRITICAL: Unique ID for this prediction
        }
        
        # Validate all required fields exist
        if not result['timestamp'] or not result['prediction_id']:
            print("✗ ERROR: Missing timestamp or prediction_id")
            return jsonify({'error': 'Failed to generate prediction metadata'}), 500
        
        # Store in session AND global history
        # Session is primary for multi-user support, history for local tracking
        if 'predictions' not in session:
            session['predictions'] = []
        
        session['predictions'].append(result)
        session.modified = True
        session.permanent = True  # Ensure session persists
        
        print(f"\n✓ Prediction stored in session")
        print(f"  Total predictions in session: {len(session['predictions'])}")
        print(f"  Current prediction ID: {result['prediction_id']}")
        print(f"  Session permanent: {session.permanent}")
        print(f"  Session modified: {session.modified}")
        
        # Add to prediction history (for statistics)
        prediction_history.append(result)
        
        # CRITICAL: Return the current prediction with fresh data
        # This ensures the client has the exact data that was stored
        print(f"\n✓ Returning prediction response with id: {result['prediction_id']}")
        return jsonify(result), 200
    
    except Exception as e:
        print(f"✗ Prediction error: {str(e)}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

@app.route('/results')
def results():
    """
    Results page - shows prediction by ID or latest prediction
    
    This route now relies on JavaScript to fetch the data via API,
    preventing template caching issues.
    """
    # Ensure session is marked permanent for persistence
    session.permanent = True
    
    # Get prediction ID from query parameter or use latest
    prediction_id = request.args.get('prediction_id', None)
    
    # Validate session exists
    if 'predictions' not in session or len(session['predictions']) == 0:
        print(f"[Results] No predictions in session")
        print(f"[Results] Session data: {dict(session)}")
        return render_template('results.html', prediction=None, prediction_id=None)
    
    # For backward compatibility, still pass prediction to template
    # But the main rendering is now done by JavaScript
    if prediction_id:
        # Find specific prediction by ID
        latest_prediction = None
        for pred in session['predictions']:
            if pred.get('prediction_id') == prediction_id:
                latest_prediction = pred
                break
        
        if not latest_prediction:
            print(f"[Results] Prediction with ID {prediction_id} not found, using latest")
            print(f"[Results] Available IDs: {[p.get('prediction_id') for p in session['predictions']]}")
            # Fallback to latest if ID not found
            latest_prediction = session['predictions'][-1]
    else:
        # Use latest prediction
        latest_prediction = session['predictions'][-1]
    
    print(f"[Results] Rendering with prediction ID: {latest_prediction.get('prediction_id')}")
    print(f"[Results] Total predictions in session: {len(session['predictions'])}")
    
    try:
        return render_template('results.html', prediction=latest_prediction, prediction_id=latest_prediction.get('prediction_id'))
    except Exception as e:
        print(f"[Results] Error rendering template: {e}")
        import traceback
        traceback.print_exc()
        # Return minimal template on error - JS will fetch the data
        return render_template('results.html', prediction=None, prediction_id=prediction_id)

@app.route('/api/latest-prediction')
def get_latest_prediction():
    """
    Get the latest prediction data with freshness guarantee.
    Always returns the most recent prediction from the session.
    """
    # Ensure session is marked permanent
    session.permanent = True
    
    print(f"\n[API/latest-prediction] Request received")
    print(f"[API/latest-prediction] Session keys: {list(session.keys())}")
    
    if 'predictions' not in session or len(session['predictions']) == 0:
        print(f"[API/latest-prediction] No predictions in session")
        return jsonify({'error': 'No predictions yet', 'session_data': dict(session)}), 404
    
    # Get the most recent prediction from session
    latest_pred = session['predictions'][-1]
    
    # Validate prediction has required fields
    required_fields = ['predicted_disease', 'timestamp', 'prediction_id']
    missing_fields = [field for field in required_fields if field not in latest_pred or not latest_pred[field]]
    
    if missing_fields:
        print(f"[API/latest-prediction] Missing required fields in prediction: {missing_fields}")
        return jsonify({'error': f'Prediction data incomplete: missing {missing_fields}'}), 500
    
    # Verify files exist if upload_path is specified
    upload_path = latest_pred.get('upload_path')
    if upload_path and not os.path.exists(upload_path):
        print(f"[API/latest-prediction] Source image file not found: {upload_path}")
        # Don't fail - the image might have been deleted, but return prediction
    
    print(f"[API/latest-prediction] Returning latest prediction with ID: {latest_pred.get('prediction_id')}")
    print(f"[API/latest-prediction] Total predictions in session: {len(session['predictions'])}")
    
    # Return fresh data with no cache
    response = jsonify(latest_pred)
    response.headers['Cache-Control'] = 'no-cache, no-store, must-revalidate'
    response.headers['Pragma'] = 'no-cache'
    response.headers['Expires'] = '0'
    return response, 200

@app.route('/api/prediction/<prediction_id>')
def get_prediction_by_id(prediction_id):
    """
    Get a specific prediction by its ID.
    Ensures you get exactly the prediction you requested.
    """
    # Ensure session is marked permanent
    session.permanent = True
    
    print(f"\n[API/prediction] Request for ID: {prediction_id}")
    print(f"[API/prediction] Session keys: {list(session.keys())}")
    
    if 'predictions' not in session or len(session['predictions']) == 0:
        print(f"[API/prediction] No predictions found in session")
        return jsonify({'error': 'No predictions found'}), 404
    
    # Find prediction by ID
    matching_pred = None
    for pred in session['predictions']:
        if pred.get('prediction_id') == prediction_id:
            matching_pred = pred
            break
    
    if not matching_pred:
        print(f"[API/prediction] Prediction with ID {prediction_id} not found")
        available_ids = [p.get('prediction_id') for p in session['predictions']]
        print(f"[API/prediction] Available IDs: {available_ids}")
        return jsonify({'error': f'Prediction {prediction_id} not found'}), 404
    
    # Validate prediction has required fields
    required_fields = ['predicted_disease', 'timestamp', 'prediction_id']
    missing_fields = [field for field in required_fields if field not in matching_pred or not matching_pred[field]]
    
    if missing_fields:
        print(f"[API/prediction] Missing required fields in prediction {prediction_id}: {missing_fields}")
        return jsonify({'error': f'Prediction data incomplete: missing {missing_fields}'}), 500
    
    # Verify files exist if upload_path is specified
    upload_path = matching_pred.get('upload_path')
    if upload_path and not os.path.exists(upload_path):
        print(f"[API/prediction] Source image file not found: {upload_path}")
        # Don't fail - the image might have been deleted, but return prediction
    
    print(f"[API/prediction] Returning prediction with ID: {prediction_id}")
    
    # Return with no-cache headers
    response = jsonify(matching_pred)
    response.headers['Cache-Control'] = 'no-cache, no-store, must-revalidate'
    response.headers['Pragma'] = 'no-cache'
    response.headers['Expires'] = '0'
    return response, 200

@app.route('/dashboard')
def dashboard():
    """Analytics dashboard"""
    if 'predictions' not in session:
        session['predictions'] = []
    
    predictions = session['predictions']
    return render_template('dashboard.html', predictions=predictions)

@app.route('/api/dashboard-data')
def get_dashboard_data():
    """Get analytics data for dashboard"""
    if 'predictions' not in session:
        session['predictions'] = []
    
    predictions = session['predictions']
    
    # Calculate statistics
    total_predictions = len(predictions)
    
    # Disease distribution
    disease_counts = {}
    for pred in predictions:
        disease = pred['predicted_disease']
        disease_counts[disease] = disease_counts.get(disease, 0) + 1
    
    # Healthy vs Infected
    healthy_count = disease_counts.get('Healthy', 0)
    infected_count = total_predictions - healthy_count
    
    # Average confidence by disease
    avg_confidence_by_disease = {}
    disease_predictions = {}
    for pred in predictions:
        disease = pred['predicted_disease']
        if disease not in disease_predictions:
            disease_predictions[disease] = []
        disease_predictions[disease].append(pred['confidence'])
    
    for disease, confidences in disease_predictions.items():
        avg_confidence_by_disease[disease] = np.mean(confidences)
    
    # Severity distribution
    severity_distribution = {}
    for pred in predictions:
        severity = pred['severity_level']
        severity_distribution[severity] = severity_distribution.get(severity, 0) + 1
    
    data = {
        'total_predictions': total_predictions,
        'disease_distribution': disease_counts,
        'healthy_count': healthy_count,
        'infected_count': infected_count,
        'average_confidence_by_disease': {k: float(v) for k, v in avg_confidence_by_disease.items()},
        'severity_distribution': severity_distribution,
        'recent_predictions': predictions[-10:] if len(predictions) > 10 else predictions
    }
    
    return jsonify(data), 200

@app.route('/api/download-report', methods=['POST'])
def download_report():
    """Generate and download PDF report"""
    try:
        if 'predictions' not in session or len(session['predictions']) == 0:
            return jsonify({'error': 'No predictions to report'}), 404
        
        prediction = session['predictions'][-1]
        
        # Get the uploaded image and heatmap (if available)
        uploaded_image_path = prediction['upload_path']
        heatmap_image_name = prediction.get('heatmap_image')
        heatmap_image_path = os.path.join(app.config['RESULTS_FOLDER'], heatmap_image_name) if heatmap_image_name else None

        # Generate PDF (pdf_generator expects a gradcam_image_path parameter - pass heatmap path)
        pdf_path = generate_pdf_report(
            prediction=prediction,
            uploaded_image_path=uploaded_image_path,
            gradcam_image_path=heatmap_image_path,
            results_folder=app.config['RESULTS_FOLDER']
        )
        
        return send_file(
            pdf_path,
            as_attachment=True,
            download_name=f"wheat_disease_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
        )
    
    except Exception as e:
        print(f"Report generation error: {str(e)}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/prediction-history')
def get_prediction_history():
    """Get all predictions from current session"""
    if 'predictions' not in session:
        return jsonify([]), 200
    
    return jsonify(session['predictions']), 200

@app.route('/api/clear-history', methods=['POST'])
def clear_history():
    """Clear prediction history"""
    session['predictions'] = []
    session.modified = True
    return jsonify({'message': 'History cleared'}), 200

@app.route('/api/session-debug')
def session_debug():
    """Debug endpoint to check session status"""
    session.permanent = True
    
    debug_info = {
        'session_id': request.cookies.get('wheat_disease_session', 'NOT_SET'),
        'session_data': dict(session),
        'predictions_count': len(session.get('predictions', [])),
        'session_keys': list(session.keys()),
        'cookies': {
            'wheat_disease_session': request.cookies.get('wheat_disease_session', 'NOT_SET'),
            'session': request.cookies.get('session', 'NOT_SET')
        }
    }
    
    if 'predictions' in session:
        debug_info['last_prediction_id'] = session['predictions'][-1].get('prediction_id') if session['predictions'] else None
    
    return jsonify(debug_info), 200


@app.route('/api/test-session-store', methods=['POST'])
def test_session_store():
    """Test endpoint to store a test prediction in session"""
    session.permanent = True
    
    if 'predictions' not in session:
        session['predictions'] = []
    
    test_pred = {
        'test_id': 'test_' + datetime.now().isoformat(),
        'predicted_disease': 'Test Disease',
        'timestamp': datetime.now().isoformat(),
        'prediction_id': 'test_' + datetime.now().isoformat(),
        'confidence': 0.95,
        'message': 'This is a test prediction'
    }
    
    session['predictions'].append(test_pred)
    session.modified = True
    
    return jsonify({
        'message': 'Test prediction stored',
        'prediction': test_pred,
        'total_predictions': len(session['predictions'])
    }), 200


@app.route('/api/health')
def health_check():
    """Health check endpoint with session diagnostics"""
    session.permanent = True
    
    return jsonify({
        'status': 'ok',
        'tensorflow_available': TENSORFLOW_AVAILABLE,
        'model_ready': MODEL_READY,
        'heatmap_available': HEATMAP_ENGINE_AVAILABLE,
        'session_active': len(session) > 0,
        'predictions_in_session': len(session.get('predictions', [])),
        'session_keys': list(session.keys()),
        'timestamp': datetime.now().isoformat()
    }), 200

@app.route('/api/status')
def status():
    """Get system status"""
    return jsonify({
        'tensorflow_available': TENSORFLOW_AVAILABLE,
        'tensorflow_error': TF_ERROR,
        'model_ready': MODEL_READY,
        'model_path': MODEL_PATH,
        'model_exists': os.path.exists(MODEL_PATH),
        'heatmap_available': HEATMAP_ENGINE_AVAILABLE,
        'uploads_folder': app.config['UPLOAD_FOLDER'],
        'uploads_folder_exists': os.path.exists(app.config['UPLOAD_FOLDER']),
        'python_version': f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        'timestamp': datetime.now().isoformat()
    }), 200

@app.errorhandler(404)
def not_found(error):
    return render_template('404.html'), 404

@app.errorhandler(500)
def server_error(error):
    return jsonify({'error': 'Internal server error'}), 500

if __name__ == '__main__':
    print("\n" + "="*70)
    print("🌾 STARTING FLASK SERVER")
    print("="*70)
    print("Server will be available at: http://localhost:5000")
    print("Press CTRL+C to stop the server")
    print("="*70 + "\n")
    
    if not MODEL_READY:
        print("⚠ WARNING: Model not ready. Predictions will not work.")
        print("To fix this issue, run: python check_env.py")
        print("")
    
    app.run(debug=True, host='0.0.0.0', port=5000)
