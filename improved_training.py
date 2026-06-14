"""
Improved Training Script using Transfer Learning (MobileNetV2)
Better features extraction, faster convergence, and higher accuracy.
"""

import os
import sys
import json
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), 'wheat-disease-detection')))

from utils.preprocessing import load_training_data, load_validation_data

print("\n" + "="*80)
print("IMPROVED TRAINING SCRIPT - Transfer Learning with MobileNetV2")
print("="*80)

# ============================================================================
# 1. BUILD TRANSFER LEARNING MODEL
# ============================================================================

def build_transfer_learning_model(num_classes=3, input_shape=(224, 224, 3)):
    """
    Build model using MobileNetV2 pre-trained on ImageNet.
    
    MobileNetV2 advantages:
    - Pre-trained on 1.4M ImageNet images
    - Lightweight (13.3 MB) - fast inference
    - Good feature extraction for similar domains
    - Transfers well to wheat disease detection
    """
    
    print("\n[Model Architecture]")
    print("Building MobileNetV2 transfer learning model...")
    
    # Load pre-trained MobileNetV2 (without top layers)
    base_model = MobileNetV2(
        input_shape=input_shape,
        include_top=False,  # Remove classification head
        weights='imagenet'  # Load ImageNet weights
    )
    
    # Freeze base model weights (transfer learning)
    base_model.trainable = False
    print("✓ Froze MobileNetV2 base model weights")
    
    # Build new classification head
    model = models.Sequential([
        base_model,
        
        # Global average pooling instead of flatten (better for transfer learning)
        layers.GlobalAveragePooling2D(),
        
        # Dense layers with dropout for classification
        layers.Dense(256, activation='relu'),
        layers.Dropout(0.3),
        
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.3),
        
        # Output layer
        layers.Dense(num_classes, activation='softmax')
    ])
    
    # Compile model
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model, base_model


def build_basic_cnn_model(num_classes=3, input_shape=(224, 224, 3)):
    """
    Build improved basic CNN (from scratch) with better architecture.
    Use this if transfer learning doesn't work or is not needed.
    """
    
    print("\n[Model Architecture]")
    print("Building improved CNN model from scratch...")
    
    model = models.Sequential([
        # Block 1: 32 filters
        layers.Conv2D(32, (3, 3), padding='same', activation='relu', input_shape=input_shape),
        layers.Conv2D(32, (3, 3), padding='same', activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        # Block 2: 64 filters
        layers.Conv2D(64, (3, 3), padding='same', activation='relu'),
        layers.Conv2D(64, (3, 3), padding='same', activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        # Block 3: 128 filters
        layers.Conv2D(128, (3, 3), padding='same', activation='relu'),
        layers.Conv2D(128, (3, 3), padding='same', activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        # Block 4: 256 filters
        layers.Conv2D(256, (3, 3), padding='same', activation='relu'),
        layers.Conv2D(256, (3, 3), padding='same', activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        # Fully connected layers
        layers.Flatten(),
        
        layers.Dense(512, activation='relu'),
        layers.Dropout(0.5),
        
        layers.Dense(256, activation='relu'),
        layers.Dropout(0.5),
        
        layers.Dense(num_classes, activation='softmax')
    ])
    
    # Compile
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model, None


# ============================================================================
# 2. TRAIN MODEL
# ============================================================================

def train_model(train_dir, val_dir, use_transfer_learning=True, epochs=50, batch_size=32, results_dir='results'):
    """
    Train the model with improved preprocessing and callbacks.
    """
    
    print("\n[Data Loading]")
    print("Loading training data...")
    train_generator = load_training_data(train_dir, batch_size=batch_size, target_size=(224, 224))
    
    print("Loading validation data...")
    val_generator = load_validation_data(val_dir, batch_size=batch_size, target_size=(224, 224))
    
    num_classes = len(train_generator.class_indices)
    
    # Display class indices
    print("\n[Class Indices Mapping]")
    print("ImageDataGenerator.flow_from_directory() creates this mapping:")
    print("(Alphabetical order by folder name)\n")
    
    for class_name, class_idx in sorted(train_generator.class_indices.items(), key=lambda x: x[1]):
        print(f"  Index {class_idx} → {class_name}")
    
    print("\n✓ This mapping will be saved to class_indices.json")
    
    # Build model
    if use_transfer_learning:
        print("\n[Transfer Learning Mode]")
        model, base_model = build_transfer_learning_model(num_classes=num_classes)
    else:
        print("\n[Training from Scratch Mode]")
        model, base_model = build_basic_cnn_model(num_classes=num_classes)
    
    print("\n" + "-"*80)
    print("Model Summary:")
    print("-"*80)
    model.summary()
    
    # Callbacks for better training
    print("\n[Training Configuration]")
    print(f"Batch size: {batch_size}")
    print(f"Epochs: {epochs}")
    print(f"Initial learning rate: 0.001")
    
    callbacks = [
        # Early stopping if validation loss plateaus
        EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True,
            verbose=1
        ),
        
        # Reduce learning rate if loss plateaus
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-7,
            verbose=1
        ),
        
        # Save best model
        ModelCheckpoint(
            os.path.join(results_dir, 'wheat_disease_model_best.h5'),
            monitor='val_accuracy',
            save_best_only=True,
            verbose=0
        )
    ]
    
    print("Callbacks: EarlyStopping, ReduceLROnPlateau, ModelCheckpoint")
    
    # Train model
    print("\n" + "="*80)
    print("TRAINING STARTED")
    print("="*80 + "\n")
    
    history = model.fit(
        train_generator,
        epochs=epochs,
        validation_data=val_generator,
        callbacks=callbacks,
        verbose=1
    )
    
    # Fine-tune transfer learning model if applicable
    if use_transfer_learning and base_model is not None:
        print("\n" + "="*80)
        print("FINE-TUNING PHASE (Unfreezing last layers)")
        print("="*80)
        
        # Unfreeze last layers for fine-tuning
        base_model.trainable = True
        for layer in base_model.layers[:-10]:  # Freeze all but last 10 layers
            layer.trainable = False
        
        print(f"Unfroze last 10 layers of base model")
        
        # Recompile with lower learning rate
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=1e-5),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        print("Recompiled with learning rate: 0.00001\n")
        
        history_fine = model.fit(
            train_generator,
            epochs=20,  # Fine-tune for fewer epochs
            validation_data=val_generator,
            callbacks=callbacks,
            initial_epoch=history.epoch[-1] if history.epoch else 0,
            verbose=1
        )
    
    # Save model and class indices
    print("\n" + "="*80)
    print("SAVING MODEL & METADATA")
    print("="*80)
    
    os.makedirs(results_dir, exist_ok=True)
    
    model_path = os.path.join(results_dir, 'wheat_disease_model.h5')
    model.save(model_path)
    print(f"✓ Model saved to: {model_path}")
    
    # Save class indices for inference
    class_indices = train_generator.class_indices
    class_indices_path = os.path.join(results_dir, 'class_indices.json')
    with open(class_indices_path, 'w') as f:
        json.dump(class_indices, f, indent=2)
    print(f"✓ Class indices saved to: {class_indices_path}")
    
    # Save training history plot
    try:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
        
        # Accuracy plot
        ax1.plot(history.history['accuracy'], label='Training Accuracy')
        ax1.plot(history.history['val_accuracy'], label='Validation Accuracy')
        ax1.set_title('Model Accuracy')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Accuracy')
        ax1.legend()
        ax1.grid(True)
        
        # Loss plot
        ax2.plot(history.history['loss'], label='Training Loss')
        ax2.plot(history.history['val_loss'], label='Validation Loss')
        ax2.set_title('Model Loss')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Loss')
        ax2.legend()
        ax2.grid(True)
        
        history_plot_path = os.path.join(results_dir, 'training_history.png')
        plt.savefig(history_plot_path, dpi=150, bbox_inches='tight')
        print(f"✓ Training history plot saved to: {history_plot_path}")
        plt.close()
    except Exception as e:
        print(f"⚠ Could not save history plot: {e}")
    
    # Training summary
    print("\n" + "="*80)
    print("TRAINING SUMMARY")
    print("="*80)
    
    final_train_acc = history.history['accuracy'][-1]
    final_val_acc = history.history['val_accuracy'][-1]
    final_train_loss = history.history['loss'][-1]
    final_val_loss = history.history['val_loss'][-1]
    
    print(f"\nFinal Training Accuracy:   {final_train_acc:.1%}")
    print(f"Final Validation Accuracy: {final_val_acc:.1%}")
    print(f"Final Training Loss:       {final_train_loss:.4f}")
    print(f"Final Validation Loss:     {final_val_loss:.4f}")
    
    if final_val_acc < 0.80:
        print("\n⚠ WARNING: Validation accuracy is below 80%")
        print("  Model might not be performing well on new data")
        print("  Consider: more training epochs, more data augmentation, or dataset issues")
    else:
        print("\n✓ Good validation accuracy!")
    
    print("\n" + "="*80)
    print("NEXT STEPS")
    print("="*80)
    print("""
1. Run prediction debugging:
   python debug_predictions.py

2. Start Flask app:
   python app.py

3. Test predictions via web interface

4. If predictions still wrong:
   - Check debug_predictions.py output for systematic errors
   - Verify dataset images are correctly labeled
   - Consider dataset collection issues
   - Use verify_dataset.py to check for class imbalance
""")
    
    print("="*80 + "\n")
    
    return model, class_indices


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--transfer-learning', action='store_true', default=True,
                       help='Use transfer learning with MobileNetV2 (default)')
    parser.add_argument('--from-scratch', action='store_true',
                       help='Train improved CNN from scratch')
    parser.add_argument('--epochs', type=int, default=50,
                       help='Number of training epochs (default: 50)')
    parser.add_argument('--batch-size', type=int, default=32,
                       help='Batch size (default: 32)')
    
    args = parser.parse_args()
    
    train_dir = 'wheat-disease-detection/dataset/train'
    val_dir = 'wheat-disease-detection/dataset/val'
    results_dir = 'wheat-disease-detection/results'
    
    if not os.path.exists(train_dir):
        print(f"✗ Training directory not found: {train_dir}")
        sys.exit(1)
    
    # Determine which model to use
    use_transfer = not args.from_scratch
    
    model, class_indices = train_model(
        train_dir,
        val_dir,
        use_transfer_learning=use_transfer,
        epochs=args.epochs,
        batch_size=args.batch_size,
        results_dir=results_dir
    )
