"""
Face Mask Detection Training Script
This script trains a CNN model without the TensorFlow overflow bug
"""

import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import cv2
import numpy as np
from sklearn.model_selection import train_test_split

# Fix for TensorFlow 2.16 + Python 3.12 overflow bug
import numpy
numpy.int = numpy.int32
numpy.float = numpy.float64
numpy.bool = numpy.bool_

from keras.models import Sequential
from keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from keras.optimizers import Adam
from keras.callbacks import EarlyStopping, ModelCheckpoint
from keras.utils import to_categorical
import matplotlib.pyplot as plt

print("Loading dataset...")

# Configuration
DATASET_PATH = "dataset/data"
IMG_SIZE = 64  # Smaller for faster training
BATCH_SIZE = 32
EPOCHS = 15

# Load images manually to avoid ImageDataGenerator bug
def load_dataset(dataset_path, img_size):
    images = []
    labels = []
    
    classes = sorted(os.listdir(dataset_path))
    class_to_idx = {cls: idx for idx, cls in enumerate(classes)}
    
    print(f"Classes: {classes}")
    
    for cls in classes:
        cls_path = os.path.join(dataset_path, cls)
        if not os.path.isdir(cls_path):
            continue
        
        print(f"Loading {cls}...", end=" ")
        count = 0
        
        for img_name in os.listdir(cls_path):
            if not img_name.lower().endswith(('.jpg', '.jpeg', '.png')):
                continue
            
            img_path = os.path.join(cls_path, img_name)
            img = cv2.imread(img_path)
            
            if img is None:
                continue
            
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, (img_size, img_size))
            img = img.astype('float32') / 255.0
            
            images.append(img)
            labels.append(class_to_idx[cls])
            count += 1
        
        print(f"{count} images")
    
    return np.array(images), np.array(labels), class_to_idx

# Load data
X, y, class_indices = load_dataset(DATASET_PATH, IMG_SIZE)
print(f"\nTotal images: {len(X)}")
print(f"Image shape: {X[0].shape}")

# Convert labels to categorical
y_cat = to_categorical(y, num_classes=len(class_indices))

# Split data
X_train, X_val, y_train, y_val = train_test_split(
    X, y_cat, test_size=0.2, random_state=42, stratify=y
)

print(f"Training samples: {len(X_train)}")
print(f"Validation samples: {len(X_val)}")

# Build model
print("\nBuilding model...")
model = Sequential([
    Conv2D(32, (3, 3), activation='relu', input_shape=(IMG_SIZE, IMG_SIZE, 3)),
    MaxPooling2D(2, 2),
    
    Conv2D(64, (3, 3), activation='relu'),
    MaxPooling2D(2, 2),
    
    Conv2D(128, (3, 3), activation='relu'),
    MaxPooling2D(2, 2),
    
    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.5),
    Dense(len(class_indices), activation='softmax')
])

model.compile(
    optimizer=Adam(learning_rate=0.001),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# Callbacks
callbacks = [
    EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True, verbose=1),
    ModelCheckpoint('mask_detector_model.h5', monitor='val_accuracy', save_best_only=True, verbose=1)
]

# Train
print("\n🚀 Starting training...\n")
history = model.fit(
    X_train, y_train,
    batch_size=BATCH_SIZE,
    epochs=EPOCHS,
    validation_data=(X_val, y_val),
    callbacks=callbacks,
    verbose=1
)

print("\n✅ Training completed!")

# Evaluate
val_loss, val_acc = model.evaluate(X_val, y_val, verbose=0)
print(f"\n📊 Final Validation Accuracy: {val_acc*100:.2f}%")
print(f"📊 Final Validation Loss: {val_loss:.4f}")

# Plot training history
plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Training', marker='o')
plt.plot(history.history['val_accuracy'], label='Validation', marker='s')
plt.title('Model Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True, alpha=0.3)

plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Training', marker='o')
plt.plot(history.history['val_loss'], label='Validation', marker='s')
plt.title('Model Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('training_history.png', dpi=150)
print("\n✅ Training plot saved as 'training_history.png'")
plt.show()

print("\n✅ Model saved as 'mask_detector_model.h5'")
print("\nYou can now run 'python webcam_detection.py' to test the model!")
