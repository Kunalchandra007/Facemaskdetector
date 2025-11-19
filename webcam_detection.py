"""
Real-time Face Mask Detection using Webcam
Run this after training the model
"""

import cv2
import numpy as np
from tensorflow.keras.models import load_model
import winsound
import os

# Configuration
MODEL_PATH = "mask_detector_model.h5"
IMG_SIZE = 64  # Must match training size

# Check if model exists
if not os.path.exists(MODEL_PATH):
    print(f"❌ Error: Model file '{MODEL_PATH}' not found!")
    print("Please run 'python train_mask_detector.py' first to train the model.")
    exit()

# Load model
print("Loading model...")
model = load_model(MODEL_PATH)
print("✅ Model loaded successfully\n")

# Load face detector
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# Class labels (alphabetically sorted as in training)
class_labels = ['with_mask', 'without_mask']

print("🎥 Starting webcam...")
print("Press 'q' to quit\n")

# Start webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("❌ Error: Could not open webcam")
    exit()

frame_count = 0

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            print("❌ Error: Could not read frame")
            break
        
        frame_count += 1
        
        # Convert to grayscale for face detection
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Detect faces
        faces = face_cascade.detectMultiScale(
            gray, 
            scaleFactor=1.1, 
            minNeighbors=5, 
            minSize=(60, 60)
        )
        
        # Process each detected face
        for (x, y, w, h) in faces:
            # Extract face region
            face_roi = frame[y:y+h, x:x+w]
            
            # Preprocess for model
            face_resized = cv2.resize(face_roi, (IMG_SIZE, IMG_SIZE))
            face_rgb = cv2.cvtColor(face_resized, cv2.COLOR_BGR2RGB)
            face_normalized = face_rgb.astype('float32') / 255.0
            face_input = np.expand_dims(face_normalized, axis=0)
            
            # Predict
            prediction = model.predict(face_input, verbose=0)
            label_idx = np.argmax(prediction[0])
            confidence = prediction[0][label_idx] * 100
            label = class_labels[label_idx]
            
            # Set color and text based on prediction
            if label == 'with_mask':
                color = (0, 255, 0)  # Green
                text = f"Mask: {confidence:.1f}%"
            else:
                color = (0, 0, 255)  # Red
                text = f"No Mask: {confidence:.1f}%"
                
                # Sound alert every 30 frames (avoid continuous beeping)
                if frame_count % 30 == 0:
                    try:
                        winsound.Beep(1000, 200)
                    except:
                        pass
            
            # Draw rectangle around face
            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 3)
            
            # Draw label background
            label_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)[0]
            cv2.rectangle(frame, (x, y-35), (x+label_size[0], y), color, -1)
            
            # Draw label text
            cv2.putText(frame, text, (x, y-10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Display instructions
        cv2.putText(frame, "Press 'q' to quit", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Show frame
        cv2.imshow("Face Mask Detection - Real-time", frame)
        
        # Exit on 'q' key
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

except KeyboardInterrupt:
    print("\n\n⚠️ Interrupted by user")

finally:
    # Cleanup
    cap.release()
    cv2.destroyAllWindows()
    print("\n✅ Webcam closed")
