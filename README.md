# 😷 Face Mask Detection - Real-Time Alert System

A real-time face mask detection system using deep learning that monitors mask compliance through your webcam. Built with Python, OpenCV, and TensorFlow/Keras.

![Training Results](training_history.png)

## ✨ Features

- 🎥 Real-time face detection and classification
- 🧠 CNN-based deep learning model (96.82% validation accuracy)
- 🟢 Green bounding box for faces with masks
- 🔴 Red bounding box + audio alert for faces without masks
- � Trainitng visualization and metrics
- 🚀 Easy to train with custom datasets

## 🛠️ Tech Stack

- Python 3.12
- TensorFlow / Keras
- OpenCV
- NumPy
- Matplotlib

## 📁 Project Structure

```
face-mask-detector/
├── dataset/
│   ├── with_mask/          # Training images with masks
│   └── without_mask/       # Training images without masks
├── train_mask_detector.py  # Model training script
├── webcam_detection.py     # Real-time detection script
├── mask_detector_model.h5  # Trained model (generated after training)
├── training_history.png    # Training metrics visualization
└── README.md
```

## 🚀 Quick Start

### 1. Installation

```bash
# Clone the repository
git clone https://github.com/Kunalchandra007/Facemaskdetector.git
cd Facemaskdetector

# Install dependencies
pip install tensorflow opencv-python numpy matplotlib
```

### 2. Train the Model (Optional)

If you want to retrain with your own dataset:

```bash
python train_mask_detector.py
```

The script will:
- Load images from `dataset/with_mask` and `dataset/without_mask`
- Train a CNN model with data augmentation
- Save the best model as `mask_detector_model.h5`
- Generate `training_history.png` with accuracy/loss plots

### 3. Run Real-Time Detection

```bash
python webcam_detection.py
```

- Point your webcam at faces
- Green box = mask detected ✅
- Red box = no mask detected ❌ (with beep alert)
- Press 'q' to quit

## 🧠 Model Architecture

```
Input: 64x64x3 RGB images
├── Conv2D (32 filters) + BatchNorm + MaxPool + Dropout
├── Conv2D (64 filters) + BatchNorm + MaxPool + Dropout
├── Conv2D (128 filters) + BatchNorm + MaxPool + Dropout
├── Flatten
├── Dense (128 units) + Dropout
└── Dense (2 units, softmax) → [with_mask, without_mask]
```

**Training Results:**
- Validation Accuracy: 96.82%
- Validation Loss: 0.0953
- Early stopping at epoch 14 (best: epoch 9)

## 📊 Dataset

The model is trained on images organized in two folders:
- `dataset/with_mask/` - Images of people wearing masks
- `dataset/without_mask/` - Images of people without masks

You can add your own images to these folders and retrain the model.

## 🎯 Use Cases

- 🏢 Office and workplace monitoring
- 🚌 Public transport compliance
- 🏥 Hospital and clinic safety
- 🏫 School and university entrances
- 🏪 Retail store monitoring

## ⚙️ Configuration

Edit these variables in the scripts if needed:

**train_mask_detector.py:**
```python
IMG_SIZE = 64          # Image size for training
BATCH_SIZE = 32        # Batch size
EPOCHS = 50            # Maximum epochs
```

**webcam_detection.py:**
```python
MODEL_PATH = "mask_detector_model.h5"  # Path to trained model
IMG_SIZE = 64                          # Must match training size
```

## 🐛 Troubleshooting

**Webcam not opening:**
- Check if another application is using the webcam
- Try changing `cv2.VideoCapture(0)` to `cv2.VideoCapture(1)` in webcam_detection.py

**Model not found error:**
- Run `python train_mask_detector.py` first to generate the model

**Import errors:**
- Upgrade ml_dtypes: `pip install --upgrade --user ml_dtypes`
- Reinstall TensorFlow: `pip install --upgrade tensorflow`

## 📝 License

MIT License - feel free to use this project for learning or commercial purposes.

## 🤝 Contributing

Contributions are welcome! Feel free to:
- Add more training data
- Improve model architecture
- Add new features (distance detection, multiple face tracking, etc.)
- Fix bugs

## 👨‍💻 Author

Built with ❤️ for public safety and health monitoring.
