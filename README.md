# 🐱🐶 Image Classifier - Cats vs Dogs

A CNN-based binary image classifier built from scratch using TensorFlow and Keras.

## 📊 Results
- **Test Accuracy:** 78.74%
- **Training Epochs:** 10
- **Dataset:** 10,032 images (cats + dogs)

## 🏗️ Model Architecture
- 3 × Conv2D + MaxPooling blocks
- Flatten → Dense(512) → Dropout(0.5)
- Output: Sigmoid (binary classification)

## 🛠️ Tech Stack
- Python | TensorFlow | Keras | OpenCV | NumPy | Matplotlib

## 📁 Dataset
- Source: Kaggle (tongpython/cat-and-dog)
- Train: 8,007 images | Test: 2,025 images

## 🚀 How to Run
```bash
python cats_dogs_cnn.py
```