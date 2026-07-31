# Task 4: Hand Gesture Recognition using PyTorch CNN

## Overview
This project implements a **Convolutional Neural Network (CNN)** in PyTorch to classify hand gestures (Fist, Palm, Thumbs Up). The model can train on synthetic or real hand gesture images and perform real-time gesture classification using a webcam.

---

## Dataset & Synthesizer
Since the dataset is not supplied in the initial repository, a **synthetic dataset generator** is built directly into the script. If the `Train` and `Test` directories are missing, the script automatically generates distinct hand gesture outlines:
1. **Fist**: Represented by a solid filled circle.
2. **Palm**: Represented by a central circle with five radiating lines (fingers).
3. **Thumbs Up**: Represented by a circular base with a vertical block (upward thumb).

*Translations, minor rotations, and random Gaussian noise are applied to mimic real camera variations.*
- **Training Set**: 50 images per class (150 total).
- **Validation Set**: 15 images per class (45 total).

---

## CNN Architecture
The classifier is built as a lightweight, custom PyTorch CNN:
1. **Conv Layer 1**: $3 \to 16$ filters ($3 \times 3$ kernel, ReLU activation, $2 \times 2$ MaxPool).
2. **Conv Layer 2**: $16 \to 32$ filters ($3 \times 3$ kernel, ReLU activation, $2 \times 2$ MaxPool).
3. **Fully Connected Layer 1**: $32 \times 16 \times 16 \to 64$ hidden units, ReLU, and Dropout ($0.5$).
4. **Fully Connected Layer 2**: $64 \to 3$ outputs (fist, palm, thumbs_up).

---

## Training Performance
The model trains for 10 epochs on the synthetic dataset:
- **Final Train Loss**: `0.0158`
- **Final Train Accuracy**: `99.3%`
- **Final Validation Accuracy**: `97.8%`

The training history curves are saved as `training_performance.png`:

![Training Performance Curves](training_performance.png)

### Verification Test
At the end of the training script, a self-test is executed on a random test image:
- **Test Image**: `Task 4/Test/fist/fist_0.png` (True: fist)
- **Predicted**: `fist`

---

## How to Run

### Dependencies
Ensure you have the required dependencies:
```bash
pip install numpy opencv-python torch pillow
```

### 1. Training & Self-Test
To train the CNN model and verify it:
```bash
python task4.py
```
This will:
- Synthesize the dataset (if missing).
- Train the PyTorch CNN.
- Save the model weights to `gesture_model.pth`.
- Run a self-test validation prediction.

### 2. Live Webcam Classification Demo
To start the live video classification loop using your webcam:
```bash
python task4.py --webcam
```
*Note: Press the `q` key on your keyboard while focusing on the video capture window to exit the webcam session.*
