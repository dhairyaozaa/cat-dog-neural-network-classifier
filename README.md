# 🐱🐶 Cat vs Dog Neural Network Classifier

![License](https://img.shields.io/badge/license-MIT-blue.svg)
![TensorFlow.js](https://img.shields.io/badge/TensorFlow.js-4.11.0-orange)
![Chart.js](https://img.shields.io/badge/Chart.js-4.4.0-green)
![GPU Accelerated](https://img.shields.io/badge/GPU-WebGL-8A2BE2)

An interactive, educational web application that trains a convolutional neural network (CNN) directly in the browser to classify images of cats and dogs. Built with **TensorFlow.js**, **Chart.js**, and vanilla JavaScript, this tool visualizes the inner workings of a neural network in real time.

**Created by [Dhairya Oza](https://github.com/dhairyaoza)**  

![Demo Screenshot]
(image-6.png)
(image-3.png)
(image-4.png)
(image-5.png)
(image-7.png)


---

## ✨ Features

- **In-Browser GPU Training** – Uses WebGL acceleration for fast training directly in the browser.
- **Real‑Time Metrics** – Live loss/accuracy curves, confusion matrix, precision/recall/F1 scores.
- **Live Layer Activation Visualization** – Watch neurons fire as the model makes a prediction. Node size scales with activation strength, and tooltips show exact activation percentages.
- **Educational Notes Panel** – Expandable explanations of each training step (CNN layers, shuffling, backpropagation).
- **Prediction Logging** – Every prediction is saved with thumbnail, confidence, dataset size, and user feedback (✓ Correct / ✗ Incorrect).
- **Dataset Size Impact Analyzer** – Automatically trains models on increasing subsets (20%–100%) to demonstrate how more data improves accuracy.
- **Responsive Dark UI** – Glassmorphism design with smooth animations and collapsible sections.

---

## 🚀 Live Demo

Try it out: [https://dhairyaoza.github.io/cat-dog-classifier](https://dhairyaoza.github.io/cat-dog-classifier) *(update with your link)*

---

## 🧠 How It Works

### Model Architecture
**Optimizer:** Adam (lr=0.001)  
**Loss:** Categorical Crossentropy

### Training Process
1. Images are resized to 128×128 and normalized to [0,1].
2. Data is shuffled and split 80/20 (train/validation).
3. The model trains for 15 epochs (adjustable).
4. Validation metrics are computed after training.

### Prediction Pipeline
1. Test image is preprocessed identically.
2. Forward pass through the network.
3. Softmax outputs probabilities for cat and dog.
4. Hidden layer activations are extracted and visualized with connections and node scaling.

---

## 📊 Charts & Analytics

| Chart | Description |
|-------|-------------|
| **Loss Curve** | Training & validation loss over epochs. |
| **Accuracy Curve** | Training & validation accuracy (%). |
| **Confusion Matrix** | True vs. predicted labels on validation set. |
| **Dataset Impact** | Validation accuracy vs. number of training samples. |

---

## 📋 Prediction Logs

Every prediction is logged with:
- Thumbnail of test image
- Predicted class and confidence
- Timestamp
- Dataset size used for training
- User feedback (Correct / Incorrect)

Logs persist during the session and can be cleared.

---

## 🔧 Installation & Local Usage

1. Clone the repository:
   ```bash
   git clone https://github.com/dhairyaoza/cat-dog-neural-network-classifier.git
   cd cat-dog-neural-network-classifier