[readme_hybrid_cnn_lbp_efficientnet.md](https://github.com/user-attachments/files/27840767/readme_hybrid_cnn_lbp_efficientnet.md)
# Hybrid CNN + LBP Fruit Classification

## Overview

Project ini merupakan sistem klasifikasi buah menggunakan:

- EfficientNetB0
- Hybrid CNN Architecture
- Local Binary Pattern (LBP)
- Transfer Learning
- GradCAM Explainable AI

Model menggunakan kombinasi:

1. RGB Image Feature Extraction
2. Texture Feature Extraction (LBP)
3. Hybrid Deep Learning Architecture

Tujuan utama dari project ini adalah meningkatkan performa klasifikasi buah dengan memanfaatkan:

- bentuk objek
- warna objek
- tekstur permukaan buah

---

# Features

## Deep Learning
- EfficientNetB0
- Transfer Learning
- Fine Tuning
- Batch Normalization
- Dropout Regularization

## Texture Analysis
- Local Binary Pattern (LBP)
- Texture-aware classification
- Hybrid RGB + Texture pipeline

## Explainable AI
- GradCAM visualization
- Heatmap activation
- Model attention analysis

## Evaluation
- Classification Report
- Confusion Matrix
- Accuracy & Loss Visualization

---

# Dataset Structure

Dataset harus memiliki struktur seperti berikut:

```text
data gambar/
│
├── train/
│   ├── apel/
│   ├── jeruk/
│   ├── mangga/
│   └── ...
│
├── validation/
│   ├── apel/
│   ├── jeruk/
│   ├── mangga/
│   └── ...
│
└── test/
    ├── apel/
    ├── jeruk/
    ├── mangga/
    └── ...
```

---

# Requirements

## Python

Recommended:

```text
Python 3.10 / 3.11
```

---

# Installation

## Install Dependencies

```bash
pip install tensorflow scikit-image opencv-python matplotlib seaborn pandas numpy scikit-learn
```

---

# Project Structure

```text
project/
│
├── data gambar/
│
├── main_hybrid.py
├── gradcam.py
├── MyHybridModel.keras
│
└── README.md
```

---

# Hybrid Architecture

## RGB Branch

Menggunakan EfficientNetB0 untuk mempelajari:

- bentuk buah
- warna buah
- pola visual
- object representation

## LBP Branch

Menggunakan Local Binary Pattern untuk mempelajari:

- tekstur kulit buah
- pola permukaan
- detail lokal
- texture representation

## Hybrid Fusion

Feature dari RGB branch dan LBP branch digabungkan menggunakan:

```text
Concatenate Layer
```

Kemudian diklasifikasikan menggunakan fully connected layer.

---

# Workflow

```text
Input Image
     ↓
RGB Image + LBP Texture
     ↓
EfficientNetB0 RGB Branch
EfficientNetB0 LBP Branch
     ↓
Feature Concatenation
     ↓
Dense Layers
     ↓
Softmax Classification
```

---

# Running Training

## Run Main Training

```bash
python main_hybrid.py
```

Training akan:

- membaca dataset
- melakukan preprocessing
- mengekstrak texture menggunakan LBP
- training hybrid CNN
- fine tuning EfficientNet
- menyimpan model terbaik

Output model:

```text
MyHybridModel.keras
```

---

# GradCAM Visualization

## Run GradCAM

```bash
python gradcam.py
```

GradCAM digunakan untuk:

- melihat fokus model
- visualisasi attention area
- explainable AI

Output:

- original image
- activation heatmap
- prediction confidence

---

# Training Strategy

## Stage 1

Feature Extraction:

```text
EfficientNet Frozen
```

## Stage 2

Fine Tuning:

```text
Unfreeze last layers
```

---

# Hyperparameters

```python
IMG_SIZE = 224
BATCH_SIZE = 16
EPOCHS = 30
LEARNING_RATE = 1e-4
```

Fine tuning:

```python
LEARNING_RATE = 1e-5
```

---

# Evaluation Metrics

Model dievaluasi menggunakan:

- Accuracy
- Loss
- Precision
- Recall
- F1-Score
- Confusion Matrix

---

# GradCAM Example

GradCAM menunjukkan area yang paling diperhatikan model saat melakukan klasifikasi.

Contoh:

- tekstur kulit buah
- area warna dominan
- pola permukaan
- kontur objek

---

# Advantages

## CNN Only

Biasanya fokus pada:

- warna
- bentuk
- edge

## CNN + LBP Hybrid

Mampu mempelajari:

- warna
- bentuk
- tekstur
- detail lokal

Sehingga lebih cocok untuk:

- klasifikasi buah
- klasifikasi daun
- penyakit tanaman
- texture-sensitive dataset

---

# Future Improvements

Project dapat dikembangkan menjadi:

- EfficientNetB3
- ConvNeXt
- Vision Transformer
- Attention Mechanism
- CBAM Attention
- Ensemble Learning
- ONNX Deployment
- TensorFlow Lite Mobile App
- Real-time Webcam Classification

---

# Explainable AI

Project ini menggunakan:

```text
GradCAM
```

untuk meningkatkan interpretabilitas model deep learning.

---

# Research Contribution

Kontribusi utama project:

1. Hybrid CNN + Texture Architecture
2. Transfer Learning EfficientNet
3. Local Binary Pattern Integration
4. Explainable AI Visualization
5. Fruit Texture Classification

---

# Author

Fauzan Atha

AI Developer | Deep Learning | Business Intelligence

