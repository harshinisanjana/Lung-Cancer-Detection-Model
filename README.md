# 🩺 Lung Cancer Detection Model  

## 📘 Abstract  

This project presents a **deep learning–based medical imaging system** for automated lung cancer detection and classification from **CT scan images**. The system leverages **transfer learning with ResNet50**, a state-of-the-art convolutional neural network pre-trained on ImageNet, to classify lung tissue into four categories:  
- **Adenocarcinoma**  
- **Large Cell Carcinoma**  
- **Squamous Cell Carcinoma**  
- **Normal (non-cancerous)**  

The model follows a **two-phase training approach** — initially training the classification head while freezing the base network, then fine-tuning the final layers for medical imaging adaptation.  

A **Streamlit-based web dashboard** provides:  
- Real-time predictions  
- Evaluation metrics  
- Training history visualization  
- An educational assistant to explain lung cancer types  

This system aims to assist healthcare professionals in early detection and classification of lung cancer subtypes, **reducing diagnosis time and improving patient outcomes**.  

---

## 🧠 Description  

The **Lung Cancer Detection Model** is an end-to-end ML application automating CT scan analysis to detect and classify lung cancer types. It addresses the critical need for accurate and timely diagnosis — a key factor in improving survival rates.  

### 🏗️ Technical Architecture  
- Built with **TensorFlow / Keras**  
- Backbone: **ResNet50** (Residual Network, 50 layers)  
- Learns complex hierarchical features from CT scan images  

### 🩻 Dataset & Classification  
Trained on a curated dataset of four categories:  
- **Adenocarcinoma** – Non-small cell cancer in gland-like cells  
- **Squamous Cell Carcinoma** – Flat cell–based NSCLC near airways  
- **Large Cell Carcinoma** – Less common NSCLC with large undifferentiated cells  
- **Normal** – Healthy lung tissue  

---

## ⚙️ Training Methodology  

1. **Phase 1 – Head Training**  
   - Freeze ResNet50 base  
   - Train custom Dense classification head  

2. **Phase 2 – Fine-Tuning**  
   - Unfreeze final 10–30 layers  
   - Train at lower learning rate for medical domain adaptation  

---

## 🧩 Data Augmentation  
Enhances robustness and generalization through:  
- Rotation (±20–30°)  
- Shifts, zoom, shear  
- Brightness adjustments  
- Horizontal flipping  

### 🧮 Class Imbalance Handling  
- Balanced **class weights** to ensure minority class representation  

---

## 🌐 Web Application  

Built using **Streamlit (`app.py`)** with three key sections:  
1. **Predict** – Upload images for real-time predictions  
2. **Evaluation** – View metrics, confusion matrix, and per-class accuracy  
3. **Assistant** – Chatbot explaining lung cancer types, symptoms, and risk factors  

---

## 📊 Model Evaluation  

Includes detailed metrics and visualizations:  
- Overall and per-class accuracy  
- Confusion matrix  
- Classification report (precision, recall, F1-score)  
- Training/validation accuracy & loss curves  

---

## 💡 Features  

### 🧬 Core ML Features  
- Transfer Learning with **ResNet50**  
- Two-Phase Training (head + fine-tune)  
- Advanced Data Augmentation  
- Class Weight Balancing  
- Model Checkpointing & versioning (`best_model.h5`)  

### 🖥️ Application Features  
- Real-time image prediction interface  
- Confidence scores & probability bars  
- Evaluation dashboard with interactive charts  
- Training history visualization (Phase-wise)  
- Educational chatbot assistant  

### ⚙️ Technical Features  
- Robust error handling  
- Streamlit caching for performance  
- Organized dataset structure (train/val/test)  
- Configurable hyperparameters  
- Modular, extensible architecture  

### 📂 Dataset Features  
- Structured directory organization  
- Automated loading via `ImageDataGenerator`  
- Preprocessing compatible with ResNet50  

### 🎨 User Experience  
- Clean medical-themed dashboard  
- Image preview & progress indicators  
- Accessible layout with expandable sections  

---

## 🧰 Technical Stack  

| Category | Technologies |
|-----------|---------------|
| **Deep Learning** | TensorFlow 2.x, Keras |
| **Base Model** | ResNet50 (ImageNet pre-trained) |
| **Web Framework** | Streamlit |
| **Data Processing** | NumPy, Pandas, scikit-learn |
| **Visualization** | Matplotlib, Seaborn |
| **Image Processing** | Keras Preprocessing, PIL |
| **Development** | Python 3.10 / 3.11, Jupyter Notebook |



> ⚠️ *Disclaimer:*  
> This project is intended **for research and educational purposes only** and should **not replace professional medical diagnosis** or consultation.  
