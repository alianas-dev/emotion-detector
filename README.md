# 😊 Facial Emotion Detection — Cascaded CNN → ANN Pipeline

Model files hosted on Hugging Face Spaces due to GitHub file size limits.

A deep learning web app that detects human emotions from face images using a two-stage cascaded architecture.

![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange?logo=tensorflow)
![Streamlit](https://img.shields.io/badge/Streamlit-deployed-red?logo=streamlit)

🚀 **[Live Demo →](PUT_YOUR_HUGGINGFACE_LINK_HERE)**

---

## 🧠 Architecture — Why Cascaded CNN → ANN?

Most emotion detectors use a single CNN end-to-end. This project deliberately separates the pipeline into two independent stages:

| Stage | Model | Job |
|---|---|---|
| Stage 1 | CNN | Extract visual features from 48×48 face image |
| Stage 2 | ANN | Classify extracted features into 7 emotions |

**Why?** The CNN specialises purely in feature extraction (edges, textures, facial geometry). The ANN specialises purely in classification. Each stage is trained and evaluated independently — making the pipeline modular, interpretable, and easier to debug.

---

## 🎭 Emotions Detected

`Angry` · `Disgust` · `Fear` · `Happy` · `Sad` · `Surprise` · `Neutral`

---

## 📊 Dataset — FER2013

- **Source:** Kaggle — [FER2013](https://www.kaggle.com/datasets/msambare/fer2013)
- **Size:** 35,887 grayscale face images (48×48 pixels)
- **Split:** Training (28,709) · Test (3,589)
- **Labels:** 7 emotion categories

---

## 🔄 Pipeline

```
Input Image (48×48 grayscale)
        ↓
   CNN (Feature Extractor)
   - 4 Conv blocks (32→64→128→256 filters)
   - BatchNorm + MaxPooling + Dropout
   - Trained on full FER2013 training set
        ↓
   Flatten → 1D Feature Vector (4608 values)
        ↓
   ANN (Classifier)
   - Dense layers with BatchNorm + Dropout
   - L2 regularization
   - Output: softmax over 7 emotions
        ↓
   Predicted Emotion + Confidence Score
```

---

## 🚀 Run Locally

```bash
git clone https://github.com/alianas-dev/emotion-detector
cd emotion-detector
pip install -r requirements.txt
streamlit run app.py
```

Make sure `cnn_full.keras` and `ann_best.keras` are in the same folder as `app.py`.

---

## 📁 Project Structure

```
emotion-detector/
├── app.py                  # Streamlit frontend + inference
├── main.ipynb              # Full training notebook
├── requirements.txt
├── cnn_best.keras          # CNN trained on 90% split (evaluation)
├── cnn_full.keras          # CNN trained on full dataset (feature extraction)
├── ann_best.keras          # ANN classifier
└── README.md
```

---

## ⚠️ Limitations

- FER2013 is a challenging dataset — even state-of-the-art models achieve ~72% accuracy
- Works best on clear, frontal face images with good lighting
- `Disgust` class is heavily underrepresented in FER2013 (~1%) — lowest accuracy
- Not suitable for real-time video without optimisation

---

## 👤 Author

**Mohammad Anas (Ali Anas)**  
BS Artificial Intelligence — KIET, Karachi  
[LinkedIn](https://www.linkedin.com/in/mohammad-anas-501595335) · [GitHub](https://github.com/alianas-dev)
