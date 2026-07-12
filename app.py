import streamlit as st
import numpy as np
from PIL import Image
import cv2
import tensorflow as tf
from tensorflow.keras.models import load_model, Model

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Emotion Detector",
    page_icon="😊",
    layout="centered"
)

# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

    .header {
        text-align: center;
        padding: 2rem 0 1rem 0;
    }
    .header h1 { font-size: 2.2rem; font-weight: 700; color: #ffffff; margin-bottom: 0.3rem; }
    .header p  { color: #8b8fa8; font-size: 0.95rem; }

    .emotion-card {
        border-radius: 14px;
        padding: 1.8rem 2rem;
        text-align: center;
        margin-top: 1.5rem;
    }
    .emotion-label {
        font-size: 2.4rem;
        font-weight: 700;
        letter-spacing: 1px;
        margin-bottom: 0.4rem;
    }
    .confidence-text {
        font-size: 1rem;
        color: #a0a8b8;
        font-family: monospace;
    }

    .info-box {
        background: #1a1d2e;
        border: 1px solid #2a2d3e;
        border-radius: 10px;
        padding: 1.2rem 1.5rem;
        margin-top: 1.2rem;
        font-size: 0.88rem;
        color: #8b8fa8;
        line-height: 1.6;
    }
    .info-box b { color: #c0c4d8; }

    footer { visibility: hidden; }
    #MainMenu { visibility: hidden; }
</style>
""", unsafe_allow_html=True)

# ── Emotion config ────────────────────────────────────────────────────────────
EMOTIONS = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']

EMOTION_COLORS = {
    'Happy':    ('#0d2b1a', '#143d25', '#22c55e'),
    'Surprise': ('#1a1a2e', '#252545', '#a78bfa'),
    'Neutral':  ('#1a1d2e', '#252545', '#94a3b8'),
    'Sad':      ('#0d1a2b', '#14253d', '#60a5fa'),
    'Angry':    ('#2b0d0d', '#3d1414', '#ef4444'),
    'Fear':     ('#1a1a0d', '#2b2b14', '#facc15'),
    'Disgust':  ('#1a0d2b', '#2b1445', '#c084fc'),
}

EMOTION_EMOJI = {
    'Happy': '😄', 'Surprise': '😲', 'Neutral': '😐',
    'Sad': '😢', 'Angry': '😠', 'Fear': '😨', 'Disgust': '🤢'
}

# ── Load models ───────────────────────────────────────────────────────────────
@st.cache_resource
def load_models():
    cnn_full = load_model('cnn_full.keras')
    ann_model = load_model('ann_best.keras')
    feature_extractor = Model(
        inputs=cnn_full.inputs,
        outputs=cnn_full.layers[-2].output
    )
    return feature_extractor, ann_model

# ── Face detection ────────────────────────────────────────────────────────────
@st.cache_resource
def load_face_cascade():
    return cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

def preprocess_image(pil_img):
    """Convert PIL image → grayscale → detect face → resize to 48x48"""
    img_array = np.array(pil_img)
    
    # Convert to grayscale
    if len(img_array.shape) == 3:
        gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
    else:
        gray = img_array

    # Try face detection
    face_cascade = load_face_cascade()
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))

    if len(faces) > 0:
        # Use largest detected face
        x, y, w, h = sorted(faces, key=lambda f: f[2] * f[3], reverse=True)[0]
        face_roi = gray[y:y+h, x:x+w]
        face_detected = True
    else:
        # No face detected — use full image
        face_roi = gray
        face_detected = False

    # Resize to 48x48 and normalize
    face_resized = cv2.resize(face_roi, (48, 48))
    face_normalized = face_resized / 255.0
    face_input = face_normalized.reshape(1, 48, 48, 1)

    return face_input, face_detected

def predict_emotion(pil_img, feature_extractor, ann_model):
    face_input, face_detected = preprocess_image(pil_img)
    features = feature_extractor.predict(face_input, verbose=0)
    predictions = ann_model.predict(features, verbose=0)[0]
    emotion_idx = np.argmax(predictions)
    emotion = EMOTIONS[emotion_idx]
    confidence = predictions[emotion_idx] * 100
    all_probs = {EMOTIONS[i]: float(predictions[i]) * 100 for i in range(len(EMOTIONS))}
    return emotion, confidence, all_probs, face_detected

# ── UI ────────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="header">
    <h1>😊 Emotion Detector</h1>
    <p>Upload a face photo — the model will detect the emotion</p>
</div>
""", unsafe_allow_html=True)

# Load models
try:
    feature_extractor, ann_model = load_models()
except Exception as e:
    st.error(f"Failed to load models: {e}")
    st.stop()

# Upload
uploaded_file = st.file_uploader(
    "Upload a face image",
    type=["jpg", "jpeg", "png"],
    label_visibility="collapsed"
)

if uploaded_file:
    pil_img = Image.open(uploaded_file).convert('RGB')

    col1, col2 = st.columns([1, 1])
    with col1:
        st.image(pil_img, caption="Uploaded image", use_column_width=True)

    with col2:
        with st.spinner("Analysing..."):
            try:
                emotion, confidence, all_probs, face_detected = predict_emotion(
                    pil_img, feature_extractor, ann_model
                )

                if not face_detected:
                    st.warning("No face detected — using full image. For best results, upload a clear face photo.")

                bg1, bg2, color = EMOTION_COLORS.get(emotion, ('#1a1d2e', '#252545', '#94a3b8'))
                emoji = EMOTION_EMOJI.get(emotion, '🙂')

                st.markdown(f"""
                <div class="emotion-card" style="background: linear-gradient(135deg, {bg1}, {bg2}); border: 1px solid {color};">
                    <div class="emotion-label" style="color:{color};">{emoji} {emotion.upper()}</div>
                    <div class="confidence-text">Confidence: {confidence:.1f}%</div>
                </div>
                """, unsafe_allow_html=True)

                st.markdown("<br>", unsafe_allow_html=True)

                # All emotion probabilities
                st.markdown("**All emotion scores:**")
                sorted_probs = sorted(all_probs.items(), key=lambda x: x[1], reverse=True)
                for emo, prob in sorted_probs:
                    emoji_s = EMOTION_EMOJI.get(emo, '')
                    st.progress(int(prob), text=f"{emoji_s} {emo}: {prob:.1f}%")

            except Exception as e:
                st.error(f"Prediction error: {e}")

# Info box
st.markdown("""
<div class="info-box">
    <b>How it works</b><br>
    A CNN (trained on FER2013 — 35,000+ face images) extracts facial features.
    An ANN classifier then maps those features to one of 7 emotions:
    Angry, Disgust, Fear, Happy, Sad, Surprise, Neutral.<br><br>
    <b>Tips for best results:</b> Use a clear frontal face photo with good lighting.
    The model works on grayscale 48×48 face regions — same as the FER2013 training data.
</div>
""", unsafe_allow_html=True)

st.markdown("""
<br>
<div style="text-align:center; color:#3a3f58; font-size:0.8rem;">
    Built by <b style="color:#4f6ef7">Mohammad Anas (Ali Anas)</b> · KIET · 2026<br>
    Cascaded CNN → ANN Pipeline · FER2013 Dataset
</div>
""", unsafe_allow_html=True)
