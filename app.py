import json
import cv2
import joblib
import numpy as np
import streamlit as st
import tensorflow as tf
from huggingface_hub import hf_hub_download
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.applications.efficientnet import preprocess_input
from skimage.feature import hog, local_binary_pattern


st.set_page_config(page_title="Skin Disease AI (ML + DL)", layout="wide")
st.title("Skin Disease Classification System (ML + DL)")
st.write("Upload a skin image to compare predictions from our **Machine Learning Model** and **Deep Learning EfficientNetB0 Model**.")

@st.cache_resource
def load_assets():
    # 1. Load separate ML model and LabelEncoder
    # 1. Load separate ML model and LabelEncoder from Hugging Face
    ml_path = hf_hub_download(repo_id="Dolphin-Bubu02/skin-disease-model", filename="best_skin_ml_model.pkl")
    le_path = hf_hub_download(repo_id="Dolphin-Bubu02/skin-disease-model", filename="label_encoder.pkl")
    ml_loaded = joblib.load(ml_path)
    le = joblib.load(le_path)

    # Handle both dictionary bundle or direct model file
    if isinstance(ml_loaded, dict):
        ml_model = ml_loaded["model"]
        scaler = ml_loaded.get("scaler", None)
    else:
        ml_model = ml_loaded
        scaler = None

    ml_extractor = EfficientNetB0(weights="imagenet", include_top=False, pooling="avg", input_shape=(224, 224, 3))

    # 2. Load separate DL model and class_names.json
    dl_path = hf_hub_download(repo_id="Dolphin-Bubu02/skin-disease-model", filename="Skin_Disease_EfficientNetB0.keras")
    dl_model = tf.keras.models.load_model(dl_path)
    with open("class_names.json", "r") as f:
        dl_classes = json.load(f)

    return ml_model, scaler, le, ml_extractor, dl_model, dl_classes
ml_model, scaler, le, ml_extractor, dl_model, dl_classes = load_assets()

uploaded_file = st.file_uploader("Choose a skin lesion image (JPG/PNG)...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    bgr_224 = cv2.resize(bgr, (224, 224))
    rgb_224 = cv2.cvtColor(bgr_224, cv2.COLOR_BGR2RGB)

    # CLAHE enhancement for ML feature extraction
    lab = cv2.cvtColor(bgr_224, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced_rgb = cv2.cvtColor(cv2.cvtColor(cv2.merge((clahe.apply(l), a, b)), cv2.COLOR_LAB2BGR), cv2.COLOR_BGR2RGB)

    col1, col2 = st.columns(2)
    with col1:
        st.image(rgb_224, caption="Uploaded Image (224x224)", use_container_width=True)
    with col2:
        st.image(enhanced_rgb, caption="CLAHE Preprocessed Image", use_container_width=True)

    # --- ML Model Prediction (1870 features: Color Hist + HOG + LBP) ---
    img_128 = cv2.resize(enhanced_rgb, (128, 128))
    ml_feat_list = []

    # 1. Color Histogram (96 features)
    for channel in range(3):
        hist = cv2.calcHist([img_128], [channel], None, [32], [0, 256])
        hist = cv2.normalize(hist, hist).flatten()
        ml_feat_list.extend(hist)

    # 2. HOG Features (1764 features)
    gray = cv2.cvtColor(img_128, cv2.COLOR_RGB2GRAY)
    hog_features = hog(
        gray,
        orientations=9,
        pixels_per_cell=(16, 16),
        cells_per_block=(2, 2),
        block_norm='L2-Hys'
    )
    ml_feat_list.extend(hog_features)

    # 3. LBP Texture Features (10 features)
    lbp = local_binary_pattern(gray, P=8, R=1, method='uniform')
    lbp_hist, _ = np.histogram(lbp.ravel(), bins=np.arange(0, 11), range=(0, 10))
    lbp_hist = lbp_hist.astype(float)
    lbp_hist /= (lbp_hist.sum() + 1e-7)
    ml_feat_list.extend(lbp_hist)

    ml_features = np.array(ml_feat_list, dtype=np.float32).reshape(1, -1)
    if scaler is not None:
        ml_features = scaler.transform(ml_features)
    ml_pred_idx = ml_model.predict(ml_features)[0]
    ml_disease = le.inverse_transform([ml_pred_idx])[0]
    # --- DL Model Prediction ---
    dl_input = preprocess_input(rgb_224.astype(np.float32))
    dl_probs = dl_model.predict(np.expand_dims(dl_input, axis=0), verbose=0)[0]
    dl_pred_idx = int(np.argmax(dl_probs))
    dl_disease = dl_classes[dl_pred_idx] if isinstance(dl_classes, list) else dl_classes[str(dl_pred_idx)]
    dl_conf = dl_probs[dl_pred_idx] * 100

    st.divider()
    res1, res2 = st.columns(2)
    with res1:
        st.subheader("Machine Learning Model")
        st.info(f"**Prediction:** {ml_disease}")
    with res2:
        st.subheader("Deep Learning Model (EfficientNetB0)")
        st.success(f"**Prediction:** {dl_disease} ({dl_conf:.1f}% confidence)")
