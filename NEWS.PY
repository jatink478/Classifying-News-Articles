import streamlit as st
import numpy as np
import pickle
import re
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

# ==========================================
# 1. SETUP & CONFIGURATION
# ==========================================
MODEL_PATH = "model_artifacts/news_lstm_model.h5"
TOKENIZER_PATH = "model_artifacts/tokenizer.pkl"
ENCODER_PATH = "model_artifacts/label_encoder.pkl"
MAX_SEQ_LEN = 100  # Must match the training length

# ==========================================
# 2. LOAD ARTIFACTS (Cached for speed)
# ==========================================
@st.cache_resource
def load_artifacts():
    print("Loading model and artifacts...")
    model = load_model(MODEL_PATH)
    
    with open(TOKENIZER_PATH, 'rb') as f:
        tokenizer = pickle.load(f)
        
    with open(ENCODER_PATH, 'rb') as f:
        encoder = pickle.load(f)
        
    return model, tokenizer, encoder

model, tokenizer, encoder = load_artifacts()

# ==========================================
# 3. PREPROCESSING FUNCTION
# ==========================================
def robust_preprocess(text):
    text = str(text).lower()
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    text = re.sub(r'\@\w+|\#', '', text)
    text = re.sub(r'[^a-zA-Z0-9\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

# ==========================================
# 4. STREAMLIT UI
# ==========================================
st.title("📰 News Classifier AI")
st.write("Enter a news headline below to classify its category.")

# Input Area
user_input = st.text_area("News Headline / Description", height=100)

if st.button("Classify Article"):
    if user_input.strip() == "":
        st.warning("Please enter some text first.")
    else:
        # 1. Preprocess
        clean_text = robust_preprocess(user_input)
        
        # 2. Tokenize & Pad
        seq = tokenizer.texts_to_sequences([clean_text])
        padded = pad_sequences(seq, maxlen=MAX_SEQ_LEN, padding='post', truncating='post')
        
        # 3. Predict
        pred_probs = model.predict(padded)
        pred_label_index = np.argmax(pred_probs)
        pred_label_name = encoder.inverse_transform([pred_label_index])[0]
        confidence = np.max(pred_probs) * 100
        
        # 4. Display Results
        st.success(f"**Category:** {pred_label_name.upper()}")
        st.info(f"**Confidence:** {confidence:.2f}%")
        
        # Show probability distribution chart
        st.write("---")
        st.write("Confidence Breakdown:")
        probs_dict = {encoder.inverse_transform([i])[0]: float(pred_probs[0][i]) for i in range(len(pred_probs[0]))}
        st.bar_chart(probs_dict)