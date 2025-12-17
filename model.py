import os

# --- 0. SUPPRESS TENSORFLOW LOGS & WARNINGS ---
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'       # Suppress TF info/warnings
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'     # Suppress oneDNN custom op warnings

import re
import json
import pickle
import numpy as np
import pandas as pd
import requests  # For downloading GloVe
import zipfile   # For extracting GloVe
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter

# Scikit-learn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.utils.class_weight import compute_class_weight

# TensorFlow / Keras
import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Embedding, LSTM, Dense, Dropout, Bidirectional, 
    SpatialDropout1D, GlobalMaxPooling1D
)
from tensorflow.keras.callbacks import EarlyStopping

# Suppress other warnings
import warnings
warnings.filterwarnings("ignore")

# ==========================================
# 1. CONFIGURATION
# ==========================================
DATA_FILE = "News_Category.csv"  
OUTPUT_DIR = "model_artifacts"

# We define the directory and specific file we need
GLOVE_DIR = "glove_data"
GLOVE_FILENAME = "glove.6B.100d.txt"
GLOVE_PATH = os.path.join(GLOVE_DIR, GLOVE_FILENAME)

# NLP Hyperparameters
MAX_VOCAB = 30000        # Vocabulary size
MAX_SEQ_LEN = 100        # Length for headline + description
EMBEDDING_DIM = 100      # Matches GloVe dimensions
LSTM_UNITS = 128
BATCH_SIZE = 64
EPOCHS = 10

if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

# ==========================================
# 1.5 AUTO-FIX: DOWNLOAD GLOVE IF MISSING
# ==========================================
def ensure_glove_exists():
    if not os.path.exists(GLOVE_DIR):
        os.makedirs(GLOVE_DIR)

    if not os.path.exists(GLOVE_PATH):
        print(f"\n[Auto-Fix] GloVe embeddings not found at {GLOVE_PATH}")
        print("[Auto-Fix] Downloading glove.6B.zip (822MB)... this may take a few minutes.")
        
        # URL for the standard 6B GloVe vectors
        url = "http://nlp.stanford.edu/data/glove.6B.zip"
        zip_path = os.path.join(GLOVE_DIR, "glove.6B.zip")
        
        try:
            # Stream download to avoid memory issues
            with requests.get(url, stream=True) as r:
                r.raise_for_status()
                with open(zip_path, 'wb') as f:
                    for chunk in r.iter_content(chunk_size=8192): 
                        f.write(chunk)
            print("[Auto-Fix] Download complete. Unzipping...")
            
            with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                zip_ref.extractall(GLOVE_DIR)
            
            print(f"[Auto-Fix] Successfully extracted GloVe to {GLOVE_DIR}\n")
            
            # Optional: Clean up zip file to save space
            # os.remove(zip_path) 
            
        except Exception as e:
            print(f"[Auto-Fix] Error downloading GloVe: {e}")
            print("[Auto-Fix] Continuing without pre-trained embeddings (Accuracy will be lower).")
    else:
        print(f"\n[Check] GloVe embeddings found at {GLOVE_PATH}")

# Run the check/download immediately
ensure_glove_exists()

# ==========================================
# 2. DATA LOADING & PREPARATION
# ==========================================
print(f"Loading data from {DATA_FILE}...")
try:
    df = pd.read_csv(DATA_FILE)
except FileNotFoundError:
    print(f"Error: {DATA_FILE} not found. Please ensure the dataset exists in this folder.")
    exit()

# 2.1 Combine Text Fields for Richer Context
df['text_combined'] = (df['headline'].fillna('') + " " + df['short_description'].fillna('')).astype(str)

# 2.2 Define Category Mapping
def map_category(cat: str):
    cat_up = str(cat).upper()
    if any(x in cat_up for x in ['POLIT', 'WORLDPOST', 'WORLD']):
        return 'politics'
    if 'SPORT' in cat_up:
        return 'sports'
    if any(x in cat_up for x in ['TECH', 'SCIENCE', 'GADGET']):
        return 'tech'
    if any(x in cat_up for x in ['BUSINESS', 'FINANCE', 'MONEY']):
        return 'business'
    if any(x in cat_up for x in ['ENTERTAIN', 'CULTURE', 'ART', 'CELEB']):
        return 'entertainment'
    return None

df['label'] = df['category'].apply(map_category)
df_clean = df.dropna(subset=['label']).reset_index(drop=True)

print(f"Filtered dataset size: {df_clean.shape[0]} rows")
print("Class Distribution:")
print(df_clean['label'].value_counts())

# ==========================================
# 3. PREPROCESSING & SPLITTING
# ==========================================
def robust_preprocess(text):
    text = str(text).lower()
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    text = re.sub(r'\@\w+|\#', '', text)
    text = re.sub(r'[^a-zA-Z0-9\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

print("Preprocessing text...")
df_clean['clean_text'] = df_clean['text_combined'].apply(robust_preprocess)

# Extract Features and Labels
X = df_clean['clean_text'].values
y = df_clean['label'].values

# Encode Labels
le = LabelEncoder()
y_encoded = le.fit_transform(y)
label_names = list(le.classes_)
num_classes = len(label_names)

print(f"Detected Classes: {label_names}")

# Split Data (80% Train, 20% Test)
X_train_txt, X_test_txt, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
)

# Compute Class Weights
class_weights = compute_class_weight(
    class_weight='balanced',
    classes=np.unique(y_train),
    y=y_train
)
class_weight_dict = dict(enumerate(class_weights))
print(f"Class Weights Calculated: {class_weight_dict}")

# ==========================================
# 4. MODEL 1: TF-IDF + LOGISTIC REGRESSION (Baseline)
# ==========================================
print("\n--- Training Baseline Model (Logistic Regression) ---")
tfidf = TfidfVectorizer(max_features=10000, stop_words='english', ngram_range=(1,2))
X_train_tfidf = tfidf.fit_transform(X_train_txt)
X_test_tfidf = tfidf.transform(X_test_txt)

lr_model = LogisticRegression(max_iter=500, class_weight='balanced')
lr_model.fit(X_train_tfidf, y_train)
y_pred_lr = lr_model.predict(X_test_tfidf)

print("Baseline Classification Report:")
print(classification_report(y_test, y_pred_lr, target_names=label_names))

# ==========================================
# 5. MODEL 2: LSTM + GloVe (Deep Learning)
# ==========================================
print("\n--- Training Deep Learning Model (LSTM) ---")

# 5.1 Tokenization
tokenizer = Tokenizer(num_words=MAX_VOCAB, oov_token="<OOV>")
tokenizer.fit_on_texts(X_train_txt)

X_train_seq = tokenizer.texts_to_sequences(X_train_txt)
X_test_seq = tokenizer.texts_to_sequences(X_test_txt)

# 5.2 Padding
X_train_pad = pad_sequences(X_train_seq, maxlen=MAX_SEQ_LEN, padding='post', truncating='post')
X_test_pad = pad_sequences(X_test_seq, maxlen=MAX_SEQ_LEN, padding='post', truncating='post')

# 5.3 Load GloVe Embeddings
print("Loading GloVe Embeddings into Memory...")
embedding_matrix = np.zeros((MAX_VOCAB, EMBEDDING_DIM))
try:
    with open(GLOVE_PATH, 'r', encoding='utf-8') as f:
        for line in f:
            values = line.split()
            word = values[0]
            if word in tokenizer.word_index and tokenizer.word_index[word] < MAX_VOCAB:
                coefs = np.asarray(values[1:], dtype='float32')
                embedding_matrix[tokenizer.word_index[word]] = coefs
    print(f"Loaded {len(embedding_matrix)} word vectors from GloVe.")
except FileNotFoundError:
    print("Warning: GloVe file still not found (Download failed?). Using random initialization.")

# 5.4 Build Optimized LSTM Architecture
model = Sequential([
    Embedding(input_dim=MAX_VOCAB, 
              output_dim=EMBEDDING_DIM, 
              weights=[embedding_matrix] if os.path.exists(GLOVE_PATH) else None,
              input_length=MAX_SEQ_LEN,
              trainable=False if os.path.exists(GLOVE_PATH) else True),
    
    SpatialDropout1D(0.2),
    
    Bidirectional(LSTM(LSTM_UNITS, return_sequences=True)),
    
    GlobalMaxPooling1D(),
    
    Dense(64, activation='relu'),
    Dropout(0.5),
    
    Dense(num_classes, activation='softmax')
])

model.compile(loss='sparse_categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
model.summary()

# 5.5 Train
history = model.fit(
    X_train_pad, y_train,
    validation_split=0.1,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    class_weight=class_weight_dict,
    callbacks=[EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)],
    verbose=1
)

# 5.6 Evaluate
loss, acc = model.evaluate(X_test_pad, y_test)
print(f"\nFINAL LSTM Model Accuracy: {acc:.4f}")

# ==========================================
# 6. SAVING ARTIFACTS
# ==========================================
print(f"\nSaving artifacts to {OUTPUT_DIR}...")

model.save(os.path.join(OUTPUT_DIR, "news_lstm_model.h5"))

with open(os.path.join(OUTPUT_DIR, "tokenizer.pkl"), "wb") as f:
    pickle.dump(tokenizer, f)

with open(os.path.join(OUTPUT_DIR, "label_encoder.pkl"), "wb") as f:
    pickle.dump(le, f)

print("Done! Project execution complete.")