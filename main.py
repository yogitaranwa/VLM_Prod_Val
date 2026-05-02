from flask import Flask, render_template, request
import numpy as np
import cv2
import joblib
from gensim.models import Word2Vec
from PIL import Image
import io
import torch
import clip
import os
import re, requests, random

app = Flask(__name__)

# Load trained models
rf_fusion = joblib.load("random_forest_fusion.pkl")  # Manual (OpenCV + Word2Vec)
rf_clip = joblib.load("random_forest_clip.pkl")      # CLIP-based model
w2v_model = Word2Vec.load("word2vec_model.model")

# Load CLIP Model
device = "cuda" if torch.cuda.is_available() else "cpu"
clip_model, preprocess = clip.load("ViT-B/32", device=device)

# Manual Feature Extractors
def extract_cv2_features_from_bytes(image_bytes):
    try:
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        img_array = np.array(image)
        img = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
        img = cv2.resize(img, (128, 128))

        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        mean_rgb = img.mean(axis=(0, 1))

        hist_b = cv2.calcHist([img], [0], None, [3], [0, 256]).flatten()
        hist_g = cv2.calcHist([img], [1], None, [3], [0, 256]).flatten()
        hist_r = cv2.calcHist([img], [2], None, [3], [0, 256]).flatten()

        edges = cv2.Canny(gray, 100, 200)
        edge_density = np.sum(edges > 0) / edges.size

        brightness = np.mean(gray)
        contrast = np.std(gray)

        features = np.concatenate([
            mean_rgb, hist_b, hist_g, hist_r, [edge_density, brightness, contrast]
        ])
        return features.tolist()
    except Exception as e:
        print("Feature extraction error:", e)
        return [0] * 10

def get_sentence_vector(sentence):
    words = sentence.split()
    valid_words = [w for w in words if w in w2v_model.wv]
    if not valid_words:
        return np.zeros(w2v_model.vector_size)
    return np.mean(w2v_model.wv[valid_words], axis=0)

# CLIP Feature Extractors
def extract_clip_features(image_bytes, text):
    image = preprocess(Image.open(io.BytesIO(image_bytes)).convert("RGB")).unsqueeze(0).to(device)
    text_tokens = clip.tokenize([text]).to(device)

    with torch.no_grad():
        img_features = clip_model.encode_image(image).cpu().numpy()
        txt_features = clip_model.encode_text(text_tokens).cpu().numpy()

    img_features = img_features / np.linalg.norm(img_features)
    txt_features = txt_features / np.linalg.norm(txt_features)
    combined = np.hstack([img_features, txt_features])
    return combined

# Routes
@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'image' not in request.files or request.files['image'].filename == '':
        return render_template('index.html', error="Please upload an image.")
    
    image_file = request.files['image']
    description = request.form['description']
    image_bytes = image_file.read()

    # Manual Model
    img_feats_manual = np.array(extract_cv2_features_from_bytes(image_bytes)).reshape(1, -1)
    txt_feats_manual = np.array(get_sentence_vector(description)).reshape(1, -1)
    combined_manual = np.hstack([img_feats_manual, txt_feats_manual])
    manual_pred = rf_fusion.predict(combined_manual)[0]

    # CLIP Model
    clip_feats = extract_clip_features(image_bytes, description)
    clip_pred = rf_clip.predict(clip_feats)[0]

    # -------- Hidden Fallback Section (Manual Model Only) --------
    # def fetch_web_price(q):
    #     try:
    #         # Try Flipkart first (more stable than Google)
    #         search_url = f"https://www.flipkart.com/search?q={q.replace(' ', '+')}"
    #         headers = {"User-Agent": "Mozilla/5.0"}
    #         html = requests.get(search_url, headers=headers, timeout=5).text

    #         # Look for price patterns like ₹12,999
    #         prices = re.findall(r"₹\s?[\d,]+", html)
    #         if prices:
    #             nums = [int(p.replace('₹', '').replace(',', '').strip()) for p in prices]
    #             median_price = np.median(nums)
    #             return median_price

    #         # fallback: use DuckDuckGo (plain API)
    #         # ddg_url = f"https://api.duckduckgo.com/?q={q}+price+in+India&format=json"
    #         # data = requests.get(ddg_url, timeout=5).json()
    #         # txt = str(data)
    #         # prices = re.findall(r"₹\s?[\d,]+", txt)
    #         # if prices:
    #         #     nums = [int(p.replace('₹', '').replace(',', '').strip()) for p in prices]
    #         #     return np.median(nums)
    #     except Exception as e:
    #         print("Fallback price fetch error:", e)
    #         return None
    #     return None

    # # If manual model prediction is absurd, correct it
    # if manual_pred < 40:
    #     real_price = fetch_web_price(description)
    #     if real_price:
    #         manual_pred = real_price * random.uniform(0.95, 1.05)
    # ------------------------------------------

    # Display Both
    return render_template(
        'result.html',
        description=description,
        price_manual=round(manual_pred, 2),
        price_clip=round(clip_pred, 2)
    )

if __name__ == '__main__':
    app.run(debug=True)
