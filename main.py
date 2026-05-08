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

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")

rf_fusion = joblib.load(os.path.join(MODEL_DIR, "random-forest-fusion.pkl"))
rf_clip = joblib.load(os.path.join(MODEL_DIR, "random-forest-clip.pkl"))
w2v_model = Word2Vec.load(os.path.join(MODEL_DIR, "word2vec_model.model"))

device = "cuda" if torch.cuda.is_available() else "cpu"
clip_model, preprocess = clip.load("ViT-B/32", device=device)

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
        return [0] * 15

def get_sentence_vector(sentence):
    words = sentence.split()
    valid_words = [w for w in words if w in w2v_model.wv]
    if not valid_words:
        return np.zeros(w2v_model.vector_size)
    return np.mean(w2v_model.wv[valid_words], axis=0)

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

    img_feats_manual = np.array(extract_cv2_features_from_bytes(image_bytes)).reshape(1, -1)
    txt_feats_manual = np.array(get_sentence_vector(description)).reshape(1, -1)
    combined_manual = np.hstack([img_feats_manual, txt_feats_manual])
    manual_pred = rf_fusion.predict(combined_manual)[0]

    clip_feats = extract_clip_features(image_bytes, description)
    clip_pred = rf_clip.predict(clip_feats)[0]

    return render_template(
        'result.html',
        description=description,
        price_manual=round(manual_pred, 2),
        price_clip=round(clip_pred, 2)
    )

if __name__ == '__main__':
    app.run(debug=True)
