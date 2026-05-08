# Vision-Language Model-Based Product Valuation — Technical Documentation

## Project Overview

**VLM-Based Product Valuation** is a machine-learning research and deployment project that predicts the market price of e-commerce products by combining **visual features** (extracted from product images) with **textual features** (extracted from product descriptions). The project implements and compares two end-to-end pricing pipelines:

1. **Manual Fusion Model** — OpenCV handcrafted image features (15 features) + Word2Vec text embeddings (100-d) → Random Forest Regressor
2. **CLIP-Based Multimodal Model** — OpenAI CLIP ViT-B/32 image & text embeddings (512-d each → 1024-d fused) → Random Forest Regressor

Both models are trained on ~25,000 Amazon product samples from a Kaggle dataset and served via a **Flask web application** where users submit a product image + text description and receive price estimates from both models simultaneously.

**Dataset**: ~25,000 Amazon product samples (images + catalog text + prices) sourced from a Kaggle competition dataset  
**Evaluation Metric**: SMAPE (Symmetric Mean Absolute Percentage Error) — selected because it handles price asymmetry symmetrically  
**Best Result**: CLIP Model — **66.95% SMAPE** (vs. 70.69% for Manual Model)

---

## Architecture Overview

### System Architecture

- **Training Environment**: Google Colab (GPU-accelerated, T4/A100) with Google Drive as persistent storage
- **Feature Extraction**: OpenCV + Word2Vec (v1) / OpenAI CLIP ViT-B/32 (v2+)
- **Regressor**: scikit-learn `RandomForestRegressor` (primary), LightGBM (experimental v2.2)
- **Deployment**: Python Flask web application (single-file `main.py`)
- **Frontend**: Jinja2-templated HTML + CSS (served by Flask)
- **Model Storage**: `.pkl` files (Random Forest via joblib), `.model` file (Word2Vec via gensim)
- **Inference Runtime**: PyTorch (CLIP feature extraction on CPU/GPU)

### Communication Flow

```
User (Browser)
    ↓  POST /predict  (multipart/form-data: image + description)
Flask App (main.py)
     Manual Pipeline:
         extract_cv2_features_from_bytes(image_bytes)   → 15-d numpy vector
         get_sentence_vector(description)                → 100-d Word2Vec vector
         np.hstack([img, txt])                          → 115-d combined vector
         rf_fusion.predict(combined_manual)              → price_manual (₹)
    
     CLIP Pipeline:
          extract_clip_features(image_bytes, text)        → 1024-d CLIP vector
          rf_clip.predict(clip_feats)                     → price_clip (₹)
    ↓
render_template('result.html', price_manual=..., price_clip=...)
    ↓
User sees dual price results side-by-side
```

### Training Pipeline (Google Colab → Deployed Models)

```
Kaggle Dataset (train.csv + images/train/)
    ↓
Data Preprocessing (clean_text, filter by available images)
    ↓
Feature Extraction (parallel, ThreadPoolExecutor, 8 workers)
     Version 1: extract_cv2_features() → train_img_features.npy  (shape: N×15)
                  Word2Vec.train()       → train_text_embeddings.npy (shape: N×100)
    
     Version 2: CLIP.encode_image()   → img_feat (512-d, L2 normalized)
                   CLIP.encode_text()    → txt_feat (512-d, L2 normalized)
                   hstack               → clip_features_train.csv (N×1024 vectors)
    ↓
RandomForestRegressor.fit(X_train, y_train)
    ↓
Manual notebook → joblib.dump(rf, "random-forest-fusion.pkl")
CLIP notebook → joblib.dump(rf, "random-forest-clip.pkl")
    ↓
Copied to project /models/ directory → Flask inference
```

---

## Technology Stack

### Training Stack
| Technology | Version | Purpose |
|------------|---------|---------|
| **Python** | 3.10+ | Primary language |
| **PyTorch** | Latest | CLIP model tensor operations (GPU-accelerated) |
| **OpenAI CLIP** | ViT-B/32 | Multimodal image+text embedding extraction |
| **OpenCV (cv2)** | Latest | Handcrafted image feature extraction (15 features) |
| **gensim** | Latest | Word2Vec training (100-d skip-gram) and inference |
| **sentence-transformers** | Latest | MiniLM embeddings (experimental, v1 only) |
| **scikit-learn** | Latest | RandomForestRegressor, train_test_split, StandardScaler, PCA |
| **LightGBM** | Latest | Gradient boosting regressor (v2.2 experiment only) |
| **NumPy** | Latest | Numerical operations, array management, feature concatenation |
| **pandas** | Latest | CSV loading, merging, DataFrame operations |
| **Pillow (PIL)** | Latest | Image loading, format conversion, RGB normalization |
| **joblib** | Latest | Model serialization and deserialization (.pkl) |
| **tqdm** | Latest | Progress bars during large-scale batch feature extraction |
| **concurrent.futures** | stdlib | Multi-threaded parallel feature extraction (8 workers) |
| **matplotlib** | Latest | Sample image visualization during EDA |
| **Google Colab** | — | GPU training runtime (T4/A100) |
| **Google Drive** | — | Persistent model and feature artifact storage |

### Deployment Stack
| Technology | Version | Purpose |
|------------|---------|---------|
| **Flask** | Latest | Web framework — REST routing, Jinja2 template serving |
| **Jinja2** | (Flask bundled) | HTML templating for `index.html` and `result.html` |
| **PyTorch** | Latest | CLIP inference at prediction time |
| **OpenAI CLIP** | ViT-B/32 | Runtime image+text feature extraction from user uploads |
| **OpenCV (cv2)** | Latest | Runtime manual feature extraction |
| **gensim (Word2Vec)** | Latest | Runtime text vectorization for manual model |
| **joblib** | Latest | Model loading from `.pkl` at startup |
| **NumPy** | Latest | Feature vector construction and concatenation |
| **Pillow (PIL)** | Latest | Decoding user-uploaded image bytes |

### Frontend Stack
| Technology | Purpose |
|------------|---------|
| **HTML5** | Page structure (Jinja2 templates) |
| **CSS3** | Styling (`static/style.css`) — gradient backgrounds, white card, responsive layout |
| **Vanilla JS** | (not used in current templates) |

---

## Project Structure

```
SemanticWorth-VLM/
│
├── main.py                               # Flask app — routes, feature extraction, dual model inference
│
├── models/
│   ├── random-forest-fusion.pkl          # Trained Manual Model (OpenCV+Word2Vec+RF) — [STUB in repo]
│   ├── random-forest-clip.pkl            # Trained CLIP+RF Model — [STUB in repo]
│   └── word2vec_model.model              # Word2Vec skip-gram (~20 MB, shipped in models/)
│
├── img/
│   ├── biscuit.jpg                       # Sample image
│   └── coffeemug.jpeg                    # Sample image
│
├── templates/
│   ├── index.html                        # Upload form
│   └── result.html                       # Dual price result display
│
├── static/
│   └── style.css                         # Full CSS — gradient body, white card, responsive breakpoints
│
├── manual-fusion-opencv-word2vec-training.ipynb
│
├── clip-multimodal-random-forest-training.ipynb
│
├── clip-model-rigorous-evaluation.ipynb
│
├── lightgbm-clip-features-experiment.ipynb
│
├── clip-embedding-reextraction-checkpointed.ipynb
│
├── requirements.txt                      # pip dependencies for local run
├── docs/
│   └── TECHNICAL DOCUMENTATION.md
│
└── README.md
```

---

## Notebook / Version History

The project evolved across 5 experimental notebooks, each preserved as `.ipynb`.

### Version 1 — Manual Feature Fusion (`manual-fusion-opencv-word2vec-training.ipynb`)

**Goal**: Establish a baseline using traditional computer-vision and NLP feature engineering.

**Full Pipeline**:

1. **Dataset Loading**

   ```python
   train_df = pd.read_csv(
       "/content/drive/MyDrive/yogitakumari/price/student_resource/dataset/train.csv",
   ).head(25000)
   train_folder = "/content/drive/MyDrive/yogitakumari/price/student_resource/images/train"
   ```

2. **Text Preprocessing** (`clean_text()`):
   - Lowercase entire string
   - Remove URLs (`re.sub(r"http\S+", "", text)`)
   - Remove all non-alphanumeric characters → spaces
   - Collapse multiple whitespace
   - Column stored as `train_df['clean_text']`

3. **Image Feature Extraction** (`extract_cv2_features()`):
   - Resize to 128×128
   - BGR → HSV + BGR → Grayscale conversion
   - Mean RGB values over all pixels (3 features)
   - Color histograms — 3 bins each for B, G, R (9 features)
   - Canny edge density (edges > 0 / total pixels) (1 feature)
   - Mean grayscale brightness (1 feature)
   - Standard deviation grayscale contrast (1 feature)
   - **Total: 15 features per image**
   - Parallel extraction: `ThreadPoolExecutor(max_workers=8)` over all train images
   - Saved as `train_img_features.npy`

4. **Text Feature Extraction (Word2Vec)** — word-level mean pooling:

   ```python
   w2v_model = Word2Vec(
       sentences=sentences,
       vector_size=100,
       window=5,
       min_count=2,
       workers=4,
       sg=1,
       epochs=10,
   )
   ```

   - Per-sample: mean of valid word vectors → 100-d, or zero vector if all OOV
   - Saved as `train_text_embeddings_w2v.npy`

5. **Feature Fusion**: `np.hstack([img_features, text_embeddings])` → shape (N, 115)

6. **Model Training**:

   ```python
   rf = RandomForestRegressor(
       n_estimators=500,
       max_depth=None,
       min_samples_split=4,
       min_samples_leaf=2,
       max_features="sqrt",
       bootstrap=True,
       n_jobs=-1,
       random_state=42,
   )
   rf.fit(X_tr, y_tr)
   ```

7. **Evaluation**: SMAPE = **70.69%** on validation set

8. **Also Explored** (v1): `sentence-transformers` MiniLM (all-MiniLM-L6-v2) as text encoder → 384-d embeddings → RF — tested but SMAPE not documented; not carried to production

---

### Version 2 — CLIP + Random Forest (`clip-multimodal-random-forest-training.ipynb`)

**Goal**: Replace manual features with zero-shot semantic multimodal CLIP embeddings.

**Full Pipeline**:

1. **Text Preprocessing** (`clean_catalog_text()` + `truncate_text_for_clip()`):
   - Remove HTML tags (`<.*?>`)
   - Strip `\n`, `\r`, `\t` → single spaces
   - Remove Amazon catalog boilerplate: "Bullet Point N:", "Item Name:", "Value:", "Unit:"
   - Truncate to 75 words (CLIP tokenizer max = 77 tokens; 75-word budget prevents overflow)

2. **CLIP Model Loading**:

   ```python
   device = "cuda" if torch.cuda.is_available() else "cpu"
   model, preprocess = clip.load("ViT-B/32", device=device)
   ```

3. **Feature Extraction Loop** (per sample):

   ```python
   text_token = clip.tokenize(text).to(device)
   image = preprocess(Image.open(img_path).convert("RGB")).unsqueeze(0).to(device)
   with torch.no_grad():
       text_feat = model.encode_text(text_token)
       img_feat = model.encode_image(image)
       text_feat /= text_feat.norm(dim=-1, keepdim=True)
       img_feat /= img_feat.norm(dim=-1, keepdim=True)
   ```

   - Saved as `clip_features_train.csv` (columns: sample_id, text_0…text_511, img_0…img_511)

4. **Model Training**:

   ```python
   data = pd.merge(clip_df, train_df[["sample_id", "price"]], on="sample_id")
   X = data.drop(columns=["sample_id", "price"]).values
   rf = RandomForestRegressor(
       n_estimators=200,
       max_depth=None,
       n_jobs=-1,
       random_state=42,
   )
   rf.fit(X_train, y_train)
   joblib.dump(rf, "random-forest-clip.pkl")
   ```

5. **Evaluation**: SMAPE = **66.95%** on validation set

6. **Test Prediction**: Extracted test image features → `clip_features_test.csv` → RF predictions → `test_predictions.csv`

7. **SMAPE verification** against `sample_test_out.csv` (13 labeled ground-truth test samples)

---

### Version 2.1 — Rigorous Evaluation (`clip-model-rigorous-evaluation.ipynb`)

**Goal**: Ensure honest evaluation with a held-out test set (not seen during training).

- **Split**: 70% train / 15% validation / 15% test (two sequential `train_test_split` calls)
- **Model**: Loads pre-trained `random-forest-clip.pkl` (no retraining)
- **Outputs**: `val_predictions.csv`, `test_predictions_eval.csv` for per-sample inspection
- **Key finding**: Reports both Validation SMAPE and Test SMAPE separately to detect train-val leakage

---

### Version 2.2 — LightGBM Experiment (`lightgbm-clip-features-experiment.ipynb`)

**Goal**: Test if gradient-boosted trees outperform RF on CLIP embeddings.

```python
params = {
    "objective": "regression", "metric": "mae",
    "learning_rate": 0.05, "num_leaves": 64,
    "feature_fraction": 0.9, "bagging_fraction": 0.8, "bagging_freq": 5
}
```

- **StandardScaler** normalization applied to CLIP features before LightGBM
- **PCA(n_components=256)** explored to reduce 1024-d → 256-d (not superior)
- **Metrics computed**: SMAPE, MAE, R²  
- **Outcome**: LightGBM SMAPE was not better than Random Forest; RF selected for production
- **Saved models**: `lightgbm_clip_model.txt`, `lightgbm_clip_model2.txt`

---

### Version 2.3 — CLIP Re-extraction with Batching + Resume (`clip-embedding-reextraction-checkpointed.ipynb`)

**Goal**: Efficiently re-extract CLIP embeddings with crash recovery for large Colab sessions.

**Key Innovations**:
```python
if os.path.exists(save_path):
    done_df = pd.read_csv(save_path)
    done_ids = set(done_df["sample_id"].astype(str))
    matched_df = matched_df[~matched_df["sample_id"].astype(str).isin(done_ids)]

for i in tqdm(range(0, len(matched_df), batch_size=32)):
    batch = matched_df.iloc[i : i + batch_size]
    images = torch.cat([preprocess(Image.open(img_path)).unsqueeze(0) for ...])
    with torch.no_grad():
        img_feat = model.encode_image(images)

if len(all_rows) >= 500:
    partial_df.to_csv(save_path, mode="a", header=False, index=False)
```

- Alternative: Uses `TITLE` column instead of `catalog_content` in one variant
- Outputs: `clip_embeddings_v2.csv`, `clip_embeddings_v3.csv`

---

## Feature Engineering — Deep Dive

### Manual Feature Vector (15 features per image)

| Index | Feature | Extraction Code |
|-------|---------|-----------------|
| 0–2 | Mean B, G, R pixel values | `img.mean(axis=(0,1))` |
| 3–5 | Blue 3-bin histogram | `cv2.calcHist([img],[0],None,[3],[0,256]).flatten()` |
| 6–8 | Green 3-bin histogram | `cv2.calcHist([img],[1],None,[3],[0,256]).flatten()` |
| 9–11 | Red 3-bin histogram | `cv2.calcHist([img],[2],None,[3],[0,256]).flatten()` |
| 12 | Canny edge density | `np.sum(cv2.Canny(gray,100,200)>0)/edges.size` |
| 13 | Mean brightness | `np.mean(gray)` |
| 14 | Grayscale contrast (std) | `np.std(gray)` |

**Combined with Word2Vec**: `np.hstack([img(15), w2v(100)])` → **115-d total**

### CLIP Feature Vector (1024 features per product)

| Component | Dimension | Normalization |
|-----------|-----------|---------------|
| Image embedding (ViT-B/32) | 512 | L2 normalized (unit sphere) |
| Text embedding (Transformer) | 512 | L2 normalized (unit sphere) |
| **Concatenated** | **1024** | N/A (per-modality normalized) |

**CLIP Pre-training**: 400 million image-text pairs from the internet — CLIP understands brand names, product categories, colors, materials, and quality signals at a semantic level.

```python
def extract_clip_features(image_bytes, text):
    image = preprocess(Image.open(io.BytesIO(image_bytes)).convert("RGB")).unsqueeze(0).to(device)
    text_tokens = clip.tokenize([text]).to(device)
    with torch.no_grad():
        img_features = clip_model.encode_image(image).cpu().numpy()
        txt_features = clip_model.encode_text(text_tokens).cpu().numpy()
    img_features = img_features / np.linalg.norm(img_features)
    txt_features = txt_features / np.linalg.norm(txt_features)
    return np.hstack([img_features, txt_features])
```

---

## Model Training — Random Forest Configuration

### Production Manual Model (`random-forest-fusion.pkl`)

```python
RandomForestRegressor(
    n_estimators=500,
    max_depth=None,
    min_samples_split=4,
    min_samples_leaf=2,
    max_features="sqrt",
    bootstrap=True,
    random_state=42,
    n_jobs=-1,
)
```

### Production CLIP Model (`random-forest-clip.pkl`)

```python
RandomForestRegressor(
    n_estimators=200,
    max_depth=None,
    random_state=42,
    n_jobs=-1
)
```

### Why Random Forest Was Chosen

1. **Non-parametric**: No assumption about the price distribution (real prices are right-skewed, not Gaussian)
2. **High-dimensional robustness**: Handles 1024-d vectors without PCA or normalization
3. **No hyperparameter sensitivity**: Performs well with default settings; LightGBM required extensive tuning
4. **Bagging = low variance**: Averaged over 200–500 trees; single outlier products don't dominate
5. **Interpretable feature importance**: Can analyze which CLIP dimensions drive price signals

---

## Evaluation Metric — SMAPE

### Formula

```
SMAPE = (100/n) × Σ [ 2|ŷᵢ - yᵢ| / (|ŷᵢ| + |yᵢ|) ]
```

**Why SMAPE instead of RMSE/MAE?**
- Amazon products range from ₹50 (cables) to ₹1,00,000+ (electronics)
- RMSE penalizes expensive item errors disproportionately
- SMAPE is scale-independent: a ₹100 error on a ₹500 item is weighted the same as ₹1,000 on ₹5,000

### Results Summary

| Model | Feature Dim | Val SMAPE | Improvement |
|-------|------------|-----------|-------------|
| Manual (OpenCV + Word2Vec) + RF | 115-d | 70.69% | Baseline |
| **CLIP (ViT-B/32) + RF** | **1024-d** | **66.95%** | **−3.74%** |
| CLIP + LightGBM (Trial 1) | 1024-d | > 66.95% | Worse |
| CLIP + LightGBM + StandardScaler | 1024-d | > 66.95% | Worse |

```python
def smape(y_true, y_pred):
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    denom      = np.abs(y_true) + np.abs(y_pred)
    diff       = np.abs(y_pred - y_true)
    smape_vals = np.where(denom == 0, 0, 2 * diff / denom)
    return 100 * np.mean(smape_vals)
```

---

## Flask Application — Full Route Design

### Routes

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | Render `index.html` — product upload form |
| POST | `/predict` | Accept image + text → run both models → render `result.html` |

### Application Startup Sequence

```python
import os
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")

rf_fusion = joblib.load(os.path.join(MODEL_DIR, "random-forest-fusion.pkl"))
rf_clip = joblib.load(os.path.join(MODEL_DIR, "random-forest-clip.pkl"))
w2v_model = Word2Vec.load(os.path.join(MODEL_DIR, "word2vec_model.model"))
device = "cuda" if torch.cuda.is_available() else "cpu"
clip_model, preprocess = clip.load("ViT-B/32", device=device)
```

### Prediction Endpoint — Full Logic

```python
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
```

---

## Frontend Templates

### `templates/index.html` — Upload Form

Simple Jinja2 form with file input, textarea, submit, and optional error paragraph.

### `templates/result.html` — Dual Price Display

```html
<div class="container result-box">
    <h1>Predicted Prices</h1>
    <div class="prediction">
        <h3>Manual Model (OpenCV + Word2Vec):</h3>
        <h2>₹{{ price_manual }}</h2>
    </div>
    <div class="prediction">
        <h3>CLIP Model (Image + Text Fusion):</h3>
        <h2>₹{{ price_clip }}</h2>
    </div>
    <p><strong>Description:</strong> {{ description }}</p>
    <a href="/">⬅ Back to Home</a>
</div>
```

### `static/style.css` — Design System

| Element | Style |
|---------|-------|
| Body | `background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%)` cool grey gradient |
| Container | White card, `border-radius: 16px`, `box-shadow: 0 10px 40px rgba(0,0,0,0.1)`, max-width 950px |
| Submit button | Purple gradient `linear-gradient(135deg, #667eea 0%, #764ba2 100%)`, lift on `:hover` |
| Prediction cards | `border-left: 4px solid #667eea` left accent, light `#f7fafc` background |
| Price display | `font-size: 38px; color: #667eea; font-weight: 700` |
| File input | Dashed border → turns blue (`#4299e1`) on hover |
| Mobile | `@media (max-width: 600px)`: container padding 30/20px, h1 24px, price 28px |

---

## Text Preprocessing Pipeline

### Version 1 — Simple Lowercase Cleaning

```python
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text
```

### Version 2 — Catalog-Aware Cleaning + CLIP Truncation

```python
def clean_catalog_text(text):
    if pd.isna(text):
        return ""
    text = str(text)
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"[\n\r\t]+", " ", text)
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"Bullet Point\s*\d*:?", "", text, flags=re.IGNORECASE)
    text = re.sub(r"Item Name:?", "", text, flags=re.IGNORECASE)
    text = re.sub(r"Value:?", "", text, flags=re.IGNORECASE)
    text = re.sub(r"Unit:?", "", text, flags=re.IGNORECASE)
    return text.strip()

def truncate_text_for_clip(text, max_len=75):
    words = text.split()
    return " ".join(words[:max_len]) if len(words) > max_len else text
```

**Why catalog-aware stripping matters**: Amazon's `catalog_content` field contains structured labels ("Bullet Point 1: Brand: XYZ. Value: Premium. Unit: 1 Pack.") that consume CLIP's 77-token budget without contributing semantic signal. Stripping them allows the actual product description to fit fully within the token limit.

---

## Environment & Setup

### Training Environment (Google Colab)

```bash
# Install dependencies in Colab
!pip install gensim
!pip install -q sentence-transformers
!pip install ftfy regex tqdm
!pip install git+https://github.com/openai/CLIP.git
!pip install lightgbm   # Only for v2.2 experiment

# Mount Google Drive
from google.colab import drive
drive.mount('/content/drive')

# Standard data paths
train_csv    = "/content/drive/MyDrive/yogitakumari/price/student_resource/dataset/train.csv"
train_folder = "/content/drive/MyDrive/yogitakumari/price/student_resource/images/train"
models_dir   = "/content/drive/MyDrive/yogitakumari/price/student_resource/models"
features_dir = "/content/drive/MyDrive/yogitakumari/price/student_resource/features"
```

### Local Deployment Setup

```bash
# 1. Navigate to project directory
cd SemanticWorth-VLM

# 2. Create and activate virtual environment
python -m venv venv
.\venv\Scripts\activate            # Windows PowerShell
source venv/bin/activate           # Linux / macOS

# 3. Install runtime dependencies
pip install flask numpy
pip install opencv-python-headless
pip install gensim
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install git+https://github.com/openai/CLIP.git
pip install scikit-learn joblib Pillow

# 4. Restore trained model files to /models/ directory
#    - models/random-forest-fusion.pkl  ← train via manual-fusion notebook, copy from Drive
#    - models/random-forest-clip.pkl    ← train via clip-multimodal notebook, copy from Drive
#    - models/word2vec_model.model

# 5. Run Flask development server
python main.py
# → App starts at http://127.0.0.1:5000 (debug=True)
```

### Required Files at Inference Time

| File | Location | Size | Status in Repo |
|------|----------|------|----------------|
| `random-forest-fusion.pkl` | `models/` | ~200–500 MB | Stub (134 B pointer) — replace with trained weights |
| `random-forest-clip.pkl` | `models/` | ~100–300 MB | Stub (134 B pointer) — replace with trained weights |
| `word2vec_model.model` | `models/` | ~20 MB | Shipped in-repo for manual-path inference |
| CLIP ViT-B/32 weights | Auto-downloaded by `clip.load()` | 354 MB | Auto-downloaded on first run |

---

## Data Flow Examples

### Full Prediction Request — Manual Model Path

```
User uploads: product_image.jpg  +  "Red cotton T-shirt with brand logo"

Step 1: Flask receives multipart/form-data
        image_bytes = request.files['image'].read()
        description = request.form['description']

Step 2: Image → features
        PIL.Image.open(BytesIO(image_bytes)).convert("RGB")
        → np.array → cv2.cvtColor(BGR)
        → cv2.resize(128, 128)
        → [B_mean, G_mean, R_mean,
           hist_B[0], hist_B[1], hist_B[2],
           hist_G[0], hist_G[1], hist_G[2],
           hist_R[0], hist_R[1], hist_R[2],
           edge_density, brightness, contrast]
        (15 scalar image features total)
        → img_feats = shape (1, 15)

Step 3: Text → Word2Vec
        "red cotton t-shirt with brand logo".split()
        filter by word2vec vocab → mean of valid vectors
        → txt_feats = shape (1, 100)

Step 4: Fusion
        np.hstack([img_feats, txt_feats]) → shape (1, 115)

Step 5: RF inference
        rf_fusion.predict((1,115)) → ₹1,244.78

Result: price_manual = 1244.78
```

### Full Prediction Request — CLIP Model Path

```
Same image + text:

Step 1: Preprocess image
        preprocess(PIL.Image) → normalize(resize to 224×224) → tensor (1,3,224,224)

Step 2: Tokenize text (with truncation at 75 words)
        clip.tokenize(["red cotton t-shirt..."]) → token tensor (1, 77)

Step 3: CLIP inference (torch.no_grad())
        clip_model.encode_image(image_tensor) → (1, 512) raw embeddings
        clip_model.encode_text(text_tokens)   → (1, 512) raw embeddings
        → L2 normalize each → unit vectors on hypersphere

Step 4: Concatenate
        np.hstack([img_feat, txt_feat]) → (1, 1024)

Step 5: RF inference
        rf_clip.predict((1,1024)) → ₹1,189.55

Result: price_clip = 1189.55
```

### Both Results Rendered to User

```
result.html receives context:
  description = "red cotton t-shirt with brand logo"
  price_manual = 1244.78
  price_clip   = 1189.55

→ Renders two .prediction cards stacked vertically
→ User can compare both estimates
→ "Back to Home" link → GET / → index.html
```

---

## Error Handling

### Input Validation (Flask Route)

```python
if 'image' not in request.files or request.files['image'].filename == '':
    return render_template('index.html', error="Please upload an image.")
```

### Feature Extraction Fallback (Manual Model)

```python
def extract_cv2_features_from_bytes(image_bytes):
    try:
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        img_array = np.array(image)
        img = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
        img = cv2.resize(img, (128, 128))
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
```

### Word2Vec OOV Handling

```python
def get_sentence_vector(sentence):
    words = sentence.split()
    valid_words = [w for w in words if w in w2v_model.wv]
    if not valid_words:
        return np.zeros(w2v_model.vector_size)
    return np.mean(w2v_model.wv[valid_words], axis=0)
```

### Training Notebook Error Handling

```python
try:
    image = preprocess(Image.open(img_path).convert("RGB")).unsqueeze(0).to(device)
except Exception:
    continue

try:
    text_token = clip.tokenize(text).to(device)
except RuntimeError:
    continue
```

---

## Stress Testing & Known Failure Points

### Critical Production Issues

| Issue | Location | Severity | Recommended Fix |
|-------|----------|----------|-----------------|
| **RF .pkl stubs** (134 bytes each) | `models/*.pkl` | Critical — app crashes at startup if stubs not replaced | Replace with trained models from Drive |
| **Wrong fallback vector size** (`[0]*10` vs 15) | `extract_cv2_features_from_bytes` | Resolved in current `main.py` (`return [0] * 15`) | Keep in sync if feature count changes |
| **No file type validation** | POST `/predict` | Medium — any file accepted | Add MIME check: `if not file.content_type.startswith('image/')` |
| **No file size limit** | Flask config | Medium — OOM on large files | Add `app.config['MAX_CONTENT_LENGTH'] = 10 * 1024 * 1024` |
| **`debug=True` in production** | `main.py` | Medium — exposes stack traces | Set `debug=False`, use Gunicorn |
| **CLIP re-downloads on each new deploy** | `clip.load()` | Medium — 354 MB download | Cache weights dir with `--cache` or pre-bundle |
| **Synchronous CLIP inference** | Prediction function | Medium — blocks concurrent requests | Async queue (Celery/RQ) for concurrent users |
| **No rate limiting** | All routes | Medium — bot/spam risk | Add `Flask-Limiter` |

### Functional Stress Test Scenarios

| Scenario | Expected Behavior | Actual Risk |
|----------|------------------|-------------|
| 10 concurrent POST requests | CLIP inference serializes | Very slow — 5–30s/request on CPU |
| Large 5 MB JPEG upload | PIL handles efficiently | OK — doesn't cause OOM |
| Description with 1000+ words | Word2Vec: mean all valid; CLIP: truncated to 75 words | OK — graceful handling |
| All-OOV words (foreign language) | Word2Vec returns zero vector → RF uses image features only | Degraded but non-crashing |
| Corrupted image upload | `extract_cv2_features_from_bytes` returns 15 zeros; CLIP path may still fail on bad bytes | Validate uploads in production |
| `word2vec_model.model` missing | `Word2Vec.load()` raises at startup | Add file under `models/` after training |
| Text with only HTML tags | After cleaning → empty string → zero Word2Vec vector | Graceful |
| Very short description (1 word) | Word2Vec: single word mean or zero; CLIP: works on short text | OK |

### Training Crash Recovery (v2.3)

| Failure | Handled? | Mechanism |
|---------|----------|-----------|
| Colab disconnect mid-extraction | Yes | Resume reads done IDs from existing CSV |
| Missing image for a sample | Yes (all versions) | `os.path.exists()` check → skip |
| Corrupted image file | Yes (all versions) | `try/except Exception: continue` |
| Text > 77 CLIP tokens | Yes (v2+) | Pre-truncation to 75 words |
| NaN `catalog_content` | Yes (all versions) | `if pd.isna(text): return ""` |
| OOM on large batch | Partial (v2.3) | `batch_size=32` limits GPU memory |
| Sample ID type mismatch | Yes | `.astype(str)` on both sides before merge |

---

## Performance Analysis — Why CLIP Beats Manual Features

| Dimension | Manual (OpenCV+W2V) | CLIP (ViT-B/32) |
|-----------|---------------------|-----------------|
| Image representation | 15 handcrafted statistical features | 512-d semantic embedding (400M-pair pretraining) |
| Text representation | 100-d Word2Vec trained on 25k descriptions | 512-d Transformer (internet-scale pretraining) |
| Cross-modal alignment | None — modalities fused via concatenation | Both in aligned joint embedding space |
| Semantic expressiveness | Color, texture statistics only | Brand, material, category, quality signals |
| Feature dimensionality | 115-d | 1024-d |
| SMAPE | 70.69% | **66.95%** |
| Improvement | Baseline | **−3.74%** |

---

## Model Versioning Summary

| Version | Text Encoder | Image Encoder | Regressor | Val SMAPE | Deployed |
|---------|-------------|---------------|-----------|-----------|---------|
| v1-A | Word2Vec 100-d | OpenCV 15-d | RF 500 trees | 70.69% | Yes |
| v1-B | MiniLM 384-d | OpenCV 15-d | RF | — | No |
| v2 | CLIP text 512-d | CLIP image 512-d | RF 200 trees | 66.95% | Yes |
| v2.1 | CLIP | CLIP | RF loaded | Same | Evaluation only |
| v2.2 | CLIP | CLIP | LightGBM | Worse | No |
| v2.3 | CLIP | CLIP | — | N/A | Feature extraction only |

---

## Production Deployment Guide

### Step 1: Restore Models

```bash
# Copy from Google Drive after training
# models/random-forest-fusion.pkl  (~200-500 MB)
# models/random-forest-clip.pkl    (~100-300 MB)
# models/word2vec_model.model      (~20 MB, included in models/)
```

### Step 2: Production Flask Config

```python
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

if __name__ == "__main__":
    app.run(debug=False, host="0.0.0.0", port=5000)
```

### Step 3: Gunicorn WSGI Server

```bash
pip install gunicorn
gunicorn -w 2 -b 0.0.0.0:5000 main:app
# -w 2: 2 workers (each loads ~1-2 GB of models; plan RAM accordingly)
```

### Step 4: Nginx Reverse Proxy

```nginx
server {
    listen 80;
    server_name yourdomain.com;
    client_max_body_size 10M;
    location / {
        proxy_pass http://127.0.0.1:5000;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
    }
}
```

### Step 5: CLIP Weight Caching

```python
clip_model, preprocess = clip.load("ViT-B/32", device=device,
                                    download_root="./clip_weights")
```

---

## Future Enhancement Possibilities

### Algorithmic
- **Fine-tuned CLIP**: LoRA / prefix-tuning on product-price pairs — potential 10–20% SMAPE reduction
- **Category-wise models**: Separate RF or XGBoost per category (Electronics, Fashion, etc.)
- **Price interval prediction**: Predict (min, max) range with quantile regression forests
- **Feature scaling**: StandardScaler on manual features may improve RF accuracy for v1
- **Continuous learning**: Incremental RandomForest with new product-price data streams

### Architecture
- **FastAPI + ONNX Runtime**: 5–10× inference speed vs. Flask + PyTorch
- **Celery + Redis worker queue**: Non-blocking async prediction for concurrent users
- **Gradio/Streamlit front-end**: Interactive demo with image uploader + comparison table
- **HuggingFace Spaces deployment**: Instant free hosting for CLIP-based model demo
- **Batch prediction API**: `POST /api/batch` accepting CSV of products → CSV of prices

### Data
- **Category metadata**: Add product category as a categorical feature to RF
- **Price log-transformation**: Training on `log(price)` often improves RF on right-skewed targets
- **Image augmentation**: Flip, crop, brightness jitter during training to improve generalization
- **Larger dataset**: 100k+ samples would significantly reduce SMAPE

---

## Code Conventions

- **Naming**: `snake_case` throughout (functions, variables, files). No class abstractions — flat procedural style.
- **Error handling**: `try/except` with `print()` console logging; not production-grade (no `logging` module)
- **Model loading**: Module-level globals (`rf_fusion`, `rf_clip`, `w2v_model`, `clip_model`) — loaded once at startup, reused per-request
- **Feature extraction**: Stateless pure functions (bytes → numpy array) — no side effects
- **Notebook style**: Sequential Colab cells. Constants defined inline. Intermediate artifacts saved to Google Drive after each step.
