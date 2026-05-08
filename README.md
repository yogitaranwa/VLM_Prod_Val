# SemanticWorth VLM

<div align="center">

### Vision Language Model based Product Valuation  

</div>

**SemanticWorth VLM** is a **machine learning** project that estimates **e‑commerce product prices** using both **product images** and **text descriptions**. It compares two pipelines: **hand‑crafted image features (OpenCV) + Word2Vec text embeddings + Random Forest**, and **OpenAI CLIP ViT‑B/32 multimodal embeddings + Random Forest**. A small **Flask** app lets you upload an image and description and see **both predictions** at once.

Training was done in **Google Colab** on roughly **25k Amazon‑style samples**; validation uses **SMAPE** so errors are compared in a scale‑aware way across cheap and expensive items.

**Before you run the app:** ensure `models/` contains `random-forest-fusion.pkl`, `random-forest-clip.pkl`, and **`word2vec_model.model`** (see [Technical documentation](docs/TECHNICAL%20DOCUMENTATION.md)). The `.pkl` files may be placeholders until you train or supply real weights.

---

## Problem

Price estimation from **a photo and a short description** is hard: traditional models often use **either** images **or** text, and hand‑engineered features may miss semantics that humans infer (brand, category, quality). You also want a **single metric** that does not only punish errors on high‑priced SKUs.

---

## Solution

This project **fuses** image and text for each listing, then uses **Random Forest regression** to predict price in **INR**. **CLIP** provides **512‑D** image and text embeddings (L2‑normalized and concatenated to **1024‑D**); the **manual** path uses **15 OpenCV features** and **100‑D Word2Vec** averages (**115‑D** total).

| Approach | Features | Val SMAPE (reported) |
|----------|----------|----------------------|
| **Manual fusion** | OpenCV + Word2Vec + RF | **70.69%** |
| **CLIP multimodal** | CLIP + RF | **66.95%** |

Lower SMAPE is better; the CLIP pipeline wins on the validation setup described in the technical doc.

---

## Overview

- **Dual inference:** every request runs **both** models; results are shown side by side on the result page.
- **Local web UI:** Flask + Jinja2 templates + CSS (`templates/`, `static/`).
- **Reproducible training:** Jupyter notebooks with descriptive names cover OpenCV+Word2Vec, CLIP extraction, evaluation splits, and optional LightGBM experiments.

---

## Key features

### Product experience

- **Upload form** — image + description with basic validation.
- **Twin predictions** — manual (OpenCV + Word2Vec) vs CLIP‑based estimate.

### Technical

- **CLIP ViT‑B/32** via the official OpenAI `clip` package (PyTorch).
- **OpenCV** for resized RGB histograms, Canny edge density, brightness, contrast.
- **gensim Word2Vec** for training‑time and runtime text vectors (same vocab as training).
- **scikit‑learn / joblib** for persisted Random Forest regressors.

---

## Architecture

### Request flow

```mermaid
flowchart LR
  subgraph browser [Browser]
    U[Upload image + text]
  end
  subgraph flask [Flask main.py]
    M[Manual features 115-D]
    C[CLIP features 1024-D]
    RF1[random-forest-fusion.pkl]
    RF2[random-forest-clip.pkl]
    M --> RF1
    C --> RF2
  end
  U -->|POST /predict| M
  U --> C
  RF1 --> R[result.html]
  RF2 --> R
```

**In short:** multipart upload → feature extraction → two `predict` calls → `result.html` with both prices.

---

## Project structure

```
SemanticWorth-VLM/
├── main.py                          # Flask app and inference
├── requirements.txt                 # Runtime dependencies
├── models/
│   ├── random-forest-fusion.pkl    # Manual-path RF (train / supply real file)
│   ├── random-forest-clip.pkl      # CLIP-path RF (train / supply real file)
│   └── word2vec_model.model        # Word2Vec for manual path
├── img/
│   ├── biscuit.jpg                # Sample image
│   └── coffeemug.jpeg             # Sample image
├── templates/
│   ├── index.html
│   └── result.html
├── static/
│   └── style.css
├── docs/
│   └── TECHNICAL DOCUMENTATION.md  # Setup, metrics, notebooks, deployment
├── manual-fusion-opencv-word2vec-training.ipynb
├── clip-multimodal-random-forest-training.ipynb
├── clip-model-rigorous-evaluation.ipynb
├── lightgbm-clip-features-experiment.ipynb
└── clip-embedding-reextraction-checkpointed.ipynb
```

### Training notebooks

| Notebook | Purpose |
|----------|---------|
| `manual-fusion-opencv-word2vec-training.ipynb` | Baseline pipeline: handcrafted OpenCV image features, Word2Vec text vectors, Random Forest training and exports. |
| `clip-multimodal-random-forest-training.ipynb` | CLIP ViT-B/32 image and text embeddings, feature CSV export, Random Forest training for the multimodal model. |
| `clip-model-rigorous-evaluation.ipynb` | Train/validation/test splits, SMAPE reporting, and prediction CSVs for honest evaluation. |
| `lightgbm-clip-features-experiment.ipynb` | Gradient boosting (LightGBM) on CLIP features versus the production Random Forest choice. |
| `clip-embedding-reextraction-checkpointed.ipynb` | Batched CLIP embedding extraction with resume/checkpointing for large Colab runs. |

---

## Getting started

### Prerequisites

| Goal | Requirements |
|------|----------------|
| **Run the app** | Python **3.10+**, pip, Git (for installing `clip` from GitHub) |
| **GPU** | Optional; CLIP runs on CUDA when available |
| **Models** | Trained `.pkl` + `word2vec_model.model` in `models/` |

### 1. Clone

```bash
git clone https://github.com/yogitaranwa/SemanticWorth-VLM.git
cd SemanticWorth-VLM
```

### 2. Virtual environment

```bash
python -m venv venv
.\venv\Scripts\activate
```

On Linux or macOS:

```bash
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

If installing `clip` from Git fails, install PyTorch from [pytorch.org](https://pytorch.org) for your platform, then:

```bash
pip install git+https://github.com/openai/CLIP.git
```

### 4. Models

Place these files under `models/`:

- `random-forest-fusion.pkl`
- `random-forest-clip.pkl`
- `word2vec_model.model`

Train them using the notebooks and the dataset paths documented in **[Technical documentation](docs/TECHNICAL%20DOCUMENTATION.md)** or copy from your training storage.

### 5. Run

```bash
python main.py
```

Open **http://127.0.0.1:5000** in a browser.

---

## Configuration snapshot

| Area | Notes |
|------|--------|
| **Model paths** | Loaded from `models/` next to `main.py` (`MODEL_DIR` in `main.py`). |
| **CLIP** | `ViT-B/32`; weights download on first use unless you set a cache dir (see technical doc). |
| **Debug** | `debug=True` in `main.py` is fine for local use; use `debug=False` + Gunicorn for deployment. |

---

## Evaluation metric

Predictions are scored with **SMAPE** (symmetric mean absolute percentage error) so under‑ and over‑prediction are treated symmetrically and scale mix is less biased than raw MAE toward expensive items. Formula and implementation notes are in the technical doc.

---

## Troubleshooting

| Symptom | Things to check |
|--------|-------------------|
| **`FileNotFoundError` for `.pkl` or `.model`** | All three files exist under `models/` with the exact names above. |
| **CLIP install errors** | Python version, PyTorch wheel, then `pip install git+https://github.com/openai/CLIP.git`. |
| **Shape / stack errors on predict** | Manual image feature vector must stay **15‑D**; retrain if you change `extract_cv2_features_from_bytes`. |
| **Slow first request** | CLIP and RF load at import time; first CLIP run may also trigger weight download. |

---

## Security and ethics

- Do not expose `debug=True` on the public internet.
- Set **max upload size** and validate **image MIME types** if you deploy (examples in the technical doc).
- Scraping third‑party sites for price fallback is **not** enabled in `main.py`; respect site terms if you experiment with that.

---

## Documentation

- **[Technical documentation](docs/TECHNICAL%20DOCUMENTATION.md)** — data layout, notebook map, SMAPE, deployment, known limitations.
- **Doc snapshot:** November 2025.

---

## Contributing

Issues and pull requests are welcome. Use [GitHub Issues](https://github.com/yogitaranwa/SemanticWorth-VLM/issues) for bugs or ideas.

---

## Author

<div align="center">

**[Yogita Kumari](https://github.com/yogitaranwa)** · B.Tech. CSE, IIIT Manipur (2023-2027)

[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-0A66C2?style=flat-square&logo=linkedin)](https://www.linkedin.com/in/yogita-kumari7)
[![Portfolio](https://img.shields.io/badge/Portfolio-yogitakumari.vercel.app-4285F4?style=flat-square&logo=google-chrome&logoColor=white)](https://yogitakumari.vercel.app)
[![Instagram](https://img.shields.io/badge/Instagram-Art_Gallery-E4405F?style=flat-square&logo=instagram&logoColor=white)](https://www.instagram.com/my_graphites_grit)

---

## License

This project is **open source** and released under the **MIT License**. You are free to use, modify and distribute it with attribution.

---

<p align="center">
  <i>Made with excellence🤍 built for anyone who wants fairer price hints from what buyers actually see and read in a listing.</i><br />
  <sub><a href="https://github.com/yogitaranwa">Yogita Kumari</a></sub>
</p>

</div>
