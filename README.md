# Vision Language Model Based Product Valuation

A machine learning project that predicts product prices using both **images** and **text descriptions** through a **dual model approach**, one using **manual feature extraction (OpenCV + Word2Vec + Random Forest)** and another using **CLIP based multimodal embeddings**.  
The system demonstrates how combining visual and textual cues improves price prediction accuracy in real world e-commerce data.

---

## Features
-  Extracts image features using **OpenCV** (color, texture, edge details).  
-  Generates text embeddings using **Word2Vec** for semantic representation.  
-  Combines image and text features for **multimodal learning**.  
-  Implements **CLIP (Contrastive Language Image Pretraining)** for advanced feature extraction.  
-  Built with a **Flask based web interface** allowing users to upload product images and descriptions for instant price prediction.  

---

## System Overview
Two models were developed and compared:

| Version | Model Details | SMAPE (Validation) |
|----------|----------------|--------------------|
| **Manual Feature Fusion** | OpenCV + Word2Vec + Random Forest | **70.69%** |
| **CLIP-based Multimodal Model** | CLIP (OpenAI) + Random Forest | **66.95%** |

Lower SMAPE indicates better performance showing that the CLIP model provides more accurate and balanced predictions.

---

## Tech Stack

**Programming Language:** Python  
**Frameworks & Libraries:**  
- **Machine Learning:** scikit-learn, numpy, pandas, joblib  
- **Computer Vision:** OpenCV, PIL  
- **Text Processing:** gensim (Word2Vec), re  
- **Multimodal Learning:** CLIP (OpenAI), torch  
- **Web Framework:** Flask  
- **Visualization:** matplotlib, tqdm  
- **Frontend:** HTML, CSS  

---

## Model Workflow

1. **Dataset Collection:**  
   ~25,000 Amazon product samples (images, text, and prices) from a Kaggle dataset.  

2. **Data Preprocessing:**  
   - Images resized and normalized using OpenCV.  
   - Text cleaned, tokenized, and vectorized using Word2Vec.  

3. **Feature Extraction:**  
   - Manual Model: Extracted 15 handcrafted image features + 100-d Word2Vec text features.  
   - CLIP Model: Generated 512-d embeddings each for image and text.  

4. **Model Training:**  
   - Used **Random Forest Regressor** for regression tasks.  
   - Evaluated with **SMAPE (Symmetric Mean Absolute Percentage Error)** for fair comparison.  

5. **Web Integration:**  
   - Flask app where users upload image + description → system predicts prices from both models.

---

## Evaluation Metric

### **SMAPE Formula**
<p align="center">
  <b>Symmetric Mean Absolute Percentage Error (SMAPE)</b><br><br>
  <img src="https://latex.codecogs.com/svg.image?\color{white}\text{SMAPE}=\frac{100}{n}\sum_{i=1}^{n}\frac{|\hat{y_i}-y_i|}{(|\hat{y_i}|+|y_i|)/2}" alt="SMAPE formula"/>
</p>

**Where:**  
- \( y_i \): Actual price  
- \( {ŷ_i} \): Predicted price  
- \( n \): Total number of samples  

---

## Results and Insights
- Both models performed consistently well on real world data.  
- The **manual fusion model** achieved a **SMAPE of 70.69%**, showing strong performance with handcrafted features.  
- The **CLIP-based model** achieved **66.95% SMAPE**, proving the benefit of multimodal embeddings.  
- The comparison highlights that even traditional feature engineering can yield reliable results when well designed.  

---

## Future Improvements  
- Implement **category-wise modeling** for better specialization.  
- Add **continuous learning** to improve predictions over time.  
- Deploy as a **public web tool or API** for real world e-commerce integration.  

