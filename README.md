# 🌍 IUCN Species Population Trend Prediction

Ứng dụng dự đoán xu hướng quần thể loài sử dụng **LightGBM + TF-IDF**.

## 📊 Model Info
- **Algorithm:** LightGBM + TF-IDF (3000 features)
- **Accuracy:** ~94%
- **Features:** 8 numeric + 3000 text features = 3008 total

## 🚀 Chạy Local

### 1. Cài đặt dependencies
```bash
pip install -r requirements.txt
```

### 2. Tải model files
⚠️ **Model files không có trên GitHub** (quá lớn - 63 MB).

Cần download 2 files từ Kaggle hoặc HuggingFace:
- `FINAL_MODEL_LightGBM_TFIDF.pkl` (~63 MB)
- `tfidf_vectorizer.pkl` (~97 KB)

Đặt vào folder `hf-space/`.

### 3. Chạy app
```bash
streamlit run app.py
```

Mở trình duyệt: http://localhost:8501

## 📁 File Structure
```
hf-space/
├── app.py                              # Streamlit web app
├── requirements.txt                     # Dependencies
├── runtime.txt                          # Python version
├── FINAL_MODEL_LightGBM_TFIDF.pkl      # Model (cần download)
├── tfidf_vectorizer.pkl                # Vectorizer (cần download)
└── .gitignore
```

## 🌐 Deploy lên HuggingFace Spaces

1. Tạo Space mới tại: https://huggingface.co/spaces
2. Chọn SDK: **Streamlit**
3. Upload các files:
   - `app.py`
   - `requirements.txt`
   - `runtime.txt`
   - `FINAL_MODEL_LightGBM_TFIDF.pkl`
   - `tfidf_vectorizer.pkl`

## 📝 8 Numeric Features
1. Depth Lower (m)
2. Generation Length (years)
3. Mature Individuals
4. Number of Countries
5. Threat Description Length
6. Is Terrestrial (binary)
7. Is Marine (binary)
8. Is Freshwater (binary)

## 🔬 Training
Model được train trên **9,942 mẫu** IUCN species data với:
- Optuna hyperparameter tuning
- 3-Fold StratifiedKFold CV
- SMOTE for class imbalance

---
**Model:** LightGBM | **Framework:** Streamlit | **Deployment:** HuggingFace Spaces
