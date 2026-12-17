%%writefile /content/gh_repo/README.md
# 🌿 AI-Based Plant Disease Detection (Calibrated CNN + Grad-CAM + Botanical Fallback)

An end-to-end Deep Learning application that identifies plant diseases from leaf images using **PyTorch**, a **Custom CNN** baseline, fine-tuned **MobileNetV2 Transfer Learning**, **Temperature Calibration**, **Multi-Signal Out-of-Distribution (OOD) Rejection**, **Grad-CAM Visual Explainability**, and a **Gemini Vision Botanical API** fallback inside a **Streamlit** web interface.

---

## ✨ Key Features

- **Cascaded Hybrid Architecture:**
  - **Fast Path (MobileNetV2):** Handles the 38 supported PlantVillage crop & disease classes locally in milliseconds with no external API cost.
  - **Botanical API Fallback (Gemini Vision):** When an image fails OOD checks (e.g., an unsupported plant like *Aloe Vera* or an outdoor field photo), the CNN rejects the closed-set disease guess and routes to the Botanical API for species identification, botanical context, and care guidance.
- **Confidence Calibration & Multi-Signal OOD Rejection:**
  - Replaces raw softmax thresholding with **Temperature Scaling (`T = 0.8415`)** plus **4 OOD checks**:
    1. Calibrated Max Probability
    2. Normalized Prediction Entropy
    3. Free Energy Score
    4. Cosine Similarity against 38 learned class feature centroids
- **Grad-CAM Explainability:** Overlays a class activation heatmap on the uploaded leaf image so users can see the exact spots and lesions driving the CNN's prediction.
- **Secure Deployment:** API keys are read strictly from server environment variables / Streamlit Secrets — never exposed in the UI.

---

## 🔄 System Pipeline

```text
Leaf Image Upload
   │
   ▼
Preprocessing (RGB convert, 224×224 Resize, ImageNet Normalize)
   │
   ▼
MobileNetV2 Baseline CNN + Grad-CAM Heatmap
   │
   ▼
Temperature Scaling (T = 0.8415) + 4-Signal OOD Check
   ├── PASS (Known Crop) ──────▶ Plant, Disease, Health Status, Confidence, Info & Care
   └── FAIL (Unknown / OOD) ───▶ Reject CNN Disease Guess ──▶ Botanical API (Species ID & Info)
```

---

## 📊 Dataset

- **Source:** PlantVillage (`abdallahalidev/plantvillage-dataset`, `color` RGB subset)
- **Total Images:** `54,305` (`256 × 256`, mixed `RGB` & `RGBA` standardized to `RGB`)
- **Classes:** `38` classes across `14` crops (*Apple, Blueberry, Cherry, Corn, Grape, Orange, Peach, Bell Pepper, Potato, Raspberry, Soybean, Squash, Strawberry, Tomato*)
- **Stratified Split (70% / 15% / 15%, 0 overlapping files):**
  - **Train:** `38,013` images
  - **Validation:** `8,146` images
  - **Test:** `8,146` images

---

## 📈 Model Evaluation & Comparison

### 1. Baseline Benchmark (Locked 8,146-Image Test Set)

| Model | Epochs | Test Accuracy | Precision (Macro) | Recall (Macro) | F1-Score (Macro) | F1-Score (Weighted) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Model 1: Custom CNN (From Scratch)** | 8 | `96.88%` | `95.95%` | `95.07%` | `95.37%` | `96.86%` |
| **Model 2: MobileNetV2 (Transfer Learning + Fine-Tuning)** | **6** | **`98.98%`** | **`98.66%`** | **`98.28%`** | **`98.44%`** | **`98.97%`** |

### 2. Calibration & Detailed Evaluation Metrics

- **Validation Temperature Scaling (`T = 0.8415`):** Reduced Validation Expected Calibration Error (`ECE`) from `0.00350` to **`0.00159`**.
- **Detailed Test Metrics (Calibrated Run):**
  - **Custom CNN (Baseline):** Accuracy `97.54%` | Balanced Acc `96.23%` | Top-3 `99.84%` | Top-5 `99.93%` | Macro F1 `96.48%` | Kappa `0.9742` | MCC `0.9743` | Macro ROC-AUC `99.96%` | ECE `0.00545` | Brier `0.03741`
  - **MobileNetV2 (`T = 0.8415`):** Accuracy **`99.18%`** | Balanced Acc **`98.73%`** | Top-3 **`99.96%`** | Top-5 **`99.99%`** | Macro F1 **`98.86%`** | Kappa **`0.9914`** | MCC **`0.9914`** | Macro ROC-AUC **`100.00%`** | ECE **`0.00229`** | Brier **`0.01174`**

> **Key Takeaway:** Transfer learning with MobileNetV2 (3 frozen head epochs + 3 fine-tuned top-block epochs at `lr=1e-4`) outperformed the from-scratch CNN across every metric—especially **Macro F1** (`+3.07%` on the baseline split), proving pretrained representations substantially boost performance on minority disease classes.

---

## 📁 Project Structure

```text
plant-disease-detection/
├── models/
│   ├── best_mobilenet_model.pth    # Fine-tuned MobileNetV2 weights
│   └── calibration.json            # Fitted Temperature (T=0.8415), OOD thresholds & centroids
├── notebooks/
│   └── ...                         # Colab/Jupyter EDA, training, calibration & evaluation
├── src/                            # Modular Python source (dataset, model, calibration, gradcam, eval, predict)
├── app.py                          # Streamlit web application
├── requirements.txt                # Runtime dependencies for Streamlit Cloud
└── README.md
```

---

## 🚀 Running Locally or on Streamlit Cloud

### Run Locally
```bash
git clone https://github.com/priyankchaurasiya539/Plant-Disease-Detection.git
cd Plant-Disease-Detection
pip install -r requirements.txt

# Optional: enable Botanical API fallback for unknown plants
export GEMINI_API_KEY="your-gemini-api-key"   # PowerShell: $env:GEMINI_API_KEY="your-gemini-api-key"

streamlit run app.py
```

### Deploy on Streamlit Community Cloud
1. Connect `priyankchaurasiya539/Plant-Disease-Detection` (`main` branch, `app.py`).
2. Add your secret in **App Settings → Secrets**:
   ```toml
   GEMINI_API_KEY = "your-gemini-api-key"
   ```

---

## ⚠️ Disclaimer

Predictions are generated by AI models trained primarily on laboratory-style leaf photographs (PlantVillage) with a Botanical Vision API fallback for unfamiliar species. Always confirm diagnoses and chemical/biological treatments with a qualified agricultural expert.
