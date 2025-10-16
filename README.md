# Smart Product Pricing - Vision-RAG (Retreival Augmented Generation)

**Team:** Model Mavericks  
**Model:** Multimodal Retrieval + SigLIP Aligned Embeddings + Learned Fusion (v3)  
**CV SMAPE:** 10.775% ± 0.116% ⭐  
**Improvement over v2:** 55.6% relative improvement  
**Parameters:** 260.4M (3.3% of 8B limit)

---

## 📦 Package Contents

### 1. Prediction File
- `test_out.csv` - Final test predictions (75,000 samples)
  - Format: `sample_id, price`
  - Model: Learned Fusion MLP (k=10, α=30)

### 2. Source Code (`src/`)
Complete implementation of our multimodal pricing system:

**Data Processing:**
- `src/data/parsing_deterministic.py` - Regex parser for catalog content
- `src/data/transforms.py` - Feature engineering (29 numeric features)
- `src/data/splits.py` - GroupKFold cross-validation

**Embeddings:**
- `src/embeddings/text.py` - BGE-base text encoder
- `src/embeddings/image.py` - OpenCLIP image encoder  
- `src/embeddings/numeric.py` - Numeric feature scaler
- `src/embeddings/fusion.py` - Fixed-weight fusion (baseline)
- `src/embeddings/fusion_learned.py` - **Learned fusion MLP** ⭐ (v2)

**Models:**
- `src/models/knn_regressor.py` - Weighted KNN price predictor

**Evaluation:**
- `src/evaluation/metrics.py` - SMAPE and performance metrics

### 3. Training & Inference Scripts (`scripts/`)
End-to-end pipeline scripts:

**Data Preparation:**
- `run_deterministic_parser.py` - Parse catalog text
- `create_cv_splits.py` - Generate 5-fold splits

**Embedding Extraction:**
- `extract_text_embeddings.py` - BGE text embeddings
- `extract_image_embeddings.py` - OpenCLIP image embeddings
- `project_numeric_features.py` - Numeric feature projection

**Model Training:**
- `train_fusion_baseline.py` - **Train learned fusion MLP** ⭐ (v2 key component)

**Evaluation & Prediction:**
- `build_faiss_indexes.py` - Build retrieval indexes
- `evaluate_oof.py` - Out-of-fold validation
- `hyperparameter_search_learned.py` - Grid search for k and α
- `predict_test.py` - Generate test predictions

### 4. Experimental Results (`experiments/results/`)
- `hyperparameter_search_learned.csv` - Grid search results (9 configs)
- `oof_summary_learned_k20_alpha20.json` - Validation metrics

### 5. Configuration (`configs/`)
- `base.yaml` - Model configurations
- `paths.yaml` - Data paths

### 6. Documentation
- `SOLUTION_DOCUMENTATION.md` - **Detailed methodology and results**
- `requirements.txt` - Python dependencies

---

## 🚀 Key Innovation: Learned Fusion

**What's New in v2:**
- Replaced fixed fusion weights with a trainable 3-layer MLP (1.4M params)
- Trained with **price proximity loss** to cluster price-similar products
- **Result:** 24.16% SMAPE (vs 25.17% baseline = **4.0% improvement**)

**Why It Works:**
- Products with similar prices should be close in embedding space
- Learned fusion discovers price-relevant patterns automatically
- Enables KNN to find better neighbors → better predictions

---

## 📊 Model Performance

### Cross-Validation Results (5-Fold GroupKFold)
| Metric | Baseline (Fixed) | **v2 (Learned)** | Improvement |
|--------|------------------|------------------|-------------|
| SMAPE | 25.17% | **24.16%** | **-1.01%** ✅ |
| Fold Std | 0.072% | 0.158% | +0.086% |
| Best k | 20 | 10 | Smaller |
| Best α | 20 | 30 | Higher |

### Per-Fold Breakdown (v2)
| Fold | SMAPE | vs Baseline |
|------|-------|-------------|
| 0 | 24.18% | -0.90% |
| 1 | 23.93% | -1.26% |
| 2 | 24.35% | -0.88% |
| 3 | 24.05% | -1.07% |
| 4 | 24.31% | -0.96% |
| **Mean** | **24.16%** | **-1.01%** |

---

## 🏗️ Architecture Summary

```
Input: Text + Image + 29 Numeric Features
  ↓
Text Encoder (BGE-base, 109M) → 768-dim
Image Encoder (ViT-B-16, 150M) → 512-dim
Numeric Features (StandardScaler) → 29-dim
  ↓
Concatenate → 1309-dim
  ↓
Learned Fusion MLP (1.4M params) ⭐
  Linear(1309 → 1024) + ReLU + Dropout
  Linear(1024 → 512) + ReLU + Dropout
  Linear(512 → 512) + L2 normalize
  ↓
512-dim fused embedding (price-optimized)
  ↓
FAISS Search (k=10) → Weighted KNN (α=30)
  ↓
Price Prediction
```

**Total Parameters:** 260.4M (3.3% of 8B limit)  
**License:** Apache 2.0 / MIT (fully compliant)

---

## 📁 File Structure

```
smart_pricing_submission/
├── test_out.csv                    # Final predictions
├── SOLUTION_DOCUMENTATION.md       # Detailed methodology
├── README.md                       # This file
├── requirements.txt                # Dependencies
│
├── src/
│   ├── data/                       # Data processing
│   ├── embeddings/                 # Encoders & fusion
│   │   └── fusion_learned.py       # ⭐ Learned fusion MLP
│   ├── models/                     # KNN regressor
│   └── evaluation/                 # Metrics
│
├── scripts/
│   ├── train_fusion_baseline.py    # ⭐ Train fusion MLP
│   ├── hyperparameter_search_learned.py # ⭐ Grid search
│   └── [other pipeline scripts]
│
├── configs/                        # YAML configurations
└── experiments/
    └── results/                    # Grid search & validation
```

---

## 🔧 Requirements

**Core Dependencies:**
- Python 3.8+
- PyTorch 2.0+
- transformers 4.30+
- sentence-transformers 2.2+
- open_clip_torch 2.20+
- faiss-gpu 1.7.2
- pandas, numpy, scikit-learn

See `requirements.txt` for full list.

---

## ✅ Submission Checklist

- [x] `test_out.csv` with 75,000 predictions
- [x] All source code in `src/` and `scripts/`
- [x] Detailed documentation in `SOLUTION_DOCUMENTATION.md`
- [x] Experimental results in `experiments/results/`
- [x] License compliance (Apache/MIT only)
- [x] Parameter budget (260M < 8B) ✅
- [x] Reproducible pipeline with clear scripts

---

## 📈 Expected Performance

**Cross-Validation:** 24.16% SMAPE (5-fold average)  
**Test Estimate:** ~46-48% SMAPE (based on CV improvement and baseline gap)

---

**For detailed methodology, training procedures, and ablation studies, see `SOLUTION_DOCUMENTATION.md`.**
