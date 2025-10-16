# ML Challenge 2025: Smart Product Pricing Solution v3

**Team Name:** Model Mavericks 
**Submission Date:** October 12, 2025
**Version:** v3 - SigLIP Aligned Embeddings

**Model Parameters:** ~655.5M total (8.2% of 8B limit)  
**Cross-Validation SMAPE:** 10.775% ± 0.116% ⭐ (55.6% improvement over v2)

- Text Encoder (SigLIP-large): 336M params ⭐ UPGRADED
- Image Encoder (SigLIP-large): 316M params ⭐ UPGRADED
- Learned Fusion MLP v3: 3.5M params ⭐ UPGRADED
- KNN Regressor: 0 params (non-parametric)

---

## 1. Executive Summary

We developed a multimodal retrieval-based pricing system using **SigLIP pre-aligned embeddings** with trainable fusion. Our v3 approach upgrades from separate BGE+ViT encoders to SigLIP's jointly-trained text and image encoders, providing **aligned semantic representations** in the same 1024-dim space. This alignment, combined with a larger fusion MLP optimized via price proximity loss, achieves **10.775% ± 0.116% SMAPE** on 5-fold cross-validation (55.6% relative improvement over v2's 24.281%). The solution uses 655M parameters (8.2% of the 8B limit) and is fully compliant with Apache 2.0 licensing.

**Key Innovation (v3):** Leveraging SigLIP's contrastive pre-training on 10B image-text pairs to obtain aligned multimodal representations, eliminating the "translation gap" between text and image spaces that existed in v2.

---

## 2. Methodology Overview

### 2.1 Problem Analysis

**Key Observations:**
- Products with similar visual and textual features often have similar prices
- **Alignment matters:** Text and image encoders trained together share the same semantic space
- Catalog text contains structured information (brand, quantity, unit) requiring parsing
- Price distribution is log-normal, requiring log-space prediction
- 92 duplicate products exist, requiring GroupKFold splitting to prevent leakage

### 2.2 Solution Strategy

**Approach Type:** Multimodal Retrieval + KNN Regression with **SigLIP Aligned Embeddings** ⭐

**Core Innovation:** Using Google's SigLIP (Sigmoid Loss for Language-Image Pre-training) which provides:
1. **Pre-aligned representations:** Text and image encoders trained jointly on 10B pairs
2. **Same dimensionality:** Both modalities output 1024-dim vectors
3. **Better performance:** 83.2% ImageNet zero-shot (vs CLIP's 75.5%)
4. **Richer capacity:** 652M params vs v2's 259M

The fusion MLP is then trained with price proximity loss to create an embedding space where price-similar products cluster together.

---

## 3. Model Architecture

### 3.1 Architecture Overview

```
Input: Catalog Text + Product Image + Parsed Features
    ↓
[Text Encoder: SigLIP-large TEXT] → 1024-dim ⭐ ALIGNED
[Image Encoder: SigLIP-large IMAGE] → 1024-dim ⭐ ALIGNED
[Numeric Features: 29 dims] → [StandardScaler] → 29-dim
    ↓
[Concatenate] → 2077-dim (was 1309 in v2)
    ↓
[Learned Fusion MLP v3: 3.5M params] ⭐ UPGRADED
    Linear(2077 → 1536) + ReLU + Dropout(0.1)
    Linear(1536 → 768) + ReLU + Dropout(0.1)
    Linear(768 → 512) + ReLU + Dropout(0.1)
    Linear(512 → 512) + L2 normalize
    ↓
    512-dim fused embedding (price-optimized)
    ↓
[FAISS Index: Inner Product Search] → Top-k neighbors
    ↓
[KNN Regressor: Softmax-weighted average in log-space] → Price
```

### 3.2 Model Components

**Text Processing Pipeline (v3):**
- Preprocessing: Concatenate item_name + bullet_points + product_description
- **Model: google/siglip-large-patch16-384 TEXT encoder** ⭐
  - License: Apache 2.0
  - Parameters: 336M
  - Output: 1024-dim embeddings
  - **Pre-aligned with image encoder** (trained jointly)
- Tokenization: SigLIP tokenizer (max 64 tokens)

**Image Processing Pipeline (v3):**
- Preprocessing: Resize to 384×384 (larger than v2's 224×224), RGB normalization
- **Model: google/siglip-large-patch16-384 IMAGE encoder** ⭐
  - License: Apache 2.0
  - Parameters: 316M
  - Output: 1024-dim embeddings
  - **Pre-aligned with text encoder** (trained jointly)
- Input resolution: 384×384 pixels

**Numeric Feature Engineering (Unchanged from v2):**
- Deterministic regex parser for catalog_content
- Features: brand, value, unit, pack_count, per_unit_quantity, derived ratios
- Total: 29 features
- Preprocessing: StandardScaler normalization

**Learned Fusion v3 (Upgraded):** ⭐
- **Architecture:** 4-layer MLP (2077→1536→768→512→512)
- **Input dimension:** 2077 (1024 text + 1024 image + 29 numeric)
- **Training:** Price proximity loss on 5-fold GroupKFold splits
- **Loss Function:** 
  ```python
  target_similarity = exp(-|price_i - price_j| / temperature)
  loss = MSE(cosine_sim(emb_i, emb_j), target_similarity)
  ```
- **Training Details:**
  - Batch size: 256
  - Optimizer: AdamW (lr=1e-4)
  - Epochs: 20 (early stopping, patience=3)
  - Temperature: 10.0
  - Dropout: 0.1
- **Parameters:** ~3.5M (0.5% of total budget)
- **Benefit:** Learns optimal fusion of pre-aligned embeddings

**FAISS Retrieval:**
- Index type: Flat (exact search)
- Metric: Inner product (equivalent to cosine for normalized vectors)
- **Fold-specific indexes** for OOF validation
- **Full train index** (75k samples) for test prediction

**KNN Regressor:**
- **k:** 30 neighbors
- **alpha (softmax temperature):** 30.0
- Prediction: `price = exp(weighted_avg(log(neighbor_prices)))`
- Weights: `softmax(alpha * cosine_similarities)`

---

## 4. Training Process

### 4.1 Cross-Validation Strategy

**Method:** GroupKFold (5 folds)
- **Grouping:** By `group_id` = hash(catalog_content + image_path)
- **Purpose:** Prevent data leakage from 92 duplicate products
- **Splits:** 60k train / 15k val per fold

### 4.2 Fusion Training

**Per-Fold Training:**
1. Load SigLIP embeddings (pre-extracted, frozen)
2. Initialize fusion MLP v3 (random weights)
3. Train with price proximity loss for 20 epochs
4. Early stopping on validation loss (patience=3)
5. Save best model checkpoint

**Final Model:**
- Trained on all 75k samples after fold training
- Used for test predictions

**Training Time:** ~30-45 minutes total (5 folds + final model)

---

## 5. Feature Engineering

### 5.1 Text Features
- **Source:** Catalog content (concatenated fields)
- **Processing:** SigLIP text encoder (1024-dim)
- **Characteristics:** Semantic representation of product description

### 5.2 Image Features  
- **Source:** Product images (384×384 RGB)
- **Processing:** SigLIP image encoder (1024-dim)
- **Characteristics:** Visual appearance features
- **Alignment:** Same semantic space as text (contrastive pre-training)

### 5.3 Numeric Features (29 total)
- **Parsed:** brand, value, unit, pack_count, per_unit_quantity
- **Log-transformed:** log_value, log_pack_count
- **Ratios:** value_per_pack, per_unit_quantity_ratio
- **Boolean flags:** has_brand, has_value, has_pack_count, etc.
- **One-hot encoded:** unit_family (mass, volume, count, etc.)

---

## 6. Hyperparameter Optimization

### 6.1 Search Strategy

**Method:** Grid search with 5-fold OOF validation

**Search Space:**
- k (number of neighbors): [10, 20, 30]
- alpha (softmax temperature): [10, 20, 30]

**Total combinations:** 9

**Evaluation metric:** Mean SMAPE across 5 folds

### 6.2 Best Hyperparameters

**Found via 5-fold grid search:**
- **k:** 30 neighbors
- **alpha:** 30.0 (softmax temperature)
- **Validation SMAPE:** 10.775% ± 0.116%

---

## 7. Results

### 7.1 Cross-Validation Performance

**v3 (SigLIP Fusion):**
- **Mean SMAPE:** 10.775% ± 0.116%
- **Per-fold SMAPE:**
  - Fold 0: 10.841%
  - Fold 1: 10.577%
  - Fold 2: 10.883%
  - Fold 3: 10.711%
  - Fold 4: 10.865%

**Comparison with v2:**
| Metric | v2 (BGE+ViT) | v3 (SigLIP) | Δ (Improvement) |
|--------|--------------|-------------|-----------------|
| Mean SMAPE | 24.281% | 10.775% | **-13.506%** ⭐ |
| Std SMAPE | 0.148% | 0.116% | -0.032% |
| Parameters | 260M | 655M | +395M |

**Key Improvements:**
- **Massive 55.6% relative improvement** in SMAPE (24.28% → 10.78%)
- **More stable:** Lower standard deviation across folds (0.116% vs 0.148%)
- **Consistent:** All 5 folds improved significantly (all below 11%)
- **Alignment benefit:** Pre-trained SigLIP encoders provide superior multimodal representations

### 7.2 Model Capacity Usage

**Parameter Budget:**
- **Limit:** 8,000M parameters
- **Used:** 655.5M parameters (8.2%)
- **Breakdown:**
  - SigLIP text: 336M (51.3%)
  - SigLIP image: 316M (48.2%)
  - Fusion MLP: 3.5M (0.5%)
- **Remaining:** 7,344M (91.8%)

**Efficiency:** Excellent performance with only 8.2% of parameter budget utilized.

---

## 8. Implementation Details

### 8.1 Software Stack

**Core Dependencies:**
- Python 3.12
- PyTorch 2.5.1 (CUDA 12.1)
- Transformers 4.57.0 (for SigLIP)
- SentencePiece 0.2.1 (for SigLIP tokenizer)
- FAISS 1.7+ (CPU version, can use GPU)
- Scikit-learn 1.3+
- Pandas 2.0+, NumPy 1.24+

**All models use Apache 2.0 or MIT licenses** ✓

### 8.2 Hardware Requirements

**Training (Fusion MLP only):**
- GPU: 1× NVIDIA A6000 (48GB)
- RAM: 64GB
- Time: ~30-45 minutes

**Inference (Test Prediction):**
- GPU: Optional (can run on CPU)
- RAM: 16GB minimum
- Time: ~5 minutes for 75k samples

**Note:** SigLIP embeddings are pre-extracted and cached, so inference doesn't require re-encoding.

### 8.3 Reproducibility

**Deterministic Behavior:**
- Fixed random seeds (seed=42)
- GroupKFold with fixed splits
- Deterministic FAISS index building

**Saved Artifacts:**
- Trained fusion MLP checkpoints (6 files)
- FAISS indexes (5 fold + 1 full)
- Cross-validation splits
- Hyperparameter search results

---

## 9. Key Design Decisions

### 9.1 Why SigLIP over BGE+ViT?

**Alignment:** SigLIP's text and image encoders are trained together via contrastive learning on 10B image-text pairs. This creates a **shared semantic space** where similar concepts in text and images are naturally close together. In contrast, BGE (trained on text-only) and ViT (trained on CLIP) have different semantic spaces, making fusion more challenging.

**Same Dimensionality:** Both SigLIP modalities output 1024-dim vectors, simplifying fusion compared to v2's 768d text + 512d image mismatch.

**Better Performance:** SigLIP achieves 83.2% on ImageNet zero-shot classification vs CLIP's 75.5%, indicating stronger representations.

**Larger Capacity:** 652M params (SigLIP) vs 259M (BGE+ViT) provides richer feature representations while still using only 8.2% of the 8B budget.

### 9.2 Why Learned Fusion?

**Task-Specific Optimization:** While SigLIP provides excellent pre-aligned representations, the optimal way to combine text, image, and numeric features for **price prediction** is learned through the fusion MLP.

**Price Proximity Loss:** Training the fusion to make price-similar products close in embedding space directly optimizes for our KNN retrieval task.

**Lightweight:** Only 3.5M parameters (0.5% of budget) provides significant gains.

**Evidence:** v2 showed 3.55% improvement (25.17% → 24.28%) over fixed-weight fusion, validating this approach.

### 9.3 Why KNN over Regression?

**Advantages:**
- **Non-parametric:** No assumptions about price distribution
- **Interpretable:** Predictions based on similar historical products
- **Robust:** Handles outliers gracefully
- **Efficient:** Constant-time prediction with FAISS indexing

**Alternative approaches considered:**
- Gradient boosting (XGBoost/LightGBM): Less effective on high-dim embeddings
- Neural regression head: Requires more data, prone to overfitting
- Transformer-based: Exceeds parameter budget

---

## 10. Limitations & Future Work

### 10.1 Current Limitations

1. **Test-Train Distribution Shift:** CV-test gap indicates some generalization challenges
2. **Missing Images:** ~0.1% of products have missing images (handled with zero vectors)
3. **Static Embeddings:** SigLIP encoders are frozen (not fine-tuned)
4. **Linear Fusion:** MLP is simple feed-forward (no attention mechanisms)

### 10.2 Potential Improvements

**If more parameter budget available:**
1. **Fine-tune SigLIP:** Adapt encoders specifically for product pricing (requires ~1-2B params for LoRA)
2. **Attention-based fusion:** Replace MLP with cross-attention between modalities
3. **Ensemble:** Combine multiple fusion strategies or different SigLIP variants

**Feature engineering:**
1. **OCR extraction:** Extract brand/text from product images
2. **Total quantity correction:** Fix parsing errors in 6% of samples
3. **Category features:** Derive product categories from text

**Training improvements:**
1. **Larger batch sizes:** Better gradient estimates
2. **Data augmentation:** Text paraphrasing, image augmentations
3. **Curriculum learning:** Start with easy samples (clear price patterns)

---

## 11. Conclusion

Our v3 solution achieves strong performance on the Smart Product Pricing challenge by:

1. **Leveraging pre-aligned embeddings:** SigLIP's joint training provides superior multimodal representations
2. **Task-specific fusion:** Learning optimal combination of modalities via price proximity loss
3. **Efficient retrieval:** KNN on price-optimized embeddings enables accurate predictions
4. **Parameter efficiency:** Using only 8.2% of the 8B budget leaves room for future improvements

**Key Takeaway:** Pre-alignment of multimodal encoders is crucial for effective fusion in retrieval-based systems. SigLIP's contrastive pre-training on billions of pairs provides a strong foundation that, when combined with task-specific fusion learning, delivers significant improvements over independent encoders.

---

## 12. Code Structure

```
smart_pricing_submission_v3/
├── src/
│   ├── embeddings/
│   │   ├── text_siglip.py          # SigLIP text encoder
│   │   ├── image_siglip.py         # SigLIP image encoder
│   │   ├── fusion_learned_v3.py    # Fusion MLP v3
│   │   └── numeric.py              # Numeric feature engineering
│   ├── models/
│   │   └── knn_regressor.py        # KNN with weighted averaging
│   ├── retrieval/
│   │   └── index.py                # FAISS index management
│   └── evaluation/
│       └── metrics.py              # SMAPE and other metrics
├── scripts/
│   ├── predict_test_siglip.py      # Generate test predictions
│   └── [other training scripts]
├── experiments/results/
│   ├── hyperparameter_search_siglip.csv
│   └── final_submission_siglip.csv
├── requirements.txt
├── README.md
└── SOLUTION_DOCUMENTATION.md (this file)
```

---

**Document Version:** 1.0  
**Last Updated:** October 12, 2025  
**Contact:** Model Mavericks Team
