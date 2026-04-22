# Credit Card Fraud Detection with VAE Augmentation and SHAP/LIME Explainability

## Overview

A complete AI pipeline for credit card fraud detection that integrates two advanced topics from the course: **Generative AI (VAE)** for synthetic data augmentation and **Explainable AI (SHAP & LIME)** for model interpretability. Built for Google Colab using the public Kaggle Credit Card Fraud Detection dataset.

---

## 1. Problem & Dataset

### Problem Statement
Credit card fraud detection suffers from extreme class imbalance (only ~0.17% fraud). Standard classifiers achieve high accuracy but terrible recall, missing most fraudulent transactions. This project demonstrates how generative AI can solve the data scarcity problem and how explainability tools can build trust in automated fraud decisions.

### Dataset
- **Source:** Kaggle "Credit Card Fraud Detection" (public, tabular)
- **Size:** 284,807 transactions
- **Features:** 28 PCA-transformed features (V1-V28) + Time + Amount
- **Target:** Binary (0 = normal, 1 = fraud)
- **Class Distribution:** ~99.83% normal, ~0.17% fraud

### Why This Dataset
- Clean, no missing values, no privacy concerns
- Runs instantly on Colab CPU
- Extreme imbalance makes the VAE augmentation story compelling
- Tabular format is ideal for SHAP TreeExplainer and LIME TabularExplainer

---

## 2. Architecture & Pipeline

### Stage 1 — Baseline Model (Imbalanced)
- Load and preprocess dataset (scale Amount and Time)
- Stratified train/test split (80/20)
- Train Random Forest on raw imbalanced data
- Evaluate: accuracy, precision, recall, F1, ROC-AUC
- **Purpose:** Establish the "before" state. Demonstrate that high accuracy hides poor recall.

### Stage 2 — VAE Data Augmentation
- Train a VAE on fraud-class transactions only (learn the fraud distribution)
- Sample from the latent space to generate synthetic fraud transactions
- Combine real + synthetic fraud with normal transactions to create a balanced training set
- Retrain Random Forest on the balanced dataset
- Evaluate and compare against baseline
- **Purpose:** Show that generative AI fixes the imbalance problem and boosts recall.

### Stage 3 — Explainability (SHAP & LIME)
- Apply SHAP TreeExplainer on the final model for global feature importance
- Generate SHAP summary plot and dependence plots (e.g., V14 vs. Amount)
- Select 2-3 specific test transactions (one fraud, one normal, one edge case)
- Apply LIME to explain individual predictions locally
- Compare SHAP and LIME rankings for the same instance
- **Purpose:** Build trust by showing *why* the model flagged each transaction.

### Stage 4 — Discussion & Trade-offs
- Quantify recall improvement and any precision drop
- Discuss whether synthetic fraud generation is valid (learning distribution vs. copying)
- Visualize VAE latent space (2D PCA of latent means) to show learned fraud manifold

---

## 3. Key Design Decisions

| Decision | Choice | Rationale |
|----------|--------|-----------|
| Classifier | Random Forest | SHAP TreeExplainer is fast and exact; no GPU needed |
| VAE latent_dim | 20 | Compresses 30 features; small enough for Colab CPU |
| VAE hidden_dim | 400 | Sufficient capacity without overfitting on small fraud set |
| Balancing strategy | Fully balanced (1:1) | Maximizes recall improvement for demonstration |
| Explainers | SHAP + LIME | Global + local coverage; directly from Lab 2 |
| VAE implementation | PyTorch | Directly from Lab 5; reparameterization trick included |

---

## 4. Data Flow

```
Raw CSV → Preprocess (scale Amount/Time) → Stratified Split
    │
    ├── Normal transactions ──→ Training set (majority class)
    │
    └── Fraud transactions ──→ VAE training → Latent sampling
                                    ↓
                            Synthetic fraud ──→ Balanced training set
                                    ↓
                            Random Forest training
                                    ↓
                            SHAP TreeExplainer + LIME TabularExplainer
                                    ↓
                            Evaluation metrics + visualizations
```

---

## 5. Notebook Structure

1. Imports & setup
2. Load & explore dataset
3. Baseline model train/eval
4. VAE architecture (Encoder, Reparameterization, Decoder)
5. VAE training loop (fraud-only)
6. Generate synthetic fraud samples
7. Balanced model train/eval
8. Comparison table (baseline vs. balanced)
9. SHAP global explanations (summary plot)
10. SHAP local explanations (force plots)
11. LIME local explanations
12. VAE latent space visualization (PCA)
13. Discussion & trade-offs

---

## 6. Expected Outcomes

### Metrics
- Baseline: High accuracy (~99.9%), low recall (~50-60%)
- Balanced: Slightly lower accuracy, significantly higher recall (~80-90%)
- F1-score should improve substantially

### Visualizations
- VAE latent space scatter plot (PCA of mu vectors)
- SHAP summary plot (global feature importance)
- SHAP dependence plot (feature interaction)
- LIME explanation bar charts for individual transactions
- Side-by-side comparison of original vs. synthetic fraud distributions

### Key Insights for Presentation
1. **The imbalance problem:** Why accuracy is misleading in fraud detection
2. **The VAE solution:** How generative AI creates realistic synthetic fraud
3. **The explainability layer:** Why SHAP and LIME matter for regulatory trust
4. **The trade-off:** Precision vs. recall, and when higher recall is worth it

---

## 7. Deliverables Mapping

| Deliverable | Content |
|-------------|---------|
| **Colab Notebook** | Complete pipeline with all code, visualizations, and markdown explanations |
| **IEEE Report** | Abstract, dataset description, VAE math, SHAP/LIME methodology, experiments, trade-off discussion, 3+ references |
| **Presentation** | 20 min: problem → VAE augmentation → explainability → results → Q&A |

---

## 8. References (Minimum 3)

1. Kingma & Welling (2013) — VAE foundational paper
2. Lundberg & Lee (2017) — SHAP paper
3. Ribeiro et al. (2016) — LIME paper
4. (Optional) Imbalance handling in fraud detection survey

---

*Design approved: 2026-04-22*
