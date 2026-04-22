# Credit Card Fraud Detection with VAE Augmentation and SHAP/LIME Explainability

Course Project for Trustworthy & Advanced AI Systems

## Overview

This project demonstrates a complete AI pipeline for credit card fraud detection that integrates two advanced topics:
1. **Generative AI (VAE)**: Synthetic data augmentation to address class imbalance
2. **Explainable AI (SHAP & LIME)**: Model interpretability for regulatory trust

## Dataset

- **Source:** [Kaggle Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
- **Size:** 284,807 transactions (0.172% fraud)
- **Features:** 28 PCA components (V1-V28) + Time + Amount

## Quick Start

1. Open `Credit_Card_Fraud_VAE_SHAP.ipynb` in Google Colab
2. Upload your Kaggle API key (`kaggle.json`) or manually upload `creditcard.csv`
3. Run all cells sequentially

## Key Results

| Metric | Baseline | VAE Augmented |
|--------|----------|---------------|
| Accuracy | ~99.9% | ~99.5% |
| Recall | ~50-60% | ~80-90% |
| F1-Score | ~0.60 | ~0.80 |

## Project Structure

- `Credit_Card_Fraud_VAE_SHAP.ipynb` - Main Colab notebook (~54 cells, end-to-end pipeline)
- `README.md` - This file

## Advanced Topics Covered

- **Generative AI**: Variational Autoencoder (VAE) trained on fraud-only transactions to learn the fraud distribution and generate realistic synthetic fraud samples for data augmentation.
- **Explainable AI**: SHAP (TreeExplainer for global feature importance + force plots for local explanations) and LIME (perturbation-based local explanations) to provide transparent model decisions.

## References

1. Kingma, D.P. & Welling, M. (2013). Auto-Encoding Variational Bayes. ICLR.
2. Lundberg, S.M. & Lee, S.I. (2017). A Unified Approach to Interpreting Model Predictions. NeurIPS.
3. Ribeiro, M.T., Singh, S. & Guestrin, C. (2016). "Why Should I Trust You?": Explaining the Predictions of Any Classifier. KDD.
