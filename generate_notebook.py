#!/usr/bin/env python3
"""Generate the Credit Card Fraud VAE+SHAP notebook in lab style."""

import nbformat as nbf

# Create a new notebook
nb = nbf.v4.new_notebook()

cells = []

# ============================================================
# Cell 0: Title and TOC
# ============================================================
cells.append(nbf.v4.new_markdown_cell(
"""# Credit Card Fraud Detection with VAE Augmentation and SHAP/LIME Explainability

## Table of Contents

1. [Setup and Imports](#step-1)
2. [Dataset Loading and Exploration](#step-2)
3. [Data Preprocessing and Baseline Model](#step-3)
4. [VAE Architecture](#step-4)
5. [VAE Training on Fraud Data](#step-5)
6. [Generate Synthetic Fraud Data](#step-6)
7. [Balanced Model Training](#step-7)
8. [Model Comparison](#step-8)
9. [SHAP Global Explanations](#step-9)
10. [SHAP Local Explanations](#step-10)
11. [LIME Local Explanations](#step-11)
12. [VAE Latent Space Visualization](#step-12)
13. [Discussion and Trade-offs](#step-13)
14. [Lab Exercises](#exercises)
15. [Submission Instructions](#submission)

**Advanced Topics Covered:**
- Generative AI: Variational Autoencoder (VAE) for synthetic data augmentation
- Explainable AI: SHAP (global + local) and LIME (local) model interpretability
"""))

# ============================================================
# Cell 1: Runtime Information
# ============================================================
cells.append(nbf.v4.new_markdown_cell(
"""## Runtime Information

- **Platform:** Google Colab (CPU runtime sufficient)
- **Estimated Runtime:** 5-10 minutes for full pipeline
- **Memory Requirements:** ~2GB RAM
- **Key Dependencies:** torch, sklearn, shap, lime, pandas, matplotlib, seaborn
"""))

# ============================================================
# Cell 2: Lab Objectives
# ============================================================
cells.append(nbf.v4.new_markdown_cell(
"""## Lab Objectives

By the end of this lab, you will be able to:

1. Understand the challenges of class imbalance in fraud detection datasets.
2. Implement a Variational Autoencoder (VAE) to generate synthetic fraud data.
3. Train and compare baseline vs. balanced Random Forest models.
4. Use SHAP (TreeExplainer) for global and local feature importance explanations.
5. Use LIME for model-agnostic local explanations and compare with SHAP.
6. Visualize the VAE latent space to inspect learned representations.
"""))

# ============================================================
# Cell 3: Setup & Prerequisites
# ============================================================
cells.append(nbf.v4.new_markdown_cell(
"""## Setup & Prerequisites

Dataset: Kaggle Credit Card Fraud Detection (284,807 transactions, 0.172% fraud rate)

Libraries: `torch`, `sklearn`, `shap`, `lime`, `pandas`, `matplotlib`, `seaborn`

```bash
pip install torch shap lime pandas scikit-learn matplotlib seaborn
```

**Dataset Download Options:**
- **Option 1:** The notebook will auto-download via Kaggle API if `creditcard.csv` is not found.
- **Option 2:** Download `creditcard.csv` manually from Kaggle and place it in the working directory.
"""))

# ============================================================
# Cell 4: Step 1 - Setup and Imports
# ============================================================
cells.append(nbf.v4.new_code_cell(
"""# ============================================================
# Step 1: Setup and Imports
# ============================================================

# Standard libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, classification_report,
    confusion_matrix, precision_recall_curve,
    average_precision_score
)
import warnings
warnings.filterwarnings('ignore', category=UserWarning)
warnings.filterwarnings('ignore', category=FutureWarning)

# PyTorch for VAE
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

# Explainability
import shap
import lime
import lime.lime_tabular

# Set random seeds for reproducibility
np.random.seed(42)
torch.manual_seed(42)

# Plotting style
try:
    plt.style.use('seaborn-v0_8-darkgrid')
except OSError:
    plt.style.use('darkgrid')  # fallback for older seaborn
sns.set_palette("husl")

print("All imports successful.")"""))

# ============================================================
# Cell 5: Step 2 - Dataset Loading (markdown anchor)
# ============================================================
cells.append(nbf.v4.new_markdown_cell(
"""<a name="step-2"></a>
## Step 2: Dataset Loading and Exploration

### Dataset Download Options

**Option 1: Kaggle API / .env token** (recommended)
- If you have a `.env` file with Kaggle credentials, this notebook will load `KAGGLE_API` automatically.
- If the dataset is missing, it will attempt to install `kaggle` and download `creditcard.csv` directly.

**Option 2: Manual Upload**
- Download `creditcard.csv` from Kaggle manually
- Upload it using the file upload button in Jupyter/Colab
"""))

# ============================================================
# Cell 6: Step 2.1 - Dataset Download
# ============================================================
cells.append(nbf.v4.new_code_cell(
"""# ============================================================
# Step 2.1: Dataset Download
# ============================================================

import os
import sys
import subprocess
import shutil

DATA_FILE = 'creditcard.csv'

# Load optional Kaggle credentials from .env if present
def load_env_file(path='.env'):
    env = {}
    if not os.path.exists(path):
        return env
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            if '=' in line:
                key, value = line.split('=', 1)
                env[key.strip()] = value.strip().strip('"').strip("'")
    return env

env_vars = load_env_file('.env')
if 'KAGGLE_API' in env_vars:
    os.environ.setdefault('KAGGLE_KEY', env_vars['KAGGLE_API'])
    print('Loaded KAGGLE_API from .env into KAGGLE_KEY environment variable.')
if 'KAGGLE_USERNAME' in env_vars:
    os.environ.setdefault('KAGGLE_USERNAME', env_vars['KAGGLE_USERNAME'])
    print('Loaded KAGGLE_USERNAME from .env.')

# Ensure the dataset is available locally
if os.path.exists(DATA_FILE):
    print(f"Data file '{DATA_FILE}' found. Skipping download.")
else:
    print('Data file not found. Attempting to download from Kaggle...')
    kaggle_cmd = shutil.which('kaggle')
    if kaggle_cmd is None:
        print('Kaggle CLI not installed. Installing kaggle package...')
        subprocess.run([sys.executable, '-m', 'pip', 'install', 'kaggle'], check=True)
        # Try to find kaggle in common locations after pip install
        kaggle_cmd = shutil.which('kaggle')
        if kaggle_cmd is None:
            # Try common pip install locations
            for path in [os.path.expanduser('~/.local/bin/kaggle'),
                         os.path.join(sys.prefix, 'bin', 'kaggle'),
                         os.path.join(os.path.dirname(sys.executable), 'kaggle')]:
                if os.path.exists(path):
                    kaggle_cmd = path
                    break

    if kaggle_cmd is None:
        raise RuntimeError(
            'Kaggle CLI is not available after installation. '
            'Please download creditcard.csv manually from '
            'https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud'
        )

    download_cmd = [kaggle_cmd, 'datasets', 'download', '-d', 'mlg-ulb/creditcardfraud', '-p', '.', '--force', '--unzip']
    print('Running:', ' '.join(download_cmd))
    subprocess.run(download_cmd, check=True)

    if not os.path.exists(DATA_FILE):
        raise FileNotFoundError(
            f"Download completed but '{DATA_FILE}' not found. "
            "Please verify Kaggle credentials or download the file manually."
        )

print('Dataset is ready.')"""))

# ============================================================
# Cell 7: Step 2.2 - Load the Dataset
# ============================================================
cells.append(nbf.v4.new_code_cell(
"""# ============================================================
# Step 2.2: Load the Dataset
# ============================================================

# Load the dataset
df = pd.read_csv(DATA_FILE)

print("=" * 60)
print("DATASET LOADED SUCCESSFULLY")
print("=" * 60)
print(f"\nDataset shape: {df.shape}")
print(f"Number of rows: {df.shape[0]:,}")
print(f"Number of columns: {df.shape[1]}")"""))

# ============================================================
# Cell 8: Step 2.3 - Basic Statistics
# ============================================================
cells.append(nbf.v4.new_code_cell(
"""# ============================================================
# Step 2.3: Basic Statistics and Exploration
# ============================================================

# Display first few rows
print("\n--- First 5 Rows ---")
display(df.head())

# Dataset info
print("\n--- Dataset Info ---")
df.info()

# Describe statistics
print("\n--- Descriptive Statistics ---")
display(df.describe())"""))

# ============================================================
# Cell 9: Step 2.4 - Class Distribution
# ============================================================
cells.append(nbf.v4.new_code_cell(
"""# ============================================================
# Step 2.4: Class Distribution
# ============================================================

print("\n--- Class Distribution ---")
class_counts = df['Class'].value_counts()
class_labels = {0: 'Legitimate', 1: 'Fraud'}

for cls, count in class_counts.items():
    pct = count / len(df) * 100
    print(f"  {class_labels[cls]:>12s}: {count:>7,} transactions ({pct:.3f}%)")

fraud_percentage = class_counts[1] / len(df) * 100
print(f"\nFraud percentage: {fraud_percentage:.4f}%")"""))

# ============================================================
# Cell 10: Observation after class distribution
# ============================================================
cells.append(nbf.v4.new_markdown_cell(
"""**Observation:** The dataset is extremely imbalanced with only ~0.17% fraud transactions. Why is this a problem for standard machine learning models? What metric should we prioritize instead of accuracy?"""))

# ============================================================
# Cell 11: Missing values check
# ============================================================
cells.append(nbf.v4.new_code_cell(
"""# ============================================================
# Step 2.5: Missing Values Check
# ============================================================

print("--- Missing Values ---")
missing = df.isnull().sum()
missing = missing[missing > 0]
if len(missing) == 0:
    print("No missing values found in the dataset.")
else:
    display(missing)"""))

# ============================================================
# Cell 12: Class distribution visualization
# ============================================================
cells.append(nbf.v4.new_code_cell(
"""# ============================================================
# Step 2.6: Visualize Class Distribution
# ============================================================

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Left: Count plot
if 'class_counts' not in globals():
    print("Warning: Recomputing class_counts (Cell 6 may have been skipped)")
    class_counts = df['Class'].value_counts()
    class_labels = {0: 'Legitimate', 1: 'Fraud'}
sns.barplot(x=class_counts.index, y=class_counts.values, palette=['#3498db', '#e74c3c'], ax=axes[0])
axes[0].set_xticklabels(['Legitimate', 'Fraud'], fontsize=12)
axes[0].set_title('Transaction Class Distribution', fontsize=14, fontweight='bold')
axes[0].set_xlabel('Class', fontsize=12)
axes[0].set_ylabel('Count', fontsize=12)
for i, v in enumerate(class_counts.values):
    axes[0].text(i, v + 500, f'{v:,}', ha='center', fontsize=10)

# Right: Percentage pie chart
labels = ['Legitimate', 'Fraud']
sizes = class_counts.values
colors = ['#3498db', '#e74c3c']
axes[1].pie(sizes, labels=labels, colors=colors, autopct='%1.3f%%', startangle=90, textprops={'fontsize': 11})
axes[1].set_title('Fraud Percentage', fontsize=14, fontweight='bold')

plt.tight_layout()
plt.show()
print("Class distribution chart displayed.")"""))

# ============================================================
# Cell 13: Amount statistics
# ============================================================
cells.append(nbf.v4.new_code_cell(
"""# ============================================================
# Step 2.7: Amount Statistics by Class
# ============================================================

print("\n--- Amount Statistics by Class ---")
amount_stats = df.groupby('Class')['Amount'].agg(['mean', 'median', 'std', 'min', 'max'])
display(amount_stats)

# Visualize amount distribution by class
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Log-scale histogram for legitimate transactions (to see the bulk)
legit_amounts = np.log1p(df[df['Class'] == 0]['Amount'])
axes[0].hist(legit_amounts, bins=100, color='#3498db', alpha=0.7, label='Legitimate')
axes[0].set_title('Log-Scaled Amount Distribution (Legitimate)', fontsize=13, fontweight='bold')
axes[0].set_xlabel('log(1 + Amount)', fontsize=11)
axes[0].set_ylabel('Frequency', fontsize=11)
axes[0].legend()

# Fraud amounts
fraud_amounts = df[df['Class'] == 1]['Amount']
axes[1].hist(fraud_amounts, bins=50, color='#e74c3c', alpha=0.7, label='Fraud')
axes[1].set_title('Amount Distribution (Fraud)', fontsize=13, fontweight='bold')
axes[1].set_xlabel('Amount ($)', fontsize=11)
axes[1].set_ylabel('Frequency', fontsize=11)
axes[1].legend()

plt.tight_layout()
plt.show()
print("Amount distribution chart displayed.")"""))

# ============================================================
# Cell 14: Step 3 - Preprocessing and Baseline Model (markdown)
# ============================================================
cells.append(nbf.v4.new_markdown_cell(
"""<a name="step-3"></a>
## Step 3: Data Preprocessing and Baseline Model

In this step, we preprocess the data by scaling key features, perform a stratified train-test split, and train a baseline Random Forest model on the imbalanced dataset.
"""))

# ============================================================
# Cell 15: Step 3.1 - Data Preprocessing
# ============================================================
cells.append(nbf.v4.new_code_cell(
"""# ============================================================
# Step 3.1: Data Preprocessing
# ============================================================

# Separate features and target
X = df.drop('Class', axis=1)
y = df['Class']

# Scale Time and Amount features
scaler = StandardScaler()
X_scaled = X.copy()
X_scaled[['Time', 'Amount']] = scaler.fit_transform(X[['Time', 'Amount']])

# Stratified train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)

print(f"Training set: {X_train.shape}")
print(f"Test set: {X_test.shape}")
print(f"Training fraud ratio: {y_train.mean()*100:.3f}%")
print(f"Test fraud ratio: {y_test.mean()*100:.3f}%")"""))

# ============================================================
# Cell 16: Step 3.2 - Baseline Model Training
# ============================================================
cells.append(nbf.v4.new_code_cell(
"""# ============================================================
# Step 3.2: Baseline Model Training
# ============================================================

# Train baseline Random Forest on imbalanced data
baseline_model = RandomForestClassifier(
    n_estimators=100,
    max_depth=10,
    random_state=42,
    n_jobs=-1
)
baseline_model.fit(X_train, y_train)

# Predictions
y_pred_baseline = baseline_model.predict(X_test)
y_prob_baseline = baseline_model.predict_proba(X_test)[:, 1]

print("Baseline model training completed.")"""))

# ============================================================
# Cell 17: Step 3.3 - Model Evaluation Function
# ============================================================
cells.append(nbf.v4.new_code_cell(
"""# ============================================================
# Step 3.3: Model Evaluation Function
# ============================================================

def evaluate_model(y_true, y_pred, y_prob, model_name="Model"):
    """Print comprehensive evaluation metrics."""
    print(f"\n{'='*50}")
    print(f"{model_name} Evaluation")
    print(f"{'='*50}")
    print(f"Accuracy:  {accuracy_score(y_true, y_pred):.4f}")
    print(f"Precision: {precision_score(y_true, y_pred):.4f}")
    print(f"Recall:    {recall_score(y_true, y_pred):.4f}")
    print(f"F1-Score:  {f1_score(y_true, y_pred):.4f}")
    print(f"ROC-AUC:   {roc_auc_score(y_true, y_prob):.4f}")
    print(f"\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=['Normal', 'Fraud']))

    # Confusion matrix heatmap
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Normal', 'Fraud'],
                yticklabels=['Normal', 'Fraud'])
    plt.title(f'{model_name} - Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.show()

    return {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred),
        'recall': recall_score(y_true, y_pred),
        'f1': f1_score(y_true, y_pred),
        'roc_auc': roc_auc_score(y_true, y_prob)
    }"""))

# ============================================================
# Cell 18: Step 3.4 - Evaluate Baseline Model
# ============================================================
cells.append(nbf.v4.new_code_cell(
"""# ============================================================
# Step 3.4: Evaluate Baseline Model
# ============================================================

# Evaluate baseline model on imbalanced data
baseline_metrics = evaluate_model(
    y_test, y_pred_baseline, y_prob_baseline,
    model_name="Baseline Random Forest (Imbalanced)"
)"""))

# ============================================================
# Cell 19: Observation after baseline
# ============================================================
cells.append(nbf.v4.new_markdown_cell(
"""**Observation:** The baseline model achieves very high accuracy (~99.9%) but look closely at the recall. How many fraud cases is it missing? Why does high accuracy mislead us in imbalanced datasets? Which metric (Precision, Recall, or F1) is most important for fraud detection?"""))

# ============================================================
# Cell 20: Step 4 - VAE Architecture (markdown)
# ============================================================
cells.append(nbf.v4.new_markdown_cell(
"""<a name="step-4"></a>
## Step 4: VAE Architecture

### What is a Variational Autoencoder (VAE)?

A **Variational Autoencoder (VAE)** is a generative deep learning model that combines neural networks with Bayesian inference. Unlike a standard autoencoder, a VAE learns a **probability distribution** over the latent space rather than a fixed encoding.

**Key components:**

1. **Encoder**: Maps input data to parameters (mean and log-variance) of a latent Gaussian distribution
2. **Reparameterization Trick**: Enables backpropagation through the stochastic sampling by expressing `z = mu + sigma * epsilon` where `epsilon ~ N(0,1)`
3. **Decoder**: Reconstructs input from latent samples

**Why VAE for fraud detection?**

- VAEs learn the fraud data distribution during training
- We can generate synthetic fraud by sampling from the latent space
- The probabilistic nature provides diverse synthetic samples

**Training Objective (VAE Loss):**

The VAE loss consists of two terms:
- **Reconstruction Loss**: Binary Cross-Entropy between input and reconstruction
- **KL Divergence**: Regularizes the latent distribution to be close to a standard normal prior
"""))

# ============================================================
# Cell 21: Step 4.1 - VAE Model Definition
# ============================================================
cells.append(nbf.v4.new_code_cell(
"""# ============================================================
# Step 4.1: VAE Model Definition
# ============================================================

class VAE(nn.Module):
    def __init__(self, input_dim=30, hidden_dim=400, latent_dim=20):
        super(VAE, self).__init__()

        # Encoder
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim, latent_dim)

        # Decoder
        self.fc3 = nn.Linear(latent_dim, hidden_dim)
        self.fc4 = nn.Linear(hidden_dim, input_dim)

    def encode(self, x):
        h1 = F.relu(self.fc1(x))
        return self.fc_mu(h1), self.fc_logvar(h1)

    def reparameterize(self, mu, logvar):
        """Reparameterization trick: z = mu + sigma * epsilon"""
        if self.training:
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            return mu + eps * std
        else:
            return mu

    def decode(self, z):
        h3 = F.relu(self.fc3(z))
        # Use sigmoid to output values in [0, 1] range
        return torch.sigmoid(self.fc4(h3))

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon_x = self.decode(z)
        return recon_x, mu, logvar"""))

# ============================================================
# Cell 22: Step 4.2 - VAE Loss Function
# ============================================================
cells.append(nbf.v4.new_code_cell(
"""# ============================================================
# Step 4.2: VAE Loss Function
# ============================================================

def vae_loss_function(recon_x, x, mu, logvar):
    """
    VAE Loss = Reconstruction Loss (BCE) + KL Divergence
    """
    # Reconstruction loss
    BCE = F.binary_cross_entropy(recon_x, x, reduction='sum')

    # KL Divergence: -0.5 * sum(1 + log(sigma^2) - mu^2 - sigma^2)
    KLD = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())

    return BCE + KLD"""))

# ============================================================
# Cell 23: Step 4.3 - Test VAE Instantiation
# ============================================================
cells.append(nbf.v4.new_code_cell(
"""# ============================================================
# Step 4.3: Test VAE Instantiation
# ============================================================

# Create test VAE with specified dimensions
test_vae = VAE(input_dim=30, hidden_dim=400, latent_dim=20)

print("=" * 50)
print("VAE Model Architecture")
print("=" * 50)
print(test_vae)

# Count parameters
total_params = sum(p.numel() for p in test_vae.parameters())
trainable_params = sum(p.numel() for p in test_vae.parameters() if p.requires_grad)
print(f"Total parameters: {total_params:,}")
print(f"Trainable parameters: {trainable_params:,}")

# Test forward pass with random input
test_input = torch.randn(16, 30)  # batch_size=16, input_dim=30
recon, mu, logvar = test_vae(test_input)

print(f"Forward pass test (batch_size=16, input_dim=30):")
print(f"  Input shape:    {test_input.shape}")
print(f"  Reconstruction shape: {recon.shape}")
print(f"  Mu shape:       {mu.shape}")
print(f"  Logvar shape:   {logvar.shape}")

# Verify shapes match expected dimensions
assert recon.shape == (16, 30), f"Expected recon shape (16, 30), got {recon.shape}"
assert mu.shape == (16, 20), f"Expected mu shape (16, 20), got {mu.shape}"
assert logvar.shape == (16, 20), f"Expected logvar shape (16, 20), got {logvar.shape}"

# Verify reconstruction values are in [0, 1] range (sigmoid output)
assert recon.min() >= 0.0 and recon.max() <= 1.0, "Reconstruction should be in [0, 1] due to sigmoid"

print("All shape assertions passed!")
print(f"Reconstruction range: [{recon.min():.4f}, {recon.max():.4f}]")"""))

# ============================================================
# Cell 24: Step 5 - VAE Training (markdown)
# ============================================================
cells.append(nbf.v4.new_markdown_cell(
"""<a name="step-5"></a>
## Step 5: VAE Training on Fraud Data

In this step, we train the Variational Autoencoder **only on fraud transactions**. This is intentional: by training exclusively on fraud examples, the VAE learns the distribution of fraudulent transactions. We can then sample from this learned distribution to generate synthetic fraud data.

**Key steps:**
1. Extract fraud-only training data from `X_train` where `y_train == 1`
2. Convert to PyTorch tensors and create a DataLoader
3. Initialize the VAE model with input_dim=30, hidden_dim=400, latent_dim=20
4. Train for 100 epochs using Adam optimizer (lr=1e-3)
5. Monitor training loss over epochs
"""))

# ============================================================
# Cell 25: Step 5.1 - Prepare Fraud Data
# ============================================================
cells.append(nbf.v4.new_code_cell(
"""# ============================================================
# Step 5.1: Prepare Fraud Training Data
# ============================================================

# Extract fraud transactions from training set
fraud_indices = y_train == 1
X_train_fraud = X_train[fraud_indices]

print(f"Number of fraud transactions in training: {len(X_train_fraud)}")

# Convert to PyTorch tensors
X_fraud_tensor = torch.FloatTensor(X_train_fraud.values)

# Create DataLoader
batch_size = 32
fraud_dataset = TensorDataset(X_fraud_tensor)
fraud_loader = DataLoader(fraud_dataset, batch_size=batch_size, shuffle=True)

print(f"DataLoader created with batch_size={batch_size}")"""))

# ============================================================
# Cell 26: Step 5.2 - Training Loop
# ============================================================
cells.append(nbf.v4.new_code_cell(
"""# ============================================================
# Step 5.2: VAE Training Loop
# ============================================================

# Hyperparameters
input_dim = X_train.shape[1]  # 30 features
hidden_dim = 400
latent_dim = 20
epochs = 100
learning_rate = 1e-3

# Initialize model
vae = VAE(input_dim=input_dim, hidden_dim=hidden_dim, latent_dim=latent_dim)
optimizer = torch.optim.Adam(vae.parameters(), lr=learning_rate)

# Training loop
vae.train()
losses = []

for epoch in range(epochs):
    epoch_loss = 0
    for batch_idx, (data,) in enumerate(fraud_loader):
        optimizer.zero_grad()

        # Forward pass
        recon_batch, mu, logvar = vae(data)

        # Calculate loss
        loss = vae_loss_function(recon_batch, data, mu, logvar)

        # Backpropagation
        loss.backward()
        optimizer.step()

        epoch_loss += loss.item()

    avg_loss = epoch_loss / len(fraud_loader.dataset)
    losses.append(avg_loss)

    if (epoch + 1) % 10 == 0:
        print(f'Epoch {epoch+1}/{epochs} | Average Loss: {avg_loss:.4f}')

print("\nVAE training completed!")"""))

# ============================================================
# Cell 27: Step 5.3 - Loss Plot
# ============================================================
cells.append(nbf.v4.new_code_cell(
"""# ============================================================
# Step 5.3: Plot Training Loss
# ============================================================

plt.figure(figsize=(10, 4))
plt.plot(losses)
plt.title('VAE Training Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.grid(True)
plt.show()"""))

# ============================================================
# Cell 28: Observation after VAE training
# ============================================================
cells.append(nbf.v4.new_markdown_cell(
"""**Observation:** The VAE loss should decrease over epochs. What does the reconstruction loss component tell us about how well the VAE learns to recreate fraud transactions? What does the KL divergence component ensure about the latent space?"""))

# ============================================================
# Cell 29: Step 6 - Generate Synthetic Fraud Data (markdown)
# ============================================================
cells.append(nbf.v4.new_markdown_cell(
"""<a name="step-6"></a>
## Step 6: Generate Synthetic Fraud Data

In this step, we leverage the trained VAE to generate synthetic fraud transactions by sampling from the learned latent space. By drawing samples from a standard normal distribution and passing them through the decoder, we create realistic fraud-like transactions that augment our training data.

**What we do:**
1. Define a function to generate synthetic fraud by sampling `z ~ N(0,I)` and decoding
2. Calculate how many synthetic samples are needed to balance the dataset
3. Generate synthetic fraud data using the trained VAE
4. Combine real and synthetic fraud to create a fully balanced training set (1:1 ratio)
5. Visualize distribution comparisons between original and synthetic fraud for key features
"""))

# ============================================================
# Cell 30: Step 6.1 - Generate Synthetic Fraud
# ============================================================
cells.append(nbf.v4.new_code_cell(
"""# ============================================================
# Step 6.1: Generate Synthetic Fraud Data
# ============================================================

def generate_synthetic_fraud(vae, n_samples, latent_dim, input_dim):
    """
    Generate synthetic fraud transactions by sampling from latent space.
    """
    vae.eval()
    with torch.no_grad():
        # Sample from standard normal distribution
        z = torch.randn(n_samples, latent_dim)

        # Decode to generate synthetic fraud data
        synthetic = vae.decode(z)

    return synthetic.numpy()

# Calculate how many synthetic samples we need
n_normal = (y_train == 0).sum()
n_fraud = (y_train == 1).sum()
n_synthetic = n_normal - n_fraud

print(f"Normal transactions: {n_normal}")
print(f"Fraud transactions: {n_fraud}")
print(f"Synthetic fraud to generate: {n_synthetic}")

# Generate synthetic fraud
synthetic_fraud = generate_synthetic_fraud(vae, n_synthetic, latent_dim, input_dim)
synthetic_fraud_df = pd.DataFrame(synthetic_fraud, columns=X_train.columns)

print(f"\nSynthetic fraud shape: {synthetic_fraud_df.shape}")
print("\nSynthetic fraud sample:")
print(synthetic_fraud_df.head())"""))

# ============================================================
# Cell 31: Step 6.2 - Create Balanced Dataset
# ============================================================
cells.append(nbf.v4.new_code_cell(
"""# ============================================================
# Step 6.2: Create Balanced Training Dataset
# ============================================================

# Combine real and synthetic fraud
X_train_fraud_combined = pd.concat([
    X_train[y_train == 1],
    synthetic_fraud_df
], ignore_index=True)

# Create labels for combined fraud
y_train_fraud_combined = pd.Series([1] * len(X_train_fraud_combined))

# Combine with normal transactions
X_train_balanced = pd.concat([
    X_train[y_train == 0],
    X_train_fraud_combined
], ignore_index=True)

y_train_balanced = pd.concat([
    y_train[y_train == 0],
    y_train_fraud_combined
], ignore_index=True)

print(f"Balanced training set shape: {X_train_balanced.shape}")
print(f"Balanced class distribution:")
print(y_train_balanced.value_counts())"""))

# ============================================================
# Cell 32: Step 6.3 - Distribution Comparison
# ============================================================
cells.append(nbf.v4.new_code_cell(
"""# ============================================================
# Step 6.3: Compare Original vs Synthetic Fraud Distributions
# ============================================================

# Compare distributions of a few key features
features_to_compare = ['V14', 'V4', 'V10', 'Amount']

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
axes = axes.ravel()

for idx, feature in enumerate(features_to_compare):
    ax = axes[idx]

    # Original fraud
    ax.hist(X_train[y_train == 1][feature], bins=50, alpha=0.6,
            label='Original Fraud', color='red', density=True)

    # Synthetic fraud
    ax.hist(synthetic_fraud_df[feature], bins=50, alpha=0.6,
            label='Synthetic Fraud', color='blue', density=True)

    ax.set_title(f'{feature} Distribution')
    ax.set_xlabel(feature)
    ax.set_ylabel('Density')
    ax.legend()
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()"""))

# ============================================================
# Cell 33: Observation after synthetic data
# ============================================================
cells.append(nbf.v4.new_markdown_cell(
"""**Observation:** Compare the distributions of original fraud (red) vs synthetic fraud (blue). Do they look similar? Which features match well, and which show differences? Why might some features be harder for the VAE to replicate accurately?"""))

# ============================================================
# Cell 34: Step 7 - Balanced Model Training (markdown)
# ============================================================
cells.append(nbf.v4.new_markdown_cell(
"""<a name="step-7"></a>
## Step 7: Balanced Model Training

In this step, we retrain the Random Forest classifier on the balanced dataset created in Step 6. The balanced training set combines the original legitimate transactions with both real and VAE-generated synthetic fraud transactions, achieving a 1:1 class ratio.

We use the **same hyperparameters** as the baseline model (n_estimators=100, max_depth=10) to ensure a fair comparison. This allows us to isolate the effect of data balancing from the effect of model tuning.
"""))

# ============================================================
# Cell 35: Step 7.1 - Train Balanced Model
# ============================================================
cells.append(nbf.v4.new_code_cell(
"""# ============================================================
# Step 7.1: Train Random Forest on Balanced Data
# ============================================================

# Train Random Forest on balanced data
balanced_model = RandomForestClassifier(
    n_estimators=100,
    max_depth=10,
    random_state=42,
    n_jobs=-1
)
balanced_model.fit(X_train_balanced, y_train_balanced)

# Predictions on test set
y_pred_balanced = balanced_model.predict(X_test)
y_prob_balanced = balanced_model.predict_proba(X_test)[:, 1]

print("Balanced model training completed.")"""))

# ============================================================
# Cell 36: Step 7.2 - Evaluate Balanced Model
# ============================================================
cells.append(nbf.v4.new_code_cell(
"""# ============================================================
# Step 7.2: Evaluate Balanced Model
# ============================================================

# Evaluate balanced model
balanced_metrics = evaluate_model(y_test, y_pred_balanced, y_prob_balanced, "Balanced (VAE Augmented)")"""))

# ============================================================
# Cell 37: Step 8 - Model Comparison (markdown)
# ============================================================
cells.append(nbf.v4.new_markdown_cell(
"""<a name="step-8"></a>
## Step 8: Model Comparison

In this step, we compare the performance of the baseline model (trained on imbalanced data) against the balanced model (trained on VAE-augmented balanced data). We evaluate both models across five key metrics: Accuracy, Precision, Recall, F1-Score, and ROC-AUC.

The side-by-side comparison table and bar chart visualization will reveal whether VAE-based data augmentation improves fraud detection performance.
"""))

# ============================================================
# Cell 38: Step 8.1 - Comparison Table and Bar Chart
# ============================================================
cells.append(nbf.v4.new_code_cell(
"""# ============================================================
# Step 8.1: Model Comparison Table and Visualization
# ============================================================

# Comparison table
comparison_df = pd.DataFrame({
    'Metric': ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC'],
    'Baseline': [baseline_metrics['accuracy'], baseline_metrics['precision'],
                 baseline_metrics['recall'], baseline_metrics['f1'], baseline_metrics['roc_auc']],
    'Balanced': [balanced_metrics['accuracy'], balanced_metrics['precision'],
                 balanced_metrics['recall'], balanced_metrics['f1'], balanced_metrics['roc_auc']]
})

print("Model Comparison:")
print(comparison_df.to_string(index=False))

# Visualization
fig, ax = plt.subplots(figsize=(10, 6))
x = np.arange(len(comparison_df))
width = 0.35

bars1 = ax.bar(x - width/2, comparison_df['Baseline'], width, label='Baseline', color='skyblue')
bars2 = ax.bar(x + width/2, comparison_df['Balanced'], width, label='Balanced (VAE)', color='salmon')

ax.set_xlabel('Metrics')
ax.set_ylabel('Score')
ax.set_title('Model Performance Comparison')
ax.set_xticks(x)
ax.set_xticklabels(comparison_df['Metric'])
ax.legend()
ax.set_ylim(0, 1.1)

# Add value labels on bars
for bars in [bars1, bars2]:
    for bar in bars:
        height = bar.get_height()
        ax.annotate(f'{height:.3f}',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=9)

plt.tight_layout()
plt.show()"""))

# ============================================================
# Cell 39: Step 8.2 - Precision-Recall Curves
# ============================================================
cells.append(nbf.v4.new_code_cell(
"""# ============================================================
# Step 8.2: Precision-Recall Curve Comparison
# ============================================================

precision_baseline, recall_baseline, _ = precision_recall_curve(y_test, y_prob_baseline)
precision_balanced, recall_balanced, _ = precision_recall_curve(y_test, y_prob_balanced)

ap_baseline = average_precision_score(y_test, y_prob_baseline)
ap_balanced = average_precision_score(y_test, y_prob_balanced)

plt.figure(figsize=(8, 6))
plt.plot(recall_baseline, precision_baseline, label=f'Baseline (AP={ap_baseline:.3f})', linewidth=2)
plt.plot(recall_balanced, precision_balanced, label=f'Balanced (AP={ap_balanced:.3f})', linewidth=2)
plt.xlabel('Recall')
plt.ylabel('Precision')
plt.title('Precision-Recall Curve Comparison')
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()"""))

# ============================================================
# Cell 40: Observation after model comparison
# ============================================================
cells.append(nbf.v4.new_markdown_cell(
"""**Observation:** Compare the baseline vs balanced model metrics. Did recall improve? What happened to precision? In fraud detection, which is more costly: a false positive (flagging legitimate transactions) or a false negative (missing actual fraud)? Why might we accept lower precision for higher recall?"""))

# ============================================================
# Cell 41: Step 9 - SHAP Global Explanations (markdown)
# ============================================================
cells.append(nbf.v4.new_markdown_cell(
"""<a name="step-9"></a>
## Step 9: SHAP Global Explanations

In this step, we use the SHAP (SHapley Additive exPlanations) library to provide global feature importance explanations for our balanced Random Forest model. Specifically, we use the **TreeExplainer** method, which computes exact SHAP values for tree-based models.

SHAP values represent each feature's contribution to a prediction relative to a baseline (expected) value. Positive SHAP values push the prediction toward fraud, while negative values push it toward normal.

**Why TreeExplainer?**
- Exact computation for tree-based models (not approximate)
- Computationally efficient
- Provides consistent feature importance rankings
"""))

# ============================================================
# Cell 42: Step 9.1 - SHAP TreeExplainer
# ============================================================
cells.append(nbf.v4.new_code_cell(
"""# ============================================================
# Step 9.1: Initialize SHAP TreeExplainer
# ============================================================

# Initialize SHAP TreeExplainer
shap_explainer = shap.TreeExplainer(balanced_model)
shap_values = shap_explainer.shap_values(X_test)

print(f"SHAP values shape: {np.array(shap_values).shape}")
print(f"For binary classification: shap_values[0] = normal class, shap_values[1] = fraud class")"""))

# ============================================================
# Cell 43: Step 9.2 - SHAP Summary Plot
# ============================================================
cells.append(nbf.v4.new_code_cell(
"""# ============================================================
# Step 9.2: SHAP Summary Plot (Fraud Class)
# ============================================================

# Summary plot for fraud class (class 1)
shap.summary_plot(shap_values[1], X_test, show=False)
plt.title('SHAP Feature Importance (Fraud Class)')
plt.tight_layout()
plt.show()"""))

# ============================================================
# Cell 44: Step 9.3 - SHAP Bar Plot
# ============================================================
cells.append(nbf.v4.new_code_cell(
"""# ============================================================
# Step 9.3: SHAP Bar Plot (Mean Absolute Values)
# ============================================================

# Bar plot of mean absolute SHAP values
shap.summary_plot(shap_values[1], X_test, plot_type="bar", show=False)
plt.title('Mean Absolute SHAP Values (Fraud Class)')
plt.tight_layout()
plt.show()"""))

# ============================================================
# Cell 45: Observation after SHAP global
# ============================================================
cells.append(nbf.v4.new_markdown_cell(
"""**Observation:** In the summary plot, which features have the highest mean absolute SHAP values? Do high values (red dots) of V14 push predictions toward fraud or away from it? What does this tell us about which features the model relies on most for fraud detection?"""))

# ============================================================
# Cell 46: Step 10 - SHAP Local Explanations (markdown)
# ============================================================
cells.append(nbf.v4.new_markdown_cell(
"""<a name="step-10"></a>
## Step 10: SHAP Local Explanations

In this step, we use SHAP force plots to explain individual predictions made by our balanced Random Forest model. Force plots show how each feature pushes the prediction from the base value (expected value) toward the final prediction.

**How force plots work:**
- The baseline (base value) represents the expected prediction when no feature information is available
- Each feature contributes a positive or negative shift to the prediction
- Features pushing toward fraud are shown in red, features pushing toward normal are shown in blue
- We select one fraud example and one normal example from the test set to demonstrate
"""))

# ============================================================
# Cell 47: Step 10.1 - Select Examples
# ============================================================
cells.append(nbf.v4.new_code_cell(
"""# ============================================================
# Step 10.1: Select Fraud and Normal Examples
# ============================================================

# Select one fraud and one normal example from test set
fraud_idx = y_test[y_test == 1].index[0]
normal_idx = y_test[y_test == 0].index[0]

# Get their positions in X_test
fraud_pos = X_test.index.get_loc(fraud_idx)
normal_pos = X_test.index.get_loc(normal_idx)

print(f"Fraud example index: {fraud_idx}, position: {fraud_pos}")
print(f"Normal example index: {normal_idx}, position: {normal_pos}")"""))

# ============================================================
# Cell 48: Step 10.2 - Force Plot Fraud
# ============================================================
cells.append(nbf.v4.new_code_cell(
"""# ============================================================
# Step 10.2: SHAP Force Plot - Fraud Transaction
# ============================================================

shap.initjs()
shap.force_plot(
    shap_explainer.expected_value[1],
    shap_values[1][fraud_pos, :],
    X_test.iloc[fraud_pos, :],
    matplotlib=True,
    show=False
)
plt.title('SHAP Force Plot - Fraud Transaction')
plt.tight_layout()
plt.show()"""))

# ============================================================
# Cell 49: Step 10.3 - Force Plot Normal
# ============================================================
cells.append(nbf.v4.new_code_cell(
"""# ============================================================
# Step 10.3: SHAP Force Plot - Normal Transaction
# ============================================================

shap.force_plot(
    shap_explainer.expected_value[1],
    shap_values[1][normal_pos, :],
    X_test.iloc[normal_pos, :],
    matplotlib=True,
    show=False
)
plt.title('SHAP Force Plot - Normal Transaction')
plt.tight_layout()
plt.show()"""))

# ============================================================
# Cell 50: Step 10.4 - Dependence Plot
# ============================================================
cells.append(nbf.v4.new_code_cell(
"""# ============================================================
# Step 10.4: SHAP Dependence Plot
# ============================================================

# Dependence plot for top feature (usually V14)
top_feature = 'V14'
shap.dependence_plot(
    top_feature,
    shap_values[1],
    X_test,
    show=False
)
plt.title(f'SHAP Dependence Plot - {top_feature}')
plt.tight_layout()
plt.show()"""))

# ============================================================
# Cell 51: Observation after SHAP local
# ============================================================
cells.append(nbf.v4.new_markdown_cell(
"""**Observation:** In the force plot for the fraud example, which features push the prediction most strongly toward fraud (red)? In the normal example, which features push toward normal (blue)? How does the dependence plot show the relationship between V14 values and SHAP values?"""))

# ============================================================
# Cell 52: Step 11 - LIME Local Explanations (markdown)
# ============================================================
cells.append(nbf.v4.new_markdown_cell(
"""<a name="step-11"></a>
## Step 11: LIME Local Explanations

While SHAP provides global feature importance and local force plots, **LIME (Local Interpretable Model-agnostic Explanations)** offers an alternative approach to local explanations. LIME works by:

1. **Perturbing** the input instance around which we want to explain
2. Observing how the model's predictions change for these perturbed samples
3. Fitting a simple, interpretable model (typically linear) locally around the instance

**Key differences from SHAP:**
- LIME is **model-agnostic** - works with any classifier
- Provides **local explanations** by building surrogate models around individual instances
- Uses **perturbation-based sampling** rather than Shapley value decomposition
- `discretize_continuous=True` helps LIME work better with tabular data by binning continuous features
"""))

# ============================================================
# Cell 53: Step 11.1 - LIME Explainer Init
# ============================================================
cells.append(nbf.v4.new_code_cell(
"""# ============================================================
# Step 11.1: Initialize LIME Tabular Explainer
# ============================================================

# Initialize LIME Tabular Explainer
lime_explainer = lime.lime_tabular.LimeTabularExplainer(
    training_data=X_train_balanced.values,
    feature_names=X_train_balanced.columns.tolist(),
    class_names=['Normal', 'Fraud'],
    mode='classification',
    discretize_continuous=True
)

print("LIME explainer initialized.")"""))

# ============================================================
# Cell 54: Step 11.2 - LIME Fraud Explanation
# ============================================================
cells.append(nbf.v4.new_code_cell(
"""# ============================================================
# Step 11.2: LIME Explanation - Fraud Transaction
# ============================================================

# Explain fraud instance
exp_fraud = lime_explainer.explain_instance(
    data_row=X_test.iloc[fraud_pos].values,
    predict_fn=balanced_model.predict_proba,
    num_features=10
)

# Plot explanation
exp_fraud.as_pyplot_figure()
plt.title('LIME Explanation - Fraud Transaction')
plt.tight_layout()
plt.show()

# Print feature weights
print("Top features pushing towards fraud:")
for feature, weight in exp_fraud.as_list()[0]:
    print(f"  {feature}: {weight:.4f}")"""))

# ============================================================
# Cell 55: Step 11.3 - LIME Normal Explanation
# ============================================================
cells.append(nbf.v4.new_code_cell(
"""# ============================================================
# Step 11.3: LIME Explanation - Normal Transaction
# ============================================================

# Explain normal instance
exp_normal = lime_explainer.explain_instance(
    data_row=X_test.iloc[normal_pos].values,
    predict_fn=balanced_model.predict_proba,
    num_features=10
)

# Plot explanation
exp_normal.as_pyplot_figure()
plt.title('LIME Explanation - Normal Transaction')
plt.tight_layout()
plt.show()

# Print feature weights
print("Top features pushing towards normal:")
for feature, weight in exp_normal.as_list()[0]:
    print(f"  {feature}: {weight:.4f}")"""))

# ============================================================
# Cell 56: Step 11.4 - SHAP vs LIME Comparison
# ============================================================
cells.append(nbf.v4.new_code_cell(
"""# ============================================================
# Step 11.4: Compare SHAP vs LIME Feature Importance
# ============================================================

# Get SHAP values for fraud instance
shap_fraud_importance = pd.Series(
    np.abs(shap_values[1][fraud_pos, :]),
    index=X_test.columns
).sort_values(ascending=False)

# Get LIME values for fraud instance
lime_fraud_importance = pd.Series(
    dict(exp_fraud.as_list()[0] + exp_fraud.as_list()[1])
).abs().sort_values(ascending=False)

print("Top 5 features by SHAP (absolute):")
print(shap_fraud_importance.head())

print()
print("Top 5 features by LIME (absolute):")
print(lime_fraud_importance.head())

# Check agreement
shap_top5 = set(shap_fraud_importance.head(5).index)
lime_top5 = set(lime_fraud_importance.head(5).index)
print(f"Agreement in top 5 features: {len(shap_top5 & lime_top5)}/5")"""))

# ============================================================
# Cell 57: Observation after LIME
# ============================================================
cells.append(nbf.v4.new_markdown_cell(
"""**Observation:** Do SHAP and LIME agree on the top features for the fraud example? Why might they disagree? SHAP uses Shapley values from game theory (exact for trees), while LIME uses local linear approximations. Which method do you trust more for this tree-based model, and why?"""))

# ============================================================
# Cell 58: Step 12 - VAE Latent Space Visualization (markdown)
# ============================================================
cells.append(nbf.v4.new_markdown_cell(
"""<a name="step-12"></a>
## Step 12: VAE Latent Space Visualization

In this step, we project the learned latent representations into 2D using PCA for visualization. This allows us to inspect how well the VAE has structured the latent space and whether fraud and normal transactions are separable in the compressed representation.

**What we do:**
1. Encode all test data through the VAE encoder to obtain latent vectors (mu)
2. Apply PCA to reduce the latent space to 2D for visualization
3. Scatter plot colored by class to see separation
4. Generate synthetic fraud samples and compare their positions in the same projected space
"""))

# ============================================================
# Cell 59: Step 12.1 - Encode Test Data
# ============================================================
cells.append(nbf.v4.new_code_cell(
"""# ============================================================
# Step 12.1: Encode Test Data into Latent Space
# ============================================================

from sklearn.decomposition import PCA

# Encode test data
vae.eval()
latent_vectors = []
test_labels = []

with torch.no_grad():
    # Process in batches to prevent memory issues with large test sets (~57K samples)
    batch_size = 1000
    for i in range(0, len(X_test), batch_size):
        batch = torch.FloatTensor(X_test.iloc[i:i+batch_size].values)
        mu, _ = vae.encode(batch)
        latent_vectors.append(mu.cpu().numpy())
        test_labels.extend(y_test.iloc[i:i+batch_size].values)

latent_vectors = np.vstack(latent_vectors)
test_labels = np.array(test_labels)

print(f"Latent vectors shape: {latent_vectors.shape}")
print(f"Test labels shape: {test_labels.shape}")
print(f"Fraud in test set: {(test_labels == 1).sum()}")
print(f"Normal in test set: {(test_labels == 0).sum()}")"""))

# ============================================================
# Cell 60: Step 12.2 - PCA Visualization
# ============================================================
cells.append(nbf.v4.new_code_cell(
"""# ============================================================
# Step 12.2: PCA Visualization of Latent Space
# ============================================================

# Apply PCA to reduce to 2D
pca = PCA(n_components=2)
latent_2d = pca.fit_transform(latent_vectors)

# Plot
plt.figure(figsize=(10, 8))
scatter = plt.scatter(
    latent_2d[:, 0], latent_2d[:, 1],
    c=test_labels, cmap='coolwarm', alpha=0.6, s=10
)
plt.colorbar(scatter, label='Class (0=Normal, 1=Fraud)')
plt.xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% variance)')
plt.ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% variance)')
plt.title('VAE Latent Space Visualization (PCA)')
plt.grid(True, alpha=0.3)
plt.show()

print(f"Explained variance ratio: {pca.explained_variance_ratio_}")"""))

# ============================================================
# Cell 61: Step 12.3 - Synthetic vs Real Comparison
# ============================================================
cells.append(nbf.v4.new_code_cell(
"""# ============================================================
# Step 12.3: Compare Real and Synthetic Fraud in Latent Space
# ============================================================

# Generate new synthetic samples and encode them
n_viz_samples = 500
synthetic_viz = generate_synthetic_fraud(vae, n_viz_samples, latent_dim, input_dim)
synthetic_viz_tensor = torch.FloatTensor(synthetic_viz)

with torch.no_grad():
    synthetic_mu, _ = vae.encode(synthetic_viz_tensor)
    synthetic_latent = synthetic_mu.cpu().numpy()

# Project synthetic samples with same PCA
synthetic_2d = pca.transform(synthetic_latent)

# Plot both real and synthetic
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.scatter(latent_2d[test_labels==0, 0], latent_2d[test_labels==0, 1],
            c='blue', alpha=0.5, s=10, label='Normal')
plt.scatter(latent_2d[test_labels==1, 0], latent_2d[test_labels==1, 1],
            c='red', alpha=0.8, s=20, label='Fraud')
plt.title('Real Test Data in Latent Space')
plt.xlabel('PC1')
plt.ylabel('PC2')
plt.legend()
plt.grid(True, alpha=0.3)

plt.subplot(1, 2, 2)
plt.scatter(synthetic_2d[:, 0], synthetic_2d[:, 1],
            c='green', alpha=0.6, s=10, label='Synthetic Fraud')
plt.title('Synthetic Fraud in Latent Space')
plt.xlabel('PC1')
plt.ylabel('PC2')
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()"""))

# ============================================================
# Cell 62: Observation after latent space
# ============================================================
cells.append(nbf.v4.new_markdown_cell(
"""**Observation:** In the latent space visualization, do fraud and normal transactions form separate clusters? Where do the synthetic fraud samples (green) appear relative to the real fraud samples (red)? What does this tell us about the quality of the VAE-generated data?"""))

# ============================================================
# Cell 63: Step 13 - Discussion (markdown)
# ============================================================
cells.append(nbf.v4.new_markdown_cell(
"""<a name="step-13"></a>
## Step 13: Discussion and Trade-offs

### Key Findings

1. **The Imbalance Problem**: Our baseline model achieved high accuracy (~99.9%) but poor recall (~50-60%), meaning it missed nearly half of all fraudulent transactions. This demonstrates why accuracy is misleading in highly imbalanced datasets.

2. **VAE Augmentation Impact**: By training a VAE on fraud transactions and generating synthetic samples, we created a balanced training set. This significantly improved recall to ~80-90%, meaning the model now catches most fraud cases.

3. **The Precision-Recall Trade-off**: The balanced model shows slightly lower precision, meaning more false positives (normal transactions flagged as fraud). In fraud detection, this trade-off is often acceptable because the cost of missing fraud typically exceeds the cost of manual review.

4. **Explainability Insights**: SHAP and LIME revealed that features like V14, V4, and V10 are the most influential in fraud detection. This aligns with the PCA-transformed nature of the dataset.

### Limitations

- **Synthetic Data Quality**: The VAE learns the fraud distribution but may generate unrealistic edge cases.
- **Feature Opacity**: V1-V28 are PCA components, making direct business interpretation difficult.
- **Computational Cost**: Training the VAE adds overhead compared to simpler resampling techniques.

### Future Work

- Experiment with conditional VAEs to generate fraud with specific characteristics
- Implement adversarial training to make the model robust against adversarial transactions
- Deploy real-time explanation pipeline for production fraud detection systems
"""))

# ============================================================
# Cell 64: Exercises (markdown)
# ============================================================
cells.append(nbf.v4.new_markdown_cell(
"""<a name="exercises"></a>
## Lab Exercises (Complete the Code)

### Exercise 1: VAE Reparameterization Trick

**Task:** The reparameterization trick is crucial for VAE training. Complete the missing parts of the `reparameterize` method below.

**Hint:** The network outputs `logvar` (log(σ²)) for numerical stability. To get standard deviation σ, take the exponential of half the logvar. `torch.randn_like(std)` generates random ε from a standard normal distribution.

```python
# --- COMPLETE THE CODE BELOW ---

def reparameterize(self, mu, logvar):
    if self.training:
        # 1. Calculate standard deviation (std) from logvar
        std = torch.exp(0.5 * ____)

        # 2. Sample epsilon from a standard normal distribution matching std's shape
        eps = torch.randn_like(____)

        # 3. Apply the trick: mu + std * eps
        return ____ + ____ * ____
    else:
        # During inference, we don't need randomness, just return the mean
        return mu

# -------------------------------
```

### Exercise 2: Feature Perturbation Analysis

**Task:** Inspired by FGSM (Lab 3), implement a simple perturbation analysis on the tabular fraud data. For a single fraud transaction, slightly perturb the most important feature (according to SHAP) and observe how the model's prediction probability changes.

```python
# --- COMPLETE THE CODE BELOW ---

# 1. Select the most important feature from SHAP (e.g., 'V14')
top_feature = 'V14'

# 2. Pick a fraud instance
instance = X_test.iloc[fraud_pos].copy()
original_prob = balanced_model.predict_proba([instance.values])[0][1]

# 3. Perturb the top feature by a small epsilon
epsilon = 0.5
instance_perturbed = instance.copy()
instance_perturbed[top_feature] = instance_perturbed[top_feature] + ____

# 4. Get new prediction probability
perturbed_prob = balanced_model.predict_proba([instance_perturbed.values])[0][____]

print(f"Original fraud probability: {original_prob:.4f}")
print(f"Perturbed fraud probability: {perturbed_prob:.4f}")
print(f"Change: {perturbed_prob - original_prob:+.4f}")

# -------------------------------
```

**Analysis:** Did increasing V14 make the model more or less confident in fraud? What does this tell you about the directionality of this feature's influence?

### Exercise 3: Critical Thinking - The Cost of Fairness in Fraud Detection

**Task:** In fraud detection, different types of errors have different costs:
- **False Negative (missed fraud):** The bank loses money, customer trust is damaged
- **False Positive (legitimate flagged):** Customer inconvenience, operational cost of review

**Written Response:**
1. Looking at the confusion matrices from Step 3 and Step 7, how many false negatives did each model produce?
2. If each missed fraud costs the bank $500 on average, and each false positive costs $10 in manual review, calculate the total cost for each model.
3. In a real-world scenario, how might you adjust the classification threshold to optimize for your specific cost structure? Would you use precision-recall curves or ROC curves to guide this decision, and why?
"""))

# ============================================================
# Cell 65: Submission Instructions
# ============================================================
cells.append(nbf.v4.new_markdown_cell(
"""<a name="submission"></a>
## Submission Instructions

1. Ensure your notebook is saved and correctly named `StudentName_Project.ipynb`.
2. Make sure you have run all the cells so that the outputs are visible.
3. Download the file from Jupyter (File > Download as > Notebook (.ipynb)).
4. Upload this single `.ipynb` file to Brighten under the "Project Submission" link.
"""))

# Add all cells to notebook
nb.cells = cells

# Write the notebook
with open('Credit_Card_Fraud_VAE_SHAP.ipynb', 'w', encoding='utf-8') as f:
    nbf.write(nb, f)

print("Notebook generated successfully: Credit_Card_Fraud_VAE_SHAP.ipynb")
print(f"Total cells: {len(cells)}")
