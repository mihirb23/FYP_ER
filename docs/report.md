# Entity Resolution for Financial Market Data — Comprehensive Report

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Datasets](#2-datasets)
3. [Fellegi-Sunter Probabilistic Model](#3-fellegi-sunter-probabilistic-model)
4. [RoBERTa Deep Learning Model](#4-roberta-deep-learning-model)
5. [Ensemble Model](#5-ensemble-model)
6. [NASDAQ Results (In-Domain)](#6-nasdaq-results-in-domain)
7. [NYSE Cross-Source Evaluation](#7-nyse-cross-source-evaluation)
8. [NYSE Domain Adaptation (Fine-Tuning)](#8-nyse-domain-adaptation-fine-tuning)
9. [Feature Engineering](#9-feature-engineering)
10. [System Architecture](#10-system-architecture)
11. [Full Results Summary](#11-full-results-summary)
12. [Key Findings](#12-key-findings)
13. [File Reference](#13-file-reference)

---

## 1. Project Overview

A hybrid entity resolution system that identifies duplicate company records across US stock exchanges (NASDAQ, NYSE). The system combines a classical **Fellegi-Sunter** probabilistic model with a fine-tuned **RoBERTa** transformer, evaluated both in-domain and cross-domain following the methodology of Singla & Domingos (2006).

**Core Research Questions:**
- How well do probabilistic vs. deep learning models generalise across data sources?
- Can domain adaptation recover cross-domain performance degradation?
- Does an ensemble of both approaches improve over individual models?

---

## 2. Datasets

### 2.1 NASDAQ (Primary Training Source)

| Property | Value |
|----------|-------|
| Total Records | 5,008 |
| Source | NASDAQ Listed Securities |
| Core Attributes | Symbol, Company Name, Security Name, Market Category, Financial Status |
| Additional Fields | ETF, Test Issue, NextShares, Round Lot Size |

### 2.2 NYSE (Cross-Source Evaluation)

| Property | Value |
|----------|-------|
| Total Records | 7,003 |
| Source | NYSE Listed Securities |
| Test Pairs Generated | 28,028 |
| Positive Pairs | 2,156 (7.7%) |
| Negative Pairs | 25,872 (92.3%) |

### 2.3 Training Data Composition (NASDAQ)

| Category | Count | Percentage |
|----------|-------|------------|
| Positive Pairs (all same-company) | 1,043 | 7.4% |
| Hard Negatives (TF-IDF similar) | 4,817 | 34.4% |
| Medium Negatives (first-letter blocking) | 3,887 | 27.8% |
| Random Negatives | 4,253 | 30.4% |
| **Total** | **14,000** | 100% |

**Train/Val/Test Split:** 9,800 / 2,100 / 2,100

---

## 3. Fellegi-Sunter Probabilistic Model

### 3.1 Model Design

A hybrid Fellegi-Sunter model with data-driven parameter learning and smart constraints.

- **15 features** across 5 attributes (3 similarity types per attribute)
- **Neutral prior**: λ = 0.5
- **Decision thresholds**: Standard 0.7 | Same-company (lenient) 0.42 | Different-company (strict) 0.9

### 3.2 Learned Parameters

#### M-Probabilities (P(agreement | match))

| Feature | Exact | Jaccard | TF-IDF |
|---------|-------|---------|--------|
| Company Name | 0.99 | 0.95 | 0.95 |
| Security Name | 0.05 | 0.764 | 0.790 |
| Symbol | 0.05 | 0.05 | 0.05 |
| Market Category | 0.922 | 0.922 | 0.922 |
| Financial Status | 0.95 | 0.95 | 0.95 |

#### U-Probabilities (P(agreement | non-match))

| Feature | Exact | Jaccard | TF-IDF |
|---------|-------|---------|--------|
| Company Name | 0.01 | 0.05 | 0.05 |
| Security Name | 0.05 | 0.345 | 0.331 |
| Symbol | 0.05 | 0.05 | 0.05 |
| Market Category | 0.476 | 0.476 | 0.476 |
| Financial Status | 0.880 | 0.880 | 0.880 |

#### Feature Quality (Log-Likelihood Weights)

| Feature | Weight | m/u Ratio | Useful? |
|---------|--------|-----------|---------|
| Company Exact | 6.629 | 99.0 | Yes |
| Company Jaccard | 4.248 | 19.0 | Yes |
| Company TF-IDF | 4.248 | 19.0 | Yes |
| Security Jaccard | 1.145 | 2.211 | Yes |
| Security TF-IDF | 1.253 | 2.383 | Yes |
| Market Category (all) | 0.953 | 1.936 | Yes |
| Symbol (all) | 0.000 | 1.0 | No |
| Security Exact | 0.000 | 1.0 | No |
| Financial Status (all) | 0.077 | 1.08 | No |

**Key insight:** Company Name exact match is the dominant feature (weight 6.63, ratio 99:1). Symbol features carry zero discriminative power. Financial Status is near-useless due to high base rate agreement.

#### Feature Thresholds (Similarity Cutoffs)

| Feature | Threshold | Method |
|---------|-----------|--------|
| Company Jaccard | 0.90 | Bounded |
| Company TF-IDF | 0.90 | Bounded |
| Security Jaccard | 0.364 | ROC optimised |
| Security TF-IDF | 0.388 | ROC optimised |
| Symbol Jaccard | 0.85 | Fallback |
| Symbol TF-IDF | 0.90 | Fallback |
| Market Category Jaccard | 0.80 | Fallback |
| Market Category TF-IDF | 0.85 | Fallback |
| Financial Status Jaccard | 0.80 | Fallback |
| Financial Status TF-IDF | 0.85 | Fallback |

### 3.3 Configuration

| Parameter | Value |
|-----------|-------|
| Threshold Bounds | [0.25, 0.90] |
| Probability Bounds | [0.05, 0.95] |
| Laplace Smoothing | Enabled |
| Fallback Mechanism | Enabled |

---

## 4. RoBERTa Deep Learning Model

### 4.1 Architecture

| Property | Value |
|----------|-------|
| Base Model | `roberta-base` (HuggingFace) |
| Parameters | 125M |
| Task | Binary sequence classification (match/non-match) |
| Max Token Length | 128 |

### 4.2 Input Format

```
Company: [name1] | Symbol: [sym1] | Security: [sec1] | Market: [m1] | Status: [s1]
Company: [name2] | Symbol: [sym2] | Security: [sec2] | Market: [m2] | Status: [s2]
```

### 4.3 Training Configuration (NASDAQ)

| Parameter | Value |
|-----------|-------|
| Strategic Positive Pairs | All same-company pairs |
| Hard Negatives (TF-IDF) | ~500 (similarity 0.65–0.98) |
| Random Negatives | Equal to positive count |
| Data Augmentation | 2x via pair swapping |
| Total Pairs | 9,624 |
| Train/Test Split | 80/20 (7,699 / 1,925) |
| Batch Size | 16 |
| Learning Rate | 1e-5 |
| Optimiser | AdamW |
| Scheduler | Linear with 10% warmup |
| Max Epochs | 20 |
| Early Stopping | Patience = 5 (on AUC) |
| Gradient Clipping | max_norm = 1.0 |

### 4.4 NYSE Fine-Tuning Configuration

| Parameter | Value |
|-----------|-------|
| Base | NASDAQ-trained RoBERTa |
| Positive Pairs | 2,156 (all same-company) |
| Hard Negatives (TF-IDF) | 500 |
| Random Negatives | 2,156 |
| Data Augmentation | 2x via pair swapping |
| Total Pairs | 9,624 |
| Train/Test Split | 80/20 |
| Max Epochs | 10 |
| Early Stopping | Patience = 3 |
| Learning Rate | 1e-5 |
| Best Epoch | 1 |
| Early Stopping Triggered | Epoch 4 |

---

## 5. Ensemble Model

### 5.1 Formula

```
P_ensemble = α · P_FS + (1 − α) · P_RoBERTa
```

### 5.2 Alpha Sweep (NASDAQ)

| α | Accuracy | F1 | AUC |
|---|----------|-----|-----|
| 0.0 (RoBERTa only) | 99.6% | 0.9750 | 0.9999 |
| 0.2 | 99.6% | 0.9750 | 1.0000 |
| 0.3 | 99.6% | 0.9750 | 1.0000 |
| 0.4 | 99.6% | 0.9750 | 1.0000 |
| 0.5 | 99.8% | 0.9873 | 1.0000 |
| **0.6** | **100.0%** | **1.0000** | **1.0000** |
| 0.7 | 100.0% | 1.0000 | 1.0000 |
| 0.8 | 100.0% | 1.0000 | 1.0000 |
| 1.0 (FS only) | 100.0% | 1.0000 | 1.0000 |

**Optimal α = 0.6** (minimum FS weight that achieves perfect metrics).

---

## 6. NASDAQ Results (In-Domain)

### 6.1 Individual Model Performance

| Model | Accuracy | Precision | Recall | F1 | AUC-ROC |
|-------|----------|-----------|--------|-----|---------|
| Fellegi-Sunter | 100.0% | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| RoBERTa | 99.9% | 0.9811 | 1.0000 | 0.9905 | 1.0000 |
| Ensemble (α=0.6) | 100.0% | 1.0000 | 1.0000 | 1.0000 | 1.0000 |

### 6.2 Fellegi-Sunter Detailed Metrics

| Metric | Value |
|--------|-------|
| Accuracy | 100.00% |
| Precision | 100.00% |
| Recall | 100.00% |
| F1 Score | 100.00% |
| AUC-ROC | 1.0000 |
| PR-AUC | 1.0000 |
| Edge Case Accuracy | 100.00% |
| Test Set Size | 2,100 pairs |

---

## 7. NYSE Cross-Source Evaluation

### 7.1 Methodology

Following Singla & Domingos (2006): train on NASDAQ, test directly on NYSE with **no fine-tuning**. This evaluates cross-domain generalisation.

### 7.2 Results

| Model | Accuracy | Precision | Recall | F1 | AUC-ROC |
|-------|----------|-----------|--------|-----|---------|
| Fellegi-Sunter | 99.97% | 99.72% | 99.91% | 99.81% | 0.9999 |
| RoBERTa | 95.99% | 80.75% | 62.85% | 70.68% | 0.9825 |
| Ensemble (α=0.6) | 97.15% | 99.71% | 63.17% | 77.34% | 0.9998 |

### 7.3 Confusion Matrices

**Fellegi-Sunter** (8 errors total):

|  | Predicted Non-Match | Predicted Match |
|--|---------------------|-----------------|
| Actual Non-Match | TN = 25,866 | FP = 6 |
| Actual Match | FN = 2 | TP = 2,154 |

**RoBERTa** (1,124 errors total):

|  | Predicted Non-Match | Predicted Match |
|--|---------------------|-----------------|
| Actual Non-Match | TN = 25,549 | FP = 323 |
| Actual Match | FN = 801 | TP = 1,355 |

**Ensemble** (798 errors total):

|  | Predicted Non-Match | Predicted Match |
|--|---------------------|-----------------|
| Actual Non-Match | TN = 25,868 | FP = 4 |
| Actual Match | FN = 794 | TP = 1,362 |

### 7.4 Error Analysis — Fellegi-Sunter (8 errors)

#### False Positives (6)

| # | Record A | Record B | Reason |
|---|----------|----------|--------|
| 1 | Virtus Diversified Income | Virtus Convertible & Income | Same parent company, different fund |
| 2 | Bank of America Preferred Series 1 | Bank of America Preferred Series 4 | Near-identical names |
| 3 | Calamos Nasdaq-100 ETF June | Calamos Nasdaq-100 ETF September | Same product line, different months |
| 4 | Calamos Nasdaq-100 ETF June | Calamos Nasdaq-100 ETF March | Same product line, different months |
| 5 | Calamos Nasdaq-100 ETF June | Calamos Nasdaq-100 ETF December | Same product line, different months |
| 6 | BlackRock Capital Allocation | BlackRock ESG Capital Allocation | One has "ESG" added |

#### False Negatives (2)

| # | Record A | Record B | Reason |
|---|----------|----------|--------|
| 1 | iShares 0-3 Month | iShares 0-5 Year | Company name truncated to "iShares 0" |
| 2 | i-80 Gold Corp Common Shares | i-80 Gold Corp Warrants | Company name truncated to "i" |

---

## 8. NYSE Domain Adaptation (Fine-Tuning)

### 8.1 Training Progress

| Epoch | Loss | Train Acc | Test Acc | F1 | AUC |
|-------|------|-----------|----------|-----|-----|
| 1 | 0.1113 | 98.13% | 100.00% | 100.00% | 1.0000 |
| 2 | 0.0036 | 99.92% | 100.00% | 100.00% | 1.0000 |
| 3 | 0.0057 | 99.90% | 99.95% | 99.94% | 1.0000 |
| 4 | 0.0043 | 99.90% | 100.00% | 100.00% | 1.0000 |

Early stopping triggered at epoch 4. Best model saved at epoch 1.

### 8.2 Before vs After Fine-Tuning

| Metric | Before Fine-Tuning | After Fine-Tuning | Change |
|--------|-------------------|-------------------|--------|
| Accuracy | 82.70% | 100.00% | +17.30% |
| Precision | 98.71% | 100.00% | +1.29% |
| Recall | 62.18% | 100.00% | +37.82% |
| F1 | 76.30% | 100.00% | +23.70% |
| AUC-ROC | 0.9799 | 1.0000 | +0.0201 |

### 8.3 Confusion Matrix (After Fine-Tuning)

|  | Predicted Non-Match | Predicted Match |
|--|---------------------|-----------------|
| Actual Non-Match | TN = 1,063 | FP = 0 |
| Actual Match | FN = 0 | TP = 862 |

### 8.4 Full NYSE Comparison (All Models)

| Model | Accuracy | Precision | Recall | F1 | AUC-ROC |
|-------|----------|-----------|--------|-----|---------|
| Fellegi-Sunter | 99.97% | 99.72% | 99.91% | 99.81% | 0.9999 |
| RoBERTa (before fine-tune) | 82.70% | 98.71% | 62.18% | 76.30% | 0.9799 |
| RoBERTa (after fine-tune) | 100.00% | 100.00% | 100.00% | 100.00% | 1.0000 |

---

## 9. Feature Engineering

### 9.1 Similarity Metrics

**Exact Match** — Binary: 1 if strings match exactly (case-insensitive), 0 otherwise.

**Jaccard Similarity** — Token-level set overlap:
```
J(A, B) = |A ∩ B| / |A ∪ B|
```
Tokenises text by whitespace. Good for handling name variations.

**TF-IDF Cosine Similarity** — Computed using sklearn's `TfidfVectorizer` with unigrams + bigrams. Captures semantic similarity. Range: [0, 1].

### 9.2 Text Preprocessing

- Null handling and whitespace normalisation
- Word set extraction using regex word boundary detection
- Alphanumeric preservation
- Case normalisation (lowercase)

### 9.3 Threshold Selection Methods

| Method | Description | Applied To |
|--------|-------------|------------|
| ROC Optimised | Learned from ROC curve analysis | Security Jaccard, Security TF-IDF |
| Bounded | Capped at 0.90 to prevent over-fitting | Company features |
| Fallback | Default values for low-variation features | Symbol, Market Category, Financial Status |

---

## 10. System Architecture

### 10.1 Three-Tier Architecture

```
┌──────────────────┐     ┌──────────────────────┐     ┌────────────────────┐
│  React Frontend  │────▶│  Node.js Backend     │────▶│  Python Flask      │
│  (Vite)          │     │  (Express)           │     │  (RoBERTa Service) │
│  Port: 5174      │     │  Port: 5002          │     │  Port: 5001        │
└──────────────────┘     └──────────────────────┘     └────────────────────┘
```

### 10.2 Backend API (Node.js / Express)

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/upload-csv` | POST | Upload and parse CSV data |
| `/api/records` | GET | Get records with pagination and search |
| `/api/records/count` | GET | Get total record count |
| `/api/compare` | POST | Compare two records using selected model |

**Model Selection:** The `/api/compare` endpoint accepts a `model` parameter:
- `fellegi-sunter` — Full probabilistic inference using learned parameters
- `roberta` — Forwards to Python Flask service on port 5001
- `ensemble` — Weighted combination: α=0.6 (FS) + 0.4 (RoBERTa)

**Dependencies:** express, cors, multer, csv-parser, natural (TF-IDF)

### 10.3 Frontend (React / Vite)

- CSV upload functionality
- Dual record panels with search (100 results max)
- Model selection dropdown (FS / RoBERTa / Ensemble)
- Detailed comparison results with feature visualisation
- Feature cards showing exact match, Jaccard, and TF-IDF scores
- Ensemble breakdown display
- Loading states and confidence indicators

**Dependencies:** axios, react, react-dom, lucide-react

### 10.4 RoBERTa Service (Python / Flask)

- Loads `roberta_entity_matcher_best.pt` model weights
- Accepts POST requests with two records
- Returns match probability and prediction
- Runs on port 5001

### 10.5 Deployment

```bash
# Terminal 1 — Backend
cd backend && npm start          # http://localhost:5002

# Terminal 2 — Frontend
cd frontend && npm run dev       # http://localhost:5174

# Terminal 3 — RoBERTa Service
cd roberta-service && python3 roberta_server.py   # http://localhost:5001
```

---

## 11. Full Results Summary

### 11.1 NASDAQ (In-Domain Training & Evaluation)

| Model | Accuracy | Precision | Recall | F1 | AUC-ROC |
|-------|----------|-----------|--------|-----|---------|
| Fellegi-Sunter | 100.0% | 100.0% | 100.0% | 1.0000 | 1.0000 |
| RoBERTa | 99.9% | 98.11% | 100.0% | 0.9905 | 1.0000 |
| Ensemble (α=0.6) | 100.0% | 100.0% | 100.0% | 1.0000 | 1.0000 |

### 11.2 NYSE Cross-Source (No Fine-Tuning)

| Model | Accuracy | Precision | Recall | F1 | AUC-ROC |
|-------|----------|-----------|--------|-----|---------|
| Fellegi-Sunter | 99.97% | 99.72% | 99.91% | 99.81% | 0.9999 |
| RoBERTa | 95.99% | 80.75% | 62.85% | 70.68% | 0.9825 |
| Ensemble (α=0.6) | 97.15% | 99.71% | 63.17% | 77.34% | 0.9998 |

### 11.3 NYSE Domain Adaptation

| Model | Accuracy | Precision | Recall | F1 | AUC-ROC |
|-------|----------|-----------|--------|-----|---------|
| RoBERTa (before) | 82.70% | 98.71% | 62.18% | 76.30% | 0.9799 |
| RoBERTa (after) | 100.00% | 100.00% | 100.00% | 100.00% | 1.0000 |

### 11.4 Cross-Domain Degradation

| Model | NASDAQ F1 | NYSE F1 (no fine-tune) | Drop |
|-------|-----------|------------------------|------|
| Fellegi-Sunter | 1.0000 | 0.9981 | −0.19% |
| RoBERTa | 0.9905 | 0.7068 | −28.6% |

---

## 12. Key Findings

1. **Probabilistic models generalise better than deep learning across domains.** Fellegi-Sunter loses only 0.19% F1 cross-domain vs. RoBERTa's 28.6% drop.

2. **Company Name is the dominant discriminative feature.** Log-likelihood weight of 6.63 with m/u ratio of 99:1. All other features contribute marginally.

3. **Symbol features carry zero discriminative power.** Identical m and u probabilities (ratio = 1.0) due to lack of variation in the data.

4. **Domain adaptation fully recovers deep learning performance.** Fine-tuning NASDAQ-trained RoBERTa on NYSE raises F1 from 76.30% to 100.00%.

5. **Fine-tuning converges in a single epoch.** NASDAQ pre-training provides strong initialisation — the model only needs minimal adaptation.

6. **The ensemble is dragged down by RoBERTa's cross-domain weakness.** On NYSE without fine-tuning, the ensemble (F1 77.34%) underperforms Fellegi-Sunter alone (F1 99.81%).

7. **Fellegi-Sunter errors are interpretable and domain-specific.** All 8 NYSE errors involve financially distinct products with highly similar names (e.g., same ETF product line with different expiry months).

8. **Hard negatives are critical for training robustness.** TF-IDF-based hard negative sampling (similarity 0.65–0.98) ensures models handle confusing near-matches like GraniteShares, ProShares, and Calamos ETF variants.

9. **Neutral prior (λ=0.5) prevents bias.** Using a balanced prior rather than a data-driven one avoids the model being overly influenced by class imbalance.

10. **Three-tier architecture enables real-time comparison.** The system provides interactive record comparison through a web interface with all three models available.

---

## 13. File Reference

| File | Description |
|------|-------------|
| `erfs.ipynb` | Fellegi-Sunter training, evaluation, and ensemble analysis on NASDAQ |
| `roberta.ipynb` | RoBERTa training on NASDAQ with strategic data sampling |
| `nyse_finetune.ipynb` | RoBERTa domain adaptation on NYSE |
| `nyse_evaluation.py` | Cross-source evaluation script (NASDAQ → NYSE) |
| `nyse_results.md` | NYSE evaluation results summary |
| `params_learned.json` | Fellegi-Sunter learned parameters (m, u, thresholds, weights) |
| `backend/server.js` | Node.js backend with FS inference and API endpoints |
| `frontend/src/App.jsx` | React frontend application |
| `roberta-service/roberta_server.py` | Python Flask service for RoBERTa inference |
| `roberta-service/roberta_entity_matcher_best.pt` | Trained RoBERTa model weights |
| `EXPERIMENT_DOCUMENTATION.md` | Earlier experiment documentation |
| `diagrams/` | Generated comparison plots and visualisations |
