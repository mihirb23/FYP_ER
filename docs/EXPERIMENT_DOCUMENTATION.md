# Hybrid Fellegi-Sunter Entity Resolution for NASDAQ - Experiment Documentation

> **Notebook:** `erfs.ipynb`
> **Dataset:** `nasdaq.csv` (5,008 NASDAQ-listed entities)
> **Date:** 2026-03-18
> **Generated Artefacts:** `params_learned.json`, `fypfs_analysis.png`, `calibration_analysis.png`, `probability_distribution_comparison.png`, `model_comparison_curves.png`, `confusion_matrices_comparison.png`

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Dataset Description](#2-dataset-description)
3. [Data Preprocessing](#3-data-preprocessing)
4. [Ground Truth Construction](#4-ground-truth-construction)
5. [Hybrid Fellegi-Sunter Model](#5-hybrid-fellegi-sunter-model)
6. [Feature Threshold Learning](#6-feature-threshold-learning)
7. [M and U Probability Estimation](#7-m-and-u-probability-estimation)
8. [Decision Threshold Learning](#8-decision-threshold-learning)
9. [Test Set Evaluation](#9-test-set-evaluation)
10. [Edge Case Evaluation](#10-edge-case-evaluation)
11. [Sample Predictions](#11-sample-predictions)
12. [Parameter Summary](#12-parameter-summary)
13. [Ablation Study](#13-ablation-study)
14. [Ensemble Model (Fellegi-Sunter + RoBERTa)](#14-ensemble-model-fellegi-sunter--roberta)
15. [Calibration Analysis](#15-calibration-analysis)
16. [Feature Grouping (Independence Assumption)](#16-feature-grouping-independence-assumption)
17. [Comparative Visualisation](#17-comparative-visualisation)
18. [Generated Output Files](#18-generated-output-files)
19. [Key Findings and Conclusions](#19-key-findings-and-conclusions)

---

## 1. Project Overview

This project implements a **Hybrid Fellegi-Sunter** probabilistic record linkage model for entity resolution on the NASDAQ listed companies dataset. The approach combines:

- Data-driven threshold learning via ROC curves
- Smart bounds `[0.25, 0.90]` to prevent infinity/NaN
- Validated fallbacks when ROC optimisation fails
- Laplace smoothing for robust m/u estimation
- Feature quality indicators (m/u ratio validation)
- All 15 features retained (including symbols)
- NASDAQ-specific edge case handling

Additionally, five extended experiments were conducted:
1. **Ablation Study** -- measuring per-feature and per-group importance
2. **Ensemble Model** -- combining Fellegi-Sunter with a fine-tuned RoBERTa classifier
3. **Calibration Analysis** -- reliability diagrams and Expected Calibration Error (ECE)
4. **Feature Grouping** -- testing the conditional independence assumption by collapsing 15 features into 5 grouped features
5. **Comparative Visualisation** -- side-by-side ROC, PR, and confusion matrices for all models

---

## 2. Dataset Description

| Property | Value |
|----------|-------|
| Source file | `nasdaq.csv` |
| Total records | 5,008 |
| Columns | `Symbol`, `Company Name`, `Security Name`, `Market Category`, `Test Issue`, `Financial Status`, `Round Lot Size`, `ETF`, `NextShares` |

The dataset contains NASDAQ-listed companies where a single company may have **multiple symbols** (e.g., B. Riley Financial has 8 different ticker symbols for different share classes). This creates natural same-company/different-symbol pairs that serve as positive matches.

---

## 3. Data Preprocessing

- Text cleaning applied via `minimal_clean()` -- whitespace normalisation, NaN handling
- Cleaned dataset shape: **(5,008 rows, 18 columns)**
- Original columns preserved alongside cleaned variants

---

## 4. Ground Truth Construction

Aggressive sampling strategy targeting **14,000 total pairs**:

| Category | Count | Percentage |
|----------|-------|------------|
| **True matches** (same company, different symbol) | 1,043 | 7.4% |
| **Hard negatives** (TF-IDF similar + high-overlap templates) | 4,817 | 34.4% |
| **Medium negatives** (same first letter) | 3,887 | 27.8% |
| **Random negatives** | 4,253 | 30.4% |
| **Total** | **14,000** | 100% |

### Train / Validation / Test Split

| Split | Size | Ratio |
|-------|------|-------|
| Train | 9,800 | 70% |
| Validation | 2,100 | 15% |
| Test | 2,100 | 15% |

Match rate is approximately 7.4% across all splits, reflecting the heavily imbalanced nature of entity resolution.

---

## 5. Hybrid Fellegi-Sunter Model

### Architecture

The model uses 15 comparison features across 5 attributes:

| Attribute | Features |
|-----------|----------|
| Company Name | `company_exact`, `company_jaccard`, `company_tfidf` |
| Security Name | `security_exact`, `security_jaccard`, `security_tfidf` |
| Symbol | `symbol_exact`, `symbol_jaccard`, `symbol_tfidf` |
| Market Category | `market_category_exact`, `market_category_jaccard`, `market_category_tfidf` |
| Financial Status | `financial_status_exact`, `financial_status_jaccard`, `financial_status_tfidf` |

### Prior Configuration

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| Dataset lambda | 0.0000833 | True match rate in full NASDAQ pairwise space (12.5M pairs) |
| **Used lambda** | **0.5** (neutral) | Users explicitly request matching; extreme prior bias unnecessary |
| Prior weight | 0.0 | No prior bias applied |

### Special Handling

- `company_exact` is treated as a **DOMINANT** feature -- when two records share the same cleaned company name, a lenient threshold is applied
- Three-tier decision logic: same company (lenient), different company (strict), overall (moderate)

---

## 6. Feature Threshold Learning

Feature thresholds determine when a similarity score is considered "agreeing" vs "disagreeing". Thresholds are learned from validation data using ROC curve optimisation, bounded to `[0.25, 0.90]`, with fallbacks for low-variation features.

| Feature | Threshold | Method |
|---------|-----------|--------|
| `company_jaccard` | 0.9000 | BOUNDED: upper limit |
| `company_tfidf` | 0.9000 | BOUNDED: upper limit |
| `security_jaccard` | 0.3636 | **LEARNED: ROC optimised** |
| `security_tfidf` | 0.3876 | **LEARNED: ROC optimised** |
| `symbol_jaccard` | 0.8500 | FALLBACK: low variation |
| `symbol_tfidf` | 0.9000 | FALLBACK: low variation |
| `market_category_jaccard` | 0.8000 | FALLBACK: low variation |
| `market_category_tfidf` | 0.8500 | FALLBACK: low variation |
| `financial_status_jaccard` | 0.8000 | FALLBACK: low variation |
| `financial_status_tfidf` | 0.8500 | FALLBACK: low variation |

Only `security_jaccard` and `security_tfidf` had enough variation to learn thresholds via ROC optimisation. Company features hit the upper bound (0.90), and the remaining features fell back to validated defaults.

---

## 7. M and U Probability Estimation

M-probabilities (match agree rates) and u-probabilities (non-match agree rates) are estimated from training data with Laplace smoothing, bounded to `[0.05, 0.95]`.

### Exact Match Features

| Feature | m | u | m/u Ratio | Weight | Quality |
|---------|---|---|-----------|--------|---------|
| `company_exact` | 0.990 | 0.010 | 99.00 | **6.629** | **DOMINANT** |
| `security_exact` | 0.050 | 0.050 | 1.00 | 0.000 | WEAK |
| `symbol_exact` | 0.050 | 0.050 | 1.00 | 0.000 | WEAK |
| `market_category_exact` | 0.922 | 0.476 | 1.94 | 0.953 | GOOD |
| `financial_status_exact` | 0.950 | 0.880 | 1.08 | 0.110 | WEAK |

### Jaccard Similarity Features

| Feature | m | u | m/u Ratio | Weight | Quality |
|---------|---|---|-----------|--------|---------|
| `company_jaccard` | 0.950 | 0.050 | 19.00 | **4.248** | GOOD |
| `security_jaccard` | 0.764 | 0.345 | 2.21 | 1.145 | GOOD |
| `symbol_jaccard` | 0.050 | 0.050 | 1.00 | 0.000 | WEAK |
| `market_category_jaccard` | 0.922 | 0.476 | 1.94 | 0.953 | GOOD |
| `financial_status_jaccard` | 0.950 | 0.880 | 1.08 | 0.110 | WEAK |

### TF-IDF Similarity Features

| Feature | m | u | m/u Ratio | Weight | Quality |
|---------|---|---|-----------|--------|---------|
| `company_tfidf` | 0.950 | 0.050 | 19.00 | **4.248** | GOOD |
| `security_tfidf` | 0.790 | 0.331 | 2.38 | 1.253 | GOOD |
| `symbol_tfidf` | 0.050 | 0.050 | 1.00 | 0.000 | WEAK |
| `market_category_tfidf` | 0.922 | 0.476 | 1.94 | 0.953 | GOOD |
| `financial_status_tfidf` | 0.950 | 0.880 | 1.08 | 0.110 | WEAK |

### Top 5 Most Important Features (by log-likelihood weight)

| Rank | Feature | Weight |
|------|---------|--------|
| 1 | `company_exact` | 6.629 |
| 2 | `company_jaccard` | 4.248 |
| 3 | `company_tfidf` | 4.248 |
| 4 | `security_tfidf` | 1.253 |
| 5 | `security_jaccard` | 1.145 |

---

## 8. Decision Threshold Learning

Three decision thresholds are used in the model's three-tier classification logic:

| Threshold | Value | How Derived |
|-----------|-------|-------------|
| Overall decision | 0.7000 | Learned from 2,100 validation pairs |
| Same company (lenient) | 0.4200 | Computed as 60% of overall |
| Different company (strict) | 0.9000 | Computed as 140% of overall |

---

## 9. Test Set Evaluation

Evaluation on **2,100 held-out test pairs**:

| Metric | Value |
|--------|-------|
| **Accuracy** | **1.0000** (100.0%) |
| **Precision** | **1.0000** |
| **Recall** | **1.0000** |
| **F1 Score** | **1.0000** |
| **ROC AUC** | **1.0000** |
| **PR AUC** | **1.0000** |

### Confusion Matrix

|  | Predicted Match | Predicted Non-Match |
|--|-----------------|---------------------|
| **Actual Match** | 156 (TP) | 0 (FN) |
| **Actual Non-Match** | 0 (FP) | 1,944 (TN) |

Zero false positives and zero false negatives on the test set.

---

## 10. Edge Case Evaluation

Evaluated on **1,044 edge-case pairs** (same company, different symbols -- e.g., B. Riley Financial with 8 different ticker symbols):

| Metric | Value |
|--------|-------|
| Correctly identified as MATCH | **1,044 / 1,044 (100.0%)** |
| Decision threshold used | 0.4200 (same-company lenient) |

### Probability Distribution for Edge Cases

| Statistic | Value |
|-----------|-------|
| Mean | 0.9977 |
| Median | 1.0000 |
| Min | 0.4909 |
| Max | 1.0000 |
| 25th percentile | 1.0000 |
| 75th percentile | 1.0000 |

All edge cases were correctly resolved with high confidence.

---

## 11. Sample Predictions

Five sample predictions from the test set (all correct):

| # | Record 1 | Record 2 | Weight | Prob | Threshold | Prediction | Actual |
|---|----------|----------|--------|------|-----------|------------|--------|
| 1 | Xtrackers Semiconductor Select Equity ETF (CHPS) | JPMorgan Global Select Equity ETF (JGLO) | -9.54 | 0.0013 | 0.9000 | NON-MATCH | NON-MATCH |
| 2 | iShares MSCI All Country Asia ex Japan ETF (AAXJ) | IDX Dynamic Fixed Income ETF (DYFI) | -15.07 | 0.0000 | 0.9000 | NON-MATCH | NON-MATCH |
| 3 | Banzai International, Inc. (BNZI) | Mercer International Inc. (MERC) | -20.64 | 0.0000 | 0.9000 | NON-MATCH | NON-MATCH |
| 4 | AlphaTime Acquisition Corp (ATMCW) | Anteris Technologies Global Corp. (AVR) | -26.18 | 0.0000 | 0.9000 | NON-MATCH | NON-MATCH |
| 5 | Sunrise New Energy Co., Ltd (EPOW) | Invesco Dorsey Wright Technology Momentum ETF (PTF) | -26.18 | 0.0000 | 0.9000 | NON-MATCH | NON-MATCH |

All non-match pairs received strongly negative match weights and near-zero probabilities, demonstrating high confidence in rejection.

---

## 12. Parameter Summary

All learned parameters are persisted to `params_learned.json` for reproducibility and deployment.

### Model Configuration

| Setting | Value |
|---------|-------|
| Threshold bounds | [0.25, 0.90] |
| Probability bounds | [0.05, 0.95] |
| Laplace smoothing | Enabled |
| Fallback mechanism | Enabled |
| All features included | Yes (15 features) |
| Symbol features kept | Yes |

### Key Design Decisions

- **Neutral prior (lambda = 0.5):** Users explicitly request matching, so the extreme skew of the dataset (0.008% true match rate in the full pairwise space) is not applied as a prior
- **Smart bounds:** Thresholds are clamped to [0.25, 0.90] to prevent degenerate thresholds
- **NASDAQ fallbacks:** When ROC optimisation fails due to low variation, fallback values are tuned for NASDAQ characteristics (company features = high thresholds, security features = lower)

---

## 13. Ablation Study

**Purpose:** Quantify the contribution of each feature and feature group by removing them one at a time and measuring the accuracy drop.

### Results

| Removed Feature(s) | Accuracy | Change from Full Model |
|---------------------|----------|------------------------|
| None (Full Model) | **100.0%** | --- |
| `company_exact` | 99.9% | **-0.1%** |
| `company_tfidf` | 100.0% | +0.0% |
| `company_jaccard` | 100.0% | +0.0% |
| **All `company_*` features** | **81.0%** | **-19.0%** |
| All `security_*` features | 100.0% | +0.0% |
| All `symbol_*` features | 100.0% | +0.0% |
| All `market_category_*` features | 100.0% | +0.0% |
| All `financial_status_*` features | 100.0% | +0.0% |

### Key Findings

- **`company_exact` is the single most influential feature** -- the only individual feature whose removal causes any accuracy drop
- **Company name features collectively are critical** -- removing all three company features (`company_exact`, `company_jaccard`, `company_tfidf`) causes a **-19.0% accuracy drop** (100.0% -> 81.0%)
- **All other feature groups are individually redundant** at the current operating point -- security, symbol, market category, and financial status features can each be removed without measurable accuracy loss
- The model's discriminative power is overwhelmingly concentrated in company name comparisons

---

## 14. Ensemble Model (Fellegi-Sunter + RoBERTa)

**Purpose:** Combine the probabilistic Fellegi-Sunter model with a fine-tuned RoBERTa transformer to evaluate whether a neural approach adds complementary signal.

### Setup

- **RoBERTa model:** Fine-tuned `roberta-base` for sequence classification, loaded from `roberta-service/roberta_entity_matcher_best.pt`
- **Ensemble formula:** `P_ensemble = alpha * P_FS + (1 - alpha) * P_RoBERTa`
- **Alpha sweep:** 0.0 (pure RoBERTa) to 1.0 (pure FS) in increments

### Results

| Alpha (FS weight) | Accuracy | F1 | AUC |
|--------------------|----------|------|------|
| alpha = 0.0 (RoBERTa only) | 99.6% | 0.9750 | 0.9999 |
| alpha = 0.2 | 99.6% | 0.9750 | 1.0000 |
| alpha = 0.3 | 99.6% | 0.9750 | 1.0000 |
| alpha = 0.4 | 99.6% | 0.9750 | 1.0000 |
| alpha = 0.5 | 99.8% | 0.9873 | 1.0000 |
| **alpha = 0.6** | **100.0%** | **1.0000** | **1.0000** |
| alpha = 0.7 | 100.0% | 1.0000 | 1.0000 |
| alpha = 0.8 | 100.0% | 1.0000 | 1.0000 |
| alpha = 1.0 (FS only) | 100.0% | 1.0000 | 1.0000 |

### Key Findings

- **Best ensemble weight: alpha = 0.6** (60% Fellegi-Sunter, 40% RoBERTa)
- RoBERTa alone achieves 99.6% accuracy (F1 = 0.975), slightly below Fellegi-Sunter
- The ensemble reaches perfect performance at alpha >= 0.6, meaning **FS dominates** and RoBERTa adds marginal correction
- For this dataset, the traditional probabilistic model outperforms the deep learning approach, likely because the structured NASDAQ data is well-suited to explicit feature comparison

---

## 15. Calibration Analysis

**Purpose:** Evaluate how well each model's predicted probabilities reflect true match likelihoods (reliability/calibration).

### Expected Calibration Error (ECE)

| Model | ECE | Interpretation |
|-------|-----|----------------|
| **Fellegi-Sunter** | **0.0003** | Extremely well calibrated |
| RoBERTa | 0.0040 | Well calibrated, but 13x higher ECE than FS |

Lower ECE means the model's confidence scores more accurately reflect the true probability of a match.

### Output Plots

- **`calibration_analysis.png`** -- Reliability diagrams for both models showing predicted probability vs actual match frequency across bins
- **`probability_distribution_comparison.png`** -- Histograms of predicted probabilities for matches and non-matches from both models

### Key Findings

- **Fellegi-Sunter has superior probability calibration** -- its predicted probabilities are almost perfectly aligned with true outcomes
- RoBERTa's calibration is still good (ECE = 0.004) but exhibits slightly more overconfidence or underconfidence in certain probability ranges
- For downstream applications requiring reliable confidence scores (e.g., human-in-the-loop review, threshold-based automation), FS probabilities are more trustworthy

---

## 16. Feature Grouping (Independence Assumption)

**Purpose:** The standard Fellegi-Sunter model assumes **conditional independence** between features. Since we use three similarity measures per attribute (exact, Jaccard, TF-IDF), these are inherently correlated. This experiment tests what happens when we collapse features to satisfy the independence assumption more closely.

### Strategy

Combine 15 features into 5 grouped features by taking the **maximum similarity** per attribute:

| Grouped Feature | Combined From | m | u | Weight |
|-----------------|---------------|---|---|--------|
| `company` | company_exact, company_jaccard, company_tfidf | 0.990 | 0.010 | 6.629 |
| `security` | security_exact, security_jaccard, security_tfidf | 0.619 | 0.263 | 1.234 |
| `symbol` | symbol_exact, symbol_jaccard, symbol_tfidf | 0.050 | 0.050 | 0.000 |
| `market_category` | market_category_exact, market_category_jaccard, market_category_tfidf | 0.922 | 0.476 | 0.953 |
| `financial_status` | financial_status_exact, financial_status_jaccard, financial_status_tfidf | 0.950 | 0.880 | 0.110 |

### Results

| Model | Accuracy | Precision | Recall | F1 | AUC |
|-------|----------|-----------|--------|----|-----|
| **Full Model (15 features)** | **100.0%** | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| Grouped Model (5 features) | 77.0% | 0.2437 | 1.0000 | 0.3920 | 0.8796 |

**Difference: -23.0% accuracy**

### Key Findings

- The grouped model suffers **massive precision degradation** (1.0000 -> 0.2437) while maintaining perfect recall -- it flags too many pairs as matches
- The -23.0% accuracy drop demonstrates that **individual similarity measures provide distinct discriminative signals** even within the same attribute
- Max-pooling destroys the fine-grained information: for example, a pair might have high Jaccard similarity but low TF-IDF similarity, a signal that max-pooling erases
- **Conclusion:** While the independence assumption is technically violated, the 15-feature model's performance is superior because each measure captures different aspects of similarity. The violation is benign in practice.

---

## 17. Comparative Visualisation

**Purpose:** Side-by-side visual comparison of all three models (Fellegi-Sunter, RoBERTa, Ensemble).

### Final Model Comparison

| Model | Accuracy | Precision | Recall | F1 |
|-------|----------|-----------|--------|----|
| **Fellegi-Sunter** | **100.0%** | 1.0000 | 1.0000 | 1.0000 |
| RoBERTa | 99.9% | 0.9811 | 1.0000 | 0.9905 |
| **Ensemble (alpha = 0.6)** | **100.0%** | 1.0000 | 1.0000 | 1.0000 |

### Output Plots

- **`model_comparison_curves.png`** -- Side-by-side ROC curves and Precision-Recall curves for all three models
- **`confusion_matrices_comparison.png`** -- Confusion matrices for Fellegi-Sunter, RoBERTa, and Ensemble side by side

### Key Findings

- All three models achieve near-perfect performance; the differences are at the margin
- RoBERTa's slightly lower precision (0.9811 vs 1.0000) indicates a few false positives that the probabilistic model avoids
- The ensemble inherits the best properties of both: FS's precision and RoBERTa's complementary signal

---

## 18. Generated Output Files

| File | Description |
|------|-------------|
| `params_learned.json` | Complete learned model parameters (thresholds, m/u probs, decision thresholds, performance metrics, dataset info) |
| `fypfs_analysis.png` | Core Fellegi-Sunter analysis plots (feature weights, score distributions, ROC/PR curves, confusion matrix) |
| `calibration_analysis.png` | Reliability diagrams comparing FS and RoBERTa calibration |
| `probability_distribution_comparison.png` | Probability distribution histograms for matches vs non-matches |
| `model_comparison_curves.png` | Side-by-side ROC and PR curves for all three models |
| `confusion_matrices_comparison.png` | Side-by-side confusion matrices for all three models |
| `roberta-service/roberta_entity_matcher_best.pt` | Fine-tuned RoBERTa model weights |
| `roberta-service/roberta_optimal_threshold.txt` | RoBERTa's optimal classification threshold |

---

## 19. Key Findings and Conclusions

### Model Performance

1. **Fellegi-Sunter achieves perfect test performance** (100% across all metrics) on NASDAQ entity resolution
2. **RoBERTa achieves 99.9% accuracy** but with slightly lower precision (0.9811), producing a few false positives
3. **The ensemble at alpha = 0.6** matches FS's perfect performance, confirming FS dominance

### Feature Importance

4. **Company name is the overwhelming driver** -- removing all company features drops accuracy by 19%
5. **`company_exact` alone carries the model** -- the only single feature whose removal causes measurable degradation
6. Other attributes (security, symbol, market category, financial status) are individually redundant at the current operating point

### Methodological Insights

7. **Independence assumption violation is benign** -- despite using 3 correlated measures per attribute, the 15-feature model vastly outperforms the 5-feature grouped model (-23% accuracy)
8. **FS has superior probability calibration** (ECE = 0.0003 vs RoBERTa's 0.0040) -- its confidence scores are more trustworthy for downstream use
9. **Traditional probabilistic methods can outperform deep learning** on structured datasets with clear, well-defined comparison features
10. **The neutral prior (lambda = 0.5)** is the right choice for user-facing matching systems where queries are intentional, avoiding the extreme skew of the true dataset prior (0.008%)

### Production Readiness

- No infinity or NaN values in any parameter
- All thresholds bounded and validated
- Fallback mechanisms in place for low-variation features
- Laplace smoothing prevents zero-probability issues
- Parameters serialised to JSON for deployment
