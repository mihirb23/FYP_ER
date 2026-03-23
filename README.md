# Entity Resolution with Fellegi-Sunter Model and RoBERTa

**Final Year Project** | Nanyang Technological University
**Author**: Mihir Varma Bhupathiraju
**Supervisor**: Dr. Timothy van Bremen
**Programme**: Data Science and Artificial Intelligence

## Abstract

Entity resolution is the task of identifying which records within a database refer to the same real-world entity. This project presents two complementary approaches for financial entity resolution: an enhanced **Fellegi-Sunter** probabilistic model and a **RoBERTa** transformer-based deep learning model, evaluated on NASDAQ (5,008 records) and NYSE (7,003 records) listings data.

A central contribution is the identification of a previously overlooked flaw in how dataset priors are applied within interactive entity resolution systems. The standard dataset prior (8.33 x 10^-5 for NASDAQ) produces catastrophically low match probabilities even for identical company names, predicting only 8.38% match probability for records that clearly belong to the same entity. Adopting a **neutral prior** (lambda = 0.5) transforms the classifier from 34.2% to **100% edge case accuracy**.

### Key Results

| Model | NASDAQ Accuracy | NASDAQ F1 | NYSE F1 (no retraining) |
|-------|----------------|-----------|------------------------|
| Fellegi-Sunter (Neutral Prior) | 100.0% | 1.0000 | 99.81% |
| RoBERTa | 99.9% | 0.9905 | 70.68% |
| Ensemble (alpha=0.6) | 100.0% | 1.0000 | 77.34% |
| RoBERTa (NYSE fine-tuned) | — | — | 100.00% |

The Fellegi-Sunter model generalises robustly across exchanges without retraining, while RoBERTa suffers a 28.6% F1 drop on NYSE but fully recovers to 100% F1 after a single epoch of domain adaptation.

## Architecture

The system follows a three-tier microservice architecture:

```
React Frontend (port 5174) --> Node.js Backend (port 5002) --> Flask ML Service (port 5001)
```

- **Frontend**: React + Vite single-page application for record search, model selection, and result display
- **Backend**: Express server implementing Fellegi-Sunter inference with 15 features (5 attributes x 3 similarity types), loads learned parameters from `data/params_learned.json`
- **Flask Service**: Python server running RoBERTa inference via HuggingFace Transformers, exposes `/compare` endpoint

## Fellegi-Sunter Model

- **15 features**: 5 attributes (company name, security name, symbol, market category, financial status) x 3 similarity types (exact match, Jaccard, TF-IDF cosine)
- **Neutral prior**: lambda = 0.5 (prior weight = 0.0), allowing feature evidence to drive classification
- **Dominant feature**: `company_exact` with m=0.99, u=0.01 (log weight +6.64)
- **Adaptive thresholds**: 0.42 (same company name), 0.70 (default), 0.90 (different company name)
- **Calibration**: ECE = 0.0003 (near-perfect)

## RoBERTa Model

- **Architecture**: roberta-base, 125M parameters, num_labels=2, max_length=128
- **Input format**: `Company: {name} | Symbol: {sym} | Security: {sec} | Market: {cat} | Status: {status}`
- **Training**: AdamW, lr=1e-5, batch_size=16, 20 epochs, patience=5, 10% warmup, gradient clipping max_norm=1.0
- **Threshold**: Optimised via Youden's J statistic (TPR - FPR)
- **Ensemble**: P_ensemble = 0.6 * P_FS + 0.4 * P_RoBERTa, match if > 0.5

## Project Structure

```
ER/
├── backend/                  # Node.js Express API
│   ├── server.js             # Fellegi-Sunter inference + API routing
│   └── package.json
├── frontend/                 # React + Vite UI
│   ├── src/
│   │   ├── App.jsx           # Main UI with model selector
│   │   └── App.css
│   └── vite.config.js
├── roberta-service/          # Python Flask ML service
│   ├── roberta_server.py     # RoBERTa inference server
│   ├── requirements.txt
│   ├── roberta_entity_matcher_best.pt
│   └── roberta_nyse_finetuned.pt
├── data/                     # Datasets and learned parameters
│   ├── nasdaq.csv
│   ├── nyse.csv
│   ├── nyse_formatted.csv
│   └── params_learned.json
├── notebooks/                # Jupyter notebooks
│   ├── erfs.ipynb            # Fellegi-Sunter training & evaluation
│   ├── erfs_executed.ipynb   # Executed version with outputs
│   ├── roberta.ipynb         # RoBERTa training pipeline
│   ├── nyse_finetune.ipynb   # NYSE domain adaptation
│   └── FYP_FSM_*.ipynb       # Earlier experiments
├── plots/                    # Generated analysis plots
├── diagrams/                 # Architecture & result diagrams
├── docs/                     # Reports and documentation
├── scripts/                  # Standalone evaluation scripts
│   └── nyse_evaluation.py
├── config/                   # Configuration files
│   ├── roberta-test-report.json
│   └── roberta_optimal_threshold.txt
└── README.md
```

## Running the System

### 1. Backend
```bash
cd backend
npm install
node server.js
# Runs on http://localhost:5002
```

### 2. Frontend
```bash
cd frontend
npm install
npm run dev
# Runs on http://localhost:5174
```

### 3. RoBERTa Service (optional)
```bash
cd roberta-service
pip install -r requirements.txt
python3 roberta_server.py
# Runs on http://localhost:5001
```

### 4. Upload Data
Open http://localhost:5174 and upload `data/nasdaq.csv` (or `data/nyse.csv`) via the upload button.

## Usage

1. **Search** for two records using the side-by-side search panels
2. **Select a model**: Fellegi-Sunter, RoBERTa, or Ensemble
3. **Compare**: View match probability, confidence, and feature breakdown

## Cross-Source Evaluation

Training on NASDAQ and testing on NYSE (28,028 pairs) reveals:
- **Fellegi-Sunter**: 99.97% accuracy, 8 total errors — generalises via domain-agnostic string similarity features
- **RoBERTa**: 95.99% accuracy, 1,124 errors — suffers from distribution shift in vocabulary/naming conventions
- **Domain adaptation**: Fine-tuning RoBERTa on NYSE recovers to 100% F1 in 1 epoch

## References

- Fellegi, I.P. and Sunter, A.B. (1969). "A Theory for Record Linkage." *JASA*, 64(328), 1183-1210.
- Liu, Y. et al. (2019). "RoBERTa: A Robustly Optimized BERT Pretraining Approach." *arXiv:1907.11692*.
- Singla, P. and Domingos, P. (2006). "Entity Resolution with Markov Logic." *ICDM*, 572-582.

---

**Built by Mihir Bhupathiraju** | NTU DSAI | AY2025 Semester 2
