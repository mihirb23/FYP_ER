# RoBERTa Entity Matching Service

This service provides RoBERTa-based deep learning entity resolution to complement the Fellegi-Sunter probabilistic model.

## Setup

### 1. Install Python Dependencies

```bash
cd roberta-service
pip install -r requirements.txt
```

### 2. Place Your Trained Model

Place your trained RoBERTa model file in this directory:
- File name: `roberta_entity_matcher_best.pt`
- This file is created by training the RoBERTa model in your Jupyter notebook

If the model file is not found, the service will use the base RoBERTa model (not trained on your data).

### 3. Start the Service

```bash
python roberta_server.py
```

The service will start on **port 5001** by default.

## Usage

The Node.js backend automatically calls this service when you select "RoBERTa" as the model in the frontend.

### Manual API Testing

```bash
curl -X POST http://localhost:5001/predict \
  -H "Content-Type: application/json" \
  -d '{
    "record1": {
      "companyName": "Apple Inc.",
      "securityName": "Apple Inc. Common Stock",
      "symbol": "AAPL",
      "marketCategory": "Q",
      "financialStatus": "N"
    },
    "record2": {
      "companyName": "Apple Inc.",
      "securityName": "Apple Inc. Warrant",
      "symbol": "AAPLW",
      "marketCategory": "G",
      "financialStatus": "N"
    }
  }'
```

## Architecture

- **Port**: 5001 (don't conflict with backend on 5000)
- **Model**: RoBERTa-base (125M parameters)
- **Framework**: Flask + PyTorch + Transformers
- **Input**: Two entity records with 5 attributes each
- **Output**: Match probability and prediction

## Integration

The system now supports two models:

1. **Fellegi-Sunter** (Default)
   - Probabilistic model
   - 15 hand-crafted features
   - Fast inference
   - Interpretable weights

2. **RoBERTa** (Deep Learning)
   - Transformer model
   - 125M learned parameters
   - Automatic feature learning
   - Higher accuracy on complex patterns

Select the model in the frontend dropdown before comparing records.
