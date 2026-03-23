#!/usr/bin/env python3
# roberta flask server - serves the fine-tuned model over a REST api

from flask import Flask, request, jsonify
from flask_cors import CORS
import torch
from transformers import RobertaTokenizer, RobertaForSequenceClassification
import os

app = Flask(__name__)
CORS(app)

# gonna store these globally so the routes can access them
model = None
tokenizer = None
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def load_model():
    # loads the model weights from disk
    global model, tokenizer

    print("Loading RoBERTa model...")

    # grab the tokenizer
    tokenizer = RobertaTokenizer.from_pretrained('roberta-base')

    # init the model with 2 labels (match / no match)
    model = RobertaForSequenceClassification.from_pretrained(
        'roberta-base',
        num_labels=2
    )

    # try to load our fine-tuned weights, otherwise just use base roberta
    model_path = 'roberta_entity_matcher_best.pt'
    if os.path.exists(model_path):
        print(f"Loading trained weights from {model_path}")
        model.load_state_dict(torch.load(model_path, map_location=device))
        print("Loaded trained model")
    else:
        print("WARNING: No trained model found, using base RoBERTa")
        print(f"  Please place {model_path} in this directory")

    model.to(device)
    model.eval()

    print(f"Model loaded on device: {device}")

@app.route('/health', methods=['GET'])
def health():
    # just a quick health check so we know the server is alive
    return jsonify({
        'status': 'healthy',
        'model_loaded': model is not None,
        'device': str(device)
    })

@app.route('/predict', methods=['POST'])
def predict():
    # takes two records as json, runs them through roberta, returns match prediction
    try:
        data = request.json
        record1 = data['record1']
        record2 = data['record2']

        # format the records into text strings (same format we used during training)
        text1 = (f"Company: {record1.get('companyName', '')} | "
                f"Symbol: {record1.get('symbol', '')} | "
                f"Security: {record1.get('securityName', '')} | "
                f"Market: {record1.get('marketCategory', '')} | "
                f"Status: {record1.get('financialStatus', '')}")

        text2 = (f"Company: {record2.get('companyName', '')} | "
                f"Symbol: {record2.get('symbol', '')} | "
                f"Security: {record2.get('securityName', '')} | "
                f"Market: {record2.get('marketCategory', '')} | "
                f"Status: {record2.get('financialStatus', '')}")

        # tokenize the pair
        encoding = tokenizer(
            text1,
            text2,
            add_special_tokens=True,
            max_length=128,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )

        # run through the model
        with torch.no_grad():
            input_ids = encoding['input_ids'].to(device)
            attention_mask = encoding['attention_mask'].to(device)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask
            )

            logits = outputs.logits
            probs = torch.softmax(logits, dim=1)
            match_probability = probs[0][1].item()
            non_match_probability = probs[0][0].item()
            prediction = torch.argmax(logits, dim=1).item()

        # build the response json
        result = {
            'probability': match_probability,
            'non_match_probability': non_match_probability,
            'prediction': 'ITS A MATCH' if prediction == 1 else 'ITS NOT A MATCH',
            'isMatch': prediction == 1,
            'confidence': 'High' if match_probability > 0.8 or match_probability < 0.2 else
                         'Medium' if match_probability > 0.6 or match_probability < 0.4 else 'Low',
            'model': 'RoBERTa',
            'method': 'Deep learning transformer (125M parameters)'
        }

        return jsonify(result)

    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/compare', methods=['POST'])
def compare():
    # full comparison - returns results in the same shape as the node backend
    try:
        data = request.json
        record1 = data['record1']
        record2 = data['record2']

        # get the prediction from the other endpoint
        pred_response = predict()
        if pred_response.status_code != 200:
            return pred_response

        result = pred_response.get_json()

        # match the format the frontend expects
        return jsonify({
            'record1': record1,
            'record2': record2,
            'result': {
                'probability': result['probability'],
                'prediction': result['prediction'],
                'isMatch': result['isMatch'],
                'confidence': result['confidence'],
                'model': 'RoBERTa',
                'modelInfo': {
                    'name': 'roberta-base',
                    'parameters': '125M',
                    'method': 'Deep learning transformer',
                    'matchConfidence': result['probability'],
                    'nonMatchConfidence': result['non_match_probability']
                }
            }
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    # load model before we start serving requests
    load_model()

    # start it up
    port = int(os.environ.get('PORT', 5001))
    print(f"\n{'='*60}")
    print(f"RoBERTa Entity Matching Service")
    print(f"{'='*60}")
    print(f"Starting server on port {port}...")
    print(f"Device: {device}")
    print(f"{'='*60}\n")

    app.run(host='0.0.0.0', port=port, debug=False)
