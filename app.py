from flask import Flask, request, jsonify
from flask_cors import CORS
import torch
import torch.nn as nn
import numpy as np
from collections import Counter
import json
import os
import hashlib
import requests
from dotenv import load_dotenv

load_dotenv()

app = Flask(__name__)
CORS(app)  # Enable CORS for all origins

# Model class definition (must match training)
class BiLSTMClassifier(nn.Module):
    def __init__(self, vocab_size, embed_dim=300, hidden_dim=256, num_layers=2, dropout=0.3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, num_layers=num_layers,
                            bidirectional=True, batch_first=True, dropout=dropout)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim * 2, 2)  # binary classification
    
    def forward(self, x):
        x = self.embedding(x)
        x, _ = self.lstm(x)
        x = x.mean(dim=1)  # mean pooling
        x = self.dropout(x)
        return self.fc(x)

# Global variables
model = None
vocab = None
device = None
vocab_size = 0
_use_hash_indexing = False

def load_model_and_vocab():
    global model, vocab, device, vocab_size, _use_hash_indexing
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Load vocab if available
    if os.path.exists("vocab.json"):
        with open("vocab.json", "r") as f:
            vocab = json.load(f)
        vocab_size = len(vocab)
        _use_hash_indexing = False
    else:
        # Fallback minimal vocab; we will infer vocab_size from checkpoint and use hashing
        print("Warning: vocab.json not found. Falling back to hashed indexing; predictions may be unreliable.")
        vocab = {"<pad>": 0, "<unk>": 1}
        _use_hash_indexing = True
        vocab_size = len(vocab)  # temporary; may be replaced after loading checkpoint
    
    state_dict = None
    if os.path.exists("bilstm_model.pt"):
        # Peek state dict to get expected embedding shape
        state_dict = torch.load("bilstm_model.pt", map_location=device)
        if isinstance(state_dict, dict) and "embedding.weight" in state_dict:
            emb_shape = state_dict["embedding.weight"].shape
            if len(emb_shape) == 2:
                inferred_vocab_size, inferred_embed_dim = emb_shape
                vocab_size = max(vocab_size, inferred_vocab_size)
                print(f"Inferred vocab_size from checkpoint: {inferred_vocab_size}, embed_dim: {inferred_embed_dim}")
    else:
        print("Warning: bilstm_model.pt not found. Using untrained model.")
    
    # Initialize model with final vocab_size
    model = BiLSTMClassifier(vocab_size=vocab_size)
    
    # Load weights if available
    if state_dict is not None:
        model.load_state_dict(state_dict)
        print("Model loaded successfully from bilstm_model.pt")
    
    model.to(device)
    model.eval()
    print(f"Model initialized with vocab_size={vocab_size}")

def tokenize(text):
    """Tokenize text by splitting on whitespace and converting to lowercase."""
    return text.lower().split()

def _hash_to_index(token: str, vocab_size: int) -> int:
    if vocab_size <= 2:
        return 1  # <unk>
    # Reserve 0 for <pad>, 1 for <unk>, hash into [2, vocab_size-1]
    h = int(hashlib.md5(token.encode("utf-8")).hexdigest(), 16)
    return 2 + (h % (vocab_size - 2))

def encode(text, vocab, max_len=256):
    """Encode text to token IDs."""
    tokens = tokenize(text)[:max_len]
    if _use_hash_indexing:
        ids = [_hash_to_index(t, vocab_size) for t in tokens]
        pad_id = 0
    else:
        ids = [vocab.get(t, vocab.get("<unk>", 1)) for t in tokens]
        pad_id = vocab.get("<pad>", 0)
    return ids + [pad_id] * (max_len - len(ids))

def classify_with_gemini(text: str):
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY not set")
    model_name = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent"
    headers = {"x-goog-api-key": api_key}

    system_instructions = (
        "You are a strict JSON classifier. Given a news text, classify it as 'Fake' or 'True'. "
        "Respond with only compact JSON: {\"prediction\": \"Fake|True\", \"confidence\": number between 0 and 1}. "
        "No extra text."
    )
    payload = {
        "contents": [
            {
                "role": "user",
                "parts": [
                    {"text": system_instructions + "\n\nText:\n" + text}
                ]
            }
        ],
        "generationConfig": {"temperature": 0}
    }

    try:
        r = requests.post(url, headers=headers, json=payload, timeout=20)
    except Exception as e:
        return {"provider": "gemini", "error": str(e), "status": 0}

    if r.status_code == 429:
        return {"provider": "gemini", "error": "rate_limited", "status": 429}
    if r.status_code >= 400:
        # Avoid echoing the key; do not include URL
        try:
            err = r.json()
        except Exception:
            err = {"message": r.text}
        return {"provider": "gemini", "error": err, "status": r.status_code}

    data = r.json()
    # Extract model text
    cand = (data.get("candidates") or [{}])[0]
    parts = ((cand.get("content") or {}).get("parts") or [{}])
    out_text = parts[0].get("text", "").strip()

    try:
        obj = json.loads(out_text)
        pred_raw = str(obj.get("prediction", "")).strip().lower()
        prediction = "Fake" if "fake" in pred_raw else ("True" if "true" in pred_raw else "Unknown")
        conf = obj.get("confidence", None)
        try:
            confidence = float(conf) if conf is not None else None
        except Exception:
            confidence = None
    except Exception:
        # Heuristic fallback parsing
        low = out_text.lower()
        prediction = "Fake" if "fake" in low else ("True" if "true" in low else "Unknown")
        confidence = None

    return {
        "provider": "gemini",
        "prediction": prediction,
        "confidence": confidence,
    }

@app.route('/')
def index():
    """Serve the HTML page."""
    return """
    <!DOCTYPE html>
    <html>
    <head><title>News Analyzer API</title></head>
    <body>
        <h1>News Analyzer API</h1>
        <p>API endpoint: POST /api/predict</p>
        <p>Model status: {'Loaded' if model is not None else 'Not loaded'}</p>
    </body>
    </html>
    """

@app.route('/api/predict', methods=['POST'])
def predict():
    """Predict if news is fake or true."""
    try:
        data = request.get_json()
        text = data.get('text', '')
        
        if not text:
            return jsonify({'error': 'No text provided'}), 400
        
        if len(text) < 20:
            return jsonify({'error': 'Text too short (minimum 20 characters)'}), 400
        
        # If Gemini API key is set, use hosted classification
        if os.getenv("GEMINI_API_KEY"):
            gem = classify_with_gemini(text)
            # If rate limited, transparently fall back to local model
            if isinstance(gem, dict) and gem.get("status") == 429:
                pass  # fall through to local
            elif isinstance(gem, dict) and gem.get("error"):
                return jsonify(gem), int(gem.get("status") or 502)
            else:
                return jsonify(gem)

        # Local model fallback
        encoded_text = encode(text, vocab)
        input_tensor = torch.tensor([encoded_text], dtype=torch.long).to(device)
        with torch.no_grad():
            outputs = model(input_tensor)
            probabilities = torch.nn.functional.softmax(outputs, dim=1)
            prediction = outputs.argmax(dim=1).item()
            confidence = probabilities[0][prediction].item()
        label = "Fake" if prediction == 1 else "True"
        result = {
            'provider': 'local',
            'prediction': label,
            'confidence': confidence,
            'probabilities': {
                'True': probabilities[0][0].item(),
                'Fake': probabilities[0][1].item()
            },
            'note': 'Using hashed indexing fallback; results may be unreliable.' if _use_hash_indexing else ''
        }
        return jsonify(result)
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/health', methods=['GET'])
def health():
    """Health check endpoint."""
    return jsonify({
        'status': 'healthy',
        'provider': 'gemini' if os.getenv('GEMINI_API_KEY') else 'local',
        'model_loaded': model is not None,
        'vocab_size': vocab_size
    })

if __name__ == '__main__':
    load_model_and_vocab()
    print("Starting Flask server...")
    app.run(debug=True, host='0.0.0.0', port=5000)
