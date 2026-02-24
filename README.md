# News Analyzer - BiLSTM Fake News Detection
<p align="center">
  <img src="https://komarev.com/ghpvc/?username=AmateurMind&repo=news-analyzer-extention&color=blue" />
</p>
A web application that uses a BiLSTM deep learning model to classify news articles as real or fake.

## Features

- **Real-time prediction**: Enter news text and get instant classification
- **Confidence scoring**: See how confident the model is in its prediction
- **Modern UI**: Clean, responsive design with gradient styling
- **RESTful API**: Flask backend with JSON API endpoints

## Project Structure

```
├── app.py                 # Flask backend server
├── bilstm_model.pt        # Trained PyTorch model
├── index.html             # Main web page
├── style.css              # Styling
├── script.js              # Frontend JavaScript
├── requirements.txt       # Python dependencies
└── README.md             # This file
```

## Installation

1. **Install Python dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Start the Flask server:**
   ```bash
   python app.py
   ```

3. **Open the web page:**
   - Open `index.html` in your browser
   - Or visit `http://localhost:5000` to see the API status

## Usage

### Web Interface
1. Open `index.html` in your browser
2. Paste a news article into the text area
3. Click "Analyze News"
4. View the prediction (True/Fake) and confidence score

### API Endpoints

#### Predict News
```bash
POST http://localhost:5000/api/predict
Content-Type: application/json

{
  "text": "Your news article text here..."
}
```

**Response:**
```json
{
  "prediction": "True",
  "confidence": 0.9567,
  "probabilities": {
    "True": 0.9567,
    "Fake": 0.0433
  }
}
```

#### Health Check
```bash
GET http://localhost:5000/api/health
```

**Response:**
```json
{
  "status": "healthy",
  "model_loaded": true,
  "vocab_size": 23456
}
```

## Model Details

- **Architecture**: BiLSTM (Bidirectional LSTM)
- **Embedding Dimension**: 300
- **Hidden Dimension**: 256
- **Layers**: 2
- **Dropout**: 0.3
- **Max Sequence Length**: 256 tokens
- **Vocabulary**: Tokenized from training data (minimum frequency: 2)

## Note

The model requires the `vocab.json` file to properly tokenize input text. If this file is not available, the application will use a fallback vocabulary. For best results, make sure `vocab.json` is present in the same directory as `bilstm_model.pt`.

## Troubleshooting

### "Model not loaded" error
- Make sure `bilstm_model.pt` exists in the project directory
- The model file is approximately 140MB (PyTorch binary format)

### Connection refused error
- Ensure Flask server is running on port 5000
- Check if another application is using port 5000

### Vocabulary issues
- If predictions are inaccurate, you may need to regenerate `vocab.json` from your training data
