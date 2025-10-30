from flask import Flask, request, jsonify
import joblib
import os
import pandas as pd
import numpy as np

app = Flask(__name__)

# Load ML models
models_dir = os.path.join(os.path.dirname(__file__), '..', 'models')
try:
    nb_model = joblib.load(os.path.join(models_dir, 'naive_bayes_model.pkl'))
except Exception as e:
    print(f"Failed to load Naive Bayes model: {e}")
    nb_model = None
try:
    svm_model = joblib.load(os.path.join(models_dir, 'svm_model.pkl'))
except Exception as e:
    print(f"Failed to load SVM model: {e}")
    svm_model = None
try:
    rf_model = joblib.load(os.path.join(models_dir, 'random_forest_model.pkl'))
except Exception as e:
    print(f"Failed to load Random Forest model: {e}")
    rf_model = None
try:
    xgb_model = joblib.load(os.path.join(models_dir, 'xgboost_model.pkl'))
except Exception as e:
    print(f"Failed to load XGBoost model: {e}")
    xgb_model = None
try:
    tfidf_vectorizer = joblib.load(os.path.join(models_dir, 'tfidf_vectorizer.pkl'))
except Exception as e:
    print(f"Failed to load TF-IDF vectorizer: {e}")
    tfidf_vectorizer = None
try:
    label_encoder = joblib.load(os.path.join(models_dir, 'label_encoder.pkl'))
except Exception as e:
    print(f"Failed to load label encoder: {e}")
    label_encoder = None
try:
    priority_encoder = joblib.load(os.path.join(models_dir, 'priority_encoder.pkl'))
except Exception as e:
    print(f"Failed to load priority encoder: {e}")
    priority_encoder = None

@app.route('/', methods=['GET'])
def home():
    return jsonify({'message': 'AI-Powered Task Management System Backend API', 'endpoints': ['/classify (POST)', '/predict_priority (POST)']})

@app.route('/classify', methods=['POST'])
def classify_task():
    if nb_model is None or svm_model is None or tfidf_vectorizer is None or label_encoder is None:
        return jsonify({'error': 'Models not loaded'}), 500
    data = request.get_json()
    if not data or 'description' not in data:
        return jsonify({'error': 'Missing description field'}), 400
    description = data['description']
    # Preprocess and classify
    processed_text = preprocess_text(description)
    desc_length = len(description)
    word_count = len(description.split())
    tfidf_features = tfidf_vectorizer.transform([processed_text])
    # Add Word2Vec and BERT embeddings (retrain models for inference)
    from gensim.models import Word2Vec
    from transformers import BertTokenizer, BertModel
    import torch
    # Retrain Word2Vec on the fly (simplified, in production load pre-trained)
    df = pd.read_csv(os.path.join(os.path.dirname(__file__), '..', 'Data', 'large_tasks.csv'))
    sentences = [desc.split() for desc in df['processed_description']]
    word2vec_model = Word2Vec(sentences, vector_size=100, window=5, min_count=1, workers=4)
    def get_word2vec_embedding(text):
        words = text.split()
        word_vectors = [word2vec_model.wv[word] for word in words if word in word2vec_model.wv]
        if word_vectors:
            return np.mean(word_vectors, axis=0)
        else:
            return np.zeros(100)
    word2vec_emb = get_word2vec_embedding(processed_text)
    # BERT embedding
    tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
    bert_model_inf = BertModel.from_pretrained('bert-base-uncased')
    inputs = tokenizer(processed_text, return_tensors='pt', truncation=True, padding=True, max_length=512)
    with torch.no_grad():
        outputs = bert_model_inf(**inputs)
    bert_emb = outputs.last_hidden_state[:, 0, :].squeeze().numpy()
    X_numeric = pd.DataFrame({'desc_length': [desc_length], 'word_count': [word_count]}).values
    X = np.hstack([tfidf_features.toarray(), word2vec_emb.reshape(1, -1), bert_emb.reshape(1, -1), X_numeric])
    nb_pred = nb_model.predict(X)[0]
    svm_pred = svm_model.predict(X)[0]
    nb_category = label_encoder.inverse_transform([nb_pred])[0]
    svm_category = label_encoder.inverse_transform([svm_pred])[0]
    return jsonify({'naive_bayes': nb_category, 'svm': svm_category})

@app.route('/predict_priority', methods=['POST'])
def predict_priority():
    if rf_model is None or tfidf_vectorizer is None or priority_encoder is None:
        return jsonify({'error': 'Models not loaded'}), 500
    data = request.get_json()
    if not data or 'description' not in data:
        return jsonify({'error': 'Missing description field'}), 400
    desc_length = len(data['description'])
    word_count = len(data['description'].split())
    # Create features similar to training
    processed_text = preprocess_text(data['description'])
    tfidf_features = tfidf_vectorizer.transform([processed_text])
    # Add Word2Vec and BERT embeddings (retrain models for inference)
    from gensim.models import Word2Vec
    from transformers import BertTokenizer, BertModel
    import torch
    # Retrain Word2Vec on the fly (simplified, in production load pre-trained)
    df = pd.read_csv(os.path.join(os.path.dirname(__file__), '..', 'Data', 'large_tasks.csv'))
    sentences = [desc.split() for desc in df['processed_description']]
    word2vec_model = Word2Vec(sentences, vector_size=100, window=5, min_count=1, workers=4)
    def get_word2vec_embedding(text):
        words = text.split()
        word_vectors = [word2vec_model.wv[word] for word in words if word in word2vec_model.wv]
        if word_vectors:
            return np.mean(word_vectors, axis=0)
        else:
            return np.zeros(100)
    word2vec_emb = get_word2vec_embedding(processed_text)
    # BERT embedding
    tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
    bert_model_inf = BertModel.from_pretrained('bert-base-uncased')
    inputs = tokenizer(processed_text, return_tensors='pt', truncation=True, padding=True, max_length=512)
    with torch.no_grad():
        outputs = bert_model_inf(**inputs)
    bert_emb = outputs.last_hidden_state[:, 0, :].squeeze().numpy()
    X_numeric = pd.DataFrame({'desc_length': [desc_length], 'word_count': [word_count]}).values
    X = np.hstack([tfidf_features.toarray(), word2vec_emb.reshape(1, -1), bert_emb.reshape(1, -1), X_numeric])
    rf_pred = rf_model.predict(X)[0]
    if xgb_model is not None:
        xgb_pred = xgb_model.predict(X)[0]
        predicted_num = int((rf_pred + xgb_pred) / 2)
        predicted_priority = priority_encoder.inverse_transform([predicted_num])[0]
    else:
        predicted_priority = priority_encoder.inverse_transform([rf_pred])[0]
    return jsonify({'predicted_priority': predicted_priority})

def preprocess_text(text):
    import nltk
    from nltk.corpus import stopwords
    from nltk.stem import PorterStemmer
    import re

    nltk.download('stopwords', quiet=True)
    stemmer = PorterStemmer()
    stop_words = set(stopwords.words('english'))

    text = re.sub(r'\W', ' ', text.lower())
    words = text.split()
    words = [stemmer.stem(word) for word in words if word not in stop_words]
    return ' '.join(words)

if __name__ == '__main__':
    app.run(debug=True)
