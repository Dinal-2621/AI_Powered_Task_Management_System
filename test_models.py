import joblib
import os

print('Loading models...')
models_dir = 'models'
try:
    nb = joblib.load(os.path.join(models_dir, 'naive_bayes_model.pkl'))
    print('Naive Bayes loaded')
except Exception as e:
    print(f'Naive Bayes error: {e}')
try:
    svm = joblib.load(os.path.join(models_dir, 'svm_model.pkl'))
    print('SVM loaded')
except Exception as e:
    print(f'SVM error: {e}')
try:
    rf = joblib.load(os.path.join(models_dir, 'random_forest_model.pkl'))
    print('Random Forest loaded')
except Exception as e:
    print(f'Random Forest error: {e}')
try:
    xgb = joblib.load(os.path.join(models_dir, 'xgboost_model.pkl'))
    print('XGBoost loaded')
except Exception as e:
    print(f'XGBoost error: {e}')
try:
    tfidf = joblib.load(os.path.join(models_dir, 'tfidf_vectorizer.pkl'))
    print('TF-IDF loaded')
except Exception as e:
    print(f'TF-IDF error: {e}')
try:
    le_cat = joblib.load(os.path.join(models_dir, 'label_encoder.pkl'))
    print('Label Encoder loaded')
except Exception as e:
    print(f'Label Encoder error: {e}')
try:
    le_pri = joblib.load(os.path.join(models_dir, 'priority_encoder.pkl'))
    print('Priority Encoder loaded')
except Exception as e:
    print(f'Priority Encoder error: {e}')
print('All models loaded successfully.')
