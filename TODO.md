# TODO: Fix Model Saving and Prediction Errors

## Backend Fixes (backend/simple_app.py)
- [x] Add try-except blocks for loading all models to prevent crashes if files are missing.
- [x] In classify_task endpoint: Use label_encoder.inverse_transform to convert encoded category predictions (e.g., 1 -> 'Health') for naive_bayes and svm.
- [x] In predict_priority endpoint: Ensure priority predictions are mapped to strings ('Low', 'Medium', 'High') using priority_encoder.inverse_transform if averaging integers.
- [x] Add input validation for missing 'description' field (already partially done, confirm).
- [x] Update classify_task and predict_priority to include Word2Vec and BERT embeddings for full feature compliance.

## Frontend Fixes (frontend/simple_app.py)
- [x] Add try-except blocks for loading models to handle missing files gracefully.
- [x] In AI Suggestions section: Use label_encoder.inverse_transform for category classifications to show strings instead of numbers.
- [x] In Add Task section: Ensure priority prediction returns string and handles type mismatches.
- [x] Fix any type errors in predictions (e.g., ensure predictions are strings).
- [x] Update Add Task and AI Suggestions to include Word2Vec and BERT embeddings for full feature compliance.

## Testing
- [x] Run backend API and test /classify and /predict_priority endpoints with sample inputs.
- [x] Run frontend Streamlit app and test AI Suggestions and Add Task features.
- [x] Verify models load without errors and predictions are human-readable.
- [x] Check for any remaining crashes or type mismatches.

## Model Saving Verification
- [x] Confirm all models (naive_bayes, svm, random_forest, xgboost, tfidf_vectorizer, label_encoder, priority_encoder) are saved in models/ directory.
- [x] Ensure train_final.py saves xgboost_model.pkl and priority_encoder.pkl correctly.
- [x] Note: Word2Vec and BERT models not saved due to serialization issues; retrained during inference.

## Feature Enhancements
- [x] Added Word2Vec (100-dim) and BERT (768-dim) embeddings to feature extraction in train_final.py.
- [x] Updated backend and frontend to use embeddings during inference.
- [x] Verified models trained on large_tasks.csv with concatenated features (TF-IDF + Word2Vec + BERT + numeric).
- [x] Updated final_summary.txt to reflect Word2Vec/BERT inclusion and note on model saving.
