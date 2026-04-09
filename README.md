# Crop Recommendation Streamlit App

This project provides a Streamlit interface for crop recommendation using Gaussian Naive Bayes.

## Features

- Predict a recommended crop from soil and weather inputs
- Show top-3 crop recommendations with probabilities
- Provide soil pH analysis based on dataset averages
- Suggest fertilizer nutrients (N/P/K) based on data-driven comparison
- Retrain models directly from the app using the Retrain button

## Project Files

- app.py: Streamlit web application
- train_model.py: Optional training utility script
- Crop_recommendation.csv: Input dataset
- models/crop_model.joblib: Saved model artifact (auto-created)
- Untitled.ipynb: Notebook experiments and model exploration

## Setup

1. Install dependencies

```bash
pip install -r requirements.txt
```

2. Optional: train from script

```bash
python train_model.py
```

3. Run Streamlit app

```bash
streamlit run app.py
```

## Input Features

- N (Nitrogen)
- P (Phosphorus)
- K (Potassium)
- temperature
- humidity
- ph
- rainfall

## Model Artifact Behavior

- If models/crop_model.joblib exists, the app loads the saved Naive Bayes model and metric.
- If no artifact exists, the app retrains and saves a new artifact.
- Press Retrain in the UI to refresh the model.
