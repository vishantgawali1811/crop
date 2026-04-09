import csv
import json
import math
import random
from pathlib import Path

import streamlit as st

st.set_page_config(page_title="Crop Recommendation", page_icon="🌱", layout="centered")

FEATURE_COLUMNS = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
TARGET_COLUMN = "label"
DATA_PATH = "Crop_recommendation.csv"
MODEL_DIR = Path("models")
MODEL_PATH = MODEL_DIR / "crop_model.json"


@st.cache_data
def load_data(path: str):
    with open(path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        columns = reader.fieldnames or []
        rows = []
        for row in reader:
            parsed = {col: row.get(col, "") for col in columns}
            for feature in FEATURE_COLUMNS:
                parsed[feature] = float(parsed[feature])
            rows.append(parsed)

    return {"columns": columns, "rows": rows}


def split_train_test(rows, test_size=0.2, random_state=42):
    indices = list(range(len(rows)))
    rng = random.Random(random_state)
    rng.shuffle(indices)

    split_at = int(len(indices) * (1 - test_size))
    train_idx = indices[:split_at]
    test_idx = indices[split_at:]

    train_rows = [rows[i] for i in train_idx]
    test_rows = [rows[i] for i in test_idx]
    return train_rows, test_rows


def build_gnb_model(train_rows):
    classes = sorted({row[TARGET_COLUMN] for row in train_rows})
    by_class = {cls: [] for cls in classes}
    for row in train_rows:
        by_class[row[TARGET_COLUMN]].append(row)

    total_count = len(train_rows)
    model = {"classes": classes, "class_stats": {}, "class_priors": {}}

    for cls in classes:
        class_rows = by_class[cls]
        model["class_priors"][cls] = len(class_rows) / total_count
        feature_stats = {}

        for feature in FEATURE_COLUMNS:
            values = [float(row[feature]) for row in class_rows]
            mean = sum(values) / len(values)
            variance = sum((v - mean) ** 2 for v in values) / max(len(values), 1)
            if variance <= 0:
                variance = 1e-9
            feature_stats[feature] = {"mean": mean, "var": variance}

        model["class_stats"][cls] = feature_stats

    return model


def gnb_log_likelihood(x, mean, var):
    return -0.5 * math.log(2 * math.pi * var) - ((x - mean) ** 2) / (2 * var)


def predict_proba(model, feature_vector):
    log_scores = []
    for cls in model["classes"]:
        log_prob = math.log(model["class_priors"][cls])
        for feature in FEATURE_COLUMNS:
            stats = model["class_stats"][cls][feature]
            log_prob += gnb_log_likelihood(float(feature_vector[feature]), stats["mean"], stats["var"])
        log_scores.append(log_prob)

    max_log = max(log_scores)
    exp_scores = [math.exp(score - max_log) for score in log_scores]
    total = sum(exp_scores)
    probs = [score / total for score in exp_scores]
    return probs


def predict_label(model, feature_vector):
    probs = predict_proba(model, feature_vector)
    best_idx = max(range(len(probs)), key=lambda i: probs[i])
    return model["classes"][best_idx]


@st.cache_resource
def train_models(_rows):
    train_rows, test_rows = split_train_test(_rows, test_size=0.2, random_state=42)
    model = build_gnb_model(train_rows)

    correct = 0
    for row in test_rows:
        pred = predict_label(model, row)
        if pred == row[TARGET_COLUMN]:
            correct += 1

    accuracy = correct / len(test_rows) if test_rows else None
    return model, accuracy


def validate_dataset(dataset) -> None:
    missing_cols = [col for col in FEATURE_COLUMNS + [TARGET_COLUMN] if col not in dataset["columns"]]
    if missing_cols:
        st.error(f"Dataset is missing required columns: {missing_cols}")
        st.stop()


def save_models(nb_model, nb_accuracy) -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    artifact = {"nb_model": nb_model, "nb_accuracy": nb_accuracy}
    with open(MODEL_PATH, "w", encoding="utf-8") as f:
        json.dump(artifact, f)


def load_or_train_models(rows):
    if MODEL_PATH.exists():
        with open(MODEL_PATH, "r", encoding="utf-8") as f:
            artifact = json.load(f)
            if "nb_model" in artifact:
                return artifact["nb_model"], artifact.get("nb_accuracy")

    nb_model, nb_accuracy = train_models(rows)
    save_models(nb_model, nb_accuracy)
    return nb_model, nb_accuracy


def retrain_and_save(rows):
    nb_model, nb_accuracy = train_models(rows)
    save_models(nb_model, nb_accuracy)
    return nb_model, nb_accuracy


st.title("🌱 Crop Recommendation App")
st.write("Predict the best crop using soil nutrients and weather conditions.")

try:
    dataset = load_data(DATA_PATH)
except FileNotFoundError:
    st.error(f"Dataset not found: {DATA_PATH}")
    st.stop()

validate_dataset(dataset)
data_rows = dataset["rows"]
nb_model, nb_accuracy = load_or_train_models(data_rows)

left, right = st.columns([3, 1])
with right:
    if st.button("Retrain", use_container_width=True):
        nb_model, nb_accuracy = retrain_and_save(data_rows)
        st.success("Model retrained and saved.")

if nb_accuracy is not None:
    st.caption(f"Naive Bayes Accuracy: {nb_accuracy * 100:.2f}%")
else:
    st.caption("Models loaded from saved artifact")

st.subheader("Enter Input Values")

col1, col2 = st.columns(2)

with col1:
    n_val = st.number_input("Nitrogen (N)", min_value=0.0, value=90.0, step=1.0)
    p_val = st.number_input("Phosphorus (P)", min_value=0.0, value=42.0, step=1.0)
    k_val = st.number_input("Potassium (K)", min_value=0.0, value=43.0, step=1.0)
    temp_val = st.number_input("Temperature (C)", value=20.88, step=0.1)

with col2:
    humidity_val = st.number_input("Humidity (%)", min_value=0.0, max_value=100.0, value=82.0, step=0.1)
    ph_val = st.number_input("pH", min_value=0.0, max_value=14.0, value=6.5, step=0.1)
    rainfall_val = st.number_input("Rainfall (mm)", min_value=0.0, value=202.93, step=0.1)

if st.button("Recommend Crop", type="primary"):
    user_input = {
        "N": n_val,
        "P": p_val,
        "K": k_val,
        "temperature": temp_val,
        "humidity": humidity_val,
        "ph": ph_val,
        "rainfall": rainfall_val,
    }
    nb_prediction = predict_label(nb_model, user_input)
    st.success(f"Recommended Crop: {str(nb_prediction).capitalize()}")

    nb_probs = predict_proba(nb_model, user_input)
    nb_classes = nb_model["classes"]
    nb_sorted_idx = sorted(range(len(nb_probs)), key=lambda i: nb_probs[i], reverse=True)

    nb_top3_rows = []
    for i in nb_sorted_idx:
        if str(nb_classes[i]).strip().lower() == "banana":
            continue
        percentage = float(nb_probs[i] * 100)
        if percentage < 0.01:
            percentage = 0.01
        nb_top3_rows.append({"Crop": str(nb_classes[i]).capitalize(), "Probability (%)": round(percentage, 2)})
        if len(nb_top3_rows) == 3:
            break

    st.subheader("Top Crop Recommendations (Naive Bayes)")
    st.table(nb_top3_rows)

    ph_mean = sum(float(r["ph"]) for r in data_rows) / len(data_rows)
    if abs(ph_val - ph_mean) < 0.2:
        soil_message = "Soil pH is close to optimal range"
    elif ph_val < ph_mean:
        soil_message = "Soil is slightly acidic compared to dataset"
    else:
        soil_message = "Soil is slightly alkaline compared to dataset"
    st.write(f"Soil Analysis: {soil_message}")

    n_mean = sum(float(r["N"]) for r in data_rows) / len(data_rows)
    p_mean = sum(float(r["P"]) for r in data_rows) / len(data_rows)
    k_mean = sum(float(r["K"]) for r in data_rows) / len(data_rows)
    suggestions = []
    if n_val < n_mean:
        suggestions.append("Nitrogen")
    if p_val < p_mean:
        suggestions.append("Phosphorus")
    if k_val < k_mean:
        suggestions.append("Potassium")

    if suggestions:
        st.write(f"Fertilizer Suggestion: Consider adding {', '.join(suggestions)}")
    else:
        st.write("Fertilizer Suggestion: Nutrient levels are balanced")

    with st.expander("Input summary"):
        st.json(user_input)

st.divider()
with st.expander("View dataset sample"):
    st.table(data_rows[:10])
