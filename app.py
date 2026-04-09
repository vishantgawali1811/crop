import csv
import json
import math
import os
import random
import urllib.error
import urllib.request
from pathlib import Path

import streamlit as st

st.set_page_config(page_title="Crop Recommendation", page_icon="🌱", layout="centered")

FEATURE_COLUMNS = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
TARGET_COLUMN = "label"
DATA_PATH = "Crop_recommendation.csv"
MODEL_DIR = Path("models")
MODEL_PATH = MODEL_DIR / "crop_model.json"
GEMINI_MODEL = "gemini-2.0-flash"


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


def get_gemini_api_key() -> str:
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if key:
        return key

    try:
        secret_key = st.secrets.get("GEMINI_API_KEY", "").strip()
        if secret_key:
            return secret_key
    except Exception:
        pass

    return ""


def strip_json_fence(text: str) -> str:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned[3:]
        if cleaned.lower().startswith("json"):
            cleaned = cleaned[4:]
        if cleaned.endswith("```"):
            cleaned = cleaned[:-3]
    return cleaned.strip()


def generate_profit_advice(api_key: str, crop_name: str, feature_input: dict, top_recommendations: list) -> dict:
    endpoint = (
        f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent"
        f"?key={api_key}"
    )

    prompt = (
        "You are an agriculture business advisor for India. "
        "Create a practical, profit-focused plan for the predicted crop. "
        "Use the crop input context and suggest locations where profit chance is high. "
        "Return strict JSON only with this exact schema: "
        "{"
        "\"crop\": string,"
        "\"input_fit_summary\": string,"
        "\"profit_plan_steps\": [string, string, string, string, string, string],"
        "\"best_locations\": ["
        "  {"
        "    \"state\": string,"
        "    \"city\": string,"
        "    \"district_or_region\": string,"
        "    \"land_type\": string,"
        "    \"soil_profile\": string,"
        "    \"water_availability\": string,"
        "    \"ideal_sowing_window\": string,"
        "    \"estimated_profit_score_10\": number,"
        "    \"why_best\": string"
        "  }"
        "],"
        "\"selling_strategy\": string,"
        "\"risk_controls\": [string, string, string]"
        "}. "
        "Give exactly 6 profit_plan_steps and exactly 3 best_locations sorted by highest profit score first. "
        "Keep each step actionable and specific to India mandi and supply-chain realities. "
        f"Predicted crop: {crop_name}. "
        f"Current soil-weather input: {json.dumps(feature_input)}. "
        f"Top model crop suggestions: {json.dumps(top_recommendations)}."
    )

    body = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.3, "responseMimeType": "application/json"},
    }

    req = urllib.request.Request(
        endpoint,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=45) as response:
            raw = response.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="ignore")
        if exc.code == 429:
            raise RuntimeError(
                "Gemini quota exceeded for this API key. Please enable billing or wait for quota reset, then retry."
            ) from exc
        raise RuntimeError(f"Gemini API error: {exc.code} {detail}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Network error calling Gemini: {exc.reason}") from exc

    payload = json.loads(raw)
    candidates = payload.get("candidates", [])
    if not candidates:
        raise RuntimeError("Gemini returned no candidates.")

    parts = candidates[0].get("content", {}).get("parts", [])
    if not parts:
        raise RuntimeError("Gemini returned empty response parts.")

    model_text = parts[0].get("text", "")
    cleaned_text = strip_json_fence(model_text)
    try:
        return json.loads(cleaned_text)
    except json.JSONDecodeError as exc:
        raise RuntimeError("Gemini response was not valid JSON.") from exc


def generate_fallback_profit_advice(crop_name: str, feature_input: dict) -> dict:
    crop_key = crop_name.strip().lower()

    profile_locations = {
        "cereal_wet": [
            {"state": "West Bengal", "city": "Burdwan", "district_or_region": "Purba Bardhaman", "land_type": "Lowland alluvial fields", "soil_profile": "Clay loam to alluvial", "water_availability": "Canal plus monsoon", "ideal_sowing_window": "Jun-Jul", "estimated_profit_score_10": 8.8, "why_best": "Strong mandi demand and stable paddy trade."},
            {"state": "Chhattisgarh", "city": "Raipur", "district_or_region": "Mahanadi basin", "land_type": "Medium black and alluvial lands", "soil_profile": "Clay loam", "water_availability": "Rain-fed plus irrigation", "ideal_sowing_window": "Jun-Jul", "estimated_profit_score_10": 8.3, "why_best": "Lower cost production with improving procurement."},
            {"state": "Odisha", "city": "Cuttack", "district_or_region": "Coastal Odisha", "land_type": "Deltaic plains", "soil_profile": "Alluvial clay", "water_availability": "Good monsoon water", "ideal_sowing_window": "Jun-Jul", "estimated_profit_score_10": 8.0, "why_best": "Suitable climate and nearby wholesale markets."},
        ],
        "cereal_dry": [
            {"state": "Karnataka", "city": "Hubballi", "district_or_region": "North Karnataka", "land_type": "Well-drained red loam land", "soil_profile": "Red sandy loam", "water_availability": "Moderate irrigation", "ideal_sowing_window": "Jun-Jul", "estimated_profit_score_10": 8.2, "why_best": "Strong maize trading and feed demand."},
            {"state": "Telangana", "city": "Karimnagar", "district_or_region": "Northern Telangana", "land_type": "Mixed irrigated fields", "soil_profile": "Red loam", "water_availability": "Tank and borewell", "ideal_sowing_window": "Jun", "estimated_profit_score_10": 7.9, "why_best": "Good demand from poultry-feed supply chain."},
            {"state": "Madhya Pradesh", "city": "Indore", "district_or_region": "Malwa", "land_type": "Medium black land", "soil_profile": "Loam to black soil", "water_availability": "Seasonal irrigation", "ideal_sowing_window": "Jun-Jul", "estimated_profit_score_10": 7.7, "why_best": "Efficient logistics and mandi connectivity."},
        ],
        "pulses": [
            {"state": "Madhya Pradesh", "city": "Vidisha", "district_or_region": "Central MP", "land_type": "Medium black and loamy fields", "soil_profile": "Loam with good nutrient holding", "water_availability": "Mostly rain-fed", "ideal_sowing_window": "Jun-Jul", "estimated_profit_score_10": 8.4, "why_best": "Large pulse market and lower input cost."},
            {"state": "Maharashtra", "city": "Latur", "district_or_region": "Marathwada", "land_type": "Dryland plateau", "soil_profile": "Black cotton and medium loam", "water_availability": "Low to moderate", "ideal_sowing_window": "Jun", "estimated_profit_score_10": 8.0, "why_best": "Good pulse procurement and milling demand."},
            {"state": "Rajasthan", "city": "Kota", "district_or_region": "Hadoti", "land_type": "Semi-arid cultivated land", "soil_profile": "Alluvial loam", "water_availability": "Canal support", "ideal_sowing_window": "Jun-Jul", "estimated_profit_score_10": 7.8, "why_best": "Strong wholesale market for pulses."},
        ],
        "fibers": [
            {"state": "Gujarat", "city": "Rajkot", "district_or_region": "Saurashtra", "land_type": "Medium black soils", "soil_profile": "Black soil", "water_availability": "Irrigation plus monsoon", "ideal_sowing_window": "Jun-Jul", "estimated_profit_score_10": 8.7, "why_best": "Textile and ginning ecosystem supports better prices."},
            {"state": "Maharashtra", "city": "Nagpur", "district_or_region": "Vidarbha", "land_type": "Deep black regur land", "soil_profile": "Clay-rich black soil", "water_availability": "Partial irrigation", "ideal_sowing_window": "Jun", "estimated_profit_score_10": 8.2, "why_best": "Large cotton trading hubs and warehouse access."},
            {"state": "West Bengal", "city": "Kolkata", "district_or_region": "Hooghly belt", "land_type": "Alluvial riverine land", "soil_profile": "Silty alluvial", "water_availability": "High humidity and rainfall", "ideal_sowing_window": "Mar-Apr", "estimated_profit_score_10": 7.9, "why_best": "Best supply chain for jute processing."},
        ],
        "fruits_tropical": [
            {"state": "Andhra Pradesh", "city": "Nellore", "district_or_region": "Coastal AP", "land_type": "Well-drained loamy fields", "soil_profile": "Sandy loam to loam", "water_availability": "Canal and borewell", "ideal_sowing_window": "Feb-Mar or Jun", "estimated_profit_score_10": 8.6, "why_best": "High fruit demand and strong logistics."},
            {"state": "Tamil Nadu", "city": "Coimbatore", "district_or_region": "Western TN", "land_type": "Irrigated mixed-crop land", "soil_profile": "Red loam", "water_availability": "Tank and canal mixed", "ideal_sowing_window": "Year-round staggered", "estimated_profit_score_10": 8.3, "why_best": "Strong cold-chain and urban market access."},
            {"state": "Karnataka", "city": "Mysuru", "district_or_region": "Southern Karnataka", "land_type": "Well-drained fruit orchards", "soil_profile": "Red loam to lateritic", "water_availability": "Moderate irrigation", "ideal_sowing_window": "Jun-Jul", "estimated_profit_score_10": 8.0, "why_best": "Balanced climate for tropical fruit profit."},
        ],
        "fruits_temperate": [
            {"state": "Himachal Pradesh", "city": "Shimla", "district_or_region": "Kotkhai belt", "land_type": "Terraced orchard land", "soil_profile": "Sandy loam with organic matter", "water_availability": "Snowmelt and spring water", "ideal_sowing_window": "Dormant-season planting", "estimated_profit_score_10": 8.7, "why_best": "Premium temperate fruit market realization."},
            {"state": "Jammu and Kashmir", "city": "Srinagar", "district_or_region": "Kashmir valley", "land_type": "Cool valley orchards", "soil_profile": "Loam to silt loam", "water_availability": "Canal and snow-fed", "ideal_sowing_window": "Late winter to spring", "estimated_profit_score_10": 8.5, "why_best": "High-quality fruit fetches premium rates."},
            {"state": "Uttarakhand", "city": "Nainital", "district_or_region": "Kumaon hills", "land_type": "Mountain orchard terraces", "soil_profile": "Loamy hill soil", "water_availability": "Natural springs", "ideal_sowing_window": "Spring", "estimated_profit_score_10": 8.1, "why_best": "Growing demand for hill produce."},
        ],
        "plantation": [
            {"state": "Kerala", "city": "Kozhikode", "district_or_region": "Malabar", "land_type": "Moist lateritic plantations", "soil_profile": "Lateritic loam", "water_availability": "High rainfall", "ideal_sowing_window": "Monsoon onset", "estimated_profit_score_10": 8.6, "why_best": "Established processing and export chains."},
            {"state": "Karnataka", "city": "Chikkamagaluru", "district_or_region": "Malenadu", "land_type": "Hill plantations", "soil_profile": "Forest loam", "water_availability": "Assured monsoon", "ideal_sowing_window": "Monsoon", "estimated_profit_score_10": 8.4, "why_best": "Premium coffee and spice-linked market."},
            {"state": "Tamil Nadu", "city": "Pollachi", "district_or_region": "Western Ghats foothills", "land_type": "Coconut belt", "soil_profile": "Red loam to alluvial", "water_availability": "Canal and borewell", "ideal_sowing_window": "Year-round with irrigation", "estimated_profit_score_10": 8.1, "why_best": "Strong coconut aggregation and trade network."},
        ],
    }

    crop_group_map = {
        "rice": "cereal_wet",
        "jute": "fibers",
        "maize": "cereal_dry",
        "chickpea": "pulses",
        "kidneybeans": "pulses",
        "pigeonpeas": "pulses",
        "mothbeans": "pulses",
        "mungbean": "pulses",
        "blackgram": "pulses",
        "lentil": "pulses",
        "pomegranate": "fruits_tropical",
        "banana": "fruits_tropical",
        "mango": "fruits_tropical",
        "grapes": "fruits_tropical",
        "watermelon": "fruits_tropical",
        "muskmelon": "fruits_tropical",
        "orange": "fruits_tropical",
        "papaya": "fruits_tropical",
        "apple": "fruits_temperate",
        "coconut": "plantation",
        "coffee": "plantation",
        "cotton": "fibers",
    }

    selected_group = crop_group_map.get(crop_key, "cereal_dry")
    selected_locations = profile_locations[selected_group]

    n_val = float(feature_input.get("N", 0.0))
    p_val = float(feature_input.get("P", 0.0))
    k_val = float(feature_input.get("K", 0.0))
    ph_val = float(feature_input.get("ph", 7.0))
    rain_val = float(feature_input.get("rainfall", 0.0))

    steps = [
        "Estimate per-acre cost (seed, fertilizer, labor, irrigation) and lock a target margin before sowing.",
        "Choose high-demand seed variety for local mandi and contract buyers in nearby cities.",
        "Prepare soil with balanced NPK and pH correction plan based on current input profile.",
        "Time sowing with expected monsoon and secure irrigation backup for critical crop stages.",
        "Plan harvest logistics in advance: storage, transport, and mandi arrival to avoid distress selling.",
        "Split sales: sell part at harvest and hold quality stock for better seasonal pricing.",
    ]

    fit_summary = (
        f"Current input suggests N={n_val:.0f}, P={p_val:.0f}, K={k_val:.0f}, pH={ph_val:.1f}, rainfall={rain_val:.0f}mm; "
        "profit potential is strongest with disciplined input cost control and market-timed selling."
    )

    return {
        "crop": crop_name,
        "input_fit_summary": fit_summary,
        "profit_plan_steps": steps,
        "best_locations": selected_locations,
        "selling_strategy": "Track local mandi + eNAM rates weekly, sell in staggered lots, and prioritize quality-graded produce.",
        "risk_controls": [
            "Use crop insurance and maintain a weather-trigger contingency plan.",
            "Keep 10-15% budget buffer for pest/weather shocks.",
            "Forward-link with at least one trader/FPO before harvest.",
        ],
    }


def get_latest_input(defaults: dict) -> dict:
    return st.session_state.get("last_user_input", defaults)


def format_location_rows(locations: list) -> list:
    rows = []
    for item in locations:
        rows.append(
            {
                "State": item.get("state", ""),
                "City": item.get("city", ""),
                "Region": item.get("district_or_region", ""),
                "Land": item.get("land_type", ""),
                "Soil": item.get("soil_profile", ""),
                "Water": item.get("water_availability", ""),
                "Sowing": item.get("ideal_sowing_window", ""),
                "Score/10": item.get("estimated_profit_score_10", ""),
            }
        )
    return rows


def render_profit_advice(advice: dict, predicted_crop: str, mode_label: str) -> None:
    st.success(f"Plan ready for {advice.get('crop', predicted_crop).capitalize()} ({mode_label})")

    fit_summary = advice.get("input_fit_summary", "")
    if fit_summary:
        st.caption(fit_summary)

    steps = advice.get("profit_plan_steps", [])
    if steps:
        st.subheader("Profit Steps")
        for idx, step in enumerate(steps, start=1):
            st.write(f"{idx}. {step}")

    locations = advice.get("best_locations", [])
    if locations:
        st.subheader("Best State, City, and Land")
        st.dataframe(format_location_rows(locations), use_container_width=True, hide_index=True)

    selling_strategy = advice.get("selling_strategy", "")
    if selling_strategy:
        st.write(f"Selling: {selling_strategy}")

    risk_controls = advice.get("risk_controls", [])
    if risk_controls:
        st.subheader("Risk Controls")
        for idx, risk_item in enumerate(risk_controls, start=1):
            st.write(f"{idx}. {risk_item}")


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
        fertilizer_message = f"Fertilizer Suggestion: Consider adding {', '.join(suggestions)}"
    else:
        fertilizer_message = "Fertilizer Suggestion: Nutrient levels are balanced"

    st.session_state["last_user_input"] = user_input
    st.session_state["last_prediction"] = str(nb_prediction)
    st.session_state["last_top3_rows"] = nb_top3_rows
    st.session_state["last_soil_message"] = soil_message
    st.session_state["last_fertilizer_message"] = fertilizer_message

last_prediction = st.session_state.get("last_prediction", "").strip()
if last_prediction:
    st.success(f"Recommended Crop: {last_prediction.capitalize()}")

    last_top3_rows = st.session_state.get("last_top3_rows", [])
    if last_top3_rows:
        st.subheader("Top Crop Recommendations (Naive Bayes)")
        st.table(last_top3_rows)

    last_soil_message = st.session_state.get("last_soil_message", "")
    if last_soil_message:
        st.write(f"Soil Analysis: {last_soil_message}")

    last_fertilizer_message = st.session_state.get("last_fertilizer_message", "")
    if last_fertilizer_message:
        st.write(last_fertilizer_message)

    last_user_input = st.session_state.get("last_user_input", {})
    if last_user_input:
        with st.expander("Input summary"):
            st.json(last_user_input)

st.divider()
st.subheader("AI Profit Advisor (India)")
st.caption("Short profit plan from predicted crop with best India locations.")

predicted_crop = st.session_state.get("last_prediction", "").strip()
if predicted_crop:
    st.write(f"Predicted crop for AI planning: {predicted_crop.capitalize()}")
else:
    st.info("First click 'Recommend Crop' so the AI advisor can use the predicted crop.")

gemini_api_key = get_gemini_api_key()

if st.button("Get Best State and City Plan"):
    default_input = {
        "N": n_val,
        "P": p_val,
        "K": k_val,
        "temperature": temp_val,
        "humidity": humidity_val,
        "ph": ph_val,
        "rainfall": rainfall_val,
    }

    if not predicted_crop:
        st.error("No predicted crop found. Please click 'Recommend Crop' first.")
    else:
        latest_input = get_latest_input(default_input)
        latest_top3 = st.session_state.get("last_top3_rows", [])

        advice = None
        mode_label = "Offline"

        if gemini_api_key.strip():
            with st.spinner("Building your plan..."):
                try:
                    advice = generate_profit_advice(
                        api_key=gemini_api_key.strip(),
                        crop_name=predicted_crop,
                        feature_input=latest_input,
                        top_recommendations=latest_top3,
                    )
                    mode_label = "Live AI"
                except RuntimeError:
                    advice = generate_fallback_profit_advice(predicted_crop, latest_input)
                    st.info("Live AI unavailable. Showing smart offline plan.")
        else:
            advice = generate_fallback_profit_advice(predicted_crop, latest_input)
            st.info("Using offline plan.")

        render_profit_advice(advice, predicted_crop, mode_label)

st.divider()
with st.expander("View dataset sample"):
    st.table(data_rows[:10])
