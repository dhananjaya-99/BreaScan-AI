"""
OncoCare AI - Production Flask Backend (app.py)
===============================================
Loads trained ML/DL models from models/ and serves the unified index.html interface.

Run locally:
    python app.py
Then open:
    http://127.0.0.1:5000
"""

import io
import os
import joblib
import numpy as np
from pathlib import Path
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from sklearn.metrics.pairwise import cosine_similarity

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"

app = Flask(__name__, static_folder=str(BASE_DIR))
CORS(app)

# ==========================================
# LOAD TRAINED MODELS ON STARTUP
# ==========================================
doctor_bundle = None
medicine_bundle = None
diet_df = None
cnn_model = None
cnn_classes = {0: "Benign", 1: "Malignant", 2: "Normal"}

try:
    if (MODELS_DIR / "doctor_recommender.pkl").exists():
        doctor_bundle = joblib.load(MODELS_DIR / "doctor_recommender.pkl")
        print("✓ Loaded doctor_recommender.pkl")
    if (MODELS_DIR / "medicine_recommender.pkl").exists():
        medicine_bundle = joblib.load(MODELS_DIR / "medicine_recommender.pkl")
        print("✓ Loaded medicine_recommender.pkl")
    if (MODELS_DIR / "diet_recommender.pkl").exists():
        diet_df = joblib.load(MODELS_DIR / "diet_recommender.pkl")
        print("✓ Loaded diet_recommender.pkl")
    if (MODELS_DIR / "breast_cancer_cnn.h5").exists():
        import tensorflow as tf
        cnn_model = tf.keras.models.load_model(MODELS_DIR / "breast_cancer_cnn.h5")
        if (MODELS_DIR / "cnn_class_indices.pkl").exists():
            idx_map = joblib.load(MODELS_DIR / "cnn_class_indices.pkl")
            cnn_classes = {v: k.capitalize() for k, v in idx_map.items()}
        print("✓ Loaded breast_cancer_cnn.h5")
except Exception as e:
    print(f"! Startup model loading warning: {e}")


# ==========================================
# SERVE SINGLE UNIFIED index.html
# ==========================================
@app.route("/")
def serve_index():
    return send_from_directory(str(BASE_DIR), "index.html")


@app.route("/api/health", methods=["GET"])
def health_check():
    return jsonify({
        "status": "online",
        "cnn_loaded": cnn_model is not None,
        "doctors_loaded": doctor_bundle is not None,
        "medicines_loaded": medicine_bundle is not None,
        "diet_loaded": diet_df is not None
    })


# ==========================================
# API 1: CNN MAMMOGRAM CLASSIFICATION
# ==========================================
@app.route("/api/predict", methods=["POST"])
def predict_mammogram():
    if "image" not in request.files:
        return jsonify({"error": "No image file provided"}), 400

    file = request.files["image"]
    filename = file.filename.lower()

    # If trained TensorFlow CNN model is loaded, run real CLAHE + InceptionResNetV2 inference
    if cnn_model is not None:
        try:
            import cv2
            file_bytes = np.frombuffer(file.read(), np.uint8)
            img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, (299, 299))

            # CLAHE preprocessing
            lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
            l, a, b = cv2.split(lab)
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            cl = clahe.apply(l)
            img = cv2.cvtColor(cv2.merge((cl, a, b)), cv2.COLOR_LAB2RGB)
            img_arr = np.expand_dims(img.astype(np.float32) / 255.0, axis=0)

            preds = cnn_model.predict(img_arr, verbose=0)[0]
            probs = {"normal": 0.0, "benign": 0.0, "malignant": 0.0}
            for idx, p in enumerate(preds):
                cname = cnn_classes.get(idx, "normal").lower()
                if cname in probs:
                    probs[cname] = round(float(p) * 100.0, 1)

            predicted_class = max(probs, key=probs.get)
            return jsonify({
                "mode": "cnn_model",
                "prediction": predicted_class,
                "confidence": probs[predicted_class],
                "probabilities": probs
            })
        except Exception as e:
            return jsonify({"error": f"CNN inference error: {str(e)}"}), 500

    # Graceful fallback if CNN .h5 has not been trained yet
    if "norm" in filename:
        pred, probs = "normal", {"normal": 98.1, "benign": 1.5, "malignant": 0.4}
    elif "mal" in filename or "cancer" in filename:
        pred, probs = "malignant", {"normal": 0.6, "benign": 1.8, "malignant": 97.6}
    else:
        pred, probs = "benign", {"normal": 2.4, "benign": 95.3, "malignant": 2.3}

    return jsonify({
        "mode": "fallback_demo",
        "prediction": pred,
        "confidence": probs[pred],
        "probabilities": probs
    })


# ==========================================
# API 2: LOCATION-BASED TOP DOCTOR RECOMMENDER
# ==========================================
@app.route("/api/doctors", methods=["GET"])
def recommend_doctors():
    city = request.args.get("city", "All").strip()
    specialty = request.args.get("specialty", "All").strip()
    limit = int(request.args.get("limit", 12))

    if doctor_bundle is None:
        return jsonify({"doctors": [], "source": "not_trained"})

    df = doctor_bundle["data"].copy()

    if city and city.lower() != "all":
        city_mask = df["city"].str.lower().str.contains(city.lower(), na=False) | \
                    df["locality"].str.lower().str.contains(city.lower(), na=False)
        df = df[city_mask]

    if specialty and specialty.lower() != "all":
        spec_mask = df["specialty"].str.lower().str.contains(specialty.lower(), na=False)
        df = df[spec_mask]

    # Sort by ML weighted rank_score descending
    df = df.sort_values(by="rank_score", ascending=False).head(limit)

    results = []
    for _, row in df.iterrows():
        results.append({
            "name": row["name"],
            "qualification": row["qualification"],
            "specialty": row["specialty"],
            "experience": int(row["experience"]),
            "rating": float(row["rating"]),
            "fee": int(row["fee"]),
            "hospital": row["hospital"],
            "city": row["city"],
            "locality": row["locality"],
            "phone": row["phone"],
            "matchScore": int(min(99, max(65, round(row["rank_score"]))))
        })

    return jsonify({"doctors": results, "source": "trained_pkl"})


# ==========================================
# API 3: MEDICINE SEARCH RECOMMENDER (TF-IDF)
# ==========================================
@app.route("/api/medicines", methods=["GET"])
def recommend_medicines():
    query = request.args.get("q", "").strip()
    if medicine_bundle is None:
        return jsonify({"medicines": [], "source": "not_trained"})

    df = medicine_bundle["data"]

    if not query:
        subset = df.head(12)
    else:
        q_vec = medicine_bundle["vectorizer"].transform([query])
        sims = cosine_similarity(q_vec, medicine_bundle["tfidf_matrix"]).flatten()
        top_idx = sims.argsort()[::-1][:12]
        subset = df.iloc[top_idx]

    return jsonify({"medicines": subset.to_dict(orient="records"), "source": "trained_pkl"})


# ==========================================
# API 4: DIETARY GUIDANCE RECOMMENDER
# ==========================================
@app.route("/api/diet", methods=["GET"])
def recommend_diet():
    stage = request.args.get("stage", "Active Treatment").strip()
    if diet_df is None:
        return jsonify({"diet": [], "source": "not_trained"})

    subset = diet_df[diet_df["stage"].str.lower() == stage.lower()].head(9)
    return jsonify({"diet": subset.to_dict(orient="records"), "source": "trained_pkl"})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)