r"""
BreaScan AI - Production FastAPI Backend (v3 - Zero Warnings)
-------------------------------------------------------------
Uses modern FastAPI lifespan startup, serves index.html at http://127.0.0.1:8000,
and exposes live endpoints backed by all 5 trained models in ./models/.

Run (PowerShell inside C:\Visual Codes\Breast_cancer):
  .\.venv\Scripts\Activate.ps1
  uvicorn api_server:app --reload --port 8000
"""

from __future__ import annotations

import io
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict

import joblib
import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from sklearn.metrics.pairwise import cosine_similarity

PROJECT_DIR = Path(__file__).resolve().parent
MODELS_DIR = PROJECT_DIR / "models"
INDEX_HTML = PROJECT_DIR / "index.html"

MODELS: Dict[str, Any] = {}


def load_models() -> None:
    MODELS.clear()
    for key, fname in [
        ("doctor", "doctor_recommender.joblib"),
        ("medicine", "medicine_recommender.joblib"),
        ("diet", "diet_recommender.joblib"),
        ("tabular", "breast_cancer_tabular.joblib"),
    ]:
        p = MODELS_DIR / fname
        if p.exists():
            MODELS[key] = joblib.load(p)

    busi_path = MODELS_DIR / "breast_cancer_busi_best.pt"
    if busi_path.exists():
        try:
            import timm
            import torch
            from torchvision import transforms

            ckpt = torch.load(busi_path, map_location="cpu", weights_only=False)
            model = timm.create_model("convnext_tiny", pretrained=False, num_classes=2)
            state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
            model.load_state_dict(state, strict=False)
            model.eval()
            MODELS["busi"] = {
                "model": model,
                "transform": transforms.Compose([
                    transforms.Resize((224, 224)),
                    transforms.ToTensor(),
                    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
                ]),
            }
        except Exception as exc:
            print(f"[WARN] Could not load ConvNeXt BUSI model: {exc}")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    load_models()
    print(f"[BreaScan AI] Ready with models: {list(MODELS.keys())}")
    yield


app = FastAPI(title="BreaScan AI Production API", version="3.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def serve_home():
    if INDEX_HTML.exists():
        return FileResponse(INDEX_HTML)
    return {"message": "BreaScan AI API is running. Place index.html in the project root."}


@app.get("/api/status")
def api_status() -> Dict[str, Any]:
    doc_count = len(MODELS["doctor"]["doctors_df"]) if "doctor" in MODELS else 0
    med_count = len(MODELS["medicine"]["medicines_df"]) if "medicine" in MODELS else 0
    food_df = MODELS.get("diet", {}).get("food_nutrition_df")
    food_count = len(food_df) if food_df is not None else 0
    return {
        "status": "online",
        "loaded_models": list(MODELS.keys()),
        "doctors_indexed": doc_count,
        "medicines_indexed": med_count,
        "foods_indexed": food_count,
        "cities": MODELS.get("doctor", {}).get("cities", []),
        "medicine_categories": MODELS.get("medicine", {}).get("categories", []),
        "meal_types": MODELS.get("diet", {}).get("meal_types", []),
        "food_model_accuracy": MODELS.get("diet", {}).get("test_accuracy"),
        "food_cv_accuracy": MODELS.get("diet", {}).get("cv_accuracy"),
    }


@app.get("/api/doctors")
def get_doctors(
    city: str = Query("", description="City name"),
    specialty: str = Query("Oncologist", description="Specialty"),
    top_k: int = Query(15, ge=1, le=50),
) -> Dict[str, Any]:
    if "doctor" not in MODELS:
        raise HTTPException(status_code=503, detail="doctor_recommender.joblib not loaded")
    art = MODELS["doctor"]
    df = art["doctors_df"].copy()
    query = f"{city} {specialty}".strip() or "oncologist"
    sim = cosine_similarity(art["vectorizer"].transform([query]), art["tfidf_matrix"]).ravel()

    city_boost = np.zeros(len(df))
    if city.strip():
        c_low = city.strip().lower()
        city_boost = np.where(
            df["city"].str.lower().str.contains(c_low, na=False)
            | df["location"].str.lower().str.contains(c_low, na=False),
            0.55,
            0.0,
        )
    df["match_score"] = (0.50 * sim + 0.35 * city_boost + 0.15 * df["quality_score"]).round(4)
    top = df.sort_values(by=["match_score", "experience_years"], ascending=False).head(top_k)
    return {
        "query": {"city": city, "specialty": specialty},
        "total_indexed": len(df),
        "results": top[[
            "doctor_name", "specialty", "city", "location", "hospital",
            "experience_years", "fees_inr", "match_score"
        ]].to_dict(orient="records"),
    }


@app.get("/api/medicines")
def get_medicines(
    q: str = Query("", description="Breast cancer medicine name or salt"),
    category: str = Query("all", description="Therapy category filter"),
    top_k: int = Query(18, ge=1, le=60),
) -> Dict[str, Any]:
    if "medicine" not in MODELS:
        raise HTTPException(status_code=503, detail="medicine_recommender.joblib not loaded")
    art = MODELS["medicine"]
    df = art["medicines_df"].copy()

    if q.strip():
        sim = cosine_similarity(art["vectorizer"].transform([q.strip()]), art["tfidf_matrix"]).ravel()
        df["match_score"] = np.round(sim, 4)
    else:
        df["match_score"] = 1.0

    if category and category.lower() != "all" and "therapy_category" in df.columns:
        mask = df["therapy_category"].str.lower().str.contains(category.lower(), na=False)
        if mask.any():
            df = df[mask]

    if q.strip():
        df = df[df["match_score"] > 0.05].sort_values(by=["match_score", "price_inr"], ascending=[False, True])
    else:
        df = df.sort_values(by=["therapy_category", "price_inr"], ascending=[True, True])

    top = df.head(top_k)
    cols = [c for c in [
        "name", "composition", "therapy_category", "therapeutic_class",
        "uses", "substitutes", "side_effects", "manufacturer", "price_inr", "match_score"
    ] if c in top.columns]
    return {
        "query": q,
        "category": category,
        "total_indexed": len(art["medicines_df"]),
        "results": top[cols].to_dict(orient="records"),
    }


@app.get("/api/foods")
def get_foods(
    phase: str = Query("chemo", description="Care phase: chemo, surgery, hormone"),
    meal: str = Query("all", description="Meal type: all, Breakfast, Lunch, Snack, Dinner"),
    q: str = Query("", description="Food search keyword"),
    top_k: int = Query(12, ge=1, le=40),
) -> Dict[str, Any]:
    if "diet" not in MODELS or "food_nutrition_df" not in MODELS["diet"]:
        raise HTTPException(status_code=503, detail="Food nutrition dataset not loaded.")
    art = MODELS["diet"]
    df = art["food_nutrition_df"].copy()

    if not q.strip() and "oncology_label" in df.columns:
        df = df[df["oncology_label"] != "Limit During Treatment"]

    if meal and meal.lower() != "all":
        m_mask = df["meal_type"].str.lower().str.contains(meal.lower(), na=False)
        if m_mask.any():
            df = df[m_mask]

    if q.strip():
        ql = q.strip().lower()
        df = df[
            df["food_item"].str.lower().str.contains(ql, na=False)
            | df["category"].str.lower().str.contains(ql, na=False)
            | df["oncology_label"].str.lower().str.contains(ql, na=False)
        ]

    if phase == "surgery":
        df = df.sort_values(by=["protein_g", "fiber_g"], ascending=[False, False])
    elif phase == "hormone":
        df = df.sort_values(by=["fiber_g", "sugars_g", "protein_g"], ascending=[False, True, False])
    else:
        df = df.sort_values(by=["protein_g", "sodium_mg", "fat_g"], ascending=[False, True, True])

    top = df.head(top_k)
    return {
        "phase": phase,
        "meal": meal,
        "total_indexed": len(art["food_nutrition_df"]),
        "model_accuracy": art.get("test_accuracy"),
        "cv_accuracy": art.get("cv_accuracy"),
        "results": top[[
            "food_item", "category", "meal_type", "oncology_label",
            "calories", "protein_g", "carbs_g", "fat_g", "fiber_g", "sugars_g", "sodium_mg"
        ]].to_dict(orient="records"),
    }


@app.post("/api/predict-scan")
async def predict_scan(file: UploadFile = File(...)) -> Dict[str, Any]:
    if "busi" not in MODELS:
        raise HTTPException(status_code=503, detail="breast_cancer_busi_best.pt not loaded")
    import torch
    from PIL import Image

    img_bytes = await file.read()
    img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    tensor = MODELS["busi"]["transform"](img).unsqueeze(0)
    with torch.no_grad():
        logits = MODELS["busi"]["model"](tensor)
        probs = torch.softmax(logits, dim=1)[0].tolist()
    benign_p, malig_p = float(probs[0]), float(probs[1])
    return {
        "prediction": "Malignant" if malig_p >= 0.40 else "Benign",
        "malignant_probability": round(malig_p, 4),
        "benign_probability": round(benign_p, 4),
        "note": "Assistive screening output only; confirm with a qualified radiologist or oncologist.",
    }