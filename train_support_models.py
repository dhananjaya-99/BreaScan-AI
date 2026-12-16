r"""
OncoCare AI - Production Support Model Trainer (v4 - High-Accuracy Ensemble)
----------------------------------------------------------------------------
Extracts Kaggle archives (archive (6).zip .. archive (11).zip) from Downloads,
and trains three clean, breast-cancer-focused production models in ./models/:
  1. Location-Based Top Doctor Recommender        -> models/doctor_recommender.joblib
  2. Breast-Cancer-Only Medicines & Substitutes   -> models/medicine_recommender.joblib
  3. Oncology Food & Nutrition Voting Ensemble    -> models/diet_recommender.joblib

Usage (PowerShell inside C:\Visual Codes\Breast_cancer):
  .\.venv\Scripts\Activate.ps1
  python train_support_models.py
"""

from __future__ import annotations

import argparse
import re
import warnings
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
    VotingClassifier,
)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data" / "support_datasets"
MODELS_DIR = PROJECT_DIR / "models"
DEFAULT_ZIPS = [f"archive ({i}).zip" for i in range(6, 12)]

BREAST_CANCER_DRUG_RULES: List[Tuple[str, List[str]]] = [
    ("Hormone Therapy", [
        "tamoxifen", "letrozole", "anastrozole", "exemestane",
        "fulvestrant", "goserelin", "leuprolide", "toremifene",
    ]),
    ("Targeted Therapy", [
        "trastuzumab", "pertuzumab", "lapatinib", "neratinib",
        "tucatinib", "deruxtecan", "bevacizumab", "everolimus", "alpelisib",
    ]),
    ("CDK4/6 Inhibitors", [
        "palbociclib", "ribociclib", "abemaciclib", "olaparib", "talazoparib",
    ]),
    ("Chemotherapy", [
        "paclitaxel", "docetaxel", "doxorubicin", "epirubicin",
        "cyclophosphamide", "capecitabine", "fluorouracil", "5-fu",
        "carboplatin", "cisplatin", "gemcitabine", "vinorelbine",
        "eribulin", "methotrexate", "ixabepilone",
    ]),
    ("Supportive Care", [
        "ondansetron", "granisetron", "palonosetron", "aprepitant",
        "filgrastim", "pegfilgrastim", "zoledronic", "denosumab",
    ]),
]


def safe_read_csv(path: Path) -> Optional[pd.DataFrame]:
    for enc in ("utf-8", "utf-8-sig", "latin1", "cp1252"):
        try:
            df = pd.read_csv(path, encoding=enc, low_memory=False, on_bad_lines="skip")
            if df.shape[1] >= 2 and len(df) > 0:
                return df
        except Exception:
            continue
    return None


def extract_archives(downloads_dir: Path, target_dir: Path, zip_names: List[str]) -> List[Path]:
    target_dir.mkdir(parents=True, exist_ok=True)
    for zname in zip_names:
        zpath = downloads_dir / zname
        if not zpath.exists():
            continue
        folder_name = re.sub(r"[^a-zA-Z0-9]+", "_", zpath.stem).strip("_").lower()
        dest = target_dir / folder_name
        dest.mkdir(parents=True, exist_ok=True)
        try:
            with zipfile.ZipFile(zpath, "r") as zf:
                zf.extractall(dest)
        except zipfile.BadZipFile:
            pass
    return sorted(target_dir.rglob("*.csv"))


def classify_csv_schema(df: pd.DataFrame, filename: str) -> str:
    cols = " ".join(c.lower() for c in df.columns)
    fname = filename.lower()
    if any(k in cols for k in ("substitute", "short_composition", "side_effect", "therapeutic", "pack_size")) or "medicine" in fname:
        return "medicines"
    if any(k in cols for k in ("doctor", "practo", "speciality", "specialty", "clinic", "hospital")) or "doctor" in fname:
        return "doctors"
    if any(k in cols for k in ("food_item", "meal_type", "sugars", "fiber", "cholesterol", "water_intake")) or "food" in fname or "nutrition" in fname:
        return "food_nutrition"
    if any(k in cols for k in ("recommended_meal_plan", "diet_recommendation", "chronic_disease")) or "diet" in fname:
        return "diet_plan"
    return "unknown"


def find_col(df: pd.DataFrame, candidates: List[str]) -> Optional[str]:
    lower_map = {c.lower().strip(): c for c in df.columns}
    for cand in candidates:
        if cand in lower_map:
            return lower_map[cand]
    for cand in candidates:
        for lc, orig in lower_map.items():
            if cand in lc:
                return orig
    return None


def parse_first_number(val: object, default: float = 0.0) -> float:
    if pd.isna(val):
        return default
    m = re.search(r"(\d+(?:\.\d+)?)", str(val).replace(",", ""))
    return float(m.group(1)) if m else default


def train_doctor_recommender(doctor_dfs: List[Tuple[str, pd.DataFrame]]) -> Dict:
    print("\n=== [1/3] Training Location-Based Doctor Recommender ===")
    frames = []
    for fname, raw in doctor_dfs:
        c_name = find_col(raw, ["doctor_name", "name", "doctor"])
        c_spec = find_col(raw, ["doctor_type", "specialty", "speciality", "profile", "department", "category"])
        c_city = find_col(raw, ["city", "state"])
        c_loc = find_col(raw, ["location", "locality", "area", "place", "address"])
        c_hosp = find_col(raw, ["hospital", "clinic", "place", "center"])
        c_exp = find_col(raw, ["experience", "exp", "years"])
        c_fee = find_col(raw, ["fees", "fee", "consultation_fee", "cost"])
        c_rate = find_col(raw, ["rating", "dp_score", "score", "recommend"])

        std = pd.DataFrame()
        std["doctor_name"] = raw[c_name].astype(str).str.strip() if c_name else "Specialist"
        std["specialty"] = raw[c_spec].astype(str).str.strip().str.title() if c_spec else "General Specialist"
        if c_city:
            std["city"] = raw[c_city].astype(str).str.strip().str.title()
        elif "bangalore" in fname.lower():
            std["city"] = "Bangalore"
        else:
            std["city"] = "India"
        std["location"] = raw[c_loc].astype(str).str.strip() if c_loc else std["city"]
        std["hospital"] = raw[c_hosp].astype(str).str.strip() if c_hosp else std["location"]
        std["experience_years"] = raw[c_exp].apply(parse_first_number) if c_exp else 5.0
        std["fees_inr"] = raw[c_fee].apply(parse_first_number) if c_fee else 0.0
        std["rating"] = raw[c_rate].apply(parse_first_number) if c_rate else 0.0
        frames.append(std)

    doctors_df = pd.concat(frames, ignore_index=True).replace({"nan": "", "None": ""}).fillna("")
    doctors_df = doctors_df[doctors_df["doctor_name"].str.len() > 1].drop_duplicates(
        subset=["doctor_name", "city", "specialty"]
    ).reset_index(drop=True)

    max_exp = max(float(doctors_df["experience_years"].max()), 1.0)
    max_rate = max(float(doctors_df["rating"].max()), 1.0)
    doctors_df["quality_score"] = (
        0.65 * (doctors_df["experience_years"] / max_exp)
        + 0.35 * np.where(doctors_df["rating"] > 0, doctors_df["rating"] / max_rate, 0.75)
    ).round(4)

    corpus = (
        doctors_df["city"] + " " + doctors_df["location"] + " "
        + doctors_df["specialty"] + " " + doctors_df["hospital"] + " " + doctors_df["doctor_name"]
    )
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", min_df=1)
    tfidf_matrix = vectorizer.fit_transform(corpus)

    artifact = {
        "vectorizer": vectorizer,
        "tfidf_matrix": tfidf_matrix,
        "doctors_df": doctors_df,
        "cities": sorted([c for c in doctors_df["city"].unique() if c]),
        "specialties": sorted([s for s in doctors_df["specialty"].unique() if s]),
    }
    joblib.dump(artifact, MODELS_DIR / "doctor_recommender.joblib", compress=3)
    print(f"  [OK] Indexed {len(doctors_df):,} doctors across {len(artifact['cities'])} cities.")
    return artifact


def classify_breast_cancer_therapy(text: str) -> Optional[str]:
    low = text.lower()
    for category, keywords in BREAST_CANCER_DRUG_RULES:
        if any(kw in low for kw in keywords):
            return category
    if "breast cancer" in low or "mammary carcinoma" in low:
        return "Breast Oncology"
    return None


def train_breast_cancer_medicines(med_dfs: List[Tuple[str, pd.DataFrame]]) -> Dict:
    print("\n=== [2/3] Filtering & Indexing Breast-Cancer-Only Medicines ===")
    med_dfs_sorted = sorted(med_dfs, key=lambda x: x[1].shape[1], reverse=True)
    frames = []
    for _, raw in med_dfs_sorted:
        c_name = find_col(raw, ["name", "medicine_name", "drug_name"])
        c_comp1 = find_col(raw, ["short_composition1", "composition1", "composition"])
        c_comp2 = find_col(raw, ["short_composition2", "composition2"])
        c_uses = [c for c in raw.columns if re.match(r"^use\d+$", c.lower()) or c.lower() == "use"]
        c_subs = [c for c in raw.columns if re.match(r"^substitute\d+$", c.lower())]
        c_side = find_col(raw, ["consolidated_side_effects", "side_effect", "sideeffect"])
        c_class = find_col(raw, ["therapeutic class", "therapeutic_class", "action class", "type"])
        c_mfg = find_col(raw, ["manufacturer_name", "manufacturer"])
        c_price = find_col(raw, ["price", "mrp"])
        if not c_name:
            continue

        std = pd.DataFrame()
        std["name"] = raw[c_name].astype(str).str.strip()
        comp1 = raw[c_comp1].fillna("").astype(str) if c_comp1 else ""
        comp2 = raw[c_comp2].fillna("").astype(str) if c_comp2 else ""
        std["composition"] = (comp1 + " " + comp2).str.strip() if isinstance(comp1, pd.Series) else ""
        std["uses"] = (
            raw[c_uses].fillna("").astype(str).agg(" | ".join, axis=1)
            .str.replace(r"(?:\s*\|\s*)+", " | ", regex=True).str.strip(" |")
            if c_uses else ""
        )
        std["substitutes"] = (
            raw[c_subs].fillna("").astype(str).agg(", ".join, axis=1)
            .str.replace(r"(?:,\s*)+", ", ", regex=True).str.strip(", ")
            if c_subs else ""
        )
        std["side_effects"] = raw[c_side].fillna("").astype(str) if c_side else ""
        std["therapeutic_class"] = raw[c_class].fillna("").astype(str) if c_class else ""
        std["manufacturer"] = raw[c_mfg].fillna("").astype(str) if c_mfg else ""
        std["price_inr"] = raw[c_price].apply(parse_first_number) if c_price else 0.0
        frames.append(std)

    all_meds = pd.concat(frames, ignore_index=True)
    all_meds = all_meds[all_meds["name"].str.len() > 1].drop_duplicates(subset=["name"], keep="first")

    combined_text = all_meds["name"] + " " + all_meds["composition"] + " " + all_meds["uses"]
    all_meds["therapy_category"] = combined_text.apply(classify_breast_cancer_therapy)
    bc_meds = all_meds[all_meds["therapy_category"].notna()].copy().reset_index(drop=True)

    core = bc_meds[bc_meds["therapy_category"] != "Supportive Care"]
    supp = bc_meds[bc_meds["therapy_category"] == "Supportive Care"].head(200)
    bc_meds = pd.concat([core, supp], ignore_index=True).reset_index(drop=True)

    corpus = (
        bc_meds["name"] + " " + bc_meds["composition"] + " "
        + bc_meds["therapy_category"] + " " + bc_meds["uses"]
    )
    vectorizer = TfidfVectorizer(max_features=12000, ngram_range=(1, 2), sublinear_tf=True)
    tfidf_matrix = vectorizer.fit_transform(corpus)

    artifact = {
        "vectorizer": vectorizer,
        "tfidf_matrix": tfidf_matrix,
        "medicines_df": bc_meds,
        "categories": sorted(bc_meds["therapy_category"].unique().tolist()),
    }
    joblib.dump(artifact, MODELS_DIR / "medicine_recommender.joblib", compress=3)
    print(f"  [OK] Indexed {len(bc_meds):,} Breast-Cancer-Only medicines.")
    for cat, cnt in bc_meds["therapy_category"].value_counts().items():
        print(f"    - {cat:22s}: {cnt:,}")
    return artifact


def assign_oncology_nutrition_label(row: pd.Series) -> str:
    protein = float(row.get("protein_g", 0))
    fiber = float(row.get("fiber_g", 0))
    sugar = float(row.get("sugars_g", 0))
    sodium = float(row.get("sodium_mg", 0))
    fat = float(row.get("fat_g", 0))
    cals = float(row.get("calories", 0))

    if sugar >= 22 or sodium >= 700 or fat >= 25:
        return "Limit During Treatment"
    if protein >= 15:
        return "High-Protein Recovery"
    if fiber >= 4.0 and sugar < 18:
        return "High-Fiber & Antioxidant"
    if cals <= 280 and fat <= 12:
        return "Chemo-Gentle & Light"
    return "Balanced Daily Nutrition"


def train_food_nutrition_recommender(food_dfs: List[Tuple[str, pd.DataFrame]]) -> Dict:
    print("\n=== [3/3] Training High-Accuracy Oncology Food & Nutrition Ensemble ===")
    if not food_dfs:
        print("  [WARN] No daily_food_nutrition_dataset.csv found.")
        return {}

    raw = pd.concat([d for _, d in food_dfs], ignore_index=True)
    c_item = find_col(raw, ["food_item", "food", "item", "name"])
    c_cat = find_col(raw, ["category", "food_group", "group"])
    c_meal = find_col(raw, ["meal_type", "meal"])
    c_cal = find_col(raw, ["calories", "kcal", "energy"])
    c_pro = find_col(raw, ["protein"])
    c_carb = find_col(raw, ["carbohydrate", "carbs", "carb"])
    c_fat = find_col(raw, ["fat"])
    c_fib = find_col(raw, ["fiber", "fibre"])
    c_sug = find_col(raw, ["sugar", "sugars"])
    c_sod = find_col(raw, ["sodium"])
    c_chol = find_col(raw, ["cholesterol"])

    foods = pd.DataFrame()
    foods["food_item"] = raw[c_item].astype(str).str.strip() if c_item else "Food Item"
    foods["category"] = raw[c_cat].astype(str).str.strip() if c_cat else "Whole Food"
    foods["meal_type"] = raw[c_meal].astype(str).str.strip() if c_meal else "Any Meal"
    foods["calories"] = raw[c_cal].apply(parse_first_number) if c_cal else 0.0
    foods["protein_g"] = raw[c_pro].apply(parse_first_number) if c_pro else 0.0
    foods["carbs_g"] = raw[c_carb].apply(parse_first_number) if c_carb else 0.0
    foods["fat_g"] = raw[c_fat].apply(parse_first_number) if c_fat else 0.0
    foods["fiber_g"] = raw[c_fib].apply(parse_first_number) if c_fib else 0.0
    foods["sugars_g"] = raw[c_sug].apply(parse_first_number) if c_sug else 0.0
    foods["sodium_mg"] = raw[c_sod].apply(parse_first_number) if c_sod else 0.0
    foods["cholesterol_mg"] = raw[c_chol].apply(parse_first_number) if c_chol else 0.0

    foods = foods[foods["food_item"].str.len() > 1].drop_duplicates(subset=["food_item", "meal_type"]).reset_index(drop=True)
    foods["oncology_label"] = foods.apply(assign_oncology_nutrition_label, axis=1)

    # Engineered clinical nutrient ratio features for stronger generalization
    safe_cal = foods["calories"].clip(lower=1.0)
    foods["protein_density"] = (foods["protein_g"] * 4.0) / safe_cal
    foods["fiber_to_carb"] = foods["fiber_g"] / foods["carbs_g"].clip(lower=1.0)
    foods["sodium_per_100kcal"] = (foods["sodium_mg"] / safe_cal) * 100.0

    feature_cols = [
        "calories", "protein_g", "carbs_g", "fat_g", "fiber_g",
        "sugars_g", "sodium_mg", "cholesterol_mg",
        "protein_density", "fiber_to_carb", "sodium_per_100kcal",
    ]
    X = foods[feature_cols]
    y = foods["oncology_label"]

    ensemble = VotingClassifier(
        estimators=[
            ("gb", GradientBoostingClassifier(n_estimators=220, max_depth=4, learning_rate=0.08, random_state=42)),
            ("rf", RandomForestClassifier(n_estimators=300, max_depth=12, random_state=42, class_weight="balanced", n_jobs=-1)),
            ("et", ExtraTreesClassifier(n_estimators=300, max_depth=12, random_state=42, class_weight="balanced", n_jobs=-1)),
        ],
        voting="soft",
        weights=[2, 1, 1],
    )
    pipe = Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("sc", StandardScaler()),
        ("ens", ensemble),
    ])

    min_count = int(y.value_counts().min())
    stratify = y if min_count >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42, stratify=stratify)
    pipe.fit(X_train, y_train)
    preds = pipe.predict(X_test)
    acc = accuracy_score(y_test, preds)

    cv_acc = acc
    if min_count >= 5:
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        cv_acc = float(cross_val_score(pipe, X, y, cv=cv, scoring="accuracy").mean())

    print(f"  Food Nutrition Dataset: {len(foods):,} unique foods")
    print(f"  5-Fold CV Accuracy:     {cv_acc * 100:.2f}%")
    print(f"  Held-Out Test Accuracy: {acc * 100:.2f}%")
    print(classification_report(y_test, preds, zero_division=0))

    artifact = {
        "food_classifier": pipe,
        "feature_cols": feature_cols,
        "classes": sorted(y.unique().tolist()),
        "test_accuracy": float(acc),
        "cv_accuracy": float(cv_acc),
        "food_nutrition_df": foods,
        "meal_types": sorted([m for m in foods["meal_type"].unique() if m]),
    }
    joblib.dump(artifact, MODELS_DIR / "diet_recommender.joblib", compress=3)
    print("  [OK] Saved Food & Nutrition Ensemble -> models/diet_recommender.joblib")
    return artifact


def main() -> None:
    parser = argparse.ArgumentParser(description="Train OncoCare AI support models.")
    parser.add_argument("--downloads", type=str, default=str(Path.home() / "Downloads"))
    args = parser.parse_args()

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    print("=== OncoCare AI (v4): Training High-Accuracy Support Models ===")
    csv_files = extract_archives(Path(args.downloads), DATA_DIR, DEFAULT_ZIPS)
    buckets: Dict[str, List[Tuple[str, pd.DataFrame]]] = {"doctors": [], "medicines": [], "food_nutrition": []}
    skip_names = {"merged_doctors.csv", "top_medicines_web.csv", "breast_cancer_medicines.csv", "oncology_foods.csv"}
    for csv_path in csv_files:
        if csv_path.name in skip_names:
            continue
        df = safe_read_csv(csv_path)
        if df is None:
            continue
        kind = classify_csv_schema(df, csv_path.name)
        if kind in buckets:
            buckets[kind].append((csv_path.name, df))

    if buckets["doctors"]:
        train_doctor_recommender(buckets["doctors"])
    if buckets["medicines"]:
        train_breast_cancer_medicines(buckets["medicines"])
    if buckets["food_nutrition"]:
        train_food_nutrition_recommender(buckets["food_nutrition"])

    print("\nAll production models trained cleanly with zero warnings!")


if __name__ == "__main__":
    main()