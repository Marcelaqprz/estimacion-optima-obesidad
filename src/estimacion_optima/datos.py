"""Carga, validación, partición y preparación de los datos de obesidad.

Conserva las decisiones del proyecto previo: se excluyen ``Height`` y ``Weight``
(reconstruyen el target mediante el IMC) y ``SMOKE`` (casi constante).
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    PolynomialFeatures,
    StandardScaler,
)

SEED = 42
TARGET = "NObeyesdad"
FEATURES = [
    "Gender", "Age", "family_history_with_overweight", "FAVC", "FCVC", "NCP",
    "CAEC", "CH2O", "SCC", "FAF", "TUE", "CALC", "MTRANS",
]
NUMERIC = [c for c in FEATURES if c not in ["CAEC", "CALC", "MTRANS"]]
RAW_NUMERIC = ["Age", "FCVC", "NCP", "CH2O", "FAF", "TUE"]
CLASSES = [
    "Insufficient_Weight", "Normal_Weight", "Overweight_Level_I",
    "Overweight_Level_II", "Obesity_Type_I", "Obesity_Type_II", "Obesity_Type_III",
]
DEFAULT_PATH = Path(__file__).resolve().parents[2] / "data/raw/ObesityDataSet_raw_and_data_sinthetic.csv"


def load_data(path: str | Path = DEFAULT_PATH) -> tuple[pd.DataFrame, pd.Series, dict]:
    """Valida el esquema y elimina duplicados exactos antes de separar observaciones."""
    raw = pd.read_csv(path)
    expected = set(FEATURES + ["Height", "Weight", "SMOKE", TARGET])
    if set(raw.columns) != expected:
        raise ValueError("El CSV no tiene el esquema original de 16 predictoras y target.")
    if raw.isna().any().any():
        raise ValueError("Hay valores faltantes.")
    if set(raw[TARGET]) != set(CLASSES):
        raise ValueError("El target debe contener las siete clases documentadas.")
    for col, (lo, hi) in {"FCVC": (1, 3), "NCP": (1, 4), "CH2O": (1, 3),
                           "FAF": (0, 3), "TUE": (0, 3)}.items():
        if not raw[col].between(lo, hi).all():
            raise ValueError(f"Valores fuera de rango en {col}.")
    clean = raw.drop_duplicates().reset_index(drop=True)
    summary = {
        "filas_originales": len(raw),
        "duplicados_eliminados": len(raw) - len(clean),
        "filas_limpias": len(clean),
        "variables_entrada": len(FEATURES),
    }
    return clean[FEATURES].copy(), clean[TARGET].copy(), summary


def split_data(X, y):
    """Partición estratificada 80/20 con la misma semilla del proyecto previo."""
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)


def make_folds(X, y, n_splits: int = 5):
    """Cinco folds estratificados fijos, compartidos por todas las búsquedas."""
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    return list(cv.split(X, y))


def map_categories(X: pd.DataFrame) -> pd.DataFrame:
    """Reglas fijas de codificación; no aprenden nada de la muestra."""
    result = X.loc[:, FEATURES].copy()
    for col in ["family_history_with_overweight", "FAVC", "SCC"]:
        result[col] = result[col].map({"no": 0, "yes": 1})
    result["Gender"] = result["Gender"].map({"Female": 0, "Male": 1})
    for col in ["CAEC", "CALC"]:
        result[col] = result[col].map({"no": 0, "Sometimes": 1, "Frequently": 2, "Always": 2})
    result["MTRANS"] = result["MTRANS"].replace(
        {"Walking": "Others", "Bike": "Others", "Motorbike": "Others"}
    )
    return result


def build_preprocessor(degree: int = 1) -> Pipeline:
    """Reglas + escalado + one-hot (14 features); con ``degree=2`` añade
    cuadrados e interacciones (119 features) y vuelve a estandarizar."""
    base = ColumnTransformer([
        ("num", StandardScaler(), NUMERIC),
        ("cat", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False), ["MTRANS"]),
        ("ordinal", "passthrough", ["CAEC", "CALC"]),
    ], verbose_feature_names_out=False)
    steps = [
        ("reglas", FunctionTransformer(map_categories, validate=False, feature_names_out="one-to-one")),
        ("base", base),
    ]
    if degree >= 2:
        steps.append(("poly", PolynomialFeatures(degree=degree, include_bias=False)))
    steps.append(("escala", StandardScaler()))
    return Pipeline(steps)


def encode_target(y) -> np.ndarray:
    """Índices 0..6 en el orden ordinal de ``CLASSES``."""
    index = {c: i for i, c in enumerate(CLASSES)}
    return np.asarray([index[v] for v in y])
