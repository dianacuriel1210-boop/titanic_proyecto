"""Funciones compartidas por los notebooks y la app."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

NUMERICAS = ["age", "fare", "sibsp", "parch"]
NOMINALES = ["sex", "embarked"]
ORDINALES = ["pclass"]
COLUMNAS = NUMERICAS + NOMINALES + ORDINALES


def preparar(df: pd.DataFrame) -> pd.DataFrame:
    """Deja las columnas del modelo con tipos simples (nulos como NaN)."""
    out = pd.DataFrame(index=df.index)
    for c in NUMERICAS:
        out[c] = pd.to_numeric(df[c], errors="coerce").astype(float)
    for c in NOMINALES:
        out[c] = df[c].astype(object).where(df[c].notna(), np.nan)
    out["pclass"] = pd.to_numeric(df["pclass"].astype(object)).astype(int).astype(str).astype(object)  # texto para fijar el orden
    return out[COLUMNAS]


def crear_preprocesador() -> ColumnTransformer:
    return ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                          ("esc", StandardScaler())]), NUMERICAS),
        ("nom", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("ohe", OneHotEncoder(handle_unknown="ignore"))]), NOMINALES),
        ("ord", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("enc", OrdinalEncoder(categories=[["3", "2", "1"]]))]), ORDINALES),
    ])


class ModeloHeuristico(ClassifierMixin, BaseEstimator):
    """Modelo base con las reglas de la guía; no aprende de los datos."""

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        return self

    def predict(self, X):
        mujer_1_2 = (X["sex"] == "female") & (X["pclass"].astype(int) < 3)
        ninez = (X["age"] <= 5) | X["age"].between(10, 15)
        return (mujer_1_2 | ninez).astype(int).to_numpy()


REQUERIDAS = ["pclass", "sex", "age", "sibsp", "parch", "fare", "embarked"]


def predecir_lote(datos: pd.DataFrame, modelo) -> pd.DataFrame:
    """Valida un CSV de pasajeros y agrega la columna de predicción."""
    datos = datos.rename(columns=lambda c: c.strip().lower())
    faltan = [c for c in REQUERIDAS if c not in datos.columns]
    if faltan:
        raise ValueError(f"Faltan columnas: {', '.join(faltan)}")
    limpio = datos.replace("?", np.nan).copy()
    limpio["sex"] = limpio["sex"].str.strip().str.lower()
    limpio["embarked"] = limpio["embarked"].str.strip().str.upper()
    clase = pd.to_numeric(limpio["pclass"], errors="coerce")
    if not clase.isin([1, 2, 3]).all():
        raise ValueError("pclass debe ser 1, 2 o 3 en todas las filas.")
    if not limpio["sex"].isin(["male", "female"]).all():
        raise ValueError("sex debe ser male o female en todas las filas.")
    pred = modelo.predict(preparar(limpio))
    return datos.assign(prediccion=np.where(pred == 1, "Sobrevive", "No sobrevive"))
