"""Dataset loaders for 16 UCI datasets."""
import numpy as np
import pandas as pd
import netcache  # noqa: F401  (v4: cached downloads)
from sklearn.datasets import load_breast_cancer as _sk_breast_cancer, load_iris as _sk_iris
from typing import Dict, Tuple


def load_breast_cancer() -> Tuple[pd.DataFrame, pd.Series, Dict[str, str]]:
    data = _sk_breast_cancer()
    X = pd.DataFrame(data.data, columns=data.feature_names)
    y = pd.Series(data.target)
    attr_types = {c: "continuous" for c in X.columns}
    return X, y, attr_types


def load_pima() -> Tuple[pd.DataFrame, pd.Series, Dict[str, str]]:
    url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
    cols = ["Pregnancies", "Glucose", "BP", "SkinThickness", "Insulin", "BMI", "DPF", "Age", "Outcome"]
    df = pd.read_csv(url, header=None, names=cols)
    for col in ["Glucose", "BP", "SkinThickness", "Insulin", "BMI"]:
        df[col] = df[col].replace(0, np.nan)
    y = df["Outcome"].astype(int)
    X = df.drop(columns=["Outcome"])
    attr_types = {c: "continuous" for c in X.columns}
    return X, y, attr_types


def load_iris() -> Tuple[pd.DataFrame, pd.Series, Dict[str, str]]:
    data = _sk_iris()
    X = pd.DataFrame(data.data, columns=data.feature_names)
    y = pd.Series(data.target)
    attr_types = {c: "continuous" for c in X.columns}
    return X, y, attr_types


def load_dermatology() -> Tuple[pd.DataFrame, pd.Series, Dict[str, str]]:
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/dermatology/dermatology.data"
    df = pd.read_csv(url, header=None, na_values="?")
    y = df.iloc[:, -1].astype(int)
    X = df.iloc[:, :-1].copy()
    cols = [f"Attr{i}" for i in range(1, X.shape[1] + 1)]
    X.columns = cols
    attr_types = {c: "categorical" for c in X.columns}
    attr_types["Attr34"] = "continuous"
    return X, y, attr_types


def load_credit() -> Tuple[pd.DataFrame, pd.Series, Dict[str, str]]:
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/credit-screening/crx.data"
    df = pd.read_csv(url, header=None, na_values="?")
    y = (df.iloc[:, -1] == "+").astype(int)
    X = df.iloc[:, :-1].copy()
    cols = [f"Attr{i}" for i in range(1, X.shape[1] + 1)]
    X.columns = cols
    attr_types = {}
    for c in X.columns:
        s = X[c].dropna()
        numeric = pd.to_numeric(s, errors="coerce")
        attr_types[c] = "continuous" if numeric.isna().sum() / len(s) < 0.5 else "categorical"
    return X, y, attr_types


def load_lymphography() -> Tuple[pd.DataFrame, pd.Series, Dict[str, str]]:
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/lymphography/lymphography.data"
    df = pd.read_csv(url, header=None)
    y = df.iloc[:, 0].astype(int)
    X = df.iloc[:, 1:].copy()
    cols = [f"Attr{i}" for i in range(1, X.shape[1] + 1)]
    X.columns = cols
    attr_types = {c: "categorical" for c in X.columns}
    return X, y, attr_types


def load_automobile() -> Tuple[pd.DataFrame, pd.Series, Dict[str, str]]:
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/autos/imports-85.data"
    df = pd.read_csv(url, header=None, na_values="?")
    price = pd.to_numeric(df.iloc[:, 25], errors="coerce")
    y = (price > price.median()).astype(int)
    X = df.drop(columns=[25]).copy()
    cols = [f"Attr{i}" for i in range(1, X.shape[1] + 1)]
    X.columns = cols
    attr_types = {}
    for c in X.columns:
        s = X[c].dropna()
        numeric = pd.to_numeric(s, errors="coerce")
        attr_types[c] = "continuous" if numeric.isna().sum() / len(s) < 0.5 else "categorical"
    mask = ~pd.isna(price)
    X, y = X[mask].reset_index(drop=True), y[mask].reset_index(drop=True)
    return X, y, attr_types


def load_mammographic() -> Tuple[pd.DataFrame, pd.Series, Dict[str, str]]:
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/mammographic-masses/mammographic_masses.data"
    df = pd.read_csv(url, header=None, na_values="?")
    cols = ["BI_RADS", "Age", "Shape", "Margin", "Density", "Severity"]
    df.columns = cols
    y = df["Severity"].astype(int)
    X = df.drop(columns=["Severity"])
    attr_types = {"BI_RADS": "continuous", "Age": "continuous", "Shape": "categorical",
                  "Margin": "categorical", "Density": "categorical"}
    return X, y, attr_types


def load_cylinder_bands() -> Tuple[pd.DataFrame, pd.Series, Dict[str, str]]:
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/cylinder-bands/bands.data"
    df = pd.read_csv(url, header=None, na_values="?")
    y = (df.iloc[:, -1] == "band").astype(int)
    X = df.iloc[:, :-1].copy()
    cols = [f"Attr{i}" for i in range(1, X.shape[1] + 1)]
    X.columns = cols
    attr_types = {}
    for c in X.columns:
        s = X[c].dropna()
        numeric = pd.to_numeric(s, errors="coerce")
        attr_types[c] = "continuous" if numeric.isna().sum() / len(s) < 0.5 else "categorical"
    return X, y, attr_types


def load_mushroom() -> Tuple[pd.DataFrame, pd.Series, Dict[str, str]]:
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/mushroom/agaricus-lepiota.data"
    df = pd.read_csv(url, header=None)
    y = (df.iloc[:, 0] == "p").astype(int)
    X = df.iloc[:, 1:].copy()
    cols = [f"Attr{i}" for i in range(1, X.shape[1] + 1)]
    X.columns = cols
    attr_types = {c: "categorical" for c in X.columns}
    # Subsample to 1000 for tractability
    idx = np.random.RandomState(42).choice(len(X), size=1000, replace=False)
    X = X.iloc[idx].reset_index(drop=True)
    y = y.iloc[idx].reset_index(drop=True)
    return X, y, attr_types


def load_tictactoe() -> Tuple[pd.DataFrame, pd.Series, Dict[str, str]]:
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/tic-tac-toe/tic-tac-toe.data"
    df = pd.read_csv(url, header=None)
    y = (df.iloc[:, -1] == "positive").astype(int)
    X = df.iloc[:, :-1].copy()
    cols = [f"Attr{i}" for i in range(1, X.shape[1] + 1)]
    X.columns = cols
    attr_types = {c: "categorical" for c in X.columns}
    return X, y, attr_types


def load_congressional() -> Tuple[pd.DataFrame, pd.Series, Dict[str, str]]:
    url = ("https://archive.ics.uci.edu/ml/machine-learning-databases/"
           "voting-records/house-votes-84.data")
    col_names = ["target"] + [f"vote{i}" for i in range(1, 17)]
    df = pd.read_csv(url, header=None, names=col_names, na_values="?")
    y = (df["target"] == "democrat").astype(int)
    X = df.drop(columns=["target"])
    attr_types = {c: "categorical" for c in X.columns}
    return X, y, attr_types


def load_heart_hungarian() -> Tuple[pd.DataFrame, pd.Series, Dict[str, str]]:
    url = ("https://archive.ics.uci.edu/ml/machine-learning-databases/"
           "heart-disease/processed.hungarian.data")
    df = pd.read_csv(url, header=None, na_values="?")
    # last col = diagnosis (0=no disease, 1-4=disease); binarize >0 → 1
    y_raw = pd.to_numeric(df.iloc[:, -1], errors="coerce")
    y = (y_raw > 0).astype(int)
    X = df.iloc[:, :-1].copy()
    cols = [f"Attr{i}" for i in range(1, X.shape[1] + 1)]
    X.columns = cols
    attr_types = {}
    for c in X.columns:
        s = X[c].dropna()
        numeric = pd.to_numeric(s, errors="coerce")
        attr_types[c] = "continuous" if numeric.isna().sum() / max(len(s), 1) < 0.5 else "categorical"
    # Drop rows where target is NaN
    mask = y_raw.notna()
    X = X[mask].reset_index(drop=True)
    y = y[mask].reset_index(drop=True)
    return X, y, attr_types


def load_hypothyroid() -> Tuple[pd.DataFrame, pd.Series, Dict[str, str]]:
    url = ("https://archive.ics.uci.edu/ml/machine-learning-databases/"
           "thyroid-disease/hypothyroid.data")
    df = pd.read_csv(url, header=None, na_values="?")
    # col 0 = class label (e.g. "hypothyroid", "negative|...")
    # Binary: "hypothyroid" vs rest
    y_raw = df.iloc[:, 0].astype(str).str.split("|").str[0].str.strip()
    y = (y_raw == "hypothyroid").astype(int)
    X = df.iloc[:, 1:].copy()
    cols = [f"Attr{i}" for i in range(1, X.shape[1] + 1)]
    X.columns = cols
    attr_types = {}
    for c in X.columns:
        s = X[c].dropna()
        numeric = pd.to_numeric(s, errors="coerce")
        attr_types[c] = "continuous" if numeric.isna().sum() / max(len(s), 1) < 0.5 else "categorical"
    return X, y, attr_types


def load_primary_tumor() -> Tuple[pd.DataFrame, pd.Series, Dict[str, str]]:
    url = ("https://archive.ics.uci.edu/ml/machine-learning-databases/"
           "primary-tumor/primary-tumor.data")
    df = pd.read_csv(url, header=None, na_values="?")
    # col 0 = class (1–22), cols 1-17 = attributes
    y_raw = df.iloc[:, 0].astype(int)
    X = df.iloc[:, 1:].copy()
    cols = [f"Attr{i}" for i in range(1, X.shape[1] + 1)]
    X.columns = cols
    attr_types = {c: "categorical" for c in X.columns}
    # Binary: class 1 (lung) vs rest — class 1 is largest group
    y = (y_raw == 1).astype(int)
    return X, y, attr_types


