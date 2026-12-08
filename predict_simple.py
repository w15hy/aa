"""Simple, reproducible student dropout prediction using one logistic model.

This intentionally keeps the prediction path small: canonicalize the columns,
fit one model from labelled CSV/Excel cohorts, select a decision threshold from
out-of-fold predictions, and emit a binary prediction. It does not use risk tiers
or average predictions from multiple models.
"""

from __future__ import annotations

import argparse
import glob
import os
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline

from stay.autodetect import auto_config
from stay.ingestion import read_table
from stay.schema import FEATURE_COLUMNS
from stay.standardize import to_canonical


POSITIVE_LABEL = "Deserta"
NEGATIVE_LABEL = "Continúa"


def make_model() -> Pipeline:
    """Use a single interpretable model; no class weighting distorts probabilities."""
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("classifier", LogisticRegression(C=1.0, max_iter=2000, random_state=42)),
    ])


def choose_threshold(y: np.ndarray, probabilities: np.ndarray) -> float:
    """Choose the best balanced-accuracy cutoff using out-of-fold probabilities.

    Balanced accuracy gives equal importance to both classes and, unlike a fixed
    recall target, does not intentionally mark nearly every student positive.
    Ties are resolved in favour of a cutoff nearer 0.5.
    """
    y = np.asarray(y, dtype=int)
    probabilities = np.asarray(probabilities, dtype=float)
    if np.unique(y).size != 2 or not np.isfinite(probabilities).all():
        return 0.5

    candidates = np.unique(np.concatenate(([0.0, 0.5, 1.0], probabilities)))
    scores = np.array([
        balanced_accuracy_score(y, probabilities >= cutoff)
        for cutoff in candidates
    ])
    best = np.flatnonzero(np.isclose(scores, scores.max()))
    return float(candidates[best[np.argmin(np.abs(candidates[best] - 0.5))]])


def load_training_data(paths: list[str]) -> tuple[pd.DataFrame, np.ndarray, list[str]]:
    """Load labelled cohorts and normalize each cohort into the shared schema."""
    features, targets, included = [], [], []
    for path in paths:
        raw, _ = read_table(path, auto_collapse=True)
        config, _ = auto_config(raw, with_target=True)
        if not config.get("usable") or not config.get("target"):
            print(f"[omitido] {path}: no se encontró una etiqueta utilizable de deserción.")
            continue

        X, y, _ = to_canonical(raw, config, with_target=True, use_percentile_rank=True)
        if y is None or y.nunique(dropna=True) != 2:
            print(f"[omitido] {path}: la etiqueta no tiene dos clases.")
            continue
        features.append(X[FEATURE_COLUMNS])
        targets.append(y.astype(int).to_numpy())
        included.append(path)

    if not features:
        raise ValueError("No hay cohortes etiquetadas utilizables. Revisa las columnas de deserción de data/.")
    return pd.concat(features, ignore_index=True), np.concatenate(targets), included


def out_of_fold_probabilities(X: pd.DataFrame, y: np.ndarray) -> np.ndarray:
    """Generate probabilities for threshold selection without scoring on train rows."""
    _, counts = np.unique(y, return_counts=True)
    folds = min(5, int(counts.min()))
    if folds < 2:
        return np.full(len(y), 0.5, dtype=float)
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=42)
    return cross_val_predict(make_model(), X, y, cv=cv, method="predict_proba")[:, 1]


def predict_file(input_path: str, training_paths: list[str], output_path: str) -> dict:
    X_train, y_train, included = load_training_data(training_paths)
    oof = out_of_fold_probabilities(X_train, y_train)
    threshold = choose_threshold(y_train, oof)

    model = make_model().fit(X_train, y_train)
    raw, _ = read_table(input_path, auto_collapse=True)
    config, _ = auto_config(raw, with_target=True)
    if not config.get("fields", {}).get("gpa"):
        raise ValueError("No se encontró promedio/notas. Se detiene la predicción en vez de inventar datos.")

    X, y_real, ids = to_canonical(raw, config, with_target=True, use_percentile_rank=True)
    probabilities = model.predict_proba(X[FEATURE_COLUMNS])[:, 1]
    predicted = (probabilities >= threshold).astype(int)

    result = pd.DataFrame({
        "id_estudiante": ids.astype(str).to_numpy(),
        "probabilidad_desercion": np.round(probabilities, 4),
        "prediccion": np.where(predicted == 1, POSITIVE_LABEL, NEGATIVE_LABEL),
        "umbral": round(threshold, 4),
    })
    if y_real is not None:
        actual = y_real.astype(int).to_numpy()
        result["real"] = np.where(actual == 1, POSITIVE_LABEL, NEGATIVE_LABEL)
        result["acierto"] = np.where(predicted == actual, "Sí", "No")

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    result.to_csv(output_path, index=False, encoding="utf-8-sig")

    summary = {
        "rows": len(result),
        "threshold": threshold,
        "predicted_dropout_rate": float(predicted.mean()) if len(predicted) else 0.0,
        "training_files": included,
        "output": output_path,
    }
    if y_real is not None and np.unique(y_real).size == 2:
        summary.update({
            "accuracy": float(accuracy_score(y_real, predicted)),
            "balanced_accuracy": float(balanced_accuracy_score(y_real, predicted)),
            "precision": float(precision_score(y_real, predicted, zero_division=0)),
            "recall": float(recall_score(y_real, predicted, zero_division=0)),
        })
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Predicción simple de deserción con un único modelo logístico.")
    parser.add_argument("archivo", help="CSV o Excel de estudiantes a evaluar")
    parser.add_argument("--train", nargs="+", help="Cohortes etiquetadas; por defecto usa los archivos CSV de data/")
    parser.add_argument("--out", default="outputs/prediccion_simple.csv", help="CSV de resultados")
    args = parser.parse_args()

    train_paths = args.train or sorted(glob.glob(os.path.join("data", "*.csv")) + glob.glob(os.path.join("data", "*.xlsx")))
    if not train_paths:
        raise SystemExit("No se encontraron archivos de entrenamiento en data/.")
    try:
        summary = predict_file(args.archivo, train_paths, args.out)
    except (ValueError, OSError) as exc:
        raise SystemExit(str(exc)) from exc

    print(f"Estudiantes: {summary['rows']:,}")
    print(f"Umbral binario (validación cruzada): {summary['threshold']:.3f}")
    print(f"Predichos como deserción: {summary['predicted_dropout_rate']:.1%}")
    if "accuracy" in summary:
        print(
            "Evaluación contra la etiqueta real -> "
            f"Acierto: {summary['accuracy']:.1%} | "
            f"Acierto balanceado: {summary['balanced_accuracy']:.1%} | "
            f"Precisión: {summary['precision']:.1%} | Recall: {summary['recall']:.1%}"
        )
    else:
        print("Sin etiqueta real: se muestran predicciones, no se puede medir si acertó.")
    print(f"Resultados guardados en: {summary['output']}")


if __name__ == "__main__":
    main()
