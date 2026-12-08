"""Modelos, evaluación, estratificación de riesgo y explicaciones individuales."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline

from stay.autodetect import auto_config, check_drift
from stay.schema import (
    CANONICAL_FIELDS,
    FEATURE_COLUMNS,
    FIELD_NAMES,
    INTERVENTION_PLAYBOOK,
    OPTIONAL_FIELDS,
)
from stay.standardize import add_composite_features, to_canonical

MIN_SIGNAL_AUC = 0.58


class AllNaNColumnGuard(BaseEstimator, TransformerMixin):
    """Reemplaza por 0.5 solo las columnas completamente vacías en entrenamiento.

    En NumPy 2.4+, HistGradientBoosting falla al calcular cortes si una columna
    llega con 100 % de NaN (frecuente en un fold LOUO). Las columnas con datos
    parciales conservan sus NaN nativos.
    """

    def fit(self, X, y=None):
        arr = np.asarray(X, dtype=float)
        self.all_nan_mask_ = np.isnan(arr).all(axis=0)
        return self

    def transform(self, X):
        arr = np.asarray(X, dtype=float).copy()
        if np.any(self.all_nan_mask_):
            arr[:, self.all_nan_mask_] = 0.5
        return arr


def make_hgb(max_iter=260, learning_rate=0.05, max_depth=6, l2_regularization=2.5, class_weight="balanced", seed=42):
    return Pipeline([
        ("guard", AllNaNColumnGuard()),
        ("clf", HistGradientBoostingClassifier(
            max_iter=max_iter,
            learning_rate=learning_rate,
            max_depth=max_depth,
            l2_regularization=l2_regularization,
            class_weight=class_weight,
            random_state=seed,
        )),
    ])


def mask_augment_df(X_df: pd.DataFrame, rng, p_drop: float = 0.35) -> pd.DataFrame:
    """Oculta aleatoriamente campos opcionales para entrenar robustez ante columnas faltantes."""
    X = X_df.copy()
    n = len(X)
    for f in OPTIONAL_FIELDS:
        drop = rng.random(n) < p_drop
        X.loc[drop, f] = np.nan
    return add_composite_features(X)


def build_models(seed: int = 42) -> dict:
    imp = lambda: SimpleImputer(strategy="constant", fill_value=0.5)
    return {
        "HistGradientBoosting": make_hgb(
            max_iter=260, learning_rate=0.05, max_depth=6,
            l2_regularization=2.5, class_weight="balanced", seed=seed,
        ),
        "Random Forest": Pipeline([
            ("imp", imp()),
            ("clf", RandomForestClassifier(
                n_estimators=220, max_depth=10, min_samples_leaf=8,
                class_weight="balanced_subsample", n_jobs=-1, random_state=seed,
            )),
        ]),
        "Extra Trees": Pipeline([
            ("imp", imp()),
            ("clf", ExtraTreesClassifier(
                n_estimators=220, max_depth=12, min_samples_leaf=6,
                class_weight="balanced_subsample", n_jobs=-1, random_state=seed,
            )),
        ]),
        "Regresión Logística": Pipeline([
            ("imp", imp()),
            ("clf", LogisticRegression(max_iter=1500, class_weight="balanced", C=0.5)),
        ]),
        "Red Neuronal (MLP)": Pipeline([
            ("imp", imp()),
            ("clf", MLPClassifier(
                hidden_layer_sizes=(64, 32), activation="relu", alpha=2e-3,
                batch_size=64, max_iter=120, early_stopping=True,
                n_iter_no_change=12, random_state=seed,
            )),
        ]),
    }


def fit_model(clf, X, y, sample_weight=None):
    if sample_weight is None:
        return clf.fit(X, y)
    if isinstance(clf, Pipeline):
        step_name, est = clf.steps[-1]
        if isinstance(est, MLPClassifier):
            return clf.fit(X, y)
        return clf.fit(X, y, **{f"{step_name}__sample_weight": sample_weight})
    return clf.fit(X, y, sample_weight=sample_weight)


def compute_university_weights(uni_arr: np.ndarray) -> np.ndarray:
    """Da el mismo peso total a cada institución sin importar cuántas filas aporte."""
    uniq, counts = np.unique(uni_arr, return_counts=True)
    n_unis = len(uniq)
    total = len(uni_arr)
    w_map = {u: total / (n_unis * c) for u, c in zip(uniq, counts)}
    return np.array([w_map[u] for u in uni_arr], dtype=np.float64)


def check_dataset_signal(X: pd.DataFrame, y: pd.Series) -> float:
    """Validación rápida 3-fold para descartar archivos sin señal predictiva."""
    X_valid = X.dropna(axis=1, how="all")
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    aucs = []
    for tr, va in skf.split(X_valid, y):
        clf = make_hgb(max_iter=80, learning_rate=0.1, max_depth=4, l2_regularization=1.0, class_weight=None, seed=42)
        clf.fit(X_valid.iloc[tr], y.iloc[tr])
        p = clf.predict_proba(X_valid.iloc[va])[:, 1]
        aucs.append(roc_auc_score(y.iloc[va], p))
    return float(np.mean(aucs))


def predict_ensemble(models_dict: dict, model_names: list, weights: list, X_df: pd.DataFrame) -> np.ndarray:
    return sum(float(w) * models_dict[name].predict_proba(X_df)[:, 1] for w, name in zip(weights, model_names))


def select_threshold_oof(y_true: np.ndarray, probs_oof: np.ndarray, min_recall: float = 0.80) -> float:
    """Fija el punto de corte usando solo predicciones out-of-fold."""
    _, rec, thr = precision_recall_curve(y_true, probs_oof)
    ok = np.where(rec[:-1] >= min_recall)[0]
    return float(thr[ok[-1]]) if len(ok) else 0.50


def compute_risk_tiers(probs: np.ndarray, threshold: float) -> np.ndarray:
    """Agrupa probabilidades en 4 niveles; usa percentiles si el dominio comprime el rango."""
    p = np.asarray(probs, dtype=float)
    crit_cut = max(threshold + 0.15, 0.78)
    tiers = np.where(
        p >= crit_cut, "CRÍTICO",
        np.where(p >= threshold, "ALTO",
        np.where(p >= threshold * 0.65, "MEDIO", "BAJO"))
    )
    if len(p) >= 20 and (tiers == "CRÍTICO").sum() == 0 and np.nanmax(p) > np.nanmin(p):
        p92, p75, p45 = np.quantile(p, [0.92, 0.75, 0.45])
        tiers = np.where(
            p >= p92, "CRÍTICO",
            np.where(p >= p75, "ALTO",
            np.where(p >= p45, "MEDIO", "BAJO"))
        )
    return tiers


def precision_at_k(y_true: np.ndarray, probs: np.ndarray, frac: float) -> float:
    k = max(1, int(round(len(y_true) * frac)))
    top_idx = np.argsort(-probs)[:k]
    return float(np.mean(y_true[top_idx]))


def explain_student(row_vec: np.ndarray, ref_stats: dict, weights_imp: dict) -> list:
    cols = {c: i for i, c in enumerate(FEATURE_COLUMNS)}
    reasons = []
    for f in FIELD_NAMES:
        val = float(row_vec[cols[f]])
        if np.isnan(val):
            continue
        med = ref_stats["fields"][f]["median"] if ref_stats["fields"].get(f) else 0.5
        direction = CANONICAL_FIELDS[f][3]
        delta = (val - med) * direction
        imp = float(weights_imp.get(f, 0.05))
        score = max(0.0, delta) * (imp + 0.05)
        if score > 0.002:
            reasons.append({
                "field": f,
                "label": CANONICAL_FIELDS[f][0],
                "value": round(val, 3),
                "impact": round(score * 100, 1),
                "action": INTERVENTION_PLAYBOOK.get(f, "Seguimiento con consejería académica."),
            })
    reasons.sort(key=lambda r: r["impact"], reverse=True)
    if not reasons:
        gpa_val = float(row_vec[0]) if not np.isnan(row_vec[0]) else 0.5
        reasons.append({
            "field": "gpa",
            "label": "Perfil multifactorial",
            "value": round(gpa_val, 3),
            "impact": 10.0,
            "action": "Entrevista diagnóstica preventiva con Bienestar Universitario.",
        })
    return reasons[:3]


def evaluate_predictions(
    probs: np.ndarray,
    threshold: float,
    X_df: pd.DataFrame,
    ids,
    ref_stats: dict,
    imp_by_field: dict,
    y=None,
    entries=None,
    source_name: str = "dataset",
    collapse_info=None,
    universities_col=None,
    max_sample: int = 160,
    build_full_df: bool = False,
) -> dict:
    probs = np.asarray(probs, dtype=float)
    tiers = compute_risk_tiers(probs, threshold)
    preds = (probs >= threshold).astype(int)
    n = len(probs)

    has_gt = y is not None and pd.Series(y).nunique(dropna=True) == 2
    y_arr = np.asarray(y, dtype=int) if has_gt else None
    total_real_dropouts = int(y_arr.sum()) if has_gt else 0

    tier_ladder = []
    for lvl in ("CRÍTICO", "ALTO", "MEDIO", "BAJO"):
        m = tiers == lvl
        cnt = int(m.sum())
        pred_cnt = int((preds[m] == 1).sum()) if cnt else 0
        row = {
            "tier": lvl,
            "count": cnt,
            "pct": round(cnt / max(n, 1), 4),
            "mean_prob": round(float(probs[m].mean()), 4) if cnt else 0.0,
            "predicted_dropouts": pred_cnt,
            "predicted_pct": round(pred_cnt / max(n, 1), 4),
        }
        if has_gt:
            drop_cnt = int(y_arr[m].sum()) if cnt else 0
            det_cnt = int(((y_arr == 1) & (preds == 1) & m).sum()) if cnt else 0
            row["actual_dropouts"] = drop_cnt
            row["detected_dropouts"] = det_cnt
            row["pct_of_all_dropouts"] = round(drop_cnt / max(total_real_dropouts, 1), 4)
            row["detected_pct_of_all"] = round(det_cnt / max(total_real_dropouts, 1), 4)
            row["real_dropout_rate"] = round(drop_cnt / cnt, 4) if cnt else 0.0
        tier_ladder.append(row)

    metrics = None
    cm_dict = None
    roc_points = []
    if has_gt:
        auc = float(roc_auc_score(y_arr, probs))
        ap = float(average_precision_score(y_arr, probs))
        brier = float(brier_score_loss(y_arr, probs))
        tn, fp, fn, vp = confusion_matrix(y_arr, preds).ravel()
        recall = vp / max(vp + fn, 1)
        prec = vp / max(vp + fp, 1)
        f1 = 2 * prec * recall / max(prec + recall, 1e-6)
        acc = (vp + tn) / max(n, 1)
        base_rate = float(y_arr.mean())
        naive_acc = max(base_rate, 1.0 - base_rate)
        p10 = precision_at_k(y_arr, probs, 0.10)
        p20 = precision_at_k(y_arr, probs, 0.20)

        metrics = {
            "roc_auc": round(auc, 4),
            "pr_auc": round(ap, 4),
            "recall": round(float(recall), 4),
            "precision": round(float(prec), 4),
            "f1": round(float(f1), 4),
            "accuracy": round(float(acc), 4),
            "naive_accuracy": round(float(naive_acc), 4),
            "brier": round(brier, 4),
            "base_rate": round(base_rate, 4),
            "threshold": round(float(threshold), 4),
            "precision_at_10": round(p10, 4),
            "precision_at_20": round(p20, 4),
            "lift_at_10": round(float(p10 / max(base_rate, 1e-6)), 2),
            "lift_overall": round(float(prec / max(base_rate, 1e-6)), 2),
        }
        cm_dict = {"vp": int(vp), "fn": int(fn), "fp": int(fp), "vn": int(tn)}

        fpr, tpr, _ = roc_curve(y_arr, probs)
        step = max(1, len(fpr) // 45)
        roc_points = [{"x": round(float(fpr[i]), 4), "y": round(float(tpr[i]), 4)} for i in range(0, len(fpr), step)]
        if roc_points and roc_points[-1]["x"] < 1.0:
            roc_points.append({"x": 1.0, "y": 1.0})

    drift = check_drift(X_df, ref_stats)
    autodetect_list = []
    if entries is not None:
        for f, cols, conf, det in entries:
            autodetect_list.append({
                "field": f,
                "label": CANONICAL_FIELDS[f][0],
                "mapped_cols": list(cols),
                "confidence": round(float(conf), 3),
                "detail": det,
                "detected": bool(cols),
            })

    X_vals = X_df.values
    ids_arr = np.asarray(ids.astype(str)) if hasattr(ids, "astype") else np.asarray(ids, dtype=str)
    att_idx = FEATURE_COLUMNS.index("attendance_rate")
    order = np.argsort(-probs)
    if n <= max_sample:
        sample_idx = order
    else:
        n_top = int(max_sample * 0.56)
        n_mid = int(max_sample * 0.25)
        n_low = max_sample - n_top - n_mid
        mid_start = max(n_top, n // 2 - n_mid // 2)
        sample_idx = np.unique(np.concatenate([order[:n_top], order[mid_start:mid_start + n_mid], order[-n_low:]]))

    students_sample = []
    for k in sample_idx:
        pr = float(probs[k])
        rs = explain_student(X_vals[k], ref_stats, imp_by_field)
        att_v = X_vals[k, att_idx]
        item = {
            "id": str(ids_arr[k]),
            "university": str(universities_col[k]) if universities_col is not None else source_name,
            "prob": round(pr, 4),
            "risk": str(tiers[k]),
            "predicted": "Deserta" if preds[k] == 1 else "Continúa",
            "gpa_norm": round(float(X_vals[k, 0]), 3),
            "attendance_norm": None if np.isnan(att_v) else round(float(att_v), 3),
            "reasons": rs,
            "primary_action": rs[0]["action"],
        }
        if has_gt:
            yt = int(y_arr[k])
            yp = int(preds[k])
            item["actual"] = "Desertó" if yt == 1 else "Continúa"
            if yt == 1 and yp == 1:
                item["verdict"] = "Acierto (desertor)"
            elif yt == 0 and yp == 0:
                item["verdict"] = "Acierto (continúa)"
            elif yt == 1 and yp == 0:
                item["verdict"] = "Falso negativo"
            else:
                item["verdict"] = "Falsa alarma"
        students_sample.append(item)
    students_sample.sort(key=lambda s: s["prob"], reverse=True)

    result = {
        "source": source_name,
        "rows": int(n),
        "collapse_info": collapse_info,
        "autodetect": autodetect_list,
        "drift": drift,
        "tier_ladder": tier_ladder,
        "has_ground_truth": has_gt,
        "metrics": metrics,
        "confusion_matrix": cm_dict,
        "roc_curve": roc_points,
        "students_sample": students_sample,
    }

    if build_full_df:
        top_factors, actions = [], []
        for i in range(n):
            rs = explain_student(X_vals[i], ref_stats, imp_by_field)
            top_factors.append(" | ".join(f"{r['label']} ({r['impact']:.0f}%)" for r in rs[:2]))
            actions.append(rs[0]["action"])
        full_df = pd.DataFrame({
            "id_estudiante": ids_arr,
            "prob_desercion": np.round(probs, 4),
            "nivel_riesgo": tiers,
            "predicho": np.where(preds == 1, "deserta", "continúa"),
            "factores_principales": top_factors,
            "intervencion_sugerida": actions,
        })
        if has_gt:
            full_df["real"] = np.where(y_arr == 1, "deserta", "continúa")
            full_df["veredicto"] = np.where(
                (y_arr == 1) & (preds == 1), "Acierto (desertor)",
                np.where((y_arr == 0) & (preds == 0), "Acierto (continúa)",
                np.where((y_arr == 1) & (preds == 0), "Falso negativo", "Falsa alarma"))
            )
        result["full_df"] = full_df.sort_values("prob_desercion", ascending=False)

    return result


def run_cold_inference(
    df_raw: pd.DataFrame,
    bundle: dict,
    source_name: str = "archivo.csv",
    collapse_info=None,
    with_target: bool = True,
    max_sample: int = 160,
    build_full_df: bool = False,
) -> dict:
    cfg, entries = auto_config(df_raw, with_target=with_target)
    if not cfg["fields"].get("gpa"):
        raise ValueError(
            "No se encontró ninguna columna de promedio o notas en el archivo. "
            "Se necesita al menos una medida académica para calcular el riesgo."
        )

    X, y, ids = to_canonical(df_raw, cfg, with_target=with_target, use_percentile_rank=True)
    probs = predict_ensemble(bundle["models"], bundle["model_names"], bundle["weights"], X)
    thr = float(bundle["threshold"])

    return evaluate_predictions(
        probs=probs,
        threshold=thr,
        X_df=X,
        ids=ids,
        ref_stats=bundle["ref_stats"],
        imp_by_field=bundle["imp_by_field"],
        y=y,
        entries=entries,
        source_name=source_name,
        collapse_info=collapse_info,
        max_sample=max_sample,
        build_full_df=build_full_df,
    )
