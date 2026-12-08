"""Normalización de cualquier tabla universitaria al esquema común [0, 1]."""

import numpy as np
import pandas as pd

from stay.schema import AGE_MAX, AGE_MIN, CANONICAL_FIELDS, FEATURE_COLUMNS, FIELD_NAMES


def _as_list(x):
    return x if isinstance(x, list) else [x]


def _numeric_cols(df: pd.DataFrame, cols) -> pd.DataFrame:
    out = []
    for c in _as_list(cols):
        s = df[c].astype(str).str.replace(",", ".", regex=False)
        out.append(pd.to_numeric(s, errors="coerce"))
    return pd.concat(out, axis=1)


def birth_age(df: pd.DataFrame, source: str, ref_col=None) -> pd.Series:
    raw = df[source].astype(str).str.strip()
    try:
        born = pd.to_datetime(raw, errors="coerce", dayfirst=True, format="mixed")
    except Exception:
        born = pd.to_datetime(raw, errors="coerce", dayfirst=True)
    if ref_col is not None and ref_col in df.columns:
        year = pd.to_numeric(df[ref_col].astype(str).str.extract(r"((?:19|20)\d{2})")[0], errors="coerce")
        year = year.fillna(pd.Timestamp.today().year)
    else:
        year = pd.Series(pd.Timestamp.today().year, index=df.index)
    return (year - born.dt.year).astype(float)


def _scale_01(values: pd.Series, vmin: float, vmax: float, invert: bool = False) -> pd.Series:
    z = ((values - vmin) / max(vmax - vmin, 1e-6)).clip(0, 1)
    return 1.0 - z if invert else z


def _convert_field(df: pd.DataFrame, name: str, rule: dict) -> pd.Series:
    kind = rule.get("type", CANONICAL_FIELDS[name][1])

    if "letter_map" in rule:
        cols = [df[c].astype(str).str.strip().str.upper().map(rule["letter_map"]) for c in _as_list(rule["source"])]
        vals = pd.concat(cols, axis=1).astype(float)
        vmin, vmax = min(rule["letter_map"].values()), max(rule["letter_map"].values())
        return _scale_01(vals.mean(axis=1), vmin, vmax)

    if "ordinal_map" in rule:
        raw = df[rule["source"]].astype(str).str.strip().str.lower()
        return raw.map(rule["ordinal_map"]).astype(float)

    if name == "age":
        vals = (
            birth_age(df, rule["source"], rule.get("reference_column"))
            if rule.get("birthdate")
            else _numeric_cols(df, rule["source"]).iloc[:, 0]
        )
        return _scale_01(vals, AGE_MIN, AGE_MAX)

    if kind == "ratio":
        num = _numeric_cols(df, rule["numerator"]).sum(axis=1, min_count=1)
        den = _numeric_cols(df, rule["denominator"]).sum(axis=1, min_count=1)
        return (num / den.replace(0, np.nan)).clip(0, 1)

    if kind == "binary":
        true_vals = {str(v).strip().lower() for v in rule["true_values"]}
        raw = df[rule["source"]].astype(str).str.strip().str.lower()
        out = raw.isin(true_vals).astype(float)
        out[df[rule["source"]].isna()] = np.nan
        return out

    vals = _numeric_cols(df, rule["source"])
    if rule.get("zero_is_missing") and name != "gpa":
        vals = vals.replace(0, np.nan)
    vmin, vmax = rule["scale"]["min"], rule["scale"]["max"]
    return _scale_01(vals.mean(axis=1), vmin, vmax, rule.get("invert", False))


def add_composite_features(X: pd.DataFrame) -> pd.DataFrame:
    """Agrega tres índices resumen calculados sobre las columnas disponibles."""
    X = X.copy()
    risk_cols = []
    for name in FIELD_NAMES:
        direction = CANONICAL_FIELDS[name][3]
        if X[name].notna().any():
            r = X[name] if direction == 1 else (1.0 - X[name])
            risk_cols.append(r)

    if risk_cols:
        mat = pd.concat(risk_cols, axis=1)
        X["composite_risk_mean"] = mat.mean(axis=1)
        X["composite_risk_max"] = mat.max(axis=1)
    else:
        X["composite_risk_mean"] = 0.5
        X["composite_risk_max"] = 0.5

    core_cols = [
        1.0 - X[c]
        for c in ("gpa", "approval_rate", "attendance_rate", "engagement_score")
        if X[c].notna().any()
    ]
    if core_cols:
        X["academic_core_risk"] = pd.concat(core_cols, axis=1).mean(axis=1)
    else:
        X["academic_core_risk"] = X["composite_risk_mean"]

    return X[FEATURE_COLUMNS].astype("float32")


def to_canonical(df_raw: pd.DataFrame, config: dict, with_target: bool = True, use_percentile_rank: bool = True):
    fields = config["fields"]
    X = pd.DataFrame(index=df_raw.index, dtype=float)
    for name in FIELD_NAMES:
        if name in fields:
            s = _convert_field(df_raw, name, fields[name])
            kind = CANONICAL_FIELDS[name][1]
            # Ranking percentilar dentro de cada universidad para evitar diferencias de escala
            if use_percentile_rank and kind != "binary" and s.notna().sum() >= 25 and s.nunique(dropna=True) > 3:
                X[name] = s.rank(pct=True, method="average")
            else:
                X[name] = s
        else:
            X[name] = np.nan

    if X["gpa"].isna().any():
        X["gpa"] = X["gpa"].fillna(X["gpa"].median() if X["gpa"].notna().any() else 0.5)

    X = add_composite_features(X)

    y = None
    t = config.get("target")
    if with_target and t and t["column"] in df_raw.columns:
        pos = {str(v).strip().lower() for v in t["positive_values"]}
        y = df_raw[t["column"]].astype(str).str.strip().str.lower().isin(pos).astype("float32")

    ids = (
        df_raw[config["id_column"]]
        if config.get("id_column") in df_raw.columns
        else pd.Series(df_raw.index, index=df_raw.index)
    )
    return X, y, ids
