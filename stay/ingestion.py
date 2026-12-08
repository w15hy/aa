"""Lectura de tablas CSV/Excel y consolidación de registros por asignatura."""

import io
import numpy as np
import pandas as pd


def _clean_headers(df: pd.DataFrame) -> pd.DataFrame:
    df.columns = [
        str(c).replace("\ufeff", "").replace("ï»¿", "").strip()
        for c in df.columns
    ]
    return df


def _parse_decimal(series: pd.Series) -> pd.Series:
    return pd.to_numeric(
        series.astype(str).str.replace(",", ".", regex=False),
        errors="coerce",
    )


def collapse_if_longitudinal(df: pd.DataFrame):
    """Agrupa a 1 fila por estudiante cuando la tabla viene por asignatura (ej. UPV).

    Evita que el mismo estudiante aparezca repartido entre train y test, y deja
    por fuera columnas posteriores al retiro como matricula_activa o baja_fecha.
    """
    if "dni_hash" not in df.columns:
        return df, None

    n_rows = len(df)
    n_unique = int(df["dni_hash"].nunique(dropna=True))
    if n_rows == 0 or n_unique >= n_rows * 0.80:
        return df, None

    work = df.copy()
    num_cols = [
        "nota14_hash", "nota10_hash", "nota_asig_hash",
        "cred_mat_total", "cred_sup_total", "impagado_curso_mat",
    ]
    lms_cols = [c for c in work.columns if c.startswith("pft_total_minutes_")]
    wifi_cols = [c for c in work.columns if c.startswith("n_wifi_days_")]

    for col in num_cols + lms_cols + wifi_cols:
        if col in work.columns:
            work[col] = _parse_decimal(work[col])

    work["_lms_min"] = work[lms_cols].sum(axis=1, min_count=1) if lms_cols else np.nan
    work["_wifi_days"] = work[wifi_cols].sum(axis=1, min_count=1) if wifi_cols else np.nan

    grp = work.groupby("dni_hash", sort=False)
    out = pd.DataFrame({"student_id": grp["dni_hash"].first().values})

    if "nota_asig_hash" in work.columns:
        out["gpa"] = grp["nota_asig_hash"].mean().values
    if "cred_mat_total" in work.columns:
        out["enrolled_credits"] = grp["cred_mat_total"].first().values
    if "cred_sup_total" in work.columns:
        out["approved_credits"] = grp["cred_sup_total"].first().values
    if "nota14_hash" in work.columns:
        out["admission_grade"] = grp["nota14_hash"].first().values
    elif "nota10_hash" in work.columns:
        out["admission_grade"] = grp["nota10_hash"].first().values
    if wifi_cols:
        out["attendance_rate"] = grp["_wifi_days"].mean().values
    if lms_cols:
        out["engagement_score"] = grp["_lms_min"].sum(min_count=1).values
    if "impagado_curso_mat" in work.columns:
        out["debtor"] = (grp["impagado_curso_mat"].max().fillna(0) > 0).astype(int).values
    if "dedicacion" in work.columns:
        out["part_time_job"] = (
            grp["dedicacion"].first().astype(str).str.strip().str.upper() == "TP"
        ).astype(int).values
    if "abandono_hash" in work.columns:
        work["_drop"] = (work["abandono_hash"].astype(str).str.strip().str.upper() == "A").astype(int)
        out["dropout"] = work.groupby("dni_hash", sort=False)["_drop"].max().values

    info = {
        "collapsed": True,
        "raw_rows": int(n_rows),
        "unique_students": int(len(out)),
        "avg_rows_per_student": round(n_rows / max(len(out), 1), 2),
        "excluded_leakage_cols": [c for c in ("matricula_activa", "baja_fecha") if c in df.columns],
    }
    return out, info


def read_table(path: str, sep=None, auto_collapse: bool = True):
    df = None
    if path.lower().endswith((".xlsx", ".xls")):
        df = pd.read_excel(path)
    else:
        if sep is None:
            with open(path, "r", encoding="utf-8-sig", errors="replace") as fh:
                first = fh.readline()
            sep = ";" if first.count(";") > first.count(",") else ","
        for enc in ("utf-8-sig", "latin-1"):
            try:
                df = pd.read_csv(path, sep=sep, encoding=enc, low_memory=False)
                break
            except UnicodeDecodeError:
                continue

    if df is None:
        raise ValueError(f"No se pudo leer el archivo: {path}")

    df = _clean_headers(df)
    info = None
    if auto_collapse:
        df, info = collapse_if_longitudinal(df)
    return df, info


def read_table_bytes(data: bytes, filename: str, auto_collapse: bool = True):
    df = None
    if filename.lower().endswith((".xlsx", ".xls")):
        df = pd.read_excel(io.BytesIO(data))
    else:
        first_line = data[:4096].decode("utf-8-sig", errors="replace").splitlines()[0] if data else ""
        sep = ";" if first_line.count(";") > first_line.count(",") else ","
        for enc in ("utf-8-sig", "latin-1"):
            try:
                df = pd.read_csv(io.BytesIO(data), sep=sep, encoding=enc, low_memory=False)
                break
            except UnicodeDecodeError:
                continue

    if df is None:
        raise ValueError(f"No se pudo abrir el archivo: {filename}")

    df = _clean_headers(df)
    info = None
    if auto_collapse:
        df, info = collapse_if_longitudinal(df)
    return df, info
