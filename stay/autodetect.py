"""Detección automática de columnas, escalas de calificación y cambio de distribución."""

import re
import unicodedata
from difflib import SequenceMatcher
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from stay.schema import FIELD_NAMES

MIN_CONFIDENCE = 0.60
STANDARD_SCALES = [(0, 1), (0, 4), (0, 5), (1, 7), (0, 10), (0, 14), (0, 20), (0, 100), (0, 200)]

# (nombres directos, equivalentes o proxies secundarios)
SYNONYMS = {
    "gpa": (
        ["gpa", "cgpa", "cwaa", "promedio", "papa", "pga", "semester gpa", "gpa current", "gpa history"],
        ["nota", "notas", "calificacion", "grade", "grades", "average", "marks"],
    ),
    "attendance_rate": (
        ["attendance rate", "attendance", "asistencia", "asist"],
        ["presence", "wifi days"],
    ),
    "engagement_score": (
        ["engagement score", "engagement", "study hours", "horas estudio", "lms"],
        ["submission", "participation", "quiz", "login", "motivation", "participacion",
         "entregas", "advisor meeting", "counseling sessions"],
    ),
    "stress_risk": (
        ["stress index", "stress level", "stress", "estres", "ansiedad", "anxiety", "burnout"],
        ["assignment delay", "delay", "retraso", "enrollment gap"],
    ),
    "warnings_failures": (
        ["subject failure", "academic warning", "failure", "failed", "reprobad", "perdid", "warning", "alerta"],
        ["probation", "sancion"],
    ),
    "admission_score": (
        ["admission grade", "admission score", "admision", "admission", "icfes", "saber", "entrance", "puntaje"],
        ["previous academic", "previous qualification"],
    ),
    "age": (
        ["age at enrollment", "edad", "age"],
        [],
    ),
    "scholarship": (
        ["scholarship", "beca", "becado", "bursary", "financial aid"],
        ["aid", "apoyo", "subsidio"],
    ),
    "debtor": (
        ["debtor", "deudor", "deuda", "debt", "mora", "moroso"],
        ["impagado"],
    ),
    "fees_up_to_date": (
        ["tuition fees up to date", "up to date", "al dia", "paz y salvo"],
        ["tuition", "fees", "paid"],
    ),
    "part_time_job": (
        ["part time job", "part time", "trabajo", "trabaja", "empleo"],
        ["job", "employed"],
    ),
    "approved": (
        ["approved", "aprobad", "passed", "ganad"],
        ["completed"],
    ),
    "enrolled": (
        ["enrolled", "inscrit", "matriculad", "registered"],
        ["course load", "cursad"],
    ),
    "birthdate": (
        ["birthdate", "fecha nacimiento", "nacimiento", "birth", "dob", "born"],
        [],
    ),
    "period": (
        ["periodo", "period", "semestre", "anio", "year"],
        [],
    ),
    "id": (
        ["student id", "codigo", "id", "code", "dni"],
        ["estudiante"],
    ),
    "target_name": (
        ["dropout", "dropout status", "next semester dropout", "desercion", "target"],
        ["dropout risk", "estado", "status", "retiro", "abandono", "outcome", "situacion"],
    ),
}

NEGATIVE_GPA = ["admis", "previous", "anterior", "previa", "qualification", "entrance", "icfes", "saber", "by semester"]
NEGATIVE_ATT = ["by semester", "daytime", "evening", "counseling"]
NEGATIVE_TARGET = ["socioeconomic", "marital", "financial", "scholarship", "aid", "cause", "type", "duration"]
POSITIVE_TARGET_STEMS = [
    "dropout", "drop", "deser", "retir", "abandon", "withdr",
    "perdio", "perdid", "cancel", "desvincul", "exclu", "expuls",
]
TRUE_TOKENS = {"1", "1.0", "si", "s", "yes", "y", "true", "verdadero", "x", "t"}
FALSE_TOKENS = {"0", "0.0", "no", "n", "false", "falso", "f"}
ORDINAL_MAP = {
    "very low": 0.05, "muy bajo": 0.05, "low": 0.15, "bajo": 0.15, "baja": 0.15,
    "medium": 0.50, "moderate": 0.50, "medio": 0.50, "media": 0.50,
    "high": 0.85, "alto": 0.85, "alta": 0.85, "very high": 0.98, "muy alto": 0.98, "critical": 1.0,
}

SINGLE_FIELDS = [
    "attendance_rate", "engagement_score", "stress_risk", "warnings_failures",
    "age", "admission_score", "scholarship", "debtor", "fees_up_to_date", "part_time_job",
]


def strip_accents(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", str(text)) if not unicodedata.combining(c))


def tokens(text: str):
    t = strip_accents(text)
    t = re.sub(r"([a-z])([A-Z])", r"\1 \2", t)
    return re.sub(r"[^a-z0-9]+", " ", t.lower()).split()


def _match_keywords(toks, joined, keywords) -> float:
    best = 0.0
    for kw in keywords:
        if " " in kw:
            if joined == kw:
                best = max(best, 1.0)
            elif kw in joined:
                best = max(best, 0.96)
            continue
        for t in toks:
            if t == kw:
                best = max(best, 1.0)
            elif len(kw) >= 4 and t.startswith(kw):
                best = max(best, 0.95)
            elif len(kw) >= 4 and len(t) >= 4:
                ratio = SequenceMatcher(None, t, kw).ratio()
                if ratio >= 0.82:
                    best = max(best, 0.88 * ratio)
    return best


def name_score(col: str, key: str, negatives=()) -> float:
    toks = tokens(col)
    joined = " ".join(toks)
    if any(n in joined for n in negatives):
        return 0.0
    primary, secondary = SYNONYMS[key]
    p_score = _match_keywords(toks, joined, primary)
    s_score = _match_keywords(toks, joined, secondary) * 0.85 if secondary else 0.0
    return max(p_score, s_score)


def numeric_series(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s.astype(str).str.replace(",", ".", regex=False), errors="coerce")


def numeric_fraction(s: pd.Series) -> float:
    nn = s.notna().sum()
    return 0.0 if nn == 0 else float(numeric_series(s).notna().sum() / nn)


def detect_scale(values):
    v = pd.Series(values).dropna()
    if len(v) == 0:
        return None
    p99, p01 = float(v.quantile(0.99)), float(v.quantile(0.01))
    cands = [(lo, hi) for lo, hi in STANDARD_SCALES if hi >= p99 * 0.995 and lo <= p01 + 1e-9]
    if not cands:
        hi_obs = float(max(np.ceil(p99), 1.0))
        return 0.0, hi_obs, 0.75, f"rango 0-{hi_obs:g}"
    lo, hi = sorted(cands, key=lambda s: s[1])[0]
    fill = (p99 - lo) / max(hi - lo, 1e-6)
    conf = min(1.0, max(0.78, fill / 0.85))
    return float(lo), float(hi), conf, f"escala {lo:g}-{hi:g}"


def detect_letters(series: pd.Series):
    s = series.dropna().astype(str).str.strip().str.upper()
    if len(s) == 0 or s.nunique() > 15 or s.str.fullmatch(r"[A-F][+-]?").mean() < 0.8:
        return None
    base = {"A": 4.0, "B": 3.0, "C": 2.0, "D": 1.0, "E": 0.5, "F": 0.0}
    return {
        v: round(min(max(base[v[0]] + (0.3 if v.endswith("+") else -0.3 if v.endswith("-") else 0.0), 0.0), 4.0), 2)
        for v in s.unique() if v[0] in base
    }


def detect_binary(series: pd.Series):
    raw = series.dropna().astype(str).str.strip().str.lower()
    uniq = list(raw.unique())
    if len(uniq) == 0 or len(uniq) > 2:
        return None
    tv = [u for u in uniq if strip_accents(u) in TRUE_TOKENS]
    if tv:
        return tv
    fv = [u for u in uniq if strip_accents(u) in FALSE_TOKENS]
    if fv and len(uniq) == 2:
        return [u for u in uniq if u not in fv]
    return None


def detect_ordinal(series: pd.Series):
    raw = series.dropna().astype(str).str.strip().str.lower()
    if len(raw) == 0 or raw.nunique() > 8:
        return None
    matched = [u for u in raw.unique() if strip_accents(u) in ORDINAL_MAP]
    if len(matched) / max(raw.nunique(), 1) >= 0.8:
        return {u: ORDINAL_MAP[strip_accents(u)] for u in matched}
    return None


def _detect_id(df: pd.DataFrame):
    for c in df.columns:
        if name_score(c, "id") >= 0.80 and df[c].nunique() / max(len(df), 1) >= 0.90:
            return c
    return None


def _detect_target(df: pd.DataFrame, exclude: set):
    best = None
    for c in df.columns:
        if c in exclude:
            continue
        joined = " ".join(tokens(c))
        if any(neg in joined for neg in NEGATIVE_TARGET):
            continue
        n = df[c].dropna().nunique()
        ns = name_score(c, "target_name", NEGATIVE_TARGET)
        if n < 1 or n > 15 or (n > 6 and ns < 0.8):
            continue
        vals = list(df[c].dropna().astype(str).str.strip().str.lower().unique())
        pos = [v for v in vals if any(strip_accents(v).startswith(k) for k in POSITIVE_TARGET_STEMS)]
        bonus = 0.0
        if any(k in joined for k in ("dropout", "desercion", "target")):
            bonus += 0.12
        if "next" in joined or joined in ("dropout", "dropout status", "target"):
            bonus += 0.06
        if "risk" in joined:
            bonus -= 0.04
        if pos:
            score = 0.72 + 0.25 * ns + bonus
        elif ns >= 0.8 and set(vals) <= (TRUE_TOKENS | FALSE_TOKENS):
            pos = [v for v in vals if strip_accents(v) in TRUE_TOKENS]
            score = 0.78 + 0.20 * ns + bonus
        else:
            continue
        if pos and (best is None or score > best[2]):
            best = (c, pos, score)
    return best


def _detect_gpa(df: pd.DataFrame, cols: list):
    cand = []
    for c in cols:
        ns = name_score(c, "gpa", NEGATIVE_GPA)
        if ns < 0.75:
            continue
        letters = detect_letters(df[c])
        if letters:
            cand.append((c, ns, "letters", letters))
        elif numeric_fraction(df[c]) >= 0.85:
            sc = detect_scale(numeric_series(df[c]))
            if sc:
                cand.append((c, ns, (sc[0], sc[1]), None))
    if not cand:
        return None
    groups = {}
    for c, ns, key, extra in cand:
        groups.setdefault(key, []).append((c, ns, extra))
    key = max(groups, key=lambda k: (len(groups[k]), max(n for _, n, _ in groups[k])))
    members = groups[key]
    sources = [c for c, _, _ in members]
    mean_ns = float(np.mean([n for _, n, _ in members]))
    if key == "letters":
        mapping = {}
        for _, _, m in members:
            mapping.update(m)
        return {"rule": {"source": sources, "letter_map": mapping}, "cols": sources, "conf": mean_ns, "detail": "letras A-F"}
    pooled = pd.concat([numeric_series(df[c]) for c in sources])
    lo, hi, conf, det = detect_scale(pooled)
    # 0.0 en promedio se conserva como nota real, no como dato faltante
    rule = {"source": sources, "scale": {"min": lo, "max": hi}, "zero_is_missing": False}
    return {"rule": rule, "cols": sources, "conf": min(mean_ns, conf), "detail": det}


def _detect_ratio(df: pd.DataFrame, cols: list):
    num = [c for c in cols if name_score(c, "approved") >= 0.80 and numeric_fraction(df[c]) >= 0.85]
    den = [c for c in cols if name_score(c, "enrolled") >= 0.80 and numeric_fraction(df[c]) >= 0.85]
    num = [c for c in num if c not in den]
    if not num or not den:
        return None
    n = pd.concat([numeric_series(df[c]) for c in num], axis=1).sum(axis=1, min_count=1)
    d = pd.concat([numeric_series(df[c]) for c in den], axis=1).sum(axis=1, min_count=1)
    valid = d > 0
    if valid.sum() == 0:
        return None
    frac_ok = float((n[valid] <= d[valid] + 1e-9).mean())
    if frac_ok < 0.90:
        return None
    return {
        "rule": {"type": "ratio", "numerator": num, "denominator": den},
        "cols": num + den,
        "conf": min(1.0, frac_ok / 0.98),
        "detail": f"{len(num)} aprobadas / {len(den)} inscritas",
    }


def _detect_period_col(df: pd.DataFrame):
    for c in df.columns:
        if name_score(c, "period") >= 0.80 and df[c].astype(str).str.contains(r"(?:19|20)\d{2}").mean() >= 0.8:
            return c
    return None


def _score_single(df: pd.DataFrame, field: str, col: str, ref_col=None):
    from stay.standardize import birth_age

    if field == "age":
        nb = name_score(col, "birthdate")
        if nb > 0:
            ages = birth_age(df, col, ref_col)
            if ages.notna().mean() >= 0.85 and 15 <= ages.median() <= 60:
                rule = {"source": col, "birthdate": True}
                if ref_col:
                    rule["reference_column"] = ref_col
                return nb, rule, "fecha de nacimiento"

    negs = NEGATIVE_ATT if field == "attendance_rate" else ()
    ns = name_score(col, field, negs)
    if ns <= 0:
        return 0.0, None, ""
    s = df[col]

    if field == "attendance_rate":
        if numeric_fraction(s) < 0.85:
            return 0.0, None, ""
        v = numeric_series(s).dropna()
        if v.nunique() <= 2:
            return 0.0, None, ""
        p99 = float(v.quantile(0.99))
        if p99 <= 1.05:
            lo, hi, det = 0.0, 1.0, "escala 0-1"
        elif p99 <= 105.0:
            lo, hi, det = 0.0, 100.0, "escala 0-100"
        else:
            sc = detect_scale(v)
            lo, hi, det = sc[0], sc[1], sc[3]
        return ns, {"type": "percent", "source": col, "scale": {"min": lo, "max": hi}}, det

    if field in ("engagement_score", "stress_risk", "admission_score"):
        ord_map = detect_ordinal(s)
        if ord_map:
            return ns, {"type": "ordinal", "source": col, "ordinal_map": ord_map}, "escala ordinal"
        if numeric_fraction(s) >= 0.85:
            sc = detect_scale(numeric_series(s))
            if sc:
                return min(ns, sc[2]), {"type": "numeric", "source": col, "scale": {"min": sc[0], "max": sc[1]}}, sc[3]
        return 0.0, None, ""

    if field == "warnings_failures":
        if numeric_fraction(s) < 0.85:
            return 0.0, None, ""
        v = numeric_series(s).dropna()
        hi = float(max(v.quantile(0.98), 1.0))
        return ns, {"type": "count", "source": col, "scale": {"min": 0.0, "max": hi}}, f"conteo 0-{hi:g}"

    if field == "age":
        if numeric_fraction(s) < 0.85:
            return 0.0, None, ""
        v = numeric_series(s).dropna()
        ok = len(v) > 0 and 15 <= v.median() <= 60 and v.quantile(0.99) <= 90
        return (ns if ok else 0.0), {"source": col}, "años"

    tv = detect_binary(s)
    if not tv:
        return 0.0, None, ""
    return ns, {"type": "binary", "source": col, "true_values": tv}, f"sí = {tv}"


def auto_config(df: pd.DataFrame, with_target: bool = True):
    entries = []
    config = {"id_column": None, "fields": {}, "usable": True, "unusable_reason": None}
    idc = _detect_id(df)
    config["id_column"] = idc
    claimed = {idc} if idc else set()

    tgt = _detect_target(df, claimed) if with_target else None
    if tgt:
        config["target"] = {"column": tgt[0], "positive_values": tgt[1]}
        claimed.add(tgt[0])

    # Se excluyen columnas cuyo nombre mencione "dropout" para evitar fugas
    cols = [c for c in df.columns if c not in claimed and "dropout" not in " ".join(tokens(c))]
    ref_col = _detect_period_col(df)

    g = _detect_gpa(df, cols)
    gpa_ok = g is not None and g["conf"] >= MIN_CONFIDENCE
    if gpa_ok:
        config["fields"]["gpa"] = g["rule"]
        entries.append(("gpa", g["cols"], round(float(g["conf"]), 3), g["detail"]))
        cols = [c for c in cols if c not in g["cols"]]
    else:
        entries.append(("gpa", [], 0.0, "no detectado"))

    r = _detect_ratio(df, cols)
    if r and r["conf"] >= MIN_CONFIDENCE:
        config["fields"]["approval_rate"] = r["rule"]
        entries.append(("approval_rate", r["cols"], round(float(r["conf"]), 3), r["detail"]))
        cols = [c for c in cols if c not in r["cols"]]
    else:
        entries.append(("approval_rate", [], 0.0, "no detectado"))

    scores = np.zeros((len(SINGLE_FIELDS), len(cols)))
    info = {}
    for i, f in enumerate(SINGLE_FIELDS):
        for j, c in enumerate(cols):
            sc, rule, det = _score_single(df, f, c, ref_col)
            scores[i, j] = sc
            info[(i, j)] = (rule, det)

    assigned = {}
    if len(cols) > 0:
        ri, ci = linear_sum_assignment(scores, maximize=True)
        assigned = {SINGLE_FIELDS[i]: (j, scores[i, j]) for i, j in zip(ri, ci)}

    for i, f in enumerate(SINGLE_FIELDS):
        if f in assigned and assigned[f][1] >= MIN_CONFIDENCE:
            j, sc = assigned[f]
            rule, det = info[(i, j)]
            config["fields"][f] = rule
            entries.append((f, [cols[j]], round(float(sc), 3), det))
        else:
            entries.append((f, [], 0.0, "no detectado"))

    if not gpa_ok:
        config["usable"] = False
        config["unusable_reason"] = "No se encontró ninguna columna de promedio o notas."
    elif tgt:
        pos_share = float(df[tgt[0]].astype(str).str.strip().str.lower().isin(tgt[1]).mean())
        if pos_share >= 0.995 or pos_share <= 0.005:
            config["usable"] = False
            config["unusable_reason"] = f"Solo aparece una clase en la etiqueta ({pos_share:.1%} positivos)."

    config["entries"] = entries
    return config, entries


def reference_stats(X: pd.DataFrame) -> dict:
    ref = {"fields": {}, "availability": {}}
    for f in FIELD_NAMES:
        vals = X[f].dropna()
        ref["availability"][f] = float(X[f].notna().mean())
        ref["fields"][f] = (
            {"mean": float(vals.mean()), "std": float(vals.std() or 1e-3), "median": float(vals.median())}
            if len(vals) > 1 else None
        )
    return ref


def check_drift(X: pd.DataFrame, ref: dict) -> dict:
    """Compara las medias de la universidad nueva contra el entrenamiento (en desviaciones estándar)."""
    items, worst = [], 0.0
    for f in FIELD_NAMES:
        a_ref = ref["availability"].get(f, 0.0)
        avail = float(X[f].notna().mean())
        if a_ref >= 0.45 and avail < 0.50:
            items.append({
                "field": f, "status": "AUSENTE", "d": None,
                "detail": "Presente en entrenamiento, pero ausente en este archivo.",
            })
            continue
        if avail < 0.50 or ref["fields"].get(f) is None:
            continue
        vals = X[f].dropna()
        d = abs(float(vals.mean()) - ref["fields"][f]["mean"]) / max(ref["fields"][f]["std"], 1e-3)
        worst = max(worst, d)
        lvl = "SIMILAR" if d < 0.5 else ("MODERADO" if d < 1.0 else "ALTO")
        items.append({
            "field": f, "status": lvl, "d": round(float(d), 2),
            "detail": f"Diferencia de medias d = {d:.2f} DE.",
        })
    verdict = (
        "Distribución similar al entrenamiento" if worst < 0.5 else
        "Diferencia moderada frente al entrenamiento" if worst < 1.0 else
        "Distribución muy distinta (conviene calibrar localmente)"
    )
    return {"verdict": verdict, "max_d": round(float(worst), 2), "items": items}
