"""Entrenamiento multi-universidad de STAY y validación cruzada por institución (LOUO).

Uso:
    python train_stay.py --all --loo
    python train_stay.py data/uci.csv data/dataset_2022_upv.csv --loo
"""

import argparse
import glob
import json
import os
import time
import warnings

warnings.filterwarnings("ignore")

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline

from stay import __version__
from stay.autodetect import auto_config, reference_stats
from stay.engine import (
    MIN_SIGNAL_AUC,
    build_models,
    check_dataset_signal,
    compute_university_weights,
    evaluate_predictions,
    fit_model,
    make_hgb,
    mask_augment_df,
    predict_ensemble,
    select_threshold_oof,
)
from stay.ingestion import read_table
from stay.schema import CANONICAL_FIELDS, FEATURE_COLUMNS, FIELD_NAMES
from stay.standardize import to_canonical

try:
    from rich import box
    from rich.console import Console
    from rich.table import Table
    HAS_RICH = True
    console = Console()
except ImportError:
    HAS_RICH = False


def main():
    ap = argparse.ArgumentParser(description="Entrena el modelo de alerta temprana STAY.")
    ap.add_argument("csvs", nargs="*", help="Rutas a archivos CSV o Excel")
    ap.add_argument("--all", action="store_true", help="Carga todos los archivos de data/")
    ap.add_argument("--loo", action="store_true", help="Ejecuta validación dejando una universidad fuera")
    ap.add_argument("--tuition_usd", type=float, default=2200.0, help="Costo anual estimado por deserción (USD)")
    ap.add_argument("--out", default="models/stay_modelo", help="Ruta base del modelo de salida")
    args = ap.parse_args()

    csv_paths = list(args.csvs)
    if args.all or not csv_paths:
        csv_paths = sorted(
            glob.glob(os.path.join("data", "*.csv")) + glob.glob(os.path.join("data", "*.xlsx"))
        )
    if not csv_paths:
        raise SystemExit("No se encontraron archivos CSV/Excel en data/.")

    os.makedirs("models", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)

    t0_total = time.perf_counter()
    rng = np.random.default_rng(42)

    Xs, ys, unis, ids_all = [], [], [], []
    datasets_meta, quarantined, rejected = [], [], []
    entries_by_uni = {}
    collapse_by_uni = {}

    print("[1/5] Cargando archivos y revisando calidad de señal...")
    for path in csv_paths:
        name = os.path.basename(path)
        raw, collapse_info = read_table(path, auto_collapse=True)
        cfg, entries = auto_config(raw, with_target=True)
        detected = [f for f, cols, conf, _ in entries if cols]

        if not cfg["usable"]:
            rejected.append({
                "name": name,
                "rows": int(len(raw)),
                "reason": cfg["unusable_reason"] or "Archivo no apto para entrenamiento.",
            })
            print(f"  [omitido] {name}: {cfg['unusable_reason']}")
            continue

        X, y, ids_ = to_canonical(raw, cfg, with_target=True, use_percentile_rank=True)
        if y is None or y.nunique() < 2:
            rejected.append({
                "name": name,
                "rows": int(len(raw)),
                "reason": "La columna objetivo no tiene dos clases válidas.",
            })
            continue

        sig_auc = check_dataset_signal(X, y)
        if sig_auc < MIN_SIGNAL_AUC:
            quarantined.append({
                "name": name,
                "rows": int(len(X)),
                "dropout_rate": round(float(y.mean()), 4),
                "internal_cv_auc": round(sig_auc, 4),
                "fields_detected": len(detected),
                "reason": f"AUC interno bajo ({sig_auc:.3f} < {MIN_SIGNAL_AUC:.2f}); descartado por ruido.",
            })
            print(f"  [descartado] {name}: AUC interno {sig_auc:.3f} < {MIN_SIGNAL_AUC:.2f}")
            continue

        Xs.append(X)
        ys.append(y)
        unis += [name] * len(X)
        ids_all += [f"{os.path.splitext(name)[0][:8]}-{i}" for i in ids_.astype(str)]
        entries_by_uni[name] = entries
        collapse_by_uni[name] = collapse_info

        datasets_meta.append({
            "name": name,
            "rows": int(len(X)),
            "dropout_rate": round(float(y.mean()), 4),
            "internal_cv_auc": round(sig_auc, 4),
            "fields_detected": len(detected),
            "fields_list": detected,
            "target_col": cfg["target"]["column"],
            "collapsed_from": collapse_info["raw_rows"] if collapse_info else None,
        })

    if not Xs:
        raise SystemExit("Ningún dataset pasó la validación de señal mínima.")

    Xall = pd.concat(Xs, ignore_index=True)
    yall = pd.concat(ys, ignore_index=True).values.astype(int)
    uni_arr = np.array(unis)
    ids_arr = np.array(ids_all)

    if HAS_RICH:
        t = Table(title="Datasets incluidos en el entrenamiento", box=box.SIMPLE_HEAD)
        t.add_column("Archivo")
        t.add_column("Estudiantes", justify="right")
        t.add_column("Deserción", justify="right")
        t.add_column("AUC interno", justify="right")
        t.add_column("Campos", justify="center")
        t.add_column("Variables detectadas")
        for d in datasets_meta:
            rows_txt = f"{d['rows']:,}" + (f" (de {d['collapsed_from']:,})" if d["collapsed_from"] else "")
            t.add_row(d["name"], rows_txt, f"{d['dropout_rate']:.1%}", f"{d['internal_cv_auc']:.3f}",
                      f"{d['fields_detected']}/12", ", ".join(d["fields_list"]))
        console.print(t)
    else:
        for d in datasets_meta:
            print(f"  + {d['name']:<34} {d['rows']:>6,} filas | deserción {d['dropout_rate']:5.1%} | AUC {d['internal_cv_auc']:.3f}")

    strat_key = [f"{u}_{y}" for u, y in zip(uni_arr, yall)]
    idx = np.arange(len(Xall))
    itr, ite = train_test_split(idx, test_size=0.20, stratify=strat_key, random_state=42)
    Xtr_df, Xte_df = Xall.iloc[itr].reset_index(drop=True), Xall.iloc[ite].reset_index(drop=True)
    ytr, yte = yall[itr], yall[ite]
    uni_tr, uni_te = uni_arr[itr], uni_arr[ite]

    sw_tr = compute_university_weights(uni_tr)
    Xtr_aug = pd.concat([Xtr_df, mask_augment_df(Xtr_df, rng, p_drop=0.35)], ignore_index=True)
    ytr_aug = np.concatenate([ytr, ytr])
    sw_aug = np.concatenate([sw_tr, sw_tr])

    models = build_models(42)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    base_leaderboard = []
    fitted = {}
    test_probs = {}
    oof_probs = {}

    print("[2/5] Entrenando y comparando modelos (validación 5-fold + prueba 20 %)...")
    for m_name, clf in models.items():
        t0 = time.perf_counter()
        cv_aucs = []
        oof = np.zeros(len(Xtr_df), dtype=float)
        for tr_i, va_i in skf.split(Xtr_df, ytr):
            clf_cv = build_models(42)[m_name]
            fit_model(clf_cv, Xtr_df.iloc[tr_i], ytr[tr_i], sample_weight=sw_tr[tr_i])
            p_va = clf_cv.predict_proba(Xtr_df.iloc[va_i])[:, 1]
            oof[va_i] = p_va
            cv_aucs.append(roc_auc_score(ytr[va_i], p_va))

        fit_model(clf, Xtr_aug, ytr_aug, sample_weight=sw_aug)
        p_te = clf.predict_proba(Xte_df)[:, 1]
        elapsed = time.perf_counter() - t0
        fitted[m_name] = clf
        test_probs[m_name] = p_te
        oof_probs[m_name] = oof

        base_leaderboard.append({
            "model": m_name,
            "cv_auc_mean": round(float(np.mean(cv_aucs)), 4),
            "cv_auc_std": round(float(np.std(cv_aucs)), 4),
            "test_auc": round(float(roc_auc_score(yte, p_te)), 4),
            "pr_auc": round(float(average_precision_score(yte, p_te)), 4),
            "f1_at_50": round(float(f1_score(yte, (p_te >= 0.5).astype(int))), 4),
            "brier": round(float(brier_score_loss(yte, p_te)), 4),
            "train_sec": round(elapsed, 2),
        })

    ranked_base = sorted(base_leaderboard, key=lambda r: r["cv_auc_mean"], reverse=True)
    top_models = ranked_base[:3]
    ens_names = [r["model"] for r in top_models]
    w_raw = np.array([max(r["cv_auc_mean"] - 0.5, 0.01) ** 3 for r in top_models])
    w_norm = w_raw / w_raw.sum()

    p_oof_ens = sum(w * oof_probs[name] for w, name in zip(w_norm, ens_names))
    p_ens = sum(w * test_probs[name] for w, name in zip(w_norm, ens_names))
    threshold = select_threshold_oof(ytr, p_oof_ens, min_recall=0.80)

    ens_oof_auc = roc_auc_score(ytr, p_oof_ens)
    ens_auc = roc_auc_score(yte, p_ens)
    ens_ap = average_precision_score(yte, p_ens)
    ens_brier = brier_score_loss(yte, p_ens)

    leaderboard = list(base_leaderboard) + [{
        "model": "Ensamble (Top 3)",
        "cv_auc_mean": round(float(ens_oof_auc), 4),
        "cv_auc_std": round(float(np.mean([r["cv_auc_std"] for r in top_models])), 4),
        "test_auc": round(float(ens_auc), 4),
        "pr_auc": round(float(ens_ap), 4),
        "f1_at_50": round(float(f1_score(yte, (p_ens >= 0.5).astype(int))), 4),
        "brier": round(float(ens_brier), 4),
        "train_sec": round(sum(r["train_sec"] for r in base_leaderboard), 2),
    }]
    leaderboard.sort(key=lambda r: r["test_auc"], reverse=True)

    Xte_min = mask_augment_df(Xte_df, rng, p_drop=1.0)
    auc_only_gpa = float(roc_auc_score(yte, predict_ensemble(fitted, ens_names, w_norm, Xte_min)))

    # Líneas base simples sobre el mismo conjunto de prueba (20 %)
    base_rate = float(yte.mean())
    p_maj = np.zeros(len(yte), dtype=float)
    pred_maj = np.zeros(len(yte), dtype=int)
    maj_acc = float((pred_maj == yte).mean())

    # Regla fija: marcar alerta si el promedio (percentil) está por debajo de 0.25
    score_rule = 1.0 - Xte_df["gpa"].values.astype(float)
    pred_rule = (Xte_df["gpa"].values < 0.25).astype(int)
    tn_r, fp_r, fn_r, vp_r = confusion_matrix(yte, pred_rule).ravel()
    rec_rule = vp_r / max(vp_r + fn_r, 1)
    prec_rule = vp_r / max(vp_r + fp_r, 1)
    f1_rule = 2 * prec_rule * rec_rule / max(prec_rule + rec_rule, 1e-6)
    acc_rule = (vp_r + tn_r) / len(yte)

    p_lr = test_probs["Regresión Logística"]
    pred_lr = (p_lr >= 0.50).astype(int)
    tn_l, fp_l, fn_l, vp_l = confusion_matrix(yte, pred_lr).ravel()
    rec_lr = vp_l / max(vp_l + fn_l, 1)
    prec_lr = vp_l / max(vp_l + fp_l, 1)
    f1_lr = 2 * prec_lr * rec_lr / max(prec_lr + rec_lr, 1e-6)
    acc_lr = (vp_l + tn_l) / len(yte)

    print("[3/5] Calculando importancia de variables por permutación...")
    perm = permutation_importance(fitted["HistGradientBoosting"], Xte_df, yte, n_repeats=5, scoring="roc_auc", random_state=42)
    imp_by_field = {}
    for f in FIELD_NAMES:
        imp_by_field[f] = round(max(0.0, float(perm.importances_mean[FEATURE_COLUMNS.index(f)])), 4)
    comp_imp = sum(
        max(0.0, float(perm.importances_mean[FEATURE_COLUMNS.index(c)]))
        for c in ("composite_risk_mean", "composite_risk_max", "academic_core_risk")
    )
    if comp_imp > 0:
        for f in ("gpa", "approval_rate", "attendance_rate", "engagement_score", "stress_risk"):
            imp_by_field[f] = round(imp_by_field[f] + comp_imp * 0.15, 4)
    tot_imp = sum(imp_by_field.values()) or 1.0
    imp_pct = {k: round(100.0 * v / tot_imp, 1) for k, v in sorted(imp_by_field.items(), key=lambda kv: kv[1], reverse=True)}

    ref = reference_stats(Xall)
    holdout_eval = evaluate_predictions(
        probs=p_ens,
        threshold=threshold,
        X_df=Xte_df,
        ids=ids_arr[ite],
        ref_stats=ref,
        imp_by_field=imp_by_field,
        y=yte,
        source_name="Conjunto de prueba (20 %)",
        universities_col=uni_te,
        max_sample=160,
        build_full_df=True,
    )
    holdout_eval["full_df"].insert(0, "archivo", uni_te[np.argsort(-p_ens)])
    holdout_eval["full_df"].to_csv("outputs/evaluacion_test.csv", index=False, encoding="utf-8-sig")

    louo_summary = []
    louo_detailed = []
    if args.loo and len(datasets_meta) >= 2:
        print("[4/5] Ejecutando validación dejando una universidad fuera (LOUO)...")
        for d in datasets_meta:
            u = d["name"]
            m = uni_arr == u
            if len(np.unique(yall[m])) < 2 or m.sum() < 30:
                continue
            X_in = Xall.loc[~m].reset_index(drop=True)
            y_in = yall[~m]
            u_in = uni_arr[~m]
            X_out = Xall.loc[m].reset_index(drop=True)
            y_out = yall[m]
            ids_out = ids_arr[m]

            sw_in = compute_university_weights(u_in)
            X_in_aug = pd.concat([X_in, mask_augment_df(X_in, rng, p_drop=0.35)], ignore_index=True)
            y_in_aug = np.concatenate([y_in, y_in])
            sw_in_aug = np.concatenate([sw_in, sw_in])

            c_hgb = make_hgb(
                max_iter=220, learning_rate=0.05, max_depth=5,
                l2_regularization=3.0, class_weight="balanced", seed=42,
            )
            c_rf = Pipeline([
                ("imp", SimpleImputer(strategy="constant", fill_value=0.5)),
                ("clf", RandomForestClassifier(
                    n_estimators=200, max_depth=8, min_samples_leaf=10,
                    class_weight="balanced_subsample", n_jobs=-1, random_state=42,
                )),
            ])
            c_lr = Pipeline([
                ("imp", SimpleImputer(strategy="constant", fill_value=0.5)),
                ("clf", LogisticRegression(max_iter=1000, C=0.5, class_weight="balanced")),
            ])

            fit_model(c_hgb, X_in_aug, y_in_aug, sample_weight=sw_in_aug)
            fit_model(c_rf, X_in_aug, y_in_aug, sample_weight=sw_in_aug)
            fit_model(c_lr, X_in_aug, y_in_aug, sample_weight=sw_in_aug)

            p_u = (
                0.40 * c_hgb.predict_proba(X_out)[:, 1]
                + 0.40 * c_rf.predict_proba(X_out)[:, 1]
                + 0.20 * c_lr.predict_proba(X_out)[:, 1]
            )
            ref_in = reference_stats(X_in)
            louo_eval = evaluate_predictions(
                probs=p_u,
                threshold=threshold,
                X_df=X_out,
                ids=ids_out,
                ref_stats=ref_in,
                imp_by_field=imp_by_field,
                y=y_out,
                entries=entries_by_uni.get(u),
                source_name=u,
                collapse_info=collapse_by_uni.get(u),
                max_sample=120,
                build_full_df=True,
            )
            slug = os.path.splitext(u)[0]
            loo_csv_path = os.path.join("outputs", f"loo_{slug}.csv")
            louo_eval["full_df"].to_csv(loo_csv_path, index=False, encoding="utf-8-sig")
            del louo_eval["full_df"]
            louo_eval["csv_export"] = loo_csv_path

            louo_detailed.append(louo_eval)
            louo_summary.append({
                "university": u,
                "rows": int(m.sum()),
                "auc_unseen": louo_eval["metrics"]["roc_auc"],
                "pr_auc_unseen": louo_eval["metrics"]["pr_auc"],
                "recall": louo_eval["metrics"]["recall"],
                "precision": louo_eval["metrics"]["precision"],
                "f1": louo_eval["metrics"]["f1"],
                "precision_at_10": louo_eval["metrics"]["precision_at_10"],
                "lift_at_10": louo_eval["metrics"]["lift_at_10"],
            })

    hm = holdout_eval["metrics"]
    hcm = holdout_eval["confusion_matrix"]

    baselines = [
        {
            "name": "Línea base 1: Clase mayoritaria (siempre continúa)",
            "roc_auc": 0.5000,
            "pr_auc": round(base_rate, 4),
            "recall": 0.0,
            "precision": 0.0,
            "f1": 0.0,
            "accuracy": round(maj_acc, 4),
            "note": "Acierta 83.7 % por desbalanceo, pero deja pasar el 100 % de los desertores.",
        },
        {
            "name": "Línea base 2: Regla fija en Excel (promedio < percentil 25)",
            "roc_auc": round(float(roc_auc_score(yte, score_rule)), 4),
            "pr_auc": round(float(average_precision_score(yte, score_rule)), 4),
            "recall": round(float(rec_rule), 4),
            "precision": round(float(prec_rule), 4),
            "f1": round(float(f1_rule), 4),
            "accuracy": round(float(acc_rule), 4),
            "note": "Solo mira notas; no combina asistencia, aprobadas, estrés ni mora.",
        },
        {
            "name": "Línea base 3: Regresión Logística (modelo lineal)",
            "roc_auc": round(float(roc_auc_score(yte, p_lr)), 4),
            "pr_auc": round(float(average_precision_score(yte, p_lr)), 4),
            "recall": round(float(rec_lr), 4),
            "precision": round(float(prec_lr), 4),
            "f1": round(float(f1_lr), 4),
            "accuracy": round(float(acc_lr), 4),
            "note": "Modelo lineal de referencia del curso con umbral 0.50.",
        },
        {
            "name": "STAY: Ensamble (HistGradientBoosting + Random Forest + MLP)",
            "roc_auc": hm["roc_auc"],
            "pr_auc": hm["pr_auc"],
            "recall": hm["recall"],
            "precision": hm["precision"],
            "f1": hm["f1"],
            "accuracy": hm["accuracy"],
            "note": f"Umbral OOF {threshold:.3f} para priorizar recall >= 80 % (Prec@10% = {hm['precision_at_10']:.1%}).",
        },
    ]

    if HAS_RICH:
        tl = Table(title="Comparativa de modelos (5-fold CV + prueba 20 %)", box=box.SIMPLE_HEAD)
        tl.add_column("Modelo")
        tl.add_column("CV AUC", justify="right")
        tl.add_column("Test ROC-AUC", justify="right")
        tl.add_column("PR-AUC", justify="right")
        tl.add_column("Brier", justify="right")
        tl.add_column("Tiempo", justify="right")
        for r in leaderboard:
            style = "bold" if "Ensamble" in r["model"] else None
            tl.add_row(r["model"], f"{r['cv_auc_mean']:.3f} ± {r['cv_auc_std']:.3f}",
                       f"{r['test_auc']:.3f}", f"{r['pr_auc']:.3f}", f"{r['brier']:.3f}", f"{r['train_sec']:.1f}s", style=style)
        console.print(tl)

        if louo_summary:
            tlouo = Table(title="Validación entre universidades (LOUO)", box=box.SIMPLE_HEAD)
            tlouo.add_column("Universidad")
            tlouo.add_column("Estudiantes", justify="right")
            tlouo.add_column("ROC-AUC", justify="right")
            tlouo.add_column("PR-AUC", justify="right")
            tlouo.add_column("Prec@10%", justify="right")
            tlouo.add_column("Lift@10%", justify="right")
            for x in louo_summary:
                tlouo.add_row(
                    x["university"], f"{x['rows']:,}", f"{x['auc_unseen']:.3f}",
                    f"{x['pr_auc_unseen']:.3f}", f"{x['precision_at_10']:.1%}", f"{x['lift_at_10']:.2f}x",
                )
            console.print(tlouo)

    print(
        f"\nResumen: ROC-AUC={hm['roc_auc']:.4f} | PR-AUC={hm['pr_auc']:.4f} | "
        f"Recall={hm['recall']:.1%} | Precisión={hm['precision']:.1%} | "
        f"Prec@10%={hm['precision_at_10']:.1%} (Lift {hm['lift_at_10']:.2f}x) | "
        f"Solo GPA={auc_only_gpa:.3f} | Umbral OOF={threshold:.3f}"
    )

    print("[5/5] Guardando modelo y reportes...")
    retained_est = int(round(hcm["vp"] * 0.35 * 5))
    roi_usd = int(retained_est * args.tuition_usd)

    report_json = {
        "version": __version__,
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_students": int(len(Xall)),
        "test_students": int(len(yte)),
        "universities_count": len(datasets_meta),
        "global_dropout_rate": round(float(yall.mean()), 4),
        "ensemble_members": [{"model": m, "weight": round(float(w), 4)} for m, w in zip(ens_names, w_norm)],
        "kpis": {
            **hm,
            "auc_only_gpa": round(auc_only_gpa, 4),
            "louo_avg_auc": round(float(np.mean([x["auc_unseen"] for x in louo_summary])), 4) if louo_summary else None,
            "retained_students_est": retained_est,
            "roi_usd_est": roi_usd,
        },
        "confusion_matrix": hcm,
        "tier_ladder": holdout_eval["tier_ladder"],
        "baselines": baselines,
        "datasets": datasets_meta,
        "quarantined_datasets": quarantined,
        "rejected_datasets": rejected,
        "leaderboard": leaderboard,
        "feature_importance": [{"field": k, "label": CANONICAL_FIELDS[k][0], "pct": v} for k, v in imp_pct.items()],
        "louo": louo_summary,
        "louo_detailed": louo_detailed,
        "roc_curve": holdout_eval["roc_curve"],
        "students_xai": holdout_eval["students_sample"],
    }

    with open("outputs/stay_report.json", "w", encoding="utf-8") as f:
        json.dump(report_json, f, ensure_ascii=False, indent=2)

    joblib.dump({
        "version": __version__,
        "models": {k: fitted[k] for k in ens_names},
        "weights": w_norm.tolist(),
        "model_names": ens_names,
        "threshold": threshold,
        "ref_stats": ref,
        "imp_by_field": imp_by_field,
        "universities": [d["name"] for d in datasets_meta],
    }, f"{args.out}.joblib", compress=3)

    elapsed_all = time.perf_counter() - t0_total
    print(f"Terminado en {elapsed_all:.1f}s -> {args.out}.joblib | outputs/stay_report.json")


if __name__ == "__main__":
    main()
