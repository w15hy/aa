"""Evalúa un archivo CSV o Excel de estudiantes usando el modelo entrenado de STAY.

Uso:
    python predict_stay.py pruebas/unal/unal_ingenieria_cohortes_2012_2016.csv --evaluar
    python predict_stay.py pruebas/sin_etiqueta/college_student_management.csv --out outputs/riesgo.csv
"""

import argparse
import os
import warnings

warnings.filterwarnings("ignore")

import joblib

from stay.engine import run_cold_inference
from stay.ingestion import read_table

try:
    from rich import box
    from rich.console import Console
    from rich.table import Table
    HAS_RICH = True
    console = Console()
except ImportError:
    HAS_RICH = False


def main():
    ap = argparse.ArgumentParser(description="Predice riesgo de deserción en un CSV o Excel.")
    ap.add_argument("csv", help="Ruta al archivo de estudiantes")
    ap.add_argument("--model", default="models/stay_modelo.joblib", help="Ruta al modelo entrenado")
    ap.add_argument("--out", default="outputs/riesgo_estudiantes.csv", help="Archivo CSV de salida")
    ap.add_argument("--evaluar", action="store_true", help="Compara contra la columna real si existe")
    args = ap.parse_args()

    if not os.path.exists(args.model):
        raise SystemExit(f"No se encontró {args.model}. Ejecuta primero: python train_stay.py --all --loo")

    bundle = joblib.load(args.model)
    raw, collapse_info = read_table(args.csv, auto_collapse=True)
    res = run_cold_inference(
        df_raw=raw,
        bundle=bundle,
        source_name=os.path.basename(args.csv),
        collapse_info=collapse_info,
        with_target=args.evaluar,
        max_sample=100,
        build_full_df=True,
    )

    out_df = res["full_df"]
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    out_df.to_csv(args.out, index=False, encoding="utf-8-sig")

    tiers_map = {t["tier"]: t for t in res["tier_ladder"]}
    print(f"Archivo: {args.csv} ({res['rows']:,} estudiantes)")
    if collapse_info:
        print(f"Consolidado: {collapse_info['raw_rows']:,} filas -> {collapse_info['unique_students']:,} estudiantes")
    print(f"Drift: {res['drift']['verdict']} (max d = {res['drift']['max_d']})")
    print(
        f"Niveles -> Crítico: {tiers_map['CRÍTICO']['count']:,} | Alto: {tiers_map['ALTO']['count']:,} | "
        f"Medio: {tiers_map['MEDIO']['count']:,} | Bajo: {tiers_map['BAJO']['count']:,}"
    )

    if res["has_ground_truth"]:
        m = res["metrics"]
        cm = res["confusion_matrix"]
        if HAS_RICH:
            tl = Table(title="Distribución por nivel de riesgo", box=box.SIMPLE_HEAD)
            tl.add_column("Nivel")
            tl.add_column("Estudiantes", justify="right")
            tl.add_column("% Campus", justify="right")
            tl.add_column("Prob. media", justify="right")
            tl.add_column("Predichos", justify="right")
            tl.add_column("Reales", justify="right")
            tl.add_column("Detectados (VP)", justify="right")
            tl.add_column("% detectados", justify="right")
            tl.add_column("Tasa real", justify="right")
            tot_est = sum(r["count"] for r in res["tier_ladder"])
            tot_pred = sum(r["predicted_dropouts"] for r in res["tier_ladder"])
            tot_real = sum(r["actual_dropouts"] for r in res["tier_ladder"])
            tot_det = sum(r["detected_dropouts"] for r in res["tier_ladder"])
            for row in res["tier_ladder"]:
                tl.add_row(
                    row["tier"], f"{row['count']:,}", f"{row['pct']:.1%}",
                    f"{row['mean_prob']:.1%}", f"{row['predicted_dropouts']:,}",
                    f"{row['actual_dropouts']:,}", f"{row['detected_dropouts']:,}",
                    f"{row['detected_pct_of_all']:.1%}", f"{row['real_dropout_rate']:.1%}",
                )
            tl.add_row(
                "TOTAL", f"{tot_est:,}", "100.0%", "-",
                f"{tot_pred:,} ({tot_pred/max(tot_est,1):.1%})",
                f"{tot_real:,} ({tot_real/max(tot_est,1):.1%})",
                f"{tot_det:,}", f"{tot_det/max(tot_real,1):.1%}",
                f"{tot_real/max(tot_est,1):.1%}", style="bold",
            )
            console.print(tl)

        print(
            f"Evaluación -> ROC-AUC: {m['roc_auc']:.4f} | PR-AUC: {m['pr_auc']:.4f} | "
            f"Recall: {m['recall']:.1%} | Precisión: {m['precision']:.1%} | "
            f"F1: {m['f1']:.3f} | Prec@10%: {m['precision_at_10']:.1%} (Lift {m['lift_at_10']:.2f}x)"
        )
        print(f"Matriz -> VP={cm['vp']} | FN={cm['fn']} | FP={cm['fp']} | VN={cm['vn']}")

    print(f"Guardado en: {args.out}")


if __name__ == "__main__":
    main()
