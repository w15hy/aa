"""Servidor local para la interfaz web de STAY.

Uso:
    python web_dashboard.py
"""

import http.server
import json
import mimetypes
import os
import socketserver
import threading
import urllib.parse
import webbrowser

import joblib
import numpy as np
import pandas as pd

from stay.engine import compute_risk_tiers, explain_student, predict_ensemble, run_cold_inference
from stay.ingestion import read_table_bytes
from stay.schema import FIELD_NAMES
from stay.standardize import add_composite_features

PORT = 8050
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
WEB_DIR = os.path.join(BASE_DIR, "web")
MODEL_PATH = os.path.join(BASE_DIR, "models", "stay_modelo.joblib")
REPORT_PATH = os.path.join(BASE_DIR, "outputs", "stay_report.json")

MODEL_BUNDLE = None
LAST_CSV_EXPORT = {"filename": "predicciones_stay.csv", "content": None}

if os.path.exists(MODEL_PATH):
    try:
        MODEL_BUNDLE = joblib.load(MODEL_PATH)
    except Exception:
        MODEL_BUNDLE = None


class ThreadingHTTPServer(socketserver.ThreadingMixIn, socketserver.TCPServer):
    allow_reuse_address = True
    daemon_threads = True


class StayHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

    def _send(self, code, ctype, body, extra_headers=None):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body.encode("utf-8") if isinstance(body, str) else body)

    def _serve_static(self, rel_path: str):
        safe = os.path.normpath(rel_path).lstrip("\\/")
        full = os.path.abspath(os.path.join(WEB_DIR, safe))
        if not full.startswith(os.path.abspath(WEB_DIR)) or not os.path.isfile(full):
            self._send(404, "text/plain; charset=utf-8", "Archivo no encontrado")
            return
        ctype, _ = mimetypes.guess_type(full)
        if not ctype:
            ctype = "application/octet-stream"
        if ctype.startswith(("text/", "application/javascript")):
            ctype = f"{ctype}; charset=utf-8"
        with open(full, "rb") as fh:
            self._send(200, ctype, fh.read())

    def do_GET(self):
        path = urllib.parse.urlparse(self.path).path
        if path in ("/", "/index.html"):
            self._serve_static("index.html")
        elif path in ("/styles.css", "/app.js"):
            self._serve_static(path.lstrip("/"))
        elif path == "/api/report":
            if os.path.exists(REPORT_PATH):
                with open(REPORT_PATH, "r", encoding="utf-8") as fh:
                    self._send(200, "application/json; charset=utf-8", fh.read())
            else:
                self._send(404, "application/json; charset=utf-8", json.dumps({
                    "error": "No se encontró outputs/stay_report.json. Ejecuta primero: python train_stay.py --all --loo"
                }))
        elif path == "/api/download_last_csv":
            if LAST_CSV_EXPORT["content"] is not None:
                self._send(
                    200,
                    "text/csv; charset=utf-8",
                    LAST_CSV_EXPORT["content"],
                    {"Content-Disposition": f'attachment; filename="{LAST_CSV_EXPORT["filename"]}"'},
                )
            else:
                self._send(404, "text/plain; charset=utf-8", "Todavía no hay resultados para descargar.")
        else:
            self._send(404, "text/plain; charset=utf-8", "Ruta no encontrada")

    def do_POST(self):
        global MODEL_BUNDLE
        if MODEL_BUNDLE is None and os.path.exists(MODEL_PATH):
            MODEL_BUNDLE = joblib.load(MODEL_PATH)

        if MODEL_BUNDLE is None:
            self._send(400, "application/json; charset=utf-8", json.dumps({
                "error": "El modelo no está cargado. Ejecuta primero: python train_stay.py --all --loo"
            }))
            return

        ln = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(ln)
        path = urllib.parse.urlparse(self.path).path

        if path == "/api/simulate":
            try:
                payload = json.loads(body.decode("utf-8"))
                row = {f: np.nan for f in FIELD_NAMES}
                for k, v in payload.items():
                    if k in row and v is not None:
                        row[k] = float(v)
                X_df = add_composite_features(pd.DataFrame([row]))
                prob = float(predict_ensemble(
                    MODEL_BUNDLE["models"], MODEL_BUNDLE["model_names"], MODEL_BUNDLE["weights"], X_df
                )[0])
                thr = float(MODEL_BUNDLE["threshold"])
                risk = str(compute_risk_tiers(np.array([prob]), thr)[0])
                reasons = explain_student(X_df.values[0], MODEL_BUNDLE["ref_stats"], MODEL_BUNDLE["imp_by_field"])
                self._send(200, "application/json; charset=utf-8", json.dumps({
                    "prob": round(prob, 4),
                    "risk": risk,
                    "reasons": reasons,
                }, ensure_ascii=False))
            except Exception as exc:
                self._send(400, "application/json; charset=utf-8", json.dumps({"error": str(exc)}, ensure_ascii=False))

        elif path == "/api/predict_csv":
            try:
                raw_name = urllib.parse.unquote(self.headers.get("X-Filename", "archivo.csv"))
                filename = os.path.basename(raw_name) or "archivo.csv"
                df_raw, collapse_info = read_table_bytes(body, filename, auto_collapse=True)
                res = run_cold_inference(
                    df_raw=df_raw,
                    bundle=MODEL_BUNDLE,
                    source_name=filename,
                    collapse_info=collapse_info,
                    with_target=True,
                    max_sample=140,
                    build_full_df=True,
                )
                csv_text = res["full_df"].to_csv(index=False, encoding="utf-8-sig")
                del res["full_df"]
                base = os.path.splitext(filename)[0]
                LAST_CSV_EXPORT["filename"] = f"riesgo_{base}.csv"
                LAST_CSV_EXPORT["content"] = csv_text.encode("utf-8-sig")
                self._send(200, "application/json; charset=utf-8", json.dumps(res, ensure_ascii=False))
            except Exception as exc:
                self._send(400, "application/json; charset=utf-8", json.dumps({"error": str(exc)}, ensure_ascii=False))
        else:
            self._send(404, "application/json; charset=utf-8", json.dumps({"error": "Endpoint no encontrado"}))


def main():
    with ThreadingHTTPServer(("127.0.0.1", PORT), StayHandler) as httpd:
        url = f"http://127.0.0.1:{PORT}"
        print(f"Servidor local de STAY activo en {url} (Ctrl+C para salir)")
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nServidor detenido.")


if __name__ == "__main__":
    main()
