# Predicción sencilla (alternativa al flujo STAY avanzado)

El flujo original de STAY genera niveles y combina varios clasificadores. Para
obtener una salida binaria más fácil de revisar, se añadió `predict_simple.py`:
usa un único modelo de regresión logística, selecciona el corte con predicciones
out-of-fold y genera `Deserta` / `Continúa`. No usa niveles por percentiles ni
fuerza una cantidad de estudiantes a cada grupo.

```bash
# Instalar dependencias
pip install -r requirements.txt

# Entrenar con las cohortes etiquetadas de data/ y predecir un archivo
python predict_simple.py pruebas/unal/unal_ingenieria_2023_1.csv

# Evaluar un archivo que sí trae etiqueta real y revisar si acertó cada fila
python predict_simple.py pruebas/con_etiqueta/dbs_2020.csv --out outputs/evaluacion_simple.csv

# Elegir explícitamente cohortes de entrenamiento
python predict_simple.py mi_cohorte.csv --train data/uci.csv data/dataset_2022_upv.csv
```

El CSV incluye probabilidad, decisión binaria y umbral. Si el archivo de entrada
incluye una etiqueta real reconocible, también agrega `real` y `acierto`; sin esa
columna no es posible saber si una predicción futura fue correcta. El umbral se
elige maximizando exactitud balanceada sobre predicciones de validación cruzada,
no sobre las predicciones del mismo modelo entrenado.

## Limitaciones importantes

- La normalización percentilar se calcula dentro de cada archivo/cohorte; los
  resultados requieren revisión si cambia la institución o el significado de
  las columnas.
- La exactitud solo se calcula cuando hay etiqueta real. Una probabilidad no es
  una certeza ni sustituye la revisión de Bienestar.
- Este script es independiente del modelo preentrenado consumido por
  `web_dashboard.py`. Para usarlo desde la interfaz web se debe integrar y probar
  ese flujo explícitamente; la aplicación web existente mantiene su propio
  modelo y sus niveles de riesgo.
