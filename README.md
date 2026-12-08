# STAY — Alerta temprana de deserción estudiantil

Proyecto final de **Introducción a los Sistemas Inteligentes** (2026-2) — Universidad Nacional de Colombia.

## Equipo

- **Andrew Nicolay Prieto Mendoza** (`aprietome` / GitHub: `NicoMendoza2505`)
- **Yeswah Gonzalez Tapia** (`yegonzalezt` / GitHub: `w15hy`)
- **Jose Alejandro Ordoñez Bolaños** (`jordonezbo` / GitHub: `jordonezbo`)

## El problema y quién lo tiene

**Laura** es coordinadora de Bienestar Universitario en una facultad de ingeniería. Cada semestre debe identificar a los estudiantes con mayor riesgo de abandonar su carrera para ofrecerles tutorías, orientación psicológica o apoyos económicos.

Sin una herramienta como STAY, Laura depende de dos caminos que llegan tarde: esperar a que el estudiante pida cita por su cuenta (cuando ya piensa cancelar semestre) o filtrar manualmente en Excel a quienes cerraron el periodo con promedio bajo, dejando por fuera señales tempranas como ausentismo, materias reprobadas, sobrecarga laboral o mora en matrícula. Además, si se intenta llevar un modelo entrenado en una universidad a otra, suele fallar porque cada institución usa escalas de calificación distintas (`0–5` en la UNAL, `0–10` en España, `0–20` en Portugal, `0–4` o letras `A–F`) y columnas diferentes.

## Qué hace STAY

STAY es una aplicación web local y de línea de comandos que recibe un archivo CSV o Excel de estudiantes de cualquier universidad, detecta automáticamente qué columnas corresponden a 12 variables académicas y financieras (excluyendo género, etnia, estrato y nacionalidad), las lleva a un esquema común por percentiles dentro de cada institución y estima la probabilidad de deserción junto con el factor principal y una acción sugerida para Bienestar.

## Cómo ejecutarlo

Requiere Python 3.10 o superior.

```bash
pip install -r requirements.txt
python web_dashboard.py
```

La aplicación abre en `http://127.0.0.1:8050`. El repositorio incluye el modelo entrenado (`models/stay_modelo.joblib`, `6.6 MB`) y el reporte (`outputs/stay_report.json`), así que la interfaz y la evaluación de archivos nuevos funcionan de inmediato al clonar el proyecto.

Para reproducir todo el entrenamiento y la validación LOUO desde cero (~1.5 minutos):

```bash
python train_stay.py --all --loo
```

Para evaluar un archivo nuevo desde consola:

```bash
# Con columna de deserción real (reporta métricas, matriz y tabla por niveles)
python predict_stay.py pruebas/unal/unal_ingenieria_cohortes_2012_2016.csv --evaluar --out outputs/riesgo_unal.csv

# Sin columna de deserción (modo uso diario en semestre en curso)
python predict_stay.py pruebas/unal/unal_ingenieria_2023_1.csv --out outputs/riesgo_unal_2023.csv
```

En Windows también puede ejecutarse `scripts\run.bat` y en Linux/macOS `bash scripts/run.sh`.

## Temas del curso aplicados y qué descartamos

| Componente en STAY | Concepto del curso aplicado | Semana del curso *(confirmar en programa)* |
| :--- | :--- | :--- |
| Mapeo de columnas (`stay/autodetect.py`) | Asignación óptima (`linear_sum_assignment`), preprocesamiento y limpieza de datos | *(confirmar semana)* |
| Normalización (`stay/standardize.py`) | Representación de características, escalado y prevención de fuga de datos | *(confirmar semana)* |
| Comparativa de modelos (`stay/engine.py`) | Aprendizaje supervisado: líneas base, Regresión Logística, Árboles / Random Forest / Extra Trees, Gradient Boosting y Red Neuronal (MLP) | *(confirmar semanas)* |
| Evaluación (`train_stay.py`) | Partición estratificada, validación cruzada 5-fold, validación por grupos (LOUO), matriz de confusión, ROC-AUC, PR-AUC, F1 y calibración (Brier) | *(confirmar semanas)* |
| Explicabilidad (`stay/engine.py`) | Importancia de variables por permutación y atribución local de factores | *(confirmar semana)* |

### Qué descartamos y por qué

1. **Red neuronal densa en TensorFlow/Keras (primera versión):** sobreajustaba a `uci.csv` y en otro dataset rendía peor que una Regresión Logística (`AUC 0.680` frente a `0.723`). En datos tabulares heterogéneos, los árboles de gradiente y bosques aleatorios dieron mejores resultados con mucho menor peso de dependencias.
2. **Banderas binarias de disponibilidad (`*_ok`) y relleno con ceros:** en la segunda iteración indicaban si una columna existía en cada archivo, pero los árboles las usaban como atajo para identificar de qué universidad venía la fila. Al eliminarlas, pasar a percentiles intra-universidad y conservar los `0.0` reales en GPA, el ROC-AUC en frío sobre `uci.csv` (LOUO) subió de `0.627` a `0.848`.
3. **Datasets ruidosos, duplicados o de otro dominio:** se descartaron `university_student_retention_dataset_2134.csv` (AUC interno `0.541`, ruido sintético cuyas únicas columnas predictivas eran posteriores al retiro), `D1_uptc_colombia.csv` (100 % una sola clase sin notas), un duplicado de `uci.csv` y una base de secundaria de 1 millón de filas (edades 14–18, sin etiqueta, drift `d = 1.69`).
4. **Variables demográficas protegidas (género, etnia, estrato, nacionalidad):** se excluyeron deliberadamente aunque pudieran aportar una fracción de AUC local, porque Bienestar necesita señales sobre las que pueda intervenir y no etiquetas que estigmaticen a un estudiante por su origen.
5. **Inclusión de modelos más débiles en el ensamble final:** Regresión Logística (`AUC 0.821`) y Extra Trees (`AUC 0.872`) se mantienen en la comparativa, pero el ensamble combina únicamente el Top 3 por validación cruzada (`HistGradientBoosting`, `Random Forest` y `MLP`) para no deteriorar la calibración (`Brier 0.093`).

## Evidencia: líneas base, métricas y resultados reproducibles

### Por qué elegimos estas métricas dado el costo de equivocarse

En deserción universitaria las clases están desbalanceadas (`16.3 %` de deserción en las 4 bases combinadas) y los dos errores no cuestan lo mismo:

- **Falso negativo (no detectar a un desertor):** el estudiante abandona sin haber recibido apoyo; se pierde la oportunidad de retenerlo.
- **Falso positivo (alertar a alguien que sí iba a continuar):** Bienestar envía un correo o ofrece una cita preventiva de bajo costo.

Por eso **la exactitud global engaña** (predecir "siempre continúa" da `83.7 %` de exactitud con `0 %` de desertores detectados). Elegimos **ROC-AUC** y **PR-AUC** para medir calidad de ordenamiento bajo desbalanceo, fijamos el umbral operativo usando únicamente predicciones *out-of-fold* (`0.319`) para asegurar **`Recall >= 80 %`**, y reportamos **Precisión en el Top 10 %** y **escalera por niveles** para que Laura sepa qué tan confiable es atender primero al grupo crítico.

### Comparación contra líneas base simples (conjunto de prueba 20 %, `7,971` estudiantes)

| Alternativa evaluada sobre los mismos `7,971` estudiantes | ROC-AUC | PR-AUC | Recall | Precisión | F1 | Exactitud |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Línea base 1:** Clase mayoritaria (*siempre continúa*) | 0.500 | 0.163 | 0.0 % | 0.0 % | 0.000 | 83.7 % |
| **Línea base 2:** Regla fija en Excel (*promedio < percentil 25*) | 0.735 | 0.365 | 53.2 % | 36.3 % | 0.431 | 77.2 % |
| **Línea base 3:** Regresión Logística (umbral 0.50) | 0.821 | 0.511 | 74.6 % | 36.9 % | 0.494 | 75.1 % |
| **STAY (Ensamble Top 3, umbral OOF 0.319)** | **0.892** | **0.717** | **81.5 %** | **44.4 %** | **0.575** | **80.4 %** |

- En el **top 10 %** más riesgoso, STAY alcanza **`79.7 %` de precisión** (`4.90x` mejor que elegir al azar).
- En la **escalera de calibración** del conjunto de prueba, la deserción real observada baja de forma ordenada: `CRÍTICO` **`87.0 %`** → `ALTO` **`30.8 %`** → `MEDIO` **`10.0 %`** → `BAJO` **`3.2 %`**.

### Validación entre universidades (LOUO) y pruebas externas en frío

Al entrenar con 3 universidades y evaluar en frío sobre la 4.ª (`--loo`), STAY obtuvo ROC-AUC de **`0.848`** en `uci.csv` (`Prec@10% 91.6 %`), **`0.807`** en `student_dropout_dataset.csv` (`84.2 %`), **`0.749`** en `student_dropout_dataset_v3.csv` (`52.7 %`) y **`0.728`** en `dataset_2022_upv.csv` (`Lift@10% 3.25x`).

Sobre bases **nunca vistas en entrenamiento** (carpeta `pruebas/`):
- **Ingeniería UNAL, 9 sedes (`20,679` estudiantes, solo PAPA inicial `0–5` + edad):** ROC-AUC `0.714`, `Prec@10%` **`87.2 %`**, deserción real en nivel crítico **`85.5 %`** (frente a `82.2 %` estimado).
- **Universidad europea con letras `A–F` (`dbs_2020.csv`, `60` estudiantes):** ROC-AUC **`0.992`**, Recall **`100 %`**, `CRÍTICO` `100 %` real vs. `BAJO` `0 %`.
- **Kaggle Playground S4E6 (`76,518` estudiantes):** ROC-AUC **`0.946`**, Recall **`93.0 %`**, `Prec@10%` **`98.9 %`**.

## Límites, riesgos y qué no se debe hacer

- **No detecta crisis repentinas externas:** una calamidad familiar, enfermedad o pérdida súbita de ingresos no aparece en las notas previas; esos casos producen falsos negativos (incluso dentro del nivel `BAJO`).
- **A quién puede perjudicar un mal uso:** si una institución utilizara las alertas para restringir créditos, negar becas o estigmatizar a un estudiante frente a docentes, los falsos positivos causarían daño directo. STAY **solo debe usarse para priorizar acompañamiento voluntario y confidencial** con revisión humana.
- **Degradación en frío cuando faltan variables:** en universidades nuevas que solo reportan promedio y edad (como el caso UNAL), el ROC-AUC baja respecto a bases con asistencia, créditos y finanzas (`0.714` frente a `0.892`). Al cabo de un semestre con etiquetas locales conviene recalibrar el umbral.
- **Dependencia de calificaciones:** si un archivo no tiene ninguna medida académica (`gpa`/`cwaa`/`promedio`), la aplicación rechaza la predicción en vez de producir resultados sin sustento.

## Qué haríamos con tres meses más

1. **Integración piloto con datos semestrales reales (ej. SIA / Moodle bajo acuerdo de privacidad):** pasar de una foto por corte a seguimiento semanal de entregas, cancelación de materias y tendencia del PAPA entre semestres (`delta_papa`).
2. **Calibración local automática (Platt / Isotónica) tras el primer periodo:** ajustar probabilidades y umbrales a la capacidad real de atención semanal de cada facultad.
3. **Módulo de seguimiento para Bienestar:** autenticación institucional, base de datos para registrar qué intervenciones (tutoría, psicología, apoyo económico) efectivamente redujeron la deserción y retroalimentar el sistema sin fuga de etiquetas.

## Trabajo en equipo y decisión de diseño

- **División de responsabilidades (con revisión cruzada de todo el proyecto por los tres):**
  - Ingesta, consolidación longitudinal, limpieza de datasets y pruebas con datos UNAL/externos.
  - Diseño del esquema común, detección automática de columnas, normalización por percentiles y entrenamiento/LOUO.
  - Interfaz web (`web/`), servidor local, evaluación de líneas base, documentación y preparación del pitch.
- **Decisión de diseño discutida y resuelta en equipo:** al ver en la segunda iteración que el modelo lograba `0.86` en prueba interna pero caía a `0.62` al probarse en una universidad nueva, debatimos entre mantener variables demográficas y banderas `_ok` para exprimir unas décimas locales o sacrificar complejidad y priorizar transferencia real y uso ético. Acordamos eliminar `_ok`, excluir género/estrato y normalizar por percentiles dentro de cada universidad; el cambio mejoró en `+22` puntos la transferencia sobre `uci.csv` y dejó un criterio defendible ante Bienestar.

## Uso de herramientas de IA

De acuerdo con los lineamientos del curso, declaramos explícitamente dónde y para qué usamos herramientas de inteligencia artificial (asistentes de código y modelos de lenguaje):

- **Exploración de literatura y fuentes públicas de datos:** búsqueda inicial de repositorios académicos abiertos (Mendeley Data, Zenodo, UCI, GitHub) y verificación de formatos de archivo.
- **Refactorización y estructuración de código:** apoyo en la modularización del paquete `stay/`, la separación del frontend en `web/` (`index.html`, `styles.css`, `app.js`), el manejo de compatibilidad con NumPy 2.4 (`AllNaNColumnGuard`) y la escritura de scripts de verificación.
- **Redacción y revisión de documentación:** corrección de estilo y organización del `README.md` y las guías en `docs/`.

Todas las decisiones técnicas (esquema sin variables sensibles, elección de métricas, exclusión de datasets con ruido o fuga, comparación contra líneas base y análisis de los resultados en la UNAL) fueron evaluadas, ejecutadas y verificadas directamente por el equipo, y los tres integrantes conocemos y podemos explicar cualquier parte del código.

## Estructura del repositorio

```text
stay/
├── stay/                  # Lógica de ingesta, detección, normalización y modelos
├── web/                   # Interfaz web (HTML, CSS y JS)
├── data/                  # 4 bases limpias de entrenamiento (39,851 estudiantes)
├── pruebas/               # Bases externas no vistas al entrenar (UNAL, DBS, Kaggle)
├── docs/                  # Arquitectura detallada y guion de sustentación (4 min)
├── entrega/               # Carpeta para colocar diapositivas PDF y video demo.mp4
├── scripts/               # Lanzadores rápidos (Windows y Linux/macOS)
├── models/                # Modelo entrenado comprimido (stay_modelo.joblib)
├── outputs/               # Reporte JSON consumido por la web
├── train_stay.py          # Entrenamiento, líneas base y validación LOUO
├── predict_stay.py        # Evaluación por línea de comandos
└── web_dashboard.py       # Servidor web local (http://127.0.0.1:8050)
```

## Documentación adicional

- [docs/arquitectura.md](docs/arquitectura.md): detalle técnico del pipeline y explicación de la tabla por niveles de riesgo.
- [docs/guia_presentacion.md](docs/guia_presentacion.md): guion cronometrado de 4 minutos para los 3 integrantes + banco de preguntas del jurado.
- [entrega/README.md](entrega/README.md): lista de chequeo para subir diapositivas PDF, video de respaldo y código a `IntroSistemasInteligentes-2026-2` antes del 9 de diciembre.

## Referencias

### Datasets de entrenamiento (`data/`)

- **UCI Portugal (`data/uci.csv`):** Realinho, V., Machado, J., Baptista, L., & Martins, M. V. (2021). *Predict students' dropout and academic success*. UCI Machine Learning Repository / Zenodo. https://doi.org/10.5281/zenodo.5777340
- **UPV España (`data/dataset_2022_upv.csv`):** Igualde-Sáez, A., Garcia-Sabater, J. P., Marin-Garcia, J. A., Puche-Garcia, S., Turró, C., Despujol, I., Alonso, M., Benlloch-Dualde, J. V., Soriano-Jimenez, P. P., & Maheut, J. (2025). *StudentDropoutDataset — University Student Dropout: A Longitudinal Dataset of Demographic, Socioeconomic, and Academic Indicators*. Universitat Politècnica de València, Zenodo. https://doi.org/10.5281/zenodo.17239943
- **Bases académicas adicionales (`data/student_dropout_dataset.csv` y `data/student_dropout_dataset_v3.csv`):** conjuntos públicos de retención universitaria en Kaggle con variables de promedio, asistencia, horas de estudio, estrés, materias reprobadas y apoyo económico.

### Datasets de prueba externa (`pruebas/`)

- **Ingeniería UNAL, 9 sedes (`pruebas/unal/`):** Valencia García, M. C., Villa Garzón, F. A., & Branch, J. W. (2025). *Academic Performance Data of Undergraduate Engineering Students of National University of Colombia* (V4, 2011–2023-1S). Mendeley Data. https://doi.org/10.17632/pzds76y6ts.4
- **Calificaciones en letras A–F (`pruebas/con_etiqueta/dbs_2016_2019.csv` y `dbs_2020.csv`):** Pecuchova, J., & Drlík, M. *Towards Predicting Student's Dropout in University Courses Using Different Machine Learning Techniques*. GitHub: https://github.com/J-Pecuchova/Students-Dropout-Prediction
- **Kaggle Playground S4E6 (`pruebas/con_etiqueta/kaggle_s4e6_train.csv` y `pruebas/sin_etiqueta/kaggle_s4e6_test.csv`):** Kaggle (2024). *Classification with an Academic Success Dataset*. https://www.kaggle.com/competitions/playground-series-s4e6
- **Gestión universitaria (`pruebas/sin_etiqueta/college_student_management.csv`):** conjunto público *College Student Management Data* (GPA, asistencia y entregas en plataforma LMS).

### Contexto institucional y normativa (UNAL / Colombia)

- Universidad Nacional de Colombia (2008). *Acuerdo 008 de 2008 del Consejo Superior Universitario* (Estatuto Estudiantil, Art. 42 sobre el cálculo del PAPA). https://legal.unal.edu.co/rlunal/home/doc.jsp?d_i=34983
- Estadísticas Oficiales UNAL: https://estadisticas.unal.edu.co/
- Observatorio para la Permanencia y la Graduación (OPG UNAL): https://permanencia.unal.edu.co/
- Portal Nacional de Datos Abiertos de Colombia — Microdatos UNAL: https://www.datos.gov.co/d/mqpd-2jhs
- Encuesta complementaria de retención UNAL Sede La Paz (2025), Mendeley Data: https://doi.org/10.17632/kxgrpy8sfp.2
- Ministerio de Educación Nacional — Sistema SPADIES.

### Librerías y herramientas

- Pedregosa, F. et al. (2011). *Scikit-learn: Machine Learning in Python*. JMLR 12, pp. 2825–2830. https://scikit-learn.org/
- `pandas`, `NumPy`, `SciPy` (`scipy.optimize.linear_sum_assignment`), `joblib`, `Rich` y `Chart.js` v4.4.1.
# aa
# aa
# aa
# aa
