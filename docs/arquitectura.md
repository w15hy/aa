# Arquitectura y funcionamiento de STAY

Este documento resume cómo fluyen los datos dentro del proyecto, qué hace cada archivo y cómo leer las tablas y gráficas de la interfaz web.

## 1. Flujo de datos

1. **Lectura y consolidación (`stay/ingestion.py`)**
   Detecta el separador (`,` o `;`), la codificación (`utf-8-sig` o `latin-1`) y limpia espacios o marcas BOM en los encabezados. Si detecta una tabla con varias filas por estudiante (como los registros por asignatura de la UPV), la agrupa a una fila por estudiante antes de dividir en entrenamiento y prueba, dejando por fuera columnas posteriores al retiro (`matricula_activa`, `baja_fecha`).

2. **Detección de columnas (`stay/autodetect.py`)**
   Busca coincidencias entre los nombres de columna del archivo y las 12 variables del esquema común (`gpa`, `approval_rate`, `attendance_rate`, `engagement_score`, `stress_risk`, `warnings_failures`, `age`, `admission_score`, `scholarship`, `debtor`, `fees_up_to_date`, `part_time_job`), resolviendo la asignación con `linear_sum_assignment`. Los nombres directos tienen prioridad sobre equivalentes secundarios (por ejemplo, `Stress_Index` sobre `Assignment_Delay_Days`, `Admission grade` sobre `Previous qualification` y `cwaa`/`papa` para promedios de la UNAL). También excluye cualquier columna que mencione `dropout` entre los predictores para evitar fugas.

3. **Normalización (`stay/standardize.py`)**
   Convierte escalas numéricas (`0–4`, `0–5`, `0–10`, `0–20`, `0–100`, `0–200`), letras `A–F`, escalas ordinales de texto, razones de créditos aprobados/inscritos y fechas de nacimiento al rango `[0, 1]`. Para variables continuas calcula el percentil dentro de cada universidad, de modo que un promedio de 3.2 sobre 5 sea comparable con un 12.8 sobre 20 sin necesidad de ajustar el modelo. El valor `0.0` en promedio se conserva como desempeño real y no se reemplaza por la mediana. Finalmente agrega tres índices resumen (`composite_risk_mean`, `composite_risk_max` y `academic_core_risk`).

4. **Filtro de calidad y entrenamiento (`stay/engine.py`, `train_stay.py`)**
   - Antes de sumar un dataset al entrenamiento, se corre una validación rápida de 3 particiones; si el AUC interno es menor a `0.58`, el archivo se descarta para evitar que ruido sintético dañe el modelo.
   - Se asigna el mismo peso total a cada institución para que una base de 20,000 filas no opaque a una de 4,400.
   - Durante el entrenamiento se genera una copia adicional ocultando al azar el 35 % de las variables opcionales (`mask_augment_df`), lo que permite predecir incluso si una universidad nueva solo entrega promedio y edad.
   - Compiten 5 familias de modelos (`HistGradientBoosting`, `Random Forest`, `Extra Trees`, `Regresión Logística` y `MLP`) con validación cruzada de 5 particiones. El ensamble final combina los 3 mejores modelos y fija el umbral operativo (`recall >= 80 %`) usando únicamente las predicciones out-of-fold, sin tocar el conjunto de prueba del 20 %.
   - Al pasar `--loo`, se repite el entrenamiento retirando una universidad completa a la vez para medir la generalización real en frío.

5. **Explicación individual y drift (`stay/engine.py`, `stay/autodetect.py`)**
   Para cada estudiante se comparan sus variables presentes contra la mediana de referencia, ponderadas por la importancia obtenida por permutación, y se devuelve el factor principal junto con una sugerencia concreta de `INTERVENTION_PLAYBOOK`. Además, al evaluar un archivo nuevo se compara la media de cada variable contra el entrenamiento en unidades de desviación estándar (`d`) para advertir si la población nueva es muy diferente.

## 2. Cómo interpretar la tabla de niveles, la matriz de confusión y la curva ROC

Las tres visualizaciones de la pestaña *Resumen*, *Modelos y LOUO* y *Evaluar archivo* muestran la misma evaluación desde perspectivas complementarias:

- **Nivel (`CRÍTICO`, `ALTO`, `MEDIO`, `BAJO`):** agrupación por urgencia para orientar el trabajo de Bienestar.
- **Estudiantes y `% campus`:** cantidad y porcentaje de la población en cada nivel.
- **Prob. media:** probabilidad promedio estimada por el modelo dentro de esa fila.
- **Predichos:** estudiantes en esa fila cuya probabilidad superó el umbral de alerta (`31.9 %`). La suma total coincide con `VP + FP` en la matriz de confusión.
- **Reales:** estudiantes que efectivamente desertaron (solo aparece cuando el archivo incluye etiqueta). La suma total coincide con `VP + FN`.
- **Detectados (VP):** desertores reales que sí tenían alerta encendida. La suma total es igual a la celda `VP` de la matriz.
- **`% detectados`:** proporción del total de desertores reales del archivo capturada en cada fila. En la fila `TOTAL` corresponde al **Recall** global.
- **Tasa real:** porcentaje de deserción observado dentro de ese nivel (`Reales / Estudiantes`). Un modelo bien ordenado debe mostrar una bajada clara desde `CRÍTICO` hasta `BAJO`.

### Por qué en el nivel `BAJO` siempre hay `0` detectados

Un estudiante se clasifica en `BAJO` precisamente cuando el modelo estima que **no va a desertar** (probabilidad por debajo del umbral, por lo que `Predichos = 0`). Si alguno de esos estudiantes finalmente se retira, no cuenta como un desertor detectado (`VP`), sino como un falso negativo (`FN`). Lo deseable en `BAJO` es que la tasa real de deserción sea lo más baja posible (por ejemplo `3 %` a `8 %`), de forma que no se generen alertas innecesarias sobre estudiantes estables.

### Relación entre los porcentajes de la matriz y la tabla

En un ejemplo como `uci.csv` en LOUO (`4,424` estudiantes, `1,421` desertores reales y `965` verdaderos positivos):

- En la matriz de confusión, `965` aparece como `21.8 %` porque se divide sobre **todo el campus** (`965 / 4,424`).
- En la fila `TOTAL` de la tabla de niveles, los mismos `965` aparecen como `67.9 %` porque se dividen sobre **los desertores reales** (`965 / 1,421`, es decir, el Recall).
- Cuando en un archivo nuevo ninguna probabilidad supera `0.78`, `compute_risk_tiers()` usa cortes por percentiles (`8 %` crítico, `17 %` alto, `30 %` medio, `45 %` bajo) para mantener cuatro grupos útiles; en esos casos la parte superior de `MEDIO` puede superar el umbral de `31.9 %` y aportar alertas adicionales.
- Mientras la matriz evalúa un solo punto de corte, la **curva ROC** recorre todos los umbrales posibles de `0 %` a `100 %` y resume la capacidad de separación en el área bajo la curva (`AUC`).

## 3. Bases incluidas en `data/`

- `uci.csv`: `4,424` estudiantes (Portugal), escala `0–20`, créditos aprobados/inscritos y variables financieras.
- `dataset_2022_upv.csv`: `20,427` estudiantes únicos consolidados a partir de `159,173` registros por asignatura de la UPV (España), escala `0–10`, actividad en LMS y días de conexión Wi-Fi en campus.
- `student_dropout_dataset.csv`: `5,000` estudiantes, escala `0–4`, asistencia, participación, estrés y materias reprobadas.
- `student_dropout_dataset_v3.csv`: `10,000` estudiantes, escala `0–4`, horas de estudio, estrés y trabajo parcial.

Se dejaron fuera de `data/` dos archivos revisados durante el desarrollo: uno de ruido sintético (`university_student_retention_dataset_2134.csv`, con AUC interno `0.541`) y uno de pérdida de cupo de una sola clase sin notas (`D1_uptc_colombia.csv`).
