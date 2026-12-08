# Lista de chequeo para la entrega final (antes del 9 de diciembre)

Según los lineamientos del curso, el repositorio final debe crearse en la organización **`IntroSistemasInteligentes-2026-2`** a partir de la plantilla `entrega-proyecto-ejemplo` y contener estos 4 elementos:

1. **Diapositivas en PDF:** guarda el archivo como `entrega/diapositivas.pdf`.
2. **Video de respaldo de la demo:** graba un video corto (45–60 s) mostrando las pestañas *Resumen*, *Evaluar archivo* (subiendo `pruebas/unal/unal_ingenieria_cohortes_2012_2016.csv` o `pruebas/con_etiqueta/dbs_2020.csv`) y *Simulador*, y guárdalo como `entrega/demo.mp4`.
   - *Límite de GitHub:* asegúrate de que `demo.mp4` pese **menos de 45 MB** (1080p o 720p comprimido en H.264) para que `git push` no sea rechazado.
3. **Código reproducible:** ya está limpio en la raíz de este repositorio (ningún archivo actual supera los `9.1 MB`; `models/stay_modelo.joblib` pesa `6.6 MB`).
4. **README lleno:** revisa en `README.md` únicamente la columna de **Semanas del curso** (marcadas como `*(confirmar semana)*`) contra el programa oficial de `introsistemasinteligentes.com`, y verifica que el reparto del equipo refleje exactamente cómo dividieron el trabajo.

## Pasos para subirlo a la plantilla del curso

1. Crea el repositorio privado del equipo en `IntroSistemasInteligentes-2026-2` usando la plantilla `entrega-proyecto-ejemplo` y revisa su archivo `ENTREGA.md` (por si exige nombres exactos de carpeta o archivo para el PDF y el video).
2. Copia el contenido de esta carpeta (sin `.git`) dentro del clon del repositorio de la organización, añade `diapositivas.pdf` y `demo.mp4`, y haz commit + push:

```powershell
git add .
git commit -m "Entrega final proyecto STAY"
git push origin main
```
