"""Esquema común de variables y acciones sugeridas para Bienestar.

Se dejan por fuera variables sensibles (género, etnia, nacionalidad, estrato)
para que las alertas dependan solo de señales académicas y financieras.
"""

# nombre: (etiqueta, tipo, obligatorio, direccion_riesgo)
# direccion_riesgo: -1 si un valor alto reduce el riesgo, +1 si lo aumenta
CANONICAL_FIELDS = {
    "gpa":               ("Promedio académico",            "numeric", True,  -1),
    "approval_rate":     ("Tasa de materias aprobadas",    "ratio",   False, -1),
    "attendance_rate":   ("Asistencia / presencia",        "percent", False, -1),
    "engagement_score":  ("Actividad académica / LMS",     "numeric", False, -1),
    "stress_risk":       ("Estrés o retrasos",             "ordinal", False, +1),
    "warnings_failures": ("Materias reprobadas / alertas", "count",   False, +1),
    "age":               ("Edad al ingreso",               "numeric", False, +1),
    "admission_score":   ("Puntaje de admisión",           "numeric", False, -1),
    "scholarship":       ("Beca o apoyo financiero",       "binary",  False, -1),
    "debtor":            ("Mora o deuda institucional",    "binary",  False, +1),
    "fees_up_to_date":   ("Matrícula al día",              "binary",  False, -1),
    "part_time_job":     ("Trabajo simultáneo / parcial",  "binary",  False, +1),
}

COMPOSITE_FIELDS = [
    "composite_risk_mean",
    "composite_risk_max",
    "academic_core_risk",
]

FIELD_NAMES = list(CANONICAL_FIELDS.keys())
OPTIONAL_FIELDS = [f for f, (_, _, req, _) in CANONICAL_FIELDS.items() if not req]
FEATURE_COLUMNS = FIELD_NAMES + COMPOSITE_FIELDS

AGE_MIN = 16.0
AGE_MAX = 60.0

INTERVENTION_PLAYBOOK = {
    "gpa":               "Remitir a tutoría académica y grupo de estudio en Bienestar.",
    "approval_rate":     "Revisar la carga de créditos con consejería académica.",
    "attendance_rate":   "Contacto preventivo por baja asistencia reciente.",
    "engagement_score":  "Seguimiento de hábitos de estudio y uso de plataforma virtual.",
    "stress_risk":       "Ofrecer acompañamiento psicológico y talleres de manejo del estrés.",
    "warnings_failures": "Armar plan de recuperación para las materias reprobadas.",
    "debtor":            "Revisar opciones de acuerdo de pago o fondo de apoyo.",
    "fees_up_to_date":   "Verificar estado de matrícula antes del cierre de fechas.",
    "scholarship":       "Orientar en postulación a becas, monitorías o apoyos.",
    "part_time_job":     "Evaluar flexibilidad de horarios y carga por trabajo simultáneo.",
    "age":               "Conectar con redes de apoyo para estudiantes de reingreso o mayores.",
    "admission_score":   "Sugerir cursos nivelatorios en materias base de primer año.",
}
