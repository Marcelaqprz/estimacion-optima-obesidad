# Estimación óptima de hiperparámetros para clasificar niveles de peso corporal

Proyecto final de **Estimación Óptima** (ITESO, otoño 2026). Alumna: Marcela Quintero Pérez.

El proyecto clasifica siete niveles de peso corporal según el IMC (de peso insuficiente a obesidad tipo III) a partir de hábitos alimenticios, actividad física y datos demográficos, **sin peso ni estatura**. El modelo es una regresión logística multinomial con regularización **elastic net** (Tikhonov + LASSO). La elección de hiperparámetros se plantea como un problema de optimización de dos niveles:

- **Nivel interno (convexo):** ajuste regularizado, resuelto con una implementación propia de descenso de gradiente con momentum (ISTA y FISTA con reinicio), verificada contra CVXPY y scikit-learn. Incluye la condición de optimalidad, la derivación de λ_max y la comprobación de que λ es el multiplicador de Lagrange de la restricción ‖W‖₁ ≤ t.
- **Nivel externo:** elegir el grado de las features, λ y α dentro de una caja de restricciones, comparando búsqueda en malla, aleatoria y TPE (Optuna) con el mismo presupuesto.

**Terminología.** El conjunto de datos llama a su variable objetivo "nivel de obesidad" (`NObeyesdad`), pero sus siete clases cubren toda la escala del IMC; según la OMS solo un IMC ≥ 30 es obesidad. Por eso aquí se habla de niveles de peso corporal y se conservan los nombres originales de las clases.

**Origen.** Este trabajo toma como base un proyecto de clasificación del nivel de peso corporal elaborado en equipo para la materia *Proyecto de Ciencia de Datos*. De ese proyecto se reutilizaron el análisis exploratorio, el procesamiento de datos y parte del código de carga y codificación; el notebook incluye ambas secciones y señala qué es reutilizado y qué es nuevo.

## Resultados principales

| Resultado | Valor |
|---|---|
| Configuración seleccionada (máximo F1-macro de validación) | grado 2, λ = 6.4×10⁻⁴, α = 0.22 |
| F1-macro de validación (5 folds) | 0.723 ± 0.023 |
| F1-macro / accuracy en prueba (418 registros) | 0.743 / 0.756 |
| Mismo modelo con grado 1 (sin interacciones) | F1 0.543 en prueba |
| Referencia no lineal (Random Forest del proyecto previo) | F1 0.863 en prueba |
| Diferencia en el valor objetivo entre FISTA, ISTA, scikit-learn y CVXPY | < 3×10⁻¹⁰ |
| Tiempo para el mismo problema: FISTA / CVXPY | 0.33 s / 31 s |
| Evaluaciones para llegar al 99 % de su mejor valor: TPE / aleatoria / malla | 3 / 4 / 21 |

Además se verifica numéricamente que λ_max (derivado de la condición de optimalidad) marca exactamente la aparición del primer coeficiente y que el multiplicador de Lagrange de la forma con restricción coincide con λ.

## Entregables

| Entregable | Archivo |
|---|---|
| Notebook (portada, origen del proyecto, EDA, procesamiento, conceptos base, modelo, formulación, método, búsqueda, métricas, comparativa, conclusiones, referencias) | [`notebooks/estimacion-optima.ipynb`](notebooks/estimacion-optima.ipynb) |
| Presentación | [`presentacion/presentacion-estimacion-optima.pptx`](presentacion/presentacion-estimacion-optima.pptx) |

## Estructura

```text
.
├── README.md
├── pyproject.toml / uv.lock / .python-version   # ambiente reproducible (Python 3.12)
├── data/
│   ├── README.md                                # fuente, licencia y decisiones de datos
│   └── raw/ObesityDataSet_raw_and_data_sinthetic.csv
├── notebooks/
│   ├── estimacion-optima.ipynb                  # entregable principal (ya ejecutado)
│   └── figuras/portada.svg / portada.png        # portada (incrustada en el notebook)
├── presentacion/
│   └── presentacion-estimacion-optima.pptx
└── src/estimacion_optima/
    ├── datos.py      # carga, validación, partición y preprocesamiento
    ├── modelo.py     # función objetivo, gradientes, ISTA/FISTA, condición de optimalidad, λ_max, CVXPY
    ├── busqueda.py   # problema externo: malla, aleatoria y TPE
    └── graficas.py   # estilo de las gráficas (plotly)
```

## Cómo ejecutarlo en local

Requisitos: [uv](https://docs.astral.sh/uv/) (instala Python 3.12 si hace falta).

```bash
# 1. Crear el ambiente con las versiones exactas del lock
uv sync --locked

# 2a. Abrir el notebook
uv run python -m jupyterlab notebooks/estimacion-optima.ipynb

# 2b. O ejecutarlo completo desde la terminal (reescribe las salidas)
uv run python -m nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.timeout=3600 notebooks/estimacion-optima.ipynb
```

Las gráficas son interactivas (plotly) y se ven al abrir el notebook en JupyterLab o VS Code; GitHub no las muestra en su vista previa.

La ejecución también guarda tablas de resultados en `resultados/` (excluida de Git), que son las que alimentan las gráficas de la presentación.

La ejecución completa tarda alrededor de 10 minutos en una laptop: la búsqueda de hiperparámetros resuelve 600 problemas convexos (3 métodos × 40 evaluaciones × 5 folds) más las rutas de regularización. Todo usa semilla 42 y es determinista.

En Windows, si el control de aplicaciones bloquea `jupyter.exe`, los comandos anteriores ya usan `python -m`, que lo evita.

## Datos

Dataset UCI 544 (Palechor y De la Hoz Manotas, 2019), licencia CC BY 4.0, incluido sin modificar en `data/raw/`. Ver [`data/README.md`](data/README.md).

## Limitaciones

- El 77 % de los registros del dataset es sintético (SMOTE en el origen); las conclusiones se limitan a esta muestra.
- Los mismos folds sirven para elegir hiperparámetros y para comparar configuraciones; no hay validación anidada.
- Resultados académicos, sin validación clínica.
