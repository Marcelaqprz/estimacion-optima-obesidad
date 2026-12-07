# Estimación óptima de hiperparámetros para clasificar niveles de obesidad

Proyecto final de **Estimación óptima** (ITESO, otoño 2026).

Clasificamos siete niveles de obesidad a partir de hábitos alimenticios, actividad física y datos demográficos, **sin peso ni estatura**. El modelo es una regresión logística multinomial con regularización **elastic net**. La selección de hiperparámetros se formula como un problema de optimización de dos niveles:

- **Nivel interno (convexo):** ajuste regularizado, resuelto con descenso de gradiente proximal (ISTA y FISTA con reinicio) implementado en este repositorio y verificado contra CVXPY y scikit-learn. Incluye condiciones de optimalidad (KKT), la derivación de λ_max y una comprobación numérica de dualidad.
- **Nivel externo:** elegir grado de las features, λ y α sobre un conjunto convexo de restricciones, comparando búsqueda en malla, aleatoria y TPE (Optuna) con el mismo presupuesto.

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

Además se verifica numéricamente que λ_max (derivado de KKT) marca exactamente la aparición del primer coeficiente y que el multiplicador dual de la forma restringida coincide con λ.

## Entregables

| Entregable | Archivo |
|---|---|
| Notebook (introducción, modelo, formulación, métodos, métricas, comparativa, conclusiones) | [`notebooks/estimacion-optima.ipynb`](notebooks/estimacion-optima.ipynb) |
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
│   └── estimacion-optima.ipynb                  # entregable principal (ya ejecutado)
├── presentacion/
│   └── presentacion-estimacion-optima.pptx
└── src/estimacion_optima/
    ├── datos.py      # carga, validación, partición y preprocesamiento
    ├── modelo.py     # función objetivo, gradientes, prox, ISTA/FISTA, KKT, λ_max, CVXPY
    ├── busqueda.py   # problema externo: malla, aleatoria y TPE
    └── graficas.py   # estilo de las gráficas
```

## Cómo ejecutarlo en local

Requisitos: [uv](https://docs.astral.sh/uv/) (instala Python 3.12 si hace falta).

```bash
# 1. Crear el ambiente con las versiones exactas del lock
uv sync --locked

# 2a. Abrir el notebook
uv run jupyter lab notebooks/estimacion-optima.ipynb

# 2b. O ejecutarlo completo desde la terminal (reescribe las salidas)
uv run python -m nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.timeout=1800 notebooks/estimacion-optima.ipynb
```

La ejecución también guarda tablas de resultados en `resultados/` (excluida de Git), que son las que alimentan las gráficas de la presentación.

La ejecución completa tarda alrededor de 10 minutos en una laptop: la búsqueda de hiperparámetros resuelve 600 problemas convexos (3 métodos × 40 evaluaciones × 5 folds) más las rutas de regularización. Todo usa semilla 42 y es determinista.

En Windows, si el control de aplicaciones bloquea `jupyter.exe`, usa `uv run python -m jupyterlab` o `uv run python -m nbconvert ...`.

## Datos

Dataset UCI 544 (Palechor y De la Hoz Manotas, 2019), licencia CC BY 4.0, incluido sin modificar en `data/raw/`. Ver [`data/README.md`](data/README.md).

## Limitaciones

- El 77 % de los registros del dataset es sintético (SMOTE en el origen); las conclusiones se limitan a esta muestra.
- Los mismos folds sirven para elegir hiperparámetros y para comparar configuraciones; no hay validación anidada.
- Resultados académicos, sin validación clínica.
