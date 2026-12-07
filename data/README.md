# Datos

## Fuente

- **Nombre:** Estimation of Obesity Levels Based on Eating Habits and Physical Condition.
- **Repositorio:** UCI Machine Learning Repository, dataset 544.
- **URL:** https://archive.ics.uci.edu/dataset/544/estimation+of+obesity+levels+based+on+eating+habits+and+physical+condition
- **DOI:** 10.24432/C5H31Z
- **Autores:** Fabio Mendoza Palechor y Alexis De la Hoz Manotas (2019).
- **Licencia:** Creative Commons Attribution 4.0 International (CC BY 4.0). Permite redistribuir y adaptar el archivo citando a los autores. Por eso se incluye en este repositorio sin modificar.

## Archivo

`raw/ObesityDataSet_raw_and_data_sinthetic.csv`: 2111 filas, 16 predictoras y el target `NObeyesdad` (7 categorías). Según la documentación original, el 77 % de los registros se generó sintéticamente con SMOTE (Weka) y el 23 % proviene de una encuesta web en México, Perú y Colombia.

## Uso en este proyecto

`src/estimacion_optima/datos.py` aplica las mismas decisiones del proyecto previo:

- valida esquema, rangos y ausencia de faltantes;
- elimina 24 duplicados exactos antes de partir (quedan 2087 registros);
- excluye `Height` y `Weight`, que reconstruyen el target mediante el IMC (fuga de información), y `SMOKE`, casi constante;
- divide 80/20 de forma estratificada con semilla 42 (1669 de entrenamiento y 418 de prueba).

## Volver a descargarlo

```bash
curl -L -o obesity.zip "https://archive.ics.uci.edu/static/public/544/estimation+of+obesity+levels+based+on+eating+habits+and+physical+condition.zip"
unzip obesity.zip -d data/raw/
```
