# Titanic: predicción de supervivencia

Sigue la metodología de la guía de Jose R. Zapata:

https://joserzapata.github.io/post/ciencia-datos-proyecto-python/

**Datos:** `data/00_source/titanic3.csv` (1309 pasajeros).

Fuente de datos: https://hbiostat.org/data/repo/titanic3.csv

## Cómo ejecutarlo

Instalar las dependencias:

```bash
python -m pip install -r requirements.txt
```

Ejecutar el procesamiento final:

```bash
python fase_final.py
```

Iniciar la aplicación web:

```bash
python -m streamlit run app/app.py
```

## Contenido

El proyecto está organizado en las siguientes carpetas:

- `data/00_source/`: datos originales (`titanic3.csv`).
- `data/01_raw/`: datos descargados (`titanic_raw.csv`).
- `data/02_intermediate/`: datos procesados (`titanic_type_fixed.parquet`).
- `data/03_split/`: conjuntos de entrenamiento, prueba y ejemplos de pasajeros.
- `models/`: modelo entrenado (`modelo_random_forest.joblib`).
- `referencias/descargas/`: notebooks correspondientes a las etapas del proyecto:
  - `1_descarga_de_datos.ipynb`
  - `2_exploracion.ipynb`
  - `3_1_analisis_univariable.ipynb`
  - `3_2_analisis_bivariable.ipynb`
  - `3_3_analisis_multivariable.ipynb`
  - `4_feature_engineering.ipynb`
  - `5_modelo_base.ipynb`
  - `6_seleccion_de_modelos.ipynb`
  - `7_interpretacion.ipynb`
- `src/`: código fuente del modelo (`modelo.py`).
- `app/`: aplicación interactiva con Streamlit.
- `fase_final.py`: ejecución del proceso final del proyecto.
- `requirements.txt`: dependencias necesarias.

## Diferencias con la guía

- Se escalan las variables numéricas como mejora en el preprocesamiento.
- La aplicación no incluye la imagen de encabezado.
- Se utiliza una estructura organizada en carpetas para separar datos, modelos, referencias y código fuente.
- El código es propio, por lo que las cifras pueden diferir de las publicadas en la guía original.

## Resultado

**Modelo Random Forest:**
- Recall de sobrevivientes: 0.73.
- Exactitud (Accuracy): 0.79 en el conjunto de prueba.

La regresión logística obtiene resultados muy similares.

## Tecnologías utilizadas

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib
- Streamlit
- Jupyter Notebook

## NOMBRE: VALDEZ CURIEL DIANA

