# Proyecto de Modelo Naive (NaiveModel)

Este proyecto implementa un modelo de aprendizaje automático simple ("Naive Model") que calcula las medias de las columnas de un conjunto de datos y utiliza estas medias para transformar nuevos datos (predict).

## Estructura del Proyecto

*   `models/naive_model.py`: Contiene la clase `NaiveModel` que define la lógica del modelo (fit, predict, save, load).
*   `train_model.py`: Script para descargar datos, entrenar el modelo y guardarlo en disco (`naive_model.pkl`).
*   `inference_model.py`: Script para cargar el modelo entrenado, realizar inferencias sobre nuevos datos y guardar los resultados (`inference_results.csv`).

## Requisitos

El proyecto requiere Python y la librería `pandas`.

Puedes instalar `pandas` usando pip:

```bash
pip install pandas
```

## Uso

### 1. Entrenar el Modelo

Para entrenar el modelo, ejecuta el script `train_model.py`. Este script descargará el conjunto de datos MNIST (un subconjunto), calculará las medias de las columnas y guardará el modelo en `naive_model.pkl`.

```bash
python train_model.py
```

### 2. Realizar Inferencia

Una vez que el modelo ha sido entrenado y el archivo `naive_model.pkl` existe, puedes ejecutar `inference_model.py` para probar el modelo. Este script cargará el modelo y transformará una muestra de datos, guardando el resultado en `inference_results.csv`.

```bash
python inference_model.py
```

## Salidas

*   `naive_model.pkl`: El archivo del modelo serializado (creado por `train_model.py`).
*   `inference_results.csv`: Los datos transformados generados por el modelo (creado por `inference_model.py`).
