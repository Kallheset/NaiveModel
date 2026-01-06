import pandas as pd
from models.naive_model import NaiveModel

def inference():
    """
    Carga un NaiveModel entrenado y lo usa para realizar inferencia sobre nuevos datos.
    """
    model = NaiveModel()

    model_path = "naive_model.pkl"
    print(f"Cargando modelo desde {model_path}...")
    try:
        model.load(model_path)
    except FileNotFoundError:
        print(f"Error: Archivo de modelo no encontrado en {model_path}. Por favor ejecuta train_model.py primero.")
        return
    except Exception as e:
        print(f"Error cargando el modelo: {e}")
        return

    url = "https://raw.githubusercontent.com/ivarvb/GFF/refs/heads/master/dataset/MNIST-10000-784.csv"
    print("Descargando datos de muestra para inferencia...")
    try:
        new_data = pd.read_csv(url, nrows=5)
    except Exception as e:
        print(f"Error descargando o leyendo el conjunto de datos: {e}")
        return

    print("Realizando inferencia...")
    
    transformed_data = model.predict(new_data)

    output_path = "inference_results.csv"
    print(f"Guardando resultados de inferencia en {output_path}...")
    transformed_data.to_csv(output_path, index=False)
    print("Inferencia completada.")
    print("\nCabecera de Datos Originales:")
    print(new_data.head())
    print("\nCabecera de Datos Transformados:")
    print(transformed_data.head())

if __name__ == "__main__":
    inference()
