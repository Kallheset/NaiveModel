import pandas as pd
from models.naive_model import NaiveModel

def train():
    """
    Entrena el NaiveModel y lo guarda en disco.
    """
    url = "https://raw.githubusercontent.com/ivarvb/GFF/refs/heads/master/dataset/MNIST-10000-784.csv"

    print("Descargando y leyendo el conjunto de datos...")
    try:
        data = pd.read_csv(url)
    except Exception as e:
        print(f"Error descargando o leyendo el conjunto de datos: {e}")
        return

    model = NaiveModel()

    print("Entrenando modelo...")

    model.fit(data)

    model_path = "naive_model.pkl"
    print(f"Guardando modelo en {model_path}...")
    model.save(model_path)
    print("Entrenamiento completado.")

if __name__ == "__main__":
    train()
