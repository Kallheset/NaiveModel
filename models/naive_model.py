import pandas as pd
import pickle

class NaiveModel:
    """
    Un modelo que aprende las medias de las columnas de un DataFrame
    y puede usarlas para transformar nuevos datos.
    """
    def __init__(self):
        """
        Inicializa el NaiveModel.
        """
        self._column_means = None

    def fit(self, data):
        """
        Calcula y almacena la media de cada columna en el DataFrame.

        :param data: DataFrame de pandas con los datos de entrenamiento.
        """
        if not isinstance(data, pd.DataFrame):
            raise ValueError("Los datos de entrada deben ser un pandas DataFrame.")
        
        self._column_means = data.mean().to_dict()

    def predict(self, data):
        """
        Transforma los datos de entrada dividiendo cada valor por la media de la columna almacenada.

        :param data: DataFrame de pandas con los datos a transformar.
        :return: Un nuevo DataFrame con los datos transformados.
        """
        if self._column_means is None:
            raise RuntimeError("El modelo aún no ha sido ajustado. Llama a 'fit' primero.")
        
        data_transformed = data.copy(deep=True)

        for col in data_transformed.columns:
            if col in self._column_means and self._column_means[col] != 0:
                data_transformed[col] = data_transformed[col] / self._column_means[col]
        
        return data_transformed

    def save(self, file_path):
        """
        Guarda las medias de las columnas aprendidas en un archivo usando pickle.

        :param file_path: La ruta al archivo donde se guardará el modelo.
        """
        if self._column_means is None:
            raise RuntimeError("El modelo aún no ha sido ajustado. No hay nada que guardar.")

        with open(file_path, 'wb') as f:
            pickle.dump(self._column_means, f)

    def load(self, file_path):
        """
        Carga las medias de las columnas desde un archivo para restaurar el estado del modelo.

        :param file_path: La ruta al archivo desde el cual cargar el modelo.
        """
        with open(file_path, 'rb') as f:
            self._column_means = pickle.load(f)