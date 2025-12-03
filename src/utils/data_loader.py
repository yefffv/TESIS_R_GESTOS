# src/utils/data_loader.py
import numpy as np
import os
from tensorflow.keras.utils import to_categorical

class DataLoader:
    def __init__(self, data_path, num_actions):
        self.data_path = data_path
        self.num_actions = num_actions
        
    def load_data(self):
        """Carga los cuatro archivos .npy (train y val)."""
        
        # 1. Definir rutas esperadas
        files_to_load = {
            'X_train': os.path.join(self.data_path, 'X_train.npy'),
            'y_train': os.path.join(self.data_path, 'y_train.npy'),
            'X_val': os.path.join(self.data_path, 'X_val.npy'),
            'y_val': os.path.join(self.data_path, 'y_val.npy')
        }
        
        data = {}
        
        # 2. Cargar cada archivo, verificando su existencia
        for key, path in files_to_load.items():
            if not os.path.exists(path):
                raise FileNotFoundError(f"No se encontró el archivo {path}. Asegúrate de que el extractor se ejecutó correctamente.")
            data[key] = np.load(path)
            
        return data

    def preprocess_data(self, data):
        """Realiza One-Hot Encoding solo en las etiquetas (y) y retorna los 4 sets."""
        
        # Aplicar One-Hot Encoding a las etiquetas de entrenamiento y validación
        y_train_encoded = to_categorical(data['y_train'], num_classes=self.num_actions).astype(int)
        y_val_encoded = to_categorical(data['y_val'], num_classes=self.num_actions).astype(int)
        
        # Retornar los datos listos para el entrenamiento
        return (data['X_train'], data['X_val'], y_train_encoded, y_val_encoded)