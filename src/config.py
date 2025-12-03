# src/config.py
import os

# --- Rutas de Archivos ---
# Obtener la ruta absoluta del directorio del proyecto (un nivel arriba de 'src')
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))

DATA_PATH = os.path.join(PROJECT_ROOT, 'data')
# La ruta RAW_VIDEOS_PATH ahora apunta al directorio 'raw'
RAW_VIDEOS_BASE_PATH = os.path.join(DATA_PATH, 'raw') # Debe ser 'data/raw_videos'
# Rutas donde están tus videos
RAW_TRAIN_PATH = os.path.join(RAW_VIDEOS_BASE_PATH, 'train') # data/raw_videos/train
RAW_VAL_PATH = os.path.join(RAW_VIDEOS_BASE_PATH, 'val')     # data/raw_videos/val

# Ruta de salida (donde se guardan los .npy)
PROCESSED_PATH = os.path.join(DATA_PATH, 'processed_landmarks')
MODELS_PATH = os.path.join(PROJECT_ROOT, 'models_saved')

# --- Parámetros del Modelo y Datos ---
# Asegúrate de que esta lista de acciones coincida con los nombres de tus carpetas
ACTIONS = ['afirmar', 'circulo_der', 'circulo_izq', 'confirmar', 'pellizco'] 
SEQUENCE_LENGTH = 30 
NUM_LANDMARKS = 21 * 3 
EPOCHS = 100
BATCH_SIZE = 32