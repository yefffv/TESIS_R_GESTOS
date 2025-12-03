# src/features/mediapipe_extractor.py
import cv2
import numpy as np
import os
import mediapipe as mp
import sys

# Añadir directorio raíz al path para importar config
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from src.config import *

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

def extract_landmarks(results):
    """Convierte los resultados de MediaPipe en un array plano de numpy."""
    if results.multi_hand_landmarks:
        # Asumimos una sola mano para simplificar. Si hay dos, se toma la primera detectada.
        landmarks = results.multi_hand_landmarks[0].landmark
        # Aplanamos: [x1, y1, z1, x2, y2, z2, ...]
        return np.array([[res.x, res.y, res.z] for res in landmarks]).flatten()
    else:
        # Si no detecta mano, rellenamos con ceros
        return np.zeros(NUM_LANDMARKS)

def process_videos_for_split(base_video_path, output_filename_prefix):
    
    # Listas para almacenar datos y etiquetas
    sequences, labels = [], []
    
    print(f"\nProcesando videos en la ruta: {base_video_path}")

    with mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5) as hands:

        for action_idx, action in enumerate(ACTIONS):
            # action_path ahora es (ej: data/raw_videos/train/afirmar)
            action_path = os.path.join(base_video_path, action)
            
            if not os.path.exists(action_path):
                print(f"Advertencia: No se encontró la carpeta {action_path}")
                continue

            videos = [f for f in os.listdir(action_path) if f.endswith(('.mp4', '.avi'))]
            
            print(f"  -> Clase '{action}': {len(videos)} videos")

            for video_name in videos:
                cap = cv2.VideoCapture(os.path.join(action_path, video_name))
                frames_buffer = []
                
                # ... (El bucle de procesamiento de frames sigue igual) ...
                
                while cap.isOpened():
                    ret, frame = cap.read()
                    if not ret: break

                    image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    image.flags.writeable = False
                    results = hands.process(image)
                    keypoints = extract_landmarks(results)
                    frames_buffer.append(keypoints)

                cap.release()

                # Lógica de Normalización Temporal
                if len(frames_buffer) == 0: continue
                
                clean_sequence = frames_buffer[:SEQUENCE_LENGTH]
                if len(frames_buffer) < SEQUENCE_LENGTH:
                    padding = [np.zeros(NUM_LANDMARKS)] * (SEQUENCE_LENGTH - len(frames_buffer))
                    clean_sequence.extend(padding)

                sequences.append(clean_sequence)
                labels.append(action_idx)

    # Guardar en disco, manteniendo la separación
    X = np.array(sequences)
    y = np.array(labels)
    
    np.save(os.path.join(PROCESSED_PATH, f'X_{output_filename_prefix}.npy'), X)
    np.save(os.path.join(PROCESSED_PATH, f'y_{output_filename_prefix}.npy'), y)
    print(f"✅ Procesamiento completado. Datos guardados con prefijo '{output_filename_prefix}'.")
    print(f"Forma de X ({output_filename_prefix}): {X.shape}, Forma de y: {y.shape}")


if __name__ == "__main__":
    if not os.path.exists(PROCESSED_PATH):
        os.makedirs(PROCESSED_PATH)
        
    # Procesar el conjunto de entrenamiento
    process_videos_for_split(RAW_TRAIN_PATH, 'train')
    
    # Procesar el conjunto de validación
    process_videos_for_split(RAW_VAL_PATH, 'val')