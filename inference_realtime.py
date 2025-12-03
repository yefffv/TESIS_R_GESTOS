import cv2
import numpy as np
import mediapipe as mp
import tensorflow as tf
import os

# Importaciones del proyecto
from src.config import *
from src.utils.visualization import draw_styled_landmarks
# Importante: Necesitamos la clase de la capa para cargar el modelo GNN correctamente
from src.models.gnn_model import GraphConvLayer 
# Importación del nuevo suavizador de landmarks
from src.utils.landmark_smoother import LandmarkSmoother

# --- CONFIGURACIÓN ---
MODEL_TYPE = 'gnn' 
# ---------------------

# Cargar el modelo
model_filename = f'best_model_{MODEL_TYPE}.keras'
model_path = os.path.join(MODELS_PATH, model_filename)

print(f"🔄 Intentando cargar: {model_path}")

try:
    custom_objects = {'GraphConvLayer': GraphConvLayer} if MODEL_TYPE == 'gnn' else {}
    model = tf.keras.models.load_model(model_path, custom_objects=custom_objects)
    print("✅ Modelo cargado exitosamente.")
except Exception as e:
    print(f"❌ Error cargando el modelo: {e}")
    exit()

# Inicializar MediaPipe
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

# --- Inicializar el suavizador de landmarks ---
landmark_smoother = LandmarkSmoother(
    num_landmarks=21,
    measurement_noise_cov=1e-3, # Confianza media en la medición de MediaPipe
    process_noise_cov=1e-4      # Confianza alta en nuestro modelo de movimiento
)

# Variables de control
sequence = []
sentence = []
predictions = []
threshold = 0.8 

cap = cv2.VideoCapture(0)

# Función auxiliar para dibujar la interfaz (SIMPLIFICADA)
def draw_interface(image, current_action, confidence):
    # Ya no dibujamos la historia en pantalla, solo el estado actual
    
    # 1. Panel de Estado Actual (Gesto + Precisión)
    # Fondo para el estado actual
    cv2.rectangle(image, (0, 0), (300, 85), (255, 255, 255), -1) # Caja blanca esquina superior izq
    
    # Color dinámico según confianza
    if confidence > 0.8:
        status_color = (0, 128, 0) # Verde
    elif confidence > 0.5:
        status_color = (0, 165, 255) # Naranja
    else:
        status_color = (0, 0, 255) # Rojo

    # Nombre del Gesto Actual
    text_action = f"Gesto: {current_action}"
    cv2.putText(image, text_action, (10, 30), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2, cv2.LINE_AA)
    
    # Porcentaje de Precisión
    text_conf = f"Precision: {confidence*100:.1f}%"
    cv2.putText(image, text_conf, (10, 60), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2, cv2.LINE_AA)

    # 2. Barra de carga de confianza (Visual)
    bar_width = 280
    current_bar_width = int(bar_width * confidence)
    cv2.rectangle(image, (10, 70), (10 + bar_width, 75), (200, 200, 200), -1) 
    cv2.rectangle(image, (10, 70), (10 + current_bar_width, 75), status_color, -1)


with mp_hands.Hands(
    min_detection_confidence=0.5, 
    min_tracking_confidence=0.5) as hands:
    
    print("\n--- INICIO DE DETECCIÓN EN TIEMPO REAL ---")
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break

        # Preprocesamiento
        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image.flags.writeable = False
        results = hands.process(image)
        image.flags.writeable = True
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        # Variables para la interfaz
        current_action_name = "..."
        current_confidence = 0.0

        if results.multi_hand_landmarks:
            draw_styled_landmarks(image, results, mp_hands, mp_drawing)
            
            # --- Integración del Filtro de Kalman ---
            # 1. Extraer landmarks en el formato correcto (21, 3)
            landmarks_raw = np.array([[res.x, res.y, res.z] for res in results.multi_hand_landmarks[0].landmark])
            
            # 2. Suavizar los landmarks
            landmarks_smoothed = landmark_smoother(landmarks_raw)
            
            # 3. Aplanar los landmarks suavizados para la secuencia del modelo
            keypoints = landmarks_smoothed.flatten()
            
            sequence.append(keypoints)
            sequence = sequence[-SEQUENCE_LENGTH:]

            if len(sequence) == SEQUENCE_LENGTH:
                res = model.predict(np.expand_dims(sequence, axis=0), verbose=0)[0]
                best_class_idx = np.argmax(res)
                current_confidence = res[best_class_idx]
                current_action_name = ACTIONS[best_class_idx]

                predictions.append(best_class_idx)

                # Lógica de estabilización y LOG EN CONSOLA
                if np.unique(predictions[-10:])[0] == best_class_idx: 
                    if current_confidence > threshold: 
                        
                        # Verificamos si es un gesto nuevo para agregarlo a la historia
                        gesto_nuevo = False
                        if len(sentence) > 0: 
                            if current_action_name != sentence[-1]:
                                sentence.append(current_action_name)
                                gesto_nuevo = True
                        else:
                            sentence.append(current_action_name)
                            gesto_nuevo = True
                        
                        # Limitar historia a 5 gestos
                        if len(sentence) > 5: 
                            sentence = sentence[-5:]
                            
                        # --- IMPRIMIR EN CONSOLA SOLO SI ES GESTO NUEVO CONFIRMADO ---
                        if gesto_nuevo:
                            print(f"✅ GESTO DETECTADO: {current_action_name.upper()} "
                                  f"| Precisión: {current_confidence*100:.2f}% "
                                  f"| Historial: {sentence}")
        else:
            # Si no se detecta mano, podemos resetear el estado del suavizador (opcional)
            landmark_smoother.initialized = False

        # Dibujar interfaz limpia
        draw_interface(image, current_action_name, current_confidence)

        cv2.imshow('Sistema de Reconocimiento de Gestos', image)

        if cv2.waitKey(10) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()