# src/utils/visualization.py
import cv2
import numpy as np

def draw_styled_landmarks(image, results, mp_hands, mp_drawing):
    """
    Dibuja los landmarks de la mano con un estilo personalizado 
    (puntos y conexiones con colores específicos).
    """
    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_drawing.draw_landmarks(
                image, 
                hand_landmarks, 
                mp_hands.HAND_CONNECTIONS,
                mp_drawing.DrawingSpec(color=(121, 22, 76), thickness=2, circle_radius=4), # Color de las líneas
                mp_drawing.DrawingSpec(color=(250, 44, 250), thickness=2, circle_radius=2) # Color de los puntos
            )

def prob_viz(res, actions, input_frame, colors):
    """
    Visualiza las probabilidades de predicción como barras dinámicas en la pantalla.
    """
    output_frame = input_frame.copy()
    for num, prob in enumerate(res):
        # Asegurarse de que no se salga del índice de colores si hay muchas clases
        color = colors[num % len(colors)]
        
        # Dibujar rectángulo de fondo (barra)
        cv2.rectangle(output_frame, (0, 60 + num * 40), (int(prob * 100), 90 + num * 40), color, -1)
        
        # Escribir texto de la clase
        cv2.putText(output_frame, actions[num], (0, 85 + num * 40), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)
        
    return output_frame