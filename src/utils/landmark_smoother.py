# src/utils/landmark_smoother.py
import numpy as np
import cv2

class LandmarkSmoother:
    """
    Clase para suavizar los landmarks de una mano usando un banco de Filtros de Kalman.
    """
    def __init__(self, num_landmarks=21, 
                 state_dims=6, 
                 measurement_dims=3,
                 process_noise_cov=1e-4, 
                 measurement_noise_cov=1e-2):
        """
        Inicializa el suavizador de landmarks.
        
        Args:
            num_landmarks (int): Número de landmarks a seguir (ej. 21 para la mano).
            state_dims (int): Dimensiones del estado [x, y, z, vx, vy, vz].
            measurement_dims (int): Dimensiones de la medición [x, y, z].
            process_noise_cov (float): Covarianza del ruido del proceso (Q).
                                     Controla la incertidumbre del modelo de movimiento.
            measurement_noise_cov (float): Covarianza del ruido de la medición (R).
                                         Controla cuánto confiamos en la medición de MediaPipe.
        """
        self.num_landmarks = num_landmarks
        self.state_dims = state_dims
        self.measurement_dims = measurement_dims
        self.process_noise_cov = process_noise_cov
        self.measurement_noise_cov = measurement_noise_cov

        self.filters = [self._create_kalman_filter() for _ in range(num_landmarks)]
        self.initialized = False

    def _create_kalman_filter(self):
        """Crea y configura una instancia de cv2.KalmanFilter."""
        kalman = cv2.KalmanFilter(self.state_dims, self.measurement_dims)
        
        # [x, y, z, vx, vy, vz]'
        # Matriz de Transición (A): Cómo el estado evoluciona de t-1 a t
        # x_t = x_{t-1} + vx_{t-1} * dt (asumimos dt=1 frame)
        kalman.transitionMatrix = np.array([
            [1, 0, 0, 1, 0, 0],
            [0, 1, 0, 0, 1, 0],
            [0, 0, 1, 0, 0, 1],
            [0, 0, 0, 1, 0, 0],
            [0, 0, 0, 0, 1, 0],
            [0, 0, 0, 0, 0, 1]
        ], dtype=np.float32)

        # Matriz de Medición (H): Cómo el estado se mapea a una medición
        # Solo medimos la posición (x, y, z)
        kalman.measurementMatrix = np.array([
            [1, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0, 0],
            [0, 0, 1, 0, 0, 0]
        ], dtype=np.float32)

        # Covarianza del Ruido del Proceso (Q)
        kalman.processNoiseCov = np.eye(self.state_dims, dtype=np.float32) * self.process_noise_cov

        # Covarianza del Ruido de la Medición (R)
        kalman.measurementNoiseCov = np.eye(self.measurement_dims, dtype=np.float32) * self.measurement_noise_cov

        # Covarianza del Error a Posteriori (P)
        kalman.errorCovPost = np.eye(self.state_dims, dtype=np.float32) * 1

        return kalman

    def __call__(self, landmarks):
        """
        Suaviza una serie de landmarks.
        
        Args:
            landmarks (np.array): Array de landmarks con forma (num_landmarks, 3).
        
        Returns:
            np.array: Array de landmarks suavizados con la misma forma.
        """
        # Si MediaPipe no detecta nada, landmarks puede ser None o un array de ceros.
        if landmarks is None or not np.any(landmarks):
            return np.zeros((self.num_landmarks, 3), dtype=np.float32)

        if not self.initialized:
            # Inicializar el estado de cada filtro con la primera medición
            for i in range(self.num_landmarks):
                self.filters[i].statePost = np.array([
                    landmarks[i, 0], landmarks[i, 1], landmarks[i, 2], 
                    0, 0, 0
                ], dtype=np.float32)
            self.initialized = True
            return landmarks
        
        smoothed_landmarks = np.zeros_like(landmarks)
        
        for i in range(self.num_landmarks):
            # Predecir el siguiente estado
            self.filters[i].predict()
            
            # Corregir la predicción con la nueva medición
            measurement = landmarks[i, :].astype(np.float32)
            self.filters[i].correct(measurement)
            
            # Guardar el estado corregido (solo la posición)
            smoothed_landmarks[i, :] = self.filters[i].statePost[0:3]
            
        return smoothed_landmarks
