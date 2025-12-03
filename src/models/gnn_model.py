# src/models/gnn_model.py (OPTIMIZADO)
import tensorflow as tf
from tensorflow.keras import layers, models
import numpy as np

# 1. Definición de la Matriz de Adyacencia (Sin cambios)
def get_adjacency_matrix():
    A = np.zeros((21, 21), dtype=np.float32)
    bones = [
        (0,1), (1,2), (2,3), (3,4),       # Pulgar
        (0,5), (5,6), (6,7), (7,8),       # Índice
        (5,9), # Conexión Índice-Medio (mejora la estructura)
        (0,9), (9,10), (10,11), (11,12),  # Medio
        (9,13), # Conexión Medio-Anular
        (0,13), (13,14), (14,15), (15,16),# Anular
        (13,17), # Conexión Anular-Meñique
        (0,17), (17,18), (18,19), (19,20) # Meñique
    ]
    for i, j in bones:
        A[i, j] = 1.0
        A[j, i] = 1.0 
    np.fill_diagonal(A, 1.0)
    D = np.sum(A, axis=1)
    D_inv_sqrt = np.power(D, -0.5)
    D_inv_sqrt[np.isinf(D_inv_sqrt)] = 0.
    D_mat_inv_sqrt = np.diag(D_inv_sqrt)
    return np.dot(np.dot(D_mat_inv_sqrt, A), D_mat_inv_sqrt)

# 2. Capa de Convolución de Grafo (Sin cambios en la lógica, solo en get_config para robustez)
class GraphConvLayer(layers.Layer):
    def __init__(self, output_dim, adj_matrix, **kwargs):
        super().__init__(**kwargs)
        self.output_dim = output_dim
        self.adj_matrix = tf.constant(adj_matrix, dtype=tf.float32)

    def build(self, input_shape):
        self.kernel = self.add_weight(name='kernel',
                                      shape=(input_shape[-1], self.output_dim),
                                      initializer='glorot_uniform',
                                      trainable=True)

    def call(self, inputs):
        x_w = tf.matmul(inputs, self.kernel) 
        output = tf.einsum('nm,btmc->btnc', self.adj_matrix, x_w)
        return tf.nn.relu(output)

    def get_config(self):
        config = super().get_config()
        if hasattr(self.adj_matrix, 'numpy'):
            adj_list = self.adj_matrix.numpy().tolist()
        else:
            adj_list = np.array(self.adj_matrix).tolist()
        config.update({
            "output_dim": self.output_dim,
            "adj_matrix": adj_list
        })
        return config

# 3. Construcción del Modelo Híbrido ST-GCN (ARQUITECTURA MEJORADA)
def build_gnn_model(input_shape, num_actions):
    """
    Construye un modelo ST-GCN (Spatial-Temporal Graph Convolutional Network)
    con mayor profundidad para una mejor captura de patrones.
    """
    inputs = layers.Input(shape=input_shape)
    
    # Reshape para formato de grafo: (Batch, Time, Nodos, Features)
    # input_shape[0] = SEQUENCE_LENGTH
    x = layers.Reshape((input_shape[0], 21, 3))(inputs)
    
    A = get_adjacency_matrix()
    
    # --- BLOQUE ESPACIAL (GCN) MÁS PROFUNDO ---
    # Se extraen características espaciales de la estructura de la mano frame a frame.
    x = GraphConvLayer(64, A)(x) 
    x = layers.Dropout(0.3)(x)
    x = GraphConvLayer(64, A)(x)
    x = layers.Dropout(0.3)(x)
    x = GraphConvLayer(128, A)(x)
    x = layers.Dropout(0.3)(x)
    
    # Se aplanan los nodos y sus características para la capa temporal.
    # La forma de salida es (Batch, Time, Nodos * Features)
    x = layers.Reshape((input_shape[0], -1))(x)
    
    # --- BLOQUE TEMPORAL (LSTM) MÁS PROFUNDO ---
    # La primera LSTM procesa la secuencia y la pasa a la siguiente.
    x = layers.LSTM(128, return_sequences=True)(x)
    x = layers.Dropout(0.3)(x)
    # La segunda LSTM recibe la secuencia procesada y emite una sola salida.
    x = layers.LSTM(64, return_sequences=False)(x)
    x = layers.Dropout(0.3)(x)
    
    # --- BLOQUE CLASIFICADOR ---
    x = layers.Dense(64, activation='relu')(x)
    outputs = layers.Dense(num_actions, activation='softmax')(x)
    
    model = models.Model(inputs=inputs, outputs=outputs, name="Optimized_ST_GCN_Model")
    
    model.compile(optimizer='adam', 
                  loss='categorical_crossentropy', 
                  metrics=['categorical_accuracy'])
    
    return model