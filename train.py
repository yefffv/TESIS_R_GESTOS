# train.py
import os
import tensorflow as tf
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping

# Importar configuración y utilidades
from src.config import *
from src.utils.data_loader import DataLoader

# Importar las arquitecturas de modelos
from src.models.lstm_model import build_model as build_lstm
from src.models.gnn_model import build_gnn_model as build_gnn

# --- CONFIGURACIÓN DE ENTRENAMIENTO ---
# Cambia esto a 'gnn' para usar el modelo de grafos, o 'lstm' para el clásico
MODEL_TYPE = 'gnn' 
# --------------------------------------

def train():
    # 1. Instanciar el cargador de datos
    # NOTA: Pasamos len(ACTIONS) para el One-Hot Encoding correcto
    loader = DataLoader(PROCESSED_PATH, num_actions=len(ACTIONS))

    # 2. Cargar y Preprocesar (Carga los 4 archivos y hace One-Hot Encoding)
    try:
        print("🔄 Cargando y preprocesando datos (Train y Val)...")
        data = loader.load_data()
        X_train, X_val, y_train, y_val = loader.preprocess_data(data)
        
        print(f"✅ Datos cargados. Train shape: {X_train.shape}, Val shape: {X_val.shape}")
    except FileNotFoundError as e:
        print(f"❌ Error: {e}")
        return
    except Exception as e:
        print(f"❌ Error inesperado cargando datos: {e}")
        return

    # 3. Construir el Modelo seleccionado
    input_shape = (SEQUENCE_LENGTH, NUM_LANDMARKS)
    num_actions = len(ACTIONS)

    if MODEL_TYPE == 'gnn':
        print(f"🏗️ Construyendo modelo GNN (Graph Neural Network)...")
        # Es NECESARIO que el archivo gnn_model.py esté en la carpeta src/models/
        model = build_gnn(input_shape, num_actions)
    else:
        print(f"🏗️ Construyendo modelo LSTM (Recurrente)...")
        model = build_lstm(input_shape, num_actions)
    
    model.summary()

    # 4. Configurar Callbacks
    if not os.path.exists(MODELS_PATH): 
        os.makedirs(MODELS_PATH)
    
    model_filename = f'best_model_{MODEL_TYPE}.keras'

    checkpoint = ModelCheckpoint(
        os.path.join(MODELS_PATH, model_filename), 
        monitor='val_categorical_accuracy', 
        save_best_only=True, 
        mode='max',
        verbose=1
    )
    
    early_stop = EarlyStopping(
        monitor='val_loss', 
        patience=10, 
        restore_best_weights=True,
        verbose=1
    )

    # 5. Entrenar
    print("🚀 Iniciando entrenamiento...")
    model.fit(
        X_train, y_train,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        validation_data=(X_val, y_val), # Usamos el conjunto de VALIDACIÓN dedicado
        callbacks=[checkpoint, early_stop]
    )
    
    print(f"✅ Entrenamiento finalizado. Mejor modelo guardado como: {model_filename}")

if __name__ == "__main__":
    train()