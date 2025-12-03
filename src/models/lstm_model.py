# src/models/lstm_model.py
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.optimizers import Adam

def build_model(input_shape, num_actions):
    model = Sequential()
    
    # Capa 1: LSTM
    # return_sequences=True porque la siguiente capa también es LSTM
    model.add(LSTM(64, return_sequences=True, activation='relu', input_shape=input_shape))
    model.add(Dropout(0.2)) # Ayuda a prevenir overfitting

    # Capa 2: LSTM
    # return_sequences=False porque la siguiente es una capa densa
    model.add(LSTM(128, return_sequences=False, activation='relu'))
    model.add(Dropout(0.2))

    # Capa 3: Fully Connected (Densa)
    model.add(Dense(64, activation='relu'))

    # Capa de Salida: Softmax para clasificación multiclase
    model.add(Dense(num_actions, activation='softmax'))

    optimizer = Adam(learning_rate=0.001)
    model.compile(optimizer=optimizer, loss='categorical_crossentropy', metrics=['categorical_accuracy'])
    
    return model