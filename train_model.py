import numpy as np
import os
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from tensorflow.keras.callbacks import ModelCheckpoint

# --- CONFIGURATION ---
DATA_PATH = os.path.join('MP_Data') 
actions = np.array(['Hello', 'Thanks', 'Bye'])
no_sequences = 30
sequence_length = 30

# --- 1. LOAD DATA ---
label_map = {label:num for num, label in enumerate(actions)}
sequences, labels = [], []

print("Loading data...")
try:
    for action in actions:
        for sequence in range(no_sequences):
            window = []
            for frame_num in range(sequence_length):
                res = np.load(os.path.join(DATA_PATH, action, str(sequence), "{}.npy".format(frame_num)))
                window.append(res)
            sequences.append(window)
            labels.append(label_map[action])
except Exception as e:
    print(f"CRITICAL ERROR LOADING DATA: {e}")
    print("Did you delete MP_Data? You might need to re-record if the folder is empty.")
    exit()

print(f"Data Loaded! Found {len(sequences)} sequences.")

X = np.array(sequences)
y = to_categorical(labels).astype(int)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.05)

# --- 2. BUILD MODEL ---
model = Sequential()
model.add(LSTM(64, return_sequences=True, activation='relu', input_shape=(30,1662)))
model.add(LSTM(128, return_sequences=True, activation='relu'))
model.add(LSTM(64, return_sequences=False, activation='relu'))
model.add(Dense(64, activation='relu'))
model.add(Dense(32, activation='relu'))
model.add(Dense(actions.shape[0], activation='softmax'))

model.compile(optimizer='Adam', loss='categorical_crossentropy', metrics=['categorical_accuracy'])

# --- 3. THE SAFETY NET ---
# This checkpoint saves ONLY when the model improves.
# If the model crashes later, this file stays perfect.
checkpoint = ModelCheckpoint('action.h5', monitor='categorical_accuracy', verbose=1, save_best_only=True, mode='max')

print("Starting training...")
# Train for fewer epochs since we know it peaks early
model.fit(X_train, y_train, epochs=200, callbacks=[checkpoint])

print("Training finished.") 
print("The file 'action.h5' contains the BEST version (probably from Epoch 40-50).")