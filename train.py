import os
import numpy as np
import pandas as pd
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, GRU, Dense, Dropout

# Path to extracted features
data_dir = "extracted_features"

sequences, labels = [], []
label_map = {}  # Map class names to integers
current_label = 0

# Traverse class folders
for label in os.listdir(data_dir):
    label_dir = os.path.join(data_dir, label)
    if not os.path.isdir(label_dir):
        continue  # skip files directly under data_dir

    # Assign numeric id if new label
    if label not in label_map:
        label_map[label] = current_label
        current_label += 1

    for file in os.listdir(label_dir):
        if file.endswith(".csv"):
            file_path = os.path.join(label_dir, file)
            df = pd.read_csv(file_path)

            sequences.append(df.values)   # sequence of landmarks
            labels.append(label_map[label])

# Convert to numpy arrays
X = np.array(sequences, dtype=object)  # ragged sequences
y = to_categorical(labels)

# Pad sequences (make same length)
from tensorflow.keras.preprocessing.sequence import pad_sequences
X = pad_sequences(X, padding="post", dtype="float32")

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# --- LSTM Model ---
lstm_model = Sequential([
    LSTM(128, return_sequences=True, input_shape=(X.shape[1], X.shape[2])),
    Dropout(0.3),
    LSTM(64),
    Dropout(0.3),
    Dense(64, activation="relu"),
    Dense(y.shape[1], activation="softmax")
])

lstm_model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
print("Training LSTM model...")
if len(X_train) > 1:
    lstm_model.fit(X_train, y_train, epochs=20, batch_size=16, validation_split=0.2)
else:
    print("Not enough samples for validation split, training without validation...")
    lstm_model.fit(X_train, y_train, epochs=20, batch_size=1)

# Evaluate
loss, acc = lstm_model.evaluate(X_test, y_test)
print(f"LSTM Test Accuracy: {acc:.4f}")

# --- GRU Model ---
gru_model = Sequential([
    GRU(128, return_sequences=True, input_shape=(X.shape[1], X.shape[2])),
    Dropout(0.3),
    GRU(64),
    Dropout(0.3),
    Dense(64, activation="relu"),
    Dense(y.shape[1], activation="softmax")
])

gru_model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
print("Training GRU model...")
if len(X_train) > 1:
    gru_model.fit(X_train, y_train, epochs=20, batch_size=16, validation_split=0.2)
else:
    print("Not enough samples for validation split, training without validation...")
    gru_model.fit(X_train, y_train, epochs=20, batch_size=1)

# Evaluate
loss, acc = gru_model.evaluate(X_test, y_test)
print(f"GRU Test Accuracy: {acc:.4f}")
