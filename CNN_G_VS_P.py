import os
import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk

import tensorflow as tf
from keras import layers, models
import matplotlib.pyplot as plt
import numpy as np

# ==========================
# CONFIGURACIÓN
# ==========================

DATASET_PATH = r"C:\Users\hlfm7\OneDrive\Documentos\UTP\Quinto año\Primer Semestre\Visión Artifical\Labs\Codigos\datasetv1" \


IMG_HEIGHT = 224
IMG_WIDTH = 224

BATCH_SIZE = 32
EPOCHS = 8

# Ruta donde está este archivo .py
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    SCRIPT_DIR,
    "perros_gatos_p.keras"
)

CLASSES_PATH = os.path.join(
    SCRIPT_DIR,
    "clases.txt"
)

# ==========================
# CARGAR DATASET
# ==========================

train_ds = tf.keras.utils.image_dataset_from_directory(
    DATASET_PATH,
    validation_split=0.2,
    subset="training",
    seed=123,
    image_size=(IMG_HEIGHT, IMG_WIDTH),
    batch_size=BATCH_SIZE
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    DATASET_PATH,
    validation_split=0.2,
    subset="validation",
    seed=123,
    image_size=(IMG_HEIGHT, IMG_WIDTH),
    batch_size=BATCH_SIZE
)

class_names = train_ds.class_names
num_classes = len(class_names)

print("\nClases encontradas:")
print(class_names)

print(f"\nNúmero de clases: {num_classes}")

# Guardar nombres de clases

with open(CLASSES_PATH, "w", encoding="utf-8") as f:
    for clase in class_names:
        f.write(clase + "\n")

# ==========================
# OPTIMIZACIÓN
# ==========================

AUTOTUNE = tf.data.AUTOTUNE

train_ds = train_ds.cache().shuffle(1000).prefetch(AUTOTUNE)
val_ds = val_ds.cache().prefetch(AUTOTUNE)

# ==========================
# DATA AUGMENTATION
# ==========================

data_augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.1),
    layers.RandomZoom(0.1),
])

# ==========================
# MODELO PREENTRENADO
# ==========================

base_model = tf.keras.applications.MobileNetV2(
    input_shape=(IMG_HEIGHT, IMG_WIDTH, 3),
    include_top=False,
    weights="imagenet"
)

base_model.trainable = False
# ==========================
# CREAR MODELO (FEATURE EXTRACTOR)
# ==========================

inputs = tf.keras.Input(shape=(IMG_HEIGHT, IMG_WIDTH, 3))

x = data_augmentation(inputs)

x = layers.Rescaling(
    1.0 / 127.5,
    offset=-1
)(x)

x = base_model(x, training=False)

x = layers.GlobalAveragePooling2D()(x)

# --------------------------
# Cabeza del modelo
# --------------------------

x = layers.Dense(
    512,
    activation="relu"
)(x)

x = layers.Dropout(0.4)(x)

x = layers.Dense(
    256,
    activation="relu"
)(x)

x = layers.Dropout(0.3)(x)

# --------------------------
# Embedding
# --------------------------

embedding = layers.Dense(
    128,
    activation=None,
    name="embedding"
)(x)

# --------------------------
# Clasificador
# --------------------------

outputs = layers.Dense(
    num_classes,
    activation="softmax",
    name="classifier"
)(embedding)

model = tf.keras.Model(
    inputs=inputs,
    outputs=outputs
)

# ==========================
# COMPILAR
# ==========================

model.compile(
    optimizer="adam",
    loss=tf.keras.losses.SparseCategoricalCrossentropy(),
    metrics=["accuracy"]
)

# ==========================
# RESUMEN
# ==========================

model.summary()

# ==========================
# CHECKPOINT
# ==========================

checkpoint = tf.keras.callbacks.ModelCheckpoint(
    MODEL_PATH,
    monitor="val_accuracy",
    save_best_only=True,
    verbose=1
)

# ==========================
# ENTRENAR
# ==========================

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=[checkpoint]
)

# ==========================
# EVALUAR
# ==========================

loss, accuracy = model.evaluate(val_ds)

print(f"\nAccuracy final: {accuracy:.4f}")

# ==========================
# GUARDAR MODELO FINAL
# ==========================

model.save(MODEL_PATH)

print("\nModelo guardado en:")
print(MODEL_PATH)

# ==========================
# CREAR EXTRACTOR DE EMBEDDINGS
# ==========================

embedding_model = tf.keras.Model(
    inputs=model.input,
    outputs=model.get_layer("embedding").output
)

EMBEDDING_MODEL_PATH = os.path.join(
    SCRIPT_DIR,
    "embedding_model.keras"
)

embedding_model.save(EMBEDDING_MODEL_PATH)

print("\nExtractor de características guardado en:")
print(EMBEDDING_MODEL_PATH)

# ==========================
# EXPORTACIÓN DEL EMBEDDING
# ==========================

def obtener_embedding(image_path):
    """
    Recibe la ruta de una imagen y devuelve
    únicamente el embedding generado por la CNN.

    Parámetro:
        image_path (str)

    Retorna:
        numpy.ndarray de tamaño (128,)
    """

    # Cargar imagen
    img = tf.keras.utils.load_img(
        image_path,
        target_size=(IMG_HEIGHT, IMG_WIDTH)
    )

    # Convertir a arreglo
    img = tf.keras.utils.img_to_array(img)

    # Agregar dimensión del batch
    img = np.expand_dims(img, axis=0)

    # Obtener embedding
    embedding = embedding_model.predict(img, verbose=0)

    # Eliminar dimensión del batch
    embedding = embedding.squeeze()

    return embedding

# ==========================
# GRÁFICAS
# ==========================

acc = history.history["accuracy"]
val_acc = history.history["val_accuracy"]

loss_hist = history.history["loss"]
val_loss = history.history["val_loss"]

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(acc)
plt.plot(val_acc)
plt.title("Accuracy")
plt.legend(["Train", "Validation"])

plt.subplot(1, 2, 2)
plt.plot(loss_hist)
plt.plot(val_loss)
plt.title("Loss")
plt.legend(["Train", "Validation"])

plt.show()



