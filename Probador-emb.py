import os
import numpy as np
import tensorflow as tf
from sklearn.metrics.pairwise import cosine_similarity

# ==========================
# CONFIGURACIÓN
# ==========================

IMG_HEIGHT = 224
IMG_WIDTH = 224

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    SCRIPT_DIR,
    "perros_gatos_p.keras"
)

# ==========================
# CARGAR MODELO
# ==========================

print("Cargando modelo...")

model = tf.keras.models.load_model(MODEL_PATH)

# Crear modelo que devuelve el embedding
embedding_model = tf.keras.Model(
    inputs=model.input,
    outputs=model.get_layer("embedding").output
)

print("Modelo cargado correctamente.\n")

# ==========================
# FUNCIÓN PARA OBTENER EMBEDDING
# ==========================

def obtener_embedding(ruta_imagen):

    img = tf.keras.utils.load_img(
        ruta_imagen,
        target_size=(IMG_HEIGHT, IMG_WIDTH)
    )

    img = tf.keras.utils.img_to_array(img)

    img = np.expand_dims(img, axis=0)

    embedding = embedding_model.predict(img, verbose=0)

    return embedding

# ==========================
# RUTAS DE IMÁGENES
# ==========================

imagen1 = r"C:\Users\hlfm7\Downloads\Vision\JP_1.jpeg"
imagen2 = r"C:\Users\hlfm7\Downloads\Vision\CN_1.jpeg"

# ==========================
# GENERAR EMBEDDINGS
# ==========================

emb1 = obtener_embedding(imagen1)
emb2 = obtener_embedding(imagen2)

# ==========================
# MOSTRAR INFORMACIÓN
# ==========================

print("========== EMBEDDING 1 ==========")
print("Dimensión:", emb1.shape)
print(emb1[0])

print("\n========== EMBEDDING 2 ==========")
print("Dimensión:", emb2.shape)
print(emb2[0])

# ==========================
# SIMILITUD COSENO
# ==========================

similitud = cosine_similarity(emb1, emb2)

print("\n===============================")
print("SIMILITUD COSENO")
print("===============================")

print(f"Similitud: {similitud[0][0]:.4f}")

# ==========================
# INTERPRETACIÓN
# ==========================

score = similitud[0][0]

if score > 0.90:
    print("Las imágenes son MUY similares.")

elif score > 0.75:
    print("Las imágenes son bastante similares.")

elif score > 0.50:
    print("Las imágenes tienen cierta similitud.")

else:
    print("Las imágenes parecen diferentes.")