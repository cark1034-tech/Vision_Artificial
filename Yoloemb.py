import cv2
import numpy as np
import tensorflow as tf


class GeneradorEmbeddings:
    """
    Genera embeddings utilizando el modelo entrenado.

    Puede:
        - Obtener el embedding de una imagen completa (referencia).
        - Obtener los embeddings de todos los recortes generados por YOLO.
    """

    def __init__(self,
                 embedding_model_path,
                 img_size=(224, 224)):

        self.model = tf.keras.models.load_model(
            embedding_model_path
        )

        self.img_size = img_size

    # ---------------------------------------------------------
    # Preprocesamiento
    # ---------------------------------------------------------

    def _preprocesar(self, imagen_bgr):

        imagen_rgb = cv2.cvtColor(
            imagen_bgr,
            cv2.COLOR_BGR2RGB
        )

        imagen_rgb = cv2.resize(
            imagen_rgb,
            self.img_size
        )

        imagen_rgb = imagen_rgb.astype(np.float32)

        imagen_rgb = np.expand_dims(
            imagen_rgb,
            axis=0
        )

        return imagen_rgb

    # ---------------------------------------------------------
    # Embedding desde una imagen en memoria
    # ---------------------------------------------------------

    def obtener_embedding(self, imagen_bgr):

        imagen = self._preprocesar(imagen_bgr)

        embedding = self.model.predict(
            imagen,
            verbose=0
        )

        return embedding.squeeze()

    # ---------------------------------------------------------
    # Embedding desde una imagen en disco
    # ---------------------------------------------------------

    def embedding_desde_imagen(self, ruta_imagen):

        imagen = cv2.imread(ruta_imagen)

        if imagen is None:
            raise ValueError(
                f"No se pudo leer la imagen:\n{ruta_imagen}"
            )

        return self.obtener_embedding(imagen)

    # ---------------------------------------------------------
    # Procesar resultados de YOLO
    # ---------------------------------------------------------

    def procesar(self, resultados_yolo):

        resultados = []

        for imagen_info in resultados_yolo:

            ruta_original = imagen_info["ruta_original"]

            ruta_resultado = imagen_info["ruta_resultado"]

            for deteccion in imagen_info["detecciones"]:

                recorte = deteccion["recorte"]

                embedding = self.obtener_embedding(recorte)

                resultados.append({

                    "imagen": ruta_original,

                    "ruta_resultado": ruta_resultado,

                    "clase": deteccion["clase"],

                    "confianza": deteccion["confianza"],

                    "bbox": deteccion["bbox"],

                    "embedding": embedding

                })

        return resultados