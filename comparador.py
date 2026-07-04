import numpy as np


class ComparadorEmbeddings:
    """
    Compara un embedding de referencia con una lista de embeddings
    utilizando Similaridad Coseno.
    """

    @staticmethod
    def similitud_coseno(embedding1, embedding2):
        """
        Calcula la similaridad coseno entre dos embeddings.

        Retorna un valor entre -1 y 1.
        """

        emb1 = np.asarray(embedding1).flatten()
        emb2 = np.asarray(embedding2).flatten()

        norma1 = np.linalg.norm(emb1)
        norma2 = np.linalg.norm(emb2)

        if norma1 == 0 or norma2 == 0:
            return 0.0

        similitud = np.dot(emb1, emb2) / (norma1 * norma2)

        return float(similitud)

    # ---------------------------------------------------------

    def comparar(self,
                 embedding_referencia,
                 embeddings_detecciones):
        """
        Compara el embedding de referencia con todas las detecciones.

        Parámetros
        ----------
        embedding_referencia : ndarray

        embeddings_detecciones : list

        Retorna
        -------
        Lista ordenada por similitud.
        """

        ranking = []

        for deteccion in embeddings_detecciones:

            similitud = self.similitud_coseno(
                embedding_referencia,
                deteccion["embedding"]
            )

            ranking.append({

                "imagen": deteccion["imagen"],

                "ruta_resultado": deteccion["ruta_resultado"],

                "clase": deteccion["clase"],

                "confianza": deteccion["confianza"],

                "bbox": deteccion["bbox"],

                "similitud": similitud

            })

        ranking.sort(
            key=lambda x: x["similitud"],
            reverse=True
        )

        return ranking

    # ---------------------------------------------------------

    def mostrar_ranking(self, ranking):
        """
        Muestra el ranking de similitud por consola.
        """

        print("\n" + "=" * 60)
        print("        RANKING DE COINCIDENCIAS")
        print("=" * 60)

        if len(ranking) == 0:
            print("\nNo se encontraron detecciones.")
            return

        for i, resultado in enumerate(ranking, start=1):

            print(f"\n#{i}")

            print(f"Imagen      : {resultado['imagen']}")

            print(f"Clase       : {resultado['clase']}")

            print(f"Confianza   : {resultado['confianza']:.2f}")

            print(f"Similitud   : {resultado['similitud']:.4f}")

            print(f"BBox        : {resultado['bbox']}")

            print("-" * 60)