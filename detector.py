from ultralytics import YOLO
from pathlib import Path
import cv2


class DetectorYOLO:
    """
    Detector de perros y gatos mediante YOLOv8.

    Puede recibir:
        - Ruta de una imagen.
        - Ruta de una carpeta con imágenes.

    Devuelve una lista con toda la información necesaria para las
    siguientes etapas del proyecto.
    """

    def __init__(self,
                 modelo="yolov8n.pt",
                 carpeta_resultados="Resultados"):

        self.modelo = YOLO(modelo)

        self.carpeta_resultados = Path(carpeta_resultados)
        self.carpeta_resultados.mkdir(exist_ok=True)

        self.extensiones = [
            ".jpg",
            ".jpeg",
            ".png",
            ".bmp",
            ".tif",
            ".tiff"
        ]

    # -----------------------------------------------------

    def detectar(self, ruta):

        ruta = Path(ruta)

        # Obtener lista de imágenes

        if ruta.is_file():

            imagenes = [ruta]

        elif ruta.is_dir():

            imagenes = []

            for ext in self.extensiones:

                imagenes.extend(ruta.glob(f"*{ext}"))
                imagenes.extend(ruta.glob(f"*{ext.upper()}"))

            imagenes = sorted(imagenes)

        else:

            raise FileNotFoundError(f"No existe:\n{ruta}")

        resultados_finales = []

        # ==================================================

        for ruta_imagen in imagenes:

            resultado = self.modelo(str(ruta_imagen))[0]

            imagen_original = cv2.imread(str(ruta_imagen))

            if imagen_original is None:
                print(f"No se pudo leer: {ruta_imagen}")
                continue

            imagen_detectada = imagen_original.copy()

            detecciones = []

            # ---------------------------------------------

            for caja in resultado.boxes:

                clase_id = int(caja.cls[0])
                clase = self.modelo.names[clase_id]

                if clase not in ["dog", "cat"]:
                    continue

                x1, y1, x2, y2 = map(int, caja.xyxy[0])

                confianza = float(caja.conf[0])

                recorte = imagen_original[y1:y2, x1:x2].copy()

                if recorte.size == 0:
                    continue

                detecciones.append({

                    "clase": clase,

                    "confianza": confianza,

                    "bbox": (x1, y1, x2, y2),

                    "recorte": recorte

                })

                # Dibujar Bounding Box

                cv2.rectangle(
                    imagen_detectada,
                    (x1, y1),
                    (x2, y2),
                    (0, 255, 0),
                    2
                )

                texto = f"{clase} {confianza:.2f}"

                cv2.putText(
                    imagen_detectada,
                    texto,
                    (x1, max(y1 - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2
                )

            # Guardar imagen con detecciones

            ruta_guardado = (
                self.carpeta_resultados /
                f"{ruta_imagen.stem}_detectada{ruta_imagen.suffix}"
            )

            cv2.imwrite(str(ruta_guardado), imagen_detectada)

            resultados_finales.append({

                "ruta_original": str(ruta_imagen),

                "ruta_resultado": str(ruta_guardado),

                "detecciones": detecciones

            })

        return resultados_finales