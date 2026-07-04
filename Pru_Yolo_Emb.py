from detector import DetectorYOLO
from Yoloemb import GeneradorEmbeddings

YOLO_MODEL = "yolov8n.pt"

EMBEDDING_MODEL = r"C:\Users\hlfm7\OneDrive\Documentos\UTP\Quinto año\Primer Semestre\Visión Artifical\Labs\Codigos\Proyecto\embedding_model.keras"

CARPETA = r"C:\Users\hlfm7\OneDrive\Documentos\UTP\Quinto año\Primer Semestre\Visión Artifical\Labs\Codigos\Proyecto\Ima_Prue"


detector = DetectorYOLO(modelo=YOLO_MODEL)
extractor = GeneradorEmbeddings(EMBEDDING_MODEL)

# Detectar
detecciones = detector.detectar(CARPETA)

# FILTRO CRÍTICO: elimina detecciones inválidas
detecciones = [
    d for d in detecciones
    if d.get("imagen") is not None
]

# Obtener embeddings
resultados = extractor.procesar(detecciones)

print()
print("=" * 70)
print("TOTAL DETECCIONES:", len(resultados))
print("=" * 70)

for i, r in enumerate(resultados):

    # seguridad contra crashes
    embedding = r.get("embedding", [])

    print()
    print(f"Detección {i+1}")

    print("Imagen:", r.get("imagen"))
    print("Clase:", r.get("clase"))
    print("Confianza:", round(r.get("confianza", 0), 3))
    print("Bounding Box:", r.get("bbox"))
    print("Embedding:", embedding[:10], "...")
    print("Dimensión:", len(embedding))