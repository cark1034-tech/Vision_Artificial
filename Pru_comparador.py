from detector import DetectorYOLO
from Yoloemb import GeneradorEmbeddings
from comparador import ComparadorEmbeddings

from pathlib import Path
import shutil

# ==========================================================
# CONFIGURACIÓN
# ==========================================================

MODELO_YOLO = "yolov8n.pt"

MODELO_EMBEDDING = r"C:\Users\hlfm7\OneDrive\Documentos\UTP\Quinto año\Primer Semestre\Visión Artifical\Labs\Codigos\Proyecto\embedding_model.keras"

IMAGEN_REFERENCIA = r"C:\Users\hlfm7\OneDrive\Documentos\UTP\Quinto año\Primer Semestre\Visión Artifical\Proyecto\1.jpeg"

CARPETA_IMAGENES = r"C:\Users\hlfm7\OneDrive\Documentos\UTP\Quinto año\Primer Semestre\Visión Artifical\Labs\Codigos\Proyecto\Ima_Prue"

# ==========================================================
# Crear objetos
# ==========================================================

print("\nCargando modelos...\n")

detector = DetectorYOLO(
    modelo=MODELO_YOLO
)

generador = GeneradorEmbeddings(
    embedding_model_path=MODELO_EMBEDDING
)

comparador = ComparadorEmbeddings()

# ==========================================================
# Embedding de referencia
# ==========================================================

print("Generando embedding de referencia...")

embedding_referencia = generador.embedding_desde_imagen(
    IMAGEN_REFERENCIA
)

print("✓ Embedding generado.\n")

# ==========================================================
# Detección con YOLO
# ==========================================================

print("Detectando mascotas...\n")

resultados_detector = detector.detectar(
    CARPETA_IMAGENES
)

# ==========================================================
# Generación de embeddings
# ==========================================================

print("Generando embeddings de las detecciones...\n")

embeddings = generador.procesar(
    resultados_detector
)

print(f"Se generaron {len(embeddings)} embeddings.\n")

# ==========================================================
# Comparación
# ==========================================================

print("Comparando embeddings...\n")

ranking = comparador.comparar(
    embedding_referencia,
    embeddings
)

# ==========================================================
# Mostrar ranking
# ==========================================================

comparador.mostrar_ranking(ranking)

# ==========================================================
# Guardar ranking de imágenes
# ==========================================================

carpeta_ranking = Path(
    r"C:\Users\hlfm7\OneDrive\Documentos\UTP\Quinto año\Primer Semestre\Visión Artifical\Labs\Codigos\Proyecto\Ranking"
)

# Si ya existe de una ejecución anterior, elimina su contenido
if carpeta_ranking.exists():
    shutil.rmtree(carpeta_ranking)

carpeta_ranking.mkdir()

# ==========================================================
# Conservar únicamente la mejor coincidencia de cada imagen
# ==========================================================

imagenes_unicas = {}

for resultado in ranking:

    ruta = resultado["ruta_resultado"]

    # Como el ranking ya está ordenado de mayor a menor,
    # la primera aparición es la mejor coincidencia.
    if ruta not in imagenes_unicas:
        imagenes_unicas[ruta] = resultado

# ==========================================================
# Copiar únicamente las imágenes únicas
# ==========================================================

for i, resultado in enumerate(imagenes_unicas.values(), start=1):

    origen = Path(resultado["ruta_resultado"])

    nombre = (
        f"{i:02d}_"
        f"{resultado['similitud']*100:.2f}_"
        f"{origen.name}"
    )

    destino = carpeta_ranking / nombre

    shutil.copy2(origen, destino)

print(f"\n✓ Ranking guardado en:\n{carpeta_ranking.resolve()}")

# ==========================================================
# Mejor coincidencia
# ==========================================================

if len(ranking) > 0:

    mejor = ranking[0]

    print("\n" + "=" * 60)
    print("MEJOR COINCIDENCIA")
    print("=" * 60)

    print(f"Imagen      : {mejor['imagen']}")
    print(f"Clase       : {mejor['clase']}")
    print(f"Confianza   : {mejor['confianza']:.2f}")
    print(f"Similitud   : {mejor['similitud']:.4f}")
    print(f"BBox        : {mejor['bbox']}")
    print(f"Resultado   : {mejor['ruta_resultado']}")

else:

    print("\nNo se encontraron mascotas para comparar.")