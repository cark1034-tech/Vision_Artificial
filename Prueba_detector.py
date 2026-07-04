from detector import DetectorYOLO
import tkinter as tk
from tkinter import filedialog

# ===========================
# Ocultar ventana principal
# ===========================
root = tk.Tk()
root.withdraw()

# ===========================
# Elegir qué analizar
# ===========================
print("Seleccione una opción:")
print("1 - Analizar una imagen")
print("2 - Analizar una carpeta")

opcion = input("Opción: ")

if opcion == "1":

    ruta = filedialog.askopenfilename(
        title="Seleccione una imagen",
        filetypes=[
            ("Imágenes", "*.jpg *.jpeg *.png *.bmp *.tif *.tiff")
        ]
    )

elif opcion == "2":

    ruta = filedialog.askdirectory(
        title="Seleccione una carpeta"
    )

else:

    print("Opción no válida.")
    exit()

if ruta == "":
    print("No se seleccionó nada.")
    exit()

# ===========================
# Crear detector
# ===========================
detector = DetectorYOLO(
    carpeta_resultados=r"C:\Users\hlfm7\OneDrive\Documentos\UTP\Quinto año\Primer Semestre\Visión Artifical\Labs\Codigos\Proyecto\Resultados"
)
# ===========================
# Detectar
# ===========================
resultados = detector.detectar(ruta)

print("\n" + "="*60)

for imagen in resultados:

    print(f"\nImagen: {imagen['ruta_original']}")
    print(f"Detecciones: {len(imagen['detecciones'])}")

    for d in imagen["detecciones"]:

        print(f"   Clase      : {d['clase']}")
        print(f"   Confianza  : {d['confianza']:.3f}")
        print(f"   BoundingBox: {d['bbox']}")

    print(f"\nImagen guardada en:")
    print(imagen["ruta_resultado"])

print("\nProceso terminado.")