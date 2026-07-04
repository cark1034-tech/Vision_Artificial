import os
import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk

import tensorflow as tf
import numpy as np

# ==========================================
# CONFIGURACIÓN
# ==========================================

IMG_WIDTH = 224
IMG_HEIGHT = 224

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    SCRIPT_DIR,
    "perros_gatos_p.keras"
)

CLASSES_PATH = os.path.join(
    SCRIPT_DIR,
    "clases.txt"
)

# ==========================================
# CARGAR MODELO
# ==========================================

print("Cargando modelo...")

modelo = tf.keras.models.load_model(MODEL_PATH)

print("Modelo cargado correctamente.")

# ==========================================
# CARGAR CLASES
# ==========================================

with open(CLASSES_PATH, "r", encoding="utf-8") as f:

    CLASS_NAMES = [
        linea.strip()
        for linea in f.readlines()
    ]

print("Clases:")

for c in CLASS_NAMES:
    print("-", c)

# ==========================================
# PREDICCIÓN
# ==========================================

def seleccionar_imagen():

    ruta = filedialog.askopenfilename(

        title="Seleccionar Imagen",

        filetypes=[
            ("Imágenes", "*.jpg *.jpeg *.png *.bmp")
        ]

    )

    if not ruta:
        return

    try:

        imagen = Image.open(ruta).convert("RGB")

        preview = imagen.copy()
        preview.thumbnail((300, 300))

        foto = ImageTk.PhotoImage(preview)

        panel_imagen.config(image=foto)
        panel_imagen.image = foto

        imagen = imagen.resize(
            (IMG_WIDTH, IMG_HEIGHT)
        )

        img_array = np.array(imagen)

        img_array = np.expand_dims(
            img_array,
            axis=0
        )

        pred = modelo.predict(
            img_array,
            verbose=0
        )[0]

        top3 = np.argsort(pred)[-3:][::-1]

        texto = "Top 3 Predicciones\n\n"

        for indice in top3:

            texto += (
                f"{CLASS_NAMES[indice]}\n"
                f"Confianza: {pred[indice]*100:.2f}%\n\n"
            )

        resultado.config(text=texto)

    except Exception as e:

        messagebox.showerror(
            "Error",
            str(e)
        )

# ==========================================
# INTERFAZ
# ==========================================

ventana = tk.Tk()

ventana.title("Clasificador de Razas")

ventana.geometry("600x650")

titulo = tk.Label(

    ventana,

    text="Clasificador de Razas",

    font=("Arial",16,"bold")

)

titulo.pack(pady=10)

boton = tk.Button(

    ventana,

    text="Seleccionar Imagen",

    command=seleccionar_imagen,

    font=("Arial",12)

)

boton.pack(pady=10)

panel_imagen = tk.Label(ventana)

panel_imagen.pack(pady=10)

resultado = tk.Label(

    ventana,

    text="Seleccione una imagen",

    font=("Arial",14),

    justify="left"

)

resultado.pack(pady=20)

ventana.mainloop()