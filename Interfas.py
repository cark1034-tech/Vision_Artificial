import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from pathlib import Path
from PIL import Image, ImageTk
import threading

# ===============================
# Módulos de IA
# ===============================

from detector import DetectorYOLO
from Yoloemb import GeneradorEmbeddings
from comparador import ComparadorEmbeddings


class AplicacionBusqueda:

    def __init__(self):

        # ----------------------------
        # Ventana principal
        # ----------------------------

        self.root = tk.Tk()

        self.root.title("Sistema Inteligente de Búsqueda de Mascotas")

        self.root.geometry("1200x720")

        self.root.minsize(1000, 650)

        # ----------------------------
        # Variables
        # ----------------------------

        self.ruta_referencia = None
        self.carpeta_busqueda = None

        self.ranking = []

        # Para mantener vivas las imágenes
        self.imagen_ref = None
        self.imagen_mejor = None

        # ----------------------------
        # Modelos IA
        # ----------------------------

        BASE = Path(__file__).parent

        self.detector = DetectorYOLO(
            modelo=str(BASE / "yolov8n.pt")
        )

        self.generador = GeneradorEmbeddings(
            embedding_model_path=str(BASE / "embedding_model.keras")
        )

        self.comparador = ComparadorEmbeddings()

        # Construir interfaz

        self.crear_interfaz()

    # ======================================================
    # INTERFAZ
    # ======================================================

    def crear_interfaz(self):

        # ==========================================
        # Título
        # ==========================================

        titulo = tk.Label(
            self.root,
            text="Sistema Inteligente de Búsqueda de Mascotas",
            font=("Segoe UI", 20, "bold")
        )

        titulo.pack(pady=15)

        # ==========================================
        # Contenedor principal
        # ==========================================

        principal = tk.Frame(self.root)

        principal.pack(
            fill="both",
            expand=True,
            padx=15,
            pady=10
        )

        principal.columnconfigure(0, weight=1)
        principal.columnconfigure(1, weight=1)
        principal.columnconfigure(2, weight=1)

        # ==========================================
        # REFERENCIA
        # ==========================================

        frame_ref = ttk.LabelFrame(
            principal,
            text="Mascota de referencia"
        )

        frame_ref.grid(
            row=0,
            column=0,
            padx=10,
            sticky="n"
        )

        self.canvas_ref = tk.Canvas(
            frame_ref,
            width=300,
            height=300,
            bg="white",
            highlightthickness=1
        )

        self.canvas_ref.pack(
            padx=10,
            pady=10
        )

        self.canvas_ref.create_text(
            150,
            150,
            text="Sin imagen",
            font=("Arial", 12)
        )

        # ==========================================
        # MEJOR COINCIDENCIA
        # ==========================================

        frame_mejor = ttk.LabelFrame(
            principal,
            text="Mejor coincidencia"
        )

        frame_mejor.grid(
            row=0,
            column=1,
            padx=10,
            sticky="n"
        )

        self.canvas_mejor = tk.Canvas(
            frame_mejor,
            width=300,
            height=300,
            bg="white",
            highlightthickness=1
        )

        self.canvas_mejor.pack(
            padx=10,
            pady=10
        )

        self.canvas_mejor.create_text(
            150,
            150,
            text="Sin resultado",
            font=("Arial", 12)
        )

        # ==========================================
        # INFORMACIÓN
        # ==========================================

        frame_info = ttk.LabelFrame(
            principal,
            text="Información"
        )

        frame_info.grid(
            row=0,
            column=2,
            sticky="n",
            padx=10
        )

        self.lbl_archivo = ttk.Label(
            frame_info,
            text="Referencia:\n---"
        )

        self.lbl_archivo.pack(
            anchor="w",
            pady=8,
            padx=10
        )

        self.lbl_carpeta = ttk.Label(
            frame_info,
            text="Carpeta:\n---"
        )

        self.lbl_carpeta.pack(
            anchor="w",
            pady=8,
            padx=10
        )

        self.lbl_total = ttk.Label(
            frame_info,
            text="Mascotas encontradas: 0"
        )

        self.lbl_total.pack(
            anchor="w",
            pady=8,
            padx=10
        )

        self.lbl_sim = ttk.Label(
            frame_info,
            text="Similitud: ---"
        )

        self.lbl_sim.pack(
            anchor="w",
            pady=8,
            padx=10
        )

        self.lbl_clase = ttk.Label(
            frame_info,
            text="Clase: ---"
        )

        self.lbl_clase.pack(
            anchor="w",
            pady=8,
            padx=10
        )

        self.lbl_conf = ttk.Label(
            frame_info,
            text="Confianza: ---"
        )

        self.lbl_conf.pack(
            anchor="w",
            pady=8,
            padx=10
        )

        # ==========================================
        # BOTONES
        # ==========================================

        frame_botones = tk.Frame(self.root)

        frame_botones.pack(
            pady=15
        )

        self.btn_ref = ttk.Button(
            frame_botones,
            text="Seleccionar mascota",
            command=self.seleccionar_referencia
        )

        self.btn_ref.grid(
            row=0,
            column=0,
            padx=10
        )

        self.btn_carpeta = ttk.Button(
            frame_botones,
            text="Seleccionar carpeta",
            command=self.seleccionar_carpeta
        )

        self.btn_carpeta.grid(
            row=0,
            column=1,
            padx=10
        )

        self.btn_buscar = ttk.Button(
            frame_botones,
            text="Buscar mascota",
            command=self.iniciar_busqueda
        )

        self.btn_buscar.grid(
            row=0,
            column=2,
            padx=10
        )

        # ==========================================
        # RANKING
        # ==========================================

        frame_ranking = ttk.LabelFrame(
            self.root,
            text="Ranking"
        )

        frame_ranking.pack(
            fill="both",
            expand=True,
            padx=15,
            pady=10
        )

        scrollbar = ttk.Scrollbar(frame_ranking)

        scrollbar.pack(
            side="right",
            fill="y"
        )

        self.lista = tk.Listbox(
            frame_ranking,
            font=("Consolas", 11),
            yscrollcommand=scrollbar.set
        )

        self.lista.pack(
            fill="both",
            expand=True
        )

        scrollbar.config(
            command=self.lista.yview
        )

        # ==========================================
        # Barra de estado
        # ==========================================

        self.estado = ttk.Label(
            self.root,
            text="Listo",
            relief="sunken",
            anchor="w"
        )

        self.estado.pack(
            fill="x",
            side="bottom"
        )
    # ======================================================
    # ======================================================
# Mostrar imagen en un Canvas
# ======================================================

    def mostrar_imagen(self, ruta, canvas, tipo="ref"):

        imagen = Image.open(ruta)

        imagen.thumbnail((300, 300))

        foto = ImageTk.PhotoImage(imagen)

        canvas.delete("all")

        canvas.create_image(
            150,
            150,
            image=foto
        )

        # Evitar que Python elimine la imagen
        if tipo == "ref":
            self.imagen_ref = foto
        else:
            self.imagen_mejor = foto

        # ======================================================
    # Seleccionar imagen de referencia
    # ======================================================

    def seleccionar_referencia(self):

        archivo = filedialog.askopenfilename(

            title="Seleccione la mascota de referencia",

            filetypes=[

            ("Imágenes", "*.jpg *.jpeg *.png *.bmp")
        ]
    )

        if archivo == "":
            return

        self.ruta_referencia = archivo

        self.lbl_archivo.config(
            text=f"Referencia:\n{Path(archivo).name}"
        )

        self.mostrar_imagen(
            archivo,
            self.canvas_ref,
            "ref"
        )

        self.estado.config(
            text="Imagen de referencia seleccionada."
        )

    # ======================================================
    # Seleccionar carpeta
    # ======================================================

    def seleccionar_carpeta(self):

        carpeta = filedialog.askdirectory()

        if carpeta == "":
            return

        self.carpeta_busqueda = carpeta

        self.lbl_carpeta.config(
            text=f"Carpeta:\n{Path(carpeta).name}"
        )

        self.estado.config(
            text="Carpeta seleccionada."
    )

    # ======================================================
    # Botón Buscar
    # ======================================================

    def iniciar_busqueda(self):

        if self.ruta_referencia is None:

            messagebox.showwarning(

            "Advertencia",

            "Debe seleccionar una imagen de referencia."
        )

            return

        if self.carpeta_busqueda is None:

            messagebox.showwarning(

            "Advertencia",

            "Debe seleccionar una carpeta."
        )

            return

        self.estado.config(
            text="Procesando..."
    )

        threading.Thread(

            target=self.buscar,

            daemon=True

    ).start()

    def buscar(self):

        try:

            # ================================
            # 1. Embedding de referencia
            # ================================

            self.root.after(0, lambda: self.estado.config(
                text="Generando embedding de referencia..."
            ))

            embedding_referencia = self.generador.embedding_desde_imagen(
                self.ruta_referencia
            )

            # ================================
            # 2. Detección YOLO
            # ================================

            self.root.after(0, lambda: self.estado.config(
                text="Detectando mascotas en imágenes..."
            ))

            resultados_detector = self.detector.detectar(
                self.carpeta_busqueda
            )

            # ================================
            # 3. Embeddings de detecciones
            # ================================

            self.root.after(0, lambda: self.estado.config(
                text="Generando embeddings..."
            ))

            embeddings = self.generador.procesar(
                resultados_detector
            )

            # ================================
            # 4. Comparación
            # ================================

            self.root.after(0, lambda: self.estado.config(
                text="Comparando similitudes..."
            ))

            ranking = self.comparador.comparar(
                embedding_referencia,
                embeddings
            )

            self.ranking = ranking

            # ================================
            # 5. Actualizar interfaz
            # ================================

            self.root.after(0, self.actualizar_resultados)

        except Exception as e:

            self.root.after(0, lambda: messagebox.showerror(
                "Error en procesamiento",
                str(e)
            ))

        finally:

            self.root.after(0, lambda: self.estado.config(
                text="Proceso finalizado"
            ))

    def actualizar_resultados(self):

        if not self.ranking:

            messagebox.showinfo(
            "Resultado",
            "No se encontraron coincidencias."
        )

            self.lbl_total.config(
                text="Mascotas encontradas: 0"
            )

            return

        # ================================
        # Ranking en lista
        # ================================

        self.lista.delete(0, tk.END)

        for i, r in enumerate(self.ranking, start=1):

            texto = (
                f"{i:02d}  "
                f"{r['similitud']*100:6.2f}%  "
                f"{Path(r['imagen']).name}"
            )

            self.lista.insert(tk.END, texto)

        # ================================
        # Mejor coincidencia
        # ================================

        mejor = self.ranking[0]

        self.lbl_total.config(
            text=f"Mascotas encontradas: {len(self.ranking)}"
        )

        self.lbl_sim.config(
            text=f"Similitud: {mejor['similitud']*100:.2f}%"
        )

        self.lbl_clase.config(
            text=f"Clase: {mejor['clase']}"
        )

        self.lbl_conf.config(
            text=f"Confianza: {mejor['confianza']*100:.2f}%"
        )

        # Mostrar imagen mejor coincidencia
        self.mostrar_imagen(
            mejor["ruta_resultado"],
            self.canvas_mejor,
            "mejor"
        )
    # ======================================================

    def ejecutar(self):

        self.root.mainloop()


# ==========================================================

if __name__ == "__main__":

    app = AplicacionBusqueda()

    app.ejecutar()