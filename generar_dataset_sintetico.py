# generar_dataset_reales.py
# Descarga imágenes de robos (arma blanca y arma de fuego), elimina duplicados
# y genera etiquetas YOLO automáticamente.

import os
import csv
import time
from icrawler.builtin import BingImageCrawler
from ultralytics import YOLO
from PIL import Image
import imagehash

# ==========================
# CONFIGURACIÓN
# ==========================
OUTPUT_DIR = "dataset_reales"
CLASSES = ["robo"]
IMAGES_PER_CLASS = 900
MODEL_NAME = "yolov8n.pt"
MAX_RETRIES = 6

KEYWORDS = [
    "robo arma blanca",
    "asalto con cuchillo CCTV",
    "robbery knife caught on camera",
    "thief with knife CCTV",
    "asalto cuchillo tienda",
    "ladron cuchillo camara seguridad",
    "robo arma de fuego",
    "asalto con pistola CCTV",
    "robbery gun caught on camera",
    "armed robbery CCTV",
    "asalto pistolero camara",
    "ladron pistola camara seguridad",
    "robo asalto",
    "robo calle cámara seguridad",
    "robo tienda cámaras",
    "thief caught on camera",
    "robbery crime CCTV",
    "shoplifting caught",
    "ladron captado camara"
]

metadata_path = os.path.join(OUTPUT_DIR, "metadata.csv")
class_to_idx = {"robo": 0}

# Crear carpetas
for sub in ["images", "labels"]:
    for cls in CLASSES:
        os.makedirs(os.path.join(OUTPUT_DIR, sub, cls), exist_ok=True)

# ==========================
# UTILIDADES
# ==========================
def list_images(folder):
    return [
        f for f in os.listdir(folder)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    ]

def compute_hash(path):
    try:
        with Image.open(path) as img:
            return imagehash.average_hash(img)
    except:
        return None

def eliminar_duplicados_globales():
    print("🧹 Eliminando duplicados...")
    hashes = {}
    eliminadas = 0
    for cls in CLASSES:
        folder = os.path.join(OUTPUT_DIR, "images", cls)
        for f in list_images(folder):
            path = os.path.join(folder, f)
            h = compute_hash(path)
            if h is None:  # imagen dañada
                os.remove(path)
                eliminadas += 1
                continue

            if h in hashes:
                os.remove(path)
                eliminadas += 1
            else:
                hashes[h] = path
    print(f"✅ Duplicados eliminados: {eliminadas}")

# ==========================
# DESCARGAR IMÁGENES
# ==========================
def descargar_imagenes():
    folder = os.path.join(OUTPUT_DIR, "images", "robo")
    retries = 0

    print("\n📥 Descargando imágenes reales (Bing)...")

    crawler = BingImageCrawler(storage={"root_dir": folder})

    # Primera descarga masiva
    for kw in KEYWORDS:
        print(f"🔍 Buscando: {kw}")
        crawler.crawl(keyword=kw, max_num=IMAGES_PER_CLASS * 3, file_idx_offset='auto')
        time.sleep(1)

    eliminar_duplicados_globales()

    # Reintentos si faltan imágenes
    while len(list_images(folder)) < IMAGES_PER_CLASS and retries < MAX_RETRIES:
        faltante = IMAGES_PER_CLASS - len(list_images(folder))
        retries += 1
        print(f"🔄 Reintento {retries}. Faltan {faltante} imágenes...")

        crawler.crawl(keyword="robbery CCTV", max_num=faltante * 3, file_idx_offset='auto')
        eliminar_duplicados_globales()

    # Mantener solo N imágenes finales
    files = sorted(list_images(folder))[:IMAGES_PER_CLASS]
    for img in list_images(folder):
        if img not in files:
            os.remove(os.path.join(folder, img))

    print(f"✅ Total imágenes finales: {len(list_images(folder))}")

# ==========================
# GENERAR ETIQUETAS YOLO
# ==========================
def generar_etiquetas():
    print("\n🤖 Generando etiquetas YOLO...")
    model = YOLO(MODEL_NAME)
    rows = []

    img_dir = os.path.join(OUTPUT_DIR, "images", "robo")
    label_dir = os.path.join(OUTPUT_DIR, "labels", "robo")

    for img_name in list_images(img_dir):
        img_path = os.path.join(img_dir, img_name)
        results = model(img_path, verbose=False)

        txt_path = os.path.join(label_dir, os.path.splitext(img_name)[0] + ".txt")
        lines = []
        n_objects = 0

        for r in results:
            for box in r.boxes:
                n_objects += 1
                x_c, y_c, w, h = box.xywhn[0].tolist()
                lines.append(f"0 {x_c:.6f} {y_c:.6f} {w:.6f} {h:.6f}")

        with open(txt_path, "w") as f:
            f.write("\n".join(lines))

        rows.append({
            "filename": os.path.join("images", "robo", img_name),
            "label": "robo",
            "objects": n_objects
        })

    with open(metadata_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["filename", "label", "objects"])
        writer.writeheader()
        writer.writerows(rows)

    print("✅ Etiquetas YOLO generadas")
    print(f"📄 Metadata: {metadata_path}")

# ==========================
# MAIN
# ==========================
if __name__ == "__main__":
    descargar_imagenes()
    eliminar_duplicados_globales()
    generar_etiquetas()
    print("\n✅ Dataset generado en:", OUTPUT_DIR)
