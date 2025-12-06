import requests
import zipfile
import io
import os
import cv2
import numpy as np
import pickle
from deepface import DeepFace
from mtcnn import MTCNN
from sklearn.svm import SVC

FILE_ID = "1cH3I4JkGTfaEfjdWC9FjChlXKwi-EtSe"  
# https://drive.google.com/file/d/1cH3I4JkGTfaEfjdWC9FjChlXKwi-EtSe/view?usp=sharing


URL = f"https://drive.google.com/uc?id={FILE_ID}"

DOWNLOAD_DIR = "dataset_nube"  # carpeta donde se extraerá el zip
ZIP_NAME = "dataset.zip"


# DESCARGAR ZIP DESDE GOOGLE DRIVE
print("\nDescargando dataset desde Google Drive...")
resp = requests.get(URL)

if resp.status_code != 200:
    print("ERROR: No se pudo descargar el archivo. Revisa el ID y permisos del enlace.")
    exit()

print("Descarga completada. Extrayendo ZIP...")

zip_zip = zipfile.ZipFile(io.BytesIO(resp.content))
zip_zip.extractall(DOWNLOAD_DIR)

print(f"Dataset extraído correctamente en: {DOWNLOAD_DIR}\n")

# ENTRENAMIENTO USANDO EL DATASET DESCARGADO
DATASET_DIR = DOWNLOAD_DIR
MODEL_OUT = "modelo_svm_v3.pkl"
LABELS_OUT = "labels_v3.pkl"

detector = MTCNN()
embeddings = []
labels = []

print(f"Leyendo carpetas en: {DATASET_DIR}")

for carpeta in os.listdir(DATASET_DIR):
    ruta_carpeta = os.path.join(DATASET_DIR, carpeta)

    if not os.path.isdir(ruta_carpeta):
        continue

    print(f"Procesando carpeta: {carpeta}")
    procesadas = 0

    for archivo in os.listdir(ruta_carpeta):
        ruta_archivo = os.path.join(ruta_carpeta, archivo)

        img = cv2.imread(ruta_archivo)
        if img is None:
            print("  - No se pudo leer:", ruta_archivo)
            continue

        # Detección de rostro con MTCNN
        caras = detector.detect_faces(img)
        if len(caras) == 0:
            print("  - No se detectó rostro en:", ruta_archivo)
            continue

        x, y, w, h = caras[0]['box']
        rostro = img[y:y+h, x:x+w]

        # Obtener embedding (Facenet)
        try:
            rep = DeepFace.represent(rostro, model_name="Facenet", enforce_detection=False)
            emb = rep[0]["embedding"]
        except:
            print("  - Error procesando:", ruta_archivo)
            continue

        embeddings.append(emb)
        labels.append(carpeta)
        procesadas += 1

    print(f"  -> {procesadas} imágenes procesadas para {carpeta}")

# Convertir a arrays
embeddings = np.array(embeddings)
labels = np.array(labels)

print("\nTotal embeddings generados:", len(embeddings))
print("Clases encontradas:", np.unique(labels))

# ENTRENAR SVM

print("\nEntrenando modelo SVM...")

svm = SVC(kernel='linear', probability=True)
svm.fit(embeddings, labels)

print("Entrenamiento completado.")

# Guardar modelos
with open(MODEL_OUT, "wb") as f:
    pickle.dump(svm, f)

with open(LABELS_OUT, "wb") as f:
    pickle.dump(labels, f)

print(f"\nModelos guardados como:\n - {MODEL_OUT}\n - {LABELS_OUT}")
print("\nVERSIÓN 3 COMPLETADA EXITOSAMENTE.")
