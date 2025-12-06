from flask import Flask, render_template, Response
import cv2
import pickle
import numpy as np
from datetime import datetime
from deepface import DeepFace
import subprocess
import os

app = Flask(__name__)

if not (os.path.exists("modelo_svm_v3.pkl") and os.path.exists("labels_v3.pkl")):
    print("Modelos no encontrados. Entrenando automáticamente...")
    subprocess.run(["python", "train_svm.py"])

# Cargar modelos
with open("modelo_svm_v3.pkl", "rb") as f:
    svm = pickle.load(f)

with open("labels_v3.pkl", "rb") as f:
    labels = pickle.load(f)

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

asistencia_registrada = []

def registrar_asistencia(nombre):
    # Fecha y hora local
    ahora = datetime.now()
    fecha = ahora.strftime('%Y-%m-%d')
    hora = ahora.strftime('%H:%M:%S')

    # Leer asistencias existentes
    asistencia_hoy = set()
    if os.path.exists("Asistencia.csv"):
        with open("Asistencia.csv", "r") as f:
            for line in f:
                nombre_reg, fecha_reg, _ = line.strip().split(",")
                if fecha_reg == fecha:
                    asistencia_hoy.add(nombre_reg)

    # Registrar solo si no está hoy
    if nombre not in asistencia_hoy:
        with open("Asistencia.csv", "a") as f:
            f.write(f"{nombre},{fecha},{hora}\n")
        print(f"Asistencia registrada para {nombre} a las {hora}")
# ---- STREAMING DE VIDEO + RECONOCIMIENTO ----
def gen_frames():
    cap = cv2.VideoCapture(0)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        if len(faces) > 0:
            (x,y,w,h) = faces[0]
            rostro = frame[y:y+h, x:x+w]

            try:
                rep = DeepFace.represent(rostro, model_name="Facenet", enforce_detection=False)
                emb = rep[0]["embedding"]

                pred = svm.predict([emb])[0]

                if pred not in asistencia_registrada:
                    registrar_asistencia(pred)
                    asistencia_registrada.append(pred)

                texto = pred

                cv2.rectangle(frame, (x,y), (x+w,y+h), (0,255,0), 2)
                cv2.putText(frame, texto, (x, y-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

            except:
                pass

        # Convertir frame a JPEG
        ret, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')


@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    return Response(gen_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/asistencia')
def asistencia():
    try:
        with open("Asistencia.csv", "r") as f:
            data = f.read().replace("\n", "<br>")
    except:
        data = "Sin datos aún"
    return data

if __name__ == '__main__':
    app.run(debug=True)
