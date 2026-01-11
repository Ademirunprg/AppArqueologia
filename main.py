import os
import requests
import joblib
from fastapi import FastAPI, UploadFile, File
from fastai.vision.all import *
import io

app = FastAPI()

# --- CONFIGURACIÓN DEL MODELO ---
MODEL_URL = "https://drive.google.com/uc?export=download&id=1Y9YHFGVm-TpxNzEtH3mY4FN-UjkBz95r" # Pon aquí el link de descarga directa
MODEL_FILE = "modelo_culturas.pkl"

def descargar_modelo():
    if not os.path.exists(MODEL_FILE):
        print("Descargando modelo desde la nube... esto puede tardar un poco.")
        response = requests.get(MODEL_URL, stream=True)
        if response.status_code == 200:
            with open(MODEL_FILE, 'wb') as f:
                for chunk in response.iter_content(chunk_size=1024):
                    if chunk:
                        f.write(chunk)
            print("Descarga completa.")
        else:
            print("Error al descargar el modelo.")

# Ejecutamos la descarga al iniciar
descargar_modelo()

# Cargamos el modelo (usando fastai ya que es para imágenes)
# Nota: Si usaste fastai para entrenar, debes usar load_learner
learn = load_learner(MODEL_FILE)

@app.get("/")
def home():
    return {"mensaje": "API Arqueológica Activa", "modelo": "Cargado correctamente"}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    # 1. Leer la imagen que envía el PHP
    bytes_imagen = await file.read()
    
    # 2. Hacer la predicción con fastai
    img = PILImage.create(io.BytesIO(bytes_imagen))
    clase, clase_idx, probabilidades = learn.predict(img)
    
    # 3. Devolver los resultados
    return {
        "cultura": str(clase),
        "probabilidad": float(probabilidades[clase_idx]) * 100,
        "todas_las_probabilidades": {learn.dls.vocab[i]: float(p) for i, p in enumerate(probabilidades)}
    }