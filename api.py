import time
import numpy as np
import tensorflow as tf
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from huggingface_hub import hf_hub_download

app = FastAPI(title="MNIST Digit Classifier API - Team 8")

# download and load the model from Hugging Face Hub
model_path = hf_hub_download(
    repo_id="angloo7799/mnist-cnn-team8",
    filename="mnist_cnn.keras"
)
model = tf.keras.models.load_model(model_path)

class ImageInput(BaseModel):
    pixels: list

@app.get("/")
def home():
    return {"message": "MNIST FastAPI server is running."}

@app.post("/predict")
def predict(data: ImageInput):
    start = time.perf_counter()

    arr = np.array(data.pixels, dtype="float32")
    if arr.shape != (28, 28):
        raise HTTPException(
            status_code=400,
            detail=f"Expected shape (28, 28), got {arr.shape}"
        )

    x = arr.reshape(1, 28, 28, 1)
    preds = model.predict(x, verbose=0)
    predicted_digit = int(np.argmax(preds))
    confidence = float(np.max(preds))
    latency_ms = (time.perf_counter() - start) * 1000

    return {
        "predicted_digit": predicted_digit,
        "confidence": round(confidence, 4),
        "latency_ms": round(latency_ms, 2)
    }      
