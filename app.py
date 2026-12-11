import threading
import time
import uvicorn
import streamlit as st
import numpy as np
import requests
from PIL import Image
from api import app as fastapi_app

# start FastAPI server once in the background
@st.cache_resource
def start_api():
    thread = threading.Thread(
        target=uvicorn.run,
        args=(fastapi_app,),
        kwargs={"host": "127.0.0.1", "port": 8000, "log_level": "error"},
        daemon=True
    )
    thread.start()
    time.sleep(2)
    return True

start_api()

st.title("MNIST Classifier - FastAPI + Streamlit (Team 8)")
st.write("Upload a handwritten digit image to send it to the FastAPI /predict endpoint.")

image_file = st.file_uploader("Upload Image (PNG / JPG)", type=["png", "jpg", "jpeg"])
invert = st.checkbox("Invert colors (use if background is white)", value=True)

if image_file is not None:
    img = Image.open(image_file).convert("L").resize((28, 28))
    arr = np.array(img).astype("float32") / 255.0

    if invert:
        arr = 1.0 - arr

    st.image(arr, caption="Processed Image (28x28)", width=150)

    if st.button("Predict via FastAPI"):
        response = requests.post(
            "http://127.0.0.1:8000/predict",
            json={"pixels": arr.tolist()}
        )

        if response.status_code == 200:
            result = response.json()
            st.success(f"Predicted Digit: {result['predicted_digit']}")
            st.write(f"Confidence: {result['confidence'] * 100:.2f}%")
            st.write(f"API Latency: {result['latency_ms']} ms")
            st.json(result)
        else:
            st.error(f"API Error ({response.status_code}): {response.text}")
