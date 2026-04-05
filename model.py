"""
model.py — Plug your real ML model here.

Currently uses demo/rule-based prediction.
To upgrade: load MobileNetV2 or ResNet from TensorFlow/PyTorch
and replace the predict() function below.
"""

import numpy as np
from PIL import Image

CONDITIONS = ["Healthy 🟢", "Injured 🔴", "Hungry 🟡"]


def predict(image: Image.Image):
    """
    Returns (condition: str, confidence: float in 0-100).

    DEMO MODE: Uses random Dirichlet sampling to simulate model output.
    Replace this with your actual model inference code.

    Example upgrade with TensorFlow MobileNetV2:
    ───────────────────────────────────────────
    import tensorflow as tf
    model = tf.keras.applications.MobileNetV2(weights="imagenet")
    img = image.resize((224, 224))
    arr = tf.keras.applications.mobilenet_v2.preprocess_input(np.array(img))
    preds = model.predict(arr[np.newaxis, ...])
    # Map ImageNet classes → your 3 conditions here
    """
    img_array = np.array(image.convert("RGB").resize((224, 224))) / 255.0

    # Simulated softmax output
    scores = np.random.dirichlet(np.ones(3) * 2.5)
    idx = int(np.argmax(scores))
    condition = CONDITIONS[idx]
    confidence = round(float(scores[idx]) * 100, 1)

    return condition, confidence
