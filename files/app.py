"""
Flask Web API for Image Classifier
Serves predictions via REST API consumed by the frontend.

Install:
    pip install flask flask-cors tensorflow pillow numpy

Run:
    python app.py
    Then open index.html in your browser (or serve with Live Server)
"""

import io
import json
import numpy as np
from flask import Flask, request, jsonify
from flask_cors import CORS
from PIL import Image

app = Flask(__name__)
CORS(app)

# Load model once at startup
print("Loading model...")
import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input, decode_predictions
from tensorflow.keras.preprocessing import image as keras_image

model = MobileNetV2(weights='imagenet')
print("Model ready!")


def predict_from_pil(pil_img, top_k=5):
    """Run prediction on a PIL Image object."""
    img = pil_img.resize((224, 224)).convert("RGB")
    img_array = np.array(img, dtype=np.float32)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = preprocess_input(img_array)

    preds = model.predict(img_array)
    decoded = decode_predictions(preds, top=top_k)[0]

    results = []
    for imagenet_id, label, score in decoded:
        results.append({
            "label": label.replace("_", " ").title(),
            "percentage": round(float(score) * 100, 2)
        })
    return results


@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "No image file provided"}), 400

    file = request.files["image"]
    try:
        img_bytes = file.read()
        pil_img = Image.open(io.BytesIO(img_bytes))
        results = predict_from_pil(pil_img)
        return jsonify({"predictions": results})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "model": "MobileNetV2-ImageNet"})


if __name__ == "__main__":
    print("Starting server at http://localhost:5000")
    app.run(debug=False, port=5000)
