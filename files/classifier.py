"""
Image Classifier using MobileNetV2 (Pre-trained on ImageNet)
Predicts top-5 classes with confidence percentages for any input image.

Install dependencies:
    pip install tensorflow pillow numpy

Usage:
    python classifier.py path/to/your/image.jpg
"""

import sys
import json
import numpy as np
from PIL import Image

def load_model():
    """Load pre-trained MobileNetV2 model."""
    import tensorflow as tf
    from tensorflow.keras.applications import MobileNetV2
    from tensorflow.keras.applications.mobilenet_v2 import preprocess_input, decode_predictions

    print("Loading MobileNetV2 model (pre-trained on ImageNet)...")
    model = MobileNetV2(weights='imagenet')
    return model, preprocess_input, decode_predictions


def preprocess_image(image_path):
    """Load and preprocess image for MobileNetV2."""
    from tensorflow.keras.preprocessing import image as keras_image

    img = keras_image.load_img(image_path, target_size=(224, 224))
    img_array = keras_image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)  # Shape: (1, 224, 224, 3)
    return img_array


def predict(image_path, top_k=5):
    """
    Predict the top-k classes for an image.

    Returns:
        List of dicts: [{"label": "cat", "percentage": 85.3}, ...]
    """
    model, preprocess_input, decode_predictions = load_model()

    # Preprocess
    img_array = preprocess_image(image_path)
    img_array = preprocess_input(img_array)

    # Predict
    print(f"Classifying image: {image_path}")
    preds = model.predict(img_array)

    # Decode top-k predictions
    decoded = decode_predictions(preds, top=top_k)[0]

    results = []
    for imagenet_id, label, score in decoded:
        results.append({
            "label": label.replace("_", " ").title(),
            "percentage": round(float(score) * 100, 2)
        })

    return results


def main():
    if len(sys.argv) < 2:
        print("Usage: python classifier.py <image_path>")
        print("Example: python classifier.py cat.jpg")
        sys.exit(1)

    image_path = sys.argv[1]

    try:
        results = predict(image_path, top_k=5)

        print("\n========== PREDICTIONS ==========")
        for i, r in enumerate(results, 1):
            bar = "█" * int(r["percentage"] / 5)
            print(f"{i}. {r['label']:<25} {r['percentage']:>6.2f}%  {bar}")
        print("=================================\n")

        # Also output as JSON for programmatic use
        print("JSON Output:")
        print(json.dumps(results, indent=2))

    except FileNotFoundError:
        print(f"Error: File '{image_path}' not found.")
        sys.exit(1)
    except Exception as e:
        print(f"Error during prediction: {e}")
        raise


if __name__ == "__main__":
    main()
