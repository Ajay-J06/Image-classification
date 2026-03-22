# 🧠 DeepSight — Image Classifier

A deep learning image classifier using **MobileNetV2** pre-trained on **ImageNet** (1000 classes).
Upload any image and get top-5 predictions with confidence percentages.

---

## 📁 Project Files

| File | Description |
|------|-------------|
| `classifier.py` | Standalone CLI classifier — run from terminal |
| `app.py` | Flask web server (REST API backend) |
| `index.html` | Beautiful web UI frontend |
| `requirements.txt` | Python dependencies |

---

## ⚙ Setup

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run as CLI (simplest)
```bash
python classifier.py path/to/image.jpg
```

**Example output:**
```
========== PREDICTIONS ==========
1. Egyptian Cat             65.34%  █████████████
2. Tabby                    18.20%  ████
3. Tiger Cat                12.50%  ██
4. Persian Cat               3.10%  
5. Siamese Cat               0.86%  
=================================
```

### 3. Run as Web App
```bash
# Terminal 1: Start backend
python app.py

# Then open index.html in your browser
```

---

## 🧠 Model Details

| Property | Value |
|----------|-------|
| Architecture | MobileNetV2 |
| Training Dataset | ImageNet (1.2M images) |
| Number of Classes | 1000 |
| Input Size | 224 × 224 pixels |
| Parameters | ~3.4 Million |
| Framework | TensorFlow / Keras |

---

## 🚀 Extend This Project

### Train Your Own Custom Model
```python
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D
from tensorflow.keras.models import Model

# Load pre-trained base (exclude top layers)
base = MobileNetV2(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
base.trainable = False  # Freeze base layers

# Add custom classification head
x = GlobalAveragePooling2D()(base.output)
x = Dense(128, activation='relu')(x)
output = Dense(NUM_CLASSES, activation='softmax')(x)  # YOUR classes

model = Model(base.input, output)
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# Train on your data
model.fit(train_generator, epochs=10, validation_data=val_generator)
```

### Ideas to Extend
- Add webcam capture via JavaScript `getUserMedia()`
- Train on custom dataset (flowers, food, medical images)
- Deploy to cloud (Heroku, AWS, Google Cloud)
- Add Grad-CAM visualization (heatmap showing *why* it classified this way)
- Export model to TFLite for mobile deployment

---

## 📦 Requirements

```
tensorflow>=2.10.0
flask>=2.0.0
flask-cors>=3.0.10
pillow>=9.0.0
numpy>=1.21.0
```
