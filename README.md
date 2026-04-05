# 🐕 Dog Rescue AI — Streamlit App

> Upload · Detect · Locate · Rescue — Powered by ML & Interactive Maps

---

## 🚀 Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the app
streamlit run app.py
```

---

## 📁 File Structure

```
dog_rescue_app/
├── app.py            ← Main Streamlit application
├── model.py          ← ML prediction logic (plug your model here)
├── requirements.txt  ← Python dependencies
├── rescue_log.csv    ← Auto-created when first report is submitted
└── README.md
```

---

## ✨ Features

| Feature | Description |
|---|---|
| 📸 Image Upload | Upload JPG/PNG dog photo |
| 🧠 AI Detection | Predicts Healthy / Injured / Hungry |
| 📊 Confidence Bar | Shows model confidence % |
| 🚨 Rescue Alert | Urgency message based on condition |
| 📍 Location Input | Enter lat/lon manually |
| 🗺️ Folium Map | Dark-themed interactive map with color markers |
| 🗂️ Rescue Log | Browse, filter & download all past reports |

---

## 🧠 Upgrading the Model

Open `model.py` and replace the `predict()` function with real inference:

```python
# TensorFlow example
import tensorflow as tf
model = tf.keras.applications.MobileNetV2(weights="imagenet")
```

---

## 🎨 Tech Stack

- **Streamlit** — UI framework
- **Folium + streamlit-folium** — Interactive maps
- **Pillow + NumPy** — Image processing
- **Pandas** — CSV logging

---

## 📝 One-line Summary (for viva)

> "This project uses machine learning and Streamlit to identify the condition of stray dogs and mark their location on a map to assist rescue teams."
