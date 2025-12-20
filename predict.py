import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image
import json
import sys
import os

# Load trained model
model = tf.keras.models.load_model("SkinCancerClassifier\cancer_stage_classifier.h5")

# Load class index mapping
with open("SkinCancerClassifier/class_indices.json", "r") as f:
    class_indices = json.load(f)

# Reverse mapping: class number → label name
labels = {v: k for k, v in class_indices.items()}

# Precaution steps
precautions = {
    "Cancerous_Stage_1": "Consult a dermatologist immediately. Schedule a biopsy.",
    "Cancerous_Stage_2": "Begin prescribed treatment. Avoid sun exposure.",
    "Cancerous_Stage_3": "Oncology consultation needed urgently.",
    "Cancerous_Stage_4": "Critical stage. Follow intensive care and treatment.",
    "NonCancerous_Stage_1": "Use sunscreen regularly. Keep monitoring.",
    "NonCancerous_Stage_2": "Visit a dermatologist for regular checkups.",
    "NonCancerous_Stage_3": "Avoid scratching. Monitor the lesion’s shape and color.",
    "NonCancerous_Stage_4": "Get clinical confirmation to ensure it's benign."
}

def predict_stage(img_path):
    if not os.path.exists(img_path):
        print(f"[❌] Image not found: {img_path}")
        return

    img = image.load_img(img_path, target_size=(128, 128))
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    prediction = model.predict(img_array)
    class_id = np.argmax(prediction)
    class_label = labels[class_id]

    print(f"\n🧬 Predicted Class: {class_label}")
    print(f"💡 Precaution: {precautions.get(class_label)}\n")

# ======== Command Line Execution =========
if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python predict.py <path_to_image>")
    else:
        predict_stage(sys.argv[1])
