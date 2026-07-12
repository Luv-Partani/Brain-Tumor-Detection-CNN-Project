import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# Image size used during training
IMG_SIZE = 224

# Load trained model
model = load_model("model/best_brain_tumor_model.keras")


def predict_image(image_path):

    # Load image
    img = load_img(image_path, target_size=(IMG_SIZE, IMG_SIZE))

    # Convert image to array
    img_array = img_to_array(img)

    # Add batch dimension
    img_array = np.expand_dims(img_array, axis=0)

    # Preprocess image
    img_array = preprocess_input(img_array)

    # Predict
    prediction = model.predict(img_array, verbose=0)[0][0]

    # Binary classification
    if prediction >= 0.5:
        label = "Tumor"
        confidence = prediction * 100
    else:
        label = "No Tumor"
        confidence = (1 - prediction) * 100

    return label, confidence