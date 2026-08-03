import tensorflow as tf
import numpy as np
from PIL import Image

# Load trained model
model = tf.keras.models.load_model("models/digit_model.keras")

def predict_digit(image_path):
    # Open image
    img = Image.open(image_path).convert("L")

    # Resize to 28x28
    img = img.resize((28, 28))

    # Convert image to array
    img = np.array(img)

    # Normalize pixel values
    img = img / 255.0

    # Reshape for model
    img = img.reshape(1, 28, 28)

    # Predict
    prediction = model.predict(img)

    # Get predicted digit
    digit = np.argmax(prediction)

    # Get confidence percentage
    confidence = np.max(prediction) * 100

    # Return both digit and confidence
    return digit, round(confidence, 2)