import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from utils import preprocess_image, get_class_mapping

class CharacterPredictor:
    def __init__(self, model_path='models/cnn_model.h5'):
        self.model_path = model_path
        self.model = None
        self.mapping = get_class_mapping()
        self._load_model()
        
    def _load_model(self):
        if os.path.exists(self.model_path):
            self.model = load_model(self.model_path)
            print(f"Model loaded successfully from {self.model_path}")
        else:
            print(f"Error: Model not found at {self.model_path}")
            self.model = None
            
    def predict(self, image):
        """
        Predicts the character in the given image.
        Returns the predicted character and confidence score.
        """
        if self.model is None:
            return "Error: Model not loaded", 0.0
            
        try:
            # Preprocess the image
            processed_image = preprocess_image(image)
            
            # Predict
            predictions = self.model.predict(processed_image)
            class_idx = np.argmax(predictions[0])
            confidence = predictions[0][class_idx]
            
            # Map index to character
            predicted_char = self.mapping.get(class_idx, "?")
            
            return predicted_char, float(confidence)
            
        except Exception as e:
            print(f"Prediction error: {e}")
            return "Error", 0.0
