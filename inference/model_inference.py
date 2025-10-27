"""
Model Inference Pipeline for Melanoma Detection
Handles model loading, preprocessing, and prediction
"""

import os
import numpy as np
import tensorflow as tf
import cv2
from PIL import Image
import io
import logging
from typing import Dict, Any, Optional, Tuple
import joblib
from datetime import datetime
import json

logger = logging.getLogger(__name__)

class MelanomaInference:
    """Melanoma detection inference pipeline"""
    
    def __init__(self, model_path: str = "models/melanoma_model.h5"):
        self.model_path = model_path
        self.model = None
        self.metadata = None
        self.input_size = (224, 224)
        self.class_names = ["Benign", "Melanoma"]
        self.load_model()
    
    def load_model(self):
        """Load the trained model and metadata"""
        try:
            if os.path.exists(self.model_path):
                self.model = tf.keras.models.load_model(self.model_path)
                logger.info(f"Model loaded from {self.model_path}")
            else:
                logger.warning("Model file not found, using mock model")
                self.model = "mock"
            
            # Load metadata if available
            metadata_path = self.model_path.replace('.h5', '_metadata.pkl')
            if os.path.exists(metadata_path):
                self.metadata = joblib.load(metadata_path)
                logger.info("Model metadata loaded")
            
        except Exception as e:
            logger.error(f"Error loading model: {str(e)}")
            self.model = "mock"
    
    def preprocess_image(self, image: np.ndarray) -> np.ndarray:
        """Preprocess image for model inference"""
        try:
            # Resize image
            image_resized = cv2.resize(image, self.input_size)
            
            # Normalize pixel values
            image_normalized = image_resized.astype(np.float32) / 255.0
            
            # Add batch dimension
            image_batch = np.expand_dims(image_normalized, axis=0)
            
            return image_batch
        except Exception as e:
            logger.error(f"Error preprocessing image: {str(e)}")
            raise
    
    def preprocess_from_bytes(self, image_bytes: bytes) -> np.ndarray:
        """Preprocess image from bytes"""
        try:
            # Convert bytes to PIL Image
            image = Image.open(io.BytesIO(image_bytes))
            
            # Convert to RGB if necessary
            if image.mode != 'RGB':
                image = image.convert('RGB')
            
            # Convert to numpy array
            image_array = np.array(image)
            
            return self.preprocess_image(image_array)
        except Exception as e:
            logger.error(f"Error preprocessing from bytes: {str(e)}")
            raise
    
    def preprocess_from_base64(self, base64_string: str) -> np.ndarray:
        """Preprocess image from base64 string"""
        try:
            import base64
            image_bytes = base64.b64decode(base64_string)
            return self.preprocess_from_bytes(image_bytes)
        except Exception as e:
            logger.error(f"Error preprocessing from base64: {str(e)}")
            raise
    
    def predict(self, image_array: np.ndarray) -> Dict[str, Any]:
        """Make prediction on preprocessed image"""
        start_time = datetime.now()
        
        try:
            if self.model == "mock":
                # Mock prediction for demonstration
                confidence = np.random.uniform(0.3, 0.95)
                prediction = "Melanoma" if confidence > 0.7 else "Benign"
            else:
                # Real model prediction
                prediction_proba = self.model.predict(image_array, verbose=0)[0][0]
                confidence = float(prediction_proba)
                prediction = self.class_names[1] if confidence > 0.5 else self.class_names[0]
            
            # Calculate additional metrics
            risk_level = self._calculate_risk_level(confidence)
            processing_time = (datetime.now() - start_time).total_seconds()
            
            return {
                "prediction": prediction,
                "confidence": confidence,
                "risk_level": risk_level,
                "processing_time": processing_time,
                "timestamp": datetime.now().isoformat(),
                "model_used": "real" if self.model != "mock" else "mock"
            }
            
        except Exception as e:
            logger.error(f"Error during prediction: {str(e)}")
            raise
    
    def _calculate_risk_level(self, confidence: float) -> str:
        """Calculate risk level based on confidence score"""
        if confidence > 0.8:
            return "High"
        elif confidence > 0.6:
            return "Medium"
        else:
            return "Low"
    
    def predict_from_file(self, file_path: str) -> Dict[str, Any]:
        """Predict from image file path"""
        try:
            image = cv2.imread(file_path)
            if image is None:
                raise ValueError(f"Could not load image from {file_path}")
            
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            preprocessed = self.preprocess_image(image_rgb)
            return self.predict(preprocessed)
        except Exception as e:
            logger.error(f"Error predicting from file: {str(e)}")
            raise
    
    def predict_from_bytes(self, image_bytes: bytes) -> Dict[str, Any]:
        """Predict from image bytes"""
        try:
            preprocessed = self.preprocess_from_bytes(image_bytes)
            return self.predict(preprocessed)
        except Exception as e:
            logger.error(f"Error predicting from bytes: {str(e)}")
            raise
    
    def predict_from_base64(self, base64_string: str) -> Dict[str, Any]:
        """Predict from base64 string"""
        try:
            preprocessed = self.preprocess_from_base64(base64_string)
            return self.predict(preprocessed)
        except Exception as e:
            logger.error(f"Error predicting from base64: {str(e)}")
            raise
    
    def batch_predict(self, image_paths: list) -> list:
        """Predict on multiple images"""
        results = []
        for path in image_paths:
            try:
                result = self.predict_from_file(path)
                result["file_path"] = path
                results.append(result)
            except Exception as e:
                logger.error(f"Error processing {path}: {str(e)}")
                results.append({
                    "file_path": path,
                    "error": str(e),
                    "prediction": "Error",
                    "confidence": 0.0
                })
        return results
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get information about the loaded model"""
        if self.model == "mock":
            return {
                "model_type": "Mock Model",
                "input_shape": f"(1, {self.input_size[0]}, {self.input_size[1]}, 3)",
                "output_classes": self.class_names,
                "model_loaded": True,
                "description": "Mock model for demonstration purposes"
            }
        elif self.model is not None:
            return {
                "model_type": "TensorFlow/Keras CNN",
                "input_shape": str(self.model.input_shape),
                "output_shape": str(self.model.output_shape),
                "output_classes": self.class_names,
                "model_loaded": True,
                "total_params": self.model.count_params(),
                "description": "Trained CNN model for melanoma detection"
            }
        else:
            return {
                "model_type": "None",
                "model_loaded": False,
                "description": "No model loaded"
            }
    
    def save_prediction_log(self, prediction_result: Dict[str, Any], log_path: str = "prediction_logs.json"):
        """Save prediction result to log file"""
        try:
            os.makedirs(os.path.dirname(log_path), exist_ok=True)
            
            # Load existing logs
            if os.path.exists(log_path):
                with open(log_path, 'r') as f:
                    logs = json.load(f)
            else:
                logs = []
            
            # Add new prediction
            logs.append(prediction_result)
            
            # Save updated logs
            with open(log_path, 'w') as f:
                json.dump(logs, f, indent=2)
            
            logger.info(f"Prediction logged to {log_path}")
        except Exception as e:
            logger.error(f"Error saving prediction log: {str(e)}")

def main():
    """Example usage of the inference pipeline"""
    # Initialize inference pipeline
    inference = MelanomaInference()
    
    # Get model info
    model_info = inference.get_model_info()
    print("Model Information:")
    print(json.dumps(model_info, indent=2))
    
    # Example prediction (using mock data)
    print("\nExample prediction:")
    mock_image = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
    preprocessed = inference.preprocess_image(mock_image)
    result = inference.predict(preprocessed)
    print(json.dumps(result, indent=2))

if __name__ == "__main__":
    main()
