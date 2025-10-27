"""
FastAPI Backend for Melanoma Detection
Professional API service for skin lesion classification
"""

from fastapi import FastAPI, File, UploadFile, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
import numpy as np
import cv2
import tensorflow as tf
from PIL import Image
import io
import base64
import logging
from datetime import datetime
import os
from typing import Optional, Dict, Any
import uvicorn

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Melanoma Detection API",
    description="Professional API for skin lesion classification using deep learning",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global model variable
model = None

class PredictionRequest(BaseModel):
    image_base64: str
    patient_id: Optional[str] = None
    additional_info: Optional[Dict[str, Any]] = None

class PredictionResponse(BaseModel):
    prediction: str
    confidence: float
    risk_level: str
    recommendations: list
    processing_time: float
    timestamp: str
    patient_id: Optional[str] = None

class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    version: str
    timestamp: str

def load_model():
    """Load the trained melanoma detection model"""
    global model
    try:
        model_path = "models/melanoma_model.h5"
        if os.path.exists(model_path):
            model = tf.keras.models.load_model(model_path)
            logger.info("Model loaded successfully")
        else:
            logger.warning("Model file not found, using mock model")
            model = "mock"  # For demonstration purposes
    except Exception as e:
        logger.error(f"Error loading model: {str(e)}")
        model = "mock"

def preprocess_image(image_bytes: bytes, target_size: tuple = (224, 224)) -> np.ndarray:
    """Preprocess uploaded image for model inference"""
    try:
        # Convert bytes to PIL Image
        image = Image.open(io.BytesIO(image_bytes))
        
        # Convert to RGB if necessary
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        # Convert to numpy array
        image_array = np.array(image)
        
        # Resize image
        image_resized = cv2.resize(image_array, target_size)
        
        # Normalize pixel values
        image_normalized = image_resized.astype(np.float32) / 255.0
        
        # Add batch dimension
        image_batch = np.expand_dims(image_normalized, axis=0)
        
        return image_batch
    except Exception as e:
        logger.error(f"Error preprocessing image: {str(e)}")
        raise HTTPException(status_code=400, detail="Invalid image format")

def predict_melanoma(image_array: np.ndarray) -> Dict[str, Any]:
    """Make prediction using the loaded model"""
    start_time = datetime.now()
    
    try:
        if model == "mock":
            # Mock prediction for demonstration
            confidence = np.random.uniform(0.3, 0.95)
            prediction = "Melanoma" if confidence > 0.7 else "Benign"
        else:
            # Real model prediction
            prediction_proba = model.predict(image_array, verbose=0)[0][0]
            confidence = float(prediction_proba)
            prediction = "Melanoma" if confidence > 0.5 else "Benign"
        
        # Determine risk level
        if confidence > 0.8:
            risk_level = "High"
        elif confidence > 0.6:
            risk_level = "Medium"
        else:
            risk_level = "Low"
        
        # Generate recommendations
        recommendations = generate_recommendations(prediction, confidence, risk_level)
        
        processing_time = (datetime.now() - start_time).total_seconds()
        
        return {
            "prediction": prediction,
            "confidence": confidence,
            "risk_level": risk_level,
            "recommendations": recommendations,
            "processing_time": processing_time
        }
        
    except Exception as e:
        logger.error(f"Error during prediction: {str(e)}")
        raise HTTPException(status_code=500, detail="Prediction failed")

def generate_recommendations(prediction: str, confidence: float, risk_level: str) -> list:
    """Generate medical recommendations based on prediction"""
    recommendations = []
    
    if prediction == "Melanoma" and confidence > 0.7:
        recommendations.extend([
            "Immediate consultation with a dermatologist recommended",
            "Consider biopsy for definitive diagnosis",
            "Monitor for changes in size, shape, or color",
            "Avoid sun exposure and use SPF 30+ sunscreen"
        ])
    elif prediction == "Melanoma" and confidence > 0.5:
        recommendations.extend([
            "Schedule dermatologist appointment within 1-2 weeks",
            "Take high-quality photos for comparison",
            "Monitor for any changes",
            "Use sun protection measures"
        ])
    else:
        recommendations.extend([
            "Continue regular skin self-examinations",
            "Annual dermatologist checkup recommended",
            "Maintain sun protection habits",
            "Monitor for any changes in appearance"
        ])
    
    if risk_level == "High":
        recommendations.append("Consider second opinion from specialist")
    
    return recommendations

@app.on_event("startup")
async def startup_event():
    """Initialize the application on startup"""
    logger.info("Starting Melanoma Detection API...")
    load_model()
    logger.info("API startup completed")

@app.get("/", response_model=Dict[str, str])
async def root():
    """Root endpoint"""
    return {
        "message": "Melanoma Detection API",
        "version": "1.0.0",
        "status": "operational",
        "docs": "/docs"
    }

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint"""
    return HealthResponse(
        status="healthy",
        model_loaded=model is not None,
        version="1.0.0",
        timestamp=datetime.now().isoformat()
    )

@app.post("/predict", response_model=PredictionResponse)
async def predict_upload(file: UploadFile = File(...), patient_id: Optional[str] = None):
    """Predict melanoma from uploaded image file"""
    try:
        # Validate file type
        if not file.content_type.startswith('image/'):
            raise HTTPException(status_code=400, detail="File must be an image")
        
        # Read image bytes
        image_bytes = await file.read()
        
        # Preprocess image
        image_array = preprocess_image(image_bytes)
        
        # Make prediction
        prediction_result = predict_melanoma(image_array)
        
        return PredictionResponse(
            prediction=prediction_result["prediction"],
            confidence=prediction_result["confidence"],
            risk_level=prediction_result["risk_level"],
            recommendations=prediction_result["recommendations"],
            processing_time=prediction_result["processing_time"],
            timestamp=datetime.now().isoformat(),
            patient_id=patient_id
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error in predict_upload: {str(e)}")
        raise HTTPException(status_code=500, detail="Internal server error")

@app.post("/predict-base64", response_model=PredictionResponse)
async def predict_base64(request: PredictionRequest):
    """Predict melanoma from base64 encoded image"""
    try:
        # Decode base64 image
        image_bytes = base64.b64decode(request.image_base64)
        
        # Preprocess image
        image_array = preprocess_image(image_bytes)
        
        # Make prediction
        prediction_result = predict_melanoma(image_array)
        
        return PredictionResponse(
            prediction=prediction_result["prediction"],
            confidence=prediction_result["confidence"],
            risk_level=prediction_result["risk_level"],
            recommendations=prediction_result["recommendations"],
            processing_time=prediction_result["processing_time"],
            timestamp=datetime.now().isoformat(),
            patient_id=request.patient_id
        )
        
    except Exception as e:
        logger.error(f"Error in predict_base64: {str(e)}")
        raise HTTPException(status_code=500, detail="Internal server error")

@app.get("/model-info")
async def get_model_info():
    """Get information about the loaded model"""
    if model == "mock":
        return {
            "model_type": "Mock Model (Demo)",
            "input_shape": "(1, 224, 224, 3)",
            "output_classes": ["Benign", "Melanoma"],
            "model_loaded": True,
            "description": "Mock model for demonstration purposes"
        }
    elif model is not None:
        return {
            "model_type": "TensorFlow/Keras CNN",
            "input_shape": str(model.input_shape),
            "output_shape": str(model.output_shape),
            "output_classes": ["Benign", "Melanoma"],
            "model_loaded": True,
            "total_params": model.count_params(),
            "description": "Trained CNN model for melanoma detection"
        }
    else:
        return {
            "model_type": "None",
            "model_loaded": False,
            "description": "No model loaded"
        }

@app.get("/api-usage")
async def get_api_usage():
    """Get API usage statistics and examples"""
    return {
        "endpoints": {
            "POST /predict": "Upload image file for prediction",
            "POST /predict-base64": "Send base64 encoded image for prediction",
            "GET /health": "Check API health status",
            "GET /model-info": "Get model information",
            "GET /docs": "Interactive API documentation"
        },
        "supported_formats": ["JPEG", "PNG", "BMP", "TIFF"],
        "max_file_size": "10MB",
        "example_curl": {
            "file_upload": "curl -X POST 'http://localhost:8000/predict' -F 'file=@image.jpg'",
            "base64": "curl -X POST 'http://localhost:8000/predict-base64' -H 'Content-Type: application/json' -d '{\"image_base64\": \"base64_string\"}'"
        }
    }

if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )
