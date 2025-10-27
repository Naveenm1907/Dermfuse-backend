"""
Configuration settings for Melanoma Detection API
"""

import os
from typing import List, Optional
from pydantic import BaseSettings

class Settings(BaseSettings):
    """Application settings"""
    
    # API Configuration
    app_name: str = "Melanoma Detection API"
    app_version: str = "1.0.0"
    debug: bool = False
    
    # Server Configuration
    host: str = "0.0.0.0"
    port: int = 8000
    reload: bool = True
    
    # Model Configuration
    model_path: str = "models/melanoma_model.h5"
    input_size: tuple = (224, 224)
    confidence_threshold: float = 0.5
    
    # CORS Configuration
    allowed_origins: List[str] = ["*"]
    allowed_methods: List[str] = ["*"]
    allowed_headers: List[str] = ["*"]
    
    # File Upload Configuration
    max_file_size: int = 10 * 1024 * 1024  # 10MB
    allowed_file_types: List[str] = ["image/jpeg", "image/png", "image/bmp", "image/tiff"]
    
    # Logging Configuration
    log_level: str = "INFO"
    log_format: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    
    # Database Configuration (if needed)
    database_url: Optional[str] = None
    
    # Security Configuration
    secret_key: str = "your-secret-key-change-in-production"
    access_token_expire_minutes: int = 30
    
    # Medical Disclaimer
    medical_disclaimer: str = (
        "This API is for educational and research purposes only. "
        "It should not be used as a substitute for professional medical advice, "
        "diagnosis, or treatment. Always consult with a qualified healthcare provider "
        "for any medical concerns."
    )
    
    class Config:
        env_file = ".env"
        case_sensitive = False

# Global settings instance
settings = Settings()

# Model configuration
MODEL_CONFIG = {
    "input_shape": (224, 224, 3),
    "num_classes": 2,
    "class_names": ["Benign", "Melanoma"],
    "preprocessing": {
        "resize": (224, 224),
        "normalize": True,
        "mean": [0.485, 0.456, 0.406],
        "std": [0.229, 0.224, 0.225]
    }
}

# Risk level thresholds
RISK_THRESHOLDS = {
    "high": 0.8,
    "medium": 0.6,
    "low": 0.0
}

# API response templates
RESPONSE_TEMPLATES = {
    "success": {
        "status": "success",
        "message": "Prediction completed successfully"
    },
    "error": {
        "status": "error",
        "message": "An error occurred during processing"
    },
    "validation_error": {
        "status": "error",
        "message": "Invalid input data"
    }
}
