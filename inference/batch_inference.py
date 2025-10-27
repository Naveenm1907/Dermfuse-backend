"""
Batch Inference for Melanoma Detection
Process multiple images efficiently
"""

import os
import json
import pandas as pd
from typing import List, Dict, Any
import logging
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
from model_inference import MelanomaInference

logger = logging.getLogger(__name__)

class BatchInference:
    """Batch processing for melanoma detection"""
    
    def __init__(self, model_path: str = "models/melanoma_model.h5", max_workers: int = 4):
        self.inference = MelanomaInference(model_path)
        self.max_workers = max_workers
        self.results = []
    
    def process_directory(self, directory_path: str, output_file: str = None) -> List[Dict[str, Any]]:
        """Process all images in a directory"""
        logger.info(f"Processing directory: {directory_path}")
        
        # Find all image files
        image_files = self._find_image_files(directory_path)
        logger.info(f"Found {len(image_files)} images to process")
        
        if not image_files:
            logger.warning("No image files found in directory")
            return []
        
        # Process images in parallel
        results = self._process_images_parallel(image_files)
        
        # Save results if output file specified
        if output_file:
            self._save_results(results, output_file)
        
        return results
    
    def process_csv(self, csv_path: str, image_column: str = "file_path", 
                   output_file: str = None) -> List[Dict[str, Any]]:
        """Process images listed in a CSV file"""
        logger.info(f"Processing CSV: {csv_path}")
        
        # Load CSV
        df = pd.read_csv(csv_path)
        
        if image_column not in df.columns:
            raise ValueError(f"Column '{image_column}' not found in CSV")
        
        image_files = df[image_column].tolist()
        logger.info(f"Found {len(image_files)} images to process")
        
        # Process images in parallel
        results = self._process_images_parallel(image_files)
        
        # Add CSV data to results
        for i, result in enumerate(results):
            if i < len(df):
                for col in df.columns:
                    if col != image_column:
                        result[f"csv_{col}"] = df.iloc[i][col]
        
        # Save results if output file specified
        if output_file:
            self._save_results(results, output_file)
        
        return results
    
    def _find_image_files(self, directory_path: str) -> List[str]:
        """Find all image files in directory"""
        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'}
        image_files = []
        
        for root, dirs, files in os.walk(directory_path):
            for file in files:
                if any(file.lower().endswith(ext) for ext in image_extensions):
                    image_files.append(os.path.join(root, file))
        
        return image_files
    
    def _process_images_parallel(self, image_files: List[str]) -> List[Dict[str, Any]]:
        """Process images in parallel using ThreadPoolExecutor"""
        results = []
        
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            # Submit all tasks
            future_to_file = {
                executor.submit(self._process_single_image, file_path): file_path 
                for file_path in image_files
            }
            
            # Collect results as they complete
            for future in as_completed(future_to_file):
                file_path = future_to_file[future]
                try:
                    result = future.result()
                    results.append(result)
                    logger.info(f"Processed: {file_path}")
                except Exception as e:
                    logger.error(f"Error processing {file_path}: {str(e)}")
                    results.append({
                        "file_path": file_path,
                        "error": str(e),
                        "prediction": "Error",
                        "confidence": 0.0,
                        "processing_time": 0.0
                    })
        
        return results
    
    def _process_single_image(self, file_path: str) -> Dict[str, Any]:
        """Process a single image"""
        try:
            result = self.inference.predict_from_file(file_path)
            result["file_path"] = file_path
            result["file_name"] = os.path.basename(file_path)
            result["file_size"] = os.path.getsize(file_path)
            return result
        except Exception as e:
            logger.error(f"Error processing {file_path}: {str(e)}")
            return {
                "file_path": file_path,
                "file_name": os.path.basename(file_path),
                "error": str(e),
                "prediction": "Error",
                "confidence": 0.0,
                "processing_time": 0.0
            }
    
    def _save_results(self, results: List[Dict[str, Any]], output_file: str):
        """Save results to file"""
        try:
            # Create output directory if it doesn't exist
            os.makedirs(os.path.dirname(output_file), exist_ok=True)
            
            # Save as JSON
            if output_file.endswith('.json'):
                with open(output_file, 'w') as f:
                    json.dump(results, f, indent=2)
            
            # Save as CSV
            elif output_file.endswith('.csv'):
                df = pd.DataFrame(results)
                df.to_csv(output_file, index=False)
            
            # Save as Excel
            elif output_file.endswith('.xlsx'):
                df = pd.DataFrame(results)
                df.to_excel(output_file, index=False)
            
            else:
                # Default to JSON
                with open(output_file + '.json', 'w') as f:
                    json.dump(results, f, indent=2)
            
            logger.info(f"Results saved to {output_file}")
            
        except Exception as e:
            logger.error(f"Error saving results: {str(e)}")
    
    def generate_summary_report(self, results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Generate summary report from results"""
        if not results:
            return {"error": "No results to summarize"}
        
        # Filter out error results
        valid_results = [r for r in results if "error" not in r]
        error_results = [r for r in results if "error" in r]
        
        # Calculate statistics
        total_images = len(results)
        processed_images = len(valid_results)
        error_count = len(error_results)
        
        if valid_results:
            confidences = [r["confidence"] for r in valid_results]
            predictions = [r["prediction"] for r in valid_results]
            processing_times = [r["processing_time"] for r in valid_results]
            
            # Prediction distribution
            prediction_counts = {}
            for pred in predictions:
                prediction_counts[pred] = prediction_counts.get(pred, 0) + 1
            
            # Risk level distribution
            risk_levels = [r.get("risk_level", "Unknown") for r in valid_results]
            risk_counts = {}
            for risk in risk_levels:
                risk_counts[risk] = risk_counts.get(risk, 0) + 1
            
            summary = {
                "total_images": total_images,
                "processed_images": processed_images,
                "error_count": error_count,
                "success_rate": processed_images / total_images if total_images > 0 else 0,
                "prediction_distribution": prediction_counts,
                "risk_level_distribution": risk_counts,
                "confidence_stats": {
                    "mean": np.mean(confidences),
                    "std": np.std(confidences),
                    "min": np.min(confidences),
                    "max": np.max(confidences)
                },
                "processing_time_stats": {
                    "mean": np.mean(processing_times),
                    "std": np.std(processing_times),
                    "min": np.min(processing_times),
                    "max": np.max(processing_times)
                },
                "timestamp": datetime.now().isoformat()
            }
        else:
            summary = {
                "total_images": total_images,
                "processed_images": 0,
                "error_count": error_count,
                "success_rate": 0,
                "error": "No valid results to analyze"
            }
        
        return summary

def main():
    """Example usage of batch inference"""
    # Initialize batch inference
    batch_inference = BatchInference()
    
    # Process a directory
    results = batch_inference.process_directory(
        directory_path="../data/TEST",
        output_file="batch_results.json"
    )
    
    # Generate summary report
    summary = batch_inference.generate_summary_report(results)
    print("Summary Report:")
    print(json.dumps(summary, indent=2))
    
    # Save summary
    with open("batch_summary.json", 'w') as f:
        json.dump(summary, f, indent=2)

if __name__ == "__main__":
    main()
