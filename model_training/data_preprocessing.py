"""
Data Preprocessing for Melanoma Detection
Handles data loading, augmentation, and preparation
"""

import os
import numpy as np
import pandas as pd
from PIL import Image
import cv2
from sklearn.model_selection import train_test_split
from sklearn.utils import class_weight
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
import logging

logger = logging.getLogger(__name__)

class DataPreprocessor:
    def __init__(self, data_dir="../data", img_size=(224, 224)):
        self.data_dir = data_dir
        self.img_size = img_size
        self.class_names = ['Benign', 'Melanoma']
        
    def load_data_info(self):
        """Load and analyze dataset information"""
        data_info = []
        
        for split in ['TRAIN', 'TEST', 'FALSE', 'TRUE']:
            split_dir = os.path.join(self.data_dir, split)
            if os.path.exists(split_dir):
                for class_name in self.class_names:
                    class_dir = os.path.join(split_dir, class_name)
                    if os.path.exists(class_dir):
                        files = [f for f in os.listdir(class_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
                        for file in files:
                            data_info.append({
                                'file_path': os.path.join(class_dir, file),
                                'class': class_name,
                                'split': split,
                                'filename': file
                            })
        
        return pd.DataFrame(data_info)
    
    def analyze_dataset(self, df):
        """Analyze dataset distribution and characteristics"""
        print("Dataset Analysis:")
        print("=" * 50)
        
        # Class distribution
        print("\nClass Distribution:")
        class_counts = df['class'].value_counts()
        print(class_counts)
        
        # Split distribution
        print("\nSplit Distribution:")
        split_counts = df['split'].value_counts()
        print(split_counts)
        
        # Combined analysis
        print("\nClass Distribution by Split:")
        cross_tab = pd.crosstab(df['split'], df['class'])
        print(cross_tab)
        
        # Visualizations
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Class distribution
        class_counts.plot(kind='bar', ax=axes[0, 0])
        axes[0, 0].set_title('Class Distribution')
        axes[0, 0].set_ylabel('Count')
        
        # Split distribution
        split_counts.plot(kind='bar', ax=axes[0, 1])
        axes[0, 1].set_title('Split Distribution')
        axes[0, 1].set_ylabel('Count')
        
        # Cross-tabulation heatmap
        sns.heatmap(cross_tab, annot=True, fmt='d', ax=axes[1, 0])
        axes[1, 0].set_title('Class Distribution by Split')
        
        # Class balance
        class_balance = class_counts / class_counts.sum()
        axes[1, 1].pie(class_balance.values, labels=class_balance.index, autopct='%1.1f%%')
        axes[1, 1].set_title('Class Balance')
        
        plt.tight_layout()
        plt.savefig('data_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        return {
            'class_counts': class_counts,
            'split_counts': split_counts,
            'cross_tab': cross_tab,
            'class_balance': class_balance
        }
    
    def preprocess_image(self, image_path):
        """Preprocess a single image"""
        try:
            # Load image
            image = cv2.imread(image_path)
            if image is None:
                logger.warning(f"Could not load image: {image_path}")
                return None
            
            # Convert BGR to RGB
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # Resize image
            image = cv2.resize(image, self.img_size)
            
            # Normalize pixel values
            image = image.astype(np.float32) / 255.0
            
            return image
        except Exception as e:
            logger.error(f"Error preprocessing image {image_path}: {str(e)}")
            return None
    
    def create_balanced_dataset(self, df, target_samples_per_class=1000):
        """Create a balanced dataset by sampling"""
        balanced_data = []
        
        for class_name in self.class_names:
            class_data = df[df['class'] == class_name]
            
            if len(class_data) >= target_samples_per_class:
                # Sample if we have more than target
                sampled_data = class_data.sample(n=target_samples_per_class, random_state=42)
            else:
                # Use all data if we have less than target
                sampled_data = class_data
            
            balanced_data.append(sampled_data)
        
        return pd.concat(balanced_data, ignore_index=True)
    
    def calculate_class_weights(self, df):
        """Calculate class weights for imbalanced dataset"""
        class_counts = df['class'].value_counts()
        total_samples = len(df)
        
        class_weights = {}
        for i, class_name in enumerate(self.class_names):
            class_weights[i] = total_samples / (len(self.class_names) * class_counts[class_name])
        
        return class_weights
    
    def create_train_val_split(self, df, val_split=0.2):
        """Create train-validation split"""
        train_df, val_df = train_test_split(
            df, 
            test_size=val_split, 
            random_state=42, 
            stratify=df['class']
        )
        
        return train_df, val_df
    
    def generate_sample_images(self, df, n_samples=8):
        """Generate sample images for visualization"""
        fig, axes = plt.subplots(2, 4, figsize=(16, 8))
        axes = axes.ravel()
        
        for i in range(n_samples):
            sample = df.sample(1).iloc[0]
            image = self.preprocess_image(sample['file_path'])
            
            if image is not None:
                axes[i].imshow(image)
                axes[i].set_title(f"{sample['class']} - {sample['split']}")
                axes[i].axis('off')
        
        plt.tight_layout()
        plt.savefig('sample_images.png', dpi=300, bbox_inches='tight')
        plt.show()

def main():
    """Main preprocessing function"""
    preprocessor = DataPreprocessor()
    
    # Load data info
    print("Loading dataset information...")
    df = preprocessor.load_data_info()
    print(f"Total images: {len(df)}")
    
    # Analyze dataset
    analysis = preprocessor.analyze_dataset(df)
    
    # Create balanced dataset
    print("\nCreating balanced dataset...")
    balanced_df = preprocessor.create_balanced_dataset(df)
    print(f"Balanced dataset size: {len(balanced_df)}")
    
    # Calculate class weights
    class_weights = preprocessor.calculate_class_weights(balanced_df)
    print(f"Class weights: {class_weights}")
    
    # Create train-validation split
    train_df, val_df = preprocessor.create_train_val_split(balanced_df)
    print(f"Train samples: {len(train_df)}")
    print(f"Validation samples: {len(val_df)}")
    
    # Generate sample images
    preprocessor.generate_sample_images(balanced_df)
    
    # Save processed data info
    balanced_df.to_csv('processed_data_info.csv', index=False)
    train_df.to_csv('train_data_info.csv', index=False)
    val_df.to_csv('val_data_info.csv', index=False)
    
    print("Data preprocessing completed!")

if __name__ == "__main__":
    main()
