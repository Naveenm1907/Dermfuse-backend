# DermFuse-GNN: Temporal Graph Neural Network for Melanoma Detection

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.12+-red.svg)](https://pytorch.org)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

## 🎯 Overview

**DermFuse-GNN** is a novel approach to melanoma detection that leverages temporal evolution of skin lesions through Graph Neural Networks (GNNs). Unlike traditional single-image CNN approaches, our method analyzes lesion changes over time, breaks lesions into meaningful regions, and provides both accurate diagnosis and uncertainty quantification with explainable visualizations.

### Key Innovation
> *"We propose DermFuse-GNN: a method that looks at skin lesions over time, breaks them into meaningful parts, reasons with a graph model, and outputs both diagnosis and confidence, along with explainable 'what-if' visualizations."*

## 🚀 Why DermFuse-GNN?

### Current Limitations
- **Single-image analysis**: Traditional CNNs miss temporal evolution patterns
- **Limited explainability**: Black-box decisions without confidence measures
- **Privacy concerns**: Centralized data collection and processing
- **Static reasoning**: No understanding of lesion region relationships

### Our Solution
- **Temporal analysis**: Time-lapse imaging captures lesion evolution
- **Graph reasoning**: GNNs understand complex lesion region relationships
- **Uncertainty quantification**: Evidential Neural Networks provide confidence scores
- **Explainable AI**: Counterfactual generation shows decision rationale
- **Privacy-preserving**: Federated learning keeps data on-device

## 🏗️ Architecture

```
Input Images (Time-lapse) → Preprocessing → Feature Extraction
                                    ↓
Segmentation (U-Net) → Graph Construction → GNN Processing
                                    ↓
Temporal Fusion → Metadata Fusion → Evidential Classification
                                    ↓
Output: Diagnosis + Uncertainty + Explainable Visualizations
```

## 🔬 Methodology

### Step 1: Data Collection & Preprocessing
- Collect lesion images from ISIC archive + smartphone captures
- Time-lapse imaging (same lesion at different time points)
- Preprocessing pipeline:
  - Resize & normalize images
  - Color correction with AR overlay
  - Lesion segmentation using U-Net

### Step 2: Feature Extraction
- **CNN backbone**: Captures local textures (spots, edges, colors)
- **Vision Transformer**: Captures global patterns (asymmetry, structure)
- Output: Feature embedding vectors for each image

### Step 3: Lesion Graph Construction
- Divide lesion into superpixel regions
- Each region = graph node with features (color, texture, shape)
- Connect nodes based on spatial adjacency
- **Graph Neural Network**: Learns region relationships

### Step 4: Temporal Fusion
- Create sequence of graphs across time points
- **Temporal Attention**: Focus on significant changes
- Capture evolution patterns (growth, color changes, border irregularity)

### Step 5: Metadata Fusion
- Patient information (age, sex, lesion location)
- Cross-attention mechanism fuses metadata with lesion features

### Step 6: Evidential Classification
- **Evidential Neural Network**: Outputs prediction + uncertainty
- Dirichlet-based uncertainty quantification
- Confidence-aware decision making

### Step 7: Explainability
- **Counterfactual generation**: "What-if" visualizations
- Saliency maps highlighting important regions
- Decision rationale explanation

### Step 8: Privacy & Learning
- **On-device deployment**: Images stay on phone
- **Federated Learning**: Only model updates shared
- Continuous improvement without data exposure

## 🛠️ Tech Stack

### Core Technologies
- **Python 3.8+**: Primary development language
- **PyTorch**: Deep learning framework
- **PyTorch Geometric (PyG)**: Graph Neural Networks
- **MONAI**: Medical image analysis toolkit

### Models & Algorithms
- **Backbone**: EfficientNet + Vision Transformer hybrid
- **Segmentation**: U-Net for lesion masking
- **Graph Reasoning**: Graph Attention Network (GAT)
- **Temporal Fusion**: Temporal Attention mechanism
- **Classification**: Evidential Neural Network
- **Explainability**: Captum, SHAP, LIME

### Deployment
- **Model Optimization**: ONNX, TensorRT
- **Federated Learning**: TensorFlow Federated, PySyft
- **Mobile App**: Flutter (cross-platform)

## 📊 Expected Results

### Performance Metrics
- **Accuracy**: >95% on ISIC dataset
- **Sensitivity**: >90% for melanoma detection
- **Specificity**: >95% for benign lesions
- **AUC-ROC**: >0.98

### Novel Contributions
1. **Temporal Graph Learning**: First method to use GNNs for temporal lesion analysis
2. **Uncertainty Quantification**: Evidential approach for medical AI
3. **Explainable Counterfactuals**: Visual "what-if" explanations
4. **Privacy-Preserving**: Federated learning for medical data

## 🚀 Getting Started

### Prerequisites
```bash
Python 3.8+
CUDA 11.0+ (for GPU acceleration)
```

### Installation
```bash
# Clone the repository
git clone https://github.com/yourusername/dermfuse-gnn.git
cd dermfuse-gnn

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Quick Start
```bash
# Download ISIC dataset
python scripts/download_data.py

# Train the model
python train.py --config configs/default.yaml

# Run inference
python inference.py --input_path data/test_images/ --output_path results/
```

## 📁 Project Structure

```
dermfuse-gnn/
├── configs/                 # Configuration files
├── data/                    # Dataset storage
├── models/                  # Model implementations
│   ├── backbone/           # CNN + Transformer backbones
│   ├── segmentation/       # U-Net for lesion segmentation
│   ├── graph/              # GNN implementations
│   └── classification/     # Evidential classification
├── utils/                   # Utility functions
├── scripts/                 # Data processing scripts
├── notebooks/               # Jupyter notebooks for analysis
├── tests/                   # Unit tests
├── docs/                    # Documentation
└── mobile_app/              # Flutter mobile application
```

## 📈 Usage Example

```python
from dermfuse_gnn import DermFuseGNN
from dermfuse_gnn.utils import load_images

# Load time-lapse images
images = load_images("path/to/time_lapse_images/")
patient_info = {"age": 45, "sex": "M", "location": "back"}

# Initialize model
model = DermFuseGNN.load_pretrained("dermfuse_gnn_v1.0")

# Run inference
result = model.predict(images, patient_info)

print(f"Diagnosis: {result.prediction}")
print(f"Confidence: {result.confidence:.2f}")
print(f"Uncertainty: {result.uncertainty:.2f}")

# Generate explanations
explanations = model.explain(images, patient_info)
explanations.visualize_counterfactuals()
```

## 🔬 Research Applications

### Academic Use
- **Research Paper**: Novel methodology for temporal lesion analysis
- **Benchmark**: New standard for explainable medical AI
- **Open Source**: Reproducible research for the community

### Clinical Applications
- **Screening Tool**: Early detection in primary care
- **Decision Support**: Confidence-aware recommendations
- **Education**: Visual explanations for medical training

## 🤝 Contributing

We welcome contributions! Please see our [Contributing Guidelines](CONTRIBUTING.md) for details.

### Development Setup
```bash
# Install development dependencies
pip install -r requirements-dev.txt

# Run tests
pytest tests/

# Format code
black dermfuse_gnn/
flake8 dermfuse_gnn/
```

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 📚 Citation

If you use DermFuse-GNN in your research, please cite:

```bibtex
@article{dermfuse_gnn_2024,
  title={DermFuse-GNN: Temporal Graph Neural Networks for Melanoma Detection with Uncertainty Quantification},
  author={Your Name and Collaborators},
  journal={arXiv preprint},
  year={2024}
}
```

## 🙏 Acknowledgments

- ISIC Archive for providing the dataset
- PyTorch Geometric team for GNN tools
- MONAI team for medical imaging utilities
- Open source community for various dependencies

## 📞 Contact

- **Author**: Your Name
- **Email**: your.email@university.edu
- **Project Link**: [https://github.com/yourusername/dermfuse-gnn](https://github.com/yourusername/dermfuse-gnn)

## 🔗 Related Work

- [ISIC Archive](https://www.isic-archive.com/)
- [MONAI](https://monai.io/)
- [PyTorch Geometric](https://pytorch-geometric.readthedocs.io/)
- [Evidential Deep Learning](https://arxiv.org/abs/1806.01768)

---

**⚠️ Medical Disclaimer**: This tool is for research and educational purposes only. It should not be used as a substitute for professional medical diagnosis or treatment. Always consult with qualified healthcare professionals for medical decisions.
