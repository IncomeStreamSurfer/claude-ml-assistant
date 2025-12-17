# Claude ML Assistant Plugin

A Claude Code plugin that provides expert machine learning development assistance for PyTorch, TensorFlow, scikit-learn, and MLOps.

## Overview

This plugin adds a specialized skill to Claude Code for building production-ready machine learning systems, from data preprocessing to model deployment.

## Features

- **Deep Learning Frameworks**: PyTorch, TensorFlow/Keras, JAX, Lightning
- **Model Architectures**: CNNs, RNNs, Transformers, custom architectures
- **Training Pipelines**: Complete training loops with best practices
- **Data Processing**: Data loading, augmentation, preprocessing
- **Transfer Learning**: Fine-tuning pretrained models
- **NLP**: Hugging Face Transformers, text classification, NER
- **Computer Vision**: Image classification, object detection, segmentation
- **MLOps**: Experiment tracking, model versioning, deployment
- **Model Evaluation**: Comprehensive metrics and visualization
- **Model Serving**: FastAPI, TorchServe, deployment patterns

## Installation

### Using Claude Code CLI

```bash
# Install from GitHub
claude-code plugins install https://github.com/IncomeStreamSurfer/claude-ml-assistant

# Or install to user scope
claude-code plugins install https://github.com/IncomeStreamSurfer/claude-ml-assistant --scope user

# Or install to project scope
claude-code plugins install https://github.com/IncomeStreamSurfer/claude-ml-assistant --scope project
```

### Manual Installation

1. Clone this repository to your Claude Code plugins directory
2. The plugin will be automatically detected by Claude Code

## Usage

Once installed, Claude Code will automatically use this skill when you ask for help with:

- Designing neural network architectures
- Building training pipelines
- Data preprocessing and augmentation
- Model evaluation and metrics
- Transfer learning
- NLP with transformers
- Computer vision tasks
- MLOps and deployment

### Examples

**Create a PyTorch model:**
```
Build a ResNet-based image classifier for 10 classes with transfer learning
```

**Set up training pipeline:**
```
Create a complete PyTorch training pipeline with validation, checkpointing, and early stopping
```

**Fine-tune a transformer:**
```
Fine-tune BERT for sentiment analysis on the IMDB dataset
```

**Create data loader:**
```
Build a PyTorch DataLoader with data augmentation for image classification
```

**Deploy a model:**
```
Create a FastAPI service to serve a PyTorch image classification model
```

**Track experiments:**
```
Set up MLflow experiment tracking for hyperparameter tuning
```

## What This Skill Provides

### Deep Learning
- **PyTorch**: Modern neural network architectures and training
- **TensorFlow/Keras**: Production ML model development
- **Lightning**: Simplified PyTorch training framework
- **Hugging Face**: Transformer models and NLP pipelines
- **ONNX**: Model interoperability and optimization

### Model Architectures
- Convolutional Neural Networks (CNNs)
- Recurrent Neural Networks (RNNs, LSTMs, GRUs)
- Transformer architectures
- Custom architectures for specific tasks
- Transfer learning from pretrained models

### Training Pipelines
- Complete training loops with validation
- Checkpoint management
- Early stopping
- Learning rate scheduling
- Gradient clipping
- Mixed precision training
- Distributed training

### Data Processing
- Custom PyTorch Datasets
- Data augmentation strategies
- Data normalization
- Batch processing
- Efficient data loading
- Data versioning with DVC

### Model Evaluation
- Accuracy, precision, recall, F1-score
- Confusion matrices
- ROC curves and AUC
- Classification reports
- Custom metrics
- Visualization tools

### MLOps and Deployment
- **Experiment Tracking**: MLflow, Weights & Biases
- **Model Serving**: FastAPI, TorchServe, TF Serving
- **Containerization**: Docker for model deployment
- **Monitoring**: Model performance tracking
- **CI/CD**: Automated training and deployment pipelines

## Code Templates Included

### PyTorch
- Neural network architecture templates
- Training loop with validation
- Custom dataset and data loaders
- Transfer learning setup
- Model checkpoint management

### NLP
- Hugging Face Transformers fine-tuning
- Text classification pipelines
- Token classification (NER)
- Custom tokenization

### Computer Vision
- Image classification
- Data augmentation strategies
- Transfer learning from ImageNet
- Multi-class and multi-label classification

### MLOps
- MLflow experiment tracking
- FastAPI model serving
- Docker containerization
- Model versioning

## Framework Support

### Deep Learning
- **PyTorch**: Full ecosystem support
- **TensorFlow/Keras**: Production ML
- **JAX**: High-performance computing
- **PyTorch Lightning**: Simplified training
- **Hugging Face**: Transformers and datasets

### Classical ML
- **scikit-learn**: Classical algorithms
- **XGBoost**: Gradient boosting
- **LightGBM**: Fast gradient boosting
- **CatBoost**: Categorical feature handling

### Data Processing
- **pandas**: Data manipulation
- **NumPy**: Numerical computing
- **Pillow**: Image processing
- **OpenCV**: Computer vision
- **torchvision**: Vision datasets and transforms

### MLOps
- **MLflow**: Experiment tracking
- **Weights & Biases**: Experiment management
- **DVC**: Data version control
- **Docker**: Containerization
- **Kubernetes**: Orchestration

## Best Practices Covered

### Model Development
- Start with simple baselines
- Validate early and often
- Track all experiments
- Version control for data and code
- Reproducible experiments

### Training
- Learning rate scheduling
- Early stopping
- Gradient clipping
- Mixed precision training
- Regularization techniques

### Evaluation
- Use appropriate metrics
- Cross-validation
- Test on held-out data
- Analyze errors
- Compare to baselines

### Deployment
- Model optimization (ONNX, quantization)
- API development
- Monitoring and logging
- A/B testing
- Scalable serving

## Project Structure

Recommended structure for ML projects:

```
ml-project/
├── data/
│   ├── raw/
│   ├── processed/
│   └── external/
├── notebooks/
│   └── exploration.ipynb
├── src/
│   ├── data/
│   │   └── dataset.py
│   ├── models/
│   │   ├── model.py
│   │   └── trainer.py
│   ├── utils/
│   │   └── metrics.py
│   └── deployment/
│       └── api.py
├── tests/
├── models/
│   └── checkpoints/
├── mlruns/
├── requirements.txt
└── README.md
```

## Requirements

- Python 3.8+
- PyTorch or TensorFlow
- Claude Code CLI
- GPU recommended for deep learning

## Contributing

Contributions are welcome! Please feel free to submit issues or pull requests.

## License

MIT License - see LICENSE file for details

## Resources

- [PyTorch Documentation](https://pytorch.org/docs/)
- [TensorFlow Documentation](https://www.tensorflow.org/)
- [Hugging Face Documentation](https://huggingface.co/docs)
- [MLflow Documentation](https://mlflow.org/docs/latest/index.html)
- [Fast.ai Course](https://course.fast.ai/)
- [Papers with Code](https://paperswithcode.com/)
- [Claude Code Documentation](https://docs.claude.com)
- [Agent Skills Best Practices](https://docs.claude.com/en/docs/agents-and-tools/agent-skills/best-practices)

## Support

For issues or questions:
- Open an issue on [GitHub](https://github.com/IncomeStreamSurfer/claude-ml-assistant/issues)
- Check [Claude Code Documentation](https://docs.claude.com)

## Author

IncomeStreamSurfer

## Version

1.0.0
