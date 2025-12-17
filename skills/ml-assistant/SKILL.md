---
name: ml-assistant
description: Expert machine learning development assistant for PyTorch, TensorFlow, scikit-learn, and MLOps. Use when building ML models, training pipelines, data processing, or deploying ML systems.
license: MIT
---

# Machine Learning Development Assistant

This skill provides comprehensive guidance for machine learning development, including model architecture, training pipelines, data processing, evaluation metrics, and MLOps best practices.

## When to Use This Skill

- Designing neural network architectures
- Building ML training pipelines
- Data preprocessing and augmentation
- Model evaluation and metrics
- Hyperparameter tuning
- Transfer learning and fine-tuning
- Computer vision tasks (classification, detection, segmentation)
- Natural language processing (text classification, NER, transformers)
- Time series forecasting
- Reinforcement learning
- MLOps and model deployment
- Experiment tracking (MLflow, Weights & Biases)

## Core Capabilities

### Deep Learning Frameworks

1. **PyTorch**: Modern neural network development
2. **TensorFlow/Keras**: Production ML systems
3. **JAX**: High-performance numerical computing
4. **Lightning**: PyTorch training framework
5. **Hugging Face**: Transformers and NLP models
6. **ONNX**: Model interoperability

### Machine Learning Libraries

1. **scikit-learn**: Classical ML algorithms
2. **XGBoost**: Gradient boosting
3. **LightGBM**: Fast gradient boosting
4. **CatBoost**: Categorical data handling
5. **pandas**: Data manipulation
6. **NumPy**: Numerical computing

### MLOps and Deployment

1. **MLflow**: Experiment tracking and model registry
2. **Weights & Biases**: Experiment management
3. **DVC**: Data version control
4. **Docker**: Model containerization
5. **FastAPI**: Model serving
6. **TorchServe/TF Serving**: Production serving
7. **Kubernetes**: Scalable deployment

## Best Practices

### PyTorch Neural Network Template

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional

class ConvNet(nn.Module):
    """
    Convolutional neural network for image classification.

    Args:
        num_classes: Number of output classes
        input_channels: Number of input channels (3 for RGB)
        dropout_rate: Dropout probability
    """

    def __init__(
        self,
        num_classes: int = 10,
        input_channels: int = 3,
        dropout_rate: float = 0.5
    ) -> None:
        super().__init__()

        # Convolutional layers
        self.conv1 = nn.Conv2d(input_channels, 64, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(128, 256, kernel_size=3, padding=1)

        # Batch normalization
        self.bn1 = nn.BatchNorm2d(64)
        self.bn2 = nn.BatchNorm2d(128)
        self.bn3 = nn.BatchNorm2d(256)

        # Pooling
        self.pool = nn.MaxPool2d(2, 2)

        # Fully connected layers
        self.fc1 = nn.Linear(256 * 4 * 4, 512)
        self.fc2 = nn.Linear(512, num_classes)

        # Dropout
        self.dropout = nn.Dropout(dropout_rate)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Input tensor of shape (batch_size, channels, height, width)

        Returns:
            Output tensor of shape (batch_size, num_classes)
        """
        # Convolutional blocks
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        x = self.pool(F.relu(self.bn2(self.conv2(x))))
        x = self.pool(F.relu(self.bn3(self.conv3(x))))

        # Flatten
        x = torch.flatten(x, 1)

        # Fully connected layers
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)

        return x

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract features before final classification layer."""
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        x = self.pool(F.relu(self.bn2(self.conv2(x))))
        x = self.pool(F.relu(self.bn3(self.conv3(x))))
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        return x
```

### Training Loop Template

```python
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from typing import Dict, Any, Optional
from pathlib import Path
import logging

logger = logging.getLogger(__name__)

class Trainer:
    """
    Training pipeline for PyTorch models.

    Args:
        model: PyTorch model
        train_loader: Training data loader
        val_loader: Validation data loader
        criterion: Loss function
        optimizer: Optimizer
        device: Device to train on
        checkpoint_dir: Directory to save checkpoints
    """

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        criterion: nn.Module,
        optimizer: optim.Optimizer,
        device: torch.device,
        checkpoint_dir: Path = Path("checkpoints")
    ) -> None:
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.criterion = criterion
        self.optimizer = optimizer
        self.device = device
        self.checkpoint_dir = checkpoint_dir
        self.checkpoint_dir.mkdir(exist_ok=True)

        self.best_val_loss = float('inf')
        self.current_epoch = 0

    def train_epoch(self) -> Dict[str, float]:
        """Train for one epoch."""
        self.model.train()
        total_loss = 0.0
        correct = 0
        total = 0

        for batch_idx, (data, target) in enumerate(self.train_loader):
            data, target = data.to(self.device), target.to(self.device)

            # Zero gradients
            self.optimizer.zero_grad()

            # Forward pass
            output = self.model(data)
            loss = self.criterion(output, target)

            # Backward pass
            loss.backward()
            self.optimizer.step()

            # Statistics
            total_loss += loss.item()
            _, predicted = output.max(1)
            total += target.size(0)
            correct += predicted.eq(target).sum().item()

            if batch_idx % 100 == 0:
                logger.info(
                    f"Train Epoch: {self.current_epoch} "
                    f"[{batch_idx * len(data)}/{len(self.train_loader.dataset)} "
                    f"({100. * batch_idx / len(self.train_loader):.0f}%)] "
                    f"Loss: {loss.item():.6f}"
                )

        return {
            'loss': total_loss / len(self.train_loader),
            'accuracy': 100. * correct / total
        }

    @torch.no_grad()
    def validate(self) -> Dict[str, float]:
        """Validate the model."""
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0

        for data, target in self.val_loader:
            data, target = data.to(self.device), target.to(self.device)
            output = self.model(data)
            loss = self.criterion(output, target)

            total_loss += loss.item()
            _, predicted = output.max(1)
            total += target.size(0)
            correct += predicted.eq(target).sum().item()

        val_loss = total_loss / len(self.val_loader)
        val_acc = 100. * correct / total

        logger.info(
            f"Validation: Average loss: {val_loss:.4f}, "
            f"Accuracy: {correct}/{total} ({val_acc:.2f}%)"
        )

        return {'loss': val_loss, 'accuracy': val_acc}

    def save_checkpoint(self, is_best: bool = False) -> None:
        """Save model checkpoint."""
        checkpoint = {
            'epoch': self.current_epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'best_val_loss': self.best_val_loss,
        }

        # Save regular checkpoint
        checkpoint_path = self.checkpoint_dir / f"checkpoint_epoch_{self.current_epoch}.pt"
        torch.save(checkpoint, checkpoint_path)

        # Save best model
        if is_best:
            best_path = self.checkpoint_dir / "best_model.pt"
            torch.save(checkpoint, best_path)
            logger.info(f"Saved best model with validation loss: {self.best_val_loss:.4f}")

    def train(self, num_epochs: int) -> Dict[str, Any]:
        """
        Train the model for multiple epochs.

        Args:
            num_epochs: Number of epochs to train

        Returns:
            Training history
        """
        history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': []
        }

        for epoch in range(num_epochs):
            self.current_epoch = epoch

            # Train
            train_metrics = self.train_epoch()
            history['train_loss'].append(train_metrics['loss'])
            history['train_acc'].append(train_metrics['accuracy'])

            # Validate
            val_metrics = self.validate()
            history['val_loss'].append(val_metrics['loss'])
            history['val_acc'].append(val_metrics['accuracy'])

            # Save checkpoint
            is_best = val_metrics['loss'] < self.best_val_loss
            if is_best:
                self.best_val_loss = val_metrics['loss']
            self.save_checkpoint(is_best)

        return history
```

### Data Loading and Augmentation

```python
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from pathlib import Path
from typing import Tuple, Optional, Callable
import pandas as pd

class ImageDataset(Dataset):
    """
    Custom dataset for image classification.

    Args:
        data_dir: Directory containing images
        annotations: DataFrame with image paths and labels
        transform: Optional transforms to apply
        target_transform: Optional transforms for labels
    """

    def __init__(
        self,
        data_dir: Path,
        annotations: pd.DataFrame,
        transform: Optional[Callable] = None,
        target_transform: Optional[Callable] = None
    ) -> None:
        self.data_dir = data_dir
        self.annotations = annotations
        self.transform = transform
        self.target_transform = target_transform

    def __len__(self) -> int:
        return len(self.annotations)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        """Get a single item from the dataset."""
        # Load image
        img_path = self.data_dir / self.annotations.iloc[idx]['image_path']
        image = Image.open(img_path).convert('RGB')

        # Get label
        label = self.annotations.iloc[idx]['label']

        # Apply transforms
        if self.transform:
            image = self.transform(image)
        if self.target_transform:
            label = self.target_transform(label)

        return image, label

# Data augmentation for training
train_transform = transforms.Compose([
    transforms.RandomResizedCrop(224),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# Validation transforms (no augmentation)
val_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# Create data loaders
def create_data_loaders(
    data_dir: Path,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    batch_size: int = 32,
    num_workers: int = 4
) -> Tuple[DataLoader, DataLoader]:
    """Create training and validation data loaders."""

    train_dataset = ImageDataset(data_dir, train_df, transform=train_transform)
    val_dataset = ImageDataset(data_dir, val_df, transform=val_transform)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )

    return train_loader, val_loader
```

### Transfer Learning Example

```python
import torch
import torch.nn as nn
from torchvision import models
from typing import Optional

def create_transfer_learning_model(
    num_classes: int,
    pretrained: bool = True,
    freeze_backbone: bool = True
) -> nn.Module:
    """
    Create a transfer learning model using a pretrained ResNet.

    Args:
        num_classes: Number of output classes
        pretrained: Whether to use pretrained weights
        freeze_backbone: Whether to freeze backbone weights

    Returns:
        Modified model for transfer learning
    """
    # Load pretrained model
    model = models.resnet50(pretrained=pretrained)

    # Freeze backbone if specified
    if freeze_backbone:
        for param in model.parameters():
            param.requires_grad = False

    # Replace final layer
    num_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(0.5),
        nn.Linear(num_features, 512),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(512, num_classes)
    )

    return model

# Fine-tuning strategy
def unfreeze_layers(model: nn.Module, num_layers: int = 1) -> None:
    """Gradually unfreeze layers for fine-tuning."""
    # Get all layer names
    layers = list(model.children())

    # Unfreeze last n layers
    for layer in layers[-num_layers:]:
        for param in layer.parameters():
            param.requires_grad = True
```

### Model Evaluation and Metrics

```python
import torch
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    roc_auc_score,
    classification_report
)
from typing import Dict, Tuple, List
import matplotlib.pyplot as plt
import seaborn as sns

class ModelEvaluator:
    """Evaluate model performance with various metrics."""

    def __init__(self, num_classes: int, class_names: Optional[List[str]] = None):
        self.num_classes = num_classes
        self.class_names = class_names or [f"Class {i}" for i in range(num_classes)]

    @torch.no_grad()
    def evaluate(
        self,
        model: nn.Module,
        data_loader: DataLoader,
        device: torch.device
    ) -> Dict[str, any]:
        """
        Evaluate model on a dataset.

        Args:
            model: Model to evaluate
            data_loader: Data loader
            device: Device to run on

        Returns:
            Dictionary of evaluation metrics
        """
        model.eval()

        all_preds = []
        all_targets = []
        all_probs = []

        for data, target in data_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)

            # Get predictions and probabilities
            probs = torch.softmax(output, dim=1)
            _, predicted = output.max(1)

            all_preds.extend(predicted.cpu().numpy())
            all_targets.extend(target.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

        # Convert to numpy arrays
        all_preds = np.array(all_preds)
        all_targets = np.array(all_targets)
        all_probs = np.array(all_probs)

        # Calculate metrics
        accuracy = accuracy_score(all_targets, all_preds)
        precision, recall, f1, _ = precision_recall_fscore_support(
            all_targets, all_preds, average='weighted'
        )

        # Confusion matrix
        cm = confusion_matrix(all_targets, all_preds)

        # ROC AUC (for multi-class)
        try:
            auc = roc_auc_score(
                all_targets,
                all_probs,
                multi_class='ovr',
                average='weighted'
            )
        except:
            auc = None

        return {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'auc': auc,
            'confusion_matrix': cm,
            'classification_report': classification_report(
                all_targets, all_preds, target_names=self.class_names
            )
        }

    def plot_confusion_matrix(self, cm: np.ndarray, save_path: Optional[Path] = None):
        """Plot confusion matrix."""
        plt.figure(figsize=(10, 8))
        sns.heatmap(
            cm,
            annot=True,
            fmt='d',
            cmap='Blues',
            xticklabels=self.class_names,
            yticklabels=self.class_names
        )
        plt.title('Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')

        if save_path:
            plt.savefig(save_path)
        plt.show()
```

### Hugging Face Transformers Example

```python
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer
)
from datasets import load_dataset
import torch

def fine_tune_transformer(
    model_name: str = "bert-base-uncased",
    num_labels: int = 2,
    output_dir: str = "model_output"
) -> None:
    """
    Fine-tune a transformer model for text classification.

    Args:
        model_name: Pretrained model name
        num_labels: Number of output labels
        output_dir: Directory to save model
    """
    # Load tokenizer and model
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=num_labels
    )

    # Load and prepare dataset
    dataset = load_dataset("imdb")

    def tokenize_function(examples):
        return tokenizer(
            examples["text"],
            padding="max_length",
            truncation=True,
            max_length=512
        )

    tokenized_datasets = dataset.map(tokenize_function, batched=True)

    # Training arguments
    training_args = TrainingArguments(
        output_dir=output_dir,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        learning_rate=2e-5,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,
        num_train_epochs=3,
        weight_decay=0.01,
        logging_dir=f"{output_dir}/logs",
        logging_steps=100,
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
    )

    # Define metrics
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support

    def compute_metrics(eval_pred):
        predictions, labels = eval_pred
        predictions = predictions.argmax(axis=-1)
        precision, recall, f1, _ = precision_recall_fscore_support(
            labels, predictions, average='weighted'
        )
        acc = accuracy_score(labels, predictions)
        return {
            'accuracy': acc,
            'f1': f1,
            'precision': precision,
            'recall': recall
        }

    # Create trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_datasets["train"],
        eval_dataset=tokenized_datasets["test"],
        compute_metrics=compute_metrics,
    )

    # Train
    trainer.train()

    # Save model
    trainer.save_model(output_dir)
```

### MLflow Experiment Tracking

```python
import mlflow
import mlflow.pytorch
from typing import Dict, Any

class MLflowTracker:
    """Track experiments with MLflow."""

    def __init__(self, experiment_name: str):
        mlflow.set_experiment(experiment_name)

    def log_params(self, params: Dict[str, Any]) -> None:
        """Log hyperparameters."""
        for key, value in params.items():
            mlflow.log_param(key, value)

    def log_metrics(self, metrics: Dict[str, float], step: Optional[int] = None) -> None:
        """Log metrics."""
        for key, value in metrics.items():
            mlflow.log_metric(key, value, step=step)

    def log_model(self, model: nn.Module, artifact_path: str = "model") -> None:
        """Log PyTorch model."""
        mlflow.pytorch.log_model(model, artifact_path)

    def log_artifact(self, file_path: Path) -> None:
        """Log artifact file."""
        mlflow.log_artifact(str(file_path))

# Usage example
def train_with_mlflow(config: Dict[str, Any]) -> None:
    """Train model with MLflow tracking."""
    tracker = MLflowTracker("my_experiment")

    with mlflow.start_run():
        # Log hyperparameters
        tracker.log_params({
            'learning_rate': config['lr'],
            'batch_size': config['batch_size'],
            'num_epochs': config['epochs'],
            'model_architecture': config['model']
        })

        # Training loop
        for epoch in range(config['epochs']):
            train_metrics = train_epoch()
            val_metrics = validate()

            # Log metrics
            tracker.log_metrics({
                'train_loss': train_metrics['loss'],
                'train_acc': train_metrics['accuracy'],
                'val_loss': val_metrics['loss'],
                'val_acc': val_metrics['accuracy']
            }, step=epoch)

        # Log final model
        tracker.log_model(model)
```

## Model Deployment

### FastAPI Model Serving

```python
from fastapi import FastAPI, File, UploadFile
from pydantic import BaseModel
import torch
from torchvision import transforms
from PIL import Image
import io

app = FastAPI()

# Load model
model = torch.load("model.pt")
model.eval()

# Define transforms
transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

class PredictionResponse(BaseModel):
    """Response model for predictions."""
    predicted_class: int
    confidence: float
    class_probabilities: Dict[int, float]

@app.post("/predict", response_model=PredictionResponse)
async def predict(file: UploadFile = File(...)):
    """
    Predict image class.

    Args:
        file: Uploaded image file

    Returns:
        Prediction response
    """
    # Read and preprocess image
    contents = await file.read()
    image = Image.open(io.BytesIO(contents)).convert('RGB')
    input_tensor = transform(image).unsqueeze(0)

    # Make prediction
    with torch.no_grad():
        output = model(input_tensor)
        probabilities = torch.softmax(output, dim=1)[0]
        predicted_class = probabilities.argmax().item()
        confidence = probabilities[predicted_class].item()

    return PredictionResponse(
        predicted_class=predicted_class,
        confidence=confidence,
        class_probabilities={
            i: prob.item() for i, prob in enumerate(probabilities)
        }
    )

@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy"}
```

## Best Practices

### Model Development
1. **Start simple**: Begin with baseline models before complex architectures
2. **Validate early**: Use validation sets to catch overfitting
3. **Track experiments**: Use MLflow or W&B for all experiments
4. **Version data**: Use DVC for data version control
5. **Reproducibility**: Set random seeds, document dependencies

### Training
1. **Learning rate scheduling**: Use learning rate decay
2. **Early stopping**: Stop training when validation loss plateaus
3. **Gradient clipping**: Prevent exploding gradients
4. **Mixed precision**: Use AMP for faster training
5. **Regularization**: Apply dropout, weight decay, data augmentation

### Deployment
1. **Model optimization**: Use ONNX, TensorRT, quantization
2. **Monitoring**: Track model performance in production
3. **A/B testing**: Test new models against baselines
4. **Versioning**: Version models and track lineage
5. **Scalability**: Use batch prediction, caching, load balancing

This skill empowers you to build production-ready machine learning systems with modern tools and best practices.
