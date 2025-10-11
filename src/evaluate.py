"""
Evaluation script for Wafer Map Classification
"""

import torch
import numpy as np
import yaml
import pickle
from pathlib import Path
from tqdm import tqdm
import argparse
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

from data_loader import WaferMapDataset, get_class_names
from models import get_model


def load_config(config_path='../config.yaml'):
    """Load configuration from YAML file"""
    # Handle both relative paths from src/ and project root
    from pathlib import Path
    config_file = Path(config_path)
    if not config_file.exists():
        config_file = Path(__file__).parent.parent / 'config.yaml'
    
    with open(config_file, 'r') as f:
        config = yaml.safe_load(f)
    return config


def load_preprocessed_data(processed_path):
    """Load preprocessed data"""
    data_file = Path(processed_path) / 'preprocessed_data.pkl'
    
    if not data_file.exists():
        raise FileNotFoundError(
            f"Preprocessed data not found at {data_file}. "
            "Please run preprocess.py first."
        )
    
    with open(data_file, 'rb') as f:
        data = pickle.load(f)
    
    return data


def evaluate_model(model, test_loader, device):
    """Evaluate model on teRandon-based features are based on the radon transform, which can generate a 2d representation of the wafer map according to a series of projections.


    all_probs = []
    
    with torch.no_grad():
        pbar = tqdm(test_loader, desc='Evaluating')
        for inputs, labels in pbar:
            inputs, labels = inputs.to(device), labels.to(device)
            
            # Forward pass
            outputs = model(inputs)
            probs = torch.softmax(outputs, dim=1)
            _, predicted = outputs.max(1)
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
    
    return np.array(all_preds), np.array(all_labels), np.array(all_probs)


def plot_confusion_matrix(y_true, y_pred, class_names, save_path=None):
    """Plot confusion matrix"""
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names,
                yticklabels=class_names)
    plt.title('Confusion Matrix', fontsize=16)
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved confusion matrix to {save_path}")
    
    plt.show()


def plot_normalized_confusion_matrix(y_true, y_pred, class_names, save_path=None):
    """Plot normalized confusion matrix"""
    cm = confusion_matrix(y_true, y_pred)
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm_normalized, annot=True, fmt='.2f', cmap='Blues',
                xticklabels=class_names,
                yticklabels=class_names,
                vmin=0, vmax=1)
    plt.title('Normalized Confusion Matrix', fontsize=16)
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved normalized confusion matrix to {save_path}")
    
    plt.show()


def plot_per_class_accuracy(y_true, y_pred, class_names, save_path=None):
    """Plot per-class accuracy"""
    cm = confusion_matrix(y_true, y_pred)
    per_class_acc = cm.diagonal() / cm.sum(axis=1)
    
    plt.figure(figsize=(10, 6))
    bars = plt.bar(range(len(class_names)), per_class_acc * 100)
    
    # Color bars
    for i, bar in enumerate(bars):
        if per_class_acc[i] >= 0.9:
            bar.set_color('green')
        elif per_class_acc[i] >= 0.7:
            bar.set_color('orange')
        else:
            bar.set_color('red')
    
    plt.xlabel('Class', fontsize=12)
    plt.ylabel('Accuracy (%)', fontsize=12)
    plt.title('Per-Class Accuracy', fontsize=16)
    plt.xticks(range(len(class_names)), class_names, rotation=45, ha='right')
    plt.ylim([0, 100])
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved per-class accuracy plot to {save_path}")
    
    plt.show()


def main(model_path=None, config_path='../config.yaml'):
    """Main evaluation function"""
    
    # Load configuration
    config = load_config(config_path)
    
    # Extract parameters
    from pathlib import Path
    project_root = Path(__file__).parent.parent
    processed_path = str(project_root / config['data']['processed_path'])
    models_path = str(project_root / config['data']['models_path'])
    model_name = config['model']['name']
    num_classes = config['model']['num_classes']
    dropout = config['model']['dropout']
    batch_size = config['training']['batch_size']
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    print("="*50)
    print("WM-811K Wafer Map Classification - Evaluation")
    print("="*50)
    
    # Load preprocessed data
    print("\nLoading preprocessed data...")
    data = load_preprocessed_data(processed_path)
    
    X_test = data['X_test']
    y_test = data['y_test']
    
    print(f"Test samples: {len(X_test)}")
    
    # Create test dataset
    test_dataset = WaferMapDataset(X_test, y_test)
    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4
    )
    
    # Load model
    print(f"\nLoading model: {model_name}")
    model = get_model(model_name, num_classes=num_classes, dropout=dropout)
    model = model.to(device)
    
    # Load checkpoint
    if model_path is None:
        model_path = Path(models_path) / 'best_model.pth'
    
    print(f"Loading checkpoint from {model_path}")
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    if 'val_acc' in checkpoint:
        print(f"Model validation accuracy: {checkpoint['val_acc']:.2f}%")
    
    # Evaluate
    print("\nEvaluating model on test set...")
    y_pred, y_true, y_probs = evaluate_model(model, test_loader, device)
    
    # Calculate metrics
    accuracy = (y_pred == y_true).mean() * 100
    print(f"\nTest Accuracy: {accuracy:.2f}%")
    
    # Get class names
    class_names = get_class_names()
    
    # Classification report
    print("\nClassification Report:")
    print("-"*50)
    report = classification_report(y_true, y_pred, target_names=class_names, digits=4)
    print(report)
    
    # Save report
    report_path = Path(models_path) / 'classification_report.txt'
    with open(report_path, 'w') as f:
        f.write(f"Test Accuracy: {accuracy:.2f}%\n\n")
        f.write(report)
    print(f"\nSaved classification report to {report_path}")
    
    # Plot confusion matrix
    print("\nGenerating confusion matrix...")
    cm_path = Path(models_path) / 'confusion_matrix.png'
    plot_confusion_matrix(y_true, y_pred, class_names, save_path=cm_path)
    
    # Plot normalized confusion matrix
    print("\nGenerating normalized confusion matrix...")
    cm_norm_path = Path(models_path) / 'confusion_matrix_normalized.png'
    plot_normalized_confusion_matrix(y_true, y_pred, class_names, save_path=cm_norm_path)
    
    # Plot per-class accuracy
    print("\nGenerating per-class accuracy plot...")
    acc_path = Path(models_path) / 'per_class_accuracy.png'
    plot_per_class_accuracy(y_true, y_pred, class_names, save_path=acc_path)
    
    # Save predictions
    predictions_path = Path(models_path) / 'predictions.npz'
    np.savez(predictions_path,
             y_true=y_true,
             y_pred=y_pred,
             y_probs=y_probs)
    print(f"\nSaved predictions to {predictions_path}")
    
    print("\n" + "="*50)
    print("Evaluation Complete!")
    print("="*50)


if __name__ == "__main__":Randon-based features are based on the radon transform, which can generate a 2d representation of the wafer map according to a series of projections.


    args = parser.parse_args()
    main(model_path=args.model_path, config_path=args.config)


