"""
Visualization utilities for Wafer Map data
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
import yaml
import json
from pathlib import Path
import argparse

from data_loader import get_class_names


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
    
    with open(data_file, 'rb') as f:
        data = pickle.load(f)
    
    return data


def plot_wafer_map(wafer_map, title=None):
    """Plot a single wafer map"""
    fig, ax = plt.subplots(figsize=(6, 6))
    
    # Plot wafer map
    im = ax.imshow(wafer_map, cmap='hot', interpolation='nearest')
    
    if title:
        ax.set_title(title, fontsize=14, fontweight='bold')
    
    ax.set_xlabel('X Position')
    ax.set_ylabel('Y Position')
    
    # Add colorbar
    plt.colorbar(im, ax=ax, label='Defect Intensity')
    
    plt.tight_layout()
    return fig


def plot_sample_wafer_maps(X, y, class_names, num_samples=9, save_path=None):
    """Plot sample wafer maps for each class"""
    num_classes = len(class_names)
    
    fig, axes = plt.subplots(3, 3, figsize=(15, 15))
    axes = axes.ravel()
    
    for class_idx in range(min(num_classes, 9)):
        # Get samples for this class
        class_samples = X[y == class_idx]
        
        if len(class_samples) > 0:
            # Pick a random sample
            sample_idx = np.random.randint(0, len(class_samples))
            sample = class_samples[sample_idx]
            
            # Plot
            axes[class_idx].imshow(sample, cmap='hot', interpolation='nearest')
            axes[class_idx].set_title(f'{class_names[class_idx]}\n({len(class_samples)} samples)',
                                     fontsize=12, fontweight='bold')
            axes[class_idx].axis('off')
        else:
            axes[class_idx].text(0.5, 0.5, 'No samples', 
                               ha='center', va='center',
                               transform=axes[class_idx].transAxes)
            axes[class_idx].set_title(class_names[class_idx], fontsize=12)
            axes[class_idx].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved sample wafer maps to {save_path}")
    
    plt.show()


def plot_class_distribution(y, class_names, save_path=None):
    """Plot class distribution"""
    unique, counts = np.unique(y, return_counts=True)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    # Bar plot
    colors = sns.color_palette('husl', len(unique))
    bars = ax1.bar(range(len(unique)), counts, color=colors)
    ax1.set_xlabel('Class', fontsize=12)
    ax1.set_ylabel('Number of Samples', fontsize=12)
    ax1.set_title('Class Distribution', fontsize=16, fontweight='bold')
    ax1.set_xticks(range(len(unique)))
    ax1.set_xticklabels([class_names[i] for i in unique], rotation=45, ha='right')
    ax1.grid(axis='y', alpha=0.3)
    
    # Add count labels on bars
    for bar, count in zip(bars, counts):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height,
                f'{int(count)}\n({count/sum(counts)*100:.1f}%)',
                ha='center', va='bottom', fontsize=9)
    
    # Pie chart
    ax2.pie(counts, labels=[class_names[i] for i in unique], autopct='%1.1f%%',
            colors=colors, startangle=90)
    ax2.set_title('Class Distribution (Percentage)', fontsize=16, fontweight='bold')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved class distribution plot to {save_path}")
    
    plt.show()


def plot_training_history(history_path, save_path=None):
    """Plot training history"""
    with open(history_path, 'r') as f:
        history = json.load(f)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    epochs = range(1, len(history['train_loss']) + 1)
    
    # Loss plot
    ax1.plot(epochs, history['train_loss'], 'b-', label='Training Loss', linewidth=2)
    ax1.plot(epochs, history['val_loss'], 'r-', label='Validation Loss', linewidth=2)
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Loss', fontsize=12)
    ax1.set_title('Training and Validation Loss', fontsize=16, fontweight='bold')
    ax1.legend(fontsize=11)
    ax1.grid(alpha=0.3)
    
    # Accuracy plot
    ax2.plot(epochs, history['train_acc'], 'b-', label='Training Accuracy', linewidth=2)
    ax2.plot(epochs, history['val_acc'], 'r-', label='Validation Accuracy', linewidth=2)
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Accuracy (%)', fontsize=12)
    ax2.set_title('Training and Validation Accuracy', fontsize=16, fontweight='bold')
    ax2.legend(fontsize=11)
    ax2.grid(alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved training history plot to {save_path}")
    
    plt.show()


def plot_multiple_samples_per_class(X, y, class_names, samples_per_class=5, save_path=None):
    """Plot multiple sample wafer maps for each class"""
    num_classes = len(class_names)
    
    fig, axes = plt.subplots(num_classes, samples_per_class, 
                            figsize=(3*samples_per_class, 3*num_classes))
    
    for class_idx in range(num_classes):
        # Get samples for this class
        class_samples = X[y == class_idx]
        
        for sample_idx in range(samples_per_class):
            ax = axes[class_idx, sample_idx] if num_classes > 1 else axes[sample_idx]
            
            if sample_idx < len(class_samples):
                # Pick a random sample
                rand_idx = np.random.randint(0, len(class_samples))
                sample = class_samples[rand_idx]
                
                # Plot
                ax.imshow(sample, cmap='hot', interpolation='nearest')
                if sample_idx == 0:
                    ax.set_ylabel(class_names[class_idx], fontsize=12, fontweight='bold')
                ax.axis('off')
            else:
                ax.axis('off')
    
    plt.suptitle('Sample Wafer Maps by Class', fontsize=16, fontweight='bold', y=0.995)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved multiple samples plot to {save_path}")
    
    plt.show()


def visualize_errors(predictions_path, X_test, class_names, num_samples=20, save_path=None):
    """Visualize misclassified samples"""
    # Load predictions
    predictions = np.load(predictions_path)
    y_true = predictions['y_true']
    y_pred = predictions['y_pred']
    
    # Find misclassified samples
    misclassified_idx = np.where(y_true != y_pred)[0]
    
    if len(misclassified_idx) == 0:
        print("No misclassified samples found!")
        return
    
    # Sample random misclassified examples
    num_samples = min(num_samples, len(misclassified_idx))
    sample_indices = np.random.choice(misclassified_idx, num_samples, replace=False)
    
    # Plot
    cols = 5
    rows = (num_samples + cols - 1) // cols
    
    fig, axes = plt.subplots(rows, cols, figsize=(3*cols, 3*rows))
    axes = axes.ravel() if num_samples > 1 else [axes]
    
    for i, idx in enumerate(sample_indices):
        axes[i].imshow(X_test[idx], cmap='hot', interpolation='nearest')
        axes[i].set_title(f'True: {class_names[y_true[idx]]}\nPred: {class_names[y_pred[idx]]}',
                         fontsize=9)
        axes[i].axis('off')
    
    # Hide extra subplots
    for i in range(num_samples, len(axes)):
        axes[i].axis('off')
    
    plt.suptitle('Misclassified Samples', fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved misclassified samples plot to {save_path}")
    
    plt.show()


def main(config_path='../config.yaml'):
    """Main visualization function"""
    
    # Load configuration
    config = load_config(config_path)
    
    from pathlib import Path
    project_root = Path(__file__).parent.parent
    processed_path = str(project_root / config['data']['processed_path'])
    models_path = str(project_root / config['data']['models_path'])
    
    print("="*50)
    print("WM-811K Wafer Map - Visualization")
    print("="*50)
    
    # Load preprocessed data
    print("\nLoading preprocessed data...")
    data = load_preprocessed_data(processed_path)
    
    X_train = data['X_train']
    y_train = data['y_train']
    X_test = data['X_test']
    y_test = data['y_test']
    
    class_names = get_class_names()
    
    # Create output directory for visualizations
    vis_path = Path(models_path) / 'visualizations'
    vis_path.mkdir(exist_ok=True)
    
    # Plot class distribution
    print("\n1. Plotting class distribution...")
    plot_class_distribution(y_train, class_names, 
                           save_path=vis_path / 'class_distribution.png')
    
    # Plot sample wafer maps
    print("\n2. Plotting sample wafer maps...")
    plot_sample_wafer_maps(X_train, y_train, class_names,
                          save_path=vis_path / 'sample_wafer_maps.png')
    
    # Plot multiple samples per class
    print("\n3. Plotting multiple samples per class...")
    plot_multiple_samples_per_class(X_train, y_train, class_names, samples_per_class=5,
                                   save_path=vis_path / 'multiple_samples_per_class.png')
    
    # Plot training history if available
    history_path = Path(models_path) / 'training_history.json'
    if history_path.exists():
        print("\n4. Plotting training history...")
        plot_training_history(history_path,
                            save_path=vis_path / 'training_history.png')
    else:
        print("\n4. Training history not found. Skipping...")
    
    # Visualize errors if predictions are available
    predictions_path = Path(models_path) / 'predictions.npz'
    if predictions_path.exists():
        print("\n5. Visualizing misclassified samples...")
        visualize_errors(predictions_path, X_test, class_names, num_samples=20,
                        save_path=vis_path / 'misclassified_samples.png')
    else:
        print("\n5. Predictions not found. Skipping error visualization...")
    
    print("\n" + "="*50)
    print("Visualization Complete!")
    print(f"Plots saved to: {vis_path}")
    print("="*50)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Visualize Wafer Map Data')
    parser.add_argument('--config', type=str, default='../config.yaml',
                       help='Path to config file')
    
    args = parser.parse_args()
    main(config_path=args.config)


