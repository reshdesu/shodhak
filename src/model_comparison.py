"""
Model Comparison: Interpretable vs Abstract Models
For Semiconductor Engineers

Compares:
- INTERPRETABLE: Classical ML (Random Forest, SVM, Decision Trees)
  → Engineers can understand and explain decisions
  → Feature importance shows what matters
  → Fast training and inference
  
- ABSTRACT: Deep Learning (CNN)
  → Black box, hard to explain
  → May achieve higher accuracy
  → Requires more data and compute
"""

import numpy as np
import pickle
import yaml
import torch
from pathlib import Path
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import time
from typing import Dict, Tuple

from classical_models import extract_features_from_dataset, get_feature_names
from data_loader import WaferMapDataset, get_class_names
from models import get_model


def load_config(config_path='../config.yaml'):
    """Load configuration"""
    config_file = Path(config_path)
    if not config_file.exists():
        config_file = Path(__file__).parent.parent / 'config.yaml'
    with open(config_file, 'r') as f:
        return yaml.safe_load(f)


def load_models(models_path: str) -> Dict:
    """Load all trained models"""
    models = {}
    
    # Load classical models
    classical_names = ['randomforest', 'gradientboosting', 'svm', 'decisiontree']
    for name in classical_names:
        model_file = Path(models_path) / f'{name}_model.pkl'
        if model_file.exists():
            with open(model_file, 'rb') as f:
                models[f'Classical_{name.capitalize()}'] = pickle.load(f)
    
    # Load deep learning model
    dl_model_file = Path(models_path) / 'best_model.pth'
    if dl_model_file.exists():
        config = load_config()
        num_classes = config['model']['num_classes']
        dropout = config['model']['dropout']
        
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        dl_model = get_model('WaferCNN', num_classes=num_classes, dropout=dropout)
        checkpoint = torch.load(dl_model_file, map_location=device)
        dl_model.load_state_dict(checkpoint['model_state_dict'])
        dl_model.to(device)
        dl_model.eval()
        models['Abstract_DeepLearning_CNN'] = dl_model
    
    return models


def evaluate_classical_model(model, X_features: np.ndarray, y_true: np.ndarray) -> Tuple[float, np.ndarray, float]:
    """Evaluate a classical ML model"""
    start_time = time.time()
    y_pred = model.predict(X_features)
    inference_time = time.time() - start_time
    
    accuracy = accuracy_score(y_true, y_pred) * 100
    return accuracy, y_pred, inference_time


def evaluate_deep_learning_model(model, X_wafer_maps: np.ndarray, y_true: np.ndarray) -> Tuple[float, np.ndarray, float]:
    """Evaluate deep learning model"""
    device = next(model.parameters()).device
    dataset = WaferMapDataset(X_wafer_maps, y_true)
    loader = torch.utils.data.DataLoader(dataset, batch_size=128, shuffle=False)
    
    all_preds = []
    start_time = time.time()
    
    with torch.no_grad():
        for inputs, _ in loader:
            inputs = inputs.to(device)
            outputs = model(inputs)
            _, predicted = outputs.max(1)
            all_preds.extend(predicted.cpu().numpy())
    
    inference_time = time.time() - start_time
    y_pred = np.array(all_preds)
    accuracy = accuracy_score(y_true, y_pred) * 100
    
    return accuracy, y_pred, inference_time


def create_comparison_report(results: Dict, save_path: Path):
    """Create comprehensive comparison report"""
    
    report = []
    report.append("="*80)
    report.append("MODEL COMPARISON: INTERPRETABLE vs ABSTRACT")
    report.append("For Semiconductor Engineers")
    report.append("="*80)
    report.append("")
    
    report.append("QUESTION: Should we use classical ML or deep learning?")
    report.append("")
    report.append("INTERPRETABLE MODELS (Classical ML):")
    report.append("  ✓ Engineers can understand decisions")
    report.append("  ✓ Feature importance shows what matters")
    report.append("  ✓ Can explain to management/customers")
    report.append("  ✓ Fast training and inference")
    report.append("  ✓ Works with small datasets")
    report.append("  ✗ May have lower accuracy")
    report.append("")
    report.append("ABSTRACT MODELS (Deep Learning):")
    report.append("  ✓ May achieve higher accuracy")
    report.append("  ✓ Learns complex patterns automatically")
    report.append("  ✗ Black box - hard to explain")
    report.append("  ✗ Requires more data and compute")
    report.append("  ✗ Slower training")
    report.append("  ✗ Engineers can't understand why")
    report.append("")
    report.append("="*80)
    report.append("RESULTS COMPARISON")
    report.append("="*80)
    report.append("")
    report.append(f"{'Model Type':<35} {'Accuracy':<12} {'Inference Time':<15} {'Interpretable'}")
    report.append("-"*80)
    
    # Sort by accuracy
    sorted_results = sorted(results.items(), key=lambda x: x[1]['accuracy'], reverse=True)
    
    for name, result in sorted_results:
        model_type = "Classical ML" if "Classical" in name else "Deep Learning"
        interpretable = "✓ YES" if "Classical" in name else "✗ NO"
        report.append(
            f"{name:<35} {result['accuracy']:>6.2f}%     "
            f"{result['inference_time']:>8.3f}s        {interpretable}"
        )
    
    report.append("")
    report.append("="*80)
    report.append("ANALYSIS")
    report.append("="*80)
    
    # Find best classical and best abstract
    classical_results = {k: v for k, v in results.items() if "Classical" in k}
    abstract_results = {k: v for k, v in results.items() if "Abstract" in k}
    
    if classical_results:
        best_classical = max(classical_results.items(), key=lambda x: x[1]['accuracy'])
        report.append(f"\nBest Interpretable Model: {best_classical[0]}")
        report.append(f"  Accuracy: {best_classical[1]['accuracy']:.2f}%")
        report.append(f"  Inference Time: {best_classical[1]['inference_time']:.3f}s")
    
    if abstract_results:
        best_abstract = max(abstract_results.items(), key=lambda x: x[1]['accuracy'])
        report.append(f"\nBest Abstract Model: {best_abstract[0]}")
        report.append(f"  Accuracy: {best_abstract[1]['accuracy']:.2f}%")
        report.append(f"  Inference Time: {best_abstract[1]['inference_time']:.3f}s")
    
    if classical_results and abstract_results:
        acc_diff = best_abstract[1]['accuracy'] - best_classical[1]['accuracy']
        report.append(f"\nAccuracy Difference: {acc_diff:+.2f}%")
        
        report.append("\n" + "-"*80)
        report.append("RECOMMENDATION FOR ENGINEERS:")
        report.append("-"*80)
        
        if abs(acc_diff) < 2:
            report.append("\n✓ USE CLASSICAL ML (Interpretable)")
            report.append(f"  → Accuracy difference is minimal ({acc_diff:+.2f}%)")
            report.append("  → You can explain decisions to management")
            report.append("  → Engineers understand the logic")
            report.append("  → Faster and simpler to deploy")
        elif acc_diff > 5:
            report.append("\n⚠ CONSIDER DEEP LEARNING (Abstract)")
            report.append(f"  → {acc_diff:.2f}% accuracy improvement")
            report.append("  → BUT: Cannot explain decisions")
            report.append("  → Consider if accuracy is critical")
            report.append("  → May need to justify to customers")
        else:
            report.append("\n⚖ TRADE-OFF DECISION REQUIRED")
            report.append(f"  → Deep learning gives {acc_diff:.2f}% better accuracy")
            report.append("  → Classical ML is interpretable")
            report.append("  → Decision depends on:")
            report.append("    • Regulatory requirements (explainability)")
            report.append("    • Customer requirements (transparency)")
            report.append("    • Accuracy vs interpretability priority")
    
    report.append("\n" + "="*80)
    
    with open(save_path, 'w') as f:
        f.write('\n'.join(report))
    
    print('\n'.join(report))


def plot_accuracy_comparison(results: Dict, save_path: Path):
    """Plot accuracy comparison"""
    names = list(results.keys())
    accuracies = [results[k]['accuracy'] for k in names]
    colors = ['#2ecc71' if 'Classical' in name else '#e74c3c' for name in names]
    
    plt.figure(figsize=(14, 8))
    bars = plt.barh(range(len(names)), accuracies, color=colors)
    plt.yticks(range(len(names)), names, fontsize=11)
    plt.xlabel('Accuracy (%)', fontsize=13, fontweight='bold')
    plt.title('Model Comparison: Interpretable vs Abstract\n'
              'Which approach is better for semiconductor engineers?', 
              fontsize=15, fontweight='bold')
    plt.xlim([0, 100])
    plt.grid(axis='x', alpha=0.3)
    
    # Add value labels
    for i, (bar, acc) in enumerate(zip(bars, accuracies)):
        plt.text(acc + 1, i, f'{acc:.2f}%', va='center', fontsize=10, fontweight='bold')
    
    # Add legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='#2ecc71', label='Interpretable (Classical ML)'),
        Patch(facecolor='#e74c3c', label='Abstract (Deep Learning)')
    ]
    plt.legend(handles=legend_elements, loc='lower right', fontsize=11)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved accuracy comparison to {save_path}")
    plt.close()


def plot_speed_vs_accuracy(results: Dict, save_path: Path):
    """Plot speed vs accuracy trade-off"""
    fig, ax = plt.subplots(figsize=(12, 8))
    
    for name, result in results.items():
        marker = 'o' if 'Classical' in name else 's'
        color = '#2ecc71' if 'Classical' in name else '#e74c3c'
        size = 200
        
        ax.scatter(result['inference_time'], result['accuracy'], 
                  s=size, marker=marker, color=color, alpha=0.7,
                  edgecolors='black', linewidth=1.5)
        
        # Add label
        offset = 0.5 if 'Classical' in name else -0.5
        ax.text(result['inference_time'], result['accuracy'] + offset,
               name.replace('Classical_', '').replace('Abstract_', ''),
               ha='center', fontsize=9, fontweight='bold')
    
    ax.set_xlabel('Inference Time (seconds)', fontsize=13, fontweight='bold')
    ax.set_ylabel('Accuracy (%)', fontsize=13, fontweight='bold')
    ax.set_title('Speed vs Accuracy Trade-off\n'
                 'Faster inference → Better for production', 
                 fontsize=15, fontweight='bold')
    ax.grid(True, alpha=0.3)
    
    # Add legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='#2ecc71', label='Interpretable (Classical ML)'),
        Patch(facecolor='#e74c3c', label='Abstract (Deep Learning)')
    ]
    ax.legend(handles=legend_elements, loc='lower right', fontsize=11)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved speed vs accuracy plot to {save_path}")
    plt.close()


def main():
    """Main comparison function"""
    
    print("\n" + "="*80)
    print("MODEL COMPARISON FOR SEMICONDUCTOR ENGINEERS")
    print("Interpretable (Classical ML) vs Abstract (Deep Learning)")
    print("="*80)
    
    # Load config
    config = load_config()
    project_root = Path(__file__).parent.parent
    processed_path = str(project_root / config['data']['processed_path'])
    models_path = str(project_root / config['data']['models_path'])
    
    # Load preprocessed data
    print("\nLoading test data...")
    data_file = Path(processed_path) / 'preprocessed_data.pkl'
    with open(data_file, 'rb') as f:
        data = pickle.load(f)
    
    X_test = data['X_test']
    y_test = data['y_test']
    print(f"Test samples: {len(X_test)}")
    
    # Extract features for classical models
    print("\nExtracting features for classical models...")
    X_test_features = extract_features_from_dataset(X_test)
    
    # Load all models
    print("\nLoading trained models...")
    models = load_models(models_path)
    print(f"Loaded {len(models)} models")
    
    # Evaluate all models
    results = {}
    
    print("\n" + "="*80)
    print("EVALUATING MODELS")
    print("="*80)
    
    for name, model in models.items():
        print(f"\nEvaluating {name}...")
        
        if 'Classical' in name:
            accuracy, y_pred, inference_time = evaluate_classical_model(
                model, X_test_features, y_test
            )
        else:  # Deep Learning
            accuracy, y_pred, inference_time = evaluate_deep_learning_model(
                model, X_test, y_test
            )
        
        results[name] = {
            'accuracy': accuracy,
            'inference_time': inference_time,
            'predictions': y_pred
        }
        
        print(f"  Accuracy: {accuracy:.2f}%")
        print(f"  Inference Time: {inference_time:.3f}s")
    
    # Create comparison report
    print("\n" + "="*80)
    print("GENERATING COMPARISON REPORT")
    print("="*80)
    
    output_dir = Path(models_path) / 'comparison'
    output_dir.mkdir(exist_ok=True)
    
    # Generate report
    report_path = output_dir / 'model_comparison_report.txt'
    create_comparison_report(results, report_path)
    
    # Generate plots
    print("\nGenerating comparison visualizations...")
    plot_accuracy_comparison(results, output_dir / 'accuracy_comparison.png')
    plot_speed_vs_accuracy(results, output_dir / 'speed_vs_accuracy.png')
    
    print("\n" + "="*80)
    print("✅ COMPARISON COMPLETE!")
    print("="*80)
    print(f"\nResults saved to: {output_dir}/")
    print("\nFiles generated:")
    print("  • model_comparison_report.txt - Detailed analysis")
    print("  • accuracy_comparison.png - Accuracy bar chart")
    print("  • speed_vs_accuracy.png - Speed vs accuracy trade-off")
    print("\n" + "="*80)


if __name__ == "__main__":
    main()

