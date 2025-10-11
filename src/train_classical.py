"""
Train Classical ML Models for Semiconductor Engineers
Features interpretable spatial patterns from wafer maps
"""

import numpy as np
import pickle
import yaml
from pathlib import Path
from sklearn.metrics import classification_report, confusion_matrix, f1_score
import matplotlib.pyplot as plt
import seaborn as sns

from classical_models import (
    extract_features_from_dataset,
    train_classical_models,
    explain_feature_importance,
    get_feature_names
)
from data_loader import get_class_names


def load_config(config_path='../config.yaml'):
    """Load configuration from YAML file"""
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


def main():
    """Main training function for classical models"""
    
    # Load configuration
    config = load_config()
    
    project_root = Path(__file__).parent.parent
    processed_path = str(project_root / config['data']['processed_path'])
    models_path = str(project_root / config['data']['models_path'])
    
    print("="*70)
    print("CLASSICAL ML FOR SEMICONDUCTOR ENGINEERS")
    print("="*70)
    print("\nThese models provide:")
    print("  - Interpretable features (center of mass, symmetry, zones)")
    print("  - Feature importance rankings")
    print("  - Explainable predictions")
    print("  - Fast training and inference")
    print("  - No black-box neural networks")
    print("="*70)
    
    # Load preprocessed data
    print("\nLoading preprocessed data...")
    data = load_preprocessed_data(processed_path)
    
    X_train = data['X_train']
    y_train = data['y_train']
    X_val = data['X_val']
    y_val = data['y_val']
    X_test = data['X_test']
    y_test = data['y_test']
    
    print(f"Train samples: {len(X_train)}")
    print(f"Val samples: {len(X_val)}")
    print(f"Test samples: {len(X_test)}")
    
    # Extract interpretable features
    print("\n" + "="*70)
    print("FEATURE EXTRACTION")
    print("="*70)
    print("\nExtracting spatial features that engineers understand:")
    print("  - Defect density and distribution")
    print("  - Center of mass (where defects are concentrated)")
    print("  - Radial zones (center vs edge patterns)")
    print("  - Symmetry (horizontal, vertical, radial)")
    print("  - Quadrant analysis")
    print("  - Defect clustering patterns")
    
    X_train_features = extract_features_from_dataset(X_train)
    X_val_features = extract_features_from_dataset(X_val)
    X_test_features = extract_features_from_dataset(X_test)
    
    print(f"\nFeature matrix shape: {X_train_features.shape}")
    print(f"Number of features: {X_train_features.shape[1]}")
    
    # Train classical models
    models = train_classical_models(
        X_train_features, y_train,
        X_val_features, y_val
    )
    
    # Get best model based on F1 score (better for imbalanced datasets)
    best_model_name = None
    best_f1 = 0
    for name, model in models.items():
        y_val_pred = model.predict(X_val_features)
        val_f1 = f1_score(y_val, y_val_pred, average='weighted')
        if val_f1 > best_f1:
            best_f1 = val_f1
            best_model_name = name
    
    best_model = models[best_model_name]
    
    print(f"\nBest Model: {best_model_name}")
    
    # Explain feature importance
    feature_names = get_feature_names()
    explain_feature_importance(best_model, feature_names, top_n=15)
    
    # Evaluate on test set
    print("\n" + "="*70)
    print("TEST SET EVALUATION")
    print("="*70)
    
    y_pred = best_model.predict(X_test_features)
    test_acc = best_model.score(X_test_features, y_test) * 100
    test_f1 = f1_score(y_test, y_pred, average='weighted') * 100
    
    print(f"\nTest Accuracy: {test_acc:.2f}%")
    print(f"Test F1 Score (Weighted): {test_f1:.2f}%")
    
    # Classification report
    class_names = get_class_names()
    print("\nClassification Report:")
    print("-"*70)
    report = classification_report(y_test, y_pred, target_names=class_names, digits=4)
    print(report)
    
    # Save models
    Path(models_path).mkdir(parents=True, exist_ok=True)
    
    print("\n" + "="*70)
    print("SAVING MODELS")
    print("="*70)
    
    for name, model in models.items():
        model_file = Path(models_path) / f'{name.lower()}_model.pkl'
        with open(model_file, 'wb') as f:
            pickle.dump(model, f)
        print(f"Saved {name} to {model_file}")
    
    # Save features for later use
    features_file = Path(models_path) / 'test_features.npz'
    np.savez(features_file,
             X_test_features=X_test_features,
             y_test=y_test,
             y_pred=y_pred,
             feature_names=feature_names)
    print(f"Saved test features to {features_file}")
    
    # Save classification report
    report_file = Path(models_path) / 'classical_ml_report.txt'
    with open(report_file, 'w') as f:
        f.write("="*70 + "\n")
        f.write("CLASSICAL ML MODELS - RESULTS FOR SEMICONDUCTOR ENGINEERS\n")
        f.write("="*70 + "\n\n")
        f.write(f"Best Model: {best_model_name}\n")
        f.write(f"Test Accuracy: {test_acc:.2f}%\n")
        f.write(f"Test F1 Score (Weighted): {test_f1:.2f}%\n\n")
        f.write("All Models Performance:\n")
        f.write("-"*70 + "\n")
        for name, model in models.items():
            y_pred_model = model.predict(X_test_features)
            acc = model.score(X_test_features, y_test) * 100
            f1 = f1_score(y_test, y_pred_model, average='weighted') * 100
            f.write(f"{name:20s}: Acc={acc:.2f}%, F1={f1:.2f}%\n")
        f.write("\n" + "-"*70 + "\n")
        f.write("Classification Report:\n")
        f.write("-"*70 + "\n")
        f.write(report)
        f.write("\n\n" + "="*70 + "\n")
        f.write("FEATURE IMPORTANCE (Top 15)\n")
        f.write("="*70 + "\n")
        if hasattr(best_model, 'feature_importances_'):
            importances = best_model.feature_importances_
            indices = np.argsort(importances)[::-1][:15]
            for i, idx in enumerate(indices, 1):
                f.write(f"{i:2d}. {feature_names[idx]:30s}: {importances[idx]:.6f}\n")
    
    print(f"Saved detailed report to {report_file}")
    
    # Plot feature importance
    if hasattr(best_model, 'feature_importances_'):
        print("\nGenerating feature importance plot...")
        importances = best_model.feature_importances_
        indices = np.argsort(importances)[::-1][:15]
        
        plt.figure(figsize=(12, 8))
        plt.barh(range(15), importances[indices][::-1])
        plt.yticks(range(15), [feature_names[i] for i in indices][::-1])
        plt.xlabel('Importance Score', fontsize=12)
        plt.title(f'{best_model_name} - Feature Importance\n'
                 'What matters most for defect classification?', 
                 fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        importance_plot = Path(models_path) / 'feature_importance.png'
        plt.savefig(importance_plot, dpi=300, bbox_inches='tight')
        print(f"Saved feature importance plot to {importance_plot}")
        plt.close()
    
    print("\n" + "="*70)
    print("TRAINING COMPLETE!")
    print("="*70)
    print(f"\nBest Model: {best_model_name}")
    print(f"Test Accuracy: {test_acc:.2f}%")
    print(f"Test F1 Score: {test_f1:.2f}%")
    print(f"\nAll results saved to: {models_path}/")
    print("\nFor semiconductor engineers:")
    print("  • See feature_importance.png for what matters")
    print("  • Read classical_ml_report.txt for full analysis")
    print("  • Models are saved and ready to use")
    print("="*70)


if __name__ == "__main__":
    main()

