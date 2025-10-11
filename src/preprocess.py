"""
Data preprocessing script for WM-811K dataset
"""

import numpy as np
import yaml
from pathlib import Path
from sklearn.model_selection import train_test_split
import pickle

from data_loader import (
    load_pkl_data,
    extract_wafer_maps_and_labels,
    normalize_and_resize_wafer_maps,
    get_class_mapping
)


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


def preprocess_data(config_path='../config.yaml'):
    """
    Main preprocessing pipeline
    
    Args:
        config_path: Path to configuration file
    """
    # Load configuration
    config = load_config(config_path)
    
    # Extract paths and parameters
    from pathlib import Path
    project_root = Path(__file__).parent.parent
    raw_path = str(project_root / config['data']['raw_path'])
    processed_path = str(project_root / config['data']['processed_path'])
    image_size = tuple(config['preprocessing']['image_size'])
    train_split = config['preprocessing']['train_split']
    val_split = config['preprocessing']['val_split']
    test_split = config['preprocessing']['test_split']
    random_seed = config['preprocessing']['random_seed']
    remove_none = config['preprocessing']['remove_none_class']
    max_samples = config['preprocessing'].get('max_samples', None)  # None = all samples
    
    # Validate splits
    assert abs(train_split + val_split + test_split - 1.0) < 1e-6, \
        "Train, val, and test splits must sum to 1.0"
    
    # Create processed directory if it doesn't exist
    Path(processed_path).mkdir(parents=True, exist_ok=True)
    
    print("="*50)
    print("WM-811K Data Preprocessing")
    print("="*50)
    
    # Load raw data
    df = load_pkl_data(raw_path)
    
    # Get class mapping
    class_mapping = get_class_mapping()
    
    # Extract wafer maps and labels
    if max_samples:
        print(f"\n⚠️  Processing only {max_samples} samples (set max_samples: null in config for all)")
    
    wafer_maps, labels, failure_types = extract_wafer_maps_and_labels(
        df, class_mapping, remove_none=remove_none, max_samples=max_samples
    )
    
    # Print class distribution
    print("\nClass distribution:")
    unique, counts = np.unique(labels, return_counts=True)
    class_names = [k for k, v in sorted(class_mapping.items(), key=lambda x: x[1])]
    for u, c in zip(unique, counts):
        print(f"  {class_names[u]:12s} (Class {u}): {c:6d} samples ({c/len(labels)*100:.2f}%)")
    
    # Normalize and resize wafer maps
    wafer_maps_processed = normalize_and_resize_wafer_maps(wafer_maps, image_size)
    
    print(f"\nProcessed wafer maps shape: {wafer_maps_processed.shape}")
    print(f"Value range: [{wafer_maps_processed.min():.3f}, {wafer_maps_processed.max():.3f}]")
    
    # Split data into train, val, and test sets
    print(f"\nSplitting data: train={train_split}, val={val_split}, test={test_split}")
    
    # First split: separate test set
    X_temp, X_test, y_temp, y_test = train_test_split(
        wafer_maps_processed, labels,
        test_size=test_split,
        random_state=random_seed,
        stratify=labels
    )
    
    # Second split: separate train and validation
    val_size_adjusted = val_split / (train_split + val_split)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp,
        test_size=val_size_adjusted,
        random_state=random_seed,
        stratify=y_temp
    )
    
    print(f"\nTrain set: {X_train.shape[0]} samples")
    print(f"Val set:   {X_val.shape[0]} samples")
    print(f"Test set:  {X_test.shape[0]} samples")
    
    # Save processed data
    print(f"\nSaving processed data to {processed_path}...")
    
    data_dict = {
        'X_train': X_train,
        'y_train': y_train,
        'X_val': X_val,
        'y_val': y_val,
        'X_test': X_test,
        'y_test': y_test,
        'class_mapping': class_mapping,
        'image_size': image_size
    }
    
    output_file = Path(processed_path) / 'preprocessed_data.pkl'
    with open(output_file, 'wb') as f:
        pickle.dump(data_dict, f)
    
    print(f"Saved to: {output_file}")
    
    # Save metadata
    metadata = {
        'num_classes': len(class_mapping),
        'image_size': image_size,
        'train_samples': len(X_train),
        'val_samples': len(X_val),
        'test_samples': len(X_test),
        'total_samples': len(wafer_maps_processed),
        'class_distribution': {
            class_names[i]: int(count) 
            for i, count in zip(unique, counts)
        }
    }
    
    metadata_file = Path(processed_path) / 'metadata.pkl'
    with open(metadata_file, 'wb') as f:
        pickle.dump(metadata, f)
    
    print(f"Saved metadata to: {metadata_file}")
    print("\nPreprocessing complete!")
    print("="*50)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description='Preprocess WM-811K Dataset')
    parser.add_argument('--config', type=str, default='../config.yaml',
                       help='Path to config file')
    parser.add_argument('--max-samples', type=int, default=None,
                       help='Maximum samples to process (for quick testing)')
    args = parser.parse_args()
    
    # Temporarily modify extraction if max_samples specified
    if args.max_samples:
        print(f"\n⚡ QUICK TEST MODE: Processing only {args.max_samples} samples\n")
        import data_loader
        original_func = data_loader.extract_wafer_maps_and_labels
        def quick_extract(*args_inner, **kwargs_inner):
            kwargs_inner['max_samples'] = args.max_samples
            return original_func(*args_inner, **kwargs_inner)
        data_loader.extract_wafer_maps_and_labels = quick_extract
    
    preprocess_data(args.config)


