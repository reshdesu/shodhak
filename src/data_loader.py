"""
Data loader for WM-811K Wafer Map dataset
"""

import pickle
import numpy as np
import pandas as pd
from typing import Tuple, Dict, List
from pathlib import Path


# Removed PyTorch Dataset - not needed for OPTICS clustering


def load_pkl_data(pkl_path: str) -> pd.DataFrame:
    """
    Load the WM-811K dataset from pickle file
    
    Args:
        pkl_path: Path to the LSWMD.pkl file
        
    Returns:
        DataFrame containing the wafer map data
    """
    print(f"Loading data from {pkl_path}...")
    
    # Handle compatibility issue with old pandas pickle files
    import sys
    import pandas.core.indexes
    sys.modules['pandas.indexes'] = pandas.core.indexes
    
    with open(pkl_path, 'rb') as f:
        data = pickle.load(f, encoding='latin1')
    
    print(f"Loaded {len(data)} samples")
    return data


def extract_wafer_maps_and_labels(df: pd.DataFrame, 
                                   class_mapping: Dict[str, int],
                                   remove_none: bool = False,
                                   max_samples: int = None) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """
    Extract wafer maps and labels from DataFrame
    
    Args:
        df: DataFrame with wafer map data
        class_mapping: Dictionary mapping class names to integers
        remove_none: Whether to remove samples with "none" failure type
        max_samples: Maximum number of samples to extract (None for all)
        
    Returns:
        Tuple of (wafer_maps, labels, failure_types)
    """
    from tqdm import tqdm
    
    wafer_maps = []
    labels = []
    failure_types = []
    
    print("Extracting wafer maps and labels...")
    
    # Limit samples if specified
    df_to_process = df.head(max_samples) if max_samples else df
    
    for idx, row in tqdm(df_to_process.iterrows(), total=len(df_to_process), desc="Processing"):
        # Get wafer map
        wafer_map = row['waferMap']
        
        # Get failure type
        failure_type = row['failureType'] if 'failureType' in row else None
        
        # Skip if failure type is missing
        if failure_type is None:
            continue
        
        # Handle tuple failure types (take first element)
        if isinstance(failure_type, tuple):
            failure_type = failure_type[0] if len(failure_type) > 0 else None
        
        # Handle numpy array failure types (stored as 2D arrays [[value]])
        if isinstance(failure_type, np.ndarray):
            # Flatten the array and get first element
            failure_type = failure_type.flatten()
            if len(failure_type) > 0:
                failure_type = str(failure_type[0])
            else:
                failure_type = None
        
        # Convert to string if not already
        if failure_type is not None and not isinstance(failure_type, str):
            failure_type = str(failure_type)
        
        # Skip if still None
        if failure_type is None:
            continue
        
        # Remove "none" class if specified
        if remove_none and failure_type.lower() == 'none':
            continue
        
        # Get label from class mapping (case-insensitive)
        label = -1
        for class_name, class_id in class_mapping.items():
            if class_name.lower() == failure_type.lower():
                label = class_id
                break
        
        if label == -1:
            continue
        
        wafer_maps.append(wafer_map)
        labels.append(label)
        failure_types.append(failure_type)
    
    print(f"Extracted {len(wafer_maps)} valid samples")
    
    return np.array(wafer_maps, dtype=object), np.array(labels), failure_types


def normalize_and_resize_wafer_maps(wafer_maps: np.ndarray, 
                                     target_size: Tuple[int, int] = (96, 96)) -> np.ndarray:
    """
    Normalize and resize wafer maps to a fixed size
    
    Args:
        wafer_maps: Array of wafer maps with varying sizes
        target_size: Target size (height, width)
        
    Returns:
        Normalized and resized wafer maps
    """
    from scipy.ndimage import zoom
    from tqdm import tqdm
    
    print(f"Normalizing and resizing wafer maps to {target_size}...")
    
    resized_maps = []
    
    for wafer_map in tqdm(wafer_maps, desc="Resizing"):
        # Handle different input types
        if isinstance(wafer_map, np.ndarray):
            wm = wafer_map
        else:
            wm = np.array(wafer_map)
        
        # Get current size
        current_h, current_w = wm.shape
        
        # Calculate zoom factors
        zoom_h = target_size[0] / current_h
        zoom_w = target_size[1] / current_w
        
        # Resize using zoom
        resized = zoom(wm, (zoom_h, zoom_w), order=1)
        
        # Normalize to [0, 1]
        if resized.max() > 0:
            resized = resized / resized.max()
        
        resized_maps.append(resized)
    
    return np.array(resized_maps, dtype=np.float32)


def get_class_mapping() -> Dict[str, int]:
    """
    Get the mapping from failure type names to integer labels
    
    Returns:
        Dictionary mapping class names to integers
    """
    return {
        'Center': 0,
        'Donut': 1,
        'Edge-Loc': 2,
        'Edge-Ring': 3,
        'Loc': 4,
        'Random': 5,
        'Near-full': 6,
        'Scratch': 7,
        'none': 8
    }


def get_class_names() -> List[str]:
    """Get list of class names in order"""
    class_mapping = get_class_mapping()
    class_names = [''] * len(class_mapping)
    for name, idx in class_mapping.items():
        class_names[idx] = name
    return class_names


# Removed PyTorch DataLoaders - not needed for OPTICS clustering


if __name__ == "__main__":
    # Test data loading
    pkl_path = "../data/raw/LSWMD.pkl"
    
    if Path(pkl_path).exists():
        df = load_pkl_data(pkl_path)
        print(f"\nDataFrame shape: {df.shape}")
        print(f"\nColumns: {df.columns.tolist()}")
        print(f"\nFirst few rows:\n{df.head()}")
        
        # Extract wafer maps and labels
        class_mapping = get_class_mapping()
        wafer_maps, labels, failure_types = extract_wafer_maps_and_labels(df, class_mapping)
        
        print(f"\nNumber of samples: {len(wafer_maps)}")
        print(f"Label distribution:")
        unique, counts = np.unique(labels, return_counts=True)
        for u, c in zip(unique, counts):
            print(f"  Class {u}: {c} samples")
    else:
        print(f"Data file not found at {pkl_path}")
        print("Please download the dataset from Kaggle first.")


