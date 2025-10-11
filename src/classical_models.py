"""
Classical Machine Learning Models for Wafer Map Classification
These models are more interpretable for semiconductor engineers
"""

import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import classification_report, confusion_matrix
import pickle
from pathlib import Path
from typing import Tuple, Dict, List
import yaml


def extract_spatial_features(wafer_map: np.ndarray) -> np.ndarray:
    """
    Extract interpretable spatial features from wafer maps
    Features that semiconductor engineers can understand:
    - Center of mass (where defects are concentrated)
    - Radial distribution (edge vs center defects)
    - Symmetry (radial, horizontal, vertical)
    - Density patterns
    - Zone-based defect counts
    
    Args:
        wafer_map: 2D array of wafer map
        
    Returns:
        1D feature vector
    """
    features = []
    h, w = wafer_map.shape
    center_h, center_w = h // 2, w // 2
    
    # 1. Basic statistics
    features.append(wafer_map.sum())  # Total defect count
    features.append(wafer_map.mean())  # Defect density
    features.append(wafer_map.std())   # Defect spread
    
    # 2. Center of mass (where are defects concentrated?)
    if wafer_map.sum() > 0:
        y_indices, x_indices = np.where(wafer_map > 0)
        com_y = y_indices.mean() / h  # Normalized 0-1
        com_x = x_indices.mean() / w
    else:
        com_y, com_x = 0.5, 0.5
    features.extend([com_y, com_x])
    
    # 3. Radial distribution (edge vs center defects)
    # Divide wafer into concentric zones
    y_grid, x_grid = np.mgrid[0:h, 0:w]
    distances = np.sqrt((y_grid - center_h)**2 + (x_grid - center_w)**2)
    max_dist = np.sqrt(center_h**2 + center_w**2)
    
    # Count defects in 4 radial zones
    for i in range(4):
        inner = max_dist * i / 4
        outer = max_dist * (i + 1) / 4
        zone_mask = (distances >= inner) & (distances < outer)
        zone_defects = (wafer_map * zone_mask).sum()
        features.append(zone_defects)
    
    # 4. Quadrant analysis (which quadrant has most defects?)
    quad_tl = wafer_map[:center_h, :center_w].sum()
    quad_tr = wafer_map[:center_h, center_w:].sum()
    quad_bl = wafer_map[center_h:, :center_w].sum()
    quad_br = wafer_map[center_h:, center_w:].sum()
    features.extend([quad_tl, quad_tr, quad_bl, quad_br])
    
    # 5. Symmetry measures
    # Horizontal symmetry
    left_half = wafer_map[:, :center_w]
    right_half = np.fliplr(wafer_map[:, center_w:])
    min_w = min(left_half.shape[1], right_half.shape[1])
    h_symmetry = np.corrcoef(
        left_half[:, :min_w].flatten(),
        right_half[:, :min_w].flatten()
    )[0, 1] if wafer_map.sum() > 0 else 0
    features.append(h_symmetry if not np.isnan(h_symmetry) else 0)
    
    # Vertical symmetry
    top_half = wafer_map[:center_h, :]
    bottom_half = np.flipud(wafer_map[center_h:, :])
    min_h = min(top_half.shape[0], bottom_half.shape[0])
    v_symmetry = np.corrcoef(
        top_half[:min_h, :].flatten(),
        bottom_half[:min_h, :].flatten()
    )[0, 1] if wafer_map.sum() > 0 else 0
    features.append(v_symmetry if not np.isnan(v_symmetry) else 0)
    
    # 6. Edge concentration
    edge_width = max(2, min(h, w) // 10)
    edge_mask = np.ones((h, w), dtype=bool)
    edge_mask[edge_width:-edge_width, edge_width:-edge_width] = False
    edge_defects = (wafer_map * edge_mask).sum()
    center_defects = (wafer_map * ~edge_mask).sum()
    features.extend([edge_defects, center_defects])
    
    # 7. Connected component analysis (clustering)
    from scipy.ndimage import label
    labeled, num_clusters = label(wafer_map > 0)
    features.append(num_clusters)  # How many separate defect clusters?
    
    # Average cluster size
    if num_clusters > 0:
        cluster_sizes = []
        for i in range(1, num_clusters + 1):
            cluster_sizes.append((labeled == i).sum())
        features.append(np.mean(cluster_sizes))
        features.append(np.max(cluster_sizes))
    else:
        features.extend([0, 0])
    
    return np.array(features)


def extract_features_from_dataset(X: np.ndarray) -> np.ndarray:
    """
    Extract features from all wafer maps in dataset
    
    Args:
        X: Array of wafer maps [N, H, W]
        
    Returns:
        Feature matrix [N, num_features]
    """
    from tqdm import tqdm
    
    print(f"Extracting interpretable features from {len(X)} wafer maps...")
    features_list = []
    
    for wafer_map in tqdm(X, desc="Feature extraction"):
        features = extract_spatial_features(wafer_map)
        features_list.append(features)
    
    return np.array(features_list)


def train_classical_models(X_train_features: np.ndarray, 
                          y_train: np.ndarray,
                          X_val_features: np.ndarray,
                          y_val: np.ndarray) -> Dict:
    """
    Train multiple classical ML models
    
    Args:
        X_train_features: Training features
        y_train: Training labels
        X_val_features: Validation features
        y_val: Validation labels
        
    Returns:
        Dictionary of trained models
    """
    models = {}
    
    print("\n" + "="*60)
    print("Training Classical Machine Learning Models")
    print("="*60)
    
    # 1. Random Forest (most popular for engineering applications)
    print("\n1. Training Random Forest Classifier...")
    print("   - Ensemble of decision trees")
    print("   - Shows feature importance")
    print("   - Handles non-linear patterns")
    rf = RandomForestClassifier(
        n_estimators=100,
        max_depth=20,
        random_state=42,
        n_jobs=-1,
        class_weight='balanced'
    )
    rf.fit(X_train_features, y_train)
    rf_acc = rf.score(X_val_features, y_val) * 100
    print(f"   ✓ Validation Accuracy: {rf_acc:.2f}%")
    models['RandomForest'] = rf
    
    # 2. Gradient Boosting
    print("\n2. Training Gradient Boosting Classifier...")
    print("   - Sequential tree building")
    print("   - Often highest accuracy")
    print("   - Good for imbalanced data")
    gb = GradientBoostingClassifier(
        n_estimators=100,
        max_depth=5,
        learning_rate=0.1,
        random_state=42
    )
    gb.fit(X_train_features, y_train)
    gb_acc = gb.score(X_val_features, y_val) * 100
    print(f"   ✓ Validation Accuracy: {gb_acc:.2f}%")
    models['GradientBoosting'] = gb
    
    # 3. Support Vector Machine
    print("\n3. Training Support Vector Machine (SVM)...")
    print("   - Finds optimal decision boundaries")
    print("   - Works well with spatial features")
    svm = SVC(
        kernel='rbf',
        C=10.0,
        gamma='scale',
        class_weight='balanced',
        random_state=42
    )
    svm.fit(X_train_features, y_train)
    svm_acc = svm.score(X_val_features, y_val) * 100
    print(f"   ✓ Validation Accuracy: {svm_acc:.2f}%")
    models['SVM'] = svm
    
    # 4. Decision Tree (most interpretable)
    print("\n4. Training Decision Tree...")
    print("   - Most interpretable model")
    print("   - Can visualize decision rules")
    print("   - Easy to explain to engineers")
    dt = DecisionTreeClassifier(
        max_depth=15,
        class_weight='balanced',
        random_state=42
    )
    dt.fit(X_train_features, y_train)
    dt_acc = dt.score(X_val_features, y_val) * 100
    print(f"   ✓ Validation Accuracy: {dt_acc:.2f}%")
    models['DecisionTree'] = dt
    
    print("\n" + "="*60)
    print("Model Comparison:")
    print("="*60)
    for name, model in models.items():
        acc = model.score(X_val_features, y_val) * 100
        print(f"{name:20s}: {acc:.2f}%")
    
    return models


def explain_feature_importance(model, feature_names: List[str], top_n: int = 10):
    """
    Explain which features are most important for the model
    
    Args:
        model: Trained model with feature_importances_
        feature_names: Names of features
        top_n: Number of top features to show
    """
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
        indices = np.argsort(importances)[::-1][:top_n]
        
        print(f"\nTop {top_n} Most Important Features:")
        print("-" * 50)
        for i, idx in enumerate(indices, 1):
            print(f"{i:2d}. {feature_names[idx]:30s}: {importances[idx]:.4f}")


def get_feature_names() -> List[str]:
    """Get descriptive names for all features"""
    names = [
        'Total_Defect_Count',
        'Defect_Density',
        'Defect_Spread_StdDev',
        'Center_Of_Mass_Y',
        'Center_Of_Mass_X',
        'Zone1_Center_Defects',
        'Zone2_Inner_Defects',
        'Zone3_Middle_Defects',
        'Zone4_Outer_Edge_Defects',
        'Quadrant_TopLeft',
        'Quadrant_TopRight',
        'Quadrant_BottomLeft',
        'Quadrant_BottomRight',
        'Horizontal_Symmetry',
        'Vertical_Symmetry',
        'Edge_Defects',
        'Center_Defects',
        'Num_Defect_Clusters',
        'Avg_Cluster_Size',
        'Max_Cluster_Size'
    ]
    return names


if __name__ == "__main__":
    print("Classical ML Models for Wafer Map Classification")
    print("Designed for semiconductor engineers")
    print("\nThese models are interpretable and explainable:")
    print("- Feature importance shows what matters")
    print("- Decision trees can be visualized")
    print("- Engineers can understand the logic")

