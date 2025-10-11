"""
Spatial feature extraction for wafer maps
Interpretable features that engineers can understand
"""

import numpy as np


def extract_spatial_features(wafer_map: np.ndarray) -> np.ndarray:
    """
    Extract interpretable spatial features from a wafer map
    
    Features extracted:
    - Defect density and distribution
    - Center of mass (where defects are concentrated)
    - Radial zones (center vs edge patterns)
    - Symmetry (horizontal, vertical, radial)
    - Quadrant analysis
    - Defect clustering patterns
    
    Args:
        wafer_map: 2D array of wafer map
        
    Returns:
        1D feature vector (20 features)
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
    
    # 3. Radial zone analysis (4 zones from center to edge)
    max_radius = np.sqrt(center_h**2 + center_w**2)
    zone_defects = [0, 0, 0, 0]
    
    for i in range(h):
        for j in range(w):
            if wafer_map[i, j] > 0:
                dist = np.sqrt((i - center_h)**2 + (j - center_w)**2)
                zone_idx = int(min(3, (dist / max_radius) * 4))
                zone_defects[zone_idx] += 1
    
    features.extend(zone_defects)
    
    # 4. Center vs edge defects
    center_radius = min(h, w) // 4
    center_defects = 0
    edge_defects = 0
    
    for i in range(h):
        for j in range(w):
            if wafer_map[i, j] > 0:
                dist = np.sqrt((i - center_h)**2 + (j - center_w)**2)
                if dist < center_radius:
                    center_defects += 1
                elif dist > max_radius * 0.7:
                    edge_defects += 1
    
    features.extend([center_defects, edge_defects])
    
    # 5. Quadrant analysis
    quadrants = [
        wafer_map[:center_h, :center_w].sum(),  # Top-left
        wafer_map[:center_h, center_w:].sum(),  # Top-right
        wafer_map[center_h:, :center_w].sum(),  # Bottom-left
        wafer_map[center_h:, center_w:].sum(),  # Bottom-right
    ]
    features.extend(quadrants)
    
    # 6. Symmetry metrics
    # Vertical symmetry
    left_half = wafer_map[:, :w//2]
    right_half = wafer_map[:, w//2:]
    right_flipped = np.flip(right_half, axis=1)
    min_w = min(left_half.shape[1], right_flipped.shape[1])
    if min_w > 0 and left_half[:, :min_w].sum() + right_flipped[:, :min_w].sum() > 0:
        vert_sym = 1 - np.abs(left_half[:, :min_w] - right_flipped[:, :min_w]).sum() / \
                   (left_half[:, :min_w].sum() + right_flipped[:, :min_w].sum() + 1e-6)
    else:
        vert_sym = 0.5
    
    # Horizontal symmetry
    top_half = wafer_map[:h//2, :]
    bottom_half = wafer_map[h//2:, :]
    bottom_flipped = np.flip(bottom_half, axis=0)
    min_h = min(top_half.shape[0], bottom_flipped.shape[0])
    if min_h > 0 and top_half[:min_h, :].sum() + bottom_flipped[:min_h, :].sum() > 0:
        horiz_sym = 1 - np.abs(top_half[:min_h, :] - bottom_flipped[:min_h, :]).sum() / \
                    (top_half[:min_h, :].sum() + bottom_flipped[:min_h, :].sum() + 1e-6)
    else:
        horiz_sym = 0.5
    
    # Radial symmetry (simplified)
    radial_sym = (vert_sym + horiz_sym) / 2
    
    features.extend([vert_sym, horiz_sym, radial_sym])
    
    # 7. Cluster analysis (simple connected component measure)
    from scipy import ndimage
    binary_map = (wafer_map > 0).astype(int)
    labeled_array, num_clusters = ndimage.label(binary_map)
    
    if num_clusters > 0:
        cluster_sizes = [np.sum(labeled_array == i) for i in range(1, num_clusters + 1)]
        max_cluster = max(cluster_sizes) if cluster_sizes else 0
        avg_cluster = np.mean(cluster_sizes) if cluster_sizes else 0
    else:
        max_cluster = 0
        avg_cluster = 0
    
    features.extend([max_cluster, avg_cluster])
    
    return np.array(features, dtype=np.float32)


def get_feature_names():
    """Get names of all features"""
    return [
        'Total_Defect_Count', 'Defect_Density', 'Defect_Std',
        'Center_Of_Mass_Y', 'Center_Of_Mass_X',
        'Zone1_Center_Defects', 'Zone2_Inner_Defects', 
        'Zone3_Middle_Defects', 'Zone4_Outer_Defects',
        'Center_Defects', 'Edge_Defects',
        'Quadrant_TopLeft', 'Quadrant_TopRight',
        'Quadrant_BottomLeft', 'Quadrant_BottomRight',
        'Vertical_Symmetry', 'Horizontal_Symmetry', 'Radial_Symmetry',
        'Max_Cluster_Size', 'Avg_Cluster_Size'
    ]

