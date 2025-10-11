"""
Automatic Pattern Capture System

Detects and captures new patterns discovered by OPTICS that don't match
existing labeled patterns. Creates knowledge base entries for engineer review.
"""

import numpy as np
from typing import Dict, List, Tuple
from sklearn.metrics import adjusted_rand_score


def identify_novel_clusters(cluster_labels: np.ndarray, 
                            true_labels: np.ndarray = None,
                            threshold: float = 0.3) -> List[int]:
    """
    Identify OPTICS clusters that represent truly novel patterns
    
    Args:
        cluster_labels: OPTICS cluster assignments
        true_labels: Known labels from dataset (optional)
        threshold: ARI threshold - clusters below this are considered novel
        
    Returns:
        List of cluster IDs that are novel
    """
    if true_labels is None:
        # No labels - can't determine novelty, return all non-noise clusters
        unique_clusters = np.unique(cluster_labels[cluster_labels != -1])
        return unique_clusters.tolist()
    
    unique_clusters = np.unique(cluster_labels[cluster_labels != -1])
    novel_clusters = []
    
    for cluster_id in unique_clusters:
        # Get members of this cluster
        cluster_mask = cluster_labels == cluster_id
        
        if cluster_mask.sum() < 10:
            # Too small to evaluate
            continue
        
        # Check if this cluster aligns with any single label
        cluster_true_labels = true_labels[cluster_mask]
        unique_labels_in_cluster = np.unique(cluster_true_labels)
        
        # Calculate purity: what % are the most common label?
        most_common_label = np.bincount(cluster_true_labels).argmax()
        purity = (cluster_true_labels == most_common_label).sum() / len(cluster_true_labels)
        
        # If purity is low, this cluster mixes multiple known patterns
        # Might be a new pattern that spans existing categories
        if purity < threshold:
            novel_clusters.append(int(cluster_id))
        
        # Also check if this cluster is a subset of a known label
        # (new variant of existing pattern)
        for label_id in unique_labels_in_cluster:
            label_mask = true_labels == label_id
            overlap = (cluster_mask & label_mask).sum()
            
            # If cluster is much smaller than the label, might be a subtype
            if overlap > 0 and cluster_mask.sum() < label_mask.sum() * 0.3:
                if cluster_id not in novel_clusters:
                    novel_clusters.append(int(cluster_id))
    
    return novel_clusters


def create_pattern_entry(cluster_id: int,
                        cluster_size: int,
                        cluster_percentage: float,
                        discovered_by: str,
                        representative_samples: List[int] = None) -> Dict:
    """
    Create a knowledge base entry for a newly discovered pattern
    
    Args:
        cluster_id: OPTICS cluster ID
        cluster_size: Number of wafers in cluster
        cluster_percentage: Percentage of total dataset
        discovered_by: Username who trained the model
        representative_samples: Indices of representative wafers
        
    Returns:
        Pattern dictionary ready for knowledge base
    """
    pattern_name = f"Unknown-Pattern-{cluster_id}"
    
    return {
        'pattern_name': pattern_name,
        'aliases': [f"unknown-{cluster_id}", f"pattern-{cluster_id}", f"new-{cluster_id}"],
        'characteristics': {
            'cluster_id': cluster_id,
            'cluster_size': cluster_size,
            'cluster_percentage': cluster_percentage,
            'discovered_date': None,  # Will be set when added to DB
            'status': 'pending_review'
        },
        'causes': [{
            'cause': 'Unknown - Requires Investigation',
            'probability': 'Unknown',
            'description': f'This is a newly discovered pattern (Cluster {cluster_id}). '
                          f'Found in {cluster_size} wafers ({cluster_percentage:.1f}% of dataset). '
                          f'Please investigate and update with actual root causes.',
            'indicators': [
                'Pattern discovered by OPTICS clustering',
                'Does not match existing known patterns',
                'Requires engineer analysis'
            ]
        }],
        'recommended_actions': [
            f'Review representative wafer samples for Cluster {cluster_id}',
            'Identify common defect characteristics',
            'Determine root cause through process analysis',
            'Update this pattern entry with findings',
            'Consider if this is a variant of existing pattern or truly new'
        ],
        'severity': 'Unknown',
        'typical_yield_impact': 'Unknown - Requires Analysis',
        'metadata': {
            'discovered_by': discovered_by,
            'auto_generated': True,
            'needs_review': True,
            'representative_samples': representative_samples or []
        }
    }


def auto_capture_new_patterns(model,
                              cluster_labels: np.ndarray,
                              true_labels: np.ndarray,
                              trained_by: str,
                              db = None) -> List[Dict]:
    """
    Automatically capture new patterns discovered by OPTICS
    
    Args:
        model: Trained WaferPatternDiscovery model
        cluster_labels: OPTICS cluster assignments
        true_labels: Known labels from dataset
        trained_by: Username who trained the model
        db: DatabaseManager instance
        
    Returns:
        List of newly created pattern entries
    """
    # Identify novel clusters
    novel_cluster_ids = identify_novel_clusters(cluster_labels, true_labels, threshold=0.3)
    
    new_patterns = []
    
    for cluster_id in novel_cluster_ids:
        # Get cluster statistics
        cluster_mask = cluster_labels == cluster_id
        cluster_size = int(cluster_mask.sum())
        cluster_percentage = float(cluster_mask.sum() / len(cluster_labels) * 100)
        
        # Get representative samples
        cluster_indices = np.where(cluster_mask)[0]
        representative_samples = cluster_indices[:10].tolist()  # First 10 samples
        
        # Create pattern entry
        pattern_entry = create_pattern_entry(
            cluster_id=cluster_id,
            cluster_size=cluster_size,
            cluster_percentage=cluster_percentage,
            discovered_by=trained_by,
            representative_samples=representative_samples
        )
        
        # Add to database if provided
        if db:
            try:
                db.add_pattern(
                    pattern_name=pattern_entry['pattern_name'],
                    severity=pattern_entry['severity'],
                    yield_impact=pattern_entry['typical_yield_impact'],
                    aliases=pattern_entry['aliases'],
                    causes=pattern_entry['causes'],
                    actions=pattern_entry['recommended_actions'],
                    created_by=trained_by
                )
                
                # Log discovery
                db.log_change(
                    username=trained_by,
                    action='auto_discovered',
                    pattern_name=pattern_entry['pattern_name'],
                    field='entire_pattern',
                    old_value=None,
                    new_value=f"Auto-discovered: {cluster_size} wafers ({cluster_percentage:.1f}%)",
                    changes_summary=f"New pattern auto-discovered during model training",
                    notes=f"Cluster {cluster_id} - Requires engineer review and naming"
                )
            except Exception as e:
                print(f"Warning: Could not auto-add pattern to database: {e}")
        
        new_patterns.append(pattern_entry)
    
    return new_patterns


def get_pending_review_patterns(db) -> List[Dict]:
    """
    Get all patterns that need engineer review
    
    Returns patterns with status='pending_review' or names starting with 'Unknown-Pattern-'
    """
    all_patterns = db.get_all_patterns()
    
    pending = []
    for pattern in all_patterns:
        # Check if needs review
        if (pattern['pattern_name'].startswith('Unknown-Pattern-') or
            pattern.get('characteristics', {}).get('status') == 'pending_review'):
            pending.append(pattern)
    
    return pending

