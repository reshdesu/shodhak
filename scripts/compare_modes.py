#!/usr/bin/env python3
"""
Compare unsupervised vs semi-supervised OPTICS optimization

Shows how using existing labels affects parameter selection and clustering quality.
"""

import pickle
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from pattern_discovery import discover_patterns
import numpy as np


def main():
    print("="*80)
    print("UNSUPERVISED VS SEMI-SUPERVISED OPTIMIZATION COMPARISON")
    print("="*80)
    print()
    
    # Load data
    data_file = Path(__file__).parent.parent / 'data/processed/preprocessed_data.pkl'
    
    if not data_file.exists():
        print("Error: Preprocessed data not found.")
        print("Run: uv run shodhak.py preprocess")
        return
    
    with open(data_file, 'rb') as f:
        data = pickle.load(f)
    
    X_train = data['X_train']
    y_train = data['y_train']
    
    print(f"Dataset: {len(X_train)} wafer maps")
    print(f"Known labels: {len(set(y_train))} classes")
    print()
    
    # Use subset for faster demo
    subset_size = 2000
    indices = np.random.choice(len(X_train), min(subset_size, len(X_train)), replace=False)
    X_subset = X_train[indices]
    y_subset = y_train[indices]
    
    print(f"Using {len(X_subset)} samples for comparison")
    print()
    
    # Run unsupervised
    print("-"*80)
    print("MODE 1: UNSUPERVISED OPTIMIZATION")
    print("-"*80)
    print("Optimizing for cluster quality only (no label information)")
    print()
    
    model_unsup, labels_unsup = discover_patterns(
        X_subset,
        auto_tune=True,
        expected_clusters=(2, 5),
        use_labels=False,
        visualize=False
    )
    
    print()
    print("-"*80)
    print("MODE 2: SEMI-SUPERVISED OPTIMIZATION")
    print("-"*80)
    print("Optimizing for both cluster quality AND label agreement")
    print()
    
    model_semi, labels_semi = discover_patterns(
        X_subset,
        auto_tune=True,
        expected_clusters=(2, 5),
        true_labels=y_subset,
        use_labels=True,
        visualize=False
    )
    
    # Summary comparison
    print()
    print("="*80)
    print("COMPARISON SUMMARY")
    print("="*80)
    print()
    print(f"{'Metric':<30} {'Unsupervised':<20} {'Semi-Supervised':<20}")
    print("-"*80)
    print(f"{'Number of clusters':<30} {model_unsup.n_clusters:<20} {model_semi.n_clusters:<20}")
    print(f"{'Parameters (min_samples, xi)':<30} "
          f"{f'({model_unsup.min_samples}, {model_unsup.xi})':<20} "
          f"{f'({model_semi.min_samples}, {model_semi.xi})':<20}")
    
    # Calculate metrics for comparison
    from sklearn.metrics import silhouette_score, adjusted_rand_score, normalized_mutual_info_score
    
    non_noise_unsup = labels_unsup != -1
    non_noise_semi = labels_semi != -1
    
    if non_noise_unsup.sum() > 0:
        sil_unsup = silhouette_score(model_unsup.stored_features[non_noise_unsup], labels_unsup[non_noise_unsup])
        ari_unsup = adjusted_rand_score(y_subset[non_noise_unsup], labels_unsup[non_noise_unsup])
    else:
        sil_unsup = 0
        ari_unsup = 0
    
    if non_noise_semi.sum() > 0:
        sil_semi = silhouette_score(model_semi.stored_features[non_noise_semi], labels_semi[non_noise_semi])
        ari_semi = adjusted_rand_score(y_subset[non_noise_semi], labels_semi[non_noise_semi])
    else:
        sil_semi = 0
        ari_semi = 0
    
    print(f"{'Silhouette Score':<30} {sil_unsup:<20.4f} {sil_semi:<20.4f}")
    print(f"{'ARI (vs true labels)':<30} {ari_unsup:<20.4f} {ari_semi:<20.4f}")
    print()
    
    print("INTERPRETATION:")
    print("-"*80)
    
    if ari_semi > ari_unsup:
        improvement = ((ari_semi - ari_unsup) / max(ari_unsup, 0.01)) * 100
        print(f"Semi-supervised mode improved label agreement by {improvement:.1f}%")
        print("=> Better alignment with known defect types")
    else:
        print("Unsupervised mode found different natural groupings than labeled")
        print("=> Data structure may differ from label structure")
    
    if sil_unsup > sil_semi:
        diff = sil_unsup - sil_semi
        print(f"\nUnsupervised mode has higher cluster quality (+{diff:.3f})")
        print("=> More natural data-driven grouping")
    elif sil_semi > sil_unsup:
        diff = sil_semi - sil_unsup
        print(f"\nSemi-supervised mode has higher cluster quality (+{diff:.3f})")
        print("=> Labels align well with natural data structure")
    else:
        print("\nBoth modes have similar cluster quality")
    
    print()
    print("RECOMMENDATION:")
    print("-"*80)
    
    if ari_semi > 0.6 and sil_semi > 0.5:
        print("Use SEMI-SUPERVISED mode:")
        print("  - Good label agreement AND good cluster quality")
        print("  - Discovered patterns align with domain knowledge")
        print("  - Suitable for production deployment")
    elif ari_unsup < 0.4:
        print("Use UNSUPERVISED mode:")
        print("  - Low label agreement suggests different natural groupings")
        print("  - Data-driven discovery may reveal new patterns")
        print("  - Labels may be outdated or inaccurate")
    else:
        print("Either mode works:")
        print("  - Choose unsupervised for pure discovery")
        print("  - Choose semi-supervised for validation")
    
    print()
    print("="*80)


if __name__ == "__main__":
    main()

