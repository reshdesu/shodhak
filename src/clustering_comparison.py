"""
Compare Multiple Unsupervised Clustering Algorithms for Wafer Pattern Discovery

Evaluates:
1. OPTICS - Density-based, auto-discovers clusters
2. HDBSCAN - Hierarchical density-based (often better than OPTICS)
3. DBSCAN - Classic density-based
4. Gaussian Mixture Models - Probabilistic clustering
5. Agglomerative Clustering - Hierarchical
6. Spectral Clustering - For complex patterns

Metrics:
- Silhouette Score (cluster separation)
- Davies-Bouldin Index (cluster compactness)
- Calinski-Harabasz Score (variance ratio)
- Noise detection rate
"""

import numpy as np
from sklearn.cluster import OPTICS, DBSCAN, AgglomerativeClustering, SpectralClustering
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
from sklearn.decomposition import PCA
import pickle
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, Tuple
import time

from features import extract_spatial_features


def load_data():
    """Load preprocessed data"""
    data_file = Path(__file__).parent.parent / 'data/processed/preprocessed_data.pkl'
    with open(data_file, 'rb') as f:
        return pickle.load(f)


def extract_features_batch(wafer_maps):
    """Extract features from wafer maps"""
    from tqdm import tqdm
    features = []
    for wm in tqdm(wafer_maps, desc="Extracting features"):
        features.append(extract_spatial_features(wm))
    return np.array(features)


def evaluate_clustering(labels, features, noise_label=-1):
    """
    Evaluate clustering quality
    
    Returns dict with metrics
    """
    # Filter out noise points for quality metrics
    non_noise_mask = labels != noise_label
    n_clusters = len(np.unique(labels[non_noise_mask]))
    noise_count = (labels == noise_label).sum()
    
    metrics = {
        'n_clusters': n_clusters,
        'noise_count': int(noise_count),
        'noise_percentage': float(noise_count / len(labels) * 100)
    }
    
    # Calculate quality metrics (only for non-noise points)
    if non_noise_mask.sum() > 1 and n_clusters > 1:
        try:
            metrics['silhouette'] = silhouette_score(
                features[non_noise_mask],
                labels[non_noise_mask]
            )
            metrics['davies_bouldin'] = davies_bouldin_score(
                features[non_noise_mask],
                labels[non_noise_mask]
            )
            metrics['calinski_harabasz'] = calinski_harabasz_score(
                features[non_noise_mask],
                labels[non_noise_mask]
            )
        except:
            metrics['silhouette'] = 0.0
            metrics['davies_bouldin'] = 999.0
            metrics['calinski_harabasz'] = 0.0
    else:
        metrics['silhouette'] = 0.0
        metrics['davies_bouldin'] = 999.0
        metrics['calinski_harabasz'] = 0.0
    
    return metrics


def run_optics(features_scaled):
    """Run OPTICS clustering"""
    print("\n1. OPTICS (Ordering Points To Identify Clustering Structure)")
    print("   - Density-based, auto-discovers clusters")
    print("   - Identifies noise automatically")
    
    start = time.time()
    clusterer = OPTICS(
        min_samples=30,
        xi=0.05,
        min_cluster_size=30,
        metric='euclidean',
        n_jobs=-1
    )
    labels = clusterer.fit_predict(features_scaled)
    elapsed = time.time() - start
    
    metrics = evaluate_clustering(labels, features_scaled)
    metrics['time'] = elapsed
    
    print(f"   Clusters: {metrics['n_clusters']}, Noise: {metrics['noise_percentage']:.1f}%")
    print(f"   Silhouette: {metrics['silhouette']:.4f}, Time: {elapsed:.2f}s")
    
    return clusterer, labels, metrics


def run_hdbscan(features_scaled):
    """Run HDBSCAN clustering (if available)"""
    try:
        import hdbscan
    except ImportError:
        print("\n2. HDBSCAN - Not available (install: pip install hdbscan)")
        return None, None, None
    
    print("\n2. HDBSCAN (Hierarchical Density-Based Spatial Clustering)")
    print("   - Often better than OPTICS")
    print("   - More robust noise detection")
    
    start = time.time()
    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=30,
        min_samples=10,
        metric='euclidean',
        core_dist_n_jobs=-1
    )
    labels = clusterer.fit_predict(features_scaled)
    elapsed = time.time() - start
    
    metrics = evaluate_clustering(labels, features_scaled)
    metrics['time'] = elapsed
    
    print(f"   Clusters: {metrics['n_clusters']}, Noise: {metrics['noise_percentage']:.1f}%")
    print(f"   Silhouette: {metrics['silhouette']:.4f}, Time: {elapsed:.2f}s")
    
    return clusterer, labels, metrics


def run_dbscan(features_scaled):
    """Run DBSCAN clustering"""
    print("\n3. DBSCAN (Density-Based Spatial Clustering)")
    print("   - Classic density-based algorithm")
    print("   - Need to tune eps parameter")
    
    # Auto-estimate eps using nearest neighbors
    from sklearn.neighbors import NearestNeighbors
    nn = NearestNeighbors(n_neighbors=30)
    nn.fit(features_scaled)
    distances, _ = nn.kneighbors(features_scaled)
    eps = np.percentile(distances[:, -1], 90)
    
    start = time.time()
    clusterer = DBSCAN(eps=eps, min_samples=30, n_jobs=-1)
    labels = clusterer.fit_predict(features_scaled)
    elapsed = time.time() - start
    
    metrics = evaluate_clustering(labels, features_scaled)
    metrics['time'] = elapsed
    
    print(f"   Clusters: {metrics['n_clusters']}, Noise: {metrics['noise_percentage']:.1f}%")
    print(f"   Silhouette: {metrics['silhouette']:.4f}, Time: {elapsed:.2f}s")
    
    return clusterer, labels, metrics


def run_gmm(features_scaled, n_components=9):
    """Run Gaussian Mixture Model"""
    print("\n4. Gaussian Mixture Model (GMM)")
    print("   - Probabilistic soft clustering")
    print("   - Assumes Gaussian distributions")
    
    start = time.time()
    try:
        gmm = GaussianMixture(
            n_components=n_components,
            covariance_type='diag',  # Use diagonal instead of full
            reg_covar=1e-4,  # Regularization
            random_state=42,
            n_init=5
        )
        labels = gmm.fit_predict(features_scaled)
    except Exception as e:
        print(f"   GMM failed: {str(e)[:60]}")
        return None, None, None
    elapsed = time.time() - start
    
    # GMM doesn't have noise, so use low probability as "noise"
    probs = gmm.predict_proba(features_scaled)
    max_probs = probs.max(axis=1)
    noise_mask = max_probs < 0.3
    labels[noise_mask] = -1
    
    metrics = evaluate_clustering(labels, features_scaled)
    metrics['time'] = elapsed
    
    print(f"   Clusters: {metrics['n_clusters']}, Noise: {metrics['noise_percentage']:.1f}%")
    print(f"   Silhouette: {metrics['silhouette']:.4f}, Time: {elapsed:.2f}s")
    
    return gmm, labels, metrics


def run_agglomerative(features_scaled, n_clusters=9):
    """Run Agglomerative Clustering"""
    print("\n5. Agglomerative Clustering")
    print("   - Hierarchical bottom-up approach")
    print("   - Must specify number of clusters")
    
    start = time.time()
    clusterer = AgglomerativeClustering(
        n_clusters=n_clusters,
        linkage='ward'
    )
    labels = clusterer.fit_predict(features_scaled)
    elapsed = time.time() - start
    
    # No noise detection
    metrics = evaluate_clustering(labels, features_scaled, noise_label=999)
    metrics['time'] = elapsed
    metrics['noise_count'] = 0
    metrics['noise_percentage'] = 0.0
    
    print(f"   Clusters: {metrics['n_clusters']}, Noise: {metrics['noise_percentage']:.1f}%")
    print(f"   Silhouette: {metrics['silhouette']:.4f}, Time: {elapsed:.2f}s")
    
    return clusterer, labels, metrics


def compare_algorithms():
    """Compare all clustering algorithms"""
    
    print("="*80)
    print("UNSUPERVISED CLUSTERING ALGORITHM COMPARISON")
    print("="*80)
    print("\nEvaluating multiple algorithms to find best for wafer pattern discovery")
    print()
    
    # Load data
    print("Loading data...")
    data = load_data()
    X_train = np.vstack([data['X_train'], data['X_val']])
    
    print(f"Dataset: {len(X_train)} wafer maps")
    
    # Extract features
    print("\nExtracting features...")
    features = extract_features_batch(X_train)
    
    # Normalize
    scaler = StandardScaler()
    features_scaled = scaler.fit_transform(features)
    
    print(f"Feature shape: {features_scaled.shape}")
    
    # Run all algorithms
    print("\n" + "="*80)
    print("RUNNING ALGORITHMS")
    print("="*80)
    
    results = {}
    
    # OPTICS
    _, labels_optics, metrics_optics = run_optics(features_scaled)
    results['OPTICS'] = metrics_optics
    
    # HDBSCAN
    _, labels_hdbscan, metrics_hdbscan = run_hdbscan(features_scaled)
    if metrics_hdbscan:
        results['HDBSCAN'] = metrics_hdbscan
    
    # DBSCAN
    _, labels_dbscan, metrics_dbscan = run_dbscan(features_scaled)
    results['DBSCAN'] = metrics_dbscan
    
    # GMM
    _, labels_gmm, metrics_gmm = run_gmm(features_scaled, n_components=9)
    if metrics_gmm:
        results['GMM'] = metrics_gmm
    
    # Agglomerative
    _, labels_agg, metrics_agg = run_agglomerative(features_scaled, n_clusters=9)
    results['Agglomerative'] = metrics_agg
    
    # Print comparison
    print("\n" + "="*80)
    print("COMPARISON SUMMARY")
    print("="*80)
    print()
    print(f"{'Algorithm':<20} {'Clusters':<10} {'Noise%':<10} {'Silhouette':<12} {'Davies-B':<12} {'Time(s)':<10}")
    print("-"*80)
    
    for name, metrics in results.items():
        print(f"{name:<20} {metrics['n_clusters']:<10} "
              f"{metrics['noise_percentage']:<10.1f} "
              f"{metrics['silhouette']:<12.4f} "
              f"{metrics['davies_bouldin']:<12.4f} "
              f"{metrics['time']:<10.2f}")
    
    # Recommend best
    print("\n" + "="*80)
    print("RECOMMENDATION")
    print("="*80)
    
    # Score each algorithm (higher is better)
    scores = {}
    for name, metrics in results.items():
        score = (
            metrics['silhouette'] * 0.4 +  # Separation (higher better)
            (1 / (1 + metrics['davies_bouldin'])) * 0.3 +  # Compactness (lower better)
            (metrics['calinski_harabasz'] / 1000) * 0.2 +  # Variance ratio
            (1 if 5 <= metrics['n_clusters'] <= 15 else 0.5) * 0.1  # Reasonable cluster count
        )
        scores[name] = score
    
    best_algo = max(scores, key=scores.get)
    
    print(f"\nBest Algorithm: {best_algo}")
    print(f"Score: {scores[best_algo]:.4f}")
    print()
    print("Reasoning:")
    print(f"  - Silhouette: {results[best_algo]['silhouette']:.4f} (higher = better separation)")
    print(f"  - Davies-Bouldin: {results[best_algo]['davies_bouldin']:.4f} (lower = better compactness)")
    print(f"  - Clusters found: {results[best_algo]['n_clusters']}")
    print(f"  - Noise detection: {results[best_algo]['noise_percentage']:.1f}%")
    
    # Save results
    output_dir = Path(__file__).parent.parent / 'data/models/clustering_comparison'
    output_dir.mkdir(parents=True, exist_ok=True)
    
    report_file = output_dir / 'clustering_comparison_report.txt'
    with open(report_file, 'w') as f:
        f.write("="*80 + "\n")
        f.write("UNSUPERVISED CLUSTERING ALGORITHM COMPARISON\n")
        f.write("="*80 + "\n\n")
        f.write(f"{'Algorithm':<20} {'Clusters':<10} {'Noise%':<10} {'Silhouette':<12} {'Davies-B':<12} {'Time(s)':<10}\n")
        f.write("-"*80 + "\n")
        for name, metrics in results.items():
            f.write(f"{name:<20} {metrics['n_clusters']:<10} "
                  f"{metrics['noise_percentage']:<10.1f} "
                  f"{metrics['silhouette']:<12.4f} "
                  f"{metrics['davies_bouldin']:<12.4f} "
                  f"{metrics['time']:<10.2f}\n")
        f.write("\n" + "="*80 + "\n")
        f.write(f"BEST ALGORITHM: {best_algo}\n")
        f.write(f"Score: {scores[best_algo]:.4f}\n")
        f.write("="*80 + "\n")
    
    print(f"\nSaved report to: {report_file}")
    
    return best_algo, results


if __name__ == "__main__":
    try:
        best_algo, results = compare_algorithms()
        
        print("\n" + "="*80)
        print("COMPARISON COMPLETE")
        print("="*80)
        print(f"\nRecommended algorithm: {best_algo}")
        print("\nNext step: Update src/pattern_discovery.py to use best algorithm")
        
    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()

