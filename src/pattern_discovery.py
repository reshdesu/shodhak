"""
Pattern Discovery and Novelty Detection for Wafer Maps

Handles the real-world scenario where:
1. Defect patterns can change over time
2. New/unknown patterns can emerge
3. We need to detect novelty, not just classify known patterns
4. Patterns need to be discovered, not predefined

Approach:
- Unsupervised clustering to discover patterns
- Anomaly detection to flag novel patterns
- Similarity-based retrieval to find similar wafers
- Continual learning to adapt to new patterns
"""

import numpy as np
from sklearn.cluster import OPTICS, KMeans, DBSCAN
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, davies_bouldin_score, adjusted_rand_score, normalized_mutual_info_score
import pickle
import yaml
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import matplotlib.pyplot as plt
import seaborn as sns

from features import extract_spatial_features


class WaferPatternDiscovery:
    """
    Discover and track wafer defect patterns without predefined labels using OPTICS
    
    OPTICS (Ordering Points To Identify the Clustering Structure) is ideal because:
    - Automatically discovers number of patterns (no need to specify)
    - Handles varying pattern densities (rare defects vs common)
    - Identifies noise/novel patterns automatically
    - More robust than KMeans for unknown patterns
    
    This system can:
    1. Discover natural groupings in wafer defect patterns
    2. Detect novel/anomalous patterns automatically
    3. Find similar wafers to a given pattern
    4. Adapt as new patterns emerge
    """
    
    def __init__(self, min_samples=30, xi=0.05, knowledge_base_path=None):
        """
        Args:
            min_samples: Minimum samples to form a pattern cluster
            xi: Determines cluster extraction sensitivity (0.01-0.1)
                Lower = more clusters, Higher = fewer clusters
            knowledge_base_path: Path to pattern causes YAML file
        """
        self.min_samples = min_samples
        self.xi = xi
        self.scaler = StandardScaler()
        self.clusterer = None
        self.pca = PCA(n_components=10)
        self.features_fitted = False
        self.cluster_profiles = {}
        self.n_clusters = None
        self.pattern_knowledge = None
        
        # Load pattern knowledge base if provided
        if knowledge_base_path:
            self.load_pattern_knowledge(knowledge_base_path)
        else:
            # Try default location
            default_path = Path(__file__).parent.parent / 'data/knowledge/pattern_causes.yaml'
            if default_path.exists():
                self.load_pattern_knowledge(default_path)
        
    def fit(self, wafer_maps: np.ndarray):
        """
        Discover patterns in wafer maps
        
        Args:
            wafer_maps: Array of wafer maps [N, H, W]
        """
        print("Discovering patterns in wafer maps...")
        
        # Extract features
        print("Extracting spatial features...")
        features = self._extract_features_batch(wafer_maps)
        
        # Normalize features
        features_scaled = self.scaler.fit_transform(features)
        
        # Dimensionality reduction for visualization
        self.features_pca = self.pca.fit_transform(features_scaled)
        
        # Use OPTICS to discover patterns automatically
        print(f"Running OPTICS clustering (min_samples={self.min_samples}, xi={self.xi})...")
        self.clusterer = OPTICS(
            min_samples=self.min_samples,
            xi=self.xi,
            min_cluster_size=self.min_samples,
            metric='euclidean',
            n_jobs=-1
        )
        cluster_labels = self.clusterer.fit_predict(features_scaled)
        
        # Count discovered clusters (excluding noise: -1)
        unique_clusters = np.unique(cluster_labels[cluster_labels != -1])
        self.n_clusters = len(unique_clusters)
        noise_count = (cluster_labels == -1).sum()
        
        print(f"Discovered {self.n_clusters} distinct pattern groups")
        print(f"Noise points (novel patterns): {noise_count} ({noise_count/len(cluster_labels)*100:.1f}%)")
        
        # Build cluster profiles
        self._build_cluster_profiles(features, cluster_labels, wafer_maps)
        
        # OPTICS already identifies noise, but add Isolation Forest for scoring
        print("Training additional anomaly detector (for scoring)...")
        self.anomaly_detector = IsolationForest(
            contamination=0.05,
            random_state=42,
            n_jobs=-1
        )
        self.anomaly_detector.fit(features_scaled)
        
        # Train nearest neighbor search
        self.nn_searcher = NearestNeighbors(n_neighbors=5, metric='euclidean')
        self.nn_searcher.fit(features_scaled)
        
        self.features_fitted = True
        self.stored_features = features_scaled
        self.stored_wafer_maps = wafer_maps
        self.cluster_labels = cluster_labels  # Save cluster assignments for fast loading
        
        # Evaluate clustering quality (only for non-noise points)
        non_noise_mask = cluster_labels != -1
        if non_noise_mask.sum() > 1 and len(unique_clusters) > 1:
            silhouette = silhouette_score(
                features_scaled[non_noise_mask], 
                cluster_labels[non_noise_mask]
            )
            davies_bouldin = davies_bouldin_score(
                features_scaled[non_noise_mask], 
                cluster_labels[non_noise_mask]
            )
            
            print(f"\nClustering Quality (non-noise points):")
            print(f"  Silhouette Score: {silhouette:.4f} (higher is better, range: -1 to 1)")
            print(f"  Davies-Bouldin Index: {davies_bouldin:.4f} (lower is better)")
        else:
            print(f"\nClustering Quality: Insufficient clusters for quality metrics")
        
        return cluster_labels
    
    def predict_pattern(self, wafer_map: np.ndarray) -> Dict:
        """
        Analyze a new wafer map and determine:
        1. Which known pattern cluster it belongs to
        2. Whether it's anomalous (novel pattern)
        3. Similar historical wafers
        
        Args:
            wafer_map: Single wafer map [H, W]
            
        Returns:
            Dictionary with:
            - cluster_id: Which pattern group (0 to n_clusters-1)
            - is_anomaly: Boolean, True if novel/unusual
            - anomaly_score: Lower = more normal
            - confidence: How typical this pattern is
            - similar_wafers: Indices of similar historical wafers
            - pattern_description: Human-readable description
        """
        if not self.features_fitted:
            raise ValueError("Model not fitted. Call fit() first.")
        
        # Extract features
        features = extract_spatial_features(wafer_map).reshape(1, -1)
        features_scaled = self.scaler.transform(features)
        
        # Predict cluster using OPTICS
        # Note: OPTICS labels() gives cluster assignment
        from sklearn.metrics import pairwise_distances_argmin_min
        
        # Find which cluster center this is closest to
        if hasattr(self.clusterer, 'labels_'):
            # Get cluster centers (excluding noise)
            valid_clusters = [i for i in range(self.n_clusters)]
            cluster_centers = []
            for c in valid_clusters:
                mask = self.clusterer.labels_ == c
                if mask.any():
                    cluster_centers.append(self.stored_features[mask].mean(axis=0))
            
            if len(cluster_centers) > 0:
                cluster_centers = np.array(cluster_centers)
                cluster_id, min_dist = pairwise_distances_argmin_min(
                    features_scaled, cluster_centers
                )
                cluster_id = int(cluster_id[0])
                
                # Check if distance is too far (novel pattern)
                is_optics_noise = min_dist[0] > np.median(self.clusterer.reachability_[self.clusterer.reachability_ != np.inf])
            else:
                cluster_id = -1
                is_optics_noise = True
        else:
            cluster_id = -1
            is_optics_noise = True
        
        # Check with anomaly detector
        anomaly_score = self.anomaly_detector.score_samples(features_scaled)[0]
        is_isolation_anomaly = self.anomaly_detector.predict(features_scaled)[0] == -1
        
        # Combine both signals
        is_anomaly = is_optics_noise or is_isolation_anomaly
        
        # Find similar wafers
        distances, indices = self.nn_searcher.kneighbors(features_scaled)
        similar_wafers = indices[0].tolist()
        similarity_scores = 1 / (1 + distances[0])  # Convert distance to similarity
        
        # Calculate confidence based on distance to cluster center
        if cluster_id >= 0 and len(cluster_centers) > 0:
            distance_to_center = min_dist[0]
            confidence = 1 / (1 + distance_to_center)
        else:
            confidence = 0.0  # Novel pattern, no confidence
        
        # Get cause information if available
        cause_info = None
        if is_anomaly and self.pattern_knowledge:
            # Novel pattern - get default response
            cause_info = self.pattern_knowledge.get('novel_pattern', {}).get('default_response', {})
        elif not is_anomaly:
            # Known pattern - get specific causes
            cause_info = self._get_pattern_causes(cluster_id, confidence)
        
        result = {
            'cluster_id': int(cluster_id),
            'cluster_name': f"Pattern_{cluster_id}",
            'is_anomaly': bool(is_anomaly),
            'is_novel_pattern': bool(is_anomaly),
            'anomaly_score': float(anomaly_score),
            'confidence': float(confidence),
            'similar_wafers': similar_wafers,
            'similarity_scores': similarity_scores.tolist(),
            'pattern_description': self._describe_pattern(cluster_id, is_anomaly),
            'cluster_characteristics': self.cluster_profiles.get(cluster_id, {}),
            'root_causes': cause_info  # New: cause information
        }
        
        return result
    
    def _extract_features_batch(self, wafer_maps: np.ndarray) -> np.ndarray:
        """Extract features from multiple wafer maps"""
        from tqdm import tqdm
        features = []
        for wm in tqdm(wafer_maps, desc="Extracting features"):
            features.append(extract_spatial_features(wm))
        return np.array(features)
    
    def _find_optimal_clusters(self, features: np.ndarray, max_clusters=15) -> int:
        """
        Not needed with OPTICS - it auto-discovers clusters
        This is kept for backward compatibility
        """
        return self.n_clusters if self.n_clusters is not None else 9
    
    def _build_cluster_profiles(self, features, labels, wafer_maps):
        """Build profiles for each discovered cluster"""
        # Get unique clusters (excluding noise = -1)
        unique_clusters = np.unique(labels[labels != -1])
        
        for cluster_id in unique_clusters:
            cluster_mask = labels == cluster_id
            cluster_features = features[cluster_mask]
            
            if len(cluster_features) == 0:
                continue
            
            # Calculate statistics
            self.cluster_profiles[int(cluster_id)] = {
                'size': int(cluster_mask.sum()),
                'percentage': float(cluster_mask.sum() / len(labels) * 100),
                'feature_means': cluster_features.mean(axis=0).tolist(),
                'feature_stds': cluster_features.std(axis=0).tolist(),
                'representative_wafer_idx': self._find_representative(cluster_features, features)
            }
    
    def _find_representative(self, cluster_features, all_features):
        """Find most representative wafer in cluster (closest to centroid)"""
        centroid = cluster_features.mean(axis=0)
        distances = np.linalg.norm(all_features - centroid, axis=1)
        return int(np.argmin(distances))
    
    def load_pattern_knowledge(self, path: str):
        """Load pattern-cause knowledge base from YAML file"""
        try:
            with open(path, 'r') as f:
                self.pattern_knowledge = yaml.safe_load(f)
            print(f"Loaded pattern knowledge base from {path}")
        except Exception as e:
            print(f"Warning: Could not load pattern knowledge: {e}")
            self.pattern_knowledge = None
    
    def _get_pattern_causes(self, cluster_id: int, confidence: float) -> Optional[Dict]:
        """Get cause information for a pattern cluster"""
        if self.pattern_knowledge is None:
            return None
        
        # For now, map cluster IDs to pattern names
        # In production, this would use characteristic matching
        pattern_names = ["Center", "Donut", "Edge-Ring", "Local", "Near-Full"]
        
        if 0 <= cluster_id < len(pattern_names):
            pattern_name = pattern_names[cluster_id]
            
            # Find matching pattern in knowledge base
            for pattern in self.pattern_knowledge.get('patterns', []):
                if (pattern['pattern_name'] == pattern_name or 
                    pattern_name.lower() in [a.lower() for a in pattern.get('aliases', [])]):
                    
                    # Adjust cause probabilities based on confidence
                    cause_info = pattern.copy()
                    if confidence < 0.4:
                        cause_info['confidence_note'] = "Low confidence - consider multiple causes"
                    elif confidence < 0.7:
                        cause_info['confidence_note'] = "Medium confidence - partial match"
                    else:
                        cause_info['confidence_note'] = "High confidence - clear pattern match"
                    
                    return cause_info
        
        return None
    
    def _describe_pattern(self, cluster_id: int, is_anomaly: bool) -> str:
        """Generate human-readable pattern description"""
        if is_anomaly:
            return f"NOVEL PATTERN (not in known clusters) - Requires investigation"
        
        profile = self.cluster_profiles.get(cluster_id, {})
        size = profile.get('size', 0)
        pct = profile.get('percentage', 0)
        
        return f"Pattern Group {cluster_id} ({size} wafers, {pct:.1f}% of dataset)"
    
    def visualize_patterns(self, cluster_labels, save_path=None):
        """Visualize discovered patterns in 2D space"""
        plt.figure(figsize=(14, 10))
        
        # Use PCA features for visualization
        scatter = plt.scatter(
            self.features_pca[:, 0],
            self.features_pca[:, 1],
            c=cluster_labels,
            cmap='tab10',
            alpha=0.6,
            s=20
        )
        
        plt.colorbar(scatter, label='Pattern Cluster')
        plt.xlabel('PCA Component 1', fontsize=12)
        plt.ylabel('PCA Component 2', fontsize=12)
        plt.title('Discovered Wafer Defect Patterns', fontsize=16, fontweight='bold')
        plt.grid(alpha=0.3)
        
        # Add cluster centers
        centers_pca = self.pca.transform(
            self.scaler.transform(self.clusterer.cluster_centers_)
        )
        plt.scatter(
            centers_pca[:, 0],
            centers_pca[:, 1],
            c='red',
            marker='X',
            s=200,
            edgecolors='black',
            linewidths=2,
            label='Cluster Centers'
        )
        plt.legend()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Saved pattern visualization to {save_path}")
        
        plt.show()
    
    def get_cluster_summary(self) -> str:
        """Get summary of all discovered patterns"""
        summary = "DISCOVERED PATTERN CLUSTERS\n"
        summary += "="*70 + "\n\n"
        
        for cluster_id, profile in self.cluster_profiles.items():
            summary += f"Pattern {cluster_id}:\n"
            summary += f"  Size: {profile['size']} wafers ({profile['percentage']:.2f}%)\n"
            summary += f"  Characteristics: See representative wafer\n"
            summary += "\n"
        
        return summary
    
    def save(self, path: str):
        """Save the pattern discovery model"""
        model_data = {
        'scaler': self.scaler,
        'clusterer': self.clusterer,
        'anomaly_detector': self.anomaly_detector,
        'pca': self.pca,
        'n_clusters': self.n_clusters,
        'cluster_profiles': self.cluster_profiles,
        'features_pca': self.features_pca,
        'min_samples': self.min_samples,
        'xi': self.xi,
        'stored_features': self.stored_features,
        'cluster_labels': getattr(self, 'cluster_labels', None),
        'nn_searcher': getattr(self, 'nn_searcher', None),
        'pattern_knowledge': self.pattern_knowledge
        }
        
        with open(path, 'wb') as f:
            pickle.dump(model_data, f)
        
        print(f"Model saved to {path}")
    
    @classmethod
    def load(cls, path: str):
        """Load a saved pattern discovery model"""
        with open(path, 'rb') as f:
            model_data = pickle.load(f)
        
        instance = cls(
            min_samples=model_data.get('min_samples', 30),
            xi=model_data.get('xi', 0.05)
        )
        instance.scaler = model_data['scaler']
        instance.clusterer = model_data['clusterer']
        instance.anomaly_detector = model_data['anomaly_detector']
        instance.pca = model_data['pca']
        instance.n_clusters = model_data['n_clusters']
        instance.cluster_profiles = model_data['cluster_profiles']
        instance.features_pca = model_data['features_pca']
        instance.stored_features = model_data.get('stored_features')
        instance.cluster_labels = model_data.get('cluster_labels')  # Load cluster assignments
        instance.nn_searcher = model_data.get('nn_searcher')  # Load nearest neighbor searcher
        instance.pattern_knowledge = model_data.get('pattern_knowledge')
        instance.features_fitted = True
        
        # Recreate nn_searcher if missing (for old models)
        if instance.nn_searcher is None and instance.stored_features is not None:
            from sklearn.neighbors import NearestNeighbors
            instance.nn_searcher = NearestNeighbors(n_neighbors=5, metric='euclidean')
            instance.nn_searcher.fit(instance.stored_features)
        
        return instance


class OnlinePatternLearner:
    """
    Online learning system that adapts to changing patterns
    
    Use this when patterns evolve over time
    """
    
    def __init__(self, window_size=1000):
        """
        Args:
            window_size: Number of recent samples to keep for pattern updates
        """
        self.window_size = window_size
        self.recent_wafers = []
        self.recent_features = []
        self.pattern_history = []
        
    def update(self, wafer_map: np.ndarray, timestamp=None):
        """
        Add new wafer to the learning system
        Automatically detects if patterns are drifting
        """
        # Extract features
        features = extract_spatial_features(wafer_map)
        
        # Add to window
        self.recent_wafers.append(wafer_map)
        self.recent_features.append(features)
        
        # Maintain window size
        if len(self.recent_wafers) > self.window_size:
            self.recent_wafers.pop(0)
            self.recent_features.pop(0)
        
        # Periodically re-cluster to detect pattern drift
        if len(self.recent_wafers) % 100 == 0:
            self._detect_pattern_drift()
    
    def _detect_pattern_drift(self):
        """Detect if patterns have changed significantly"""
        if len(self.recent_features) < 100:
            return
        
        features = np.array(self.recent_features)
        
        # Cluster recent data
        n_clusters = min(9, len(features) // 50)
        if n_clusters < 2:
            return
        
        clusterer = KMeans(n_clusters=n_clusters, random_state=42)
        labels = clusterer.fit_predict(features)
        
        # Store pattern snapshot
        self.pattern_history.append({
            'timestamp': len(self.pattern_history),
            'n_clusters': n_clusters,
            'cluster_sizes': [int((labels == i).sum()) for i in range(n_clusters)]
        })
        
        # Alert if pattern distribution changed significantly
        if len(self.pattern_history) > 1:
            prev = self.pattern_history[-2]['cluster_sizes']
            curr = self.pattern_history[-1]['cluster_sizes']
            
            # Simple drift detection
            if len(prev) == len(curr):
                max_change = max(abs(p - c) for p, c in zip(prev, curr))
                if max_change > self.window_size * 0.2:
                    print(f"WARNING: Pattern drift detected! Cluster distribution changed significantly")


def optimize_optics_parameters(wafer_maps: np.ndarray, 
                               min_clusters=2, 
                               max_clusters=5,
                               sample_size=None,  # None = use all data
                               true_labels=None,
                               use_labels=False):
    """
    Optimize OPTICS parameters to discover 2-5 clusters
    
    Uses domain knowledge that wafer defects form 2-5 distinct patterns.
    Optionally uses existing labels for semi-supervised optimization.
    
    Args:
        wafer_maps: Array of wafer maps
        min_clusters: Minimum expected clusters (default 2)
        max_clusters: Maximum expected clusters (default 5)
        sample_size: Sample size for faster tuning (use subset)
        true_labels: Ground truth labels (optional, for semi-supervised)
        use_labels: If True, optimize for label agreement (ARI, NMI)
        
    Returns:
        Best (min_samples, xi) parameters
    """
    print(f"Optimizing OPTICS for {min_clusters}-{max_clusters} expected clusters...")
    
    # Use subset for faster parameter search
    if sample_size is not None and len(wafer_maps) > sample_size:
        indices = np.random.choice(len(wafer_maps), sample_size, replace=False)
        sample_maps = wafer_maps[indices]
        sample_labels = true_labels[indices] if true_labels is not None else None
        print(f"Using {sample_size} samples for parameter tuning")
    else:
        sample_maps = wafer_maps
        sample_labels = true_labels
        print(f"Using ALL {len(wafer_maps)} wafers for parameter tuning")
    
    # Parameter grid
    min_samples_values = [20, 30, 50, 70]
    xi_values = [0.01, 0.03, 0.05, 0.07, 0.10, 0.15]
    
    best_params = None
    best_score = -np.inf
    best_n_clusters = 0
    results = []
    
    print(f"\nTesting {len(min_samples_values) * len(xi_values)} parameter combinations...")
    
    for min_samples in min_samples_values:
        for xi in xi_values:
            try:
                # Quick fit
                model = WaferPatternDiscovery(min_samples=min_samples, xi=xi)
                cluster_labels = model.fit(sample_maps)
                n_clusters = model.n_clusters
                
                # Check if in desired range
                in_range = min_clusters <= n_clusters <= max_clusters
                
                # Calculate quality score (only for valid cluster counts)
                if in_range and n_clusters > 1:
                    non_noise = cluster_labels != -1
                    if non_noise.sum() > 0:
                        from sklearn.metrics import silhouette_score
                        silhouette = silhouette_score(
                            model.stored_features[non_noise], 
                            cluster_labels[non_noise]
                        )
                        
                        # Semi-supervised: use label agreement if available
                        if use_labels and sample_labels is not None:
                            # Calculate agreement with true labels (on non-noise points)
                            ari = adjusted_rand_score(sample_labels[non_noise], cluster_labels[non_noise])
                            nmi = normalized_mutual_info_score(sample_labels[non_noise], cluster_labels[non_noise])
                            
                            # Combined score: 50% unsupervised quality, 50% label agreement
                            score = 0.5 * silhouette + 0.3 * ari + 0.2 * nmi
                            label_quality = f"ARI={ari:.3f}, NMI={nmi:.3f}"
                        else:
                            # Unsupervised: bonus for being in the middle of the range
                            target_clusters = (min_clusters + max_clusters) / 2
                            cluster_penalty = abs(n_clusters - target_clusters) / max_clusters
                            
                            # Combined score
                            score = silhouette - (0.2 * cluster_penalty)
                            label_quality = ""
                    else:
                        score = -1
                        silhouette = -1
                        label_quality = ""
                else:
                    score = -1
                    silhouette = -1
                    label_quality = ""
                
                results.append({
                    'min_samples': min_samples,
                    'xi': xi,
                    'n_clusters': n_clusters,
                    'in_range': in_range,
                    'silhouette': silhouette,
                    'score': score
                })
                
                status = 'OK' if in_range else 'OUT OF RANGE'
                label_str = f" {label_quality}" if label_quality else ""
                print(f"  min_samples={min_samples:2d}, xi={xi:.2f} -> {n_clusters} clusters "
                      f"(Silhouette={silhouette:.3f}{label_str}) {status}")
                
                # Update best if better
                if in_range and score > best_score:
                    best_score = score
                    best_params = (min_samples, xi)
                    best_n_clusters = n_clusters
                    
            except Exception as e:
                print(f"  min_samples={min_samples:2d}, xi={xi:.2f} -> ERROR: {str(e)}")
                continue
    
    if best_params is None:
        print("\nWARNING: Could not find parameters in desired range!")
        print("Falling back to best parameters found...")
        # Find best overall
        results.sort(key=lambda x: x['silhouette'], reverse=True)
        if results:
            best_params = (results[0]['min_samples'], results[0]['xi'])
            best_n_clusters = results[0]['n_clusters']
    
    print(f"\nBest parameters: min_samples={best_params[0]}, xi={best_params[1]}")
    print(f"Expected clusters: {best_n_clusters}")
    print(f"Quality score: {best_score:.4f}")
    
    return best_params


def discover_patterns(wafer_maps: np.ndarray, 
                     min_samples=None, 
                     xi=None, 
                     visualize=True,
                     auto_tune=False,
                     expected_clusters=(2, 5),
                     true_labels=None,
                     use_labels=False):
    """
    Main function to discover patterns in wafer maps using OPTICS
    
    Args:
        wafer_maps: Array of wafer maps
        min_samples: Minimum samples to form a pattern cluster (None = auto-tune)
        xi: Cluster extraction sensitivity 0.01-0.1 (None = auto-tune)
        visualize: Whether to create visualizations
        auto_tune: If True, automatically tune parameters for 2-5 clusters
        expected_clusters: Tuple of (min, max) expected cluster count
        true_labels: Ground truth labels (optional, for semi-supervised tuning)
        use_labels: If True, optimize for label agreement (semi-supervised)
        
    Returns:
        Pattern discovery model and cluster labels
    """
    # Auto-tune if requested or if parameters not provided
    if auto_tune or (min_samples is None or xi is None):
        mode = "semi-supervised" if use_labels and true_labels is not None else "unsupervised"
        print(f"Auto-tuning OPTICS parameters ({mode} mode)...")
        min_samples, xi = optimize_optics_parameters(
            wafer_maps, 
            min_clusters=expected_clusters[0],
            max_clusters=expected_clusters[1],
            true_labels=true_labels,
            use_labels=use_labels
        )
        print()
    else:
        # Use defaults if not provided
        if min_samples is None:
            min_samples = 30
        if xi is None:
            xi = 0.05
    
    print(f"Using parameters: min_samples={min_samples}, xi={xi}")
    model = WaferPatternDiscovery(min_samples=min_samples, xi=xi)
    cluster_labels = model.fit(wafer_maps)
    
    # Validate cluster count
    n_clusters = model.n_clusters
    if not (expected_clusters[0] <= n_clusters <= expected_clusters[1]):
        print(f"\nWARNING: Found {n_clusters} clusters, expected {expected_clusters[0]}-{expected_clusters[1]}")
        print("Consider re-running with auto_tune=True or adjusting parameters")
    
    # Evaluate against true labels if provided
    if true_labels is not None:
        cluster_labels = model.clusterer.labels_
        non_noise = cluster_labels != -1
        if non_noise.sum() > 0:
            ari = adjusted_rand_score(true_labels[non_noise], cluster_labels[non_noise])
            nmi = normalized_mutual_info_score(true_labels[non_noise], cluster_labels[non_noise])
            
            print(f"\nAgreement with Known Labels:")
            print(f"  Adjusted Rand Index: {ari:.4f} (1.0 = perfect match)")
            print(f"  Normalized Mutual Info: {nmi:.4f} (1.0 = perfect match)")
            print(f"  Interpretation: {'Excellent' if ari > 0.7 else 'Good' if ari > 0.5 else 'Moderate' if ari > 0.3 else 'Low'} agreement")
    
    # Visualize if requested
    if visualize:
        model.visualize_patterns(cluster_labels)
    
    return model, cluster_labels


def find_novel_patterns(model: WaferPatternDiscovery, 
                       new_wafer_maps: np.ndarray,
                       threshold=0.0) -> List[int]:
    """
    Find wafers with novel/unknown patterns
    
    Args:
        model: Fitted pattern discovery model
        new_wafer_maps: New wafer maps to check
        threshold: Anomaly score threshold (lower = more strict)
        
    Returns:
        List of indices with novel patterns
    """
    novel_indices = []
    
    for idx, wafer_map in enumerate(new_wafer_maps):
        result = model.predict_pattern(wafer_map)
        
        if result['is_anomaly'] or result['anomaly_score'] < threshold:
            novel_indices.append(idx)
    
    return novel_indices


if __name__ == "__main__":
    print("="*80)
    print("PATTERN DISCOVERY SYSTEM - Handling Unknown/Changing Patterns")
    print("="*80)
    print()
    
    # Load data
    data_file = Path(__file__).parent.parent / 'data/processed/preprocessed_data.pkl'
    
    if data_file.exists():
        with open(data_file, 'rb') as f:
            data = pickle.load(f)
        
        X_train = data['X_train']
        X_test = data['X_test']
        
        print(f"Training data: {len(X_train)} wafer maps")
        print(f"Test data: {len(X_test)} wafer maps")
        print()
        
        # Discover patterns (unsupervised - no labels used!)
        print("STEP 1: Discovering patterns (unsupervised)...")
        print("-"*80)
        # Use auto-tuning to find optimal parameters for 2-5 clusters
        model, clusters = discover_patterns(X_train, auto_tune=True, 
                                          expected_clusters=(2, 5), visualize=False)
        
        print()
        print("STEP 2: Analyzing discovered patterns...")
        print("-"*80)
        print(model.get_cluster_summary())
        
        # Test on new data
        print("STEP 3: Testing on new wafers...")
        print("-"*80)
        
        # Test a few samples
        for i in range(min(5, len(X_test))):
            result = model.predict_pattern(X_test[i])
            
            print(f"\nWafer {i}:")
            print(f"  Pattern Group: {result['cluster_id']}")
            print(f"  Is Novel Pattern: {result['is_novel_pattern']}")
            print(f"  Confidence: {result['confidence']:.2%}")
            print(f"  Anomaly Score: {result['anomaly_score']:.4f}")
        
        # Find all novel patterns in test set
        print()
        print("STEP 4: Finding novel/unknown patterns in test set...")
        print("-"*80)
        
        novel_count = 0
        for i in range(len(X_test)):
            result = model.predict_pattern(X_test[i])
            if result['is_novel_pattern']:
                novel_count += 1
        
        print(f"Found {novel_count} wafers with novel patterns ({novel_count/len(X_test)*100:.1f}%)")
        print("These wafers should be flagged for engineer review")
        
        # Save model
        output_dir = Path(__file__).parent.parent / 'data/models/pattern_discovery'
        output_dir.mkdir(parents=True, exist_ok=True)
        
        model_file = output_dir / 'pattern_discovery_model.pkl'
        model.save(model_file)
        
        print()
        print("="*80)
        print("PATTERN DISCOVERY COMPLETE")
        print("="*80)
        print(f"Discovered {model.n_clusters} distinct pattern groups")
        print(f"Model saved to: {model_file}")
        
    else:
        print("Preprocessed data not found. Run preprocess.py first.")

