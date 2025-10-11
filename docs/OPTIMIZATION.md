# OPTICS Parameter Optimization

## Overview

The Shodhak project includes automatic parameter optimization for OPTICS clustering, leveraging domain knowledge that wafer defects typically form 2-5 distinct patterns.

## How It Works

### Auto-Tuning Process

The optimization searches over a parameter grid:
- `min_samples`: [20, 30, 50, 70]
- `xi`: [0.01, 0.03, 0.05, 0.07, 0.10, 0.15]

For each combination (24 total), it:
1. Fits OPTICS on a sample of data (2000 wafers for speed)
2. Counts discovered clusters
3. Checks if cluster count is in expected range (2-5)
4. Calculates quality score:
   - Base score: Silhouette score (cluster separation)
   - Penalty: Distance from ideal cluster count
   - Combined: `silhouette - 0.2 * cluster_penalty`

### Selection Criteria

The algorithm selects parameters that:
1. Produce 2-5 clusters (hard constraint)
2. Maximize cluster quality (Silhouette score)
3. Prefer cluster counts closer to the middle of range

## Usage

### Automatic (Recommended)

```bash
# Use auto-tuning (default)
uv run shodhak.py discover --auto-tune
```

This will:
- Test 24 parameter combinations
- Find best parameters for 2-5 clusters
- Use optimal settings for full dataset

### Custom Cluster Range

```bash
# Expect 3-4 clusters instead
uv run shodhak.py discover --min-clusters 3 --max-clusters 4
```

### Manual Parameters

```bash
# Skip auto-tuning, use specific parameters
uv run shodhak.py discover --no-auto-tune --min-samples 50 --xi 0.03
```

## Python API

```python
from pattern_discovery import discover_patterns, optimize_optics_parameters

# Automatic optimization
model, labels = discover_patterns(
    wafer_maps,
    auto_tune=True,
    expected_clusters=(2, 5)
)

# Manual optimization
best_min_samples, best_xi = optimize_optics_parameters(
    wafer_maps,
    min_clusters=2,
    max_clusters=5,
    sample_size=2000
)

# Use optimized parameters
model, labels = discover_patterns(
    wafer_maps,
    min_samples=best_min_samples,
    xi=best_xi,
    auto_tune=False
)
```

## Parameters Explained

### min_samples
- **What it does**: Minimum number of neighbors for a point to be a core point
- **Effect**: 
  - Lower (20): More sensitive, finds smaller clusters
  - Higher (70): Less sensitive, only large dense clusters
- **Domain context**: Should be ~1-2% of dataset size

### xi
- **What it does**: Minimum steepness in reachability plot to constitute a cluster boundary
- **Effect**:
  - Lower (0.01): More clusters, finer granularity
  - Higher (0.15): Fewer clusters, coarser grouping
- **Domain context**: 0.03-0.07 works well for wafer patterns

## Performance

- Parameter search: ~2-5 minutes (2000 sample subset)
- Full dataset fit: ~3-10 minutes (6866 wafers)
- Total time with auto-tune: ~5-15 minutes

## When to Use Manual Parameters

Use manual parameters when:
1. You have specific domain knowledge about optimal settings
2. You want faster iteration (skip grid search)
3. You're fine-tuning after initial auto-tune
4. Production deployment with known-good parameters

## Validation

The system validates results:
```
WARNING: Found 8 clusters, expected 2-5
Consider re-running with auto_tune=True or adjusting parameters
```

If you see this warning:
1. Run with `--auto-tune` 
2. Adjust `--min-clusters` and `--max-clusters` if expectations changed
3. Check if data characteristics changed (more defect types emerged)

## Example Output

```
Auto-tuning OPTICS parameters...
Optimizing OPTICS for 2-5 expected clusters...
Using 2000 samples for parameter tuning

Testing 24 parameter combinations...
  min_samples=20, xi=0.01 -> 12 clusters (Silhouette=0.423) OUT OF RANGE
  min_samples=20, xi=0.03 -> 8 clusters (Silhouette=0.556) OUT OF RANGE
  min_samples=20, xi=0.05 -> 4 clusters (Silhouette=0.689) OK
  min_samples=20, xi=0.07 -> 3 clusters (Silhouette=0.712) OK
  ...

Best parameters: min_samples=30, xi=0.07
Expected clusters: 3
Quality score: 0.7024

Using parameters: min_samples=30, xi=0.07
Discovered 3 distinct pattern groups
```

## Advanced: Custom Optimization

For custom optimization strategies:

```python
from pattern_discovery import WaferPatternDiscovery
from sklearn.metrics import silhouette_score

def custom_optimize(wafer_maps):
    best_score = -np.inf
    best_params = None
    
    # Your custom parameter space
    for min_samples in [10, 20, 30, 40]:
        for xi in [0.02, 0.05, 0.08]:
            model = WaferPatternDiscovery(min_samples, xi)
            labels = model.fit(wafer_maps)
            
            # Your custom scoring
            if 2 <= model.n_clusters <= 5:
                score = silhouette_score(model.stored_features, labels)
                if score > best_score:
                    best_score = score
                    best_params = (min_samples, xi)
    
    return best_params
```

## References

- OPTICS Algorithm: Ankerst et al., "OPTICS: Ordering Points To Identify the Clustering Structure" (1999)
- Silhouette Score: Rousseeuw, "Silhouettes: a graphical aid to the interpretation and validation of cluster analysis" (1987)

