# Semi-Supervised Pattern Discovery

## Overview

Shodhak uses semi-supervised optimization by default. It uses existing labels to improve clustering quality, leveraging the WM-811K dataset's labeled patterns (Center, Donut, Edge-Ring, etc.) to guide parameter selection while still discovering natural groupings.

**Note**: The system automatically uses semi-supervised mode whenever labels are available. If no labels are found, it falls back to unsupervised mode.

## Why Semi-Supervised?

**The Best of Both Worlds:**
- **From Labels**: Validate that discovered clusters align with known defect types
- **From Data**: Still discover natural groupings, not forced into predefined categories
- **Result**: Parameters optimized for both cluster quality AND alignment with domain knowledge

## How It Works

### Unsupervised Mode (Default)
Optimizes for:
- Cluster separation (Silhouette score)
- Expected cluster count (2-5)

### Semi-Supervised Mode
Optimizes for:
- **50%** Cluster quality (Silhouette)
- **30%** Label agreement (Adjusted Rand Index)
- **20%** Information preservation (Normalized Mutual Info)

**Key Difference**: Semi-supervised mode finds clusters that both:
1. Have good natural separation in the data
2. Align well with known defect pattern labels

## Usage

### CLI

```bash
# Discover patterns (automatically uses semi-supervised mode if labels exist)
uv run shodhak.py discover --auto-tune

# The system automatically:
# - Loads labels if available
# - Uses semi-supervised optimization
# - Falls back to unsupervised if no labels found
```

### Python API

```python
from pattern_discovery import discover_patterns
import pickle

# Load data
with open('data/processed/preprocessed_data.pkl', 'rb') as f:
    data = pickle.load(f)

X_train = data['X_train']
y_train = data['y_train']

# Semi-supervised (default behavior)
model, labels = discover_patterns(
    X_train,
    auto_tune=True,
    true_labels=y_train,
    use_labels=True  # Always True by default
)

# Unsupervised (only if you explicitly want to ignore labels)
model, labels = discover_patterns(
    X_train,
    auto_tune=True,
    true_labels=None,
    use_labels=False
)
```

## Metrics Explained

### Adjusted Rand Index (ARI)
- **Range**: -1 to 1 (1 = perfect agreement)
- **Meaning**: How well discovered clusters match known labels
- **Interpretation**:
  - 1.0: Perfect match with labels
  - 0.7+: Excellent agreement
  - 0.5-0.7: Good agreement
  - 0.3-0.5: Moderate agreement
  - <0.3: Low agreement

### Normalized Mutual Information (NMI)
- **Range**: 0 to 1 (1 = perfect match)
- **Meaning**: Information shared between discovered clusters and labels
- **Interpretation**:
  - 1.0: Perfect information preservation
  - 0.7+: Excellent
  - 0.5-0.7: Good
  - <0.5: Poor

### Silhouette Score
- **Range**: -1 to 1 (1 = perfect clusters)
- **Meaning**: How well-separated and compact clusters are
- **Interpretation**:
  - 0.7+: Excellent natural grouping
  - 0.5-0.7: Good
  - 0.3-0.5: Weak
  - <0.3: Poor

## Example Output

### With Labels (Default)
```
Auto-tuning OPTICS parameters...
Optimizing OPTICS for 2-5 expected clusters...
Using semi-supervised optimization with 9 known label classes

Testing 24 parameter combinations...
  min_samples=20, xi=0.05 -> 4 clusters (Silhouette=0.689 ARI=0.654, NMI=0.702) OK
  min_samples=20, xi=0.07 -> 3 clusters (Silhouette=0.712 ARI=0.598, NMI=0.671) OK
  ...

Best parameters: min_samples=20, xi=0.05
Expected clusters: 4
Quality score: 0.7412

Discovered 4 distinct pattern groups

Agreement with Known Labels:
  Adjusted Rand Index: 0.6542 (1.0 = perfect match)
  Normalized Mutual Info: 0.7018 (1.0 = perfect match)
  Interpretation: Good agreement
```

## When Semi-Supervised Mode is Used

**Always, by default** - The system automatically uses semi-supervised mode whenever labels are available. This provides:
- Better clustering quality with label guidance
- Alignment with known defect types
- Validation that clusters match domain knowledge
- Still data-driven (not forced classification)

**Fallback to Unsupervised** - Only when:
- No labels are found in the data
- You explicitly pass `use_labels=False` (not recommended)
- Labels are corrupted or invalid

## Comparison

| Aspect | Unsupervised | Semi-Supervised |
|--------|-------------|----------------|
| **Uses labels** | No | Yes (for tuning) |
| **Optimization goal** | Pure cluster quality | Quality + label agreement |
| **Discovery** | Fully data-driven | Guided by known patterns |
| **Novel patterns** | Better at finding | May miss some |
| **Validation** | Internal metrics only | Also external validation |
| **Best for** | Exploration, new patterns | Production, validation |

## Advanced: Custom Scoring

You can customize the semi-supervised scoring:

```python
# Default weights
score = 0.5 * silhouette + 0.3 * ari + 0.2 * nmi

# Custom weights (modify in src/pattern_discovery.py)
# More emphasis on label agreement:
score = 0.3 * silhouette + 0.5 * ari + 0.2 * nmi

# More emphasis on cluster quality:
score = 0.7 * silhouette + 0.2 * ari + 0.1 * nmi
```

## Labels vs Discovered Clusters

**Important**: The discovered clusters are NOT forced to match labels exactly. Instead:
- OPTICS still discovers natural data groupings
- Semi-supervised mode just prefers parameters that happen to align well with labels
- If the data naturally forms different groups than labeled, it will still find them

**Example Scenarios:**

1. **High ARI (0.8+)**: Discovered clusters closely match label categories
   - Center defects group together
   - Edge defects group together
   - Novel patterns might be in noise

2. **Moderate ARI (0.4-0.6)**: Partial alignment
   - Some label classes split into sub-patterns
   - Some label classes merge together
   - Natural data structure differs from labels

3. **Low ARI (<0.3)**: Different structure
   - Data has different natural groupings than labels
   - Labels might not capture true patterns
   - Consider using unsupervised mode

## Troubleshooting

### "Low agreement" despite good silhouette
**Cause**: Natural data grouping differs from label structure  
**Solution**: This is OK! The data is telling you something. Investigate why:
- Maybe labels are too coarse (multiple sub-patterns in one label)
- Maybe labels are too fine (similar patterns labeled differently)
- Maybe process changed since labeling

### Semi-supervised finds fewer clusters
**Cause**: Optimization prefers parameters that match label count  
**Solution**: If you want more granular discovery, use unsupervised mode

### Scores look worse with semi-supervised
**Cause**: Trade-off between quality and label agreement  
**Solution**: 
- Check if ARI/NMI improved (that's the goal)
- If silhouette dropped significantly, may indicate labels don't match data well
- Consider unsupervised mode if label agreement isn't important

## References

- Adjusted Rand Index: Hubert & Arabie (1985)
- Normalized Mutual Information: Strehl & Ghosh (2002)
- Semi-Supervised Clustering: Basu, Bilenko & Mooney (2004)

