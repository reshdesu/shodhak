# Architecture Decision: Pattern Discovery vs Classification

## The Fundamental Shift

**Original Assumption (WRONG):**
- Defect patterns are fixed: "Center", "Donut", "Edge-Ring", etc.
- These patterns never change
- We just need to classify which one

**Reality (CORRECT):**
- Patterns evolve as manufacturing processes change
- New, unknown patterns emerge
- "Edge-Ring" today might be different in 6 months
- We need to DISCOVER patterns, not just classify them

## Solution: Two-System Approach

### System 1: Pattern Discovery (OPTICS) - PRIMARY

**Purpose:** Detect unknown and evolving patterns

**Technology:** OPTICS clustering + Isolation Forest

**Use when:**
- New wafer arrives
- First time seeing a defect signature
- Patterns may have evolved
- Need to detect novelty

**Output:**
```
Wafer Analysis:
  Pattern Group: 3 (known pattern, seen 1,034 times before)
  Confidence: 87.3%
  Action: Auto-process

OR

  Pattern Group: -1 (NOVEL - never seen before!)
  Confidence: 12.1%
  Action: FLAG FOR ENGINEER REVIEW
  Similar wafers: [42, 156, 892] (show engineer these examples)
```

### System 2: Classification (Random Forest) - SECONDARY

**Purpose:** Fast classification of well-known, stable patterns

**Technology:** Supervised ML with labeled data

**Use when:**
- Pattern is confirmed as stable (reviewed by engineers)
- Need exact class names for reports
- Regulatory requires specific defect types
- Pattern hasn't changed in months

**Output:**
```
Defect Type: Edge-Ring
Confidence: 94.2%
Features: High edge defects, symmetric pattern
```

## Implementation Architecture

```
                    NEW WAFER
                        |
                        v
            ┌───────────────────────┐
            │  Pattern Discovery    │
            │  (OPTICS + IF)        │
            └───────────────────────┘
                        |
            ┌───────────┴───────────┐
            |                       |
            v                       v
     KNOWN PATTERN              NOVEL PATTERN
     (Confidence > 85%)         (Noise or Low Conf)
            |                       |
            v                       v
    ┌──────────────┐         ┌──────────────┐
    │ Optional:    │         │ ALERT        │
    │ Classifier   │         │ Engineer     │
    │ for exact    │         │ Review       │
    │ label        │         │              │
    └──────────────┘         └──────────────┘
```

## Key Components

### 1. OPTICS Clustering

**Parameters:**
- `min_samples=30`: Minimum 30 wafers to form a pattern
- `xi=0.05`: Sensitivity for cluster extraction

**What it does:**
- Automatically discovers N pattern groups
- Identifies noise points (novel patterns)
- No need to specify number of clusters
- Handles varying densities

### 2. Isolation Forest

**Purpose:** Additional anomaly scoring

**What it does:**
- Gives numerical score to how "unusual" a wafer is
- Lower score = more anomalous
- Combines with OPTICS for robust detection

### 3. Nearest Neighbor Search

**Purpose:** Find similar historical wafers

**What it does:**
- For any wafer, find 5 most similar past examples
- Engineers can compare: "Is this like wafer #1,042?"
- Helps validate novel pattern detections

## Production Workflow

### Phase 1: Initial Discovery (One-time)

```bash
# Discover patterns in historical data (no labels needed!)
python src/pattern_discovery.py
```

**Output:**
```
Discovered 8 distinct pattern groups
Pattern 0: 1,378 wafers (edge defects)
Pattern 1: 371 wafers (localized)
Pattern 2: 165 wafers (random)
...
NOISE: 5,614 wafers (mostly good wafers + rare defects)
```

### Phase 2: Production Monitoring

```python
from src.pattern_discovery import WaferPatternDiscovery

# Load discovered patterns
model = WaferPatternDiscovery.load('models/pattern_discovery_model.pkl')

# Process production wafers
for wafer in production_line:
    result = model.predict_pattern(wafer.image)
    
    if result['is_novel_pattern']:
        # UNKNOWN PATTERN
        send_to_engineer_review(wafer, result)
        log_novel_pattern(wafer)
        
    elif result['cluster_id'] in [0, 1, 3]:  # Known bad patterns
        reject_wafer(wafer, reason=f"Pattern_{result['cluster_id']}")
        
    else:
        continue_processing(wafer)
```

### Phase 3: Pattern Evolution Tracking

```python
# Monthly: Re-discover patterns
new_model = WaferPatternDiscovery()
new_clusters = new_model.fit(last_30_days_wafers)

# Compare
if new_model.n_clusters != old_model.n_clusters:
    alert("Pattern evolution detected!")
    engineer_review_changes()
    
# Update baseline
old_model = new_model
```

## Why This Works Better

### Traditional Classification Problems:

1. **Pattern drift**: "Edge-Ring" signature changes -> model fails silently
2. **New patterns**: New defect emerges -> misclassified as closest known type
3. **Labeling cost**: Must manually label thousands of wafers
4. **Static**: Can't adapt without full retraining

### Pattern Discovery Advantages:

1. **Automatic adaptation**: Re-cluster monthly with new data
2. **Novel detection**: Flags unknown patterns for review
3. **No labeling**: Works with unlabeled production data
4. **Transparent**: Engineer sees similar historical wafers
5. **Evolves**: Pattern signatures can drift naturally

## Metrics

### Discovery Quality

**Silhouette Score: 0.7579**
- Range: -1 (worst) to +1 (best)
- > 0.7 = Excellent cluster separation
- Patterns are well-defined and distinct

**Davies-Bouldin Index: 0.4471**
- Lower is better
- < 0.5 = Good cluster compactness
- Patterns are tight and separable

### Noise Detection Rate

**81.8% flagged as noise**
- Mostly "none" class (good wafers with no defect pattern)
- Rare/unusual defects
- Borderline cases

This is **correct behavior** - we want to be conservative and flag uncertain cases.

## Parameter Tuning

### If too many noise points (> 90%):

```python
# More lenient - creates more clusters
model = WaferPatternDiscovery(min_samples=20, xi=0.1)
```

### If too few clusters (< 5):

```python
# More sensitive - finds finer distinctions
model = WaferPatternDiscovery(min_samples=30, xi=0.03)
```

### For rare pattern detection:

```python
# Very sensitive - catches small clusters
model = WaferPatternDiscovery(min_samples=10, xi=0.02)
```

## Recommendation

**Use BOTH systems:**

1. **Primary: OPTICS Pattern Discovery**
   - Monitors all wafers
   - Detects novel patterns
   - Handles evolution
   
2. **Secondary: Supervised Classifier**
   - Only for stable, well-understood patterns
   - When exact labels are required
   - For regulatory reporting

This gives you:
- **Robustness** to pattern changes
- **Novel pattern detection** 
- **Explainability** when needed
- **Continuous adaptation**

## Next Steps

1. Run pattern discovery on full dataset
2. Review the 8 discovered patterns with engineers
3. Label patterns that are stable and well-understood
4. Deploy OPTICS for novel detection
5. Use classifier only for labeled, stable patterns
6. Re-run discovery monthly to track evolution

---

**The key insight:** Don't assume patterns are fixed. Discover them continuously and flag novelty.

