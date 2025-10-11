# Pattern Discovery for Evolving Wafer Defects

## The Real Problem

Traditional classification assumes:
- **Fixed patterns**: "Center", "Donut", "Edge-Ring" are always the same
- **Known patterns**: All defect types are predefined
- **Static system**: Patterns don't change over time

**Reality in Manufacturing:**
- **Patterns evolve**: Process changes create new defect signatures
- **Unknown patterns emerge**: New equipment, materials, or processes
- **Signatures drift**: "Edge-Ring" today might look different in 6 months
- **Novel defects**: Never-seen-before patterns need to be caught

## Solution: Pattern Discovery with OPTICS

### Why OPTICS?

**OPTICS (Ordering Points To Identify the Clustering Structure)**

Advantages for wafer manufacturing:
1. **Auto-discovers patterns** - No need to specify how many
2. **Handles varying densities** - Rare defects AND common ones
3. **Identifies noise automatically** - Novel patterns flagged as outliers
4. **Hierarchical clustering** - Can find patterns at different scales
5. **Robust to shape** - Doesn't assume circular clusters like KMeans

### How It Works

```
New Wafer -> Extract Features -> OPTICS Analysis -> Result
                                       |
                                       |
                                       v
                    Known Pattern Group 0-N?
                            or
                    NOVEL Pattern (noise point)?
```

## Three-Tier Approach

### Tier 1: Pattern Discovery (Unsupervised)

**Use OPTICS to discover natural pattern groups**

```python
from src.pattern_discovery import WaferPatternDiscovery

# Discover patterns in historical data (no labels needed!)
discoverer = WaferPatternDiscovery(min_samples=30, xi=0.05)
clusters = discoverer.fit(historical_wafer_maps)

# OPTICS automatically finds:
# - Pattern_0: 2,500 wafers (central defects)
# - Pattern_1: 1,800 wafers (edge defects)  
# - Pattern_2: 900 wafers (scattered)
# - NOISE: 300 wafers (novel patterns)
```

**Output:**
```
Discovered 8 distinct pattern groups
Noise points (novel patterns): 420 (5.1%)

Pattern 0: 2,134 wafers (27.6%) - Dense cluster
Pattern 1: 1,892 wafers (24.5%) - Dense cluster
Pattern 2: 1,034 wafers (13.4%) - Medium density
...
Pattern 7: 67 wafers (0.9%) - Sparse cluster
NOISE: 420 wafers (5.4%) - Potential novel patterns
```

### Tier 2: Novel Pattern Detection

**When a new wafer arrives:**

```python
# Analyze new wafer
result = discoverer.predict_pattern(new_wafer_map)

if result['is_novel_pattern']:
    # FLAG FOR ENGINEER REVIEW
    alert_engineers({
        'message': 'Novel defect pattern detected',
        'wafer_id': wafer_id,
        'similar_to': result['similar_wafers'],
        'confidence': result['confidence']
    })
else:
    # Known pattern
    assign_to_pattern_group(result['cluster_id'])
```

**Example Output:**
```
Wafer Analysis:
  Pattern Group: 3
  Is Novel Pattern: FALSE
  Confidence: 87.3%
  Description: Pattern Group 3 (1,034 wafers, 13.4% of dataset)
  
Wafer Analysis:
  Pattern Group: -1
  Is Novel Pattern: TRUE  <-- ALERT!
  Confidence: 12.1%
  Description: NOVEL PATTERN - Requires investigation
  Similar Historical Wafers: [42, 156, 892, 1043, 2341]
```

### Tier 3: Continual Learning

**Adapt as patterns evolve:**

```python
from src.pattern_discovery import OnlinePatternLearner

# Track patterns over time
learner = OnlinePatternLearner(window_size=1000)

# Process incoming wafers
for wafer in production_stream:
    learner.update(wafer, timestamp=now())
    
    # Every 100 wafers, check for pattern drift
    # Automatically detects if distributions changed
```

**Output:**
```
WARNING: Pattern drift detected!
  Previous distribution: [2500, 1800, 900, ...]
  Current distribution: [1200, 2100, 1500, ...]
  
Action: Re-cluster and update baselines
```

## Comparison: Traditional vs Pattern Discovery

| Aspect | Traditional (Supervised) | Pattern Discovery (OPTICS) |
|--------|-------------------------|----------------------------|
| **Requires labels** | YES - need "Center", "Donut", etc. | NO - discovers automatically |
| **Handles new patterns** | NO - only knows trained classes | YES - flags as novel |
| **Adapts to drift** | NO - fixed forever | YES - can re-cluster |
| **Works with unlabeled data** | NO | YES |
| **Detects unknown** | NO - forces into known class | YES - identifies as noise |
| **Engineer effort** | HIGH - must label everything | LOW - auto-discovery |

## Production Workflow

### Phase 1: Initial Discovery

```bash
# Discover patterns in existing data (no labels needed)
python src/pattern_discovery.py

# Output:
# - Discovered N pattern groups
# - Saved pattern_discovery_model.pkl
# - Visualization of patterns
```

### Phase 2: Production Monitoring

```python
from src.pattern_discovery import WaferPatternDiscovery

# Load discovered patterns
model = WaferPatternDiscovery.load('data/models/pattern_discovery_model.pkl')

# Process new wafers
for wafer_id, wafer_map in production_wafers:
    result = model.predict_pattern(wafer_map)
    
    if result['is_novel_pattern']:
        # ENGINEER ALERT: Unknown pattern
        flag_for_review(wafer_id, severity='HIGH')
        log_novel_pattern(wafer_id, result)
        
    elif result['confidence'] < 0.70:
        # LOW CONFIDENCE: Borderline pattern
        flag_for_review(wafer_id, severity='MEDIUM')
        
    else:
        # KNOWN PATTERN: Auto-process
        route_to_known_process(result['cluster_id'])
```

### Phase 3: Pattern Evolution

```bash
# Monthly: Re-discover patterns with recent data
python src/pattern_discovery.py --window last_30_days

# Compare with previous patterns:
# - Which patterns disappeared?
# - Which new patterns emerged?
# - How did signatures change?
```

## Key Advantages

### 1. No Labeling Required

**Traditional:**
```
Engineer must manually label 10,000+ wafers:
  - Is this "Center"? 
  - Is this "Donut"?
  - Weeks of work
```

**Pattern Discovery:**
```
OPTICS automatically groups similar wafers
  - No manual labeling
  - Discovers patterns you didn't know existed
  - Minutes of compute
```

### 2. Handles Unknown Patterns

**Traditional:**
```
New pattern emerges
  - Model confused, misclassifies
  - Might call it "Edge-Ring" when it's actually new
  - No way to know it's novel
  - Silent failures
```

**Pattern Discovery:**
```
New pattern emerges
  - OPTICS flags as noise
  - Engineer alerted
  - "This doesn't match any known pattern"
  - Engineer investigates
  - Can add to system knowledge
```

### 3. Adapts to Changes

**Traditional:**
```
Pattern drifts over 6 months
  - Model becomes obsolete
  - Need to relabel everything
  - Retrain from scratch
  - Expensive and slow
```

**Pattern Discovery:**
```
Pattern drifts
  - Re-cluster monthly
  - Auto-adapts
  - Use recent unlabeled data
  - Discover evolved patterns
  - Continuous improvement
```

## Implementation Guide

### Step 1: Discover Initial Patterns

```bash
python src/pattern_discovery.py
```

Creates:
- Pattern groups (e.g., 8-12 natural clusters)
- Noise points (novel patterns)
- Cluster profiles
- Visualization

### Step 2: Integrate into Production

```python
# Load model
model = WaferPatternDiscovery.load('data/models/pattern_discovery_model.pkl')

# Production loop
def process_wafer(wafer_id, wafer_map):
    result = model.predict_pattern(wafer_map)
    
    # Decision logic
    if result['is_novel_pattern']:
        return {
            'action': 'REVIEW',
            'reason': 'Novel pattern detected',
            'similar_wafers': result['similar_wafers']
        }
    
    elif result['confidence'] > 0.85:
        return {
            'action': 'AUTO_PROCESS',
            'pattern_group': result['cluster_id']
        }
    
    else:
        return {
            'action': 'LOW_CONFIDENCE',
            'pattern_group': result['cluster_id'],
            'confidence': result['confidence']
        }
```

### Step 3: Monitor and Update

```python
# Weekly: Check for pattern drift
current_wafers = get_last_week_wafers()
model_updated = WaferPatternDiscovery()
new_clusters = model_updated.fit(current_wafers)

# Compare with baseline
if new_clusters.n_clusters != model.n_clusters:
    alert_pattern_change()
```

## OPTICS Parameters

### min_samples (Default: 30)
- **Lower** (10-20): Finds smaller, more granular patterns
- **Higher** (50-100): Finds only major patterns, more robust to noise

### xi (Default: 0.05)
- **Lower** (0.01-0.03): More clusters, finer distinctions
- **Higher** (0.1-0.2): Fewer clusters, broader groups

**Recommendation for wafer maps:**
- Start with: `min_samples=30, xi=0.05`
- If too many clusters: Increase `xi` to 0.1
- If missing rare patterns: Decrease `min_samples` to 20

## When to Use What

### Use Pattern Discovery (OPTICS) when:
- Patterns can change over time
- New defect types emerge
- Don't have labeled data
- Need to detect novel patterns
- Want automatic adaptation

### Use Traditional Classification when:
- Patterns are truly fixed
- Have abundant labeled data
- Regulatory requires specific class names
- Patterns well-understood and stable

## Real-World Example

**Scenario:** Semiconductor fab with evolving defects

**Month 1:** Run OPTICS
```
Discovered: 8 pattern groups
- Pattern_0: 2,500 wafers (dense central)
- Pattern_1: 1,800 wafers (edge ring)
- Pattern_2: 900 wafers (scattered)
- ...
- NOISE: 300 wafers (investigate these!)
```

**Month 2-6:** Production monitoring
```
98% of wafers in known patterns - Auto-process
2% of wafers are novel patterns - Engineer review
```

**Month 6:** Pattern evolution detected
```
Re-run OPTICS:
- Pattern_0 split into Pattern_0a and Pattern_0b
- New Pattern_9 emerged (500 wafers)
- Pattern_3 disappeared
```

**Action:** Update baseline, continue monitoring

## Files Generated

```
data/models/pattern_discovery/
├── pattern_discovery_model.pkl     # OPTICS model
├── cluster_visualization.png       # 2D pattern map
├── cluster_profiles.json           # Pattern descriptions
├── novel_patterns.txt              # List of novel wafers
└── pattern_evolution_log.txt       # How patterns changed
```

## Summary

**Traditional Approach:**
```
Labels -> Train classifier -> Predict known classes
  Problem: Can't handle unknown or evolving patterns
```

**Pattern Discovery Approach:**
```
Wafers -> OPTICS discovers groups -> Flag known vs novel
  Advantage: Handles unknown and changing patterns
```

**Best Practice:** Use BOTH
1. **Pattern Discovery** for unknown/novel detection
2. **Traditional classifier** for well-known, stable patterns
3. Engineer reviews novel patterns, adds to knowledge base

This gives you **automatic novel pattern detection** while maintaining **explainable classifications** for known defects.

