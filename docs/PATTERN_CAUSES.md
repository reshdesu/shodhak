# Pattern Cause Diagnosis System

## Overview

The pattern cause diagnosis system enriches pattern discovery with **root cause analysis**. When a wafer defect pattern is detected, the system automatically provides:
- **Likely root causes** with probability rankings
- **Recommended corrective actions** for engineers
- **Severity and yield impact** estimates
- **Similar historical wafers** for reference

This bridges the gap between **pattern detection** and **actionable insights**.

## Architecture

```
Wafer > Pattern Discovery > Pattern ID > Knowledge Base > Root Causes
                                                        > Actions
                                                        > Severity
```

### Components

1. **Pattern Discovery** (`src/pattern_discovery.py`): Discovers patterns using OPTICS
2. **Knowledge Base** (`data/knowledge/pattern_causes.yaml`): Maps patterns to causes
3. **Prediction API** (`predict_pattern()`): Returns pattern + cause information

## Knowledge Base Structure

### Pattern Causes YAML

```yaml
patterns:
  - pattern_name: "Center"
    aliases: ["center", "loc"]
    causes:
      - cause: "Chuck vacuum leak"
        probability: "High"
        description: "Wafer not properly secured"
        indicators: ["Defects concentrated in center"]
    recommended_actions:
      - "Check chuck vacuum pressure"
      - "Inspect wafer flatness"
    severity: "High"
    typical_yield_impact: "15-30%"
```

### Fields

- **pattern_name**: Human-readable pattern name
- **aliases**: Alternative names for matching
- **causes**: List of possible root causes
  - **cause**: Name of the root cause
  - **probability**: High/Medium/Low likelihood
  - **description**: Detailed explanation
  - **indicators**: Observable signs
- **recommended_actions**: Step-by-step remediation
- **severity**: Critical/High/Medium/Low/None
- **typical_yield_impact**: Expected yield loss percentage

## Usage

### Python API

```python
from pattern_discovery import WaferPatternDiscovery

# Load model (includes knowledge base)
model = WaferPatternDiscovery.load('data/models/pattern_discovery_model.pkl')

# Analyze wafer
result = model.predict_pattern(wafer_map)

# Access cause information
if result['root_causes']:
    print(f"Pattern: {result['root_causes']['pattern_name']}")
    print(f"Severity: {result['root_causes']['severity']}")
    print(f"Yield Impact: {result['root_causes']['typical_yield_impact']}")
    
    # Possible causes
    for cause in result['root_causes']['causes']:
        print(f"\nCause: {cause['cause']} ({cause['probability']})")
        print(f"  {cause['description']}")
    
    # Recommended actions
    print("\nActions:")
    for action in result['root_causes']['recommended_actions']:
        print(f"  - {action}")
```

### Demo Script

```bash
# Run interactive demo
uv run scripts/demo_pattern_causes.py
```

The demo shows:
- Multiple wafer analyses
- Full cause reports
- Confidence levels
- Actionable recommendations

### CLI (Planned)

```bash
# Analyze single wafer
uv run shodhak.py diagnose --wafer-id 12345

# Batch analysis with cause reporting
uv run shodhak.py discover --auto-tune --report-causes
```

## Example Output

```
================================================================================
WAFER #42 - DIAGNOSIS REPORT
================================================================================

Pattern Match: Pattern_0
Confidence: 87.3%
Is Novel Pattern: No

--------------------------------------------------------------------------------
ROOT CAUSE ANALYSIS
--------------------------------------------------------------------------------

Pattern Type: Center
Confidence: High confidence - clear pattern match

Severity: High
Typical Yield Impact: 15-30%

POSSIBLE ROOT CAUSES:

1. Chuck vacuum leak (Probability: High)
   Description: Wafer not properly secured during processing
   Key Indicators:
     - Defects concentrated in center
     - Circular pattern

2. Spin coating non-uniformity (Probability: Medium)
   Description: Photoresist application issue in center region
   Key Indicators:
     - Center thickness variation
     - Process step timing

RECOMMENDED ACTIONS:
  1. Check chuck vacuum pressure
  2. Inspect wafer flatness
  3. Verify spin coating parameters
  4. Review ion implantation alignment

--------------------------------------------------------------------------------
SIMILAR HISTORICAL WAFERS (for reference):
  1. Wafer #38 (Similarity: 94.2%)
  2. Wafer #127 (Similarity: 91.8%)
  3. Wafer #203 (Similarity: 89.5%)
```

## Customizing the Knowledge Base

### Adding New Patterns

1. Edit `data/knowledge/pattern_causes.yaml`
2. Add new pattern entry:

```yaml
patterns:
  - pattern_name: "New-Pattern"
    aliases: ["new", "custom"]
    causes:
      - cause: "Your root cause"
        probability: "High"
        description: "Why this happens"
        indicators: ["Observable signs"]
    recommended_actions:
      - "What to do about it"
    severity: "Medium"
    typical_yield_impact: "5-10%"
```

3. Reload model or restart application

### Updating Existing Patterns

Edit the corresponding section in `pattern_causes.yaml`:
- Add/remove causes
- Update probabilities based on new data
- Refine recommendations based on what works
- Update yield impact estimates

### Domain-Specific Customization

The knowledge base is **editable** and should be:
- Updated with production experience
- Calibrated to your fab's specific conditions
- Reviewed by process engineers
- Versioned in git for tracking changes

## Pattern Matching Strategy

### Current: Simple Mapping

For simplicity, cluster IDs map to pattern names:
- Cluster 0 - "Center"
- Cluster 1 - "Donut"
- Cluster 2 - "Edge-Ring"
- etc.

### Future: Characteristic Matching

More robust matching based on features:

```python
def match_pattern(cluster_characteristics):
    # Check if center density is high
    if cluster_characteristics['center_density'] > 0.7:
        return "Center"
    
    # Check for ring pattern
    if cluster_characteristics['ring_detected']:
        return "Donut"
    
    # etc.
```

This allows patterns to be identified regardless of cluster ID.

## Novel Pattern Handling

For unknown/novel patterns:

```yaml
novel_pattern:
  default_response:
    cause: "Unknown - requires investigation"
    recommended_actions:
      - "Flag for engineer review"
      - "Collect additional wafer data"
      - "Review recent process changes"
    severity: "Unknown"
    investigation_priority: "High"
```

Novel patterns get generic guidance to start investigation.

## Integration with Production Systems

### Workflow

1. **Real-time Analysis**: Wafer scanned after process step
2. **Pattern Detection**: OPTICS clustering identifies pattern
3. **Cause Lookup**: Knowledge base queried for causes
4. **Alert Generation**: If severity is high, alert engineers
5. **Action Tracking**: Log which actions were taken
6. **Feedback Loop**: Update probabilities based on what fixed it

### API Response Format

```json
{
  "cluster_id": 0,
  "cluster_name": "Pattern_0",
  "confidence": 0.873,
  "is_novel_pattern": false,
  "root_causes": {
    "pattern_name": "Center",
    "severity": "High",
    "typical_yield_impact": "15-30%",
    "confidence_note": "High confidence - clear pattern match",
    "causes": [
      {
        "cause": "Chuck vacuum leak",
        "probability": "High",
        "description": "Wafer not properly secured during processing",
        "indicators": ["Defects concentrated in center", "Circular pattern"]
      }
    ],
    "recommended_actions": [
      "Check chuck vacuum pressure",
      "Inspect wafer flatness"
    ]
  },
  "similar_wafers": [38, 127, 203]
}
```

## Maintenance

### Regular Updates

- **Weekly**: Review new patterns, update probabilities
- **Monthly**: Analyze which recommendations worked
- **Quarterly**: Major knowledge base review with engineers

### Metrics to Track

- **Cause Accuracy**: Did the suggested cause match reality?
- **Action Effectiveness**: Did the action fix the issue?
- **Time to Resolution**: How fast was the issue resolved?
- **Yield Recovery**: Did yield improve after actions?

### Version Control

```bash
# Track changes
git diff data/knowledge/pattern_causes.yaml

# Commit updates
git add data/knowledge/pattern_causes.yaml
git commit -m "Updated Center pattern causes based on Q2 data"

# Tag versions
git tag -a kb-v1.2 -m "Knowledge base version 1.2"
```

## Benefits

### For Engineers
- **Faster diagnosis**: Immediate cause suggestions
- **Structured approach**: Systematic troubleshooting
- **Historical context**: See similar past cases
- **Priority guidance**: Know what's critical

### For Production
- **Reduced downtime**: Faster issue resolution
- **Consistent response**: Everyone uses same playbook
- **Knowledge capture**: Expertise encoded in system
- **Continuous improvement**: Learn from every case

### For Management
- **Yield tracking**: Quantify impact of patterns
- **ROI measurement**: Track action effectiveness
- **Trend analysis**: See which causes are increasing
- **Resource allocation**: Focus on high-impact issues

## Examples from Knowledge Base

### High Severity: Near-Full Defects

```yaml
pattern_name: "Near-Full"
severity: "Critical"
typical_yield_impact: "80-100%"
causes:
  - cause: "Severe contamination event"
    probability: "High"
recommended_actions:
  - "Quarantine affected lot"
  - "Perform tool maintenance"
```

**Result**: Immediate escalation and containment

### Medium Severity: Edge-Ring

```yaml
pattern_name: "Edge-Ring"
severity: "Medium"
typical_yield_impact: "5-15%"
causes:
  - cause: "Edge bead removal (EBR) failure"
    probability: "High"
recommended_actions:
  - "Verify EBR process settings"
  - "Inspect wafer handling equipment"
```

**Result**: Systematic troubleshooting of edge issues

### Low Severity: Local Defects

```yaml
pattern_name: "Local"
severity: "Low"
typical_yield_impact: "2-8%"
causes:
  - cause: "Particle contamination"
    probability: "High"
recommended_actions:
  - "Clean process chamber"
  - "Check air filtration system"
```

**Result**: Routine maintenance actions

## Future Enhancements

1. **Machine Learning**: Learn cause probabilities from outcomes
2. **Bayesian Updates**: Adjust probabilities as more info comes in
3. **Multi-Pattern**: Handle wafers with multiple patterns
4. **Time Series**: Track how causes evolve over time
5. **Cost-Benefit**: Optimize actions by ROI
6. **NLP Integration**: Parse unstructured maintenance logs
7. **Image Similarity**: Find truly similar wafers, not just feature-similar

## References

- Knowledge Base System Design
- Root Cause Analysis Best Practices
- Semiconductor Manufacturing Defect Taxonomy
- Production Diagnostic Workflows

