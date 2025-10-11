#!/usr/bin/env python3
"""
Demo: Pattern Cause Diagnosis

Shows how the system provides root cause information for detected patterns.
"""

import pickle
import sys
from pathlib import Path
import json

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from pattern_discovery import WaferPatternDiscovery
import numpy as np


def print_cause_report(result: dict, wafer_idx: int):
    """Pretty print cause diagnosis for a wafer"""
    print("="*80)
    print(f"WAFER #{wafer_idx} - DIAGNOSIS REPORT")
    print("="*80)
    print()
    
    print(f"Pattern Match: {result['cluster_name']}")
    print(f"Confidence: {result['confidence']:.2%}")
    print(f"Is Novel Pattern: {'YES - REQUIRES INVESTIGATION' if result['is_novel_pattern'] else 'No'}")
    print()
    
    causes = result.get('root_causes')
    
    if causes:
        print("-"*80)
        print("ROOT CAUSE ANALYSIS")
        print("-"*80)
        print()
        
        # Pattern name and confidence note
        if 'pattern_name' in causes:
            print(f"Pattern Type: {causes['pattern_name']}")
        
        if 'confidence_note' in causes:
            print(f"Confidence: {causes['confidence_note']}")
        print()
        
        # Severity and yield impact
        if 'severity' in causes:
            severity = causes['severity']
            severity_color = "CRITICAL" if severity == "Critical" else severity
            print(f"Severity: {severity_color}")
        
        if 'typical_yield_impact' in causes:
            print(f"Typical Yield Impact: {causes['typical_yield_impact']}")
        print()
        
        # Possible causes
        if 'causes' in causes and causes['causes']:
            print("POSSIBLE ROOT CAUSES:")
            print()
            
            for i, cause in enumerate(causes['causes'], 1):
                print(f"{i}. {cause['cause']} (Probability: {cause['probability']})")
                print(f"   Description: {cause['description']}")
                
                if 'indicators' in cause:
                    print(f"   Key Indicators:")
                    for indicator in cause['indicators']:
                        print(f"     - {indicator}")
                print()
        
        # Recommended actions
        if 'recommended_actions' in causes:
            print("RECOMMENDED ACTIONS:")
            for i, action in enumerate(causes['recommended_actions'], 1):
                print(f"  {i}. {action}")
            print()
        
        # Investigation priority for novel patterns
        if 'investigation_priority' in causes:
            print(f"Investigation Priority: {causes['investigation_priority']}")
            print()
    
    else:
        print("No cause information available for this pattern.")
        print()
    
    # Similar historical wafers
    if result['similar_wafers']:
        print("-"*80)
        print(f"SIMILAR HISTORICAL WAFERS (for reference):")
        print()
        for i, (idx, score) in enumerate(zip(result['similar_wafers'][:3], 
                                              result['similarity_scores'][:3]), 1):
            print(f"  {i}. Wafer #{idx} (Similarity: {score:.2%})")
        print()


def main():
    print()
    print("="*80)
    print("PATTERN CAUSE DIAGNOSIS DEMO")
    print("="*80)
    print()
    print("This demo shows how the system provides root cause information")
    print("for detected defect patterns, helping engineers quickly diagnose issues.")
    print()
    
    # Load data
    data_file = Path(__file__).parent.parent / 'data/processed/preprocessed_data.pkl'
    model_file = Path(__file__).parent.parent / 'data/models/pattern_discovery/pattern_discovery_model.pkl'
    
    if not data_file.exists():
        print("Error: Preprocessed data not found.")
        print("Run: uv run shodhak.py preprocess")
        return
    
    # Try to load existing model, or create new one
    if model_file.exists():
        print(f"Loading existing model from {model_file}...")
        model = WaferPatternDiscovery.load(str(model_file))
        print()
    else:
        print("No existing model found. Run discovery first:")
        print("  uv run shodhak.py discover --auto-tune")
        print()
        print("For this demo, we'll create a quick model...")
        print()
        
        from pattern_discovery import discover_patterns
        
        with open(data_file, 'rb') as f:
            data = pickle.load(f)
        
        # Use subset for quick demo
        X_subset = data['X_train'][:500]
        model, _ = discover_patterns(X_subset, min_samples=20, xi=0.05, visualize=False)
        print()
    
    # Load test data
    with open(data_file, 'rb') as f:
        data = pickle.load(f)
    
    X_test = data.get('X_test', data['X_train'])
    
    # Analyze a few wafers
    print("Analyzing sample wafers...")
    print()
    
    # Select diverse samples
    sample_indices = np.random.choice(len(X_test), min(5, len(X_test)), replace=False)
    
    for i, idx in enumerate(sample_indices):
        wafer = X_test[idx]
        result = model.predict_pattern(wafer)
        print_cause_report(result, int(idx))
        
        if i < len(sample_indices) - 1:
            input("Press Enter to see next wafer...")
            print()
    
    print("="*80)
    print("DEMO COMPLETE")
    print("="*80)
    print()
    print("KEY FEATURES:")
    print("  - Automatic root cause suggestions based on pattern type")
    print("  - Probability ranking of likely causes")
    print("  - Actionable recommendations for engineers")
    print("  - Severity and yield impact estimates")
    print("  - Similar wafer references for comparison")
    print()
    print("To customize causes, edit: data/knowledge/pattern_causes.yaml")
    print()


if __name__ == "__main__":
    main()

