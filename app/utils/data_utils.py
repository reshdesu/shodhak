"""Data loading utilities for Streamlit app"""

import pickle
import streamlit as st
from pathlib import Path
import sys

# Add src to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root / 'src'))

from pattern_discovery import WaferPatternDiscovery


# Paths
PROJECT_ROOT = Path(__file__).parent.parent.parent
KNOWLEDGE_BASE_PATH = PROJECT_ROOT / "data/knowledge/pattern_causes.yaml"
MODEL_PATH = PROJECT_ROOT / "data/models/pattern_discovery/pattern_discovery_model.pkl"
DATA_PATH = PROJECT_ROOT / "data/processed/preprocessed_data.pkl"


@st.cache_data
def load_knowledge_base():
    """Load pattern causes knowledge base"""
    import yaml
    if KNOWLEDGE_BASE_PATH.exists():
        with open(KNOWLEDGE_BASE_PATH, 'r') as f:
            return yaml.safe_load(f)
    return None


@st.cache_resource
def load_model():
    """Load trained pattern discovery model"""
    if MODEL_PATH.exists():
        return WaferPatternDiscovery.load(str(MODEL_PATH))
    return None


@st.cache_data
def load_data(max_samples=100):
    """Load sample wafer data"""
    if DATA_PATH.exists():
        with open(DATA_PATH, 'rb') as f:
            data = pickle.load(f)
        X_train = data['X_train'][:max_samples]
        return X_train
    return None


def save_knowledge_base(kb, username, changes_summary="Knowledge base updated"):
    """Save pattern causes knowledge base with audit logging"""
    import yaml
    from audit_log import AuditLogger, compare_knowledge_bases
    
    audit_logger = AuditLogger(str(PROJECT_ROOT / "data/logs/audit.json"))
    
    # Load old version for comparison
    old_kb = load_knowledge_base()
    
    # Save new version
    with open(KNOWLEDGE_BASE_PATH, 'w') as f:
        yaml.dump(kb, f, default_flow_style=False, sort_keys=False)
    
    # Log changes
    if old_kb:
        changes = compare_knowledge_bases(old_kb, kb)
        affected_patterns = list(set(c['pattern'] for c in changes))
        
        audit_logger.log_knowledge_base_update(
            username=username,
            changes_summary=changes_summary,
            affected_patterns=affected_patterns,
            notes=f"{len(changes)} changes made"
        )
    
    # Clear cache to reload
    load_knowledge_base.clear()
    load_model.clear()


def clear_all_caches():
    """Clear all Streamlit caches"""
    load_knowledge_base.clear()
    load_model.clear()
    load_data.clear()

