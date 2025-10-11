#!/usr/bin/env python3
"""
Shodhak Pattern Management App

Web-based interface for engineers to:
- View discovered wafer defect patterns
- Edit pattern-cause knowledge base
- Add new patterns as they're discovered
- Review and update existing patterns

Run with: streamlit run app.py
"""

import streamlit as st
import yaml
import pickle
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import sys

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

from pattern_discovery import WaferPatternDiscovery


# Page config
st.set_page_config(
    page_title="Shodhak - Pattern Management",
    page_icon="🔬",
    layout="wide"
)

# Paths
KNOWLEDGE_BASE_PATH = Path("data/knowledge/pattern_causes.yaml")
MODEL_PATH = Path("data/models/pattern_discovery/pattern_discovery_model.pkl")
DATA_PATH = Path("data/processed/preprocessed_data.pkl")


def load_knowledge_base():
    """Load pattern causes knowledge base"""
    if KNOWLEDGE_BASE_PATH.exists():
        with open(KNOWLEDGE_BASE_PATH, 'r') as f:
            return yaml.safe_load(f)
    return None


def save_knowledge_base(kb):
    """Save pattern causes knowledge base"""
    with open(KNOWLEDGE_BASE_PATH, 'w') as f:
        yaml.dump(kb, f, default_flow_style=False, sort_keys=False)


def load_model():
    """Load trained pattern discovery model"""
    if MODEL_PATH.exists():
        return WaferPatternDiscovery.load(str(MODEL_PATH))
    return None


def load_data(max_samples=100):
    """Load sample wafer data"""
    if DATA_PATH.exists():
        with open(DATA_PATH, 'rb') as f:
            data = pickle.load(f)
        X_train = data['X_train'][:max_samples]
        return X_train
    return None


def plot_wafer(wafer_map):
    """Plot a wafer map"""
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.imshow(wafer_map, cmap='hot', interpolation='nearest')
    ax.axis('off')
    return fig


# Main App
st.title("🔬 Shodhak - Wafer Pattern Management")
st.markdown("---")

# Sidebar navigation
page = st.sidebar.selectbox(
    "Navigation",
    ["View Patterns", "Edit Knowledge Base", "Add New Pattern", "Test Pattern"]
)


if page == "View Patterns":
    st.header("Discovered Patterns")
    
    # Load model and data
    model = load_model()
    data = load_data(max_samples=50)
    
    if model is None:
        st.error("No trained model found. Run pattern discovery first.")
        st.code("uv run shodhak.py discover --auto-tune")
    elif data is None:
        st.error("No processed data found. Run preprocessing first.")
        st.code("uv run shodhak.py preprocess")
    else:
        st.success(f"Model loaded: {model.n_clusters} patterns discovered")
        
        # Show cluster summary
        st.subheader("Pattern Summary")
        for cluster_id, profile in model.cluster_profiles.items():
            col1, col2, col3 = st.columns([1, 2, 2])
            with col1:
                st.metric("Pattern", cluster_id)
            with col2:
                st.metric("Wafers", profile['size'])
            with col3:
                st.metric("Percentage", f"{profile['percentage']:.1f}%")
        
        st.markdown("---")
        
        # Analyze sample wafers
        st.subheader("Sample Wafer Analysis")
        
        num_samples = st.slider("Number of samples to analyze", 1, 10, 3)
        
        if st.button("Analyze Random Samples"):
            indices = np.random.choice(len(data), min(num_samples, len(data)), replace=False)
            
            for idx in indices:
                wafer = data[idx]
                result = model.predict_pattern(wafer)
                
                with st.expander(f"Wafer #{idx} - Pattern {result['cluster_id']} (Confidence: {result['confidence']:.1%})"):
                    col1, col2 = st.columns([1, 2])
                    
                    with col1:
                        st.pyplot(plot_wafer(wafer))
                    
                    with col2:
                        st.write(f"**Pattern ID:** {result['cluster_id']}")
                        st.write(f"**Confidence:** {result['confidence']:.1%}")
                        st.write(f"**Is Novel:** {'YES' if result['is_novel_pattern'] else 'No'}")
                        
                        if result['root_causes']:
                            st.write("**Top Cause:**")
                            if result['root_causes'].get('causes'):
                                cause = result['root_causes']['causes'][0]
                                st.info(f"{cause['cause']} ({cause['probability']} probability)")
                            
                            st.write("**Recommended Actions:**")
                            for action in result['root_causes'].get('recommended_actions', []):
                                st.write(f"- {action}")


elif page == "Edit Knowledge Base":
    st.header("Edit Pattern Knowledge Base")
    
    kb = load_knowledge_base()
    
    if kb is None:
        st.error("Knowledge base not found!")
    else:
        st.info("Edit the knowledge base below. Changes are saved immediately.")
        
        # Select pattern to edit
        pattern_names = [p['pattern_name'] for p in kb['patterns']]
        selected_pattern = st.selectbox("Select Pattern to Edit", pattern_names)
        
        # Find the pattern
        pattern = next(p for p in kb['patterns'] if p['pattern_name'] == selected_pattern)
        
        st.markdown("---")
        
        # Edit pattern details
        st.subheader(f"Editing: {selected_pattern}")
        
        # Basic info
        col1, col2 = st.columns(2)
        with col1:
            severity = st.selectbox(
                "Severity", 
                ["Critical", "High", "Medium", "Low", "None"],
                index=["Critical", "High", "Medium", "Low", "None"].index(pattern.get('severity', 'Medium'))
            )
        
        with col2:
            yield_impact = st.text_input(
                "Typical Yield Impact", 
                pattern.get('typical_yield_impact', '')
            )
        
        # Causes
        st.subheader("Root Causes")
        
        causes = pattern.get('causes', [])
        
        for i, cause in enumerate(causes):
            with st.expander(f"Cause {i+1}: {cause['cause']}"):
                cause['cause'] = st.text_input(f"Cause Name {i}", cause['cause'], key=f"cause_name_{i}")
                cause['probability'] = st.selectbox(
                    f"Probability {i}", 
                    ["High", "Medium", "Low"],
                    index=["High", "Medium", "Low"].index(cause.get('probability', 'Medium')),
                    key=f"cause_prob_{i}"
                )
                cause['description'] = st.text_area(
                    f"Description {i}", 
                    cause.get('description', ''),
                    key=f"cause_desc_{i}"
                )
                
                # Indicators
                indicators_text = '\n'.join(cause.get('indicators', []))
                new_indicators = st.text_area(
                    f"Indicators {i} (one per line)",
                    indicators_text,
                    key=f"cause_ind_{i}"
                )
                cause['indicators'] = [ind.strip() for ind in new_indicators.split('\n') if ind.strip()]
        
        # Add new cause
        if st.button("Add New Cause"):
            causes.append({
                'cause': 'New Cause',
                'probability': 'Medium',
                'description': 'Description here',
                'indicators': []
            })
        
        # Recommended actions
        st.subheader("Recommended Actions")
        actions_text = '\n'.join(pattern.get('recommended_actions', []))
        new_actions = st.text_area(
            "Actions (one per line)",
            actions_text,
            height=150
        )
        recommended_actions = [action.strip() for action in new_actions.split('\n') if action.strip()]
        
        # Save button
        if st.button("Save Changes", type="primary"):
            # Update pattern
            pattern['severity'] = severity
            pattern['typical_yield_impact'] = yield_impact
            pattern['causes'] = causes
            pattern['recommended_actions'] = recommended_actions
            
            # Save knowledge base
            save_knowledge_base(kb)
            st.success("Knowledge base updated successfully!")
            st.balloons()


elif page == "Add New Pattern":
    st.header("Add New Pattern to Knowledge Base")
    
    kb = load_knowledge_base()
    
    if kb is None:
        st.error("Knowledge base not found!")
    else:
        st.info("Define a new pattern and its causes")
        
        # New pattern form
        with st.form("new_pattern"):
            pattern_name = st.text_input("Pattern Name", "New-Pattern")
            aliases = st.text_input("Aliases (comma-separated)", "new, pattern")
            severity = st.selectbox("Severity", ["Critical", "High", "Medium", "Low", "None"])
            yield_impact = st.text_input("Typical Yield Impact", "5-10%")
            
            st.subheader("First Root Cause")
            cause_name = st.text_input("Cause Name", "Your root cause here")
            cause_prob = st.selectbox("Probability", ["High", "Medium", "Low"])
            cause_desc = st.text_area("Description", "Why this happens...")
            cause_indicators = st.text_area("Indicators (one per line)", "Observable sign 1\nObservable sign 2")
            
            st.subheader("Recommended Actions")
            actions = st.text_area("Actions (one per line)", "Action 1\nAction 2\nAction 3")
            
            submitted = st.form_submit_button("Add Pattern", type="primary")
            
            if submitted:
                # Create new pattern
                new_pattern = {
                    'pattern_name': pattern_name,
                    'aliases': [a.strip() for a in aliases.split(',')],
                    'characteristics': {},
                    'causes': [{
                        'cause': cause_name,
                        'probability': cause_prob,
                        'description': cause_desc,
                        'indicators': [ind.strip() for ind in cause_indicators.split('\n') if ind.strip()]
                    }],
                    'recommended_actions': [act.strip() for act in actions.split('\n') if act.strip()],
                    'severity': severity,
                    'typical_yield_impact': yield_impact
                }
                
                # Add to knowledge base
                kb['patterns'].append(new_pattern)
                save_knowledge_base(kb)
                
                st.success(f"Pattern '{pattern_name}' added successfully!")
                st.balloons()


elif page == "Test Pattern":
    st.header("Test Pattern Diagnosis")
    
    model = load_model()
    data = load_data(max_samples=20)
    
    if model and data:
        st.info("Test the pattern diagnosis system on sample wafers")
        
        wafer_idx = st.slider("Select wafer index", 0, len(data)-1, 0)
        
        if st.button("Analyze Wafer"):
            wafer = data[wafer_idx]
            result = model.predict_pattern(wafer)
            
            col1, col2 = st.columns([1, 2])
            
            with col1:
                st.subheader("Wafer Map")
                st.pyplot(plot_wafer(wafer))
            
            with col2:
                st.subheader("Diagnosis Report")
                
                st.write(f"**Pattern:** {result['cluster_name']}")
                st.write(f"**Pattern ID:** {result['cluster_id']}")
                st.write(f"**Confidence:** {result['confidence']:.1%}")
                st.write(f"**Is Novel:** {'YES - REQUIRES INVESTIGATION' if result['is_novel_pattern'] else 'No'}")
                
                if result['root_causes']:
                    st.markdown("---")
                    causes = result['root_causes']
                    
                    st.write(f"**Pattern Type:** {causes.get('pattern_name', 'Unknown')}")
                    st.write(f"**Severity:** {causes.get('severity', 'Unknown')}")
                    st.write(f"**Yield Impact:** {causes.get('typical_yield_impact', 'Unknown')}")
                    
                    if causes.get('confidence_note'):
                        st.info(causes['confidence_note'])
                    
                    st.markdown("---")
                    st.subheader("Possible Root Causes")
                    
                    for i, cause in enumerate(causes.get('causes', []), 1):
                        with st.expander(f"{i}. {cause['cause']} - {cause['probability']} Probability"):
                            st.write(f"**Description:** {cause['description']}")
                            st.write("**Indicators:**")
                            for ind in cause.get('indicators', []):
                                st.write(f"- {ind}")
                    
                    st.markdown("---")
                    st.subheader("Recommended Actions")
                    for i, action in enumerate(causes.get('recommended_actions', []), 1):
                        st.write(f"{i}. {action}")
                
                # Similar wafers
                st.markdown("---")
                st.subheader("Similar Historical Wafers")
                for i, (idx, score) in enumerate(zip(result['similar_wafers'][:3], result['similarity_scores'][:3]), 1):
                    st.write(f"{i}. Wafer #{idx} (Similarity: {score:.1%})")
    else:
        st.error("Model or data not available")


# Footer
st.sidebar.markdown("---")
st.sidebar.markdown("### About")
st.sidebar.info("""
**Shodhak Pattern Management**

This app allows engineers to:
- Review discovered patterns
- Update the knowledge base
- Add new pattern definitions
- Test diagnosis system

Knowledge base: `data/knowledge/pattern_causes.yaml`
""")

