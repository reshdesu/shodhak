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
import os
from datetime import datetime

# Add src to path (go up one level to project root, then into src)
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root / 'src'))

from pattern_discovery import WaferPatternDiscovery
from audit_log import AuditLogger, compare_knowledge_bases


# Page config
st.set_page_config(
    page_title="Shodhak - Pattern Management",
    page_icon="🔬",
    layout="wide"
)

# Paths (relative to project root)
project_root = Path(__file__).parent.parent
KNOWLEDGE_BASE_PATH = project_root / "data/knowledge/pattern_causes.yaml"
MODEL_PATH = project_root / "data/models/pattern_discovery/pattern_discovery_model.pkl"
DATA_PATH = project_root / "data/processed/preprocessed_data.pkl"

# Initialize audit logger
audit_logger = AuditLogger(str(project_root / "data/logs/audit.json"))


def load_knowledge_base():
    """Load pattern causes knowledge base"""
    if KNOWLEDGE_BASE_PATH.exists():
        with open(KNOWLEDGE_BASE_PATH, 'r') as f:
            return yaml.safe_load(f)
    return None


def save_knowledge_base(kb, username, changes_summary="Knowledge base updated"):
    """Save pattern causes knowledge base with audit logging"""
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

# Get username (you can integrate with your auth system)
# For now, use environment variable or session state
if 'username' not in st.session_state:
    st.session_state.username = os.getenv('USER', 'unknown_user')

# Username display and override
with st.sidebar:
    st.markdown("### User Info")
    username = st.text_input("Username", st.session_state.username, 
                             help="Your username for audit logging")
    st.session_state.username = username
    st.markdown("---")

# Sidebar navigation
page = st.sidebar.selectbox(
    "Navigation",
    ["View Patterns", "Edit Knowledge Base", "Add New Pattern", "Test Pattern", "Audit Log"]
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
        col1, col2 = st.columns([3, 1])
        with col1:
            save_notes = st.text_input("Change notes (optional)", 
                                      placeholder="Why are you making this change?")
        with col2:
            st.write("")  # Spacer
            st.write("")  # Spacer
            save_button = st.button("Save Changes", type="primary")
        
        if save_button:
            # Update pattern
            pattern['severity'] = severity
            pattern['typical_yield_impact'] = yield_impact
            pattern['causes'] = causes
            pattern['recommended_actions'] = recommended_actions
            
            # Save knowledge base with audit
            changes_summary = f"Updated {selected_pattern}: {save_notes}" if save_notes else f"Updated {selected_pattern}"
            save_knowledge_base(kb, st.session_state.username, changes_summary)
            
            st.success("Knowledge base updated successfully!")
            st.info(f"Change logged for user: {st.session_state.username}")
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
            
            creation_notes = st.text_area("Why are you adding this pattern?", 
                                         placeholder="Describe when you discovered this pattern...")
            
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
                
                # Log creation
                audit_logger.log_pattern_creation(
                    username=st.session_state.username,
                    pattern_name=pattern_name,
                    pattern_data=new_pattern,
                    notes=creation_notes
                )
                
                # Add to knowledge base
                kb['patterns'].append(new_pattern)
                save_knowledge_base(kb, st.session_state.username, f"Added new pattern: {pattern_name}")
                
                st.success(f"Pattern '{pattern_name}' added successfully!")
                st.info(f"Creation logged for user: {st.session_state.username}")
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


elif page == "Audit Log":
    st.header("Audit Log - Change History")
    
    st.info("Track all changes to the pattern knowledge base")
    
    # Statistics
    st.subheader("Overview")
    stats = audit_logger.get_statistics()
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Changes", stats['total_changes'])
    with col2:
        st.metric("Contributors", stats['unique_users'])
    with col3:
        st.metric("Patterns Modified", stats['patterns_modified'])
    with col4:
        if stats.get('actions'):
            most_common = max(stats['actions'].items(), key=lambda x: x[1])
            st.metric("Most Common", f"{most_common[0]}")
    
    # Changes per user
    if stats.get('changes_per_user'):
        st.subheader("Changes by User")
        user_data = stats['changes_per_user']
        st.bar_chart(user_data)
    
    st.markdown("---")
    
    # Filters
    st.subheader("Filter Changes")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        filter_user = st.selectbox("Filter by User", ["All"] + list(stats.get('changes_per_user', {}).keys()))
    
    with col2:
        filter_date = st.date_input("Filter by Date (optional)")
    
    with col3:
        limit = st.number_input("Show last N changes", min_value=10, max_value=500, value=50)
    
    # Get changes
    if filter_user != "All":
        changes = audit_logger.get_changes_by_user(filter_user)
    elif filter_date:
        date_str = filter_date.strftime("%Y-%m-%d")
        changes = audit_logger.get_changes_by_date(date_str)
    else:
        changes = audit_logger.get_recent_changes(limit)
    
    st.markdown("---")
    
    # Display changes
    st.subheader(f"Recent Changes ({len(changes)} entries)")
    
    for change in changes:
        timestamp = datetime.fromisoformat(change['timestamp'])
        formatted_time = timestamp.strftime("%Y-%m-%d %H:%M:%S")
        
        with st.expander(f"{formatted_time} - {change['username']} - {change['action']} - {change['pattern_name']}"):
            col1, col2 = st.columns([1, 3])
            
            with col1:
                st.write("**Details:**")
                st.write(f"User: {change['username']}")
                st.write(f"Action: {change['action']}")
                st.write(f"Pattern: {change['pattern_name']}")
                st.write(f"Field: {change['field']}")
            
            with col2:
                if change.get('notes'):
                    st.write(f"**Notes:** {change['notes']}")
                
                if change.get('changes_summary'):
                    st.write(f"**Summary:** {change['changes_summary']}")
                
                if change.get('old_value') and change.get('new_value'):
                    st.write("**Changes:**")
                    col_a, col_b = st.columns(2)
                    with col_a:
                        st.text_area("Before", change['old_value'], height=100, key=f"old_{change['timestamp']}")
                    with col_b:
                        st.text_area("After", change['new_value'], height=100, key=f"new_{change['timestamp']}")
    
    # Export options
    st.markdown("---")
    st.subheader("Export Audit Report")
    
    if st.button("Export to TXT"):
        output_file = f"audit_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
        
        filter_username = None if filter_user == "All" else filter_user
        filter_start_date = filter_date.strftime("%Y-%m-%d") if filter_date else None
        
        audit_logger.export_report(
            output_file,
            start_date=filter_start_date,
            username=filter_username
        )
        
        st.success(f"Report exported to {output_file}")
        
        # Offer download
        with open(output_file, 'r') as f:
            st.download_button(
                "Download Report",
                f.read(),
                file_name=output_file,
                mime="text/plain"
            )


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

