"""
Shodhak Pattern Management App - Home Page

Multi-page Streamlit app for wafer defect pattern management.
"""

import streamlit as st
from pathlib import Path

# Initialize session
from utils.auth import init_session, show_user_info
from utils.data_utils import MODEL_PATH

init_session()

# Page config
st.set_page_config(
    page_title="Shodhak - Pattern Management",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Show user info
show_user_info()

# Main content
st.title("Shodhak - Wafer Pattern Management System")

st.markdown("""
## Welcome to Shodhak

A production-ready system for discovering and managing semiconductor wafer defect patterns.

### What This System Does

- **Discovers Patterns**: Uses OPTICS clustering to find 2-5 defect patterns automatically
- **Identifies Novel Defects**: Flags unknown patterns for investigation
- **Provides Root Causes**: Suggests likely causes and remediation steps
- **Continuous Learning**: Captures new patterns as they emerge
- **Audit Trail**: Tracks all changes with user attribution

### Quick Start Guide

""")

# Check if model exists
model_exists = MODEL_PATH.exists()
perm_manager = st.session_state.perm_manager
username = st.session_state.username

if not model_exists:
    st.warning("No trained model found yet")
    
    if perm_manager.can_train_model(username):
        st.info("You're an **admin** - you can train the first model!")
        st.markdown("**Next Steps:**")
        st.write("1. Go to **Train Model** page (in sidebar)")
        st.write("2. Configure training (auto-tune recommended)")
        st.write("3. Click 'Start Training' (takes 10-15 minutes)")
        st.write("4. Model automatically captures new patterns")
    else:
        st.error("Contact an administrator to train the initial model")
        role = perm_manager.get_user_role(username)
        st.write(f"Your role ({role}) cannot train models")

else:
    st.success("Model is trained and ready!")
    
    st.markdown("**Available Actions:**")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("#### View & Analyze")
        st.write("- **View Patterns**: Browse discovered patterns")
        st.write("- **Test Pattern**: Analyze sample wafers")
        
        if perm_manager.can_view_audit(username):
            st.write("- **Audit Log**: Track all changes")
    
    with col2:
        st.markdown("#### Manage & Update")
        
        if perm_manager.can_edit_patterns(username):
            st.write("- **Edit Knowledge Base**: Update pattern causes")
        
        if perm_manager.can_add_patterns(username):
            st.write("- **Add New Pattern**: Define new defect types")
        
        if perm_manager.can_train_model(username):
            st.write("- **Train Model**: Retrain with new data")
            st.write("- **User Management**: Manage user roles")

st.markdown("---")

# System status
st.markdown("### System Status")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Model Status", "Trained" if model_exists else "Not Trained")

with col2:
    st.metric("Database", st.session_state.db.db_type.upper())

with col3:
    st.metric("Your Role", perm_manager.get_user_role(username))

st.markdown("---")

# Quick links
st.markdown("### Documentation")
st.write("- **SETUP_GUIDE.md**: Complete setup instructions")
st.write("- **docs/DATABASE.md**: Database configuration")
st.write("- **docs/ENGINEER_APP.md**: App usage guide")
st.write("- **docs/PATTERN_CAUSES.md**: Pattern cause system")

st.sidebar.markdown("---")
st.sidebar.info("""
**Shodhak v0.1.0**

Navigate using the sidebar to:
- View discovered patterns
- Edit pattern knowledge
- Train models (admin only)
- Manage users (admin only)
""")

