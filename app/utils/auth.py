"""Authentication and session management"""

import streamlit as st
import os
from pathlib import Path
import sys

# Add src to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root / 'src'))

from permissions import PermissionManager
from database import get_db


def init_session():
    """Initialize session state"""
    if 'username' not in st.session_state:
        st.session_state.username = os.getenv('USER', 'unknown_user')
    
    if 'db' not in st.session_state:
        st.session_state.db = get_db()
    
    if 'perm_manager' not in st.session_state:
        st.session_state.perm_manager = PermissionManager(
            db=st.session_state.db,
            config_path=str(Path(__file__).parent.parent / "config.yaml")
        )


def show_user_info():
    """Display user info in sidebar"""
    perm_manager = st.session_state.perm_manager
    
    st.sidebar.markdown("### User Info")
    username = st.sidebar.text_input(
        "Username", 
        st.session_state.username,
        help="Your username for audit logging"
    )
    st.session_state.username = username
    
    # Show role and permissions
    role = perm_manager.get_user_role(username)
    st.sidebar.write(f"**Role:** {role}")
    
    permissions = perm_manager.get_user_permissions(username)
    with st.sidebar.expander("Permissions"):
        for perm in permissions:
            st.write(f"- {perm.replace('_', ' ').title()}")
    
    st.sidebar.markdown("---")


def require_permission(permission: str) -> bool:
    """
    Check if current user has permission, stop page if not
    
    Returns True if has permission, False otherwise (and shows error)
    """
    perm_manager = st.session_state.perm_manager
    username = st.session_state.username
    
    if not perm_manager.has_permission(username, permission):
        st.error(f"You do not have permission: {permission.replace('_', ' ')}")
        st.info(f"Your role: {perm_manager.get_user_role(username)}")
        st.stop()
        return False
    
    return True

