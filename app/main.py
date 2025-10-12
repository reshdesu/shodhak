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

from pattern_discovery import WaferPatternDiscovery, discover_patterns
from audit_log import AuditLogger, compare_knowledge_bases
from permissions import PermissionManager
from visualize import plot_wafer_map
from pattern_capture import auto_capture_new_patterns, get_pending_review_patterns


# Page config
st.set_page_config(
    page_title="Shodhak - Pattern Management",
    page_icon="🔬",
    layout="wide"
)

# Custom CSS to remove all gaps between images
st.markdown("""
<style>
    /* Remove ALL column gaps */
    [data-testid="column"] {
        padding: 0px !important;
        margin: 0px !important;
        gap: 0px !important;
    }
    
    /* Remove all space around images */
    .stImage {
        margin: 0px !important;
        padding: 0px !important;
        line-height: 0 !important;
    }
    
    /* Remove gaps in image containers */
    div[data-testid="stImage"] {
        margin: 0px !important;
        padding: 0px !important;
        line-height: 0 !important;
    }
    
    /* Remove gaps in image elements */
    img {
        display: block !important;
        margin: 0px !important;
        padding: 0px !important;
    }
    
    /* Ultra compact layout - zero gaps */
    div[data-testid="stVerticalBlock"] > div {
        gap: 0rem !important;
        margin: 0px !important;
        padding: 0px !important;
    }
    
    /* Remove spacing between rows */
    div[data-testid="stHorizontalBlock"] {
        gap: 0px !important;
        margin: 0px !important;
    }
    
    /* Compact row layout */
    .row-widget {
        margin: 0px !important;
        gap: 0px !important;
    }
    
    /* Sticky tabs - float at top when scrolling */
    div[data-baseweb="tab-list"] {
        position: sticky !important;
        top: 0 !important;
        z-index: 999 !important;
        background-color: white !important;
        padding: 10px 0 !important;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1) !important;
    }
</style>
""", unsafe_allow_html=True)

# Paths (relative to project root)
project_root = Path(__file__).parent.parent
KNOWLEDGE_BASE_PATH = project_root / "data/knowledge/pattern_causes.yaml"
MODEL_PATH = project_root / "data/models/pattern_discovery/pattern_discovery_model.pkl"
DATA_PATH = project_root / "data/processed/preprocessed_data.pkl"

# Initialize database
from database import get_db

# Get database instance (reads from app/database_config.yaml)
db = get_db()

# Initialize systems
audit_logger = AuditLogger(str(project_root / "data/logs/audit.json"))
perm_manager = PermissionManager(db=db, config_path=str(Path(__file__).parent / "config.yaml"))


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


@st.cache_data(ttl=3600, show_spinner="Mapping patterns...")  # Cache for 1 hour
def map_clusters_to_labels(_model, model_path_str, _cache_version=2):
    """Map OPTICS clusters to labeled pattern names (cached)"""
    from features import extract_spatial_features
    from data_loader import get_class_mapping
    
    # Load data inside cached function
    with open(DATA_PATH, 'rb') as f:
        full_data = pickle.load(f)
    
    X_data = full_data.get('X_train', full_data.get('X_test'))
    y_data = full_data.get('y_train', full_data.get('y_test'))
    
    # Use saved cluster labels from training (instant!)
    if hasattr(_model, 'cluster_labels') and _model.cluster_labels is not None:
        cluster_assignments = _model.cluster_labels
    else:
        # Fallback: re-cluster (slow, only for old models)
        st.warning("Old model format - retrain model for faster performance")
        from sklearn.cluster import OPTICS
        cluster_assignments = OPTICS(min_samples=_model.min_samples, xi=_model.xi).fit_predict(_model.stored_features)
    
    # Map clusters to labels
    class_mapping = get_class_mapping()
    reverse_mapping = {v: k for k, v in class_mapping.items()}
    
    cluster_info = {}
    for cluster_id in range(_model.n_clusters):
        mask = cluster_assignments == cluster_id
        if np.any(mask):
            cluster_labels = y_data[mask]
            unique, counts = np.unique(cluster_labels, return_counts=True)
            most_common_label = unique[np.argmax(counts)]
            pattern_name = reverse_mapping.get(most_common_label, f"Unknown-{most_common_label}")
            confidence = np.max(counts) / len(cluster_labels) * 100
            
            cluster_info[cluster_id] = {
                'name': pattern_name,
                'label_id': int(most_common_label),
                'confidence': confidence,
                'matched_wafers': int(np.max(counts)),
                'total_wafers': int(len(cluster_labels)),
                'is_known': pattern_name != "none" and confidence > 60
            }
    
    return cluster_info


def load_data(max_samples=100):
    """Load sample wafer data"""
    if DATA_PATH.exists():
        with open(DATA_PATH, 'rb') as f:
            data = pickle.load(f)
        X_train = data['X_train'][:max_samples]
        return X_train
    return None


def wafer_to_rgb(wafer_map):
    """Convert wafer map to RGB image using hot colormap"""
    # Normalize to 0-1
    wm_norm = (wafer_map - wafer_map.min()) / (wafer_map.max() - wafer_map.min() + 1e-8)
    
    # Apply hot colormap
    import matplotlib.cm as cm
    colored = cm.hot(wm_norm)
    
    # Convert to RGB (drop alpha channel)
    rgb = (colored[:, :, :3] * 255).astype('uint8')
    
    return rgb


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
    
    # Show user role and permissions
    role = perm_manager.get_user_role(username)
    st.write(f"**Role:** {role}")
    
    permissions = perm_manager.get_user_permissions(username)
    with st.expander("Permissions"):
        for perm in permissions:
            st.write(f"- {perm.replace('_', ' ').title()}")
    
    st.markdown("---")

# Build tab list based on permissions
tab_list = []

# Check if model exists
model_exists = MODEL_PATH.exists()

# Core tabs (always visible)
tab_list.append("View Patterns")
tab_list.append("Test Pattern")

# Management tabs (based on permissions)
if perm_manager.can_edit_patterns(username):
    tab_list.append("Edit Knowledge Base")

if perm_manager.can_add_patterns(username):
    tab_list.append("Add New Pattern")

# Admin tabs
if perm_manager.can_train_model(username):
    tab_list.append("Train Model")
    tab_list.append("User Management")

if perm_manager.can_view_audit(username):
    tab_list.append("Audit Log")

# Create tabs
tabs = st.tabs(tab_list)

# Map tabs to content
tab_pages = {name: idx for idx, name in enumerate(tab_list)}


if "View Patterns" in tab_pages:
    with tabs[tab_pages["View Patterns"]]:
        st.header("Discovered Patterns")
        
        # Load model and data
        model = load_model()
        data = load_data(max_samples=50)
        
        if model is None:
            st.warning("No trained model found yet")
            st.info("A model needs to be trained before you can view discovered patterns.")
            
            # Check if user can train
            if perm_manager.can_train_model(st.session_state.username):
                st.success("You have permission to train models!")
                st.markdown("### Train Your First Model")
                st.write("1. Go to the 'Train Model' page in the navigation")
                st.write("2. Configure training settings (auto-tune recommended)")
                st.write("3. Click 'Start Training' (takes 10-15 minutes)")
                
                # Note about training
                st.write("")
                st.write("👉 Click the **'Train Model'** tab above to get started")
            else:
                st.error(f"You don't have permission to train models (Role: {perm_manager.get_user_role(st.session_state.username)})")
                st.info("Please contact an administrator to:")
                st.write("1. Train the initial model, OR")
                st.write("2. Grant you training permissions")
                
                # Show CLI alternative
                st.markdown("### Alternative: CLI Training")
                st.code("uv run shodhak.py discover --auto-tune", language="bash")
                st.caption("An administrator can run this command to train the model")
            
            st.stop()
        elif data is None:
            st.error("No processed data found. Run preprocessing first.")
            st.code("uv run shodhak.py preprocess")
        else:
            st.success(f"Model loaded: {model.n_clusters} patterns discovered")
            
            # Map clusters to labeled patterns (cached)
            cluster_mapping = map_clusters_to_labels(model, str(MODEL_PATH), _cache_version=2)
            
            # Show cluster summary with names
            st.subheader("Discovered Patterns")
            
            # Separate known and unknown patterns
            known_patterns = {k: v for k, v in cluster_mapping.items() if v['is_known']}
            unknown_patterns = {k: v for k, v in cluster_mapping.items() if not v['is_known']}
            
            if known_patterns:
                st.markdown("### Known Patterns (Matched with Labeled Data)")
                
                # Load data for showing samples
                full_data = pickle.load(open(DATA_PATH, 'rb'))
                X_train = full_data.get('X_train')
                
                # Get cluster assignments from model
                if hasattr(model, 'cluster_labels') and model.cluster_labels is not None:
                    cluster_labels = model.cluster_labels
                else:
                    cluster_labels = None
                
                for cluster_id, info in sorted(known_patterns.items()):
                    profile = model.cluster_profiles[cluster_id]
                    with st.expander(f"Cluster {cluster_id}: {info['name']} - {profile['size']} wafers", expanded=True):
                        col1, col2, col3, col4 = st.columns(4)
                        with col1:
                            st.metric("Pattern Name", info['name'])
                        with col2:
                            st.metric("Total Wafers", profile['size'])
                        with col3:
                            st.metric("Match Confidence", f"{info['confidence']:.1f}%")
                        with col4:
                            st.metric("Dataset %", f"{profile['percentage']:.1f}%")
                        
                        st.caption(f"Matched {info['matched_wafers']}/{info['total_wafers']} wafers to label '{info['name']}'")
                        
                        # Show 5 sample wafers
                        if cluster_labels is not None and X_train is not None:
                            cluster_indices = np.where(cluster_labels == cluster_id)[0]
                            if len(cluster_indices) >= 5:
                                sample_idx = np.random.choice(cluster_indices, 5, replace=False)
                                
                                import base64
                                from io import BytesIO
                                from PIL import Image
                                
                                html_imgs = []
                                for idx in sample_idx:
                                    rgb = wafer_to_rgb(X_train[idx])
                                    pil = Image.fromarray(rgb)
                                    buf = BytesIO()
                                    pil.save(buf, format="PNG")
                                    img_b64 = base64.b64encode(buf.getvalue()).decode()
                                    html_imgs.append(f'<img src="data:image/png;base64,{img_b64}" style="width:100%;height:100%;object-fit:fill;margin:0;padding:0;display:block;">')
                                
                                grid = f'<div style="display:grid;grid-template-columns:repeat(5, 1fr);gap:0px;line-height:0;margin:8px 0;padding:0;width:100%;max-width:400px;">{"".join(html_imgs)}</div>'
                                st.markdown(grid, unsafe_allow_html=True)
            
            if unknown_patterns:
                st.markdown("### Unknown/Noise Patterns (Need Classification)")
                
                # Load data if not already loaded
                if 'X_train' not in locals():
                    full_data = pickle.load(open(DATA_PATH, 'rb'))
                    X_train = full_data.get('X_train')
                    if hasattr(model, 'cluster_labels') and model.cluster_labels is not None:
                        cluster_labels = model.cluster_labels
                    else:
                        cluster_labels = None
                
                for cluster_id, info in sorted(unknown_patterns.items()):
                    profile = model.cluster_profiles[cluster_id]
                    with st.expander(f"Cluster {cluster_id}: {info['name']} - {profile['size']} wafers"):
                        col1, col2, col3, col4 = st.columns(4)
                        with col1:
                            st.metric("Pattern Name", info['name'])
                        with col2:
                            st.metric("Total Wafers", profile['size'])
                        with col3:
                            st.metric("Match Confidence", f"{info['confidence']:.1f}%")
                        with col4:
                            st.metric("Dataset %", f"{profile['percentage']:.1f}%")
                        
                        if info['name'] == 'none':
                            st.info("This cluster mostly contains 'none' (good wafers) - likely noise or edge cases")
                        else:
                            st.warning("Low confidence match - engineers should review and classify")
                        
                        # Show 5 sample wafers
                        if cluster_labels is not None and X_train is not None:
                            cluster_indices = np.where(cluster_labels == cluster_id)[0]
                            if len(cluster_indices) >= 5:
                                sample_idx = np.random.choice(cluster_indices, 5, replace=False)
                                
                                import base64
                                from io import BytesIO
                                from PIL import Image
                                
                                html_imgs = []
                                for idx in sample_idx:
                                    rgb = wafer_to_rgb(X_train[idx])
                                    pil = Image.fromarray(rgb)
                                    buf = BytesIO()
                                    pil.save(buf, format="PNG")
                                    img_b64 = base64.b64encode(buf.getvalue()).decode()
                                    html_imgs.append(f'<img src="data:image/png;base64,{img_b64}" style="width:100%;height:100%;object-fit:fill;margin:0;padding:0;display:block;">')
                                
                                grid = f'<div style="display:grid;grid-template-columns:repeat(5, 1fr);gap:0px;line-height:0;margin:8px 0;padding:0;width:100%;max-width:400px;">{"".join(html_imgs)}</div>'
                                st.markdown(grid, unsafe_allow_html=True)
            
            st.markdown("---")
            
            # Analyze sample wafers
            st.subheader("Sample Wafer Analysis")
            
            col_input, col_spacer = st.columns([0.3, 3.7])
            with col_input:
                num_samples = st.number_input("Samples", min_value=1, max_value=10, value=3, step=1)
            
            if st.button("Analyze Random Samples"):
                # Get cluster mapping for pattern names
                cluster_mapping = map_clusters_to_labels(model, str(MODEL_PATH), _cache_version=2)
                
                indices = np.random.choice(len(data), min(num_samples, len(data)), replace=False)
                
                for idx in indices:
                    wafer = data[idx]
                    result = model.predict_pattern(wafer)
                    
                    # Get pattern name from mapping
                    cluster_id = result['cluster_id']
                    pattern_name = cluster_mapping.get(cluster_id, {}).get('name', f'Pattern-{cluster_id}')
                    
                    with st.expander(f"Wafer #{idx} - {pattern_name} (Confidence: {result['confidence']:.1%})"):
                        col1, col2 = st.columns([1, 2])
                        
                        with col1:
                            fig = plot_wafer_map(wafer)
                            st.pyplot(fig)
                        
                        with col2:
                            st.write(f"**Pattern:** {pattern_name} (Cluster {cluster_id})")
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


if "Edit Knowledge Base" in tab_pages:
    with tabs[tab_pages["Edit Knowledge Base"]]:
        st.header("Edit Pattern Knowledge Base")
        
        # Check permissions
        if not perm_manager.can_edit_patterns(st.session_state.username):
            st.error("You do not have permission to edit patterns")
            st.info(f"Your role: {perm_manager.get_user_role(st.session_state.username)}")
            st.stop()
        
        # Check for patterns needing review
        pending_patterns = get_pending_review_patterns(db)
        if pending_patterns:
            st.warning(f"ALERT: {len(pending_patterns)} new pattern(s) need review!")
            with st.expander("Click to see patterns needing review"):
                for pp in pending_patterns:
                    st.write(f"- **{pp['pattern_name']}** ({pp.get('characteristics', {}).get('cluster_size', 'Unknown')} wafers) - Auto-discovered, needs naming and cause identification")
        
        kb = load_knowledge_base()
        
        if kb is None:
            st.error("Knowledge base not found!")
        else:
            st.info("Edit the knowledge base below. Changes are saved immediately.")
            
            # Separate patterns into reviewed and pending
            reviewed_patterns = [p['pattern_name'] for p in kb['patterns'] 
                                if not p['pattern_name'].startswith('Unknown-Pattern-')]
            pending_pattern_names = [p['pattern_name'] for p in kb['patterns'] 
                                    if p['pattern_name'].startswith('Unknown-Pattern-')]
            
            # Show pending patterns first if any
            if pending_pattern_names:
                st.markdown("### NEW: Patterns Needing Review")
                for pname in pending_pattern_names:
                    if st.button(f"Review: {pname}", key=f"review_{pname}"):
                        st.session_state.selected_pattern = pname
                        st.rerun()
            
            # Get pattern counts from data
            pattern_counts = {}
            if DATA_PATH.exists():
                with open(DATA_PATH, 'rb') as f:
                    full_data = pickle.load(f)
                X_data = full_data.get('X_train', full_data.get('X_test'))
                y_data = full_data.get('y_train', full_data.get('y_test'))
                
                if X_data is not None and y_data is not None:
                    from data_loader import get_class_mapping
                    class_mapping = get_class_mapping()
                    
                    # Count wafers for each pattern
                    for pattern_name in (pending_pattern_names + reviewed_patterns):
                        for label_name, label_id in class_mapping.items():
                            if label_name.lower() == pattern_name.lower() or \
                               pattern_name.lower() in label_name.lower() or \
                               label_name.lower() in pattern_name.lower():
                                count = np.sum(y_data == label_id)
                                pattern_counts[pattern_name] = count
                                break
            
            # Pattern selector with counts
            all_pattern_names = pending_pattern_names + reviewed_patterns
            pattern_names_with_counts = [
                f"{name} ({pattern_counts.get(name, 0)})" if name in pattern_counts 
                else name 
                for name in all_pattern_names
            ]
            
            # Initialize selected pattern if not set
            if 'selected_pattern' not in st.session_state or st.session_state.selected_pattern not in all_pattern_names:
                st.session_state.selected_pattern = all_pattern_names[0] if all_pattern_names else None
            
            default_idx = 0
            if st.session_state.selected_pattern and st.session_state.selected_pattern in all_pattern_names:
                default_idx = all_pattern_names.index(st.session_state.selected_pattern)
            
            selected_display = st.selectbox(
                "Select Pattern to Edit", 
                pattern_names_with_counts, 
                index=default_idx,
                key="pattern_selector"
            )
            
            # Extract actual pattern name from display name
            selected_pattern = all_pattern_names[pattern_names_with_counts.index(selected_display)]
            
            # Update session state when dropdown changes
            if selected_pattern != st.session_state.selected_pattern:
                st.session_state.selected_pattern = selected_pattern
                st.rerun()
            
            # Highlight if this is a new pattern
            is_new_pattern = selected_pattern.startswith('Unknown-Pattern-')
            if is_new_pattern:
                st.warning("REVIEW REQUIRED: This is an auto-discovered pattern. Please review and update:")
                st.write("1. Give it a proper name (edit below)")
                st.write("2. Identify the root cause")
                st.write("3. Update severity and yield impact")
                st.write("4. Add appropriate actions")
            
            # Find the pattern
            pattern = next(p for p in kb['patterns'] if p['pattern_name'] == selected_pattern)
        
            st.markdown("---")
            
            # Show sample wafers for this pattern
            st.subheader(f"Pattern Samples: {selected_pattern}")
            
            # Controls for sample display
            col_a, col_b, col_c, col_d = st.columns([0.5, 0.5, 0.6, 3.4])
            with col_a:
                num_samples = st.number_input(
                    "Samples", 
                    min_value=1, 
                    max_value=100, 
                    value=20, 
                    step=1,
                    key=f"num_samples_{selected_pattern}"
                )
            with col_b:
                st.write("")  # Spacer
                st.write("")  # Spacer
                if st.button("Refresh", key=f"refresh_{selected_pattern}"):
                    # Force new random selection
                    st.session_state[f"sample_seed_{selected_pattern}"] = np.random.randint(0, 10000)
            with col_c:
                size_options = {
                    "Tiny": 32,
                    "Small": 24,
                    "Medium": 16,
                    "Large": 12,
                    "XLarge": 8,
                    "Huge": 4
                }
                size_choice = st.selectbox(
                    "Size",
                    options=list(size_options.keys()),
                    index=2,  # Default to Medium
                    key=f"size_{selected_pattern}"
                )
                cols_per_row = size_options[size_choice]
            with col_d:
                pass  # Empty column for spacing
            
            # Try to load samples from labeled data first
            if DATA_PATH.exists():
                with open(DATA_PATH, 'rb') as f:
                    full_data = pickle.load(f)
                
                X_data = full_data.get('X_train', full_data.get('X_test'))
                y_data = full_data.get('y_train', full_data.get('y_test'))
                
                if X_data is not None and y_data is not None:
                    # Map pattern name to label
                    # Common WM-811K labels: Center, Donut, Edge-Ring, Edge-Loc, Loc, Random, Near-full, none
                    from data_loader import get_class_mapping
                    class_mapping = get_class_mapping()
                    
                    # Find label ID for this pattern
                    pattern_label = None
                    for label_name, label_id in class_mapping.items():
                        if label_name.lower() == selected_pattern.lower() or \
                           selected_pattern.lower() in label_name.lower() or \
                           label_name.lower() in selected_pattern.lower():
                            pattern_label = label_id
                            break
                    
                    if pattern_label is not None:
                        # Find samples with this label
                        pattern_indices = np.where(y_data == pattern_label)[0]
                        
                        if len(pattern_indices) > 0:
                            # Use seed for reproducible random selection (unless refresh clicked)
                            seed_key = f"sample_seed_{selected_pattern}"
                            if seed_key not in st.session_state:
                                st.session_state[seed_key] = 42
                            
                            np.random.seed(st.session_state[seed_key])
                            
                            # Show N random samples (with seed based on num_samples for variety)
                            num_to_show = min(num_samples, len(pattern_indices))
                            # Use seed + num_samples to get different samples when count changes
                            np.random.seed(st.session_state[seed_key] + num_samples)
                            sample_indices = np.random.choice(pattern_indices, 
                                                             num_to_show, 
                                                             replace=False)
                            
                            # Display in grid using custom HTML for zero gaps
                            import base64
                            from io import BytesIO
                            from PIL import Image
                            
                            # Create HTML grid
                            html_images = []
                            for sample_idx in range(num_to_show):
                                rgb_image = wafer_to_rgb(X_data[sample_indices[sample_idx]])
                                
                                # Convert to base64
                                pil_img = Image.fromarray(rgb_image)
                                buffered = BytesIO()
                                pil_img.save(buffered, format="PNG")
                                img_str = base64.b64encode(buffered.getvalue()).decode()
                                
                                html_images.append(f'<img src="data:image/png;base64,{img_str}" style="width:100%;height:100%;object-fit:fill;margin:0;padding:0;display:block;">')
                            
                            # Create grid HTML with horizontal rows
                            grid_html = f'<div style="display:grid;grid-template-columns:repeat({cols_per_row}, 1fr);gap:0px;line-height:0;margin:0;padding:0;width:100%;">'
                            for img in html_images:
                                grid_html += img
                            grid_html += '</div>'
                            
                            # Add unique identifier to force re-render when num_samples changes
                            st.markdown(grid_html + f'<!-- {num_samples} samples -->', unsafe_allow_html=True)
                            
                            if num_to_show < num_samples:
                                st.caption(f"Showing all {num_to_show} available '{selected_pattern}' wafers (requested {num_samples})")
                            else:
                                st.caption(f"Showing {num_to_show} samples from {len(pattern_indices)} labeled '{selected_pattern}' wafers")
                        else:
                            st.warning(f"No samples found for pattern '{selected_pattern}'")
                    else:
                        st.info(f"No labeled data available for '{selected_pattern}'. Train model to see discovered patterns.")
                else:
                    st.info("Load data to see pattern samples")
            else:
                st.warning("Preprocessed data not found. Run preprocessing first.")
        
        st.markdown("---")
        
        # Edit pattern details
        st.subheader(f"Edit Pattern Details: {selected_pattern}")
        
        # For new patterns, allow renaming
        if is_new_pattern:
            new_name = st.text_input("New Pattern Name (rename from Unknown-Pattern-X)", 
                                    value="",
                                    placeholder="e.g., Wavy-Edge, Diagonal-Streak, etc.")
            if new_name:
                st.info(f"Will rename '{selected_pattern}' to '{new_name}' when you save")
        else:
            new_name = None
        
        # Basic info
        col1, col2 = st.columns(2)
        with col1:
            current_severity = pattern.get('severity', 'Unknown')
            severity_options = ["Critical", "High", "Medium", "Low", "None", "Unknown"]
            try:
                severity_idx = severity_options.index(current_severity)
            except ValueError:
                severity_idx = severity_options.index("Unknown")
            
            severity = st.selectbox(
                "Severity", 
                severity_options,
                index=severity_idx
            )
        
            with col2:
                # Parse existing yield impact if it's a range or string
                current_impact = pattern.get('typical_yield_impact', '0')
                if isinstance(current_impact, str):
                    # Extract first number from string like "15-30%" or "15%"
                    import re
                    numbers = re.findall(r'\d+', current_impact)
                    current_impact = int(numbers[0]) if numbers else 0
                else:
                    current_impact = int(current_impact)
                
                yield_impact = st.number_input(
                    "Average Yield Impact (%)", 
                    min_value=0,
                    max_value=100,
                    value=current_impact,
                    step=1,
                    help="Expected percentage of wafers affected by this defect (integer)"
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
            # Handle renaming if new pattern
            if is_new_pattern and new_name:
                # Update pattern name
                old_name = pattern['pattern_name']
                pattern['pattern_name'] = new_name
                pattern['aliases'] = [new_name.lower(), new_name.replace('-', ' ').lower()]
                
                # Mark as reviewed
                if 'characteristics' not in pattern:
                    pattern['characteristics'] = {}
                pattern['characteristics']['status'] = 'reviewed'
                
                st.info(f"Pattern renamed: '{old_name}' to '{new_name}'")
            
            # Update pattern
            pattern['severity'] = severity
            pattern['typical_yield_impact'] = f"{yield_impact}%"  # Store as "X.X%"
            pattern['causes'] = causes
            pattern['recommended_actions'] = recommended_actions
            
            # Save knowledge base with audit
            if is_new_pattern and new_name:
                changes_summary = f"Reviewed and named new pattern: '{selected_pattern}' to '{new_name}'"
            else:
                changes_summary = f"Updated {selected_pattern}: {save_notes}" if save_notes else f"Updated {selected_pattern}"
            
            save_knowledge_base(kb, st.session_state.username, changes_summary)
            
            st.success("Knowledge base updated successfully!")
            if is_new_pattern and new_name:
                st.success(f"New pattern '{new_name}' is now ready for production use!")
            st.info(f"Change logged for user: {st.session_state.username}")
            st.balloons()


if "Add New Pattern" in tab_pages:
    with tabs[tab_pages["Add New Pattern"]]:
        st.header("Add New Pattern to Knowledge Base")
        
        # Check permissions
        if not perm_manager.can_add_patterns(st.session_state.username):
            st.error("You do not have permission to add patterns")
            st.info(f"Your role: {perm_manager.get_user_role(st.session_state.username)}")
            st.stop()
        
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
            yield_impact = st.number_input(
                "Average Yield Impact (%)", 
                min_value=0,
                max_value=100,
                value=5,
                step=1,
                help="Expected percentage of wafers affected by this defect (integer)"
            )
            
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
                    'typical_yield_impact': f"{yield_impact}%"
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


if "Test Pattern" in tab_pages:
    with tabs[tab_pages["Test Pattern"]]:
        st.header("Test Pattern Diagnosis")
        
        model = load_model()
        data = load_data(max_samples=20)
        
        if model is not None and data is not None:
            st.info("Test the pattern diagnosis system on sample wafers")
            
            col_input, col_spacer = st.columns([0.3, 3.7])
            with col_input:
                wafer_idx = st.number_input("Wafer Index", min_value=0, max_value=len(data)-1, value=0, step=1)
            
            if st.button("Analyze Wafer"):
                # Get cluster mapping for pattern names
                cluster_mapping = map_clusters_to_labels(model, str(MODEL_PATH), _cache_version=2)
                
                wafer = data[wafer_idx]
                result = model.predict_pattern(wafer)
                
                # Get pattern name from mapping
                cluster_id = result['cluster_id']
                pattern_name = cluster_mapping.get(cluster_id, {}).get('name', f'Pattern-{cluster_id}')
                
                col1, col2 = st.columns([1, 2])
                
                with col1:
                    st.subheader("Wafer Map")
                    fig = plot_wafer_map(wafer)
                    st.pyplot(fig)
                
                with col2:
                    st.subheader("Diagnosis Report")
                    
                    st.write(f"**Pattern:** {pattern_name}")
                    st.write(f"**Cluster ID:** {cluster_id}")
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


if "Train Model" in tab_pages:
    with tabs[tab_pages["Train Model"]]:
        st.header("Train Pattern Discovery Model")
        
        # Check permissions
        if not perm_manager.can_train_model(st.session_state.username):
            st.error("You do not have permission to train models")
            st.info(f"Your role: {perm_manager.get_user_role(st.session_state.username)}")
            st.info("Only admins can retrain models. Contact your administrator.")
            st.stop()
        
        st.info("Retrain the OPTICS pattern discovery model on updated data")
        
        # Get training config
        train_config = perm_manager.get_training_config()
        
        # Check if labels are available
        labels_available = False
        if DATA_PATH.exists():
            with open(DATA_PATH, 'rb') as f:
                data_check = pickle.load(f)
            labels_available = 'y_train' in data_check and data_check['y_train'] is not None
        
        # Training options
        col1, col2 = st.columns(2)
        
        with col1:
            auto_tune = st.checkbox("Auto-tune parameters", value=train_config.get('auto_tune', True))
            min_clusters = st.number_input("Min clusters", 2, 10, train_config.get('min_clusters', 2))
            max_clusters = st.number_input("Max clusters", 2, 10, train_config.get('max_clusters', 5))
        
        with col2:
            # Always use semi-supervised mode (labels used automatically if available)
            if labels_available:
                st.success("Semi-supervised mode: Using existing labels to optimize clustering")
                st.write(f"Optimizing for both cluster quality AND alignment with known patterns")
            else:
                st.info("No labels found - will use unsupervised mode")
            
            if not auto_tune:
                min_samples = st.number_input("Min samples", 10, 100, 30)
                xi = st.number_input("Xi parameter", 0.01, 0.20, 0.05, step=0.01)
            else:
                min_samples = None
                xi = None
        
        # Training notes
        training_reason = st.text_area(
            "Why are you retraining? (Required)",
            placeholder="e.g., Added new pattern type, updated causes, new production data available..."
        )
        
        # Show current model info
        st.markdown("---")
        st.subheader("Current Model")
        
        current_model = load_model()
        if current_model:
            st.success(f"Current model: {current_model.n_clusters} patterns discovered")
            st.write(f"Parameters: min_samples={current_model.min_samples}, xi={current_model.xi}")
        else:
            st.warning("No current model found. This will be the first training.")
        
        # Train button
        st.markdown("---")
        
        if not training_reason.strip():
            st.warning("Please provide a reason for retraining")
        
        if st.button("Start Training", type="primary", disabled=not training_reason.strip()):
            if train_config.get('require_approval', False) and not st.session_state.get('training_confirmed'):
                st.warning("Training will analyze all wafer data and may take 10-30 minutes.")
                if st.button("Confirm Training"):
                    st.session_state.training_confirmed = True
                    st.rerun()
            else:
                # Load data
                st.write("Loading data...")
                with open(DATA_PATH, 'rb') as f:
                    data = pickle.load(f)
                
                X_train = data['X_train']
                y_train = data.get('y_train', None)  # Always load labels if available
                
                st.write(f"Loaded {len(X_train)} wafer maps")
                if y_train is not None:
                    st.write(f"Using semi-supervised optimization with {len(set(y_train))} label classes")
                
                # Train model
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                status_text.text("Starting pattern discovery...")
                progress_bar.progress(10)
                
                with st.spinner("Training in progress... This may take several minutes"):
                    try:
                        model, cluster_labels = discover_patterns(
                            X_train,
                            min_samples=min_samples,
                            xi=xi,
                            auto_tune=auto_tune,
                            expected_clusters=(min_clusters, max_clusters),
                            true_labels=y_train,
                            use_labels=True,  # Always use labels if available
                            visualize=False
                        )
                        
                        progress_bar.progress(90)
                        status_text.text("Saving model...")
                        
                        # Save model
                        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
                        model.save(str(MODEL_PATH))
                        
                        progress_bar.progress(95)
                        status_text.text("Capturing new patterns...")
                        
                        # Auto-capture new patterns
                        new_patterns = []
                        if y_train is not None:
                            new_patterns = auto_capture_new_patterns(
                                model=model,
                                cluster_labels=cluster_labels,
                                true_labels=y_train,
                                trained_by=st.session_state.username,
                                db=db
                            )
                        
                        progress_bar.progress(100)
                        status_text.text("Training complete!")
                        
                        # Log training event
                        audit_logger.log_knowledge_base_update(
                            username=st.session_state.username,
                            changes_summary=f"Retrained model: {training_reason}",
                            affected_patterns=['Model Training'],
                            notes=f"New model: {model.n_clusters} patterns, params: min_samples={model.min_samples}, xi={model.xi}. New patterns discovered: {len(new_patterns)}"
                        )
                        
                        # Show results
                        st.success("Model training completed successfully!")
                        
                        if new_patterns:
                            st.info(f"Discovered {len(new_patterns)} new pattern(s) that don't match existing labels!")
                            st.write("New patterns added to knowledge base for your review:")
                            for np_entry in new_patterns:
                                st.write(f"- {np_entry['pattern_name']} ({np_entry['characteristics']['cluster_size']} wafers)")
                        
                        col1, col2, col3 = st.columns(3)
                        with col1:
                            st.metric("Patterns Discovered", model.n_clusters)
                        with col2:
                            st.metric("Parameters", f"({model.min_samples}, {model.xi:.2f})")
                        with col3:
                            noise_pct = (cluster_labels == -1).sum() / len(cluster_labels) * 100
                            st.metric("Noise", f"{noise_pct:.1f}%")
                        
                        st.balloons()
                        st.session_state.training_confirmed = False
                        
                    except Exception as e:
                        st.error(f"Training failed: {str(e)}")
                        import traceback
                        with st.expander("Error Details"):
                            st.code(traceback.format_exc())


if "User Management" in tab_pages:
    with tabs[tab_pages["User Management"]]:
        st.header("User Management")
        
        # Check permissions
        if not perm_manager.can_train_model(st.session_state.username):
            st.error("You do not have permission to manage users")
            st.stop()
        
        st.info("Manage user roles and permissions")
        
        # Current users
        st.subheader("Current Users")
        
        all_users = perm_manager.get_all_users()
        
        for user in all_users:
            role = perm_manager.get_user_role(user)
            perms = perm_manager.get_user_permissions(user)
            
            with st.expander(f"{user} ({role})"):
                st.write("**Permissions:**")
                for perm in perms:
                    st.write(f"- {perm.replace('_', ' ').title()}")
        
        st.markdown("---")
        
        # Add new user
        st.subheader("Add New User")
        
        with st.form("add_user"):
            new_username = st.text_input("Username")
            new_role = st.selectbox("Role", ["admin", "engineer", "viewer"])
            
            st.write("**Permissions for this role:**")
            from permissions import ROLE_TEMPLATES
            role_perms = ROLE_TEMPLATES.get(new_role, [])
            for perm in role_perms:
                st.write(f"- {perm.replace('_', ' ').title()}")
            
            if st.form_submit_button("Add User"):
                if new_username:
                    perm_manager.add_user(new_username, new_role, role_perms)
                    st.success(f"User '{new_username}' added with role '{new_role}'")
                    st.rerun()
                else:
                    st.error("Username required")


if "Audit Log" in tab_pages:
    with tabs[tab_pages["Audit Log"]]:
        st.header("Audit Log - Change History")
        
        # Check permissions
        if not perm_manager.can_view_audit(st.session_state.username):
            st.error("You do not have permission to view audit logs")
            st.stop()
        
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

