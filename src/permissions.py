"""
Role-Based Access Control System

Manages user permissions for the Shodhak app.
"""

import yaml
from pathlib import Path
from typing import Dict, List, Optional


class PermissionManager:
    """Manage user permissions"""
    
    def __init__(self, config_path: str = "app/config.yaml"):
        self.config_path = Path(config_path)
        self.config = self._load_config()
    
    def _load_config(self) -> Dict:
        """Load configuration"""
        if not self.config_path.exists():
            # Return default config
            return {
                'default_user': {
                    'role': 'viewer',
                    'permissions': ['view_patterns']
                }
            }
        
        with open(self.config_path, 'r') as f:
            return yaml.safe_load(f)
    
    def get_user_permissions(self, username: str) -> List[str]:
        """Get list of permissions for a user"""
        users = self.config.get('users', {})
        
        if username in users:
            return users[username].get('permissions', [])
        else:
            # Return default permissions
            default = self.config.get('default_user', {})
            return default.get('permissions', ['view_patterns'])
    
    def get_user_role(self, username: str) -> str:
        """Get user role"""
        users = self.config.get('users', {})
        
        if username in users:
            return users[username].get('role', 'viewer')
        else:
            default = self.config.get('default_user', {})
            return default.get('role', 'viewer')
    
    def has_permission(self, username: str, permission: str) -> bool:
        """Check if user has specific permission"""
        permissions = self.get_user_permissions(username)
        return permission in permissions
    
    def can_train_model(self, username: str) -> bool:
        """Check if user can train models"""
        return self.has_permission(username, 'train_model')
    
    def can_edit_patterns(self, username: str) -> bool:
        """Check if user can edit patterns"""
        return self.has_permission(username, 'edit_patterns')
    
    def can_add_patterns(self, username: str) -> bool:
        """Check if user can add new patterns"""
        return self.has_permission(username, 'add_patterns')
    
    def can_view_audit(self, username: str) -> bool:
        """Check if user can view audit logs"""
        return self.has_permission(username, 'view_audit')
    
    def can_export_reports(self, username: str) -> bool:
        """Check if user can export reports"""
        return self.has_permission(username, 'export_reports')
    
    def get_all_users(self) -> List[str]:
        """Get list of all configured users"""
        users = self.config.get('users', {})
        return list(users.keys())
    
    def get_users_by_role(self, role: str) -> List[str]:
        """Get all users with specific role"""
        users = self.config.get('users', {})
        return [username for username, data in users.items() 
                if data.get('role') == role]
    
    def add_user(self, username: str, role: str, permissions: List[str]):
        """Add or update user permissions"""
        if 'users' not in self.config:
            self.config['users'] = {}
        
        self.config['users'][username] = {
            'role': role,
            'permissions': permissions
        }
        
        # Save config
        with open(self.config_path, 'w') as f:
            yaml.dump(self.config, f, default_flow_style=False, sort_keys=False)
    
    def remove_user(self, username: str):
        """Remove user"""
        if 'users' in self.config and username in self.config['users']:
            del self.config['users'][username]
            
            # Save config
            with open(self.config_path, 'w') as f:
                yaml.dump(self.config, f, default_flow_style=False, sort_keys=False)
    
    def get_training_config(self) -> Dict:
        """Get training configuration"""
        return self.config.get('training', {
            'auto_tune': True,
            'min_clusters': 2,
            'max_clusters': 5,
            'use_labels': False,
            'require_approval': True
        })


# Permission constants
PERM_TRAIN_MODEL = 'train_model'
PERM_EDIT_PATTERNS = 'edit_patterns'
PERM_ADD_PATTERNS = 'add_patterns'
PERM_VIEW_PATTERNS = 'view_patterns'
PERM_VIEW_AUDIT = 'view_audit'
PERM_EXPORT_REPORTS = 'export_reports'

# Role templates
ROLE_TEMPLATES = {
    'admin': [
        PERM_TRAIN_MODEL,
        PERM_EDIT_PATTERNS,
        PERM_ADD_PATTERNS,
        PERM_VIEW_PATTERNS,
        PERM_VIEW_AUDIT,
        PERM_EXPORT_REPORTS
    ],
    'engineer': [
        PERM_EDIT_PATTERNS,
        PERM_ADD_PATTERNS,
        PERM_VIEW_PATTERNS,
        PERM_VIEW_AUDIT
    ],
    'viewer': [
        PERM_VIEW_PATTERNS
    ]
}

