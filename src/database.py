"""
Database Abstraction Layer

Supports both SQLite (dev) and SQL Server (production)
Configuration stored in environment variables or config file
"""

import sqlite3
import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Any
import os


class DatabaseManager:
    """
    Unified database interface for SQLite and SQL Server
    
    Set DB_TYPE environment variable:
    - 'sqlite' (default): Use SQLite for development
    - 'sqlserver': Use SQL Server for production
    """
    
    def __init__(self, db_type: str = None, connection_string: str = None, config_file: str = None):
        """
        Initialize database connection
        
        Args:
            db_type: 'sqlite' or 'sqlserver' (or read from config/env)
            connection_string: Connection string (or build from config)
            config_file: Path to database_config.yaml
        """
        # Load config file if provided
        config = {}
        if config_file:
            config_path = Path(config_file)
            if config_path.exists():
                import yaml
                with open(config_path, 'r') as f:
                    config = yaml.safe_load(f)
        
        # Determine database type (priority: parameter > env > config > default)
        self.db_type = db_type or os.getenv('DB_TYPE') or config.get('active_database', 'sqlite')
        
        # Get connection string
        if connection_string:
            self.connection_string = connection_string
        elif os.getenv('DB_CONNECTION'):
            self.connection_string = os.getenv('DB_CONNECTION')
        else:
            # Build from config
            self.connection_string = self._build_connection_string(config)
        
        # Connect based on type
        if self.db_type == 'sqlite':
            self.conn = sqlite3.connect(self.connection_string, check_same_thread=False)
            self.conn.row_factory = sqlite3.Row
            print(f"Connected to SQLite: {self.connection_string}")
            
        elif self.db_type == 'sqlserver':
            try:
                import pyodbc
                self.conn = pyodbc.connect(self.connection_string)
                print(f"Connected to SQL Server")
            except ImportError:
                raise ImportError("pyodbc not installed. Install with: pip install pyodbc")
        
        else:
            raise ValueError(f"Unsupported database type: {self.db_type}")
        
        # Initialize schema
        self._init_schema()
    
    def _build_connection_string(self, config: Dict) -> str:
        """Build connection string from config"""
        db_type = self.db_type
        
        if db_type == 'sqlite':
            # SQLite path
            db_path = config.get('sqlite', {}).get('database_path', 'data/shodhak.db')
            
            # Expand relative path
            if not Path(db_path).is_absolute():
                db_path = Path(__file__).parent.parent / db_path
                db_path.parent.mkdir(parents=True, exist_ok=True)
            
            return str(db_path)
        
        elif db_type == 'sqlserver':
            # SQL Server connection string
            sql_config = config.get('sqlserver', {})
            
            # Get values (with env var substitution)
            driver = sql_config.get('driver', '{ODBC Driver 17 for SQL Server}')
            server = os.getenv('DB_SERVER') or sql_config.get('server', 'localhost')
            database = os.getenv('DB_NAME') or sql_config.get('database', 'shodhak')
            username = os.getenv('DB_USER') or sql_config.get('username')
            password = os.getenv('DB_PASSWORD') or sql_config.get('password', '').replace('${DB_PASSWORD}', os.getenv('DB_PASSWORD', ''))
            
            # Build connection string
            conn_str = f"DRIVER={driver};SERVER={server};DATABASE={database};"
            
            if sql_config.get('trusted_connection') == 'yes':
                conn_str += "Trusted_Connection=yes;"
            elif username and password:
                conn_str += f"UID={username};PWD={password};"
            
            if sql_config.get('encrypt') == 'yes':
                conn_str += "Encrypt=yes;"
            
            if sql_config.get('trust_server_certificate') == 'yes':
                conn_str += "TrustServerCertificate=yes;"
            
            return conn_str
        
        return ""
    
    def _init_schema(self):
        """Create database schema if not exists"""
        cursor = self.conn.cursor()
        
        # Users table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS users (
                username TEXT PRIMARY KEY,
                role TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                active INTEGER DEFAULT 1
            )
        """)
        
        # Permissions table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS user_permissions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT NOT NULL,
                permission TEXT NOT NULL,
                granted_by TEXT,
                granted_at TEXT NOT NULL,
                FOREIGN KEY (username) REFERENCES users(username),
                UNIQUE(username, permission)
            )
        """)
        
        # Audit log table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS audit_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                username TEXT NOT NULL,
                action TEXT NOT NULL,
                pattern_name TEXT,
                field TEXT,
                old_value TEXT,
                new_value TEXT,
                changes_summary TEXT,
                notes TEXT,
                FOREIGN KEY (username) REFERENCES users(username)
            )
        """)
        
        # Pattern causes table (replaces YAML)
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS patterns (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                pattern_name TEXT UNIQUE NOT NULL,
                severity TEXT,
                typical_yield_impact TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                created_by TEXT,
                updated_by TEXT
            )
        """)
        
        # Pattern aliases
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS pattern_aliases (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                pattern_id INTEGER NOT NULL,
                alias TEXT NOT NULL,
                FOREIGN KEY (pattern_id) REFERENCES patterns(id),
                UNIQUE(alias)
            )
        """)
        
        # Root causes
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS root_causes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                pattern_id INTEGER NOT NULL,
                cause TEXT NOT NULL,
                probability TEXT NOT NULL,
                description TEXT,
                sort_order INTEGER DEFAULT 0,
                FOREIGN KEY (pattern_id) REFERENCES patterns(id)
            )
        """)
        
        # Cause indicators
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS cause_indicators (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                cause_id INTEGER NOT NULL,
                indicator TEXT NOT NULL,
                sort_order INTEGER DEFAULT 0,
                FOREIGN KEY (cause_id) REFERENCES root_causes(id)
            )
        """)
        
        # Recommended actions
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS recommended_actions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                pattern_id INTEGER NOT NULL,
                action TEXT NOT NULL,
                sort_order INTEGER DEFAULT 0,
                FOREIGN KEY (pattern_id) REFERENCES patterns(id)
            )
        """)
        
        # Configuration table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS config (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL,
                description TEXT,
                updated_at TEXT NOT NULL,
                updated_by TEXT
            )
        """)
        
        # Model metadata table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS model_metadata (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                version INTEGER NOT NULL,
                n_clusters INTEGER,
                min_samples INTEGER,
                xi REAL,
                training_date TEXT NOT NULL,
                trained_by TEXT NOT NULL,
                training_reason TEXT,
                silhouette_score REAL,
                is_active INTEGER DEFAULT 0,
                model_file_path TEXT
            )
        """)
        
        self.conn.commit()
    
    # ========== User Management ==========
    
    def add_user(self, username: str, role: str, permissions: List[str], 
                 created_by: str = 'system'):
        """Add or update user"""
        cursor = self.conn.cursor()
        now = datetime.now().isoformat()
        
        # Insert or update user
        cursor.execute("""
            INSERT OR REPLACE INTO users (username, role, created_at, updated_at, active)
            VALUES (?, ?, ?, ?, 1)
        """, (username, role, now, now))
        
        # Delete existing permissions
        cursor.execute("DELETE FROM user_permissions WHERE username = ?", (username,))
        
        # Add new permissions
        for perm in permissions:
            cursor.execute("""
                INSERT INTO user_permissions (username, permission, granted_by, granted_at)
                VALUES (?, ?, ?, ?)
            """, (username, perm, created_by, now))
        
        self.conn.commit()
    
    def get_user(self, username: str) -> Optional[Dict]:
        """Get user details"""
        cursor = self.conn.cursor()
        cursor.execute("SELECT * FROM users WHERE username = ? AND active = 1", (username,))
        row = cursor.fetchone()
        
        if row:
            return dict(row)
        return None
    
    def get_user_permissions(self, username: str) -> List[str]:
        """Get user permissions"""
        cursor = self.conn.cursor()
        cursor.execute("""
            SELECT permission FROM user_permissions WHERE username = ?
        """, (username,))
        
        return [row[0] for row in cursor.fetchall()]
    
    def get_all_users(self) -> List[Dict]:
        """Get all active users"""
        cursor = self.conn.cursor()
        cursor.execute("SELECT * FROM users WHERE active = 1")
        return [dict(row) for row in cursor.fetchall()]
    
    # ========== Audit Log ==========
    
    def log_change(self, username: str, action: str, pattern_name: str,
                   field: str, old_value: Any, new_value: Any,
                   changes_summary: str = "", notes: str = ""):
        """Log a change"""
        cursor = self.conn.cursor()
        
        cursor.execute("""
            INSERT INTO audit_log 
            (timestamp, username, action, pattern_name, field, old_value, new_value, changes_summary, notes)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            datetime.now().isoformat(),
            username,
            action,
            pattern_name,
            field,
            str(old_value)[:500] if old_value else None,
            str(new_value)[:500] if new_value else None,
            changes_summary,
            notes
        ))
        
        self.conn.commit()
    
    def get_audit_log(self, limit: int = 100, username: str = None, 
                      start_date: str = None) -> List[Dict]:
        """Get audit log entries"""
        cursor = self.conn.cursor()
        
        query = "SELECT * FROM audit_log WHERE 1=1"
        params = []
        
        if username:
            query += " AND username = ?"
            params.append(username)
        
        if start_date:
            query += " AND timestamp >= ?"
            params.append(start_date)
        
        query += " ORDER BY timestamp DESC LIMIT ?"
        params.append(limit)
        
        cursor.execute(query, params)
        return [dict(row) for row in cursor.fetchall()]
    
    def get_audit_statistics(self) -> Dict:
        """Get audit statistics"""
        cursor = self.conn.cursor()
        
        # Total changes
        cursor.execute("SELECT COUNT(*) FROM audit_log")
        total = cursor.fetchone()[0]
        
        # Unique users
        cursor.execute("SELECT COUNT(DISTINCT username) FROM audit_log")
        users = cursor.fetchone()[0]
        
        # Changes per user
        cursor.execute("""
            SELECT username, COUNT(*) as count 
            FROM audit_log 
            GROUP BY username 
            ORDER BY count DESC
        """)
        user_changes = {row[0]: row[1] for row in cursor.fetchall()}
        
        # Actions breakdown
        cursor.execute("""
            SELECT action, COUNT(*) as count 
            FROM audit_log 
            GROUP BY action
        """)
        actions = {row[0]: row[1] for row in cursor.fetchall()}
        
        return {
            'total_changes': total,
            'unique_users': users,
            'changes_per_user': user_changes,
            'actions': actions
        }
    
    # ========== Pattern Knowledge Base ==========
    
    def add_pattern(self, pattern_name: str, severity: str, yield_impact: str,
                    aliases: List[str], causes: List[Dict], actions: List[str],
                    created_by: str):
        """Add new pattern to knowledge base"""
        cursor = self.conn.cursor()
        now = datetime.now().isoformat()
        
        # Insert pattern
        cursor.execute("""
            INSERT INTO patterns (pattern_name, severity, typical_yield_impact, 
                                 created_at, updated_at, created_by, updated_by)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (pattern_name, severity, yield_impact, now, now, created_by, created_by))
        
        pattern_id = cursor.lastrowid
        
        # Add aliases (skip duplicates)
        for alias in aliases:
            cursor.execute("""
                INSERT OR IGNORE INTO pattern_aliases (pattern_id, alias)
                VALUES (?, ?)
            """, (pattern_id, alias))
        
        # Add causes
        for i, cause in enumerate(causes):
            cursor.execute("""
                INSERT INTO root_causes (pattern_id, cause, probability, description, sort_order)
                VALUES (?, ?, ?, ?, ?)
            """, (pattern_id, cause['cause'], cause['probability'], 
                  cause.get('description', ''), i))
            
            cause_id = cursor.lastrowid
            
            # Add indicators
            for j, indicator in enumerate(cause.get('indicators', [])):
                cursor.execute("""
                    INSERT INTO cause_indicators (cause_id, indicator, sort_order)
                    VALUES (?, ?, ?)
                """, (cause_id, indicator, j))
        
        # Add recommended actions
        for i, action in enumerate(actions):
            cursor.execute("""
                INSERT INTO recommended_actions (pattern_id, action, sort_order)
                VALUES (?, ?, ?)
            """, (pattern_id, action, i))
        
        self.conn.commit()
        return pattern_id
    
    def get_pattern(self, pattern_name: str) -> Optional[Dict]:
        """Get complete pattern information"""
        cursor = self.conn.cursor()
        
        # Get pattern
        cursor.execute("SELECT * FROM patterns WHERE pattern_name = ?", (pattern_name,))
        pattern_row = cursor.fetchone()
        
        if not pattern_row:
            return None
        
        pattern = dict(pattern_row)
        pattern_id = pattern['id']
        
        # Get aliases
        cursor.execute("SELECT alias FROM pattern_aliases WHERE pattern_id = ?", (pattern_id,))
        pattern['aliases'] = [row[0] for row in cursor.fetchall()]
        
        # Get causes
        cursor.execute("""
            SELECT * FROM root_causes WHERE pattern_id = ? ORDER BY sort_order
        """, (pattern_id,))
        causes = []
        
        for cause_row in cursor.fetchall():
            cause = dict(cause_row)
            cause_id = cause['id']
            
            # Get indicators
            cursor.execute("""
                SELECT indicator FROM cause_indicators 
                WHERE cause_id = ? ORDER BY sort_order
            """, (cause_id,))
            cause['indicators'] = [row[0] for row in cursor.fetchall()]
            
            causes.append(cause)
        
        pattern['causes'] = causes
        
        # Get recommended actions
        cursor.execute("""
            SELECT action FROM recommended_actions 
            WHERE pattern_id = ? ORDER BY sort_order
        """, (pattern_id,))
        pattern['recommended_actions'] = [row[0] for row in cursor.fetchall()]
        
        return pattern
    
    def get_all_patterns(self) -> List[Dict]:
        """Get all patterns"""
        cursor = self.conn.cursor()
        cursor.execute("SELECT pattern_name FROM patterns")
        
        patterns = []
        for row in cursor.fetchall():
            pattern = self.get_pattern(row[0])
            if pattern:
                patterns.append(pattern)
        
        return patterns
    
    def update_pattern(self, pattern_name: str, updates: Dict, updated_by: str):
        """Update pattern details"""
        cursor = self.conn.cursor()
        now = datetime.now().isoformat()
        
        # Get pattern ID
        cursor.execute("SELECT id FROM patterns WHERE pattern_name = ?", (pattern_name,))
        row = cursor.fetchone()
        if not row:
            return False
        
        pattern_id = row[0]
        
        # Update basic fields
        if 'severity' in updates or 'typical_yield_impact' in updates:
            cursor.execute("""
                UPDATE patterns 
                SET severity = ?, typical_yield_impact = ?, updated_at = ?, updated_by = ?
                WHERE id = ?
            """, (
                updates.get('severity'),
                updates.get('typical_yield_impact'),
                now,
                updated_by,
                pattern_id
            ))
        
        # Update causes if provided
        if 'causes' in updates:
            # Delete existing causes and indicators
            cursor.execute("DELETE FROM cause_indicators WHERE cause_id IN (SELECT id FROM root_causes WHERE pattern_id = ?)", (pattern_id,))
            cursor.execute("DELETE FROM root_causes WHERE pattern_id = ?", (pattern_id,))
            
            # Add new causes
            for i, cause in enumerate(updates['causes']):
                cursor.execute("""
                    INSERT INTO root_causes (pattern_id, cause, probability, description, sort_order)
                    VALUES (?, ?, ?, ?, ?)
                """, (pattern_id, cause['cause'], cause['probability'], 
                      cause.get('description', ''), i))
                
                cause_id = cursor.lastrowid
                
                for j, indicator in enumerate(cause.get('indicators', [])):
                    cursor.execute("""
                        INSERT INTO cause_indicators (cause_id, indicator, sort_order)
                        VALUES (?, ?, ?)
                    """, (cause_id, indicator, j))
        
        # Update actions if provided
        if 'recommended_actions' in updates:
            cursor.execute("DELETE FROM recommended_actions WHERE pattern_id = ?", (pattern_id,))
            
            for i, action in enumerate(updates['recommended_actions']):
                cursor.execute("""
                    INSERT INTO recommended_actions (pattern_id, action, sort_order)
                    VALUES (?, ?, ?)
                """, (pattern_id, action, i))
        
        self.conn.commit()
        return True
    
    # ========== Model Metadata ==========
    
    def save_model_metadata(self, n_clusters: int, min_samples: int, xi: float,
                           trained_by: str, training_reason: str,
                           silhouette_score: float, model_file_path: str):
        """Save model training metadata"""
        cursor = self.conn.cursor()
        
        # Deactivate previous models
        cursor.execute("UPDATE model_metadata SET is_active = 0")
        
        # Get next version
        cursor.execute("SELECT MAX(version) FROM model_metadata")
        max_version = cursor.fetchone()[0]
        version = (max_version or 0) + 1
        
        # Insert new model
        cursor.execute("""
            INSERT INTO model_metadata 
            (version, n_clusters, min_samples, xi, training_date, trained_by, 
             training_reason, silhouette_score, is_active, model_file_path)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1, ?)
        """, (version, n_clusters, min_samples, xi, datetime.now().isoformat(),
              trained_by, training_reason, silhouette_score, model_file_path))
        
        self.conn.commit()
        return version
    
    def get_active_model_metadata(self) -> Optional[Dict]:
        """Get active model metadata"""
        cursor = self.conn.cursor()
        cursor.execute("SELECT * FROM model_metadata WHERE is_active = 1")
        row = cursor.fetchone()
        return dict(row) if row else None
    
    def get_model_history(self, limit: int = 10) -> List[Dict]:
        """Get model training history"""
        cursor = self.conn.cursor()
        cursor.execute("""
            SELECT * FROM model_metadata ORDER BY version DESC LIMIT ?
        """, (limit,))
        return [dict(row) for row in cursor.fetchall()]
    
    # ========== Configuration ==========
    
    def get_config(self, key: str, default: Any = None) -> Any:
        """Get configuration value"""
        cursor = self.conn.cursor()
        cursor.execute("SELECT value FROM config WHERE key = ?", (key,))
        row = cursor.fetchone()
        
        if row:
            # Try to parse as JSON
            try:
                return json.loads(row[0])
            except:
                return row[0]
        
        return default
    
    def set_config(self, key: str, value: Any, updated_by: str, description: str = ""):
        """Set configuration value"""
        cursor = self.conn.cursor()
        
        # Convert to JSON if needed
        if isinstance(value, (dict, list)):
            value_str = json.dumps(value)
        else:
            value_str = str(value)
        
        cursor.execute("""
            INSERT OR REPLACE INTO config (key, value, description, updated_at, updated_by)
            VALUES (?, ?, ?, ?, ?)
        """, (key, value_str, description, datetime.now().isoformat(), updated_by))
        
        self.conn.commit()
    
    def close(self):
        """Close database connection"""
        self.conn.close()


# Singleton instance
_db_instance = None

def get_db(config_file: str = None) -> DatabaseManager:
    """Get database instance (singleton)"""
    global _db_instance
    if _db_instance is None:
        # Try to find config file
        if config_file is None:
            # Look in app folder
            app_config = Path(__file__).parent.parent / 'app' / 'database_config.yaml'
            if app_config.exists():
                config_file = str(app_config)
        
        _db_instance = DatabaseManager(config_file=config_file)
    return _db_instance

