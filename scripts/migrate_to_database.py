#!/usr/bin/env python3
"""
Migrate from YAML/JSON to SQLite Database

Migrates:
- app/config.yaml users -> users table
- data/knowledge/pattern_causes.yaml -> patterns tables
- data/logs/audit.json -> audit_log table
"""

import sys
import yaml
import json
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from database import DatabaseManager


def migrate_users(db: DatabaseManager, config_path: Path):
    """Migrate users from YAML config"""
    print("Migrating users from config.yaml...")
    
    if not config_path.exists():
        print("  No config.yaml found, skipping")
        return
    
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    users = config.get('users', {})
    
    for username, user_data in users.items():
        role = user_data.get('role', 'viewer')
        permissions = user_data.get('permissions', [])
        
        db.add_user(username, role, permissions, 'migration')
        print(f"  Migrated user: {username} ({role})")
    
    print(f"  Total users migrated: {len(users)}")


def migrate_patterns(db: DatabaseManager, yaml_path: Path):
    """Migrate patterns from YAML knowledge base"""
    print("\nMigrating patterns from pattern_causes.yaml...")
    
    if not yaml_path.exists():
        print("  No pattern_causes.yaml found, skipping")
        return
    
    with open(yaml_path, 'r') as f:
        kb = yaml.safe_load(f)
    
    patterns = kb.get('patterns', [])
    
    for pattern in patterns:
        pattern_name = pattern['pattern_name']
        severity = pattern.get('severity', 'Medium')
        yield_impact = pattern.get('typical_yield_impact', 'Unknown')
        aliases = pattern.get('aliases', [])
        causes = pattern.get('causes', [])
        actions = pattern.get('recommended_actions', [])
        
        db.add_pattern(
            pattern_name=pattern_name,
            severity=severity,
            yield_impact=yield_impact,
            aliases=aliases,
            causes=causes,
            actions=actions,
            created_by='migration'
        )
        
        print(f"  Migrated pattern: {pattern_name} ({len(causes)} causes, {len(actions)} actions)")
    
    print(f"  Total patterns migrated: {len(patterns)}")


def migrate_audit_log(db: DatabaseManager, json_path: Path):
    """Migrate audit log from JSON"""
    print("\nMigrating audit log from audit.json...")
    
    if not json_path.exists():
        print("  No audit.json found, skipping")
        return
    
    with open(json_path, 'r') as f:
        entries = json.load(f)
    
    for entry in entries:
        db.log_change(
            username=entry.get('username', 'unknown'),
            action=entry.get('action', 'unknown'),
            pattern_name=entry.get('pattern_name', ''),
            field=entry.get('field', ''),
            old_value=entry.get('old_value'),
            new_value=entry.get('new_value'),
            changes_summary=entry.get('changes_summary', ''),
            notes=entry.get('notes', '')
        )
    
    print(f"  Total audit entries migrated: {len(entries)}")


def main():
    print("="*80)
    print("MIGRATING TO DATABASE")
    print("="*80)
    print()
    
    # Paths
    project_root = Path(__file__).parent.parent
    config_path = project_root / 'app' / 'config.yaml'
    kb_path = project_root / 'data' / 'knowledge' / 'pattern_causes.yaml'
    audit_path = project_root / 'data' / 'logs' / 'audit.json'
    
    # Initialize database
    print("Initializing database...")
    db = DatabaseManager()
    print(f"Database type: {db.db_type}")
    print(f"Database location: {db.connection_string}")
    print(f"Database folder: data/db/")
    print()
    
    # Migrate
    migrate_users(db, config_path)
    migrate_patterns(db, kb_path)
    migrate_audit_log(db, audit_path)
    
    print()
    print("="*80)
    print("MIGRATION COMPLETE")
    print("="*80)
    print()
    print("Database: data/db/shodhak.db")
    print()
    print("Next steps:")
    print("1. Verify migration: sqlite3 data/db/shodhak.db '.tables'")
    print("2. Test app: streamlit run app/main.py")
    print("3. Backup old files:")
    print("   - app/config.yaml")
    print("   - data/knowledge/pattern_causes.yaml")
    print("   - data/logs/audit.json")
    print()
    print("To switch to SQL Server in production:")
    print("  export DB_TYPE=sqlserver")
    print("  export DB_CONNECTION='your_connection_string'")
    print()


if __name__ == "__main__":
    main()

