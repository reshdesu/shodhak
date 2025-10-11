"""
Audit Logging System

Tracks all changes to the pattern knowledge base:
- Who made the change
- What was changed
- When it was changed
- Before and after values
"""

import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional
import difflib


class AuditLogger:
    """Track changes to knowledge base"""
    
    def __init__(self, log_file: str = "data/logs/audit.json"):
        self.log_file = Path(log_file)
        self.log_file.parent.mkdir(parents=True, exist_ok=True)
        
        # Create log file if it doesn't exist
        if not self.log_file.exists():
            self._write_log([])
    
    def _read_log(self) -> List[Dict]:
        """Read audit log"""
        with open(self.log_file, 'r') as f:
            return json.load(f)
    
    def _write_log(self, entries: List[Dict]):
        """Write audit log"""
        with open(self.log_file, 'w') as f:
            json.dump(entries, f, indent=2, default=str)
    
    def log_change(self, 
                   username: str,
                   action: str,
                   pattern_name: str,
                   field: str,
                   old_value: any,
                   new_value: any,
                   notes: str = ""):
        """
        Log a change to the knowledge base
        
        Args:
            username: Who made the change
            action: Type of action (update, add, delete)
            pattern_name: Which pattern was modified
            field: What field was changed
            old_value: Previous value
            new_value: New value
            notes: Additional notes
        """
        entries = self._read_log()
        
        # Create diff for text fields
        diff = None
        if isinstance(old_value, str) and isinstance(new_value, str):
            diff = self._create_diff(old_value, new_value)
        
        entry = {
            'timestamp': datetime.now().isoformat(),
            'username': username,
            'action': action,
            'pattern_name': pattern_name,
            'field': field,
            'old_value': str(old_value)[:500],  # Limit size
            'new_value': str(new_value)[:500],
            'diff': diff,
            'notes': notes
        }
        
        entries.append(entry)
        self._write_log(entries)
    
    def log_pattern_creation(self,
                            username: str,
                            pattern_name: str,
                            pattern_data: Dict,
                            notes: str = ""):
        """Log creation of new pattern"""
        entries = self._read_log()
        
        entry = {
            'timestamp': datetime.now().isoformat(),
            'username': username,
            'action': 'create',
            'pattern_name': pattern_name,
            'field': 'entire_pattern',
            'old_value': None,
            'new_value': json.dumps(pattern_data, indent=2),
            'notes': notes
        }
        
        entries.append(entry)
        self._write_log(entries)
    
    def log_knowledge_base_update(self,
                                  username: str,
                                  changes_summary: str,
                                  affected_patterns: List[str],
                                  notes: str = ""):
        """Log bulk update to knowledge base"""
        entries = self._read_log()
        
        entry = {
            'timestamp': datetime.now().isoformat(),
            'username': username,
            'action': 'bulk_update',
            'pattern_name': ', '.join(affected_patterns),
            'field': 'multiple',
            'changes_summary': changes_summary,
            'notes': notes
        }
        
        entries.append(entry)
        self._write_log(entries)
    
    def get_recent_changes(self, limit: int = 50) -> List[Dict]:
        """Get recent changes"""
        entries = self._read_log()
        return entries[-limit:][::-1]  # Most recent first
    
    def get_changes_by_user(self, username: str) -> List[Dict]:
        """Get all changes by specific user"""
        entries = self._read_log()
        return [e for e in entries if e['username'] == username]
    
    def get_changes_by_pattern(self, pattern_name: str) -> List[Dict]:
        """Get all changes to specific pattern"""
        entries = self._read_log()
        return [e for e in entries if pattern_name in e.get('pattern_name', '')]
    
    def get_changes_by_date(self, date: str) -> List[Dict]:
        """Get all changes on specific date (YYYY-MM-DD)"""
        entries = self._read_log()
        return [e for e in entries if e['timestamp'].startswith(date)]
    
    def _create_diff(self, old: str, new: str) -> str:
        """Create human-readable diff"""
        old_lines = old.split('\n')
        new_lines = new.split('\n')
        
        diff = difflib.unified_diff(
            old_lines, 
            new_lines,
            lineterm='',
            fromfile='before',
            tofile='after'
        )
        
        return '\n'.join(diff)
    
    def export_report(self, 
                     output_file: str,
                     start_date: Optional[str] = None,
                     end_date: Optional[str] = None,
                     username: Optional[str] = None):
        """Export audit report to file"""
        entries = self._read_log()
        
        # Filter
        filtered = entries
        if start_date:
            filtered = [e for e in filtered if e['timestamp'] >= start_date]
        if end_date:
            filtered = [e for e in filtered if e['timestamp'] <= end_date]
        if username:
            filtered = [e for e in filtered if e['username'] == username]
        
        # Write report
        with open(output_file, 'w') as f:
            f.write("AUDIT REPORT\n")
            f.write("="*80 + "\n\n")
            f.write(f"Generated: {datetime.now().isoformat()}\n")
            f.write(f"Total Entries: {len(filtered)}\n")
            
            if start_date or end_date:
                f.write(f"Date Range: {start_date or 'start'} to {end_date or 'end'}\n")
            if username:
                f.write(f"User: {username}\n")
            
            f.write("\n" + "="*80 + "\n\n")
            
            for entry in filtered:
                f.write(f"Timestamp: {entry['timestamp']}\n")
                f.write(f"User: {entry['username']}\n")
                f.write(f"Action: {entry['action']}\n")
                f.write(f"Pattern: {entry['pattern_name']}\n")
                f.write(f"Field: {entry['field']}\n")
                if entry.get('old_value'):
                    f.write(f"Old Value: {entry['old_value']}\n")
                if entry.get('new_value'):
                    f.write(f"New Value: {entry['new_value']}\n")
                if entry.get('notes'):
                    f.write(f"Notes: {entry['notes']}\n")
                f.write("\n" + "-"*80 + "\n\n")
        
        print(f"Report exported to {output_file}")
    
    def get_statistics(self) -> Dict:
        """Get audit statistics"""
        entries = self._read_log()
        
        if not entries:
            return {
                'total_changes': 0,
                'unique_users': 0,
                'patterns_modified': 0
            }
        
        users = set(e['username'] for e in entries)
        patterns = set(e['pattern_name'] for e in entries)
        
        actions = {}
        for entry in entries:
            action = entry['action']
            actions[action] = actions.get(action, 0) + 1
        
        # Changes per user
        user_changes = {}
        for entry in entries:
            user = entry['username']
            user_changes[user] = user_changes.get(user, 0) + 1
        
        return {
            'total_changes': len(entries),
            'unique_users': len(users),
            'patterns_modified': len(patterns),
            'actions': actions,
            'changes_per_user': user_changes,
            'first_change': entries[0]['timestamp'] if entries else None,
            'last_change': entries[-1]['timestamp'] if entries else None
        }


def compare_knowledge_bases(old_kb: Dict, new_kb: Dict) -> List[Dict]:
    """
    Compare two knowledge base versions and return detailed changes
    
    Returns list of changes found
    """
    changes = []
    
    old_patterns = {p['pattern_name']: p for p in old_kb.get('patterns', [])}
    new_patterns = {p['pattern_name']: p for p in new_kb.get('patterns', [])}
    
    # Find added patterns
    for name in set(new_patterns) - set(old_patterns):
        changes.append({
            'type': 'added',
            'pattern': name,
            'field': 'entire_pattern'
        })
    
    # Find removed patterns
    for name in set(old_patterns) - set(new_patterns):
        changes.append({
            'type': 'removed',
            'pattern': name,
            'field': 'entire_pattern'
        })
    
    # Find modified patterns
    for name in set(old_patterns) & set(new_patterns):
        old_pattern = old_patterns[name]
        new_pattern = new_patterns[name]
        
        # Check each field
        for field in ['severity', 'typical_yield_impact', 'causes', 'recommended_actions']:
            if old_pattern.get(field) != new_pattern.get(field):
                changes.append({
                    'type': 'modified',
                    'pattern': name,
                    'field': field,
                    'old_value': old_pattern.get(field),
                    'new_value': new_pattern.get(field)
                })
    
    return changes

