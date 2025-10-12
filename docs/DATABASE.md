# Database Configuration Guide

## Overview

Shodhak uses a **database abstraction layer** that supports:
- **SQLite** for development (default, zero configuration)
- **SQL Server** for production deployment

You can easily switch between them using configuration.

## Quick Start

### Development (SQLite - Default)

No configuration needed! Just run:

```bash
# Migrate from YAML to database
python scripts/migrate_to_database.py

# Start the app
streamlit run app/main.py
```

Database location: `data/db/shodhak.db`

### Production (SQL Server)

Edit `app/database_config.yaml`:

```yaml
active_database: sqlserver  # Change from 'sqlite' to 'sqlserver'
```

Or use environment variables:

```bash
export DB_TYPE=sqlserver
export DB_SERVER=your-server.database.windows.net
export DB_NAME=shodhak_prod
export DB_USER=shodhak_admin
export DB_PASSWORD=your_password

streamlit run app/main.py
```

## Configuration File

### Location
```
app/database_config.yaml
```

Note: The SQLite database is located at `data/db/shodhak.db` (not `data/shodhak.db`).

### Structure

```yaml
# Switch between databases
active_database: sqlite  # or 'sqlserver'

# SQLite settings
sqlite:
  database_path: "data/db/shodhak.db"
  
# SQL Server settings
sqlserver:
  driver: "{ODBC Driver 17 for SQL Server}"
  server: "your-server.database.windows.net"
  database: "shodhak_prod"
  username: "shodhak_user"
  password: "${DB_PASSWORD}"  # Read from environment
  encrypt: "yes"
```

## Configuration Priority

The system checks in this order:
1. **Function parameters** (programmatic override)
2. **Environment variables** (deployment flexibility)
3. **Config file** (`app/database_config.yaml`)
4. **Defaults** (SQLite in `data/shodhak.db`)

## Database Schema

### Tables

1. **users** - User accounts and roles
2. **user_permissions** - Permission mappings
3. **audit_log** - Change tracking
4. **patterns** - Defect pattern definitions
5. **pattern_aliases** - Pattern name variants
6. **root_causes** - Pattern root causes
7. **cause_indicators** - Observable indicators
8. **recommended_actions** - Remediation steps
9. **config** - App configuration
10. **model_metadata** - Model training history

### Schema Diagram

```
users
  +- user_permissions (FK: username)
  +- audit_log (FK: username)

patterns
  +- pattern_aliases (FK: pattern_id)
  +- root_causes (FK: pattern_id)
      +- cause_indicators (FK: cause_id)
  +- recommended_actions (FK: pattern_id)

model_metadata (standalone)
config (standalone)
```

## Switching Databases

### Method 1: Config File

Edit `app/database_config.yaml`:

```yaml
active_database: sqlserver  # Change this line
```

### Method 2: Environment Variable

```bash
# Temporary (current session only)
export DB_TYPE=sqlserver

# Permanent (add to .bashrc or .env)
echo "export DB_TYPE=sqlserver" >> ~/.bashrc
```

### Method 3: Docker/Kubernetes

```yaml
# docker-compose.yml
environment:
  - DB_TYPE=sqlserver
  - DB_SERVER=sql-server.internal
  - DB_NAME=shodhak
  - DB_USER=app_user
  - DB_PASSWORD=${SQL_PASSWORD}
```

## SQLite (Development)

### Pros
- Zero configuration
- No server required
- File-based (easy backup)
- Fast for single user
- Great for testing

### Cons
- Not suitable for multiple concurrent users
- Limited performance at scale
- No built-in replication

### Usage

```bash
# Default - just works
streamlit run app/main.py

# Custom location
export DB_PATH=/tmp/my_shodhak.db
streamlit run app/main.py
```

### Inspect Database

```bash
# Open SQLite CLI
sqlite3 data/db/shodhak.db

# Show tables
.tables

# Query users
SELECT * FROM users;

# Query patterns
SELECT pattern_name, severity FROM patterns;

# Exit
.quit
```

## SQL Server (Production)

### Pros
- Multi-user support
- Enterprise features (replication, backup)
- Scalable
- Centralized management
- Role-based security

### Cons
- Requires server setup
- More complex configuration
- May need ODBC driver

### Setup

#### 1. Install ODBC Driver

**Linux:**
```bash
# Install Microsoft ODBC Driver 17
curl https://packages.microsoft.com/keys/microsoft.asc | apt-key add -
curl https://packages.microsoft.com/config/ubuntu/20.04/prod.list > /etc/apt/sources.list.d/mssql-release.list
apt-get update
ACCEPT_EULA=Y apt-get install -y msodbcsql17
```

**Windows:**
- Download from Microsoft website
- Or use built-in SQL Server driver

#### 2. Install Python Package

```bash
pip install pyodbc
# or
uv pip install pyodbc
```

#### 3. Configure Connection

Edit `app/database_config.yaml`:

```yaml
active_database: sqlserver

sqlserver:
  driver: "{ODBC Driver 17 for SQL Server}"
  server: "prod-sql-server.company.com"
  database: "shodhak_production"
  username: "shodhak_app"
  password: "${DB_PASSWORD}"
  encrypt: "yes"
  trust_server_certificate: "no"
```

#### 4. Set Password

```bash
export DB_PASSWORD=your_secure_password
```

#### 5. Run Migration

```bash
python scripts/migrate_to_database.py
```

### Azure SQL Database

```yaml
sqlserver:
  driver: "{ODBC Driver 17 for SQL Server}"
  server: "your-server.database.windows.net"
  database: "shodhak"
  username: "admin@your-server"
  password: "${DB_PASSWORD}"
  encrypt: "yes"
```

### Connection String Format

Alternative: Use full connection string:

```bash
export DB_CONNECTION="DRIVER={ODBC Driver 17 for SQL Server};SERVER=server.com;DATABASE=shodhak;UID=user;PWD=pass;Encrypt=yes"
```

## Migration

### From YAML/JSON to Database

```bash
# Run migration script
python scripts/migrate_to_database.py
```

Migrates:
- `app/config.yaml` to `users` table
- `data/knowledge/pattern_causes.yaml` to `patterns` tables
- `data/logs/audit.json` to `audit_log` table

### Backup Before Migration

```bash
# Backup existing files
cp app/config.yaml app/config.yaml.backup
cp data/knowledge/pattern_causes.yaml data/knowledge/pattern_causes.yaml.backup
cp data/logs/audit.json data/logs/audit.json.backup
```

### Rollback

```bash
# Restore from backup
mv app/config.yaml.backup app/config.yaml
mv data/knowledge/pattern_causes.yaml.backup data/knowledge/pattern_causes.yaml
mv data/logs/audit.json.backup data/logs/audit.json

# Remove database
rm data/shodhak.db
```

## Environment Variables

### All Available Variables

```bash
# Database type
export DB_TYPE=sqlite              # or 'sqlserver'

# SQLite specific
export DB_PATH=data/shodhak.db     # Custom SQLite path

# SQL Server specific
export DB_SERVER=server.com        # SQL Server hostname
export DB_NAME=shodhak              # Database name
export DB_USER=app_user            # Username
export DB_PASSWORD=secret          # Password
export DB_CONNECTION="full_string"  # Or provide full connection string
```

## Production Deployment

### Recommended Setup

```yaml
# app/database_config.yaml
active_database: sqlserver

sqlserver:
  driver: "{ODBC Driver 17 for SQL Server}"
  server: "${DB_SERVER}"           # From environment
  database: "${DB_NAME}"            # From environment
  username: "${DB_USER}"            # From environment
  password: "${DB_PASSWORD}"        # From environment
  encrypt: "yes"
  connection_timeout: 30
```

Then set environment variables in your deployment:

```bash
# Kubernetes Secret
kubectl create secret generic shodhak-db \
  --from-literal=DB_SERVER=prod-sql.company.com \
  --from-literal=DB_NAME=shodhak_prod \
  --from-literal=DB_USER=shodhak_app \
  --from-literal=DB_PASSWORD=actual_password

# Docker Compose
environment:
  DB_SERVER: prod-sql.company.com
  DB_NAME: shodhak_prod
  DB_USER: shodhak_app
  DB_PASSWORD: ${SQL_PASSWORD}
```

## Database Comparison

| Feature | SQLite | SQL Server |
|---------|--------|------------|
| **Setup** | None | Server required |
| **Users** | Single | Multi-user |
| **Performance** | Fast (small scale) | Fast (any scale) |
| **Backup** | Copy file | Enterprise tools |
| **Security** | File permissions | Role-based access |
| **Best For** | Development | Production |
| **Cost** | Free | License fee |

## Troubleshooting

### SQLite Issues

**Database locked:**
- Close other connections
- Check file permissions

**File not found:**
- Check `data/db/shodhak.db` exists
- Ensure `data/db/` directory exists
- Run migration script

### SQL Server Issues

**Cannot connect:**
- Verify server hostname
- Check firewall rules
- Test with: `sqlcmd -S server -U user -P pass`

**ODBC driver not found:**
- Install driver: `apt-get install msodbcsql17`
- Update driver name in config

**Authentication failed:**
- Check username/password
- Verify user has database access
- Try Windows authentication if on domain

## Best Practices

### Development
- Use SQLite
- Database in `data/db/` directory
- Add to `.gitignore` if contains sensitive data
- Or commit if small and no sensitive info

### Staging
- Use SQL Server
- Separate database from production
- Test migrations here first

### Production
- Use SQL Server
- Regular backups
- Monitor connections
- Use connection pooling
- Set appropriate timeouts

## Security

### SQLite
- File permissions: `chmod 600 data/db/shodhak.db`
- Directory permissions: `chmod 700 data/db/`
- Keep in secure location
- Backup regularly

### SQL Server
- Use strong passwords
- Enable encryption
- Restrict network access
- Use service accounts
- Regular security patches
- Audit access logs

## Monitoring

### SQLite

```bash
# Database size
ls -lh data/db/shodhak.db

# Table counts
sqlite3 data/db/shodhak.db "SELECT COUNT(*) FROM users;"
sqlite3 data/db/shodhak.db "SELECT COUNT(*) FROM patterns;"
```

### SQL Server

```sql
-- Connection count
SELECT COUNT(*) FROM sys.dm_exec_connections;

-- Database size
EXEC sp_spaceused;

-- Active sessions
SELECT * FROM sys.dm_exec_sessions WHERE is_user_process = 1;
```

## Backup and Recovery

### SQLite

```bash
# Backup
cp data/db/shodhak.db data/backups/shodhak_$(date +%Y%m%d).db

# Restore
cp data/backups/shodhak_20251011.db data/db/shodhak.db
```

### SQL Server

```sql
-- Backup
BACKUP DATABASE shodhak TO DISK = '/backups/shodhak.bak';

-- Restore
RESTORE DATABASE shodhak FROM DISK = '/backups/shodhak.bak';
```

## Performance Tuning

### SQLite

```python
# In src/database.py, add pragmas:
self.conn.execute("PRAGMA journal_mode=WAL")  # Write-Ahead Logging
self.conn.execute("PRAGMA synchronous=NORMAL")  # Faster writes
self.conn.execute("PRAGMA cache_size=10000")  # Larger cache
```

### SQL Server

- Create indexes on frequently queried columns
- Use connection pooling
- Monitor query performance
- Regular maintenance (reindex, update statistics)

## References

- SQLite Documentation: https://www.sqlite.org/docs.html
- SQL Server Documentation: https://docs.microsoft.com/sql/
- pyodbc Documentation: https://github.com/mkleehammer/pyodbc

