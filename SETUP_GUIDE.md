# Shodhak - Complete Setup Guide

## What You Have Now

A production-ready wafer defect pattern discovery system with:

### Core Features
- **OPTICS Pattern Discovery** - Finds 2-5 wafer defect patterns automatically
- **Semi-Supervised Optimization** - Uses existing labels to improve clustering
- **Root Cause Diagnosis** - Automatic suggestions for each pattern
- **Engineer Web App** - No-code interface for pattern management
- **Role-Based Access Control** - Admin, Engineer, Viewer permissions
- **Audit Logging** - Track all changes with user attribution
- **Database Support** - SQLite (dev) or SQL Server (prod)

---

## Quick Start

### 1. Install Dependencies

```bash
cd /path/to/shodhak
uv sync
```

### 2. Setup Database

```bash
# Run migration (creates database and imports existing data)
python scripts/migrate_to_database.py
```

Database created at: `data/db/shodhak.db`

### 3. Discover Patterns (CLI)

```bash
# Auto-tune for 2-5 clusters (automatically uses semi-supervised mode)
uv run shodhak.py discover --auto-tune

# Compare clustering algorithms
uv run shodhak.py compare
```

### 4. Launch Web App (GUI)

```bash
streamlit run app/main.py
```

Opens at: http://localhost:8501

---

## User Roles

Configured in `app/config.yaml` and `data/db/shodhak.db`

### Admin (e.g., yamnik)
- Train models
- Edit patterns
- Add patterns
- Manage users
- View audit logs
- Export reports

### Engineer (e.g., john_doe, jane_smith)
- Edit patterns
- Add patterns
- View patterns
- View audit logs

### Viewer (e.g., operator_1, operator_2)
- View patterns only

---

## Web App Pages

### 1. View Patterns
- Browse discovered patterns
- See statistics
- Analyze sample wafers
- Available to: **All users**

### 2. Edit Knowledge Base
- Update pattern causes
- Modify probabilities
- Edit recommended actions
- View sample wafers for each pattern
- Available to: **Engineers, Admins**

### 3. Train Model
- Retrain OPTICS model
- Auto-tune parameters
- Automatically uses semi-supervised mode (labels guide clustering)
- Progress tracking
- Available to: **Admins only**

### 4. Test Pattern
- Analyze sample wafers
- See full diagnosis
- Verify cause matching
- Available to: **All users**

### 5. User Management
- Add/remove users
- Assign roles
- View permissions
- Available to: **Admins only**

### 6. Audit Log
- View change history
- Filter by user/date
- Export reports
- Available to: **Engineers, Admins**


---

## Database Configuration

### Development (SQLite - Default)

No configuration needed!

Location: `data/db/shodhak.db`

### Production (SQL Server)

Edit `app/database_config.yaml`:

```yaml
active_database: sqlserver  # Change from 'sqlite'
```

Set environment variables:

```bash
export DB_TYPE=sqlserver
export DB_SERVER=your-server.database.windows.net
export DB_NAME=shodhak_prod
export DB_USER=shodhak_admin
export DB_PASSWORD=your_password
```

---

## Workflow Example

### Engineer updates pattern information:

1. **Login to web app** (username: jane_smith, role: engineer)
2. **Edit Knowledge Base** page
   - Select pattern: "Edge-Ring"
   - Update cause probabilities based on recent findings
   - Add new recommended action: "Check cooling rate"
   - Update severity based on Q4 2025 data
   - Notes: "Updated based on production data analysis"
3. **Save Changes** - Logged in audit with username and timestamp
4. **Test** - Verify updates work correctly

### Admin retrains model:

1. **Login to web app** (username: yamnik, role: admin)
2. **Train Model** page
   - Enable auto-tune
   - System automatically uses semi-supervised mode with existing labels
   - Reason: "Monthly retraining with new production data"
3. **Start Training** - Takes 10-15 minutes on full dataset
4. **Results**: New model with updated patterns saved
5. **Logged** - Training event recorded in audit

### Operators use system:

1. **Login to web app** (username: operator_1, role: viewer)
2. **View Patterns** page
3. **Test Pattern** page
   - Select wafer to analyze
   - See pattern match and cause diagnosis
   - Get recommended actions
4. **Take action** based on recommendations

---

## File Structure

```
shodhak/
├── app/                         # Web application
│   ├── main.py                  # Streamlit app
│   ├── config.yaml              # User roles (YAML fallback)
│   ├── database_config.yaml     # DB selection (SQLite/SQL Server)
│   ├── .streamlit/config.toml   # Streamlit settings
│   └── README.md
│
├── src/                         # Core library
│   ├── pattern_discovery.py    # OPTICS clustering
│   ├── features.py              # Feature extraction
│   ├── database.py              # Database abstraction
│   ├── permissions.py           # RBAC system
│   ├── audit_log.py             # Change tracking
│   ├── clustering_comparison.py
│   ├── preprocess.py
│   ├── data_loader.py
│   └── visualize.py
│
├── data/
│   ├── db/
│   │   └── shodhak.db           # SQLite database
│   ├── knowledge/
│   │   └── pattern_causes.yaml  # Pattern KB (YAML backup)
│   ├── models/
│   │   └── pattern_discovery/   # Trained models
│   ├── processed/               # Preprocessed data
│   └── raw/                     # Original dataset
│
├── docs/                        # Documentation
│   ├── ARCHITECTURE.md
│   ├── DATABASE.md              # Database guide
│   ├── ENGINEER_APP.md          # Web app guide
│   ├── OPTIMIZATION.md          # Parameter tuning
│   ├── PATTERN_CAUSES.md        # Cause system
│   ├── PATTERN_DISCOVERY.md
│   └── SEMI_SUPERVISED.md
│
├── scripts/
│   ├── migrate_to_database.py   # YAML to DB migration
│   ├── compare_modes.py
│   ├── demo_pattern_causes.py
│   └── create_engineer_sample.py
│
├── notebooks/
│   └── eda.ipynb                # Pattern analysis notebook
│
├── shodhak.py                   # CLI entry point
├── pyproject.toml               # Dependencies
└── SETUP_GUIDE.md               # This file
```

---

## Commands Reference

### CLI

```bash
# Preprocessing
uv run shodhak.py preprocess

# Pattern discovery (automatically uses semi-supervised mode)
uv run shodhak.py discover --auto-tune
uv run shodhak.py discover --min-clusters 3 --max-clusters 4

# Algorithm comparison
uv run shodhak.py compare

# Visualization
uv run shodhak.py visualize
```

### Web App

```bash
# Start app
streamlit run app/main.py

# Custom port
streamlit run app/main.py --server.port 8080
```

### Database

```bash
# Migrate to database
python scripts/migrate_to_database.py

# Switch to SQL Server
export DB_TYPE=sqlserver
```

### Demos

```bash
# Pattern cause diagnosis demo
uv run scripts/demo_pattern_causes.py

# Compare optimization modes
uv run scripts/compare_modes.py
```

---

## Production Deployment

### Option 1: Docker

```dockerfile
FROM python:3.10
WORKDIR /app
COPY . .
RUN pip install uv && uv sync
EXPOSE 8501

# Set database type
ENV DB_TYPE=sqlserver
ENV DB_SERVER=prod-sql-server.com
ENV DB_NAME=shodhak
ENV DB_USER=app_user

CMD ["streamlit", "run", "app/main.py", "--server.address=0.0.0.0"]
```

### Option 2: Kubernetes

```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: shodhak-app
spec:
  containers:
  - name: app
    image: shodhak:latest
    env:
    - name: DB_TYPE
      value: "sqlserver"
    - name: DB_SERVER
      valueFrom:
        secretKeyRef:
          name: shodhak-db
          key: server
    - name: DB_PASSWORD
      valueFrom:
        secretKeyRef:
          name: shodhak-db
          key: password
```

### Option 3: Traditional Server

```bash
# On server
cd /opt/shodhak
source .venv/bin/activate

# Set production database
export DB_TYPE=sqlserver
export DB_SERVER=internal-sql.company.com
export DB_NAME=shodhak
export DB_USER=shodhak_app
export DB_PASSWORD=secure_password

# Run with systemd
streamlit run app/main.py --server.port 80 --server.address 0.0.0.0
```

---

## Security Checklist

### Development
- [ ] Database in `data/db/` folder
- [ ] Folder permissions: `chmod 700 data/db`
- [ ] Database permissions: `chmod 600 data/db/shodhak.db`
- [ ] Don't commit database with sensitive data

### Production
- [ ] Use SQL Server, not SQLite
- [ ] Strong passwords in environment variables
- [ ] Enable SQL Server encryption
- [ ] Firewall rules restrict database access
- [ ] Regular backups
- [ ] Monitor audit logs
- [ ] Deploy behind authentication (SSO)
- [ ] HTTPS enabled

---

## Troubleshooting

### Database Issues

**"Database locked" (SQLite)**
- Only one writer at a time
- Close other connections
- Restart the app

**"Cannot connect" (SQL Server)**
- Check network connectivity
- Verify credentials
- Test: `telnet server 1433`

### Permission Issues

**"You do not have permission"**
- Check your role in app sidebar
- Contact admin to update permissions
- Verify username is correct

### App Won't Start

**Module not found:**
```bash
uv sync
```

**Database not found:**
```bash
python scripts/migrate_to_database.py
```

---

## Maintenance

### Weekly
- Review audit logs for suspicious changes
- Check pattern discovery quality
- Update cause probabilities based on outcomes

### Monthly
- Retrain model if new patterns added
- Review and update knowledge base
- Backup database
- Export audit reports

### Quarterly
- Major knowledge base review
- System performance analysis
- User access review
- Documentation updates

---

## Support

### Documentation
- `docs/DATABASE.md` - Database configuration
- `docs/ENGINEER_APP.md` - Web app usage
- `docs/OPTIMIZATION.md` - Parameter tuning
- `docs/PATTERN_CAUSES.md` - Cause system
- `docs/SEMI_SUPERVISED.md` - Label-guided training

### Common Tasks
- Add user: Web app "User Management" page (admin only)
- Edit pattern: Web app "Edit Knowledge Base" page
- Retrain model: Web app "Train Model" page (admin only)
- View changes: Web app "Audit Log" page

---

## What's Next?

1. **Test the web app**: `streamlit run app/main.py`
2. **Add your engineers**: Use "User Management" page
3. **Review patterns**: Use "View Patterns" page
4. **Update causes**: Use "Edit Knowledge Base" page
5. **Retrain model**: Use "Train Model" page
6. **Deploy to production**: Switch to SQL Server

Enjoy using Shodhak!

