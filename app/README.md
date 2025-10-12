# Shodhak Pattern Management App

Web-based interface for engineers to manage wafer defect patterns.

## Running the App

From the **project root** directory:

```bash
# Start the app
streamlit run app/main.py

# Or with custom port
streamlit run app/main.py --server.port 8080

# Or using UV
uv run streamlit run app/main.py
```

**Important**: Always run from the project root, not from inside the `app/` folder, so paths resolve correctly.

## What This App Does

### For Engineers (No Coding Required)

1. **View Patterns**
   - Browse discovered defect patterns
   - See statistics and distributions
   - Analyze sample wafers with visual diagnosis

2. **Edit Knowledge Base**
   - Update pattern causes and probabilities
   - Modify recommended actions
   - Adjust severity levels
   - View sample wafers for selected pattern
   - Changes saved immediately to YAML

3. **Test Diagnosis**
   - Test pattern recognition on samples
   - Verify cause matching works
   - See full diagnostic reports

4. **Train Model**
   - Retrain OPTICS pattern discovery model
   - Auto-tune parameters
   - Semi-supervised mode
   - Available to admins only

5. **User Management**
   - Add/remove users
   - Assign roles
   - View permissions
   - Available to admins only

6. **Audit Log**
   - Track all changes (who, what, when)
   - Filter by user, date, pattern
   - Export audit reports
   - Before/after comparison

## Features

- **User Attribution**: Username captured for all changes
- **Change Tracking**: Full audit trail in `data/logs/audit.json`
- **Visual Interface**: No code editing required
- **Immediate Feedback**: See changes instantly
- **Safe**: All changes version-controlled via git

## App Structure

```
app/
├── main.py           # Main Streamlit application
├── README.md         # This file
└── requirements.txt  # App-specific dependencies (optional)
```

## Configuration

### Username

The app captures username from:
1. Session state (editable in sidebar)
2. Environment variable `USER` (default)
3. Manual input in app

### Paths

All paths are relative to project root:
- Knowledge Base: `data/knowledge/pattern_causes.yaml`
- Model: `data/models/pattern_discovery/pattern_discovery_model.pkl`
- Data: `data/processed/preprocessed_data.pkl`
- Audit Log: `data/logs/audit.json`

## Development

### Running Locally

```bash
# From project root
cd /path/to/shodhak
streamlit run app/main.py
```

### Hot Reload

Streamlit automatically reloads when you edit `main.py`. Great for development!

### Debugging

```bash
# Enable debug mode
streamlit run app/main.py --logger.level=debug
```

## Deployment

### Option 1: Local (Current)
- Engineers run on their machines
- Best for development

### Option 2: Shared Server
```bash
# On server, from project root
streamlit run app/main.py --server.port 80 --server.address 0.0.0.0
```

### Option 3: Docker
```dockerfile
FROM python:3.10
WORKDIR /app
COPY . .
RUN pip install uv
RUN uv sync
EXPOSE 8501
CMD ["streamlit", "run", "app/main.py"]
```

## Security

### For Production

1. **Authentication**: Add Streamlit auth or deploy behind SSO
2. **Read-Only Mode**: Create separate view-only version
3. **Backup**: Automatic git commits recommended
4. **Audit**: All changes logged to JSON

## Extending

Add new pages by editing `app/main.py`:

```python
elif page == "New Feature":
    st.header("My New Feature")
    # Your code here
```

## Troubleshooting

### "Module not found" errors
- Make sure you're running from **project root**, not from `app/` folder
- Run: `uv sync` to install dependencies

### Path errors
- Check that `data/` folder exists
- Run preprocessing first: `uv run shodhak.py preprocess`

### Can't save changes
- Check write permissions on `data/knowledge/pattern_causes.yaml`
- Check write permissions on `data/logs/audit.json`

## Documentation

Full documentation: `../docs/ENGINEER_APP.md`

