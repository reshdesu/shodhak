# Engineer Pattern Management App

## Overview

The **Shodhak Pattern Management App** is a web-based interface that allows engineers to manage wafer defect patterns and their root causes without touching code.

## Features

### 1. View Patterns
- Browse all discovered defect patterns
- See pattern statistics (count, percentage)
- Analyze random wafer samples
- View diagnosis with causes and recommendations
- Interactive wafer visualizations

### 2. Edit Knowledge Base
- Select any pattern to edit
- Update severity levels
- Modify yield impact estimates
- Edit root causes (name, probability, description, indicators)
- Update recommended actions
- Changes saved immediately to YAML

### 3. Add New Patterns
- Simple form to add new pattern types
- Define causes and actions
- Set severity and yield impact
- Automatically added to knowledge base

### 4. Test Pattern Diagnosis
- Test the system on sample wafers
- See full diagnosis reports
- Verify cause matching works correctly
- Find similar historical wafers

## Installation

The app is already included in your project. Just install the dependency:

```bash
# Install streamlit
uv sync
```

## Running the App

**Important**: Run from the project root directory, not from inside `app/` folder.

```bash
# Start the web app (from project root)
streamlit run app/main.py

# Or with UV
uv run streamlit run app/main.py

# Or with different port
streamlit run app/main.py --server.port 8080
```

The app will open in your browser at `http://localhost:8501`

## Usage Workflow

### For Engineers

#### Daily Operations
1. **Review New Patterns**
   - Open "View Patterns"
   - Analyze random samples
   - Verify pattern assignments

2. **Update Knowledge Base**
   - Open "Edit Knowledge Base"
   - Select pattern (e.g., "Center")
   - Update causes based on recent findings
   - Adjust action recommendations
   - Click "Save Changes"

3. **Add New Defect Types**
   - Open "Add New Pattern"
   - Fill in pattern details
   - Define first root cause
   - List recommended actions
   - Submit

4. **Test Changes**
   - Open "Test Pattern"
   - Analyze sample wafers
   - Verify new causes appear correctly

### For Production

#### Monthly Knowledge Base Review
```bash
# 1. Start the app
uv run streamlit run app.py

# 2. Review each pattern:
#    - Update probabilities based on actual outcomes
#    - Add newly discovered causes
#    - Refine action recommendations
#    - Update yield impact based on data

# 3. Commit changes
git add data/knowledge/pattern_causes.yaml
git commit -m "Update pattern causes based on Q3 data"
git push
```

## Knowledge Base Location

The app edits this file directly:
```
data/knowledge/pattern_causes.yaml
```

**Important**: 
- Changes are saved immediately
- The file is version-controlled (git)
- Commit changes regularly
- No code deployment needed - just update the YAML

## Data Management

### You DON'T Need All Training Data!

The system is designed to work with:
- **For optimization**: 2000 samples (fast parameter tuning)
- **For production**: Trained model only (no data needed)
- **For this app**: 50-100 samples for visualization

### Workflow for Engineers

```
┌─────────────────┐
│ Data Scientists │ - Train model on full dataset
│                 │ - Export: pattern_discovery_model.pkl
└────────┬────────┘
         │
         v
┌─────────────────┐
│   Engineers     │ - Use app with small sample
│                 │ - Edit knowledge base
│                 │ - No full dataset needed
└─────────────────┘
```

### Sample Data for App

Create a small sample for engineers:

```python
# scripts/create_engineer_sample.py
import pickle
import numpy as np

# Load full data
with open('data/processed/preprocessed_data.pkl', 'rb') as f:
    data = pickle.load(f)

# Create small sample
sample_size = 100
indices = np.random.choice(len(data['X_train']), sample_size, replace=False)

engineer_data = {
    'X_train': data['X_train'][indices],
    'y_train': data['y_train'][indices]
}

# Save small sample
with open('data/processed/engineer_sample.pkl', 'wb') as f:
    pickle.dump(engineer_data, f)

print(f"Created engineer sample: {sample_size} wafers")
```

Then update `app.py` to use `engineer_sample.pkl` instead.

## Deployment Options

### Option 1: Local (Current)
- Engineers run on their machines
- Best for development and testing
- No server setup needed

```bash
# From project root
streamlit run app/main.py
```

### Option 2: Shared Server
- Deploy to internal server
- All engineers access same instance
- Requires server with Python

```bash
# On server (from project root)
streamlit run app/main.py --server.port 80 --server.address 0.0.0.0
```

### Option 3: Docker Container
- Package everything
- Easy deployment
- Portable

```dockerfile
FROM python:3.10
WORKDIR /app
COPY . .
RUN pip install uv
RUN uv sync
EXPOSE 8501
CMD ["streamlit", "run", "app/main.py"]
```

## Security Considerations

### For Production Deployment

1. **Authentication**
   - Add login requirement
   - Use Streamlit authentication
   - Or deploy behind company SSO

2. **Read-Only Mode**
   - Create view-only version for operators
   - Edit access only for engineers

3. **Change Logging**
   - Log all knowledge base changes
   - Track who changed what
   - Use git commits for audit trail

4. **Backup**
   - Automatic git commits after changes
   - Daily backups of knowledge base
   - Version history available

## Extending the App

### Add New Features

```python
# In app.py, add new page:

elif page == "Pattern Statistics":
    st.header("Pattern Statistics Over Time")
    
    # Load historical data
    # Show trends
    # Compare patterns across batches
```

### Custom Reports

```python
elif page == "Yield Analysis":
    st.header("Yield Impact Analysis")
    
    # Calculate actual yield impact
    # Compare to estimates in knowledge base
    # Suggest updates
```

### Integration with MES

```python
# Export to Manufacturing Execution System
def export_to_mes():
    kb = load_knowledge_base()
    # Convert to MES format
    # Push to MES database
```

## Troubleshooting

### App Won't Start
```bash
# Check dependencies
uv sync

# Check streamlit
uv run streamlit --version

# Clear cache
streamlit cache clear
```

### Changes Not Saving
- Check file permissions on `data/knowledge/pattern_causes.yaml`
- Verify path in app.py
- Check for YAML syntax errors

### Model Not Found
```bash
# Train a model first
uv run shodhak.py discover --auto-tune
```

### No Data Available
```bash
# Preprocess data
uv run shodhak.py preprocess

# Or create sample
python scripts/create_engineer_sample.py
```

## Best Practices

### Knowledge Base Maintenance

1. **Regular Reviews**
   - Monthly: Review all patterns
   - Quarterly: Major update based on outcomes
   - Annually: Complete audit

2. **Update Workflow**
   - Make changes in app
   - Test with "Test Pattern" page
   - Verify diagnosis makes sense
   - Commit to git
   - Document major changes

3. **Cause Refinement**
   - Start with broad causes
   - Refine as more data comes in
   - Update probabilities based on actual occurrences
   - Add specific indicators

4. **Action Validation**
   - Track which actions were taken
   - Measure effectiveness
   - Update recommended actions
   - Remove ineffective actions

## Benefits

### For Engineers
- **No coding required**: Edit knowledge base via web interface
- **Immediate feedback**: See changes instantly
- **Visual confirmation**: View wafer maps while editing
- **Safe**: All changes version-controlled

### For Organization
- **Faster updates**: No deployment cycle
- **Better knowledge capture**: Easy to document causes
- **Continuous improvement**: Regular refinement of knowledge
- **Audit trail**: Git history shows all changes

### For Production
- **No downtime**: Update knowledge base without retraining
- **Rapid response**: Add new causes as soon as identified
- **Validation**: Test before deployment
- **Rollback**: Revert bad changes via git

## Future Enhancements

- **Multi-user editing** with conflict resolution
- **Change approval workflow** (submit for review)
- **Statistics dashboard** (pattern frequencies over time)
- **Automated suggestions** (ML-suggested causes)
- **Integration with ticket systems** (link to JIRA/ServiceNow)
- **Mobile app** for on-the-floor review
- **Batch wafer analysis** (upload CSV of wafer IDs)
- **Export reports** (PDF diagnosis reports)

## Support

For issues or questions:
1. Check this documentation
2. Review `data/knowledge/pattern_causes.yaml` structure
3. Test with sample wafers
4. Contact data science team

