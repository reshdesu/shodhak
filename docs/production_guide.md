# Production Deployment Guide

This guide shows you how to use the trained models in production to classify wafer maps.

---

## 🚀 Quick Start

### Option 1: Python API (Simplest)

```python
from src.predict import WaferMapClassifier
import numpy as np

# Load the classifier (uses best model by default)
classifier = WaferMapClassifier()

# Your wafer map data (2D numpy array)
wafer_map = np.array([[0, 0, 1, ...], ...])  # Your data here

# Make prediction
result = classifier.predict(wafer_map)

print(f"Predicted: {result['predicted_class']}")
print(f"Confidence: {result['confidence']:.2%}")
```

**Output:**
```
Predicted: Edge-Ring
Confidence: 94.23%
```

---

## 📖 Detailed Usage

### 1. Single Wafer Map Prediction

```python
from src.predict import WaferMapClassifier
import numpy as np

# Initialize classifier
classifier = WaferMapClassifier()

# Your wafer map (2D array, any size)
wafer_map = load_your_wafer_map()  # However you load it

# Predict
result = classifier.predict(wafer_map)

# Access results
predicted_class = result['predicted_class']      # e.g., "Edge-Ring"
confidence = result['confidence']                # e.g., 0.9423
all_probabilities = result['probabilities']      # Dict of all classes
top_3 = result['top_3_predictions']              # Top 3 most likely
features = result['features']                    # Extracted features
```

### 2. Batch Prediction (Multiple Wafers)

```python
classifier = WaferMapClassifier()

# List of wafer maps
wafer_maps = [wafer_map1, wafer_map2, wafer_map3, ...]

# Predict all at once
results = classifier.predict_batch(wafer_maps)

# Process results
for i, result in enumerate(results):
    print(f"Wafer {i}: {result['predicted_class']} ({result['confidence']:.2%})")
```

### 3. Get Explanation (For Engineers)

```python
classifier = WaferMapClassifier()

# Get human-readable explanation
explanation = classifier.explain_prediction(wafer_map)
print(explanation)
```

**Output:**
```
========================================
PREDICTION EXPLANATION
========================================

Predicted Defect Type: Edge-Ring
Confidence: 94.23%

Top 3 Predictions:
  1. Edge-Ring     - 94.23%
  2. Edge-Loc      - 3.45%
  3. none          - 1.87%

Key Features:
  • Zone4_Outer_Defects       : 0.8234
  • Edge_Defects               : 0.7891
  • Vertical_Symmetry          : 0.9123
  • Center_Defects             : 0.0234
  • Horizontal_Symmetry        : 0.8876

Interpretation:
  → Defects concentrated at edges
  → Pattern shows high symmetry

========================================
```

---

## 🏭 Production Deployment Options

### Option 1: REST API (Recommended for Web Services)

Create `api.py`:

```python
from flask import Flask, request, jsonify
from src.predict import WaferMapClassifier
import numpy as np

app = Flask(__name__)
classifier = WaferMapClassifier()

@app.route('/predict', methods=['POST'])
def predict():
    """
    POST /predict
    Body: {"wafer_map": [[0,0,1,...], ...]}
    Returns: {"predicted_class": "Edge-Ring", "confidence": 0.94, ...}
    """
    data = request.json
    wafer_map = np.array(data['wafer_map'])
    
    result = classifier.predict(wafer_map)
    
    return jsonify(result)

@app.route('/explain', methods=['POST'])
def explain():
    """
    POST /explain
    Body: {"wafer_map": [[0,0,1,...], ...]}
    Returns: {"explanation": "..."}
    """
    data = request.json
    wafer_map = np.array(data['wafer_map'])
    
    explanation = classifier.explain_prediction(wafer_map)
    
    return jsonify({"explanation": explanation})

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)
```

**Install Flask:**
```bash
pip install flask
```

**Run API:**
```bash
python api.py
```

**Test API:**
```bash
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{"wafer_map": [[0,0,1,0], [0,1,1,0], ...]}'
```

### Option 2: Command Line Tool

```bash
# Predict single wafer map
python src/predict.py --input wafer_map.npy --output result.json

# Batch prediction
python src/predict.py --input wafer_maps/ --output results.csv
```

### Option 3: Embedded in Manufacturing System

```python
# In your existing manufacturing code
from src.predict import WaferMapClassifier

# Initialize once (at startup)
wafer_classifier = WaferMapClassifier()

# In your processing loop
def process_wafer(wafer_id, wafer_data):
    # Your existing wafer processing...
    
    # Classify defect
    result = wafer_classifier.predict(wafer_data)
    
    # Take action based on prediction
    if result['confidence'] > 0.95:
        if result['predicted_class'] == 'Edge-Ring':
            alert_edge_ring_issue(wafer_id)
        elif result['predicted_class'] == 'Center':
            alert_center_issue(wafer_id)
    
    # Log for quality control
    log_defect_prediction(wafer_id, result)
    
    return result
```

---

## 🔧 Advanced Configuration

### Use Different Model

```python
# Use Gradient Boosting instead of Random Forest
from src.predict import load_model

classifier = load_model('gradientboosting')
# or
classifier = WaferMapClassifier('data/models/gradientboosting_model.pkl')
```

### Available Models

| Model | File | Accuracy | Speed | Best For |
|-------|------|----------|-------|----------|
| **Random Forest** | `randomforest_model.pkl` | 96.6% | Fast | **Recommended** |
| Gradient Boosting | `gradientboosting_model.pkl` | 96.5% | Fast | High accuracy |
| Decision Tree | `decisiontree_model.pkl` | 93.1% | Fastest | Max interpretability |
| SVM | `svm_model.pkl` | 91.5% | Medium | Small datasets |

### Custom Thresholds

```python
result = classifier.predict(wafer_map)

# Only accept high confidence predictions
if result['confidence'] < 0.90:
    # Flag for manual review
    flag_for_human_review(wafer_map, result)
else:
    # Automatically process
    process_defect(result['predicted_class'])
```

---

## 📊 Integration Examples

### Example 1: Real-time Monitoring Dashboard

```python
import time
from src.predict import WaferMapClassifier

classifier = WaferMapClassifier()
defect_counts = {cls: 0 for cls in classifier.class_names}

# Process incoming wafers
while True:
    wafer_map = get_next_wafer_from_fab()
    
    result = classifier.predict(wafer_map)
    defect_counts[result['predicted_class']] += 1
    
    # Update dashboard
    update_realtime_dashboard(defect_counts)
    
    # Alert if anomaly
    if result['predicted_class'] != 'none':
        if result['confidence'] > 0.95:
            send_alert(result)
```

### Example 2: Quality Control Report

```python
from src.predict import WaferMapClassifier
import pandas as pd

classifier = WaferMapClassifier()

# Process batch of wafers
wafer_batch = load_todays_wafers()
results = []

for wafer_id, wafer_map in wafer_batch:
    prediction = classifier.predict(wafer_map)
    
    results.append({
        'wafer_id': wafer_id,
        'defect_type': prediction['predicted_class'],
        'confidence': prediction['confidence'],
        'timestamp': pd.Timestamp.now()
    })

# Create report
df = pd.DataFrame(results)
df.to_csv('daily_qa_report.csv', index=False)

# Calculate statistics
print(f"Total wafers: {len(df)}")
print(f"Defect rate: {(df['defect_type'] != 'none').mean():.2%}")
print(f"\nDefect breakdown:")
print(df['defect_type'].value_counts())
```

### Example 3: Automated Sorting

```python
from src.predict import WaferMapClassifier

classifier = WaferMapClassifier()

def sort_wafer(wafer_id, wafer_map):
    """Automatically sort wafer based on defect prediction"""
    
    result = classifier.predict(wafer_map)
    
    # Define sorting bins
    if result['predicted_class'] == 'none' and result['confidence'] > 0.95:
        # Good wafer - continue to next process
        move_to_bin('GOOD', wafer_id)
        
    elif result['predicted_class'] in ['Edge-Ring', 'Edge-Loc']:
        # Edge defects - potential for salvage
        move_to_bin('EDGE_DEFECT', wafer_id)
        
    elif result['predicted_class'] in ['Center', 'Donut']:
        # Center defects - different salvage process
        move_to_bin('CENTER_DEFECT', wafer_id)
        
    else:
        # Other defects or low confidence - manual review
        move_to_bin('MANUAL_REVIEW', wafer_id)
    
    return result
```

---

## 🔒 Production Best Practices

### 1. Model Versioning

```python
# Track model version
import json

model_info = {
    'model_type': 'RandomForest',
    'model_version': '1.0',
    'trained_date': '2025-10-10',
    'accuracy': 0.9662,
    'training_samples': 6866
}

# Save with predictions
result['model_info'] = model_info
```

### 2. Error Handling

```python
from src.predict import WaferMapClassifier

classifier = WaferMapClassifier()

def safe_predict(wafer_map):
    try:
        result = classifier.predict(wafer_map)
        return result
    except Exception as e:
        # Log error
        log_error(f"Prediction failed: {e}")
        
        # Return safe default
        return {
            'predicted_class': 'UNKNOWN',
            'confidence': 0.0,
            'error': str(e)
        }
```

### 3. Performance Monitoring

```python
import time

def predict_with_monitoring(wafer_map):
    start_time = time.time()
    
    result = classifier.predict(wafer_map)
    
    inference_time = time.time() - start_time
    
    # Log performance
    log_metric('inference_time_ms', inference_time * 1000)
    log_metric('prediction_confidence', result['confidence'])
    
    return result
```

### 4. A/B Testing

```python
# Compare two models in production
classifier_a = WaferMapClassifier('data/models/randomforest_model.pkl')
classifier_b = WaferMapClassifier('data/models/gradientboosting_model.pkl')

def predict_with_ab_test(wafer_map):
    # 50/50 split
    if random.random() < 0.5:
        result = classifier_a.predict(wafer_map)
        result['model_version'] = 'A'
    else:
        result = classifier_b.predict(wafer_map)
        result['model_version'] = 'B'
    
    return result
```

---

## 📦 Deployment Checklist

- [ ] **Model trained and saved** (`data/models/*.pkl`)
- [ ] **Test inference locally** (`python src/predict.py`)
- [ ] **Set up production environment** (install dependencies)
- [ ] **Implement error handling**
- [ ] **Add logging and monitoring**
- [ ] **Test with production data**
- [ ] **Set confidence thresholds**
- [ ] **Create deployment package**
- [ ] **Document for operations team**
- [ ] **Set up alerting**
- [ ] **Plan for model updates**

---

## 🐳 Docker Deployment (Optional)

Create `Dockerfile`:

```dockerfile
FROM python:3.12-slim

WORKDIR /app

# Install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy code and models
COPY src/ ./src/
COPY data/models/ ./data/models/
COPY api.py .

# Expose port
EXPOSE 5000

# Run API
CMD ["python", "api.py"]
```

**Build and run:**
```bash
docker build -t wafer-classifier .
docker run -p 5000:5000 wafer-classifier
```

---

## 📞 Support

For production issues:
1. Check `data/models/classical_ml_report.txt` for model performance
2. Review prediction confidence - low confidence may need manual review
3. Check feature values in result to debug unexpected predictions
4. See `ENGINEER_GUIDE.md` for understanding model decisions

---

## 🎯 Performance Expectations

**Inference Speed:**
- Single prediction: < 1ms (CPU)
- Batch of 1000: < 1 second (CPU)
- Features: 20 values extracted

**Memory:**
- Model size: ~7MB (Random Forest)
- Runtime memory: ~50MB

**Accuracy:**
- Overall: 96.6%
- Most classes: > 95%
- Rare classes: May need manual review

---

**Ready to deploy!** Start with `python src/predict.py` to test.

