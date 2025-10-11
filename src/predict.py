"""
Production Inference Script for Wafer Map Classification
Use this to classify new wafer maps in production
"""

import numpy as np
import pickle
from pathlib import Path
from typing import Dict, List, Tuple
import yaml

from classical_models import extract_spatial_features
from data_loader import get_class_names


class WaferMapClassifier:
    """Production-ready wafer map classifier"""
    
    def __init__(self, model_path: str = None):
        """
        Initialize classifier with trained model
        
        Args:
            model_path: Path to trained model (.pkl file)
                       Default: uses best model (Random Forest)
        """
        if model_path is None:
            # Use best model by default
            model_path = Path(__file__).parent.parent / 'data/models/randomforest_model.pkl'
        
        self.model_path = Path(model_path)
        
        # Load model
        print(f"Loading model from {self.model_path}")
        with open(self.model_path, 'rb') as f:
            self.model = pickle.load(f)
        
        # Load class names
        self.class_names = get_class_names()
        
        print(f"✓ Model loaded: {self.model_path.stem}")
        print(f"✓ Classes: {len(self.class_names)}")
    
    def predict(self, wafer_map: np.ndarray) -> Dict:
        """
        Predict defect type for a single wafer map
        
        Args:
            wafer_map: 2D numpy array representing wafer map
            
        Returns:
            Dictionary with prediction results:
            {
                'predicted_class': str,
                'predicted_label': int,
                'confidence': float,
                'probabilities': dict,
                'top_3_predictions': list,
                'features': dict  # For interpretability
            }
        """
        # Normalize if needed
        if wafer_map.max() > 1.0:
            wafer_map = wafer_map / wafer_map.max()
        
        # Extract features
        features = extract_spatial_features(wafer_map)
        features = features.reshape(1, -1)
        
        # Predict
        prediction = self.model.predict(features)[0]
        probabilities = self.model.predict_proba(features)[0]
        
        # Get top 3 predictions
        top_3_indices = np.argsort(probabilities)[-3:][::-1]
        top_3 = [
            {
                'class': self.class_names[idx],
                'confidence': float(probabilities[idx])
            }
            for idx in top_3_indices
        ]
        
        # Build result
        result = {
            'predicted_class': self.class_names[prediction],
            'predicted_label': int(prediction),
            'confidence': float(probabilities[prediction]),
            'probabilities': {
                self.class_names[i]: float(prob) 
                for i, prob in enumerate(probabilities)
            },
            'top_3_predictions': top_3,
            'features': self._get_feature_explanation(features[0])
        }
        
        return result
    
    def predict_batch(self, wafer_maps: List[np.ndarray]) -> List[Dict]:
        """
        Predict defect types for multiple wafer maps
        
        Args:
            wafer_maps: List of 2D numpy arrays
            
        Returns:
            List of prediction dictionaries
        """
        return [self.predict(wm) for wm in wafer_maps]
    
    def _get_feature_explanation(self, features: np.ndarray) -> Dict:
        """Get human-readable feature explanations"""
        feature_names = [
            'Total_Defect_Count', 'Defect_Density', 'Defect_Std',
            'Center_Of_Mass_Y', 'Center_Of_Mass_X',
            'Zone1_Center_Defects', 'Zone2_Inner_Defects', 
            'Zone3_Middle_Defects', 'Zone4_Outer_Defects',
            'Center_Defects', 'Edge_Defects',
            'Quadrant_TopLeft', 'Quadrant_TopRight',
            'Quadrant_BottomLeft', 'Quadrant_BottomRight',
            'Vertical_Symmetry', 'Horizontal_Symmetry', 'Radial_Symmetry',
            'Max_Cluster_Size', 'Avg_Cluster_Size'
        ]
        
        return {
            name: float(val) 
            for name, val in zip(feature_names, features)
        }
    
    def explain_prediction(self, wafer_map: np.ndarray) -> str:
        """
        Get human-readable explanation for prediction
        
        Args:
            wafer_map: 2D numpy array
            
        Returns:
            Explanation string
        """
        result = self.predict(wafer_map)
        
        explanation = f"""
========================================
PREDICTION EXPLANATION
========================================

Predicted Defect Type: {result['predicted_class']}
Confidence: {result['confidence']*100:.2f}%

Top 3 Predictions:
"""
        for i, pred in enumerate(result['top_3_predictions'], 1):
            explanation += f"  {i}. {pred['class']:12s} - {pred['confidence']*100:.2f}%\n"
        
        explanation += "\nKey Features:\n"
        
        # Show most important features
        features = result['features']
        sorted_features = sorted(features.items(), key=lambda x: abs(x[1]), reverse=True)
        
        for name, value in sorted_features[:5]:
            explanation += f"  • {name:30s}: {value:.4f}\n"
        
        # Add interpretation
        explanation += "\nInterpretation:\n"
        
        center_defects = features['Center_Defects']
        edge_defects = features['Edge_Defects']
        total_defects = features['Total_Defect_Count']
        
        if total_defects > 1000:
            explanation += "  → High defect density detected\n"
        
        if center_defects > edge_defects * 2:
            explanation += "  → Defects concentrated in center region\n"
        elif edge_defects > center_defects * 2:
            explanation += "  → Defects concentrated at edges\n"
        else:
            explanation += "  → Defects distributed across wafer\n"
        
        sym_v = features['Vertical_Symmetry']
        sym_h = features['Horizontal_Symmetry']
        
        if sym_v > 0.8 or sym_h > 0.8:
            explanation += "  → Pattern shows high symmetry\n"
        
        explanation += "\n" + "="*40 + "\n"
        
        return explanation


def load_model(model_name: str = 'randomforest') -> WaferMapClassifier:
    """
    Convenience function to load a specific model
    
    Args:
        model_name: 'randomforest', 'gradientboosting', 'svm', or 'decisiontree'
        
    Returns:
        Classifier instance
    """
    model_path = Path(__file__).parent.parent / f'data/models/{model_name}_model.pkl'
    return WaferMapClassifier(model_path)


# Example usage
if __name__ == "__main__":
    import sys
    import pandas.core.indexes
    sys.modules['pandas.indexes'] = pandas.core.indexes
    
    print("="*70)
    print("PRODUCTION WAFER MAP CLASSIFIER - EXAMPLE")
    print("="*70)
    print()
    
    # Load classifier
    classifier = WaferMapClassifier()
    print()
    
    # Load a sample wafer map from the dataset
    print("Loading sample wafer maps from dataset...")
    data_file = Path(__file__).parent.parent / 'data/raw/LSWMD.pkl'
    
    if data_file.exists():
        with open(data_file, 'rb') as f:
            df = pickle.load(f, encoding='latin1')
        
        # Get a few samples
        print(f"Testing on samples from dataset...")
        print()
        
        for i in range(3):
            sample_idx = np.random.randint(0, len(df))
            wafer_map = df.iloc[sample_idx]['waferMap']
            
            print(f"\n--- Sample {i+1} ---")
            print(f"Wafer map shape: {wafer_map.shape}")
            
            # Make prediction
            result = classifier.predict(wafer_map)
            
            print(f"\nPrediction: {result['predicted_class']}")
            print(f"Confidence: {result['confidence']*100:.2f}%")
            print(f"\nTop 3 predictions:")
            for j, pred in enumerate(result['top_3_predictions'], 1):
                print(f"  {j}. {pred['class']:12s} - {pred['confidence']*100:.2f}%")
            
            print("\n" + "="*70)
    
    else:
        print("Dataset not found. Showing API usage example instead:")
        print()
        print("# Create a dummy wafer map for demonstration")
        print("wafer_map = np.random.rand(96, 96)")
        print()
        print("# Make prediction")
        print("result = classifier.predict(wafer_map)")
        print("print(result['predicted_class'])")
        print("print(result['confidence'])")
        print()
        print("# Get explanation")
        print("explanation = classifier.explain_prediction(wafer_map)")
        print("print(explanation)")

