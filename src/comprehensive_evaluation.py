"""
Comprehensive Model Evaluation with Best Practices
- Stratified cross-validation
- Multiple metrics (F1, Precision, Recall, Accuracy)
- Statistical significance testing
- Per-class performance analysis
"""

import numpy as np
import pickle
from pathlib import Path
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.metrics import (
    f1_score, precision_score, recall_score, accuracy_score,
    classification_report, make_scorer
)
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
import pandas as pd
from scipy import stats

from classical_models import extract_features_from_dataset
from data_loader import get_class_names


def load_data():
    """Load preprocessed data"""
    processed_path = Path(__file__).parent.parent / 'data/processed/preprocessed_data.pkl'
    
    with open(processed_path, 'rb') as f:
        data = pickle.load(f)
    
    return data


def get_models():
    """Get models to evaluate with optimized hyperparameters"""
    return {
        'RandomForest': RandomForestClassifier(
            n_estimators=200,
            max_depth=20,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1,
            class_weight='balanced'
        ),
        'GradientBoosting': GradientBoostingClassifier(
            n_estimators=200,
            max_depth=5,
            learning_rate=0.1,
            random_state=42
        ),
        'SVM': SVC(
            kernel='rbf',
            C=10,
            gamma='scale',
            random_state=42,
            class_weight='balanced'
        ),
        'DecisionTree': DecisionTreeClassifier(
            max_depth=15,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
            class_weight='balanced'
        )
    }


def cross_validate_model(model, X, y, cv=5):
    """
    Perform stratified cross-validation with multiple metrics
    
    Returns metrics: F1, Precision, Recall, Accuracy with mean and std
    """
    scoring = {
        'f1_weighted': make_scorer(f1_score, average='weighted'),
        'f1_macro': make_scorer(f1_score, average='macro'),
        'precision_weighted': make_scorer(precision_score, average='weighted', zero_division=0),
        'recall_weighted': make_scorer(recall_score, average='weighted', zero_division=0),
        'accuracy': make_scorer(accuracy_score)
    }
    
    skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)
    
    results = cross_validate(
        model, X, y,
        cv=skf,
        scoring=scoring,
        return_train_score=False,
        n_jobs=-1
    )
    
    return results


def evaluate_per_class_performance(model, X, y):
    """Evaluate per-class performance"""
    from sklearn.model_selection import train_test_split
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    
    class_names = get_class_names()
    report = classification_report(
        y_test, y_pred,
        target_names=class_names,
        output_dict=True,
        zero_division=0
    )
    
    return report


def compare_models_statistical(results_dict):
    """
    Perform statistical significance testing between models
    Using paired t-test on cross-validation scores
    """
    model_names = list(results_dict.keys())
    n_models = len(model_names)
    
    # Create comparison matrix
    comparisons = []
    
    for i in range(n_models):
        for j in range(i+1, n_models):
            model1 = model_names[i]
            model2 = model_names[j]
            
            scores1 = results_dict[model1]['test_f1_weighted']
            scores2 = results_dict[model2]['test_f1_weighted']
            
            # Paired t-test
            t_stat, p_value = stats.ttest_rel(scores1, scores2)
            
            comparisons.append({
                'model1': model1,
                'model2': model2,
                'mean_diff': scores1.mean() - scores2.mean(),
                't_statistic': t_stat,
                'p_value': p_value,
                'significant': p_value < 0.05
            })
    
    return comparisons


def main():
    print("="*80)
    print("COMPREHENSIVE MODEL EVALUATION WITH BEST PRACTICES")
    print("="*80)
    print("\nMethodology:")
    print("- Stratified 5-fold cross-validation")
    print("- Multiple metrics: F1 (weighted & macro), Precision, Recall, Accuracy")
    print("- Statistical significance testing (paired t-test)")
    print("- Per-class performance analysis")
    print("- Optimized hyperparameters")
    print("="*80)
    
    # Load data
    print("\nLoading preprocessed data...")
    data = load_data()
    
    # Combine train and validation for proper cross-validation
    X_train = np.vstack([data['X_train'], data['X_val']])
    y_train = np.concatenate([data['y_train'], data['y_val']])
    X_test = data['X_test']
    y_test = data['y_test']
    
    print(f"Training data: {len(X_train)} samples")
    print(f"Test data: {len(X_test)} samples")
    
    # Extract features
    print("\nExtracting spatial features...")
    X_train_features = extract_features_from_dataset(X_train)
    X_test_features = extract_features_from_dataset(X_test)
    
    print(f"Feature matrix shape: {X_train_features.shape}")
    
    # Get models
    models = get_models()
    
    print("\n" + "="*80)
    print("CROSS-VALIDATION RESULTS (5-Fold Stratified)")
    print("="*80)
    
    cv_results = {}
    
    for name, model in models.items():
        print(f"\nEvaluating {name}...")
        results = cross_validate_model(model, X_train_features, y_train, cv=5)
        cv_results[name] = results
        
        print(f"\n{name} Results:")
        print(f"  F1 Score (Weighted): {results['test_f1_weighted'].mean():.4f} (+/- {results['test_f1_weighted'].std():.4f})")
        print(f"  F1 Score (Macro):    {results['test_f1_macro'].mean():.4f} (+/- {results['test_f1_macro'].std():.4f})")
        print(f"  Precision:           {results['test_precision_weighted'].mean():.4f} (+/- {results['test_precision_weighted'].std():.4f})")
        print(f"  Recall:              {results['test_recall_weighted'].mean():.4f} (+/- {results['test_recall_weighted'].std():.4f})")
        print(f"  Accuracy:            {results['test_accuracy'].mean():.4f} (+/- {results['test_accuracy'].std():.4f})")
    
    # Statistical comparison
    print("\n" + "="*80)
    print("STATISTICAL SIGNIFICANCE TESTING (Paired t-test)")
    print("="*80)
    
    comparisons = compare_models_statistical(cv_results)
    
    for comp in comparisons:
        sig_mark = "***" if comp['significant'] else "n.s."
        print(f"\n{comp['model1']} vs {comp['model2']}:")
        print(f"  Mean F1 difference: {comp['mean_diff']:.4f}")
        print(f"  p-value: {comp['p_value']:.4f} {sig_mark}")
        if comp['significant']:
            winner = comp['model1'] if comp['mean_diff'] > 0 else comp['model2']
            print(f"  Result: {winner} is significantly better")
        else:
            print(f"  Result: No significant difference")
    
    # Test set evaluation
    print("\n" + "="*80)
    print("FINAL TEST SET EVALUATION")
    print("="*80)
    
    test_results = []
    
    for name, model in models.items():
        print(f"\nTraining final {name} model...")
        model.fit(X_train_features, y_train)
        y_pred = model.predict(X_test_features)
        
        # Calculate all metrics
        f1_weighted = f1_score(y_test, y_pred, average='weighted')
        f1_macro = f1_score(y_test, y_pred, average='macro')
        precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
        recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
        accuracy = accuracy_score(y_test, y_pred)
        
        test_results.append({
            'Model': name,
            'F1_Weighted': f1_weighted,
            'F1_Macro': f1_macro,
            'Precision': precision,
            'Recall': recall,
            'Accuracy': accuracy
        })
        
        print(f"{name} Test Set Results:")
        print(f"  F1 Score (Weighted): {f1_weighted:.4f} ({f1_weighted*100:.2f}%)")
        print(f"  F1 Score (Macro):    {f1_macro:.4f} ({f1_macro*100:.2f}%)")
        print(f"  Precision:           {precision:.4f} ({precision*100:.2f}%)")
        print(f"  Recall:              {recall:.4f} ({recall*100:.2f}%)")
        print(f"  Accuracy:            {accuracy:.4f} ({accuracy*100:.2f}%)")
    
    # Create summary table
    print("\n" + "="*80)
    print("SUMMARY TABLE")
    print("="*80)
    
    df_results = pd.DataFrame(test_results)
    df_results = df_results.sort_values('F1_Weighted', ascending=False)
    
    print("\nTest Set Performance (sorted by F1 Weighted):")
    print(df_results.to_string(index=False, float_format='%.4f'))
    
    # Per-class performance for best model
    best_model_name = df_results.iloc[0]['Model']
    best_model = models[best_model_name]
    
    print("\n" + "="*80)
    print(f"PER-CLASS PERFORMANCE - {best_model_name} (Best Model)")
    print("="*80)
    
    best_model.fit(X_train_features, y_train)
    y_pred = best_model.predict(X_test_features)
    
    class_names = get_class_names()
    report = classification_report(
        y_test, y_pred,
        target_names=class_names,
        digits=4,
        zero_division=0
    )
    print("\n" + report)
    
    # Save results
    output_dir = Path(__file__).parent.parent / 'data/models/evaluation'
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Save detailed report
    report_file = output_dir / 'comprehensive_evaluation_report.txt'
    with open(report_file, 'w') as f:
        f.write("="*80 + "\n")
        f.write("COMPREHENSIVE MODEL EVALUATION REPORT\n")
        f.write("="*80 + "\n\n")
        f.write("Methodology:\n")
        f.write("- Stratified 5-fold cross-validation\n")
        f.write("- Multiple metrics evaluation\n")
        f.write("- Statistical significance testing\n")
        f.write("- Optimized hyperparameters\n\n")
        f.write("="*80 + "\n")
        f.write("TEST SET RESULTS\n")
        f.write("="*80 + "\n\n")
        f.write(df_results.to_string(index=False, float_format='%.4f'))
        f.write("\n\n" + "="*80 + "\n")
        f.write(f"BEST MODEL: {best_model_name}\n")
        f.write("="*80 + "\n\n")
        f.write("Per-Class Performance:\n")
        f.write(report)
    
    print(f"\nSaved detailed report to: {report_file}")
    
    # Save models
    for name, model in models.items():
        model_file = output_dir / f'{name.lower()}_final.pkl'
        with open(model_file, 'wb') as f:
            pickle.dump(model, f)
    
    print(f"Saved all models to: {output_dir}")
    
    print("\n" + "="*80)
    print("EVALUATION COMPLETE")
    print("="*80)
    print(f"\nBest Model: {best_model_name}")
    print(f"F1 Score (Weighted): {df_results.iloc[0]['F1_Weighted']:.4f}")
    print(f"F1 Score (Macro): {df_results.iloc[0]['F1_Macro']:.4f}")
    print("="*80)


if __name__ == "__main__":
    main()

