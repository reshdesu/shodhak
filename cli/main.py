#!/usr/bin/env python3
"""
Shodhak - Main CLI Interface
Wafer Map Defect Pattern Analysis

Usage:
    python shodhak.py discover     - Discover patterns (OPTICS)
    python shodhak.py classify     - Train classical ML classifiers
    python shodhak.py deep         - Train deep learning model
    python shodhak.py evaluate     - Comprehensive evaluation
    python shodhak.py predict      - Predict on new wafer
    python shodhak.py preprocess   - Preprocess dataset
"""

import sys
import argparse
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / 'src'))


def cmd_discover(args):
    """Run pattern discovery"""
    print("Running OPTICS pattern discovery...")
    from pattern_discovery import main as discovery_main
    discovery_main()


def cmd_classify(args):
    """Train classical ML models"""
    print("Training classical ML models...")
    from train_classical import main as train_main
    train_main()


def cmd_deep(args):
    """Train deep learning model"""
    print("Training deep learning model...")
    from train import train_model
    train_model(args.config)


def cmd_evaluate(args):
    """Run comprehensive evaluation"""
    print("Running comprehensive evaluation...")
    from comprehensive_evaluation import main as eval_main
    eval_main()


def cmd_predict(args):
    """Predict on new wafer"""
    print("Running prediction...")
    from predict import main as predict_main
    predict_main()


def cmd_preprocess(args):
    """Preprocess dataset"""
    print("Preprocessing dataset...")
    from preprocess import preprocess_data
    
    if args.max_samples:
        import data_loader
        original_func = data_loader.extract_wafer_maps_and_labels
        def quick_extract(*args_inner, **kwargs_inner):
            kwargs_inner['max_samples'] = args.max_samples
            return original_func(*args_inner, **kwargs_inner)
        data_loader.extract_wafer_maps_and_labels = quick_extract
    
    preprocess_data(args.config)


def main():
    parser = argparse.ArgumentParser(
        description='Shodhak - Wafer Map Defect Pattern Analysis',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python shodhak.py preprocess --max-samples 10000    # Quick test
  python shodhak.py discover                          # Find patterns
  python shodhak.py classify                          # Train classifiers
  python shodhak.py evaluate                          # Full evaluation

For more help: python shodhak.py <command> --help
        """
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Command to run')
    
    # Preprocess command
    preprocess_parser = subparsers.add_parser('preprocess', help='Preprocess dataset')
    preprocess_parser.add_argument('--config', default='config.yaml', help='Config file')
    preprocess_parser.add_argument('--max-samples', type=int, help='Max samples for quick test')
    preprocess_parser.set_defaults(func=cmd_preprocess)
    
    # Discover command
    discover_parser = subparsers.add_parser('discover', help='Discover patterns with OPTICS')
    discover_parser.set_defaults(func=cmd_discover)
    
    # Classify command
    classify_parser = subparsers.add_parser('classify', help='Train classical ML models')
    classify_parser.set_defaults(func=cmd_classify)
    
    # Deep learning command
    deep_parser = subparsers.add_parser('deep', help='Train deep learning model')
    deep_parser.add_argument('--config', default='config.yaml', help='Config file')
    deep_parser.set_defaults(func=cmd_deep)
    
    # Evaluate command
    eval_parser = subparsers.add_parser('evaluate', help='Comprehensive evaluation')
    eval_parser.set_defaults(func=cmd_evaluate)
    
    # Predict command
    predict_parser = subparsers.add_parser('predict', help='Predict on new wafer')
    predict_parser.set_defaults(func=cmd_predict)
    
    # Parse arguments
    args = parser.parse_args()
    
    if not args.command:
        parser.print_help()
        sys.exit(1)
    
    # Run command
    args.func(args)


if __name__ == "__main__":
    main()

