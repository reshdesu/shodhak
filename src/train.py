"""
Training script for Wafer Map Classification
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
import numpy as np
import yaml
import pickle
from pathlib import Path
from tqdm import tqdm
import json

from data_loader import WaferMapDataset, create_data_loaders
from models import get_model


def load_config(config_path='../config.yaml'):
    """Load configuration from YAML file"""
    # Handle both relative paths from src/ and project root
    from pathlib import Path
    config_file = Path(config_path)
    if not config_file.exists():
        config_file = Path(__file__).parent.parent / 'config.yaml'
    
    with open(config_file, 'r') as f:
        config = yaml.safe_load(f)
    return config


def load_preprocessed_data(processed_path):
    """Load preprocessed data"""
    data_file = Path(processed_path) / 'preprocessed_data.pkl'
    
    if not data_file.exists():
        raise FileNotFoundError(
            f"Preprocessed data not found at {data_file}. "
            "Please run preprocess.py first."
        )
    
    with open(data_file, 'rb') as f:
        data = pickle.load(f)
    
    return data


def calculate_class_weights(labels, num_classes):
    """Calculate class weights for imbalanced dataset"""
    class_counts = np.bincount(labels, minlength=num_classes)
    total = len(labels)
    weights = total / (num_classes * class_counts + 1e-6)
    return torch.FloatTensor(weights)


def train_epoch(model, train_loader, criterion, optimizer, device):
    """Train for one epoch"""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    pbar = tqdm(train_loader, desc='Training')
    for inputs, labels in pbar:
        inputs, labels = inputs.to(device), labels.to(device)
        
        # Zero gradients
        optimizer.zero_grad()
        
        # Forward pass
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        # Statistics
        running_loss += loss.item() * inputs.size(0)
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
        
        # Update progress bar
        pbar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'acc': f'{100.*correct/total:.2f}%'
        })
    
    epoch_loss = running_loss / total
    epoch_acc = 100. * correct / total
    
    return epoch_loss, epoch_acc


def validate(model, val_loader, criterion, device):
    """Validate the model"""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():
        pbar = tqdm(val_loader, desc='Validation')
        for inputs, labels in pbar:
            inputs, labels = inputs.to(device), labels.to(device)
            
            # Forward pass
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            
            # Statistics
            running_loss += loss.item() * inputs.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            # Update progress bar
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'acc': f'{100.*correct/total:.2f}%'
            })
    
    epoch_loss = running_loss / total
    epoch_acc = 100. * correct / total
    
    return epoch_loss, epoch_acc


def train_model(config_path='../config.yaml'):
    """Main training function"""
    
    # Load configuration
    config = load_config(config_path)
    
    # Extract parameters
    project_root = Path(__file__).parent.parent
    processed_path = str(project_root / config['data']['processed_path'])
    models_path = str(project_root / config['data']['models_path'])
    model_name = config['model']['name']
    num_classes = config['model']['num_classes']
    dropout = config['model']['dropout']
    batch_size = config['training']['batch_size']
    num_epochs = config['training']['num_epochs']
    learning_rate = config['training']['learning_rate']
    weight_decay = config['training']['weight_decay']
    patience = config['training']['patience']
    early_stopping_patience = config['training']['early_stopping_patience']
    num_workers = config['training']['num_workers']
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create models directory
    Path(models_path).mkdir(parents=True, exist_ok=True)
    
    print("="*50)
    print("WM-811K Wafer Map Classification - Training")
    print("="*50)
    
    # Load preprocessed data
    print("\nLoading preprocessed data...")
    data = load_preprocessed_data(processed_path)
    
    X_train = data['X_train']
    y_train = data['y_train']
    X_val = data['X_val']
    y_val = data['y_val']
    X_test = data['X_test']
    y_test = data['y_test']
    
    print(f"Train samples: {len(X_train)}")
    print(f"Val samples: {len(X_val)}")
    print(f"Test samples: {len(X_test)}")
    
    # Create datasets
    train_dataset = WaferMapDataset(X_train, y_train)
    val_dataset = WaferMapDataset(X_val, y_val)
    test_dataset = WaferMapDataset(X_test, y_test)
    
    # Create data loaders
    train_loader, val_loader, test_loader = create_data_loaders(
        train_dataset, val_dataset, test_dataset,
        batch_size=batch_size,
        num_workers=num_workers
    )
    
    # Calculate class weights for imbalanced dataset
    class_weights = calculate_class_weights(y_train, num_classes)
    class_weights = class_weights.to(device)
    print(f"\nClass weights: {class_weights.cpu().numpy()}")
    
    # Create model
    print(f"\nCreating model: {model_name}")
    model = get_model(model_name, num_classes=num_classes, dropout=dropout)
    model = model.to(device)
    
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Number of trainable parameters: {num_params:,}")
    
    # Loss function and optimizer
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=patience)
    
    # Training loop
    print("\nStarting training...")
    print("="*50)
    
    best_val_loss = float('inf')
    best_val_acc = 0.0
    epochs_no_improve = 0
    history = {
        'train_loss': [],
        'train_acc': [],
        'val_loss': [],
        'val_acc': []
    }
    
    for epoch in range(num_epochs):
        print(f"\nEpoch {epoch+1}/{num_epochs}")
        print("-"*50)
        
        # Train
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        
        # Validate
        val_loss, val_acc = validate(model, val_loader, criterion, device)
        
        # Learning rate scheduling
        scheduler.step(val_loss)
        
        # Save history
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        
        # Print epoch summary
        print(f"\nEpoch {epoch+1} Summary:")
        print(f"  Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
        print(f"  Val Loss:   {val_loss:.4f} | Val Acc:   {val_acc:.2f}%")
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_val_loss = val_loss
            epochs_no_improve = 0
            
            best_model_path = Path(models_path) / 'best_model.pth'
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
                'val_acc': val_acc,
            }, best_model_path)
            print(f"  ✓ Saved best model (val_acc: {val_acc:.2f}%)")
        else:
            epochs_no_improve += 1
        
        # Early stopping
        if epochs_no_improve >= early_stopping_patience:
            print(f"\nEarly stopping triggered after {epoch+1} epochs")
            break
    
    # Save final model
    final_model_path = Path(models_path) / 'final_model.pth'
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'val_loss': val_loss,
        'val_acc': val_acc,
    }, final_model_path)
    
    # Save training history
    history_path = Path(models_path) / 'training_history.json'
    with open(history_path, 'w') as f:
        json.dump(history, f, indent=2)
    
    print("\n" + "="*50)
    print("Training Complete!")
    print("="*50)
    print(f"Best validation accuracy: {best_val_acc:.2f}%")
    print(f"Best validation loss: {best_val_loss:.4f}")
    print(f"Best model saved to: {best_model_path}")
    print(f"Final model saved to: {final_model_path}")
    print(f"Training history saved to: {history_path}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description='Train Wafer Map Classification Model')
    parser.add_argument('--config', type=str, default='../config.yaml',
                       help='Path to config file')
    args = parser.parse_args()
    train_model(args.config)


