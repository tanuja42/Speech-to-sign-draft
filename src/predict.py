"""
Training Script for Speech-to-Sign Language Translation Model
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow import keras
import json

from model import build_res_bilstm_am_model, ModelTrainer


def load_data(features_path, labels_path):
    """
    Load preprocessed features and labels
    
    Args:
        features_path: Path to features file
        labels_path: Path to labels file
        
    Returns:
        Features and labels arrays
    """
    print("Loading data...")
    features = np.load(features_path)
    labels = np.load(labels_path, allow_pickle=True)
    
    print(f"Features shape: {features.shape}")
    print(f"Number of samples: {len(labels)}")
    
    return features, labels


def prepare_data(features, labels, test_size=0.25, val_size=0.15):
    """
    Prepare data for training
    
    Args:
        features: Feature array
        labels: Label array
        test_size: Proportion of test set
        val_size: Proportion of validation set (from training set)
        
    Returns:
        Training, validation, and test sets with label encoder
    """
    print("\nPreparing data...")
    
    # Encode labels
    label_encoder = LabelEncoder()
    encoded_labels = label_encoder.fit_transform(labels)
    
    print(f"Number of unique classes: {len(label_encoder.classes_)}")
    print(f"Classes: {label_encoder.classes_}")
    
    # Split into train+val and test
    X_temp, X_test, y_temp, y_test = train_test_split(
        features, encoded_labels, 
        test_size=test_size, 
        random_state=42, 
        stratify=encoded_labels
    )
    
    # Split train+val into train and val
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp,
        test_size=val_size,
        random_state=42,
        stratify=y_temp
    )
    
    print(f"\nTraining set: {X_train.shape[0]} samples")
    print(f"Validation set: {X_val.shape[0]} samples")
    print(f"Test set: {X_test.shape[0]} samples")
    
    return (X_train, y_train), (X_val, y_val), (X_test, y_test), label_encoder


def plot_training_history(history, save_path='models/training_history.png'):
    """
    Plot training history
    
    Args:
        history: Keras training history
        save_path: Path to save the plot
    """
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    
    # Plot accuracy
    axes[0].plot(history.history['accuracy'], label='Train Accuracy')
    axes[0].plot(history.history['val_accuracy'], label='Val Accuracy')
    axes[0].set_title('Model Accuracy')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Accuracy')
    axes[0].legend()
    axes[0].grid(True)
    
    # Plot loss
    axes[1].plot(history.history['loss'], label='Train Loss')
    axes[1].plot(history.history['val_loss'], label='Val Loss')
    axes[1].set_title('Model Loss')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Loss')
    axes[1].legend()
    axes[1].grid(True)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"\nTraining history plot saved to {save_path}")
    plt.close()


def save_model_info(model, label_encoder, save_dir='models/saved_models'):
    """
    Save model information and label encoder
    
    Args:
        model: Trained Keras model
        label_encoder: Fitted label encoder
        save_dir: Directory to save files
    """
    os.makedirs(save_dir, exist_ok=True)
    
    # Save label encoder
    label_mapping = {
        'classes': label_encoder.classes_.tolist(),
        'encoding': {label: int(idx) for idx, label in enumerate(label_encoder.classes_)}
    }
    
    with open(os.path.join(save_dir, 'label_mapping.json'), 'w') as f:
        json.dump(label_mapping, f, indent=4)
    
    print(f"\nLabel mapping saved to {save_dir}/label_mapping.json")
    
    # Save model architecture
    model_json = model.to_json()
    with open(os.path.join(save_dir, 'model_architecture.json'), 'w') as f:
        f.write(model_json)
    
    print(f"Model architecture saved to {save_dir}/model_architecture.json")


def train_model(
    features_path='data/processed/features.npy',
    labels_path='data/processed/labels.npy',
    model_save_dir='models/saved_models',
    epochs=50,
    batch_size=32,
    learning_rate=0.001
):
    """
    Complete training pipeline
    
    Args:
        features_path: Path to features
        labels_path: Path to labels
        model_save_dir: Directory to save model
        epochs: Number of training epochs
        batch_size: Batch size
        learning_rate: Learning rate
    """
    # Create save directory
    os.makedirs(model_save_dir, exist_ok=True)
    
    # Load data
    features, labels = load_data(features_path, labels_path)
    
    # Prepare data
    (X_train, y_train), (X_val, y_val), (X_test, y_test), label_encoder = prepare_data(
        features, labels
    )
    
    # Build model
    print("\nBuilding model...")
    input_shape = (X_train.shape[1], X_train.shape[2])
    num_classes = len(label_encoder.classes_)
    
    model = build_res_bilstm_am_model(
        input_shape=input_shape,
        num_classes=num_classes,
        lstm_units=[128, 128, 64],
        attention_units=128,
        dropout_rate=0.3,
        learning_rate=learning_rate
    )
    
    print("\nModel Summary:")
    model.summary()
    
    # Train model
    print("\nStarting training...")
    trainer = ModelTrainer(model, model_save_path=model_save_dir)
    
    history = trainer.train(
        X_train, y_train,
        X_val, y_val,
        epochs=epochs,
        batch_size=batch_size
    )
    
    # Plot training history
    plot_training_history(history, save_path=os.path.join(model_save_dir, 'training_history.png'))
    
    # Evaluate on test set
    print("\nEvaluating on test set...")
    test_results = trainer.evaluate(X_test, y_test)
    
    # Save model and info
    print("\nSaving model...")
    model.save(os.path.join(model_save_dir, 'final_model.h5'))
    save_model_info(model, label_encoder, model_save_dir)
    
    # Save test results
    results_dict = {
        'test_loss': float(test_results[0]),
        'test_accuracy': float(test_results[1]),
        'num_classes': num_classes,
        'training_epochs': len(history.history['loss']),
        'final_train_accuracy': float(history.history['accuracy'][-1]),
        'final_val_accuracy': float(history.history['val_accuracy'][-1])
    }
    
    with open(os.path.join(model_save_dir, 'test_results.json'), 'w') as f:
        json.dump(results_dict, f, indent=4)
    
    print("\n" + "="*50)
    print("TRAINING COMPLETE")
    print("="*50)
    print(f"Final Test Accuracy: {test_results[1]*100:.2f}%")
    print(f"Models saved to: {model_save_dir}")
    
    return model, label_encoder, history


if __name__ == "__main__":
    # Run training
    model, label_encoder, history = train_model(
        features_path='data/processed/features.npy',
        labels_path='data/processed/labels.npy',
        model_save_dir='models/saved_models',
        epochs=50,
        batch_size=32,
        learning_rate=0.001
    )