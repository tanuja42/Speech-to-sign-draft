"""
Main Script for Speech-to-Sign Language Translation System
Complete Pipeline Execution
"""

import os
import sys
import argparse
from pathlib import Path


def setup_directories():
    """Create necessary directories"""
    directories = [
        'data/audio',
        'data/gifs',
        'data/processed',
        'models/saved_models',
        'notebooks'
    ]
    
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
        print(f"Created/verified directory: {directory}")


def download_sample_data():
    """Download or prepare sample data"""
    print("\n" + "="*50)
    print("SAMPLE DATA PREPARATION")
    print("="*50)
    print("\nPlease download the Free Spoken Digit Dataset from:")
    print("https://www.kaggle.com/datasets/joserzapata/free-spoken-digit-dataset-fsdd")
    print("\nExtract the audio files to: data/audio/")
    print("\nFor GIF files, you need to manually collect ISL GIF animations")
    print("and place them in: data/gifs/")
    print("Name format: <label>.gif (e.g., hello.gif, thankyou.gif)")


def run_preprocessing():
    """Run data preprocessing"""
    print("\n" + "="*50)
    print("STEP 1: DATA PREPROCESSING")
    print("="*50)
    
    from src.data_preprocessing import create_dataset_from_folder
    
    audio_folder = 'data/audio'
    
    if not os.path.exists(audio_folder) or not os.listdir(audio_folder):
        print(f"\nError: No audio files found in {audio_folder}")
        print("Please add audio files first.")
        return False
    
    dataset = create_dataset_from_folder(
        audio_folder=audio_folder,
        output_folder='data/processed'
    )
    
    print(f"\nPreprocessing complete!")
    print(f"Total samples: {len(dataset['audio'])}")
    
    return True


def run_feature_extraction():
    """Run feature extraction"""
    print("\n" + "="*50)
    print("STEP 2: FEATURE EXTRACTION")
    print("="*50)
    
    import numpy as np
    from src.feature_extraction import extract_features_from_dataset
    
    audio_data_path = 'data/processed/audio_data.npy'
    
    if not os.path.exists(audio_data_path):
        print(f"\nError: {audio_data_path} not found")
        print("Please run preprocessing first.")
        return False
    
    audio_data = np.load(audio_data_path)
    
    features = extract_features_from_dataset(
        audio_data=audio_data,
        max_length=100,
        save_path='data/processed/features.npy'
    )
    
    print(f"\nFeature extraction complete!")
    print(f"Feature shape: {features.shape}")
    
    return True


def run_training(epochs=50, batch_size=32):
    """Run model training"""
    print("\n" + "="*50)
    print("STEP 3: MODEL TRAINING")
    print("="*50)
    
    from src.train import train_model
    
    features_path = 'data/processed/features.npy'
    labels_path = 'data/processed/labels.npy'
    
    if not os.path.exists(features_path) or not os.path.exists(labels_path):
        print("\nError: Features or labels not found")
        print("Please run preprocessing and feature extraction first.")
        return False
    
    model, label_encoder, history = train_model(
        features_path=features_path,
        labels_path=labels_path,
        model_save_dir='models/saved_models',
        epochs=epochs,
        batch_size=batch_size
    )
    
    print("\nTraining complete!")
    return True


def run_gui():
    """Launch GUI application"""
    print("\n" + "="*50)
    print("LAUNCHING GUI APPLICATION")
    print("="*50)
    
    from src.gui import main as gui_main
    
    model_path = 'models/saved_models/best_model.h5'
    
    if not os.path.exists(model_path):
        print("\nError: Trained model not found")
        print("Please run training first.")
        return False
    
    gui_main()
    return True


def run_single_prediction(audio_path):
    """Run prediction on single audio file"""
    print("\n" + "="*50)
    print("SINGLE FILE PREDICTION")
    print("="*50)
    
    from src.predict import SignLanguagePredictor
    
    if not os.path.exists(audio_path):
        print(f"\nError: Audio file {audio_path} not found")
        return False
    
    predictor = SignLanguagePredictor(
        model_path='models/saved_models/best_model.h5',
        label_mapping_path='models/saved_models/label_mapping.json',
        gif_folder='data/gifs'
    )
    
    result = predictor.predict_and_match_gif(audio_path)
    
    print("\nPrediction Results:")
    print(f"Status: {result['status']}")
    
    if result['status'] == 'success':
        print(f"Predicted Label: {result['predicted_label']}")
        print(f"\nTop 3 Predictions:")
        for label, conf in result['top_predictions']:
            print(f"  {label}: {conf*100:.2f}%")
        print(f"\nGIF Found: {result['gif_found']}")
        if result['gif_found']:
            print(f"GIF Path: {result['gif_path']}")
    
    return True


def main():
    """Main execution function"""
    parser = argparse.ArgumentParser(
        description='Telugu Speech to ISL Translation System'
    )
    
    parser.add_argument(
        '--mode',
        type=str,
        choices=['setup', 'preprocess', 'extract', 'train', 'gui', 'predict', 'full'],
        default='gui',
        help='Execution mode'
    )
    
    parser.add_argument(
        '--audio',
        type=str,
        help='Path to audio file for prediction'
    )
    
    parser.add_argument(
        '--epochs',
        type=int,
        default=50,
        help='Number of training epochs'
    )
    
    parser.add_argument(
        '--batch_size',
        type=int,
        default=32,
        help='Batch size for training'
    )
    
    args = parser.parse_args()
    
    print("="*60)
    print("TELUGU SPEECH TO ISL TRANSLATION SYSTEM")
    print("="*60)
    
    if args.mode == 'setup':
        setup_directories()
        download_sample_data()
    
    elif args.mode == 'preprocess':
        setup_directories()
        run_preprocessing()
    
    elif args.mode == 'extract':
        run_feature_extraction()
    
    elif args.mode == 'train':
        run_training(epochs=args.epochs, batch_size=args.batch_size)
    
    elif args.mode == 'gui':
        run_gui()
    
    elif args.mode == 'predict':
        if not args.audio:
            print("Error: Please provide --audio argument")
            return
        run_single_prediction(args.audio)
    
    elif args.mode == 'full':
        # Run complete pipeline
        print("\nRunning complete pipeline...")
        setup_directories()
        
        if run_preprocessing():
            if run_feature_extraction():
                if run_training(epochs=args.epochs, batch_size=args.batch_size):
                    print("\n" + "="*60)
                    print("PIPELINE COMPLETE!")
                    print("="*60)
                    print("\nYou can now run the GUI with: python main.py --mode gui")


if __name__ == "__main__":
    main()