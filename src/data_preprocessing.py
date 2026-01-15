"""
Data Preprocessing Module for Speech-to-Sign Language Translation
"""

import os
import numpy as np
import librosa
import soundfile as sf
from scipy.io import wavfile
import warnings
warnings.filterwarnings('ignore')

class AudioPreprocessor:
    """
    Handles audio preprocessing including loading, normalization, and segmentation
    """
    
    def __init__(self, sample_rate=16000, duration=3.0):
        """
        Initialize the audio preprocessor
        
        Args:
            sample_rate: Target sample rate for audio
            duration: Fixed duration for audio clips (in seconds)
        """
        self.sample_rate = sample_rate
        self.duration = duration
        self.target_length = int(sample_rate * duration)
    
    def load_audio(self, file_path):
        """
        Load audio file and convert to target sample rate
        
        Args:
            file_path: Path to audio file
            
        Returns:
            audio: Numpy array of audio samples
            sr: Sample rate
        """
        try:
            audio, sr = librosa.load(file_path, sr=self.sample_rate, mono=True)
            return audio, sr
        except Exception as e:
            print(f"Error loading audio file {file_path}: {str(e)}")
            return None, None
    
    def normalize_audio(self, audio):
        """
        Normalize audio to [-1, 1] range
        
        Args:
            audio: Input audio array
            
        Returns:
            Normalized audio array
        """
        if audio is None or len(audio) == 0:
            return None
        
        # Remove DC offset
        audio = audio - np.mean(audio)
        
        # Normalize to [-1, 1]
        max_val = np.max(np.abs(audio))
        if max_val > 0:
            audio = audio / max_val
        
        return audio
    
    def pad_or_truncate(self, audio):
        """
        Pad or truncate audio to fixed length
        
        Args:
            audio: Input audio array
            
        Returns:
            Fixed-length audio array
        """
        if len(audio) < self.target_length:
            # Pad with zeros
            padding = self.target_length - len(audio)
            audio = np.pad(audio, (0, padding), mode='constant')
        elif len(audio) > self.target_length:
            # Truncate
            audio = audio[:self.target_length]
        
        return audio
    
    def remove_silence(self, audio, threshold=0.01):
        """
        Remove silence from beginning and end of audio
        
        Args:
            audio: Input audio array
            threshold: Amplitude threshold for silence detection
            
        Returns:
            Audio with silence removed
        """
        # Find non-silent regions
        non_silent = np.abs(audio) > threshold
        
        if not np.any(non_silent):
            return audio
        
        # Find first and last non-silent index
        first_idx = np.argmax(non_silent)
        last_idx = len(audio) - np.argmax(non_silent[::-1]) - 1
        
        return audio[first_idx:last_idx+1]
    
    def preprocess_audio(self, file_path, remove_silence=True):
        """
        Complete preprocessing pipeline for audio
        
        Args:
            file_path: Path to audio file
            remove_silence: Whether to remove silence
            
        Returns:
            Preprocessed audio array
        """
        # Load audio
        audio, sr = self.load_audio(file_path)
        
        if audio is None:
            return None
        
        # Remove silence if requested
        if remove_silence:
            audio = self.remove_silence(audio)
        
        # Normalize
        audio = self.normalize_audio(audio)
        
        # Pad or truncate
        audio = self.pad_or_truncate(audio)
        
        return audio
    
    def save_preprocessed_audio(self, audio, output_path):
        """
        Save preprocessed audio to file
        
        Args:
            audio: Audio array to save
            output_path: Path to save the audio
        """
        sf.write(output_path, audio, self.sample_rate)


def create_dataset_from_folder(audio_folder, labels_file=None, output_folder='data/processed'):
    """
    Create preprocessed dataset from folder of audio files
    
    Args:
        audio_folder: Folder containing audio files
        labels_file: CSV file with audio filenames and labels (optional)
        output_folder: Folder to save preprocessed data
        
    Returns:
        Dictionary with audio data and labels
    """
    preprocessor = AudioPreprocessor()
    
    audio_files = [f for f in os.listdir(audio_folder) if f.endswith(('.wav', '.mp3', '.flac'))]
    
    processed_audio = []
    labels = []
    
    print(f"Processing {len(audio_files)} audio files...")
    
    for i, audio_file in enumerate(audio_files):
        file_path = os.path.join(audio_folder, audio_file)
        
        # Preprocess audio
        audio = preprocessor.preprocess_audio(file_path)
        
        if audio is not None:
            processed_audio.append(audio)
            
            # Extract label from filename (assuming format: label_id.wav)
            label = audio_file.split('_')[0] if '_' in audio_file else audio_file.split('.')[0]
            labels.append(label)
        
        if (i + 1) % 100 == 0:
            print(f"Processed {i + 1}/{len(audio_files)} files")
    
    # Convert to numpy arrays
    processed_audio = np.array(processed_audio)
    
    # Save processed data
    os.makedirs(output_folder, exist_ok=True)
    np.save(os.path.join(output_folder, 'audio_data.npy'), processed_audio)
    np.save(os.path.join(output_folder, 'labels.npy'), np.array(labels))
    
    print(f"Saved {len(processed_audio)} preprocessed audio files")
    
    return {
        'audio': processed_audio,
        'labels': labels
    }


if __name__ == "__main__":
    # Example usage
    audio_folder = "data/audio"
    dataset = create_dataset_from_folder(audio_folder)
    print(f"Dataset shape: {dataset['audio'].shape}")
    print(f"Number of labels: {len(set(dataset['labels']))}")