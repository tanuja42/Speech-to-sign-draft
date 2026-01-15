"""
Feature Extraction Module - Spectral Features and MFCC
"""

import numpy as np
import librosa
import warnings
warnings.filterwarnings('ignore')


class FeatureExtractor:
    """
    Extract audio features including Spectral Features and MFCC
    """
    
    def __init__(self, sample_rate=16000, n_mfcc=13, n_fft=2048, hop_length=512):
        """
        Initialize feature extractor
        
        Args:
            sample_rate: Audio sample rate
            n_mfcc: Number of MFCC coefficients to extract
            n_fft: FFT window size
            hop_length: Number of samples between successive frames
        """
        self.sample_rate = sample_rate
        self.n_mfcc = n_mfcc
        self.n_fft = n_fft
        self.hop_length = hop_length
    
    def extract_spectral_features(self, audio):
        """
        Extract spectral features from audio
        
        Args:
            audio: Audio time series
            
        Returns:
            Dictionary containing various spectral features
        """
        features = {}
        
        # Spectral centroid - center of mass of spectrum
        spectral_centroid = librosa.feature.spectral_centroid(
            y=audio, sr=self.sample_rate, n_fft=self.n_fft, hop_length=self.hop_length
        )[0]
        features['spectral_centroid'] = spectral_centroid
        
        # Spectral rolloff - frequency below which 85% of energy is contained
        spectral_rolloff = librosa.feature.spectral_rolloff(
            y=audio, sr=self.sample_rate, n_fft=self.n_fft, hop_length=self.hop_length
        )[0]
        features['spectral_rolloff'] = spectral_rolloff
        
        # Spectral bandwidth - width of frequency band
        spectral_bandwidth = librosa.feature.spectral_bandwidth(
            y=audio, sr=self.sample_rate, n_fft=self.n_fft, hop_length=self.hop_length
        )[0]
        features['spectral_bandwidth'] = spectral_bandwidth
        
        # Zero crossing rate - rate of sign changes
        zcr = librosa.feature.zero_crossing_rate(
            audio, frame_length=self.n_fft, hop_length=self.hop_length
        )[0]
        features['zero_crossing_rate'] = zcr
        
        # Spectral contrast - difference between peaks and valleys
        spectral_contrast = librosa.feature.spectral_contrast(
            y=audio, sr=self.sample_rate, n_fft=self.n_fft, hop_length=self.hop_length
        )
        features['spectral_contrast'] = spectral_contrast
        
        return features
    
    def extract_mfcc(self, audio):
        """
        Extract MFCC features from audio
        
        Args:
            audio: Audio time series
            
        Returns:
            MFCC features array
        """
        # Extract MFCC
        mfcc = librosa.feature.mfcc(
            y=audio, 
            sr=self.sample_rate, 
            n_mfcc=self.n_mfcc,
            n_fft=self.n_fft,
            hop_length=self.hop_length
        )
        
        # Compute delta features (first derivative)
        mfcc_delta = librosa.feature.delta(mfcc)
        
        # Compute delta-delta features (second derivative)
        mfcc_delta2 = librosa.feature.delta(mfcc, order=2)
        
        # Concatenate all MFCC features
        mfcc_features = np.vstack([mfcc, mfcc_delta, mfcc_delta2])
        
        return mfcc_features
    
    def extract_combined_features(self, audio):
        """
        Extract both spectral and MFCC features
        
        Args:
            audio: Audio time series
            
        Returns:
            Combined feature array
        """
        # Extract spectral features
        spectral_features = self.extract_spectral_features(audio)
        
        # Extract MFCC features
        mfcc_features = self.extract_mfcc(audio)
        
        # Combine spectral features
        spectral_combined = np.vstack([
            spectral_features['spectral_centroid'],
            spectral_features['spectral_rolloff'],
            spectral_features['spectral_bandwidth'],
            spectral_features['zero_crossing_rate'],
            spectral_features['spectral_contrast']
        ])
        
        # Ensure same time dimension
        min_time_steps = min(spectral_combined.shape[1], mfcc_features.shape[1])
        spectral_combined = spectral_combined[:, :min_time_steps]
        mfcc_features = mfcc_features[:, :min_time_steps]
        
        # Concatenate all features
        combined_features = np.vstack([spectral_combined, mfcc_features])
        
        return combined_features.T  # Transpose to (time_steps, features)
    
    def pad_features(self, features, max_length):
        """
        Pad or truncate features to fixed length
        
        Args:
            features: Feature array (time_steps, features)
            max_length: Target time steps
            
        Returns:
            Padded/truncated features
        """
        if features.shape[0] < max_length:
            # Pad with zeros
            padding = np.zeros((max_length - features.shape[0], features.shape[1]))
            features = np.vstack([features, padding])
        elif features.shape[0] > max_length:
            # Truncate
            features = features[:max_length, :]
        
        return features


def extract_features_from_dataset(audio_data, max_length=100, save_path=None):
    """
    Extract features from entire dataset
    
    Args:
        audio_data: Array of audio samples (n_samples, audio_length)
        max_length: Maximum time steps for features
        save_path: Path to save extracted features
        
    Returns:
        Array of extracted features
    """
    extractor = FeatureExtractor()
    
    all_features = []
    
    print(f"Extracting features from {len(audio_data)} audio samples...")
    
    for i, audio in enumerate(audio_data):
        # Extract combined features
        features = extractor.extract_combined_features(audio)
        
        # Pad to fixed length
        features = extractor.pad_features(features, max_length)
        
        all_features.append(features)
        
        if (i + 1) % 100 == 0:
            print(f"Extracted features from {i + 1}/{len(audio_data)} samples")
    
    # Convert to numpy array
    all_features = np.array(all_features)
    
    # Save if path provided
    if save_path:
        np.save(save_path, all_features)
        print(f"Saved features to {save_path}")
    
    print(f"Feature extraction complete. Shape: {all_features.shape}")
    
    return all_features


if __name__ == "__main__":
    # Example usage
    print("Loading preprocessed audio data...")
    audio_data = np.load('data/processed/audio_data.npy')
    
    print("Extracting features...")
    features = extract_features_from_dataset(
        audio_data, 
        max_length=100,
        save_path='data/processed/features.npy'
    )
    
    print(f"Final feature shape: {features.shape}")