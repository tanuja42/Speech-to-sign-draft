"""
Residual Bidirectional LSTM with Attention Mechanism Model
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model
from tensorflow.keras.layers import (
    Input, Dense, LSTM, Bidirectional, 
    BatchNormalization, Dropout, Add, LayerNormalization
)
import numpy as np


class AttentionLayer(layers.Layer):
    """
    Custom Attention Mechanism Layer
    """
    
    def __init__(self, units=128, **kwargs):
        super(AttentionLayer, self).__init__(**kwargs)
        self.units = units
        self.W = None
        self.b = None
        self.u = None
    
    def build(self, input_shape):
        self.W = self.add_weight(
            name='attention_weight',
            shape=(input_shape[-1], self.units),
            initializer='glorot_uniform',
            trainable=True
        )
        self.b = self.add_weight(
            name='attention_bias',
            shape=(self.units,),
            initializer='zeros',
            trainable=True
        )
        self.u = self.add_weight(
            name='attention_context',
            shape=(self.units,),
            initializer='glorot_uniform',
            trainable=True
        )
        super(AttentionLayer, self).build(input_shape)
    
    def call(self, inputs):
        # inputs shape: (batch_size, time_steps, features)
        
        # Compute attention scores
        score = tf.nn.tanh(tf.matmul(inputs, self.W) + self.b)
        attention_weights = tf.nn.softmax(
            tf.tensordot(score, self.u, axes=1), 
            axis=1
        )
        
        # Apply attention weights
        attention_weights = tf.expand_dims(attention_weights, -1)
        weighted_input = inputs * attention_weights
        
        return tf.reduce_sum(weighted_input, axis=1)
    
    def get_config(self):
        config = super(AttentionLayer, self).get_config()
        config.update({'units': self.units})
        return config


def residual_bilstm_block(inputs, units, dropout_rate=0.3):
    """
    Create a residual BiLSTM block with Layer Normalization
    
    Args:
        inputs: Input tensor
        units: Number of LSTM units
        dropout_rate: Dropout rate
        
    Returns:
        Output tensor with residual connection
    """
    # BiLSTM layer
    lstm_out = Bidirectional(
        LSTM(units, return_sequences=True, dropout=dropout_rate)
    )(inputs)
    
    # Layer Normalization
    lstm_out = LayerNormalization()(lstm_out)
    
    # Projection layer to match dimensions (if needed)
    if inputs.shape[-1] != lstm_out.shape[-1]:
        inputs = Dense(lstm_out.shape[-1])(inputs)
    
    # Residual connection
    output = Add()([inputs, lstm_out])
    
    return output


def build_res_bilstm_am_model(
    input_shape,
    num_classes,
    lstm_units=[128, 128, 64],
    attention_units=128,
    dropout_rate=0.3,
    learning_rate=0.001
):
    """
    Build the complete Res-BiLSTM-AM model
    
    Args:
        input_shape: Shape of input features (time_steps, features)
        num_classes: Number of output classes
        lstm_units: List of units for each BiLSTM layer
        attention_units: Units for attention mechanism
        dropout_rate: Dropout rate
        learning_rate: Learning rate for optimizer
        
    Returns:
        Compiled Keras model
    """
    # Input layer
    inputs = Input(shape=input_shape, name='input_features')
    
    # Initial projection
    x = Dense(lstm_units[0], activation='relu')(inputs)
    x = BatchNormalization()(x)
    x = Dropout(dropout_rate)(x)
    
    # Residual BiLSTM blocks
    for units in lstm_units:
        x = residual_bilstm_block(x, units, dropout_rate)
    
    # Attention mechanism
    attention_output = AttentionLayer(units=attention_units)(x)
    
    # Dense layers
    x = Dense(256, activation='relu')(attention_output)
    x = BatchNormalization()(x)
    x = Dropout(dropout_rate)(x)
    
    x = Dense(128, activation='relu')(x)
    x = BatchNormalization()(x)
    x = Dropout(dropout_rate)(x)
    
    # Output layer
    outputs = Dense(num_classes, activation='softmax', name='output')(x)
    
    # Create model
    model = Model(inputs=inputs, outputs=outputs, name='Res_BiLSTM_AM')
    
    # Compile model
    optimizer = keras.optimizers.Adam(learning_rate=learning_rate)
    
    model.compile(
        optimizer=optimizer,
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model


def build_model_with_custom_output(input_shape, num_classes, output_type='text'):
    """
    Build model with custom output configuration
    
    Args:
        input_shape: Input feature shape
        num_classes: Number of output classes
        output_type: Type of output ('text' or 'sequence')
        
    Returns:
        Compiled model
    """
    model = build_res_bilstm_am_model(
        input_shape=input_shape,
        num_classes=num_classes,
        lstm_units=[128, 128, 64],
        attention_units=128,
        dropout_rate=0.3,
        learning_rate=0.001
    )
    
    return model


class ModelTrainer:
    """
    Helper class for model training and evaluation
    """
    
    def __init__(self, model, model_save_path='models/saved_models'):
        self.model = model
        self.model_save_path = model_save_path
        self.history = None
    
    def train(self, X_train, y_train, X_val, y_val, 
              epochs=50, batch_size=32, callbacks=None):
        """
        Train the model
        
        Args:
            X_train: Training features
            y_train: Training labels
            X_val: Validation features
            y_val: Validation labels
            epochs: Number of training epochs
            batch_size: Batch size
            callbacks: List of Keras callbacks
            
        Returns:
            Training history
        """
        if callbacks is None:
            callbacks = [
                keras.callbacks.ModelCheckpoint(
                    f'{self.model_save_path}/best_model.h5',
                    monitor='val_accuracy',
                    save_best_only=True,
                    mode='max',
                    verbose=1
                ),
                keras.callbacks.EarlyStopping(
                    monitor='val_loss',
                    patience=10,
                    restore_best_weights=True,
                    verbose=1
                ),
                keras.callbacks.ReduceLROnPlateau(
                    monitor='val_loss',
                    factor=0.5,
                    patience=5,
                    min_lr=1e-6,
                    verbose=1
                )
            ]
        
        self.history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1
        )
        
        return self.history
    
    def evaluate(self, X_test, y_test):
        """
        Evaluate model on test data
        
        Args:
            X_test: Test features
            y_test: Test labels
            
        Returns:
            Test loss and accuracy
        """
        results = self.model.evaluate(X_test, y_test, verbose=1)
        print(f"\nTest Loss: {results[0]:.4f}")
        print(f"Test Accuracy: {results[1]:.4f}")
        return results
    
    def predict(self, X):
        """
        Make predictions
        
        Args:
            X: Input features
            
        Returns:
            Predicted class probabilities
        """
        return self.model.predict(X)


if __name__ == "__main__":
    # Example usage
    input_shape = (100, 50)  # (time_steps, features)
    num_classes = 50  # Number of sign language classes
    
    print("Building Res-BiLSTM-AM model...")
    model = build_res_bilstm_am_model(
        input_shape=input_shape,
        num_classes=num_classes
    )
    
    print("\nModel Summary:")
    model.summary()
    
    print(f"\nTotal parameters: {model.count_params():,}")