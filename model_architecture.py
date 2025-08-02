import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, LSTM, Dense, Dropout, Concatenate
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
import os

class ContextualLSTMModel:
    """LSTM model with contextual feature injection"""
    
    def __init__(self, weather_shape, context_shape, output_length):
        """
        Initialize model architecture
        
        Args:
            weather_shape: tuple (sequence_length, n_weather_features)
            context_shape: tuple (sequence_length, n_context_features)
            output_length: int, number of predictions (1825 for 5 years)
        """
        self.weather_shape = weather_shape
        self.context_shape = context_shape
        self.output_length = output_length
        self.model = None
        
    def build_model(self):
        """Build the contextual LSTM model"""
        print("🏗️ Building Contextual LSTM Model...")
        
        # Weather input stream
        weather_input = Input(shape=self.weather_shape, name='weather_input')
        print(f"  Weather input shape: {self.weather_shape}")
        
        # Context input stream
        context_input = Input(shape=self.context_shape, name='context_input')
        print(f"  Context input shape: {self.context_shape}")
        
        # Weather LSTM layers
        lstm1 = LSTM(256, return_sequences=True, name='lstm1')(weather_input)
        lstm1 = Dropout(0.3)(lstm1)
        
        lstm2 = LSTM(128, return_sequences=True, name='lstm2')(lstm1)
        lstm2 = Dropout(0.3)(lstm2)
        
        lstm3 = LSTM(64, return_sequences=False, name='lstm3')(lstm2)
        lstm3 = Dropout(0.2)(lstm3)
        
        # Context processing layers
        # First, process context through LSTM to capture temporal patterns
        context_lstm = LSTM(32, return_sequences=False, name='context_lstm')(context_input)
        context_lstm = Dropout(0.2)(context_lstm)
        
        # Additional dense layer for context
        context_dense = Dense(16, activation='relu', name='context_dense')(context_lstm)
        
        # Concatenate weather and context streams
        combined = Concatenate(name='concatenate')([lstm3, context_dense])
        
        # Final dense layers
        dense1 = Dense(128, activation='relu', name='dense1')(combined)
        dense1 = Dropout(0.2)(dense1)
        
        dense2 = Dense(64, activation='relu', name='dense2')(dense1)
        dense2 = Dropout(0.2)(dense2)
        
        # Output layer
        output = Dense(self.output_length, name='output')(dense2)
        
        # Create model
        self.model = Model(inputs=[weather_input, context_input], outputs=output)
        
        # Compile model
        self.model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='mse',
            metrics=['mae']
        )
        
        print("✅ Model built successfully!")
        self.print_model_summary()
        
        return self.model
    
    def print_model_summary(self):
        """Print model summary"""
        print("\n📋 Model Summary:")
        print(f"  Total parameters: {self.model.count_params():,}")
        print(f"  Trainable parameters: {sum([tf.keras.backend.count_params(w) for w in self.model.trainable_weights]):,}")
        print(f"  Output shape: {self.output_length} predictions")
        
    def get_callbacks(self, model_name, patience=30):
        """Get training callbacks"""
        callbacks = [
            # Early stopping
            EarlyStopping(
                monitor='val_loss',
                patience=patience,
                restore_best_weights=True,
                verbose=1
            ),
            
            # Model checkpoint
            ModelCheckpoint(
                filepath=f'models/{model_name}.h5',
                monitor='val_loss',
                save_best_only=True,
                verbose=1
            ),
            
            # Reduce learning rate
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=15,
                min_lr=0.00001,
                verbose=1
            )
        ]
        
        return callbacks
    
    def train(self, train_data, val_data, model_name, epochs=200, batch_size=32):
        """Train the model"""
        if self.model is None:
            self.build_model()
            
        print(f"\n🚀 Training {model_name}...")
        
        # Create model directory if not exists
        os.makedirs('models', exist_ok=True)
        
        # Get callbacks
        callbacks = self.get_callbacks(model_name)
        
        # Train model
        history = self.model.fit(
            [train_data['X_weather'], train_data['X_context']],
            train_data['y'],
            validation_data=(
                [val_data['X_weather'], val_data['X_context']],
                val_data['y']
            ),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1
        )
        
        return history
    
    def predict(self, X_weather, X_context):
        """Make predictions"""
        if self.model is None:
            raise ValueError("Model not built or loaded!")
            
        predictions = self.model.predict([X_weather, X_context])
        return predictions
    
    def save_model(self, filepath):
        """Save model to file"""
        if self.model is None:
            raise ValueError("No model to save!")
            
        self.model.save(filepath)
        print(f"✅ Model saved to {filepath}")
        
    def load_model(self, filepath):
        """Load model from file"""
        self.model = tf.keras.models.load_model(filepath)
        print(f"✅ Model loaded from {filepath}")
        return self.model


class ModelTrainer:
    """Train all models for the project"""
    
    def __init__(self):
        self.models = {}
        self.histories = {}
        
    def train_all_models(self, data_loader):
        """Train models for all prediction types"""
        prediction_types = ['radiasi', 'angin', 'hujan']
        
        for pred_type in prediction_types:
            print(f"\n{'='*60}")
            print(f"🎯 Training Global Model for {pred_type.upper()}")
            print(f"{'='*60}")
            
            # Get training data
            X_weather, X_context, y = data_loader.get_training_data(pred_type)
            
            if X_weather is None:
                print(f"❌ No data available for {pred_type}")
                continue
                
            # Split data
            train_data, val_data = data_loader.split_train_val(X_weather, X_context, y)
            
            # Create model
            weather_shape = (X_weather.shape[1], X_weather.shape[2])
            context_shape = (X_context.shape[1], X_context.shape[2])
            output_length = y.shape[1]
            
            model = ContextualLSTMModel(weather_shape, context_shape, output_length)
            
            # Train model
            model_name = f'model_global_{pred_type}'
            history = model.train(train_data, val_data, model_name)
            
            # Store model and history
            self.models[pred_type] = model
            self.histories[pred_type] = history
            
            print(f"\n✅ Completed training for {pred_type}")
            self.print_training_summary(pred_type, history)
    
    def print_training_summary(self, pred_type, history):
        """Print training summary"""
        print(f"\n📊 Training Summary for {pred_type}:")
        
        # Get final metrics
        final_loss = history.history['loss'][-1]
        final_val_loss = history.history['val_loss'][-1]
        final_mae = history.history['mae'][-1]
        final_val_mae = history.history['val_mae'][-1]
        
        # Get best metrics
        best_val_loss = min(history.history['val_loss'])
        best_val_mae = min(history.history['val_mae'])
        best_epoch = history.history['val_loss'].index(best_val_loss) + 1
        
        print(f"  Final training loss: {final_loss:.4f}")
        print(f"  Final validation loss: {final_val_loss:.4f}")
        print(f"  Final training MAE: {final_mae:.4f}")
        print(f"  Final validation MAE: {final_val_mae:.4f}")
        print(f"  Best validation loss: {best_val_loss:.4f} (epoch {best_epoch})")
        print(f"  Best validation MAE: {best_val_mae:.4f}")
        print(f"  Total epochs: {len(history.history['loss'])}")


def test_model_architecture():
    """Test the model architecture"""
    print("🧪 Testing Model Architecture...")
    
    # Test input shapes
    weather_shape = (60, 7)  # 60 days, 7 weather features
    context_shape = (60, 14)  # 60 days, 14 context features
    output_length = 1825  # 5 years
    
    # Create model
    model = ContextualLSTMModel(weather_shape, context_shape, output_length)
    model.build_model()
    
    # Test with dummy data
    import numpy as np
    dummy_weather = np.random.randn(10, 60, 7)
    dummy_context = np.random.randn(10, 60, 14)
    
    predictions = model.predict(dummy_weather, dummy_context)
    print(f"\n✅ Test passed! Prediction shape: {predictions.shape}")


if __name__ == "__main__":
    test_model_architecture()