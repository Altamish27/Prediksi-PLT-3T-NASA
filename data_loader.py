import os
import json
import pandas as pd
import numpy as np
from contextual_features import ContextualFeatureGenerator, DataPreprocessor

class NASAPowerDataLoader:
    """Load and prepare NASA Power data for training"""
    
    def __init__(self, data_path="NASA_Power_Data_2019-2025"):
        self.data_path = data_path
        self.all_data = {}
        self.feature_generator = ContextualFeatureGenerator()
        self.preprocessor = DataPreprocessor()
        
    def load_all_data(self):
        """Load all JSON files from NASA Power data"""
        print("📡 Loading NASA Power data...")
        
        loaded_count = 0
        error_count = 0
        
        # Walk through all directories
        for root, dirs, files in os.walk(self.data_path):
            for file in files:
                if file.endswith('.json'):
                    file_path = os.path.join(root, file)
                    
                    try:
                        with open(file_path, 'r', encoding='utf-8') as f:
                            data = json.load(f)
                            
                        # Extract region name
                        region_name = data['metadata']['wilayah']
                        self.all_data[region_name] = data
                        loaded_count += 1
                        
                    except Exception as e:
                        print(f"  ❌ Error loading {file}: {e}")
                        error_count += 1
        
        print(f"\n✅ Successfully loaded: {loaded_count} files")
        if error_count > 0:
            print(f"❌ Failed to load: {error_count} files")
            
        return self.all_data
    
    def get_data_summary(self):
        """Get summary of loaded data"""
        if not self.all_data:
            print("No data loaded yet!")
            return
            
        print("\n📊 Data Summary:")
        print(f"Total regions: {len(self.all_data)}")
        
        # Group by province
        provinces = {}
        for region_name, data in self.all_data.items():
            province = data['metadata']['provinsi']
            if province not in provinces:
                provinces[province] = []
            provinces[province].append(region_name)
            
        print(f"\nProvinces ({len(provinces)}):")
        for province, regions in provinces.items():
            print(f"  • {province}: {len(regions)} regions")
            
        # Check data completeness
        print("\nData completeness:")
        for region_name, data in list(self.all_data.items())[:5]:  # Show first 5
            df_data = data['processed_data']
            n_days = len(df_data['dataframe_index'])
            n_vars = len(df_data['dataframe_columns'])
            print(f"  • {region_name}: {n_days} days, {n_vars} variables")
            
    def validate_data(self):
        """Validate data quality"""
        print("\n🔍 Validating data quality...")
        
        issues = []
        
        for region_name, data in self.all_data.items():
            # Check metadata
            metadata = data.get('metadata', {})
            if not metadata.get('latitude') or not metadata.get('longitude'):
                issues.append(f"{region_name}: Missing coordinates")
                
            # Check processed data
            processed = data.get('processed_data', {})
            if not processed.get('dataframe_values'):
                issues.append(f"{region_name}: No data values")
                continue
                
            # Check for required columns
            columns = processed.get('dataframe_columns', [])
            required = ['Radiasi', 'Suhu', 'Kelembapan', 'Angin10m', 'Angin50m', 'Hujan', 'Tekanan']
            missing = [col for col in required if col not in columns]
            if missing:
                issues.append(f"{region_name}: Missing columns {missing}")
                
        if issues:
            print(f"\n⚠️ Found {len(issues)} issues:")
            for issue in issues[:10]:  # Show first 10
                print(f"  • {issue}")
        else:
            print("✅ All data passed validation!")
            
    def get_training_data(self, prediction_type='radiasi'):
        """Get prepared training data for model"""
        if not self.all_data:
            self.load_all_data()
            
        # Prepare training data
        X_weather, X_context, y = self.preprocessor.prepare_training_data(
            self.all_data, prediction_type
        )
        
        return X_weather, X_context, y
    
    def split_train_val(self, X_weather, X_context, y, val_split=0.2):
        """Split data into training and validation sets"""
        n_samples = len(X_weather)
        n_train = int(n_samples * (1 - val_split))
        
        # Shuffle indices
        indices = np.random.permutation(n_samples)
        train_idx = indices[:n_train]
        val_idx = indices[n_train:]
        
        # Split data
        train_data = {
            'X_weather': X_weather[train_idx],
            'X_context': X_context[train_idx],
            'y': y[train_idx]
        }
        
        val_data = {
            'X_weather': X_weather[val_idx],
            'X_context': X_context[val_idx],
            'y': y[val_idx]
        }
        
        print(f"\nData split:")
        print(f"  Training: {len(train_idx)} sequences")
        print(f"  Validation: {len(val_idx)} sequences")
        
        return train_data, val_data


def test_data_loader():
    """Test the data loader"""
    print("🚀 Testing Data Loader...")
    
    # Initialize loader
    loader = NASAPowerDataLoader()
    
    # Load data
    loader.load_all_data()
    
    # Show summary
    loader.get_data_summary()
    
    # Validate data
    loader.validate_data()
    
    # Test data preparation for each prediction type
    for pred_type in ['radiasi', 'angin', 'hujan']:
        print(f"\n📊 Testing {pred_type} data preparation...")
        X_weather, X_context, y = loader.get_training_data(pred_type)
        
        if X_weather is not None:
            # Split data
            train_data, val_data = loader.split_train_val(X_weather, X_context, y)
            print(f"✅ {pred_type} data ready for training!")


if __name__ == "__main__":
    test_data_loader()