import pandas as pd
import numpy as np
import json
import os
from datetime import datetime
from sklearn.preprocessing import MinMaxScaler
import joblib

class ContextualFeatureGenerator:
    """Generate contextual features untuk prediksi cuaca"""
    
    def __init__(self):
        self.climate_zones = {
            # Sumatera
            'Nias': 'Tropical_Rainforest',
            'Nias Selatan': 'Tropical_Rainforest',
            'Nias Utara': 'Tropical_Rainforest',
            'Nias Barat': 'Tropical_Rainforest',
            'Kepulauan Mentawai': 'Tropical_Rainforest',
            'Musi Rawas Utara': 'Tropical_Rainforest',
            'Pesisir Barat': 'Tropical_Rainforest',
            
            # Nusa Tenggara
            'Lombok Utara': 'Tropical_Savanna',
            'Sumba Barat': 'Tropical_Savanna',
            'Sumba Timur': 'Tropical_Savanna',
            'Kupang': 'Tropical_Savanna',
            'Timor Tengah Selatan': 'Tropical_Savanna',
            'Belu': 'Tropical_Savanna',
            'Alor': 'Tropical_Savanna',
            'Lembata': 'Tropical_Savanna',
            'Rote Ndao': 'Tropical_Savanna',
            'Sumba Tengah': 'Tropical_Savanna',
            'Sumba Barat Daya': 'Tropical_Savanna',
            'Manggarai Timur': 'Tropical_Savanna',
            'Sabu Raijua': 'Tropical_Savanna',
            'Malaka': 'Tropical_Savanna',
            
            # Sulawesi & Maluku
            'Donggala': 'Tropical_Monsoon',
            'Tojo Una-Una': 'Tropical_Monsoon',
            'Sigi': 'Tropical_Monsoon',
            'Maluku Tenggara Barat': 'Tropical_Monsoon',
            'Kepulauan Aru': 'Tropical_Monsoon',
            'Seram Bagian Barat': 'Tropical_Monsoon',
            'Seram Bagian Timur': 'Tropical_Monsoon',
            'Maluku Barat Daya': 'Tropical_Monsoon',
            'Buru Selatan': 'Tropical_Monsoon',
            'Kepulauan Sula': 'Tropical_Monsoon',
            'Pulau Taliabu': 'Tropical_Monsoon',
            
            # Papua
            'Teluk Wondama': 'Tropical_Rainforest',
            'Teluk Bintuni': 'Tropical_Rainforest',
            'Sorong Selatan': 'Tropical_Rainforest',
            'Sorong': 'Tropical_Rainforest',
            'Tambrauw': 'Tropical_Rainforest',
            'Maybrat': 'Tropical_Rainforest',
            'Manokwari Selatan': 'Tropical_Rainforest',
            'Pegunungan Arfak': 'Tropical_Rainforest',
            'Jayawijaya': 'Tropical_Rainforest',
            'Nabire': 'Tropical_Rainforest',
            'Paniai': 'Tropical_Rainforest',
            'Puncak Jaya': 'Tropical_Rainforest',
            'Boven Digoel': 'Tropical_Rainforest',
            'Mappi': 'Tropical_Rainforest',
            'Asmat': 'Tropical_Rainforest',
            'Yahukimo': 'Tropical_Rainforest',
            'Pegunungan Bintang': 'Tropical_Rainforest',
            'Tolikara': 'Tropical_Rainforest',
            'Keerom': 'Tropical_Rainforest',
            'Waropen': 'Tropical_Rainforest',
            'Supiori': 'Tropical_Rainforest',
            'Mamberamo Raya': 'Tropical_Rainforest',
            'Nduga': 'Tropical_Rainforest',
            'Lanny Jaya': 'Tropical_Rainforest',
            'Mamberamo Tengah': 'Tropical_Rainforest',
            'Yalimo': 'Tropical_Rainforest',
            'Puncak': 'Tropical_Rainforest',
            'Dogiyai': 'Tropical_Rainforest',
            'Intan Jaya': 'Tropical_Rainforest',
            'Deiyai': 'Tropical_Rainforest'
        }
        
    def create_temporal_features(self, df):
        """Create temporal contextual features"""
        df['day_of_year'] = df.index.dayofyear
        df['month'] = df.index.month
        df['day_of_week'] = df.index.dayofweek
        
        # Season mapping untuk Indonesia
        df['season'] = df['month'].map({
            12: 0, 1: 0, 2: 0,  # DJF - Musim Hujan Barat
            3: 1, 4: 1, 5: 1,   # MAM - Transisi 1
            6: 2, 7: 2, 8: 2,   # JJA - Musim Kemarau
            9: 3, 10: 3, 11: 3  # SON - Transisi 2
        })
        
        # Normalize temporal features
        df['day_of_year_sin'] = np.sin(2 * np.pi * df['day_of_year'] / 365)
        df['day_of_year_cos'] = np.cos(2 * np.pi * df['day_of_year'] / 365)
        df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
        df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)
        
        return df
    
    def create_geographical_features(self, df, latitude, longitude):
        """Create geographical contextual features"""
        df['latitude'] = latitude
        df['longitude'] = longitude
        
        # Normalize lat/lon to [-1, 1]
        df['lat_norm'] = latitude / 90.0  # -90 to 90
        df['lon_norm'] = longitude / 180.0  # -180 to 180
        
        # Distance to equator (absolute latitude)
        df['distance_to_equator'] = abs(latitude) / 90.0
        
        # Estimated distance to sea (simplified)
        # Semua daerah 3T dekat laut
        if abs(latitude) < 2 and longitude < 100:  # Sumatera islands
            df['distance_to_sea'] = 0.0
        elif latitude < -8:  # NTT islands
            df['distance_to_sea'] = 0.0
        else:  # Other regions
            df['distance_to_sea'] = 0.1
            
        # Estimated elevation (simplified)
        if 'Pegunungan' in df.index.name or 'Puncak' in df.index.name:
            df['elevation'] = 0.8  # High elevation
        elif 'Pesisir' in df.index.name:
            df['elevation'] = 0.1  # Low elevation
        else:
            df['elevation'] = 0.3  # Medium elevation
            
        return df
    
    def create_climatic_features(self, df, region_name):
        """Create climatic contextual features"""
        # Climate zone
        climate_zone = self.climate_zones.get(region_name, 'Tropical_Rainforest')
        climate_zone_map = {
            'Tropical_Rainforest': 0,
            'Tropical_Savanna': 1,
            'Tropical_Monsoon': 2
        }
        df['climate_zone'] = climate_zone_map[climate_zone]
        
        # ENSO phase (simplified - would need real data in production)
        # For now, using cyclic pattern
        years = df.index.year
        enso_cycle = (years - 2019) % 3
        df['enso_phase'] = enso_cycle.map({0: 0, 1: 1, 2: -1})  # Neutral, El Nino, La Nina
        
        # Monsoon index based on month
        df['monsoon_index'] = df['month'].map({
            12: 1, 1: 1, 2: 1,     # Northwest monsoon
            3: 0, 4: 0, 5: 0,      # Transition
            6: -1, 7: -1, 8: -1,   # Southeast monsoon
            9: 0, 10: 0, 11: 0     # Transition
        })
        
        return df
    
    def process_region_data(self, data_dict, region_name):
        """Process data untuk satu region dengan contextual features"""
        # Extract weather data
        df = pd.DataFrame(
            data_dict['processed_data']['dataframe_values'],
            columns=data_dict['processed_data']['dataframe_columns'],
            index=pd.to_datetime(data_dict['processed_data']['dataframe_index'])
        )
        
        # Get metadata
        latitude = data_dict['metadata']['latitude']
        longitude = data_dict['metadata']['longitude']
        
        # Add contextual features
        df = self.create_temporal_features(df)
        df = self.create_geographical_features(df, latitude, longitude)
        df = self.create_climatic_features(df, region_name)
        
        return df
    
    def get_weather_features(self, prediction_type):
        """Get weather features based on prediction type"""
        base_features = ['Suhu', 'SuhuMax', 'SuhuMin', 'Kelembapan', 'Tekanan']
        
        if prediction_type == 'radiasi':
            return base_features + ['SuhuTanah']
        elif prediction_type == 'angin':
            return base_features + ['Angin10m', 'ArahAngin10m']
        elif prediction_type == 'hujan':
            return base_features + ['Angin10m', 'ArahAngin10m']
        else:
            raise ValueError(f"Unknown prediction type: {prediction_type}")
    
    def get_contextual_features(self):
        """Get list of contextual features"""
        return [
            'day_of_year_sin', 'day_of_year_cos',
            'month_sin', 'month_cos',
            'season', 'day_of_week',
            'lat_norm', 'lon_norm',
            'distance_to_equator', 'distance_to_sea',
            'elevation', 'climate_zone',
            'enso_phase', 'monsoon_index'
        ]
    
    def get_target_column(self, prediction_type):
        """Get target column based on prediction type"""
        target_map = {
            'radiasi': 'Radiasi',
            'angin': 'Angin50m',
            'hujan': 'Hujan'
        }
        return target_map[prediction_type]


class DataPreprocessor:
    """Preprocess data untuk training"""
    
    def __init__(self, sequence_length=60, prediction_length=1825):
        self.sequence_length = sequence_length  # 2 months input
        self.prediction_length = prediction_length  # 5 years output
        self.scalers = {}
        
    def create_sequences(self, df, weather_features, contextual_features, target_col):
        """Create sequences for LSTM training"""
        X_weather = []
        X_context = []
        y = []
        
        # Ensure we have enough data
        total_length = self.sequence_length + self.prediction_length
        if len(df) < total_length:
            print(f"Warning: Not enough data. Need {total_length}, got {len(df)}")
            return None, None, None
            
        # Create sequences
        for i in range(len(df) - total_length + 1):
            # Weather sequence
            weather_seq = df[weather_features].iloc[i:i+self.sequence_length].values
            X_weather.append(weather_seq)
            
            # Context sequence
            context_seq = df[contextual_features].iloc[i:i+self.sequence_length].values
            X_context.append(context_seq)
            
            # Target sequence
            target_seq = df[target_col].iloc[i+self.sequence_length:i+total_length].values
            y.append(target_seq)
            
        return np.array(X_weather), np.array(X_context), np.array(y)
    
    def prepare_training_data(self, all_data, prediction_type):
        """Prepare training data for all regions"""
        feature_gen = ContextualFeatureGenerator()
        weather_features = feature_gen.get_weather_features(prediction_type)
        contextual_features = feature_gen.get_contextual_features()
        target_col = feature_gen.get_target_column(prediction_type)
        
        all_X_weather = []
        all_X_context = []
        all_y = []
        
        print(f"\nPreparing data for {prediction_type} prediction...")
        
        for region_name, region_data in all_data.items():
            # Process region data with contextual features
            df = feature_gen.process_region_data(region_data, region_name)
            
            # Check if all required columns exist
            missing_weather = [f for f in weather_features if f not in df.columns]
            if missing_weather:
                print(f"Warning: Missing weather features for {region_name}: {missing_weather}")
                continue
                
            if target_col not in df.columns:
                print(f"Warning: Missing target column {target_col} for {region_name}")
                continue
            
            # Create sequences
            X_weather, X_context, y = self.create_sequences(
                df, weather_features, contextual_features, target_col
            )
            
            if X_weather is not None:
                all_X_weather.append(X_weather)
                all_X_context.append(X_context)
                all_y.append(y)
                print(f"  ✓ {region_name}: {len(X_weather)} sequences")
            else:
                print(f"  ✗ {region_name}: Not enough data")
        
        # Combine all data
        if all_X_weather:
            X_weather = np.vstack(all_X_weather)
            X_context = np.vstack(all_X_context)
            y = np.vstack(all_y)
            
            print(f"\nTotal sequences: {len(X_weather)}")
            print(f"Weather input shape: {X_weather.shape}")
            print(f"Context input shape: {X_context.shape}")
            print(f"Target shape: {y.shape}")
            
            return X_weather, X_context, y
        else:
            print("Error: No valid data found!")
            return None, None, None