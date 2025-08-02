import os
import json
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import tensorflow as tf
import joblib
from contextual_features import ContextualFeatureGenerator

class WeatherPredictionSystem:
    """System for making 5-year weather predictions"""
    
    def __init__(self):
        self.models = {}
        self.scalers = {}
        self.feature_generator = ContextualFeatureGenerator()
        self.sequence_length = 60  # 2 months input
        self.prediction_length = 1825  # 5 years output
        
    def load_models(self):
        """Load all trained models"""
        print("🔄 Loading models...")
        
        for pred_type in ['radiasi', 'angin', 'hujan']:
            model_path = f'models/model_global_{pred_type}.h5'
            scaler_path = f'scalers/scaler_{pred_type}.pkl'
            
            if os.path.exists(model_path) and os.path.exists(scaler_path):
                # Load model
                self.models[pred_type] = tf.keras.models.load_model(model_path)
                print(f"  ✅ Loaded model: {model_path}")
                
                # Load scaler
                self.scalers[pred_type] = joblib.load(scaler_path)
                print(f"  ✅ Loaded scaler: {scaler_path}")
            else:
                print(f"  ❌ Model or scaler not found for {pred_type}")
                
    def prepare_input_data(self, region_data, region_name, pred_type):
        """Prepare input data for prediction"""
        # Process region data with contextual features
        df = self.feature_generator.process_region_data(region_data, region_name)
        
        # Get last 60 days of data
        if len(df) < self.sequence_length:
            print(f"  ⚠️ Not enough data for {region_name}: {len(df)} days < {self.sequence_length}")
            return None, None
            
        # Get features
        weather_features = self.feature_generator.get_weather_features(pred_type)
        contextual_features = self.feature_generator.get_contextual_features()
        
        # Extract last 60 days
        last_60_days = df.iloc[-self.sequence_length:]
        
        # Prepare inputs
        X_weather = last_60_days[weather_features].values.reshape(1, self.sequence_length, len(weather_features))
        X_context = last_60_days[contextual_features].values.reshape(1, self.sequence_length, len(contextual_features))
        
        return X_weather, X_context
    
    def predict_region(self, region_name, region_data):
        """Make predictions for a single region"""
        predictions = {}
        
        print(f"\n🎯 Predicting for {region_name}...")
        
        for pred_type in ['radiasi', 'angin', 'hujan']:
            if pred_type not in self.models:
                print(f"  ⚠️ No model available for {pred_type}")
                continue
                
            # Prepare input data
            X_weather, X_context = self.prepare_input_data(region_data, region_name, pred_type)
            
            if X_weather is None:
                continue
                
            # Make prediction
            model = self.models[pred_type]
            raw_predictions = model.predict([X_weather, X_context], verbose=0)
            
            # Inverse transform predictions
            scaler = self.scalers[pred_type]
            predictions_scaled = raw_predictions.reshape(-1, 1)
            predictions_original = scaler.inverse_transform(predictions_scaled)
            
            # Store predictions
            predictions[pred_type] = predictions_original.flatten().tolist()
            
            # Calculate statistics
            mean_val = np.mean(predictions_original)
            std_val = np.std(predictions_original)
            min_val = np.min(predictions_original)
            max_val = np.max(predictions_original)
            
            print(f"  ✅ {pred_type}: Mean={mean_val:.2f}, Std={std_val:.2f}, Min={min_val:.2f}, Max={max_val:.2f}")
            
        return predictions
    
    def predict_all_regions(self, data_path="NASA_Power_Data_2019-2025"):
        """Make predictions for all regions"""
        print("🌍 Making predictions for all regions...")
        
        # Load all data
        all_predictions = {}
        
        # Walk through all directories
        for root, dirs, files in os.walk(data_path):
            for file in files:
                if file.endswith('.json'):
                    file_path = os.path.join(root, file)
                    
                    try:
                        with open(file_path, 'r', encoding='utf-8') as f:
                            data = json.load(f)
                            
                        region_name = data['metadata']['wilayah']
                        
                        # Make predictions
                        predictions = self.predict_region(region_name, data)
                        
                        # Store with metadata
                        all_predictions[region_name] = {
                            'metadata': {
                                'latitude': data['metadata']['latitude'],
                                'longitude': data['metadata']['longitude'],
                                'provinsi': data['metadata']['provinsi'],
                                'prediction_date': datetime.now().isoformat(),
                                'last_data_date': data['processed_data']['dataframe_index'][-1]
                            },
                            'predictions': predictions
                        }
                        
                    except Exception as e:
                        print(f"  ❌ Error processing {file}: {e}")
                        
        return all_predictions
    
    def generate_date_range(self, start_date, n_days):
        """Generate date range for predictions"""
        dates = []
        current_date = pd.to_datetime(start_date)
        
        for i in range(n_days):
            dates.append(current_date.strftime('%Y-%m-%d'))
            current_date += timedelta(days=1)
            
        return dates
    
    def save_predictions(self, all_predictions):
        """Save predictions to file"""
        # Add date range to predictions
        start_date = datetime.now().date()
        date_range = self.generate_date_range(start_date, self.prediction_length)
        
        # Create output structure
        output = {
            'metadata': {
                'generation_date': datetime.now().isoformat(),
                'prediction_start': str(start_date),
                'prediction_end': str(start_date + timedelta(days=self.prediction_length-1)),
                'prediction_days': self.prediction_length,
                'total_regions': len(all_predictions),
                'date_range': date_range
            },
            'predictions': all_predictions
        }
        
        # Save to file
        output_path = 'results/predictions_5_years.json'
        with open(output_path, 'w') as f:
            json.dump(output, f, indent=2)
            
        print(f"\n✅ Saved predictions to {output_path}")
        
        # Also save a summary
        self.save_prediction_summary(all_predictions)
        
    def save_prediction_summary(self, all_predictions):
        """Save a summary of predictions"""
        summary = {
            'generation_date': datetime.now().isoformat(),
            'regions': {}
        }
        
        for region_name, region_data in all_predictions.items():
            region_summary = {
                'provinsi': region_data['metadata']['provinsi'],
                'latitude': region_data['metadata']['latitude'],
                'longitude': region_data['metadata']['longitude'],
                'predictions_available': list(region_data['predictions'].keys()),
                'statistics': {}
            }
            
            # Calculate statistics for each prediction type
            for pred_type, values in region_data['predictions'].items():
                if values:
                    region_summary['statistics'][pred_type] = {
                        'mean': float(np.mean(values)),
                        'std': float(np.std(values)),
                        'min': float(np.min(values)),
                        'max': float(np.max(values)),
                        'q25': float(np.percentile(values, 25)),
                        'q50': float(np.percentile(values, 50)),
                        'q75': float(np.percentile(values, 75))
                    }
                    
            summary['regions'][region_name] = region_summary
            
        # Save summary
        summary_path = 'results/prediction_summary.json'
        with open(summary_path, 'w') as f:
            json.dump(summary, f, indent=2)
            
        print(f"✅ Saved prediction summary to {summary_path}")
        
    def generate_energy_potential_report(self, all_predictions):
        """Generate energy potential report"""
        report = {
            'generation_date': datetime.now().isoformat(),
            'energy_potential': {
                'PLTS': {},  # Solar
                'PLTB': {},  # Wind
                'PLTA': {}   # Hydro
            }
        }
        
        for region_name, region_data in all_predictions.items():
            predictions = region_data['predictions']
            
            # PLTS potential (based on radiation)
            if 'radiasi' in predictions:
                avg_radiation = np.mean(predictions['radiasi'])
                # Rough estimation: 1 kWh/m²/day = 4.5 kWh/m²/day average radiation
                solar_capacity_factor = min(avg_radiation / 4.5, 1.0)
                report['energy_potential']['PLTS'][region_name] = {
                    'avg_radiation': float(avg_radiation),
                    'capacity_factor': float(solar_capacity_factor),
                    'potential': 'High' if solar_capacity_factor > 0.7 else 'Medium' if solar_capacity_factor > 0.5 else 'Low'
                }
                
            # PLTB potential (based on wind)
            if 'angin' in predictions:
                avg_wind = np.mean(predictions['angin'])
                # Wind power potential: good if > 6 m/s
                wind_capacity_factor = min((avg_wind / 10.0) ** 2, 1.0)
                report['energy_potential']['PLTB'][region_name] = {
                    'avg_wind_speed': float(avg_wind),
                    'capacity_factor': float(wind_capacity_factor),
                    'potential': 'High' if avg_wind > 7 else 'Medium' if avg_wind > 5 else 'Low'
                }
                
            # PLTA potential (based on rainfall)
            if 'hujan' in predictions:
                total_rainfall = np.sum(predictions['hujan'])
                avg_daily_rainfall = np.mean(predictions['hujan'])
                report['energy_potential']['PLTA'][region_name] = {
                    'total_rainfall_5y': float(total_rainfall),
                    'avg_daily_rainfall': float(avg_daily_rainfall),
                    'potential': 'High' if avg_daily_rainfall > 10 else 'Medium' if avg_daily_rainfall > 5 else 'Low'
                }
                
        # Save report
        report_path = 'results/energy_potential_report.json'
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2)
            
        print(f"✅ Saved energy potential report to {report_path}")
        
        return report


def main():
    """Main prediction pipeline"""
    print("🚀 Starting 5-Year Weather Prediction System")
    print("=" * 60)
    
    # Initialize prediction system
    predictor = WeatherPredictionSystem()
    
    # Load models
    predictor.load_models()
    
    if not predictor.models:
        print("\n❌ No models found! Please run train_models.py first.")
        return
        
    # Make predictions for all regions
    all_predictions = predictor.predict_all_regions()
    
    # Save predictions
    predictor.save_predictions(all_predictions)
    
    # Generate energy potential report
    predictor.generate_energy_potential_report(all_predictions)
    
    print("\n" + "=" * 60)
    print("✅ PREDICTION COMPLETE!")
    print("=" * 60)
    
    # Summary
    print(f"\n📋 Summary:")
    print(f"  Total regions predicted: {len(all_predictions)}")
    print(f"  Prediction period: 5 years ({predictor.prediction_length} days)")
    print(f"  Output files:")
    print(f"    - results/predictions_5_years.json")
    print(f"    - results/prediction_summary.json")
    print(f"    - results/energy_potential_report.json")
    
    # Show top regions by energy potential
    with open('results/energy_potential_report.json', 'r') as f:
        energy_report = json.load(f)
        
    print("\n🌟 Top Regions by Energy Potential:")
    
    # PLTS
    print("\n  ☀️ PLTS (Solar):")
    plts_sorted = sorted(energy_report['energy_potential']['PLTS'].items(), 
                        key=lambda x: x[1]['capacity_factor'], reverse=True)[:5]
    for region, data in plts_sorted:
        print(f"    • {region}: {data['capacity_factor']:.2%} capacity factor")
        
    # PLTB
    print("\n  💨 PLTB (Wind):")
    pltb_sorted = sorted(energy_report['energy_potential']['PLTB'].items(), 
                        key=lambda x: x[1]['avg_wind_speed'], reverse=True)[:5]
    for region, data in pltb_sorted:
        print(f"    • {region}: {data['avg_wind_speed']:.1f} m/s average")
        
    # PLTA
    print("\n  💧 PLTA (Hydro):")
    plta_sorted = sorted(energy_report['energy_potential']['PLTA'].items(), 
                        key=lambda x: x[1]['avg_daily_rainfall'], reverse=True)[:5]
    for region, data in plta_sorted:
        print(f"    • {region}: {data['avg_daily_rainfall']:.1f} mm/day average")


if __name__ == "__main__":
    main()