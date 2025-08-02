import os
import json
import numpy as np
import pandas as pd
from datetime import datetime
import matplotlib.pyplot as plt
from data_loader import NASAPowerDataLoader
from model_architecture import ModelTrainer
import joblib
from sklearn.preprocessing import StandardScaler

def create_directories():
    """Create necessary directories"""
    directories = ['models', 'scalers', 'results', 'plots']
    for dir_name in directories:
        os.makedirs(dir_name, exist_ok=True)
    print("✅ Created directories:", ', '.join(directories))

def create_scalers(data_loader):
    """Create and save scalers for each prediction type"""
    print("\n🔧 Creating scalers...")
    
    scalers = {}
    
    for pred_type in ['radiasi', 'angin', 'hujan']:
        print(f"  Creating scaler for {pred_type}...")
        
        # Get all target values
        all_targets = []
        target_col = data_loader.feature_generator.get_target_column(pred_type)
        
        for region_name, region_data in data_loader.all_data.items():
            df = pd.DataFrame(
                region_data['processed_data']['dataframe_values'],
                columns=region_data['processed_data']['dataframe_columns']
            )
            if target_col in df.columns:
                all_targets.extend(df[target_col].values)
        
        # Create and fit scaler
        scaler = StandardScaler()
        all_targets = np.array(all_targets).reshape(-1, 1)
        scaler.fit(all_targets)
        
        # Save scaler
        scaler_path = f'scalers/scaler_{pred_type}.pkl'
        joblib.dump(scaler, scaler_path)
        scalers[pred_type] = scaler
        
        print(f"  ✅ Saved scaler to {scaler_path}")
        print(f"     Mean: {scaler.mean_[0]:.2f}, Std: {scaler.scale_[0]:.2f}")
    
    return scalers

def plot_training_history(history, pred_type):
    """Plot training history"""
    plt.figure(figsize=(12, 4))
    
    # Plot loss
    plt.subplot(1, 2, 1)
    plt.plot(history.history['loss'], label='Training Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title(f'{pred_type.capitalize()} - Model Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    
    # Plot MAE
    plt.subplot(1, 2, 2)
    plt.plot(history.history['mae'], label='Training MAE')
    plt.plot(history.history['val_mae'], label='Validation MAE')
    plt.title(f'{pred_type.capitalize()} - Model MAE')
    plt.xlabel('Epoch')
    plt.ylabel('MAE')
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig(f'plots/training_history_{pred_type}.png')
    plt.close()
    print(f"  ✅ Saved training plot to plots/training_history_{pred_type}.png")

def save_training_results(trainer, scalers):
    """Save training results and metadata"""
    results = {
        'training_date': datetime.now().isoformat(),
        'models': {},
        'scalers': {},
        'performance': {}
    }
    
    for pred_type in ['radiasi', 'angin', 'hujan']:
        if pred_type in trainer.histories:
            history = trainer.histories[pred_type]
            
            # Get best performance metrics
            best_val_loss = min(history.history['val_loss'])
            best_val_mae = min(history.history['val_mae'])
            best_epoch = history.history['val_loss'].index(best_val_loss) + 1
            
            results['models'][pred_type] = f'models/model_global_{pred_type}.h5'
            results['scalers'][pred_type] = f'scalers/scaler_{pred_type}.pkl'
            results['performance'][pred_type] = {
                'best_val_loss': float(best_val_loss),
                'best_val_mae': float(best_val_mae),
                'best_epoch': int(best_epoch),
                'total_epochs': len(history.history['loss'])
            }
    
    # Save results
    with open('results/training_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    print("\n✅ Saved training results to results/training_results.json")

def main():
    """Main training pipeline"""
    print("🚀 Starting Weather Prediction Model Training")
    print("=" * 60)
    
    # Create directories
    create_directories()
    
    # Initialize data loader
    print("\n📊 Loading data...")
    data_loader = NASAPowerDataLoader()
    data_loader.load_all_data()
    data_loader.get_data_summary()
    data_loader.validate_data()
    
    # Create scalers
    scalers = create_scalers(data_loader)
    
    # Initialize trainer
    trainer = ModelTrainer()
    
    # Train all models
    print("\n🏃 Starting model training...")
    trainer.train_all_models(data_loader)
    
    # Plot training histories
    print("\n📈 Creating training plots...")
    for pred_type, history in trainer.histories.items():
        plot_training_history(history, pred_type)
    
    # Save results
    save_training_results(trainer, scalers)
    
    print("\n" + "=" * 60)
    print("✅ TRAINING COMPLETE!")
    print("=" * 60)
    
    # Summary
    print("\n📋 Summary:")
    print(f"  Models trained: {len(trainer.models)}")
    print(f"  Models saved in: models/")
    print(f"  Scalers saved in: scalers/")
    print(f"  Results saved in: results/")
    print(f"  Plots saved in: plots/")
    
    # Performance summary
    print("\n📊 Performance Summary:")
    with open('results/training_results.json', 'r') as f:
        results = json.load(f)
    
    for pred_type, perf in results['performance'].items():
        print(f"\n  {pred_type.upper()}:")
        print(f"    Best Val Loss: {perf['best_val_loss']:.4f}")
        print(f"    Best Val MAE: {perf['best_val_mae']:.4f}")
        print(f"    Best Epoch: {perf['best_epoch']}/{perf['total_epochs']}")

if __name__ == "__main__":
    main()