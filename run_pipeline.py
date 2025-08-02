#!/usr/bin/env python
"""
Complete Pipeline for 5-Year Weather Prediction with Contextual Features
========================================================================

This pipeline:
1. Loads NASA Power data for 62 3T regions
2. Adds contextual features (temporal, geographical, climatic)
3. Trains 3 global LSTM models (radiation, wind, rainfall)
4. Makes 5-year predictions for all regions
5. Generates energy potential reports
6. Creates visualizations

Requirements:
- NASA Power data in NASA_Power_Data_2019-2025/ directory
- Python packages: tensorflow, pandas, numpy, scikit-learn, matplotlib
"""

import os
import sys
import time
import argparse
from datetime import datetime

def print_header(text):
    """Print formatted header"""
    print("\n" + "=" * 80)
    print(text.center(80))
    print("=" * 80)

def run_training():
    """Run the training pipeline"""
    print_header("TRAINING PHASE")
    
    print("\n🚀 Starting model training...")
    print("This will train 3 global models with contextual features.")
    print("Expected time: 2-3 hours\n")
    
    start_time = time.time()
    
    # Import and run training
    try:
        from train_models import main as train_main
        train_main()
        
        elapsed_time = time.time() - start_time
        print(f"\n⏱️ Training completed in {elapsed_time/60:.1f} minutes")
        return True
        
    except Exception as e:
        print(f"\n❌ Training failed: {e}")
        return False

def run_prediction():
    """Run the prediction pipeline"""
    print_header("PREDICTION PHASE")
    
    print("\n🎯 Starting 5-year predictions...")
    print("This will generate predictions for all 62 regions.")
    print("Expected time: 5-10 minutes\n")
    
    start_time = time.time()
    
    # Import and run prediction
    try:
        from prediction_system import main as predict_main
        predict_main()
        
        elapsed_time = time.time() - start_time
        print(f"\n⏱️ Predictions completed in {elapsed_time/60:.1f} minutes")
        return True
        
    except Exception as e:
        print(f"\n❌ Prediction failed: {e}")
        return False

def run_visualization():
    """Run the visualization pipeline"""
    print_header("VISUALIZATION PHASE")
    
    print("\n📊 Creating visualizations and reports...")
    print("This will generate plots and analysis reports.")
    print("Expected time: 2-5 minutes\n")
    
    start_time = time.time()
    
    # Import and run visualization
    try:
        from visualization import main as viz_main
        viz_main()
        
        elapsed_time = time.time() - start_time
        print(f"\n⏱️ Visualization completed in {elapsed_time/60:.1f} minutes")
        return True
        
    except Exception as e:
        print(f"\n❌ Visualization failed: {e}")
        return False

def check_requirements():
    """Check if all requirements are met"""
    print("\n🔍 Checking requirements...")
    
    issues = []
    
    # Check data directory
    if not os.path.exists("NASA_Power_Data_2019-2025"):
        issues.append("Data directory 'NASA_Power_Data_2019-2025' not found")
    else:
        # Count JSON files
        json_count = 0
        for root, dirs, files in os.walk("NASA_Power_Data_2019-2025"):
            json_count += len([f for f in files if f.endswith('.json')])
        print(f"  ✅ Found {json_count} data files")
        
    # Check Python packages
    required_packages = ['tensorflow', 'pandas', 'numpy', 'sklearn', 'matplotlib', 'seaborn']
    for package in required_packages:
        try:
            __import__(package)
            print(f"  ✅ {package} installed")
        except ImportError:
            issues.append(f"Package '{package}' not installed")
            
    if issues:
        print("\n❌ Requirements check failed:")
        for issue in issues:
            print(f"  • {issue}")
        return False
    else:
        print("\n✅ All requirements met!")
        return True

def main():
    """Main pipeline runner"""
    parser = argparse.ArgumentParser(description='Run 5-Year Weather Prediction Pipeline')
    parser.add_argument('--phase', choices=['all', 'train', 'predict', 'visualize'], 
                      default='all', help='Which phase to run')
    parser.add_argument('--skip-checks', action='store_true', 
                      help='Skip requirement checks')
    
    args = parser.parse_args()
    
    print_header("5-YEAR WEATHER PREDICTION PIPELINE")
    print(f"\nStart Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Phase: {args.phase.upper()}")
    
    # Check requirements
    if not args.skip_checks:
        if not check_requirements():
            print("\n⚠️ Please fix the requirements before continuing.")
            sys.exit(1)
    
    total_start_time = time.time()
    
    # Run phases based on argument
    if args.phase == 'all':
        # Run complete pipeline
        success = True
        
        # Training
        if success:
            success = run_training()
            
        # Prediction
        if success:
            success = run_prediction()
            
        # Visualization
        if success:
            success = run_visualization()
            
    elif args.phase == 'train':
        success = run_training()
        
    elif args.phase == 'predict':
        success = run_prediction()
        
    elif args.phase == 'visualize':
        success = run_visualization()
    
    # Final summary
    total_elapsed = time.time() - total_start_time
    
    print_header("PIPELINE COMPLETE" if success else "PIPELINE FAILED")
    
    if success:
        print(f"\n✅ All phases completed successfully!")
        print(f"⏱️ Total time: {total_elapsed/60:.1f} minutes")
        
        print("\n📁 Output files:")
        print("  Models:")
        print("    • models/model_global_radiasi.h5")
        print("    • models/model_global_angin.h5")
        print("    • models/model_global_hujan.h5")
        print("  Scalers:")
        print("    • scalers/scaler_radiasi.pkl")
        print("    • scalers/scaler_angin.pkl")
        print("    • scalers/scaler_hujan.pkl")
        print("  Results:")
        print("    • results/predictions_5_years.json")
        print("    • results/prediction_summary.json")
        print("    • results/energy_potential_report.json")
        print("    • results/final_report.txt")
        print("  Plots:")
        print("    • plots/energy_potential_analysis.png")
        print("    • plots/provincial_summary.png")
        print("    • plots/regions/*.png")
        
    else:
        print(f"\n❌ Pipeline failed after {total_elapsed/60:.1f} minutes")
        print("Please check the error messages above.")
    
    print(f"\nEnd Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

if __name__ == "__main__":
    main()