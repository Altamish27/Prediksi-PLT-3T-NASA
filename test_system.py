"""
Test script to verify the system components
"""

import os
import json
import sys

def test_imports():
    """Test if all modules can be imported"""
    print("🧪 Testing imports...")
    
    modules = [
        'contextual_features',
        'data_loader',
        'model_architecture',
        'train_models',
        'prediction_system',
        'visualization'
    ]
    
    success = True
    for module in modules:
        try:
            __import__(module)
            print(f"  ✅ {module}")
        except ImportError as e:
            print(f"  ❌ {module}: {e}")
            success = False
            
    return success

def test_data_loading():
    """Test data loading"""
    print("\n🧪 Testing data loading...")
    
    try:
        from data_loader import NASAPowerDataLoader
        
        loader = NASAPowerDataLoader()
        loader.load_all_data()
        
        if len(loader.all_data) > 0:
            print(f"  ✅ Loaded {len(loader.all_data)} regions")
            
            # Test data preparation
            for pred_type in ['radiasi']:
                X_weather, X_context, y = loader.get_training_data(pred_type)
                if X_weather is not None:
                    print(f"  ✅ Prepared {pred_type} data: {X_weather.shape}")
                else:
                    print(f"  ❌ Failed to prepare {pred_type} data")
                break  # Just test one type
            
            return True
        else:
            print("  ❌ No data loaded")
            return False
            
    except Exception as e:
        print(f"  ❌ Error: {e}")
        return False

def test_model_creation():
    """Test model creation"""
    print("\n🧪 Testing model creation...")
    
    try:
        from model_architecture import ContextualLSTMModel
        
        # Test model creation
        model = ContextualLSTMModel(
            weather_shape=(60, 7),
            context_shape=(60, 14),
            output_length=1825
        )
        model.build_model()
        
        print("  ✅ Model created successfully")
        return True
        
    except Exception as e:
        print(f"  ❌ Error: {e}")
        return False

def main():
    """Run all tests"""
    print("=" * 60)
    print("SYSTEM TEST")
    print("=" * 60)
    
    tests = [
        ("Imports", test_imports),
        ("Data Loading", test_data_loading),
        ("Model Creation", test_model_creation)
    ]
    
    results = []
    for test_name, test_func in tests:
        print(f"\n{'='*60}")
        print(f"Running: {test_name}")
        print('='*60)
        results.append((test_name, test_func()))
    
    # Summary
    print("\n" + "=" * 60)
    print("TEST SUMMARY")
    print("=" * 60)
    
    all_passed = True
    for test_name, passed in results:
        status = "✅ PASSED" if passed else "❌ FAILED"
        print(f"{test_name}: {status}")
        if not passed:
            all_passed = False
            
    if all_passed:
        print("\n✅ All tests passed! System is ready.")
        print("\nTo run the full pipeline:")
        print("  python run_pipeline.py")
    else:
        print("\n❌ Some tests failed. Please check the errors above.")
        
    return all_passed

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)