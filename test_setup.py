#!/usr/bin/env python3
"""
Simple test script to validate the MLflow + SGD setup works correctly.
Run this after installing requirements to ensure everything is working.
"""

import sys
import subprocess
import importlib

def test_imports():
    """Test that all required packages can be imported."""
    print("🔍 Testing package imports...")
    
    required_packages = [
        'mlflow',
        'sklearn', 
        'numpy',
        'pandas',
        'matplotlib',
        'seaborn'
    ]
    
    failed_imports = []
    
    for package in required_packages:
        try:
            importlib.import_module(package)
            print(f"  ✅ {package}")
        except ImportError as e:
            print(f"  ❌ {package}: {e}")
            failed_imports.append(package)
    
    if failed_imports:
        print(f"\n❌ Failed to import: {', '.join(failed_imports)}")
        print("💡 Run: pip install -r requirements.txt")
        return False
    
    print("✅ All packages imported successfully!")
    return True

def test_mlflow_functionality():
    """Test basic MLflow functionality."""
    print("\n🔍 Testing MLflow functionality...")
    
    try:
        import mlflow
        import mlflow.sklearn
        from sklearn.datasets import load_diabetes
        from sklearn.model_selection import train_test_split
        from sklearn.linear_model import SGDRegressor
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
        
        # Test dataset loading
        data = load_diabetes()
        X, y = data.data, data.target
        print(f"  ✅ Dataset loaded: {X.shape[0]} samples, {X.shape[1]} features")
        
        # Test data splitting
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        print(f"  ✅ Data split: {X_train.shape[0]} train, {X_test.shape[0]} test")
        
        # Test model creation and training
        model = make_pipeline(
            StandardScaler(),
            SGDRegressor(max_iter=100, random_state=42)
        )
        model.fit(X_train, y_train)
        print("  ✅ Model trained successfully")
        
        # Test predictions and metrics
        y_pred = model.predict(X_test)
        mse = mean_squared_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)
        
        print(f"  ✅ Predictions made - MSE: {mse:.2f}, R²: {r2:.3f}, MAE: {mae:.2f}")
        
        # Test MLflow experiment creation
        mlflow.set_experiment("test_experiment")
        print("  ✅ MLflow experiment created")
        
        return True
        
    except Exception as e:
        print(f"  ❌ MLflow test failed: {e}")
        return False

def test_main_script():
    """Test that the main script can be imported and run with help."""
    print("\n🔍 Testing main script...")
    
    try:
        # Test script import
        import mlflow_fundamentals
        print("  ✅ Main script imported successfully")
        
        # Test argument parsing
        import argparse
        parser = argparse.ArgumentParser()
        args = mlflow_fundamentals.parse_args()
        print("  ✅ Argument parsing works")
        
        return True
        
    except Exception as e:
        print(f"  ❌ Main script test failed: {e}")
        return False

def main():
    """Run all tests."""
    print("🧪 MLflow SGD Diabetes - Setup Validation Test")
    print("=" * 50)
    
    tests = [
        ("Package Imports", test_imports),
        ("MLflow Functionality", test_mlflow_functionality), 
        ("Main Script", test_main_script)
    ]
    
    results = []
    for test_name, test_func in tests:
        try:
            result = test_func()
            results.append((test_name, result))
        except Exception as e:
            print(f"  ❌ {test_name} crashed: {e}")
            results.append((test_name, False))
    
    # Summary
    print("\n" + "=" * 50)
    print("📊 TEST SUMMARY")
    print("=" * 50)
    
    passed = 0
    for test_name, result in results:
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"{status} {test_name}")
        if result:
            passed += 1
    
    print(f"\n🎯 Results: {passed}/{len(results)} tests passed")
    
    if passed == len(results):
        print("🎉 All tests passed! Your setup is ready to go.")
        print("\n💡 Next steps:")
        print("  1. Run: python mlflow_fundamentals.py")
        print("  2. Start MLflow UI: mlflow ui")
        print("  3. Open: http://127.0.0.1:5000")
    else:
        print("⚠️  Some tests failed. Please check the errors above.")
        sys.exit(1)

if __name__ == "__main__":
    main()
