#!/usr/bin/env python3
"""
Quick test script for GOOG Latent ODE
Runs with minimal parameters to test the system
"""

import subprocess
import sys
import os

def run_quick_test():
    """Run a quick test with minimal parameters"""
    
    print("=" * 60)
    print("QUICK TEST: GOOG Latent ODE System")
    print("=" * 60)
    print("This will run a very quick test with minimal parameters")
    print("to verify the system is working correctly.\n")
    
    # Quick test with minimal parameters
    cmd = [
        "python3", "train_and_evaluate_goog.py",
        "--timepoints", "40",         # 20 history + 20 prediction
        "--niters", "5",              # Very few iterations for quick test
        "--n-samples", "50",          # Small dataset
        "--batch-size", "8",          # Small batch size
        "--lr", "0.01",               # Higher learning rate for quick convergence
        "--latents", "5",             # Smaller model
        "--rec-dims", "10",           # Smaller model
        "--gen-layers", "1",          # Simpler model
        "--rec-layers", "1",          # Simpler model
        "--units", "20",              # Smaller units
        "--gru-units", "20",          # Smaller units
        "--output-csv", "kq_test.csv" # Test output file
    ]
    
    print("Running command:")
    print(" ".join(cmd))
    print()
    
    try:
        # Run the test
        result = subprocess.run(cmd, check=True)
        
        print("\n" + "=" * 60)
        print("✅ QUICK TEST PASSED!")
        print("=" * 60)
        
        # Check if result file was created
        if os.path.exists("kq_test.csv"):
            print("✅ Result file 'kq_test.csv' was created successfully")
            
            # Show the results
            print("\nTest results:")
            with open("kq_test.csv", "r") as f:
                content = f.read()
                print(content)
        else:
            print("⚠️  Result file 'kq_test.csv' was not created")
        
        print("\nNext steps:")
        print("1. Run full training: python3 train_and_evaluate_goog.py")
        print("2. Check results in: kq.csv")
        print("3. Read usage guide: cat GOOG_USAGE.md")
        
        return True
        
    except subprocess.CalledProcessError as e:
        print("\n" + "=" * 60)
        print("❌ QUICK TEST FAILED!")
        print("=" * 60)
        print(f"Error: {e}")
        print("\nTroubleshooting steps:")
        print("1. Check if torchdiffeq is installed: pip install torchdiffeq")
        print("2. Check if GOOG.csv exists in current directory")
        print("3. Check if all required packages are installed")
        print("4. Try running with CPU only if GPU issues occur")
        
        return False
    
    except Exception as e:
        print(f"\n❌ Unexpected error: {e}")
        return False

def check_prerequisites():
    """Check if all required files and packages exist"""
    
    print("Checking prerequisites...")
    
    # Check required files
    required_files = [
        "GOOG.csv",
        "run_models.py", 
        "lib/parse_datasets.py",
        "evaluate_goog.py",
        "train_and_evaluate_goog.py"
    ]
    
    missing_files = []
    for file in required_files:
        if not os.path.exists(file):
            missing_files.append(file)
    
    if missing_files:
        print("❌ Missing required files:")
        for file in missing_files:
            print(f"   - {file}")
        return False
    
    print("✅ All required files found")
    
    # Check Python packages
    try:
        import torch
        import pandas
        import numpy
        import sklearn
        print("✅ Required Python packages found")
    except ImportError as e:
        print(f"❌ Missing Python package: {e}")
        return False
    
    # Try importing torchdiffeq
    try:
        import torchdiffeq
        print("✅ torchdiffeq package found")
    except ImportError:
        print("⚠️  torchdiffeq not found. Install with: pip install torchdiffeq")
        return False
    
    return True

if __name__ == "__main__":
    print("GOOG Latent ODE - Quick Test Script")
    print("This script will run a minimal test to verify everything works.\n")
    
    # Check prerequisites first
    if not check_prerequisites():
        print("\n❌ Prerequisites check failed. Please fix the issues above.")
        sys.exit(1)
    
    print("\n✅ Prerequisites check passed. Starting quick test...\n")
    
    # Run the quick test
    success = run_quick_test()
    
    if success:
        sys.exit(0)
    else:
        sys.exit(1) 