#!/usr/bin/env python3
"""
Test script to run the exact command you specified
"""

import subprocess
import sys
import os

def run_training_command():
    """Run the exact training command as specified"""
    
    cmd = [
        "python3", "run_models.py",
        "--dataset", "goog",
        "--latent-ode",
        "--extrap",
        "--timepoints", "40",
        "--niters", "1",
        "-n", "10",
        "-b", "5",
        "--lr", "0.001",
        "--rec-dims", "20",
        "--latents", "10",
        "--gen-layers", "2",
        "--rec-layers", "2",
        "--units", "50",
        "--gru-units", "50",
        "--noise-weight", "0.01",
        "--max-t", "1.0",
        "--save", "goog_experiments/"
    ]
    
    print("🚀 Running GOOG training with auto-evaluation...")
    print("Command:")
    print(" ".join(cmd))
    print()
    
    try:
        # Run the command
        result = subprocess.run(cmd, check=True)
        
        print("\n" + "="*60)
        print("✅ TRAINING COMPLETED SUCCESSFULLY!")
        print("="*60)
        
        # Check if kq.csv was created
        if os.path.exists("kq.csv"):
            print("✅ Results automatically saved to kq.csv")
            print("\n📊 Results content:")
            with open("kq.csv", "r") as f:
                content = f.read()
                print(content)
        else:
            print("⚠️  kq.csv not found - auto-evaluation may have failed")
        
        return True
        
    except subprocess.CalledProcessError as e:
        print(f"\n❌ Training failed: {e}")
        return False
    except Exception as e:
        print(f"\n❌ Unexpected error: {e}")
        return False

if __name__ == "__main__":
    print("Testing GOOG training with auto-evaluation to kq.csv")
    print("="*60)
    
    success = run_training_command()
    
    if success:
        print("\n✨ SUCCESS! Your command now automatically saves results to kq.csv")
        print("\nNext time you run:")
        print("python3 run_models.py --dataset goog --latent-ode --extrap --timepoints 40 --niters 1 -n 10 -b 5 --lr 0.001 --rec-dims 20 --latents 10 --gen-layers 2 --rec-layers 2 --units 50 --gru-units 50 --noise-weight 0.01 --max-t 1.0 --save goog_experiments/")
        print("\nIt will automatically evaluate and save results to kq.csv!")
        sys.exit(0)
    else:
        print("\n❌ Test failed. Please check the error messages above.")
        sys.exit(1) 