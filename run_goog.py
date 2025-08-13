#!/usr/bin/env python3
"""
Script to run Latent ODE on GOOG stock data for extrapolation
20 days history -> 20 days prediction
Train: 70%, Test: 30%
"""

import os
import sys
import subprocess

def main():
    # Command to run latent ODE with GOOG dataset
    cmd = [
        "python3", "run_models.py",
        "--dataset", "goog",
        "--latent-ode",           # Use Latent ODE model
        "--extrap",               # Enable extrapolation mode
        "--timepoints", "40",     # Total time points (20 history + 20 prediction)
        "--niters", "200",        # Number of training iterations
        "-n", "500",              # Number of sequences to use
        "-b", "32",               # Batch size
        "--lr", "0.001",          # Learning rate
        "--rec-dims", "20",       # Recognition dimension
        "--latents", "10",        # Latent space dimension
        "--gen-layers", "2",      # Generator layers
        "--rec-layers", "2",      # Recognition layers
        "--units", "50",          # Units per layer
        "--gru-units", "50",      # GRU units
        "--noise-weight", "0.01", # Noise weight
        "--max-t", "1.0",         # Max time
        "--save", "goog_experiments/"  # Save directory
    ]
    
    print("Running Latent ODE on GOOG dataset...")
    print("Command:", " ".join(cmd))
    print()
    
    # Run the command
    try:
        result = subprocess.run(cmd, check=True, capture_output=False)
        print("\nTraining completed successfully!")
    except subprocess.CalledProcessError as e:
        print(f"\nError occurred: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main() 