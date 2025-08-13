#!/usr/bin/env python3
"""
Complete script to train and evaluate Latent ODE on GOOG stock data
"""

import os
import sys
import subprocess
import argparse
import time

def train_model(args):
    """Train the Latent ODE model"""
    
    # Create experiment directory
    exp_dir = f"goog_experiments/exp_{int(time.time())}"
    os.makedirs(exp_dir, exist_ok=True)
    
    # Training command
    train_cmd = [
        "python3", "run_models.py",
        "--dataset", "goog",
        "--latent-ode",
        "--extrap",
        "--timepoints", str(args.timepoints),
        "--niters", str(args.niters),
        "-n", str(args.n_samples),
        "-b", str(args.batch_size),
        "--lr", str(args.lr),
        "--rec-dims", str(args.rec_dims),
        "--latents", str(args.latents),
        "--gen-layers", str(args.gen_layers),
        "--rec-layers", str(args.rec_layers),
        "--units", str(args.units),
        "--gru-units", str(args.gru_units),
        "--noise-weight", str(args.noise_weight),
        "--max-t", str(args.max_t),
        "--save", exp_dir + "/"
    ]
    
    print("Training Latent ODE model...")
    print("Command:", " ".join(train_cmd))
    print()
    
    try:
        result = subprocess.run(train_cmd, check=True)
        print("Training completed successfully!")
        
        # Find the saved model checkpoint
        ckpt_files = [f for f in os.listdir(exp_dir) if f.endswith('.ckpt')]
        if ckpt_files:
            ckpt_path = os.path.join(exp_dir, ckpt_files[0])
            print(f"Model saved to: {ckpt_path}")
            return ckpt_path
        else:
            print("Warning: No checkpoint file found after training")
            return None
            
    except subprocess.CalledProcessError as e:
        print(f"Training failed: {e}")
        return None

def evaluate_model(args, model_path=None):
    """Evaluate the model and save results to CSV"""
    
    eval_cmd = [
        "python3", "evaluate_goog.py",
        "--dataset", "goog",
        "--timepoints", str(args.timepoints),
        "-n", str(args.n_samples),
        "-b", str(args.batch_size),
        "--latents", str(args.latents),
        "--rec-dims", str(args.rec_dims),
        "--gen-layers", str(args.gen_layers),
        "--rec-layers", str(args.rec_layers),
        "--units", str(args.units),
        "--gru-units", str(args.gru_units),
        "--lr", str(args.lr),
        "--niters", str(args.niters),
        "--noise-weight", str(args.noise_weight),
        "--output", args.output_csv
    ]
    
    if model_path:
        eval_cmd.extend(["--load", model_path])
    
    print("Evaluating model...")
    print("Command:", " ".join(eval_cmd))
    print()
    
    try:
        result = subprocess.run(eval_cmd, check=True)
        print("Evaluation completed successfully!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"Evaluation failed: {e}")
        return False

def main():
    parser = argparse.ArgumentParser('Train and Evaluate GOOG Latent ODE')
    
    # Dataset parameters
    parser.add_argument('--timepoints', type=int, default=40, 
                       help='Total timepoints (20 history + 20 prediction)')
    parser.add_argument('-n', '--n-samples', type=int, default=500,
                       help='Number of training sequences')
    parser.add_argument('-b', '--batch-size', type=int, default=32,
                       help='Batch size')
    parser.add_argument('--max-t', type=float, default=1.0,
                       help='Max time for normalization')
    parser.add_argument('--noise-weight', type=float, default=0.01,
                       help='Noise weight')
    
    # Model parameters
    parser.add_argument('--latents', type=int, default=10,
                       help='Latent dimension')
    parser.add_argument('--rec-dims', type=int, default=20,
                       help='Recognition dimension')
    parser.add_argument('--gen-layers', type=int, default=2,
                       help='Generator layers')
    parser.add_argument('--rec-layers', type=int, default=2,
                       help='Recognition layers')
    parser.add_argument('--units', type=int, default=50,
                       help='Units per layer')
    parser.add_argument('--gru-units', type=int, default=50,
                       help='GRU units')
    
    # Training parameters
    parser.add_argument('--lr', type=float, default=0.001,
                       help='Learning rate')
    parser.add_argument('--niters', type=int, default=200,
                       help='Number of training iterations')
    
    # Output parameters
    parser.add_argument('--output-csv', type=str, default='kq.csv',
                       help='Output CSV filename')
    parser.add_argument('--skip-training', action='store_true',
                       help='Skip training, only evaluate')
    parser.add_argument('--model-path', type=str, default=None,
                       help='Path to pre-trained model for evaluation')
    
    args = parser.parse_args()
    
    print("GOOG Stock Price Prediction with Latent ODE")
    print("=" * 50)
    print(f"Configuration:")
    print(f"  Symbol: GOOG")
    print(f"  Sequence Length: {args.timepoints // 2} days")
    print(f"  Prediction Length: {args.timepoints // 2} days")
    print(f"  Training Samples: {args.n_samples}")
    print(f"  Batch Size: {args.batch_size}")
    print(f"  Learning Rate: {args.lr}")
    print(f"  Training Iterations: {args.niters}")
    print(f"  Latent Dimensions: {args.latents}")
    print(f"  Output CSV: {args.output_csv}")
    print()
    
    model_path = args.model_path
    
    if not args.skip_training:
        # Train the model
        model_path = train_model(args)
        if not model_path:
            print("Training failed. Proceeding with evaluation using random weights.")
    
    # Evaluate the model
    success = evaluate_model(args, model_path)
    
    if success:
        print(f"\nComplete! Results saved to {args.output_csv}")
        print(f"You can view the results with: cat {args.output_csv}")
    else:
        print("\nEvaluation failed.")
        sys.exit(1)

if __name__ == "__main__":
    main() 