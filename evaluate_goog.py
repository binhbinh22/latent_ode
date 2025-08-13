#!/usr/bin/env python3
"""
Script to evaluate Latent ODE on GOOG stock data and save results to CSV
"""

import os
import sys
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import argparse
from sklearn.metrics import mean_squared_error, mean_absolute_error
import time
import datetime

# Add project path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import lib.utils as utils
from lib.parse_datasets import parse_datasets
from lib.create_latent_ode_model import create_LatentODE_model
from lib.utils import compute_loss_all_batches

def denormalize_data(normalized_data, data_min, data_max):
    """Denormalize data from [0,1] back to original scale"""
    return normalized_data * (data_max - data_min) + data_min

def calculate_metrics(y_true, y_pred):
    """Calculate MSE and MAE metrics"""
    # Flatten arrays for metric calculation
    y_true_flat = y_true.flatten()
    y_pred_flat = y_pred.flatten()
    
    mse = mean_squared_error(y_true_flat, y_pred_flat)
    mae = mean_absolute_error(y_true_flat, y_pred_flat)
    
    return mse, mae

def evaluate_model(args, model, data_objects, device):
    """Evaluate model and return predictions and metrics"""
    
    # Get test data
    test_dataloader = data_objects["test_dataloader"]
    n_test_batches = data_objects["n_test_batches"]
    
    # Get data normalization parameters
    prices_min = data_objects.get("prices_min", 0)
    prices_max = data_objects.get("prices_max", 1)
    
    model.eval()
    all_predictions = []
    all_ground_truth = []
    all_observed = []
    
    with torch.no_grad():
        for i in range(n_test_batches):
            batch_dict = utils.get_next_batch(test_dataloader)
            
            # Get predictions
            pred_y, info = model.get_reconstruction(
                batch_dict["tp_to_predict"], 
                batch_dict["observed_data"], 
                batch_dict["observed_tp"], 
                mask=batch_dict["observed_mask"], 
                n_traj_samples=1, 
                mode="extrap"
            )
            
            # Convert to numpy for metric calculation
            pred_y_np = pred_y[0].cpu().numpy()  # [n_traj, n_timepoints, n_dims]
            ground_truth_np = batch_dict["data_to_predict"].cpu().numpy()
            observed_np = batch_dict["observed_data"].cpu().numpy()
            
            all_predictions.append(pred_y_np)
            all_ground_truth.append(ground_truth_np)
            all_observed.append(observed_np)
    
    # Concatenate all batches
    predictions = np.concatenate(all_predictions, axis=0)
    ground_truth = np.concatenate(all_ground_truth, axis=0)
    observed = np.concatenate(all_observed, axis=0)
    
    # Denormalize data
    predictions_denorm = denormalize_data(predictions, prices_min, prices_max)
    ground_truth_denorm = denormalize_data(ground_truth, prices_min, prices_max)
    observed_denorm = denormalize_data(observed, prices_min, prices_max)
    
    # Calculate metrics
    mse, mae = calculate_metrics(ground_truth_denorm, predictions_denorm)
    
    return {
        'predictions': predictions_denorm,
        'ground_truth': ground_truth_denorm,
        'observed': observed_denorm,
        'mse': mse,
        'mae': mae
    }

def save_results_to_csv(args, results, filename="kq.csv"):
    """Save evaluation results to CSV file"""
    
    # Calculate sequence lengths
    seq_len = args.timepoints // 2  # History length
    pred_len = args.timepoints // 2  # Prediction length
    
    # Prepare result data
    result_data = {
        'symbol': 'GOOG',
        'seq_len': seq_len,
        'pred_len': pred_len,
        'MSE': results['mse'],
        'MAE': results['mae'],
        'latent_dims': args.latents,
        'rec_dims': args.rec_dims,
        'gen_layers': args.gen_layers,
        'rec_layers': args.rec_layers,
        'units': args.units,
        'gru_units': args.gru_units,
        'learning_rate': args.lr,
        'batch_size': args.batch_size,
        'n_iterations': args.niters,
        'noise_weight': args.noise_weight,
        'timestamp': datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }
    
    # Create DataFrame
    df = pd.DataFrame([result_data])
    
    # Save to CSV
    if os.path.exists(filename):
        # Append to existing file
        df.to_csv(filename, mode='a', header=False, index=False)
    else:
        # Create new file with header
        df.to_csv(filename, index=False)
    
    print(f"Results saved to {filename}")
    return result_data

def main():
    parser = argparse.ArgumentParser('Evaluate GOOG Latent ODE')
    
    # Dataset arguments
    parser.add_argument('--dataset', type=str, default='goog')
    parser.add_argument('-n', type=int, default=500)
    parser.add_argument('-b', '--batch-size', type=int, default=32)
    parser.add_argument('-t', '--timepoints', type=int, default=40)
    parser.add_argument('--max-t', type=float, default=1.0)
    parser.add_argument('--noise-weight', type=float, default=0.01)
    parser.add_argument('--extrap', action='store_true', default=True)
    
    # Model arguments
    parser.add_argument('-l', '--latents', type=int, default=10)
    parser.add_argument('--rec-dims', type=int, default=20)
    parser.add_argument('--gen-layers', type=int, default=2)
    parser.add_argument('--rec-layers', type=int, default=2)
    parser.add_argument('--units', type=int, default=50)
    parser.add_argument('--gru-units', type=int, default=50)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--niters', type=int, default=200)
    
    # Evaluation arguments
    parser.add_argument('--load', type=str, default=None, help="Path to trained model")
    parser.add_argument('--output', type=str, default="kq.csv", help="Output CSV filename")
    
    args = parser.parse_args()
    
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Load dataset
    print("Loading GOOG dataset...")
    data_objects = parse_datasets(args, device)
    input_dim = data_objects["input_dim"]
    
    # Create model
    print("Creating Latent ODE model...")
    model = create_LatentODE_model(args, input_dim, device)
    
    # Load trained weights if provided
    if args.load and os.path.exists(args.load):
        print(f"Loading model weights from {args.load}")
        checkpoint = torch.load(args.load, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        print("Warning: No trained model loaded. Using random initialization.")
    
    # Evaluate model
    print("Evaluating model...")
    results = evaluate_model(args, model, data_objects, device)
    
    # Print results
    print(f"\nEvaluation Results:")
    print(f"MSE: {results['mse']:.6f}")
    print(f"MAE: {results['mae']:.6f}")
    print(f"Sequence Length: {args.timepoints // 2}")
    print(f"Prediction Length: {args.timepoints // 2}")
    
    # Save results to CSV
    result_data = save_results_to_csv(args, results, args.output)
    
    print(f"\nSaved results:")
    for key, value in result_data.items():
        print(f"{key}: {value}")

if __name__ == "__main__":
    main() 