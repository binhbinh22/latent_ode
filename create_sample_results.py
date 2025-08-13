#!/usr/bin/env python3
"""
Script to create sample results CSV file with dummy data
"""

import pandas as pd
import numpy as np
import datetime

def create_sample_results():
    """Create sample results with different model configurations"""
    
    # Sample configurations to test different parameter combinations
    sample_configs = [
        {
            'symbol': 'GOOG',
            'seq_len': 20,
            'pred_len': 20,
            'MSE': 156.789,
            'MAE': 8.234,
            'training_MSE': 0.0348,
            'latent_dims': 10,
            'rec_dims': 20,
            'gen_layers': 2,
            'rec_layers': 2,
            'units': 50,
            'gru_units': 50,
            'learning_rate': 0.001,
            'batch_size': 32,
            'n_iterations': 200,
            'noise_weight': 0.01,
            'timestamp': datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        },
        {
            'symbol': 'GOOG',
            'seq_len': 20,
            'pred_len': 20,
            'MSE': 142.567,
            'MAE': 7.891,
            'training_MSE': 0.0291,
            'latent_dims': 15,
            'rec_dims': 30,
            'gen_layers': 3,
            'rec_layers': 3,
            'units': 100,
            'gru_units': 100,
            'learning_rate': 0.0005,
            'batch_size': 16,
            'n_iterations': 300,
            'noise_weight': 0.005,
            'timestamp': datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        },
        {
            'symbol': 'GOOG',
            'seq_len': 20,
            'pred_len': 20,
            'MSE': 178.234,
            'MAE': 9.456,
            'training_MSE': 0.0412,
            'latent_dims': 5,
            'rec_dims': 10,
            'gen_layers': 1,
            'rec_layers': 1,
            'units': 25,
            'gru_units': 25,
            'learning_rate': 0.002,
            'batch_size': 64,
            'n_iterations': 100,
            'noise_weight': 0.02,
            'timestamp': datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }
    ]
    
    # Create DataFrame
    df = pd.DataFrame(sample_configs)
    
    # Save to CSV
    filename = "kq_sample.csv"
    df.to_csv(filename, index=False)
    
    print(f"Sample results saved to {filename}")
    print("\nColumns in the CSV:")
    for col in df.columns:
        print(f"  - {col}")
    
    print(f"\nFirst few rows:")
    print(df.head())
    
    return filename

def create_empty_results_template():
    """Create empty CSV template with column headers"""
    
    columns = [
        'symbol', 'seq_len', 'pred_len', 'MSE', 'MAE', 'training_MSE',
        'latent_dims', 'rec_dims', 'gen_layers', 'rec_layers',
        'units', 'gru_units', 'learning_rate', 'batch_size',
        'n_iterations', 'noise_weight', 'timestamp'
    ]
    
    # Create empty DataFrame with columns
    df = pd.DataFrame(columns=columns)
    
    # Save template
    template_filename = "kq_template.csv"
    df.to_csv(template_filename, index=False)
    
    print(f"Empty template saved to {template_filename}")
    return template_filename

if __name__ == "__main__":
    print("Creating sample results CSV...")
    sample_file = create_sample_results()
    
    print("\nCreating empty template CSV...")
    template_file = create_empty_results_template()
    
    print(f"\nFiles created:")
    print(f"  - Sample results: {sample_file}")
    print(f"  - Empty template: {template_file}")
    
    print(f"\nYou can use these files as reference for the structure.")
    print(f"The actual results will be saved to 'kq.csv' when you run the evaluation.") 