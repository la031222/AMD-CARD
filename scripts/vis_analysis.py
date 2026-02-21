
import os
import numpy as np
import matplotlib.pyplot as plt
import glob
import re

def load_results(result_dir):
    """
    Load metrics and predictions from the results directory.
    Returns a dictionary structured by dataset -> model_variant -> data
    """
    data = {}
    
    # Iterate over all subdirectories in results/
    for folder_name in os.listdir(result_dir):
        folder_path = os.path.join(result_dir, folder_name)
        if not os.path.isdir(folder_path):
            continue
            
        # Parse folder name to extract dataset and model variant
        # Format: task_name_model_id_model_data_...
        # We focused on model_id which contains dataset and variant info in our script
        # Example: long_term_forecast_ETTm1_96_96_Baseline_CARD_ETTm1_...
        
        parts = folder_name.split('_')
        
        # Heuristic to find dataset and variant
        # Our model_id pattern: {Dataset}_96_96_{Variant}
        # Variant is 'Baseline' or 'AMD_CARD'
        
        dataset = None
        variant = None
        
        if 'Baseline' in folder_name:
            variant = 'Baseline'
        elif 'AMD_CARD' in folder_name:
            variant = 'AMD-CARD'
        else:
            continue
            
        # Extract dataset name (ETTm1, ETTm2, ETTh2)
        if 'ETTm1' in folder_name:
            dataset = 'ETTm1'
        elif 'ETTm2' in folder_name:
            dataset = 'ETTm2'
        elif 'ETTh2' in folder_name:
            dataset = 'ETTh2'
        elif 'ETTh1' in folder_name:
            dataset = 'ETTh1'
        
        if dataset and variant:
            if dataset not in data:
                data[dataset] = {}
            
            pred_path = os.path.join(folder_path, 'pred.npy')
            true_path = os.path.join(folder_path, 'true.npy')
            metrics_path = os.path.join(folder_path, 'metrics.npy')
            
            if os.path.exists(pred_path) and os.path.exists(true_path):
                data[dataset][variant] = {
                    'pred': np.load(pred_path),
                    'true': np.load(true_path),
                    'metrics': np.load(metrics_path) if os.path.exists(metrics_path) else None,
                    'path': folder_path
                }
                print(f"Loaded {dataset} - {variant}")
    
    return data

def calculate_metrics(pred, true):
    return np.mean((pred - true) ** 2), np.mean(np.abs(pred - true))

def plot_comparison(data, output_dir='vis_outputs'):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        
    for dataset, variants in data.items():
        if 'Baseline' in variants and 'AMD-CARD' in variants:
            print(f"Generating comparison for {dataset}...")
            
            base_pred = variants['Baseline']['pred']
            amd_pred = variants['AMD-CARD']['pred']
            true = variants['Baseline']['true'] # True should be same for both
            
            # Shape: [samples, pred_len, channels]
            # We usually plot the last channel (OT) or the first channel
            # For ETT datasets, last column is usually 'OT' (Oil Temperature)
            
            target_idx = -1 
            
            # 1. Metric Bar Chart
            base_mse, base_mae = calculate_metrics(base_pred, true)
            amd_mse, amd_mae = calculate_metrics(amd_pred, true)
            
            fig, ax = plt.subplots(1, 2, figsize=(12, 5))
            
            metrics = ['MSE', 'MAE']
            base_vals = [base_mse, base_mae]
            amd_vals = [amd_mse, amd_mae]
            
            x = np.arange(len(metrics))
            width = 0.35
            
            ax[0].bar(x - width/2, base_vals, width, label='Baseline')
            ax[0].bar(x + width/2, amd_vals, width, label='AMD-CARD')
            ax[0].set_xticks(x)
            ax[0].set_xticklabels(metrics)
            ax[0].set_title(f'{dataset} Performance Comparison')
            ax[0].legend()
            
            # 2. Prediction Visualization (Best Improvement Sample)
            # Find sample where AMD-CARD improved MSE the most over Baseline
            
            sample_mse_base = np.mean((base_pred - true)**2, axis=(1,2))
            sample_mse_amd = np.mean((amd_pred - true)**2, axis=(1,2))
            improvement = sample_mse_base - sample_mse_amd
            best_idx = np.argmax(improvement)
            
            ax[1].plot(true[best_idx, :, target_idx], label='Ground Truth', color='black', linewidth=2)
            ax[1].plot(base_pred[best_idx, :, target_idx], label='Baseline', linestyle='--', color='blue')
            ax[1].plot(amd_pred[best_idx, :, target_idx], label='AMD-CARD', color='red')
            ax[1].set_title(f'Best Improvement Sample (Idx: {best_idx})')
            ax[1].legend()
            
            plt.tight_layout()
            plt.savefig(os.path.join(output_dir, f'{dataset}_comparison.png'))
            plt.close()
            print(f"Saved {dataset}_comparison.png")

if __name__ == "__main__":
    result_dir = './results'
    data = load_results(result_dir)
    plot_comparison(data)
