"""Evaluation metrics for counting tasks."""

import numpy as np
from typing import List, Union, Dict, Any


def compute_mae(predictions: Union[List[int], np.ndarray], 
                ground_truth: Union[List[int], np.ndarray]) -> float:
    """Compute Mean Absolute Error.
    
    MAE = (1/N) * Σ|predicted - actual|
    
    Args:
        predictions: Predicted counts
        ground_truth: Ground truth counts
        
    Returns:
        MAE value
    """
    predictions = np.array(predictions)
    ground_truth = np.array(ground_truth)
    
    mae = np.mean(np.abs(predictions - ground_truth))
    return float(mae)


def compute_rmse(predictions: Union[List[int], np.ndarray], 
                 ground_truth: Union[List[int], np.ndarray]) -> float:
    """Compute Root Mean Square Error.
    
    RMSE = sqrt((1/N) * Σ(predicted - actual)²)
    
    Args:
        predictions: Predicted counts
        ground_truth: Ground truth counts
        
    Returns:
        RMSE value
    """
    predictions = np.array(predictions)
    ground_truth = np.array(ground_truth)
    
    rmse = np.sqrt(np.mean((predictions - ground_truth) ** 2))
    return float(rmse)


def compute_mse(predictions: Union[List[int], np.ndarray], 
                ground_truth: Union[List[int], np.ndarray]) -> float:
    """Compute Mean Square Error.
    
    MSE = (1/N) * Σ(predicted - actual)²
    
    Args:
        predictions: Predicted counts
        ground_truth: Ground truth counts
        
    Returns:
        MSE value
    """
    predictions = np.array(predictions)
    ground_truth = np.array(ground_truth)
    
    mse = np.mean((predictions - ground_truth) ** 2)
    return float(mse)


def accuracy_within_k(predictions: Union[List[int], np.ndarray], 
                      ground_truth: Union[List[int], np.ndarray],
                      k: int = 1) -> float:
    """Compute accuracy within K threshold.
    
    Percentage of predictions where |predicted - actual| <= k
    
    Args:
        predictions: Predicted counts
        ground_truth: Ground truth counts
        k: Threshold value
        
    Returns:
        Accuracy as percentage (0-100)
    """
    predictions = np.array(predictions)
    ground_truth = np.array(ground_truth)
    
    errors = np.abs(predictions - ground_truth)
    within_k = np.sum(errors <= k)
    accuracy = (within_k / len(predictions)) * 100.0
    
    return float(accuracy)


def compute_relative_error(predictions: Union[List[int], np.ndarray], 
                           ground_truth: Union[List[int], np.ndarray]) -> np.ndarray:
    """Compute relative error for each sample.
    
    Relative error = |predicted - actual| / actual
    
    Args:
        predictions: Predicted counts
        ground_truth: Ground truth counts
        
    Returns:
        Array of relative errors
    """
    predictions = np.array(predictions, dtype=float)
    ground_truth = np.array(ground_truth, dtype=float)
    
    # Avoid division by zero
    ground_truth_safe = np.where(ground_truth == 0, 1, ground_truth)
    relative_errors = np.abs(predictions - ground_truth) / ground_truth_safe
    
    return relative_errors


def compute_all_metrics(predictions: Union[List[int], np.ndarray], 
                       ground_truth: Union[List[int], np.ndarray],
                       k_values: List[int] = [1, 2, 3, 5]) -> Dict[str, Any]:
    """Compute all evaluation metrics.
    
    Args:
        predictions: Predicted counts
        ground_truth: Ground truth counts
        k_values: List of K values for accuracy_within_k
        
    Returns:
        Dictionary containing all metrics
    """
    metrics = {
        'mae': compute_mae(predictions, ground_truth),
        'rmse': compute_rmse(predictions, ground_truth),
        'mse': compute_mse(predictions, ground_truth),
        'mean_prediction': float(np.mean(predictions)),
        'mean_ground_truth': float(np.mean(ground_truth)),
        'std_prediction': float(np.std(predictions)),
        'std_ground_truth': float(np.std(ground_truth)),
    }
    
    # Add accuracy within K for each K value
    for k in k_values:
        metrics[f'accuracy_within_{k}'] = accuracy_within_k(
            predictions, ground_truth, k
        )
    
    # Add relative error statistics
    rel_errors = compute_relative_error(predictions, ground_truth)
    metrics['mean_relative_error'] = float(np.mean(rel_errors))
    metrics['median_relative_error'] = float(np.median(rel_errors))
    
    return metrics


def print_metrics(metrics: Dict[str, Any], title: str = "Evaluation Metrics"):
    """Pretty print metrics.
    
    Args:
        metrics: Dictionary of metrics
        title: Title for the metrics display
    """
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")
    
    # Main metrics
    print(f"\n  📊 Main Metrics:")
    print(f"     MAE:  {metrics['mae']:.4f}")
    print(f"     RMSE: {metrics['rmse']:.4f}")
    print(f"     MSE:  {metrics['mse']:.4f}")
    
    # Accuracy within K
    print(f"\n  🎯 Accuracy within K:")
    for key, value in metrics.items():
        if key.startswith('accuracy_within_'):
            k = key.split('_')[-1]
            print(f"     K={k}: {value:.2f}%")
    
    # Statistics
    print(f"\n  📈 Statistics:")
    print(f"     Mean Prediction:    {metrics['mean_prediction']:.2f}")
    print(f"     Mean Ground Truth:  {metrics['mean_ground_truth']:.2f}")
    print(f"     Std Prediction:     {metrics['std_prediction']:.2f}")
    print(f"     Std Ground Truth:   {metrics['std_ground_truth']:.2f}")
    
    # Relative errors
    if 'mean_relative_error' in metrics:
        print(f"\n  📉 Relative Errors:")
        print(f"     Mean:   {metrics['mean_relative_error']:.4f}")
        print(f"     Median: {metrics['median_relative_error']:.4f}")
    
    print(f"\n{'='*60}\n")


