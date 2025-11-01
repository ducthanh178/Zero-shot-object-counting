"""Visualization tools for zero-shot counting."""

import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import cv2
from PIL import Image
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any


class Visualizer:
    """Visualization utility for counting results."""
    
    def __init__(self, save_dir: str = "./results/visualizations"):
        """Initialize visualizer.
        
        Args:
            save_dir: Directory to save visualizations
        """
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        
        # Set style
        sns.set_style("whitegrid")
        plt.rcParams['figure.figsize'] = (12, 8)
        plt.rcParams['font.size'] = 10
    
    def plot_similarity_map(
        self,
        similarity_map: np.ndarray,
        image: Optional[np.ndarray] = None,
        predicted_count: Optional[int] = None,
        ground_truth: Optional[int] = None,
        save_path: Optional[str] = None,
        show: bool = False
    ):
        """Plot similarity map with optional overlay.
        
        Args:
            similarity_map: 2D similarity map
            image: Original image for overlay
            predicted_count: Predicted count
            ground_truth: Ground truth count
            save_path: Path to save figure
            show: Whether to display figure
        """
        fig, axes = plt.subplots(1, 2 if image is not None else 1, 
                                 figsize=(15, 6))
        
        if image is None:
            axes = [axes]
        
        # Plot similarity map
        im = axes[0].imshow(similarity_map, cmap='jet')
        axes[0].set_title('Similarity Map')
        axes[0].axis('off')
        plt.colorbar(im, ax=axes[0], fraction=0.046)
        
        # Plot overlay if image provided
        if image is not None:
            # Resize similarity map to match image
            h, w = image.shape[:2]
            sim_resized = cv2.resize(similarity_map, (w, h))
            
            # Create heatmap overlay
            heatmap = (sim_resized * 255).astype(np.uint8)
            heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
            
            # Blend
            if len(image.shape) == 2:
                image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
            overlay = cv2.addWeighted(image, 0.6, heatmap, 0.4, 0)
            
            axes[1].imshow(overlay)
            axes[1].set_title('Heatmap Overlay')
            axes[1].axis('off')
        
        # Add title with counts
        if predicted_count is not None or ground_truth is not None:
            title = ""
            if predicted_count is not None:
                title += f"Predicted: {predicted_count}"
            if ground_truth is not None:
                title += f" | Ground Truth: {ground_truth}"
                if predicted_count is not None:
                    error = abs(predicted_count - ground_truth)
                    title += f" | Error: {error}"
            
            fig.suptitle(title, fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"✓ Saved to: {save_path}")
        
        if show:
            plt.show()
        else:
            plt.close()
    
    def plot_predictions_vs_ground_truth(
        self,
        predictions: List[int],
        ground_truth: List[int],
        save_path: Optional[str] = None,
        show: bool = False
    ):
        """Plot scatter of predictions vs ground truth.
        
        Args:
            predictions: List of predicted counts
            ground_truth: List of ground truth counts
            save_path: Path to save figure
            show: Whether to display figure
        """
        fig, ax = plt.subplots(figsize=(10, 10))
        
        # Scatter plot
        ax.scatter(ground_truth, predictions, alpha=0.6, s=50)
        
        # Perfect prediction line
        max_val = max(max(ground_truth), max(predictions))
        ax.plot([0, max_val], [0, max_val], 'r--', label='Perfect Prediction', linewidth=2)
        
        # Labels and title
        ax.set_xlabel('Ground Truth Count', fontsize=12)
        ax.set_ylabel('Predicted Count', fontsize=12)
        ax.set_title('Predictions vs Ground Truth', fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Equal aspect
        ax.set_aspect('equal')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"✓ Saved to: {save_path}")
        
        if show:
            plt.show()
        else:
            plt.close()
    
    def plot_error_distribution(
        self,
        predictions: List[int],
        ground_truth: List[int],
        save_path: Optional[str] = None,
        show: bool = False
    ):
        """Plot error distribution histogram.
        
        Args:
            predictions: List of predicted counts
            ground_truth: List of ground truth counts
            save_path: Path to save figure
            show: Whether to display figure
        """
        errors = np.array(predictions) - np.array(ground_truth)
        
        fig, axes = plt.subplots(1, 2, figsize=(15, 5))
        
        # Error histogram
        axes[0].hist(errors, bins=30, edgecolor='black', alpha=0.7)
        axes[0].axvline(0, color='red', linestyle='--', linewidth=2, label='Zero Error')
        axes[0].set_xlabel('Error (Predicted - Ground Truth)', fontsize=12)
        axes[0].set_ylabel('Frequency', fontsize=12)
        axes[0].set_title('Error Distribution', fontsize=14, fontweight='bold')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # Absolute error histogram
        abs_errors = np.abs(errors)
        axes[1].hist(abs_errors, bins=30, edgecolor='black', alpha=0.7, color='orange')
        axes[1].set_xlabel('Absolute Error', fontsize=12)
        axes[1].set_ylabel('Frequency', fontsize=12)
        axes[1].set_title('Absolute Error Distribution', fontsize=14, fontweight='bold')
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"✓ Saved to: {save_path}")
        
        if show:
            plt.show()
        else:
            plt.close()
    
    def plot_weather_comparison(
        self,
        results_by_weather: Dict[str, Dict[str, Any]],
        save_path: Optional[str] = None,
        show: bool = False
    ):
        """Plot comparison across weather conditions.
        
        Args:
            results_by_weather: Dictionary with weather as key and metrics as value
            save_path: Path to save figure
            show: Whether to display figure
        """
        weather_conditions = list(results_by_weather.keys())
        mae_values = [results_by_weather[w]['mae'] for w in weather_conditions]
        rmse_values = [results_by_weather[w]['rmse'] for w in weather_conditions]
        
        fig, axes = plt.subplots(1, 2, figsize=(15, 5))
        
        # MAE comparison
        axes[0].bar(weather_conditions, mae_values, alpha=0.7, color=['gold', 'skyblue', 'lightgray'])
        axes[0].set_ylabel('MAE', fontsize=12)
        axes[0].set_title('Mean Absolute Error by Weather', fontsize=14, fontweight='bold')
        axes[0].grid(True, alpha=0.3, axis='y')
        
        # RMSE comparison
        axes[1].bar(weather_conditions, rmse_values, alpha=0.7, color=['gold', 'skyblue', 'lightgray'])
        axes[1].set_ylabel('RMSE', fontsize=12)
        axes[1].set_title('Root Mean Square Error by Weather', fontsize=14, fontweight='bold')
        axes[1].grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"✓ Saved to: {save_path}")
        
        if show:
            plt.show()
        else:
            plt.close()
    
    def create_results_summary(
        self,
        metrics: Dict[str, Any],
        sample_images: List[Tuple[np.ndarray, np.ndarray, int, int]],
        save_path: Optional[str] = None,
        show: bool = False
    ):
        """Create comprehensive results summary figure.
        
        Args:
            metrics: Dictionary of evaluation metrics
            sample_images: List of (image, similarity_map, pred, gt) tuples
            save_path: Path to save figure
            show: Whether to display figure
        """
        n_samples = min(len(sample_images), 6)
        
        fig = plt.figure(figsize=(20, 12))
        gs = fig.add_gridspec(3, 4, hspace=0.3, wspace=0.3)
        
        # Metrics text
        ax_text = fig.add_subplot(gs[0, :2])
        ax_text.axis('off')
        
        metrics_text = f"""
        EVALUATION METRICS
        {'='*40}
        
        MAE:  {metrics['mae']:.4f}
        RMSE: {metrics['rmse']:.4f}
        MSE:  {metrics['mse']:.4f}
        
        Accuracy within 1: {metrics.get('accuracy_within_1', 0):.2f}%
        Accuracy within 3: {metrics.get('accuracy_within_3', 0):.2f}%
        Accuracy within 5: {metrics.get('accuracy_within_5', 0):.2f}%
        
        Mean Prediction:   {metrics['mean_prediction']:.2f}
        Mean Ground Truth: {metrics['mean_ground_truth']:.2f}
        """
        
        ax_text.text(0.1, 0.5, metrics_text, fontsize=12, 
                    verticalalignment='center', family='monospace')
        
        # Sample images
        for idx, (image, sim_map, pred, gt) in enumerate(sample_images[:n_samples]):
            row = idx // 2 + 1
            col = (idx % 2) * 2
            
            # Original image
            ax_img = fig.add_subplot(gs[row, col])
            ax_img.imshow(image)
            ax_img.set_title(f'Sample {idx+1}\nPred: {pred} | GT: {gt}')
            ax_img.axis('off')
            
            # Similarity map
            ax_sim = fig.add_subplot(gs[row, col+1])
            ax_sim.imshow(sim_map, cmap='jet')
            ax_sim.set_title(f'Error: {abs(pred-gt)}')
            ax_sim.axis('off')
        
        plt.suptitle('Zero-Shot Car Counting Results', 
                    fontsize=16, fontweight='bold', y=0.98)
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"✓ Saved to: {save_path}")
        
        if show:
            plt.show()
        else:
            plt.close()


