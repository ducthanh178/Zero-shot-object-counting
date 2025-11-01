"""Helper functions for the project."""

import os
import json
import yaml
import random
import numpy as np
import torch
from pathlib import Path
from typing import Dict, Any, Union


def load_config(config_path: str) -> Dict[str, Any]:
    """Load configuration from YAML file.
    
    Args:
        config_path: Path to YAML config file
        
    Returns:
        Dictionary containing configuration
    """
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    return config


def set_seed(seed: int = 42):
    """Set random seed for reproducibility.
    
    Args:
        seed: Random seed value
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def create_output_dirs(config: Dict[str, Any]):
    """Create output directories if they don't exist.
    
    Args:
        config: Configuration dictionary
    """
    dirs_to_create = [
        config['evaluation']['visualizations_dir'],
        config['evaluation']['predictions_dir'],
        config['experiment']['results_dir'],
    ]
    
    for dir_path in dirs_to_create:
        Path(dir_path).mkdir(parents=True, exist_ok=True)
        print(f"✓ Created directory: {dir_path}")


def save_json(data: Dict[str, Any], filepath: str):
    """Save dictionary to JSON file.
    
    Args:
        data: Dictionary to save
        filepath: Output file path
    """
    # Create directory if it doesn't exist
    Path(filepath).parent.mkdir(parents=True, exist_ok=True)
    
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    print(f"✓ Saved to: {filepath}")


def load_json(filepath: str) -> Dict[str, Any]:
    """Load JSON file.
    
    Args:
        filepath: Path to JSON file
        
    Returns:
        Dictionary from JSON
    """
    with open(filepath, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return data


def format_time(seconds: float) -> str:
    """Format seconds to human-readable time string.
    
    Args:
        seconds: Time in seconds
        
    Returns:
        Formatted time string
    """
    if seconds < 60:
        return f"{seconds:.2f}s"
    elif seconds < 3600:
        minutes = seconds / 60
        return f"{minutes:.2f}min"
    else:
        hours = seconds / 3600
        return f"{hours:.2f}h"


def count_parameters(model: torch.nn.Module) -> int:
    """Count total trainable parameters in a model.
    
    Args:
        model: PyTorch model
        
    Returns:
        Number of trainable parameters
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def get_device(config: Dict[str, Any]) -> torch.device:
    """Get device for computation.
    
    Args:
        config: Configuration dictionary
        
    Returns:
        PyTorch device
    """
    device_name = config.get('model', {}).get('device', 'cuda')
    
    if device_name == 'cuda' and torch.cuda.is_available():
        device = torch.device('cuda')
        print(f"✓ Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device('cpu')
        print("✓ Using CPU")
    
    return device


