"""Exemplar suitability regressor - core component of CVPR 2023 paper."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Any, List, Tuple
from pathlib import Path


class ExemplarRegressor(nn.Module):
    """Regressor to score patch suitability as counting exemplar.
    
    Following CVPR 2023 paper: learns to predict how suitable a patch is
    for being used as a counting exemplar.
    
    Input: CLIP patch features + class prototype similarity
    Output: Suitability score [0, 1]
    """
    
    def __init__(
        self,
        input_dim: int = 512,
        hidden_dims: List[int] = [256, 128],
        dropout: float = 0.3
    ):
        """Initialize exemplar regressor.
        
        Args:
            input_dim: CLIP feature dimension
            hidden_dims: Hidden layer dimensions
            dropout: Dropout probability
        """
        super().__init__()
        
        # Build MLP
        layers = []
        prev_dim = input_dim + 1  # +1 for prototype similarity score
        
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            prev_dim = hidden_dim
        
        # Output layer
        layers.append(nn.Linear(prev_dim, 1))
        layers.append(nn.Sigmoid())  # Suitability in [0, 1]
        
        self.model = nn.Sequential(*layers)
        
        print(f"✓ Exemplar Regressor initialized")
        print(f"  Input dim: {input_dim + 1}")
        print(f"  Hidden dims: {hidden_dims}")
        print(f"  Output dim: 1")
    
    def forward(self, patch_features: torch.Tensor, prototype_similarity: torch.Tensor) -> torch.Tensor:
        """Forward pass.
        
        Args:
            patch_features: CLIP features [N, D]
            prototype_similarity: Similarity to class prototype [N, 1]
            
        Returns:
            Suitability scores [N, 1]
        """
        # Concatenate features and similarity
        x = torch.cat([patch_features, prototype_similarity], dim=1)
        
        # Pass through MLP
        scores = self.model(x)
        
        return scores
    
    def save(self, path: str):
        """Save model weights.
        
        Args:
            path: Path to save checkpoint
        """
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            'model_state_dict': self.state_dict(),
            'input_dim': self.model[0].in_features - 1,
        }, path)
        print(f"✓ Model saved to {path}")
    
    def load(self, path: str, device: str = 'cpu'):
        """Load model weights.
        
        Args:
            path: Path to checkpoint
            device: Device to load on ('cpu' or 'cuda')
        """
        # Load with map_location to support CPU loading of GPU-trained models
        checkpoint = torch.load(path, map_location=torch.device(device))
        self.load_state_dict(checkpoint['model_state_dict'])
        print(f"✓ Model loaded from {path} (mapped to {device})")


class SuitabilityLabelGenerator:
    """Generate suitability labels for training the regressor.
    
    Suitability = how good a patch is as an exemplar.
    Computed based on IoU with ground truth boxes.
    """
    
    def __init__(self, iou_threshold: float = 0.5):
        """Initialize label generator.
        
        Args:
            iou_threshold: IoU threshold for positive exemplars
        """
        self.iou_threshold = iou_threshold
    
    def compute_suitability(
        self,
        proposal: Tuple[int, int, int, int],
        gt_boxes: List[Tuple[int, int, int, int]]
    ) -> float:
        """Compute suitability label for a proposal.
        
        Args:
            proposal: Proposed box (x, y, w, h)
            gt_boxes: Ground truth boxes, format (x1, y1, x2, y2)
            
        Returns:
            Suitability score [0, 1]
        """
        if len(gt_boxes) == 0:
            return 0.0
        
        # Convert proposal to (x1, y1, x2, y2)
        x, y, w, h = proposal
        prop_box = (x, y, x+w, y+h)
        
        # Compute max IoU with any GT box
        max_iou = 0.0
        for gt_box in gt_boxes:
            iou = self._compute_iou(prop_box, gt_box)
            max_iou = max(max_iou, iou)
        
        # Suitability = max IoU (paper uses this as proxy)
        return float(max_iou)
    
    def _compute_iou(
        self,
        box1: Tuple[int, int, int, int],
        box2: Tuple[int, int, int, int]
    ) -> float:
        """Compute IoU between two boxes.
        
        Args:
            box1: Box (x1, y1, x2, y2)
            box2: Box (x1, y1, x2, y2)
            
        Returns:
            IoU value
        """
        x1_min, y1_min, x1_max, y1_max = box1
        x2_min, y2_min, x2_max, y2_max = box2
        
        # Intersection
        xi_min = max(x1_min, x2_min)
        yi_min = max(y1_min, y2_min)
        xi_max = min(x1_max, x2_max)
        yi_max = min(y1_max, y2_max)
        
        inter_area = max(0, xi_max - xi_min) * max(0, yi_max - yi_min)
        
        # Union
        box1_area = (x1_max - x1_min) * (y1_max - y1_min)
        box2_area = (x2_max - x2_min) * (y2_max - y2_min)
        union_area = box1_area + box2_area - inter_area
        
        iou = inter_area / (union_area + 1e-6)
        
        return iou

