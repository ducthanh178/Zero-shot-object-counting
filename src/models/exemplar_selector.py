"""Exemplar selection based on suitability scores."""

import torch
import numpy as np
from typing import List, Tuple
import cv2


class ExemplarSelector:
    """Select best patches as counting exemplars.
    
    Following CVPR 2023 paper: select top-K patches with highest
    suitability scores, applying NMS to avoid duplicates.
    """
    
    def __init__(
        self,
        num_exemplars: int = 3,
        min_score: float = 0.3,
        nms_threshold: float = 0.5
    ):
        """Initialize exemplar selector.
        
        Args:
            num_exemplars: Number of exemplars to select (K)
            min_score: Minimum suitability score threshold
            nms_threshold: NMS IoU threshold
        """
        self.num_exemplars = num_exemplars
        self.min_score = min_score
        self.nms_threshold = nms_threshold
    
    def select(
        self,
        proposals: List[Tuple[int, int, int, int]],
        scores: torch.Tensor
    ) -> Tuple[List[int], List[float]]:
        """Select top exemplars from proposals.
        
        Args:
            proposals: List of bounding boxes (x, y, w, h)
            scores: Suitability scores [N]
            
        Returns:
            Tuple of (selected_indices, selected_scores)
        """
        scores_np = scores.cpu().numpy() if isinstance(scores, torch.Tensor) else scores
        
        # Filter by minimum score
        valid_mask = scores_np >= self.min_score
        valid_indices = np.where(valid_mask)[0]
        
        if len(valid_indices) == 0:
            print(f"⚠️ No proposals above min_score={self.min_score}, using top proposals instead")
            # Fall back to top proposals
            valid_indices = np.argsort(scores_np)[-self.num_exemplars:]
        
        # Apply NMS to remove overlapping proposals
        selected_indices = self._nms(
            proposals,
            scores_np,
            valid_indices,
            self.nms_threshold
        )
        
        # Select top-K
        if len(selected_indices) > self.num_exemplars:
            # Sort by score and take top-K
            scores_selected = scores_np[selected_indices]
            top_k = np.argsort(scores_selected)[-self.num_exemplars:]
            selected_indices = [selected_indices[i] for i in top_k]
        
        selected_scores = [scores_np[i] for i in selected_indices]
        
        print(f"✓ Selected {len(selected_indices)} exemplars (scores: {[f'{s:.3f}' for s in selected_scores]})")
        
        return selected_indices, selected_scores
    
    def _nms(
        self,
        boxes: List[Tuple[int, int, int, int]],
        scores: np.ndarray,
        indices: np.ndarray,
        threshold: float
    ) -> List[int]:
        """Non-Maximum Suppression to filter overlapping boxes.
        
        Args:
            boxes: All bounding boxes
            scores: All scores
            indices: Indices of valid boxes to consider
            threshold: IoU threshold
            
        Returns:
            Indices of boxes after NMS
        """
        if len(indices) == 0:
            return []
        
        # Get boxes and scores for valid indices
        valid_boxes = np.array([boxes[i] for i in indices])
        valid_scores = scores[indices]
        
        # Convert (x, y, w, h) to (x1, y1, x2, y2)
        x1 = valid_boxes[:, 0]
        y1 = valid_boxes[:, 1]
        x2 = valid_boxes[:, 0] + valid_boxes[:, 2]
        y2 = valid_boxes[:, 1] + valid_boxes[:, 3]
        
        areas = valid_boxes[:, 2] * valid_boxes[:, 3]
        
        # Sort by scores
        order = valid_scores.argsort()[::-1]
        
        keep = []
        while len(order) > 0:
            # Pick box with highest score
            i = order[0]
            keep.append(indices[i])
            
            if len(order) == 1:
                break
            
            # Compute IoU with remaining boxes
            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])
            
            w = np.maximum(0, xx2 - xx1)
            h = np.maximum(0, yy2 - yy1)
            
            inter = w * h
            iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)
            
            # Keep boxes with IoU below threshold
            inds = np.where(iou <= threshold)[0]
            order = order[inds + 1]
        
        return keep

