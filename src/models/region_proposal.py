"""Region proposal generation for zero-shot counting."""

import cv2
import numpy as np
from typing import List, Tuple, Union
from PIL import Image


class RegionProposalGenerator:
    """Generate region proposals for exemplar selection.
    
    Implements multiple methods:
    - Selective Search (OpenCV)
    - Grid-based sampling
    - Multi-scale sliding window
    """
    
    def __init__(self, method: str = "selective_search", config: dict = None):
        """Initialize region proposal generator.
        
        Args:
            method: Proposal method ('selective_search', 'grid')
            config: Configuration dict for the selected method
        """
        self.method = method
        self.config = config or {}
        
        if method == "selective_search":
            try:
                self.ss = cv2.ximgproc.segmentation.createSelectiveSearchSegmentation()
            except AttributeError:
                print("⚠️ cv2.ximgproc not available. Install opencv-contrib-python or use 'grid' method.")
                print("   Falling back to grid method...")
                self.method = "grid"
    
    def generate(self, image: Union[Image.Image, np.ndarray], max_proposals: int = 1000) -> List[Tuple[int, int, int, int]]:
        """Generate region proposals.
        
        Args:
            image: Input image
            max_proposals: Maximum number of proposals to return
            
        Returns:
            List of bounding boxes (x, y, w, h)
        """
        # Convert to numpy array if needed
        if isinstance(image, Image.Image):
            image_np = np.array(image)
        else:
            image_np = image
        
        # Ensure RGB
        if len(image_np.shape) == 2:
            image_np = cv2.cvtColor(image_np, cv2.COLOR_GRAY2RGB)
        elif image_np.shape[2] == 4:
            image_np = cv2.cvtColor(image_np, cv2.COLOR_RGBA2RGB)
        
        if self.method == "selective_search":
            proposals = self._selective_search(image_np)
        elif self.method == "grid":
            proposals = self._grid_based(image_np)
        else:
            raise ValueError(f"Unknown method: {self.method}")
        
        # Limit number of proposals
        proposals = proposals[:max_proposals]
        
        print(f"✓ Generated {len(proposals)} region proposals using {self.method}")
        
        return proposals
    
    def _selective_search(self, image: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """Generate proposals using Selective Search.
        
        Args:
            image: RGB image array
            
        Returns:
            List of bounding boxes (x, y, w, h)
        """
        # Set image
        self.ss.setBaseImage(image)
        
        # Set mode (fast or quality)
        self.ss.switchToSelectiveSearchFast()
        # OR: self.ss.switchToSelectiveSearchQuality()
        
        # Get proposals
        boxes = self.ss.process()
        
        # Filter by size
        min_size = self.config.get('min_size', 50)
        max_size = min(image.shape[0], image.shape[1]) // 2
        
        filtered_boxes = []
        for box in boxes:
            x, y, w, h = box
            if min_size <= w <= max_size and min_size <= h <= max_size:
                filtered_boxes.append((x, y, w, h))
        
        return filtered_boxes
    
    def _grid_based(self, image: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """Generate proposals using multi-scale grid.
        
        Args:
            image: RGB image array
            
        Returns:
            List of bounding boxes (x, y, w, h)
        """
        h, w = image.shape[:2]
        
        scales = self.config.get('scales', [0.5, 1.0, 1.5, 2.0])
        min_size = self.config.get('min_size', 32)
        max_size = self.config.get('max_size', 256)
        stride_ratio = self.config.get('stride_ratio', 0.5)
        
        proposals = []
        
        # For each scale
        for scale in scales:
            # Window size
            window_size = int(100 * scale)  # Base size 100 pixels
            window_size = max(min_size, min(window_size, max_size))
            
            stride = int(window_size * stride_ratio)
            
            # Sliding window
            for y in range(0, h - window_size + 1, stride):
                for x in range(0, w - window_size + 1, stride):
                    proposals.append((x, y, window_size, window_size))
        
        return proposals


def crop_patch(image: Union[Image.Image, np.ndarray], bbox: Tuple[int, int, int, int]) -> Image.Image:
    """Crop patch from image given bounding box.
    
    Args:
        image: Input image
        bbox: Bounding box (x, y, w, h)
        
    Returns:
        Cropped patch as PIL Image
    """
    x, y, w, h = bbox
    
    if isinstance(image, np.ndarray):
        patch = image[y:y+h, x:x+w]
        patch = Image.fromarray(patch)
    else:
        patch = image.crop((x, y, x+w, y+h))
    
    return patch


def compute_iou(box1: Tuple[int, int, int, int], box2: Tuple[int, int, int, int]) -> float:
    """Compute IoU (Intersection over Union) between two boxes.
    
    Args:
        box1: Box (x, y, w, h)
        box2: Box (x, y, w, h)
        
    Returns:
        IoU value [0, 1]
    """
    x1, y1, w1, h1 = box1
    x2, y2, w2, h2 = box2
    
    # Convert to (x1, y1, x2, y2)
    box1_coords = [x1, y1, x1+w1, y1+h1]
    box2_coords = [x2, y2, x2+w2, y2+h2]
    
    # Intersection
    xi1 = max(box1_coords[0], box2_coords[0])
    yi1 = max(box1_coords[1], box2_coords[1])
    xi2 = min(box1_coords[2], box2_coords[2])
    yi2 = min(box1_coords[3], box2_coords[3])
    
    inter_area = max(0, xi2 - xi1) * max(0, yi2 - yi1)
    
    # Union
    box1_area = w1 * h1
    box2_area = w2 * h2
    union_area = box1_area + box2_area - inter_area
    
    # IoU
    iou = inter_area / (union_area + 1e-6)
    
    return iou

