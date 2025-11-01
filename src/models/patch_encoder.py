"""Patch encoding utilities."""

import torch
import numpy as np
from PIL import Image
from typing import List, Tuple, Union
from .clip_wrapper import CLIPWrapper
from .region_proposal import crop_patch


class PatchEncoder:
    """Encode image patches using CLIP vision encoder."""
    
    def __init__(self, clip_wrapper: CLIPWrapper, resize_size: int = 224):
        """Initialize patch encoder.
        
        Args:
            clip_wrapper: CLIP model wrapper
            resize_size: Size to resize patches before encoding
        """
        self.clip = clip_wrapper
        self.resize_size = resize_size
    
    def encode_proposals(
        self,
        image: Union[Image.Image, np.ndarray],
        proposals: List[Tuple[int, int, int, int]],
        batch_size: int = 32
    ) -> torch.Tensor:
        """Encode all proposed patches.
        
        Args:
            image: Input image
            proposals: List of bounding boxes (x, y, w, h)
            batch_size: Batch size for encoding
            
        Returns:
            Patch features [N, D]
        """
        all_features = []
        
        # Process in batches
        for i in range(0, len(proposals), batch_size):
            batch_proposals = proposals[i:i+batch_size]
            
            # Crop patches
            patches = []
            for bbox in batch_proposals:
                patch = crop_patch(image, bbox)
                # Resize to consistent size
                patch = patch.resize((self.resize_size, self.resize_size), Image.BILINEAR)
                patches.append(patch)
            
            # Encode batch
            batch_features = self.clip.encode_patches_batch(patches)
            all_features.append(batch_features)
        
        # Concatenate all batches
        features = torch.cat(all_features, dim=0)
        
        return features
    
    def encode_single_patch(
        self,
        image: Union[Image.Image, np.ndarray],
        bbox: Tuple[int, int, int, int]
    ) -> torch.Tensor:
        """Encode a single patch.
        
        Args:
            image: Input image
            bbox: Bounding box (x, y, w, h)
            
        Returns:
            Patch features [1, D]
        """
        patch = crop_patch(image, bbox)
        patch = patch.resize((self.resize_size, self.resize_size), Image.BILINEAR)
        features = self.clip.encode_patch(patch)
        return features

