"""Density-based counting using exemplars."""

import torch
import numpy as np
import cv2
from scipy import ndimage
from PIL import Image
from typing import List, Tuple, Union
from .clip_wrapper import CLIPWrapper
from .region_proposal import crop_patch


class DensityCounter:
    """Count objects using exemplar-based density map.
    
    Following CVPR 2023 paper approach:
    1. Extract dense patches from image
    2. Compute similarity with each exemplar
    3. Create density map from similarities
    4. Integrate density map to get count
    """
    
    def __init__(
        self,
        clip_wrapper: CLIPWrapper,
        patch_size: int = 16,
        stride: int = 8,
        similarity_threshold: float = 0.5,
        gaussian_sigma: float = 3.0,
        density_per_car: float = 131.79
    ):
        """Initialize density counter.
        
        Args:
            clip_wrapper: CLIP model wrapper
            patch_size: Size of dense patches
            stride: Stride for patch extraction
            similarity_threshold: Threshold for similarity
            gaussian_sigma: Sigma for Gaussian smoothing
            density_per_car: Calibration parameter for counting
        """
        self.clip = clip_wrapper
        self.patch_size = patch_size
        self.stride = stride
        self.similarity_threshold = similarity_threshold
        self.gaussian_sigma = gaussian_sigma
        self.density_per_car = density_per_car
    
    def extract_dense_patches(
        self,
        image: Union[Image.Image, np.ndarray]
    ) -> Tuple[List[Image.Image], List[Tuple[int, int]]]:
        """Extract dense patches from image.
        
        Args:
            image: Input image
            
        Returns:
            Tuple of (patches, positions)
        """
        if isinstance(image, Image.Image):
            image_np = np.array(image)
        else:
            image_np = image
        
        h, w = image_np.shape[:2]
        
        patches = []
        positions = []
        
        for y in range(0, h - self.patch_size + 1, self.stride):
            for x in range(0, w - self.patch_size + 1, self.stride):
                patch = image_np[y:y+self.patch_size, x:x+self.patch_size]
                patches.append(Image.fromarray(patch))
                positions.append((x, y))
        
        return patches, positions
    
    def compute_density_map(
        self,
        image: Union[Image.Image, np.ndarray],
        exemplar_patches: List[Image.Image]
    ) -> np.ndarray:
        """Compute density map using exemplars.
        
        Args:
            image: Input image
            exemplar_patches: List of exemplar patches
            
        Returns:
            Density map
        """
        # Extract dense patches
        patches, positions = self.extract_dense_patches(image)
        
        print(f"  Extracted {len(patches)} dense patches")
        
        # Encode exemplars
        exemplar_features = self.clip.encode_patches_batch(exemplar_patches)
        
        # Encode all patches in batches
        batch_size = 128
        all_similarities = []
        
        for i in range(0, len(patches), batch_size):
            batch_patches = patches[i:i+batch_size]
            batch_features = self.clip.encode_patches_batch(batch_patches)
            
            # Compute similarity with each exemplar, take max
            sims = self.clip.compute_similarity(batch_features, exemplar_features)
            max_sims = sims.max(dim=1)[0]  # Max similarity across exemplars
            
            all_similarities.append(max_sims)
        
        # Concatenate
        similarities = torch.cat(all_similarities, dim=0).cpu().numpy()
        
        # Reshape to spatial grid
        if isinstance(image, Image.Image):
            h, w = image.size[1], image.size[0]
        else:
            h, w = image.shape[:2]
        
        grid_h = (h - self.patch_size) // self.stride + 1
        grid_w = (w - self.patch_size) // self.stride + 1
        
        density_map = similarities.reshape(grid_h, grid_w)
        
        # Apply threshold
        density_map = np.maximum(density_map - self.similarity_threshold, 0)
        
        # Smooth with Gaussian
        density_map = ndimage.gaussian_filter(density_map, sigma=self.gaussian_sigma)
        
        return density_map
    
    def count(self, density_map: np.ndarray, method: str = "sum") -> int:
        """Count objects from density map.
        
        Args:
            density_map: Density map
            method: Integration method ('sum', 'peak')
            
        Returns:
            Estimated count
        """
        if method == "sum":
            # Simple density integration
            # Paper approach: sum all positive densities and divide by expected density per object
            
            total_density = density_map.sum()
            
            # Use calibrated density_per_car parameter
            count = total_density / self.density_per_car
            
        elif method == "peak":
            # 2D peak detection
            from scipy.ndimage import maximum_filter
            
            # Find local maxima in density map
            footprint_size = 7  # Size of peak neighborhood
            max_filtered = maximum_filter(density_map, size=footprint_size)
            
            # Peaks are local maxima above threshold
            threshold = density_map.mean() + 0.5 * density_map.std()
            peaks = (density_map == max_filtered) & (density_map > threshold)
            
            count = peaks.sum()
        
        else:
            raise ValueError(f"Unknown method: {method}")
        
        return max(0, int(np.round(count)))

