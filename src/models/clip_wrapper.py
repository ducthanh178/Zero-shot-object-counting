"""CLIP model wrapper for zero-shot counting."""

import torch
import torch.nn.functional as F
import clip
from PIL import Image
from typing import Union, List
import numpy as np


class CLIPWrapper:
    """Wrapper for CLIP model with utilities for zero-shot counting.
    
    Based on CVPR 2023 paper: Zero-Shot Object Counting
    """
    
    def __init__(self, model_name: str = "ViT-B/32", device: str = "cuda"):
        """Initialize CLIP wrapper.
        
        Args:
            model_name: CLIP model variant
            device: Device to run on
        """
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        
        # Load CLIP model
        print(f"Loading CLIP model: {model_name}...")
        self.model, self.preprocess = clip.load(model_name, device=self.device)
        self.model.eval()
        self.model.float()  # Ensure float32 for stability
        
        print(f"✓ CLIP model loaded on {self.device}")
        
        # Get feature dimension
        with torch.no_grad():
            dummy_text = clip.tokenize(["test"]).to(self.device)
            dummy_features = self.model.encode_text(dummy_text)
            self.feature_dim = dummy_features.shape[-1]
        
        print(f"✓ Feature dimension: {self.feature_dim}")
    
    def encode_text(self, texts: Union[str, List[str]]) -> torch.Tensor:
        """Encode text to features.
        
        Args:
            texts: Text string or list of strings
            
        Returns:
            Normalized text features [N, D]
        """
        if isinstance(texts, str):
            texts = [texts]
        
        text_tokens = clip.tokenize(texts).to(self.device)
        
        with torch.no_grad():
            text_features = self.model.encode_text(text_tokens)
            text_features = F.normalize(text_features, dim=-1)
        
        return text_features
    
    def encode_image(self, image: Union[Image.Image, torch.Tensor]) -> torch.Tensor:
        """Encode full image to features.
        
        Args:
            image: PIL Image or tensor
            
        Returns:
            Normalized image features [1, D]
        """
        if isinstance(image, Image.Image):
            image_input = self.preprocess(image).unsqueeze(0).to(self.device)
        else:
            image_input = image.to(self.device)
        
        with torch.no_grad():
            image_features = self.model.encode_image(image_input)
            image_features = F.normalize(image_features, dim=-1)
        
        return image_features
    
    def encode_patch(self, patch: Union[Image.Image, np.ndarray]) -> torch.Tensor:
        """Encode image patch to features.
        
        Args:
            patch: Image patch (PIL Image or numpy array)
            
        Returns:
            Normalized patch features [1, D]
        """
        if isinstance(patch, np.ndarray):
            patch = Image.fromarray(patch)
        
        return self.encode_image(patch)
    
    def encode_patches_batch(self, patches: List[Union[Image.Image, np.ndarray]]) -> torch.Tensor:
        """Encode multiple patches in batch.
        
        Args:
            patches: List of image patches
            
        Returns:
            Normalized patch features [N, D]
        """
        # Convert to PIL if needed
        pil_patches = []
        for patch in patches:
            if isinstance(patch, np.ndarray):
                patch = Image.fromarray(patch)
            pil_patches.append(patch)
        
        # Preprocess all patches
        image_inputs = torch.stack([
            self.preprocess(patch) for patch in pil_patches
        ]).to(self.device)
        
        # Encode in batch
        with torch.no_grad():
            patch_features = self.model.encode_image(image_inputs)
            patch_features = F.normalize(patch_features, dim=-1)
        
        return patch_features
    
    def compute_similarity(self, features1: torch.Tensor, features2: torch.Tensor) -> torch.Tensor:
        """Compute cosine similarity between two feature sets.
        
        Args:
            features1: Features [N, D]
            features2: Features [M, D]
            
        Returns:
            Similarity matrix [N, M]
        """
        # Already normalized, so dot product = cosine similarity
        similarity = features1 @ features2.T
        return similarity

