"""Class prototype construction using CLIP text encoder."""

import torch
from typing import List, Optional
from .clip_wrapper import CLIPWrapper


class ClassPrototype:
    """Construct class prototype from class name using CLIP.
    
    Following CVPR 2023 paper approach.
    """
    
    def __init__(self, clip_wrapper: CLIPWrapper, text_template: str = "a photo of a {}"):
        """Initialize class prototype builder.
        
        Args:
            clip_wrapper: CLIP model wrapper
            text_template: Template for generating text prompts
        """
        self.clip = clip_wrapper
        self.text_template = text_template
        self.prototype = None
        self.class_name = None
    
    def build_prototype(self, class_name: str, use_ensemble: bool = True) -> torch.Tensor:
        """Build class prototype from class name.
        
        Args:
            class_name: Name of object class (e.g., "car")
            use_ensemble: Whether to use ensemble of prompts
            
        Returns:
            Class prototype features [1, D]
        """
        self.class_name = class_name
        
        if use_ensemble:
            # Ensemble multiple prompts for robustness
            prompts = [
                f"a photo of a {class_name}",
                f"a {class_name} in a parking lot",
                f"an aerial view of a {class_name}",
                f"a {class_name}",
                f"{class_name}",
            ]
        else:
            prompts = [self.text_template.format(class_name)]
        
        # Encode all prompts
        text_features = self.clip.encode_text(prompts)
        
        # Average to create prototype
        self.prototype = text_features.mean(dim=0, keepdim=True)
        self.prototype = torch.nn.functional.normalize(self.prototype, dim=-1)
        
        print(f"✓ Built class prototype for '{class_name}' with {len(prompts)} prompts")
        
        return self.prototype
    
    def get_prototype(self) -> Optional[torch.Tensor]:
        """Get current prototype.
        
        Returns:
            Prototype features or None if not built
        """
        return self.prototype
    
    def compute_similarity_to_prototype(self, features: torch.Tensor) -> torch.Tensor:
        """Compute similarity between features and class prototype.
        
        Args:
            features: Features to compare [N, D]
            
        Returns:
            Similarity scores [N]
        """
        if self.prototype is None:
            raise ValueError("Prototype not built yet. Call build_prototype() first.")
        
        similarity = self.clip.compute_similarity(features, self.prototype)
        return similarity.squeeze(-1)  # [N]

