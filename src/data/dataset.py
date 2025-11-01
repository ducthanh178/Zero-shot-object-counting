"""Dataset loaders for CARPK and PUCPR+ datasets."""

import os
import re
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader


class CARPKDataset(Dataset):
    """CARPK Car Parking Dataset Loader.
    
    Dataset structure:
        CARPK_devkit/data/
        ├── Images/          (*.png files)
        ├── Annotations/     (*.txt files with bounding boxes)
        └── ImageSets/
            ├── train.txt
            └── test.txt
    """
    
    def __init__(
        self, 
        root_dir: str,
        split: str = 'test',
        transform: Optional[callable] = None,
        max_size: Optional[int] = None
    ):
        """Initialize CARPK dataset.
        
        Args:
            root_dir: Root directory of CARPK dataset
            split: 'train' or 'test'
            transform: Optional transform to apply to images
            max_size: Maximum image dimension (maintains aspect ratio)
        """
        self.root_dir = Path(root_dir)
        self.split = split
        self.transform = transform
        self.max_size = max_size
        
        # Paths
        self.images_dir = self.root_dir / "Images"
        self.annotations_dir = self.root_dir / "Annotations"
        self.split_file = self.root_dir / "ImageSets" / f"{split}.txt"
        
        # Load image list
        self.image_names = self._load_split()
        print(f"✓ Loaded {len(self.image_names)} images from CARPK {split} split")
    
    def _load_split(self) -> List[str]:
        """Load image names from split file."""
        with open(self.split_file, 'r') as f:
            names = [line.strip() for line in f if line.strip()]
        return names
    
    def _load_annotation(self, image_name: str) -> Tuple[np.ndarray, int]:
        """Load bounding boxes from annotation file.
        
        Args:
            image_name: Name of image (without extension)
            
        Returns:
            Tuple of (bboxes array, count)
            bboxes: np.ndarray of shape (N, 4) with format [x1, y1, x2, y2]
        """
        annot_path = self.annotations_dir / f"{image_name}.txt"
        
        with open(annot_path, 'r') as f:
            data = f.read()
        
        # Parse bounding boxes: format is "x1 y1 x2 y2 label"
        objs = re.findall(r'\d+ \d+ \d+ \d+ \d+', data)
        num_objs = len(objs)
        
        bboxes = np.zeros((num_objs, 4), dtype=np.float32)
        for idx, obj in enumerate(objs):
            coords = list(map(float, obj.split()[:4]))
            bboxes[idx] = coords
        
        return bboxes, num_objs
    
    def _resize_image(self, image: Image.Image) -> Image.Image:
        """Resize image maintaining aspect ratio if max_size is set."""
        if self.max_size is None:
            return image
        
        width, height = image.size
        max_dim = max(width, height)
        
        if max_dim > self.max_size:
            scale = self.max_size / max_dim
            new_width = int(width * scale)
            new_height = int(height * scale)
            image = image.resize((new_width, new_height), Image.BILINEAR)
        
        return image
    
    def __len__(self) -> int:
        return len(self.image_names)
    
    def __getitem__(self, idx: int) -> Dict:
        """Get item by index.
        
        Returns:
            Dictionary containing:
                - image: PIL Image
                - count: Ground truth count
                - bboxes: Bounding boxes array
                - image_name: Name of image
                - image_path: Full path to image
        """
        image_name = self.image_names[idx]
        image_path = self.images_dir / f"{image_name}.png"
        
        # Load image
        image = Image.open(image_path).convert('RGB')
        original_size = image.size
        
        # Resize if needed
        image = self._resize_image(image)
        
        # Load annotations
        bboxes, count = self._load_annotation(image_name)
        
        # Apply transform if provided
        if self.transform is not None:
            image = self.transform(image)
        
        return {
            'image': image,
            'count': count,
            'bboxes': bboxes,
            'image_name': image_name,
            'image_path': str(image_path),
            'original_size': original_size,
            'resized_size': image.size if isinstance(image, Image.Image) else None
        }


class PUCPRDataset(Dataset):
    """PUCPR+ Car Parking Dataset Loader.
    
    Dataset structure:
        PUCPR+_devkit/data/
        ├── Images/          (*.jpg files with weather conditions)
        ├── Annotations/     (*.txt files with bounding boxes)
        └── ImageSets/
            ├── train.txt
            └── test.txt
    
    Image naming: {id}_{weather}.jpg (e.g., 0_Sunny.jpg, 1_Rainy.jpg)
    Weather conditions: Sunny, Rainy, Cloudy
    """
    
    def __init__(
        self, 
        root_dir: str,
        split: str = 'test',
        transform: Optional[callable] = None,
        max_size: Optional[int] = None,
        weather_filter: Optional[str] = None
    ):
        """Initialize PUCPR+ dataset.
        
        Args:
            root_dir: Root directory of PUCPR+ dataset
            split: 'train' or 'test'
            transform: Optional transform to apply to images
            max_size: Maximum image dimension (maintains aspect ratio)
            weather_filter: Filter by weather ('Sunny', 'Rainy', 'Cloudy', or None for all)
        """
        self.root_dir = Path(root_dir)
        self.split = split
        self.transform = transform
        self.max_size = max_size
        self.weather_filter = weather_filter
        
        # Paths
        self.images_dir = self.root_dir / "Images"
        self.annotations_dir = self.root_dir / "Annotations"
        self.split_file = self.root_dir / "ImageSets" / f"{split}.txt"
        
        # Load image list
        self.image_names = self._load_split()
        
        # Filter by weather if specified
        if self.weather_filter:
            self.image_names = [
                name for name in self.image_names 
                if name.endswith(f"_{self.weather_filter}")
            ]
        
        print(f"✓ Loaded {len(self.image_names)} images from PUCPR+ {split} split"
              + (f" (weather: {weather_filter})" if weather_filter else ""))
    
    def _load_split(self) -> List[str]:
        """Load image names from split file."""
        with open(self.split_file, 'r') as f:
            names = [line.strip() for line in f if line.strip()]
        return names
    
    def _parse_weather(self, image_name: str) -> str:
        """Extract weather condition from image name."""
        parts = image_name.split('_')
        if len(parts) >= 2:
            return parts[-1]  # Sunny, Rainy, or Cloudy
        return "Unknown"
    
    def _load_annotation(self, image_name: str) -> Tuple[np.ndarray, int]:
        """Load bounding boxes from annotation file."""
        annot_path = self.annotations_dir / f"{image_name}.txt"
        
        with open(annot_path, 'r') as f:
            data = f.read()
        
        # Parse bounding boxes: format is "x1 y1 x2 y2 label"
        objs = re.findall(r'\d+ \d+ \d+ \d+ \d+', data)
        num_objs = len(objs)
        
        bboxes = np.zeros((num_objs, 4), dtype=np.float32)
        for idx, obj in enumerate(objs):
            coords = list(map(float, obj.split()[:4]))
            bboxes[idx] = coords
        
        return bboxes, num_objs
    
    def _resize_image(self, image: Image.Image) -> Image.Image:
        """Resize image maintaining aspect ratio if max_size is set."""
        if self.max_size is None:
            return image
        
        width, height = image.size
        max_dim = max(width, height)
        
        if max_dim > self.max_size:
            scale = self.max_size / max_dim
            new_width = int(width * scale)
            new_height = int(height * scale)
            image = image.resize((new_width, new_height), Image.BILINEAR)
        
        return image
    
    def __len__(self) -> int:
        return len(self.image_names)
    
    def __getitem__(self, idx: int) -> Dict:
        """Get item by index.
        
        Returns:
            Dictionary containing:
                - image: PIL Image
                - count: Ground truth count
                - bboxes: Bounding boxes array
                - image_name: Name of image
                - image_path: Full path to image
                - weather: Weather condition
        """
        image_name = self.image_names[idx]
        image_path = self.images_dir / f"{image_name}.jpg"
        
        # Load image
        image = Image.open(image_path).convert('RGB')
        original_size = image.size
        
        # Resize if needed
        image = self._resize_image(image)
        
        # Load annotations
        bboxes, count = self._load_annotation(image_name)
        
        # Parse weather
        weather = self._parse_weather(image_name)
        
        # Apply transform if provided
        if self.transform is not None:
            image = self.transform(image)
        
        return {
            'image': image,
            'count': count,
            'bboxes': bboxes,
            'image_name': image_name,
            'image_path': str(image_path),
            'weather': weather,
            'original_size': original_size,
            'resized_size': image.size if isinstance(image, Image.Image) else None
        }
    
    def get_weather_distribution(self) -> Dict[str, int]:
        """Get distribution of weather conditions in dataset."""
        weather_counts = {}
        for name in self.image_names:
            weather = self._parse_weather(name)
            weather_counts[weather] = weather_counts.get(weather, 0) + 1
        return weather_counts


def create_dataloader(
    dataset: Dataset,
    batch_size: int = 1,
    shuffle: bool = False,
    num_workers: int = 0
) -> DataLoader:
    """Create a DataLoader for the dataset.
    
    Args:
        dataset: Dataset instance
        batch_size: Batch size (usually 1 for counting tasks)
        shuffle: Whether to shuffle data
        num_workers: Number of worker processes
        
    Returns:
        DataLoader instance
    """
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=lambda x: x  # Return list of dicts
    )


