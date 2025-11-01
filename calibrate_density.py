"""Calibrate density_per_car parameter.

Chạy script này để tìm giá trị density_per_car phù hợp.
"""

import sys
sys.path.append('.')

import torch
import numpy as np
from PIL import Image
import re

from src.utils import load_config, get_device
from src.models import (
    CLIPWrapper, ClassPrototype, RegionProposalGenerator,
    PatchEncoder, ExemplarRegressor, ExemplarSelector, DensityCounter
)
from src.models.region_proposal import crop_patch
from pathlib import Path

print("="*60)
print("  🔧 CALIBRATING DENSITY_PER_CAR PARAMETER")
print("="*60)

# Load config
config = load_config('configs/zsc_config.yaml')
device = get_device(config)

# Test image
image_path = 'datasets/CARPK_devkit/data/Images/20160331_NTU_00011.png'
annot_path = 'datasets/CARPK_devkit/data/Annotations/20160331_NTU_00011.txt'

# Get ground truth
with open(annot_path, 'r') as f:
    data = f.read()
objs = re.findall(r'\d+ \d+ \d+ \d+ \d+', data)
gt_count = len(objs)

print(f"\nTest image: {image_path}")
print(f"Ground Truth: {gt_count} cars\n")

# Load image
image = Image.open(image_path).convert('RGB')

# Initialize components
print("Initializing...")
clip_wrapper = CLIPWrapper(config['clip']['model_name'], str(device))
class_prototype = ClassPrototype(clip_wrapper)
class_prototype.build_prototype(config['clip']['class_name'])

region_proposer = RegionProposalGenerator(
    method=config['region_proposal']['method'],
    config=config['region_proposal'].get(config['region_proposal']['method'], {})
)

patch_encoder = PatchEncoder(clip_wrapper)

regressor = ExemplarRegressor(
    input_dim=clip_wrapper.feature_dim,
    hidden_dims=config['regressor']['hidden_dims']
).to(device)

if Path('checkpoints/regressor_best.pth').exists():
    regressor.load('checkpoints/regressor_best.pth', device=str(device))

exemplar_selector = ExemplarSelector(
    num_exemplars=config['exemplar_selection']['num_exemplars'],
    min_score=config['exemplar_selection']['min_score'],
    nms_threshold=config['exemplar_selection']['nms_threshold']
)

density_counter = DensityCounter(
    clip_wrapper,
    patch_size=config['density_map']['patch_size'],
    stride=config['density_map']['stride'],
    similarity_threshold=config['density_map']['similarity_threshold'],
    gaussian_sigma=config['density_map']['gaussian_sigma']
)

# Process image
print("Processing...")

# Generate proposals
proposals = region_proposer.generate(image, max_proposals=500)
patch_features = patch_encoder.encode_proposals(image, proposals, batch_size=64)
proto_sims = class_prototype.compute_similarity_to_prototype(patch_features).unsqueeze(1)

regressor.eval()
with torch.no_grad():
    scores = regressor(patch_features, proto_sims).squeeze()

exemplar_indices, _ = exemplar_selector.select(proposals, scores)
exemplar_patches = [crop_patch(image, proposals[i]) for i in exemplar_indices]

# Generate density map
density_map = density_counter.compute_density_map(image, exemplar_patches)

print("\n" + "="*60)
print("  📊 DENSITY MAP STATISTICS")
print("="*60)
print(f"\nShape: {density_map.shape}")
print(f"Min: {density_map.min():.4f}")
print(f"Max: {density_map.max():.4f}")
print(f"Mean: {density_map.mean():.4f}")
print(f"Std: {density_map.std():.4f}")
print(f"Sum: {density_map.sum():.4f}")
print(f"Median: {np.median(density_map):.4f}")

print(f"\n📈 Distribution:")
print(f"Pixels > 0.1: {(density_map > 0.1).sum()}")
print(f"Pixels > 0.5: {(density_map > 0.5).sum()}")
print(f"Pixels > 1.0: {(density_map > 1.0).sum()}")

print(f"\n💡 CALIBRATION:")
print(f"Ground Truth: {gt_count} cars")
print(f"Total Density: {density_map.sum():.2f}")
print(f"\n✅ Optimal density_per_car = {density_map.sum() / gt_count:.2f}")
print(f"   (Use this value in configs/zsc_config.yaml)")

print("\n" + "="*60)

