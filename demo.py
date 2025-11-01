"""Demo script - Zero-Shot Counting on single image.

Following CVPR 2023 paper approach.
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent))

import torch
import numpy as np
import argparse
from PIL import Image
import matplotlib.pyplot as plt
import cv2

from src.utils import load_config, get_device
from src.models import (
    CLIPWrapper,
    ClassPrototype,
    RegionProposalGenerator,
    PatchEncoder,
    ExemplarRegressor,
    ExemplarSelector,
    DensityCounter
)
from src.models.region_proposal import crop_patch


def parse_args():
    parser = argparse.ArgumentParser(description='Zero-Shot Counting Demo')
    parser.add_argument('--image', type=str, required=True, help='Path to image')
    parser.add_argument('--config', type=str, default='configs/zsc_config.yaml')
    parser.add_argument('--regressor_path', type=str, default='checkpoints/regressor_best.pth')
    parser.add_argument('--output', type=str, default='demo_output.png')
    parser.add_argument('--show', action='store_true')
    return parser.parse_args()


def count_single_image(
    image,
    gt_count,
    clip_wrapper,
    class_prototype,
    region_proposer,
    patch_encoder,
    regressor,
    exemplar_selector,
    density_counter,
    config
):
    """Count objects in a single image."""
    
    # Step 1: Generate region proposals
    print("  Generating region proposals...")
    proposals = region_proposer.generate(
        image,
        max_proposals=config['region_proposal'].get('max_proposals', 500)
    )
    
    if len(proposals) == 0:
        print("  ⚠️ No proposals generated")
        return 0, None
    
    # Step 2: Encode patches
    print(f"  Encoding {len(proposals)} patches with CLIP...")
    patch_features = patch_encoder.encode_proposals(image, proposals, batch_size=64)
    
    # Step 3: Compute prototype similarity
    print("  Computing prototype similarity...")
    proto_sims = class_prototype.compute_similarity_to_prototype(patch_features)
    proto_sims = proto_sims.unsqueeze(1)
    
    # Step 4: Score suitability with regressor
    print("  Scoring patch suitability...")
    regressor.eval()
    with torch.no_grad():
        suitability_scores = regressor(patch_features, proto_sims).squeeze()
    
    # Step 5: Select exemplars
    print("  Selecting exemplars...")
    exemplar_indices, exemplar_scores = exemplar_selector.select(proposals, suitability_scores)
    
    # Step 6: Extract exemplar patches
    exemplar_patches = [crop_patch(image, proposals[i]) for i in exemplar_indices]
    
    # Step 7: Generate density map
    print("  Generating density map...")
    density_map = density_counter.compute_density_map(image, exemplar_patches)
    
    # Step 8: Count
    print("  Computing final count...")
    count = density_counter.count(density_map, method=config['counting']['integration_method'])
    
    return count, density_map


def main():
    args = parse_args()
    
    print("="*60)
    print("  🚗 Zero-Shot Car Counting Demo")
    print("  Based on CVPR 2023 Paper")
    print("="*60)
    
    # Load config
    config = load_config(args.config)
    device = get_device(config)
    
    # Load image
    print(f"\n🖼️  Loading image: {args.image}")
    image = Image.open(args.image).convert('RGB')
    print(f"   Size: {image.size}")
    
    # Initialize components
    print("\n🚀 Initializing components...")
    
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
    
    if Path(args.regressor_path).exists():
        regressor.load(args.regressor_path, device=str(device))
    else:
        print(f"⚠️ No trained regressor found at {args.regressor_path}")
    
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
        gaussian_sigma=config['density_map']['gaussian_sigma'],
        density_per_car=config['counting']['density_per_car']
    )
    
    # Count
    print("\n⚙️  Processing...")
    count, density_map = count_single_image(
        image, None,
        clip_wrapper, class_prototype, region_proposer,
        patch_encoder, regressor, exemplar_selector, density_counter,
        config
    )
    
    print(f"\n✅ Result: Found {count} cars!")
    
    # Visualize
    print(f"\n📊 Creating visualization...")
    
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    
    # Original image
    img_np = np.array(image)
    axes[0].imshow(img_np)
    axes[0].set_title(f'Input Image\nPredicted Count: {count}', fontsize=14, fontweight='bold')
    axes[0].axis('off')
    
    # Density heatmap overlay
    if density_map is not None:
        density_resized = cv2.resize(density_map, (img_np.shape[1], img_np.shape[0]))
        density_norm = (density_resized - density_resized.min()) / (density_resized.max() - density_resized.min() + 1e-8)
        heatmap = (density_norm * 255).astype(np.uint8)
        heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
        heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
        overlay = cv2.addWeighted(img_np, 0.6, heatmap, 0.4, 0)
        
        axes[1].imshow(overlay)
        axes[1].set_title('Density Heatmap Overlay', fontsize=14, fontweight='bold')
        axes[1].axis('off')
    
    plt.suptitle(f'Zero-Shot Car Counting (CVPR 2023)\nCount: {count}', 
                fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    # Save
    plt.savefig(args.output, dpi=150, bbox_inches='tight')
    print(f"✓ Visualization saved to: {args.output}")
    
    if args.show:
        plt.show()
    else:
        plt.close()
    
    print(f"\n{'='*60}")
    print(f"  Demo Complete! Count: {count}")
    print(f"{'='*60}\n")


if __name__ == '__main__':
    main()

