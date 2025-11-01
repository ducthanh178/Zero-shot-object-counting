"""Test zero-shot counting on datasets.

Following CVPR 2023 approach:
1. Load trained regressor
2. For each test image:
   - Generate region proposals
   - Score proposals with regressor
   - Select top exemplars
   - Generate density map
   - Count objects
3. Evaluate metrics
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent))

import torch
import numpy as np
from tqdm import tqdm
import argparse

from src.utils import load_config, set_seed, get_device, save_json
from src.data import CARPKDataset, PUCPRDataset
from src.models import (
    CLIPWrapper,
    ClassPrototype,
    RegionProposalGenerator,
    PatchEncoder,
    ExemplarRegressor,
    ExemplarSelector,
    DensityCounter
)
from src.evaluation import compute_all_metrics, print_metrics, Visualizer
from src.models.region_proposal import crop_patch


def parse_args():
    parser = argparse.ArgumentParser(description='Test Zero-Shot Counting')
    parser.add_argument('--config', type=str, default='configs/zsc_config.yaml')
    parser.add_argument('--dataset', type=str, choices=['carpk', 'pucpr', 'both'], default='carpk')
    parser.add_argument('--regressor_path', type=str, default='checkpoints/regressor_best.pth')
    parser.add_argument('--visualize', action='store_true')
    parser.add_argument('--num_samples', type=int, default=10)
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
    proposals = region_proposer.generate(
        image,
        max_proposals=config['region_proposal'].get('max_proposals', 500)
    )
    
    if len(proposals) == 0:
        return 0, None
    
    # Step 2: Encode patches
    patch_features = patch_encoder.encode_proposals(image, proposals, batch_size=64)
    
    # Step 3: Compute prototype similarity
    proto_sims = class_prototype.compute_similarity_to_prototype(patch_features)
    proto_sims = proto_sims.unsqueeze(1)
    
    # Step 4: Score suitability with regressor
    regressor.eval()
    with torch.no_grad():
        suitability_scores = regressor(patch_features, proto_sims).squeeze()
    
    # Step 5: Select exemplars
    exemplar_indices, exemplar_scores = exemplar_selector.select(proposals, suitability_scores)
    
    # Step 6: Extract exemplar patches
    exemplar_patches = [crop_patch(image, proposals[i]) for i in exemplar_indices]
    
    # Step 7: Generate density map
    density_map = density_counter.compute_density_map(image, exemplar_patches)
    
    # Step 8: Count
    count = density_counter.count(density_map, method=config['counting']['integration_method'])
    
    return count, density_map


def evaluate_dataset(dataset_name, dataset, components, config, args):
    """Evaluate on a dataset."""
    
    print(f"\n{'='*60}")
    print(f"  Evaluating on {dataset_name.upper()}")
    print(f"{'='*60}\n")
    
    clip_wrapper, class_prototype, region_proposer, patch_encoder, regressor, exemplar_selector, density_counter = components
    
    predictions = []
    ground_truths = []
    image_names = []
    
    for idx in tqdm(range(len(dataset)), desc=f"Processing {dataset_name}"):
        data = dataset[idx]
        image = data['image']
        gt_count = data['count']
        image_name = data['image_name']
        
        try:
            count, density_map = count_single_image(
                image, gt_count,
                clip_wrapper, class_prototype, region_proposer,
                patch_encoder, regressor, exemplar_selector, density_counter,
                config
            )
            
            predictions.append(count)
            ground_truths.append(gt_count)
            image_names.append(image_name)
            
        except Exception as e:
            print(f"\n⚠️ Error on {image_name}: {e}")
            continue
    
    # Compute metrics
    metrics = compute_all_metrics(
        predictions,
        ground_truths,
        k_values=config['evaluation']['accuracy_k_values']
    )
    
    print_metrics(metrics, title=f"{dataset_name.upper()} Results")
    
    # Save results
    if config['evaluation']['save_predictions']:
        results = {
            'dataset': dataset_name,
            'predictions': [
                {'image': name, 'predicted': int(pred), 'ground_truth': int(gt)}
                for name, pred, gt in zip(image_names, predictions, ground_truths)
            ],
            'metrics': metrics
        }
        
        save_path = Path(config['evaluation']['predictions_dir']) / f"{dataset_name}_results.json"
        save_json(results, str(save_path))
    
    return metrics


def main():
    args = parse_args()
    
    print("="*60)
    print("  🔬 Zero-Shot Object Counting - CVPR 2023")
    print("="*60)
    
    # Load config
    config = load_config(args.config)
    set_seed(config['experiment']['seed'])
    device = get_device(config)
    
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
    
    # Load trained regressor
    regressor = ExemplarRegressor(
        input_dim=clip_wrapper.feature_dim,
        hidden_dims=config['regressor']['hidden_dims'],
        dropout=config['regressor']['dropout']
    ).to(device)
    
    if Path(args.regressor_path).exists():
        regressor.load(args.regressor_path, device=str(device))
    else:
        print(f"⚠️ Regressor not found at {args.regressor_path}")
        print("   Please run: python train.py first")
        return
    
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
    
    components = (clip_wrapper, class_prototype, region_proposer, patch_encoder,
                 regressor, exemplar_selector, density_counter)
    
    # Evaluate
    if args.dataset in ['carpk', 'both']:
        carpk_test = CARPKDataset(
            root_dir=config['data']['carpk']['root'],
            split='test',
            max_size=config['preprocessing'].get('max_image_size')
        )
        evaluate_dataset('carpk', carpk_test, components, config, args)
    
    if args.dataset in ['pucpr', 'both']:
        pucpr_test = PUCPRDataset(
            root_dir=config['data']['pucpr']['root'],
            split='test',
            max_size=config['preprocessing'].get('max_image_size')
        )
        evaluate_dataset('pucpr', pucpr_test, components, config, args)
    
    print("\n✅ Evaluation complete!")


if __name__ == '__main__':
    main()

