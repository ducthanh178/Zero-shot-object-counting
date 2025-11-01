"""Train exemplar suitability regressor.

Following CVPR 2023 paper approach:
1. Generate region proposals for training images
2. Compute suitability labels (based on IoU with GT)
3. Extract CLIP features for each proposal
4. Train regressor to predict suitability
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent))

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import numpy as np
from tqdm import tqdm
import argparse

from src.utils import load_config, set_seed, get_device, save_json
from src.data import CARPKDataset
from src.models import (
    CLIPWrapper,
    ClassPrototype,
    RegionProposalGenerator,
    PatchEncoder,
    ExemplarRegressor
)
from src.models.exemplar_regressor import SuitabilityLabelGenerator


def parse_args():
    parser = argparse.ArgumentParser(description='Train Exemplar Regressor')
    parser.add_argument('--config', type=str, default='configs/zsc_config.yaml')
    parser.add_argument('--num_train_images', type=int, default=100,
                       help='Number of training images to use')
    parser.add_argument('--proposals_per_image', type=int, default=200,
                       help='Number of proposals per image')
    return parser.parse_args()


def prepare_training_data(args, config):
    """Prepare training data for regressor."""
    
    print("\n" + "="*60)
    print("  📊 PREPARING TRAINING DATA")
    print("="*60)
    
    # Load dataset
    dataset = CARPKDataset(
        root_dir=config['data']['carpk']['root'],
        split='train',
        max_size=config['preprocessing'].get('max_image_size')
    )
    
    num_images = min(args.num_train_images, len(dataset))
    print(f"\nUsing {num_images} training images")
    
    # Initialize components
    device = get_device(config)
    
    clip_wrapper = CLIPWrapper(
        model_name=config['clip']['model_name'],
        device=str(device)
    )
    
    class_prototype = ClassPrototype(clip_wrapper)
    class_proto_features = class_prototype.build_prototype(config['clip']['class_name'])
    
    region_proposer = RegionProposalGenerator(
        method=config['region_proposal']['method'],
        config=config['region_proposal'].get(config['region_proposal']['method'], {})
    )
    
    patch_encoder = PatchEncoder(clip_wrapper)
    label_generator = SuitabilityLabelGenerator(
        iou_threshold=config['regressor']['iou_threshold']
    )
    
    # Collect training samples
    all_features = []
    all_proto_sims = []
    all_labels = []
    
    print("\n⚙️  Processing training images...")
    
    for idx in tqdm(range(num_images), desc="Extracting features"):
        data = dataset[idx]
        image = data['image']
        gt_bboxes = data['bboxes']  # [N, 4] format: x1, y1, x2, y2
        
        # Convert GT bboxes to required format
        gt_boxes = [(int(b[0]), int(b[1]), int(b[2]), int(b[3])) for b in gt_bboxes]
        
        try:
            # Generate proposals
            proposals = region_proposer.generate(image, max_proposals=args.proposals_per_image)
            
            if len(proposals) == 0:
                continue
            
            # Encode patches
            patch_features = patch_encoder.encode_proposals(image, proposals, batch_size=64)
            
            # Compute similarity to prototype
            proto_sims = class_prototype.compute_similarity_to_prototype(patch_features)
            
            # Compute suitability labels
            labels = []
            for proposal in proposals:
                label = label_generator.compute_suitability(proposal, gt_boxes)
                labels.append(label)
            
            labels = torch.tensor(labels, dtype=torch.float32)
            
            # Store
            all_features.append(patch_features.cpu())
            all_proto_sims.append(proto_sims.cpu())
            all_labels.append(labels)
            
        except Exception as e:
            print(f"\n⚠️ Error processing image {idx}: {e}")
            continue
    
    # Concatenate all data
    X_features = torch.cat(all_features, dim=0)
    X_proto_sims = torch.cat(all_proto_sims, dim=0).unsqueeze(1)
    y = torch.cat(all_labels, dim=0).unsqueeze(1)
    
    print(f"\n✓ Training data prepared:")
    print(f"  Total samples: {len(X_features)}")
    print(f"  Feature dim: {X_features.shape[1]}")
    print(f"  Label distribution: min={y.min():.3f}, max={y.max():.3f}, mean={y.mean():.3f}")
    
    return X_features, X_proto_sims, y


def train_regressor(X_features, X_proto_sims, y, config, device):
    """Train the exemplar regressor."""
    
    print("\n" + "="*60)
    print("  🎓 TRAINING REGRESSOR")
    print("="*60)
    
    # Create dataset and dataloader
    dataset = TensorDataset(X_features, X_proto_sims, y)
    
    # Split train/val
    train_size = int(0.9 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])
    
    train_loader = DataLoader(train_dataset, batch_size=config['regressor']['batch_size'], shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=config['regressor']['batch_size'])
    
    # Initialize model
    regressor = ExemplarRegressor(
        input_dim=X_features.shape[1],
        hidden_dims=config['regressor']['hidden_dims'],
        dropout=config['regressor']['dropout']
    ).to(device)
    
    # Optimizer and loss
    optimizer = optim.Adam(
        regressor.parameters(),
        lr=config['regressor']['learning_rate'],
        weight_decay=config['regressor']['weight_decay']
    )
    criterion = nn.MSELoss()
    
    # Training loop
    best_val_loss = float('inf')
    epochs = config['regressor']['epochs']
    
    print(f"\nTraining for {epochs} epochs...")
    
    for epoch in range(epochs):
        # Train
        regressor.train()
        train_loss = 0.0
        
        for batch_features, batch_sims, batch_labels in train_loader:
            batch_features = batch_features.to(device)
            batch_sims = batch_sims.to(device)
            batch_labels = batch_labels.to(device)
            
            optimizer.zero_grad()
            
            predictions = regressor(batch_features, batch_sims)
            loss = criterion(predictions, batch_labels)
            
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
        
        train_loss /= len(train_loader)
        
        # Validation
        regressor.eval()
        val_loss = 0.0
        
        with torch.no_grad():
            for batch_features, batch_sims, batch_labels in val_loader:
                batch_features = batch_features.to(device)
                batch_sims = batch_sims.to(device)
                batch_labels = batch_labels.to(device)
                
                predictions = regressor(batch_features, batch_sims)
                loss = criterion(predictions, batch_labels)
                
                val_loss += loss.item()
        
        val_loss /= len(val_loader)
        
        # Print progress
        if (epoch + 1) % config['training']['log_interval'] == 0:
            print(f"Epoch [{epoch+1}/{epochs}] Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_path = Path(config['training']['save_dir']) / 'regressor_best.pth'
            regressor.save(str(save_path))
    
    print(f"\n✓ Training complete! Best val loss: {best_val_loss:.4f}")
    
    return regressor


def main():
    args = parse_args()
    
    print("="*60)
    print("  🚀 Zero-Shot Counting - Train Regressor")
    print("  Based on CVPR 2023 Paper")
    print("="*60)
    
    # Load config
    config = load_config(args.config)
    set_seed(config['experiment']['seed'])
    device = get_device(config)
    
    # Prepare training data
    X_features, X_proto_sims, y = prepare_training_data(args, config)
    
    # Train regressor
    regressor = train_regressor(X_features, X_proto_sims, y, config, device)
    
    print("\n✅ Training pipeline complete!")
    print(f"📁 Model saved to: {config['training']['save_dir']}/regressor_best.pth")
    
    print("\n💡 Next steps:")
    print("   1. Run: python test.py --use_regressor")
    print("   2. Evaluate on test set")


if __name__ == '__main__':
    main()

