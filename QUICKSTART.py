"""
Embryo Cell Division Stage Classification - Quick Start Guide
"""

# Example 1: Load dataset with default transforms
from load_dataset import (
    EmbryoCellDivisionDataset, 
    create_dataloaders, 
    get_default_transforms,
    get_augmentation_transforms,
)
from pathlib import Path

base_path = Path('/mnt/c/Users/Admin/OneDrive/Desktop/Blastocyst 1-105-20251224T155959Z-3-001/Blastocyst 1-105')

# Define paths
dataset_dir = base_path / 'embryo_dataset 1-105'
annotations_dir = base_path / 'embryo_dataset_annotations 1-105'
time_elapsed_dir = base_path / 'embryo_dataset_time_elapsed 1-105'

# Create dataloaders with train/val/test split
train_loader, val_loader, test_loader, split_info = create_dataloaders(
    dataset_dir=str(dataset_dir),
    annotations_dir=str(annotations_dir),
    time_elapsed_dir=str(time_elapsed_dir),
    batch_size=32,
    num_workers=0,
    train_split=0.7,
    val_split=0.15,
    test_split=0.15,
    transform=get_augmentation_transforms(),
)

# Print split information
print(f"Training frames: {split_info['train_frames']}")
print(f"Validation frames: {split_info['val_frames']}")
print(f"Test frames: {split_info['test_frames']}")

# Iterate through a batch
for batch in train_loader:
    images = batch['image']  # Shape: (batch_size, 3, 224, 224)
    phases = batch['phase']  # List of phase labels
    phase_indices = batch['phase_idx']  # Tensor of phase indices
    embryo_ids = batch['embryo_id']  # List of embryo IDs
    frame_numbers = batch['frame_number']  # Frame numbers
    times = batch['time']  # Time elapsed values
    
    print(f"Images shape: {images.shape}")
    print(f"Phase indices: {phase_indices}")
    break

# Example 2: Use dataset directly
dataset = EmbryoCellDivisionDataset(
    dataset_dir=str(dataset_dir),
    annotations_dir=str(annotations_dir),
    time_elapsed_dir=str(time_elapsed_dir),
    transform=get_default_transforms(),
)

# Get a single sample
sample = dataset[0]
print(f"Image shape: {sample['image'].shape}")
print(f"Phase: {sample['phase']}")
print(f"Phase index: {sample['phase_idx']}")
print(f"Embryo ID: {sample['embryo_id']}")
print(f"Frame number: {sample['frame_number']}")
print(f"Time: {sample['time']} hours")

# Example 3: Analyze dataset statistics
from dataset_utils import (
    analyze_dataset_statistics,
    print_dataset_statistics,
    print_class_weights,
    plot_phase_distribution,
    plot_embryo_timeline,
)

stats = analyze_dataset_statistics(
    annotations_dir=str(annotations_dir),
    time_elapsed_dir=str(time_elapsed_dir),
)

print_dataset_statistics(stats)
print_class_weights(stats)

# Plot visualizations
plot_phase_distribution(stats, save_path='phase_distribution.png')
plot_embryo_timeline(
    annotations_dir=str(annotations_dir),
    time_elapsed_dir=str(time_elapsed_dir),
    embryo_ids=None,  # Plot first 10
    save_path='embryo_timeline.png',
)

# Example 4: Get class weights for weighted loss
import torch
from dataset_utils import get_class_weights

weights = get_class_weights(stats)
class_weights_tensor = torch.FloatTensor(weights)

# Use in loss function
loss_fn = torch.nn.CrossEntropyLoss(weight=class_weights_tensor)

# Example 5: Use specific embryo subset
subset_embryos = ['AA83-7', 'AB028-6', 'AB91-1']

subset_dataset = EmbryoCellDivisionDataset(
    dataset_dir=str(dataset_dir),
    annotations_dir=str(annotations_dir),
    time_elapsed_dir=str(time_elapsed_dir),
    transform=get_default_transforms(),
    subset=subset_embryos,
)

print(f"Subset dataset size: {len(subset_dataset)}")
print(f"Phase distribution: {subset_dataset.get_phase_distribution()}")

# Example 6: Training loop template
import torch.nn as nn
import torch.optim as optim

model = nn.ResNet50(num_classes=10)  # 10 phases
optimizer = optim.Adam(model.parameters(), lr=1e-4)
loss_fn = nn.CrossEntropyLoss()
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

model = model.to(device)

# Training epoch
model.train()
for batch_idx, batch in enumerate(train_loader):
    images = batch['image'].to(device)
    targets = batch['phase_idx'].to(device)
    
    optimizer.zero_grad()
    outputs = model(images)
    loss = loss_fn(outputs, targets)
    loss.backward()
    optimizer.step()
    
    if batch_idx % 10 == 0:
        print(f"Batch {batch_idx}: Loss = {loss.item():.4f}")

# Validation
model.eval()
total_correct = 0
total_samples = 0

with torch.no_grad():
    for batch in val_loader:
        images = batch['image'].to(device)
        targets = batch['phase_idx'].to(device)
        
        outputs = model(images)
        predictions = torch.argmax(outputs, dim=1)
        
        total_correct += (predictions == targets).sum().item()
        total_samples += targets.size(0)

accuracy = total_correct / total_samples
print(f"Validation Accuracy: {accuracy:.4f}")


# Dataset Information
# ===================

# PHASES (10 cell division stages):
# - tPB2: Polar body 2 stage
# - tPNa: Pronuclei appearing (PN stage)
# - tPNf: Pronuclei fading
# - t2: 2-cell stage
# - t3: 3-cell stage
# - t4: 4-cell stage
# - t5: 5-cell stage
# - t6: 6-cell stage
# - t7: 7-cell stage
# - t8: 8-cell stage

# DATASET STRUCTURE:
# - embryo_dataset 1-105/: Contains 105 embryo folders with JPEG frame sequences
# - embryo_dataset_annotations 1-105/: Contains phase annotations (frame ranges for each phase)
# - embryo_dataset_time_elapsed 1-105/: Contains time information for each frame

# Each sample contains:
# - image: RGB tensor (3, H, W)
# - phase: Phase label string
# - phase_idx: Phase index (0-9)
# - embryo_id: Embryo identifier
# - frame_number: Frame number in sequence
# - time: Time elapsed in hours
# - image_path: Path to image file
