"""
Dataset loader for Video Cell Division Stage Classification (Frame-level)
Embryo development phase classification from time-lapse microscopy sequences.
"""

import os
import glob
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Tuple, List, Dict, Optional
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


class EmbryoCellDivisionDataset(Dataset):
    """
    PyTorch Dataset for embryo cell division stage classification.
    
    Each frame is classified according to developmental phase:
    - tPB2: Polar body 2
    - tPNa: Pronuclei appearing
    - tPNf: Pronuclei fading
    - t2: 2-cell stage
    - t3: 3-cell stage
    - t4: 4-cell stage
    - t5: 5-cell stage
    - t6: 6-cell stage
    - t7: 7-cell stage
    - t8: 8-cell stage
    - t9+: 9+ cells
    - tM: Metaphase
    - tB: Breakdown
    - tEB: Early blastocyst
    - tSB: Stage blastocyst
    - Additional variants: tSB -> Collapse -> block, tsb, tm, tb, T2, Tpb2, 4
    """
    
    # Cell division stages mapping
    PHASES = [
        'tPB2', 'tPNa', 'tPNf', 't2', 't3', 't4', 't5', 't6', 't7', 't8', 't9+',
        'tM', 'tB', 'tEB', 'tSB', 'tsb', 'tm', 'tb',
        'T2', 'Tpb2', '4', 'tSB -> Colapse-> block'
    ]
    PHASE_TO_IDX = {phase: idx for idx, phase in enumerate(PHASES)}
    IDX_TO_PHASE = {idx: phase for phase, idx in PHASE_TO_IDX.items()}
    
    def __init__(
        self,
        dataset_dir: str,
        annotations_dir: str,
        time_elapsed_dir: str,
        transform: Optional[transforms.Compose] = None,
        image_format: str = 'jpeg',
        subset: Optional[List[str]] = None,
    ):
        """
        Initialize the dataset.
        
        Args:
            dataset_dir: Path to embryo_dataset folder containing image sequences
            annotations_dir: Path to embryo_dataset_annotations folder with phase CSVs
            time_elapsed_dir: Path to embryo_dataset_time_elapsed folder with time CSVs
            transform: Optional torchvision transforms to apply to images
            image_format: Image file format ('jpeg', 'png', etc.)
            subset: Optional list of embryo IDs to use (e.g., ['AA83-7', 'AB028-6'])
        """
        self.dataset_dir = Path(dataset_dir)
        self.annotations_dir = Path(annotations_dir)
        self.time_elapsed_dir = Path(time_elapsed_dir)
        self.image_format = image_format.lower()
        self.transform = transform
        
        # Collect all embryo samples
        self.embryo_ids = self._get_embryo_ids()
        
        # Filter by subset if provided
        if subset:
            self.embryo_ids = [e for e in self.embryo_ids if e in subset]
        
        # Load all annotations and build frame-level dataset
        self.samples = self._build_frame_dataset()
        
    def _get_embryo_ids(self) -> List[str]:
        """Get all embryo IDs from dataset directory."""
        embryo_dirs = sorted([
            d.name for d in self.dataset_dir.iterdir() 
            if d.is_dir()
        ])
        return embryo_dirs
    
    def _build_frame_dataset(self) -> List[Dict]:
        """
        Build frame-level dataset by pairing images with phase labels.
        
        Returns:
            List of dictionaries with keys: 'image_path', 'phase', 'phase_idx', 
                                           'embryo_id', 'frame_number', 'time'
        """
        samples = []
        
        for embryo_id in self.embryo_ids:
            # Load phase annotations
            phase_file = self.annotations_dir / f"{embryo_id}_phases.csv"
            if not phase_file.exists():
                print(f"Warning: Phase file not found for {embryo_id}")
                continue
            
            phases_df = pd.read_csv(phase_file, header=None, names=['phase', 'start_frame', 'end_frame'], usecols=[0, 1, 2])
            
            # Load time elapsed data
            time_file = self.time_elapsed_dir / f"{embryo_id}_timeElapsed.csv"
            if not time_file.exists():
                print(f"Warning: Time file not found for {embryo_id}")
                continue
            
            time_df = pd.read_csv(time_file)
            
            # Get all images for this embryo
            embryo_path = self.dataset_dir / embryo_id
            image_files = sorted(glob.glob(
                str(embryo_path / f"*.{self.image_format}")
            ))
            
            if not image_files:
                print(f"Warning: No images found for {embryo_id}")
                continue
            
            # Create time lookup
            time_lookup = dict(zip(time_df['frame_index'], time_df['time']))
            
            # Map each image to its phase
            for image_path in image_files:
                filename = Path(image_path).name
                # Extract frame number from filename (e.g., "...RUN123.jpeg" -> 123)
                frame_number = self._extract_frame_number(filename)
                
                # Find corresponding phase
                phase_label = self._get_phase_for_frame(frame_number, phases_df)
                
                if phase_label is None:
                    continue
                
                # Get time for this frame
                time_val = time_lookup.get(frame_number, None)
                
                samples.append({
                    'image_path': image_path,
                    'phase': phase_label,
                    'phase_idx': self.PHASE_TO_IDX[phase_label],
                    'embryo_id': embryo_id,
                    'frame_number': frame_number,
                    'time': time_val,
                })
        
        print(f"Built dataset with {len(samples)} frame samples from {len(self.embryo_ids)} embryos")
        return samples
    
    @staticmethod
    def _extract_frame_number(filename: str) -> int:
        """
        Extract frame number from filename.
        Expected format: "...RUN{frame_number}.{ext}"
        """
        try:
            # Find RUN prefix and extract number
            if 'RUN' in filename:
                start = filename.index('RUN') + 3
                end = filename.rindex('.')
                return int(filename[start:end])
        except (ValueError, IndexError):
            pass
        return None
    
    @staticmethod
    def _get_phase_for_frame(frame_number: int, phases_df: pd.DataFrame) -> Optional[str]:
        """Get phase label for a given frame number."""
        for _, row in phases_df.iterrows():
            if row['start_frame'] <= frame_number <= row['end_frame']:
                return row['phase']
        return None
    
    def __len__(self) -> int:
        """Return total number of frame samples."""
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Dict:
        """
        Get a single frame sample.
        
        Returns:
            Dictionary with keys:
                - 'image': Tensor image data
                - 'phase': Phase label string
                - 'phase_idx': Phase label index
                - 'embryo_id': Embryo identifier
                - 'frame_number': Frame number
                - 'time': Time elapsed in hours
                - 'image_path': Path to image file
        """
        sample = self.samples[idx]
        
        # Load and process image
        image = Image.open(sample['image_path']).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
        else:
            # Default: convert to tensor
            image = transforms.ToTensor()(image)
        
        return {
            'image': image,
            'phase': sample['phase'],
            'phase_idx': torch.tensor(sample['phase_idx'], dtype=torch.long),
            'embryo_id': sample['embryo_id'],
            'frame_number': sample['frame_number'],
            'time': sample['time'],
            'image_path': sample['image_path'],
        }
    
    def get_phase_distribution(self) -> Dict[str, int]:
        """Get distribution of phases in dataset."""
        distribution = {phase: 0 for phase in self.PHASES}
        for sample in self.samples:
            distribution[sample['phase']] += 1
        return distribution
    
    def get_embryo_ids(self) -> List[str]:
        """Get list of embryo IDs in dataset."""
        return self.embryo_ids


def create_dataloaders(
    dataset_dir: str,
    annotations_dir: str,
    time_elapsed_dir: str,
    batch_size: int = 32,
    num_workers: int = 0,
    train_split: float = 0.7,
    val_split: float = 0.15,
    test_split: float = 0.15,
    random_seed: int = 42,
    transform: Optional[transforms.Compose] = None,
) -> Tuple[DataLoader, DataLoader, DataLoader, Dict]:
    """
    Create train/val/test dataloaders with embryo-level split.
    
    Ensures that frames from the same embryo don't appear in different splits.
    
    Args:
        dataset_dir: Path to embryo_dataset folder
        annotations_dir: Path to embryo_dataset_annotations folder
        time_elapsed_dir: Path to embryo_dataset_time_elapsed folder
        batch_size: Batch size for dataloaders
        num_workers: Number of workers for data loading
        train_split: Proportion of embryos for training
        val_split: Proportion of embryos for validation
        test_split: Proportion of embryos for testing
        random_seed: Random seed for reproducibility
        transform: Optional transforms to apply
    
    Returns:
        Tuple of (train_loader, val_loader, test_loader, split_info_dict)
    """
    np.random.seed(random_seed)
    torch.manual_seed(random_seed)
    
    # Create full dataset
    full_dataset = EmbryoCellDivisionDataset(
        dataset_dir=dataset_dir,
        annotations_dir=annotations_dir,
        time_elapsed_dir=time_elapsed_dir,
        transform=transform,
    )
    
    # Split embryos (not frames)
    embryo_ids = full_dataset.get_embryo_ids()
    n_embryos = len(embryo_ids)
    n_train = int(n_embryos * train_split)
    n_val = int(n_embryos * val_split)
    
    shuffled_ids = np.random.permutation(embryo_ids)
    train_ids = list(shuffled_ids[:n_train])
    val_ids = list(shuffled_ids[n_train:n_train + n_val])
    test_ids = list(shuffled_ids[n_train + n_val:])
    
    # Create split datasets
    train_dataset = EmbryoCellDivisionDataset(
        dataset_dir=dataset_dir,
        annotations_dir=annotations_dir,
        time_elapsed_dir=time_elapsed_dir,
        transform=transform,
        subset=train_ids,
    )
    
    val_dataset = EmbryoCellDivisionDataset(
        dataset_dir=dataset_dir,
        annotations_dir=annotations_dir,
        time_elapsed_dir=time_elapsed_dir,
        transform=transform,
        subset=val_ids,
    )
    
    test_dataset = EmbryoCellDivisionDataset(
        dataset_dir=dataset_dir,
        annotations_dir=annotations_dir,
        time_elapsed_dir=time_elapsed_dir,
        transform=transform,
        subset=test_ids,
    )
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )
    
    split_info = {
        'train_embryos': train_ids,
        'val_embryos': val_ids,
        'test_embryos': test_ids,
        'train_frames': len(train_dataset),
        'val_frames': len(val_dataset),
        'test_frames': len(test_dataset),
        'train_phases': train_dataset.get_phase_distribution(),
        'val_phases': val_dataset.get_phase_distribution(),
        'test_phases': test_dataset.get_phase_distribution(),
    }
    
    return train_loader, val_loader, test_loader, split_info


# Default transformations for training
def get_default_transforms(image_size: Tuple[int, int] = (224, 224)):
    """
    Get default image transformations.
    
    Args:
        image_size: Target image size (height, width)
    
    Returns:
        torchvision.transforms.Compose object
    """
    return transforms.Compose([
        transforms.Resize(image_size),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])


def get_augmentation_transforms(image_size: Tuple[int, int] = (224, 224)):
    """
    Get augmented image transformations for training.
    
    Args:
        image_size: Target image size (height, width)
    
    Returns:
        torchvision.transforms.Compose object
    """
    return transforms.Compose([
        transforms.Resize(image_size),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        transforms.RandomRotation(degrees=10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])


if __name__ == '__main__':
    # Example usage
    base_path = Path(__file__).parent
    
    dataset_dir = base_path / 'embryo_dataset 1-105'
    annotations_dir = base_path / 'embryo_dataset_annotations 1-105'
    time_elapsed_dir = base_path / 'embryo_dataset_time_elapsed 1-105'
    
    # Create dataloaders
    train_loader, val_loader, test_loader, split_info = create_dataloaders(
        dataset_dir=str(dataset_dir),
        annotations_dir=str(annotations_dir),
        time_elapsed_dir=str(time_elapsed_dir),
        batch_size=32,
        num_workers=0,
        transform=get_augmentation_transforms(),
    )
    
    print("\n" + "="*60)
    print("DATASET SUMMARY")
    print("="*60)
    print(f"Training samples: {split_info['train_frames']}")
    print(f"Validation samples: {split_info['val_frames']}")
    print(f"Test samples: {split_info['test_frames']}")
    print(f"\nTotal embryos: {len(split_info['train_embryos']) + len(split_info['val_embryos']) + len(split_info['test_embryos'])}")
    print(f"Training embryos: {len(split_info['train_embryos'])}")
    print(f"Validation embryos: {len(split_info['val_embryos'])}")
    print(f"Test embryos: {len(split_info['test_embryos'])}")
    
    print("\n" + "-"*60)
    print("PHASE DISTRIBUTION")
    print("-"*60)
    print("\nTrain phases:")
    for phase, count in sorted(split_info['train_phases'].items()):
        print(f"  {phase}: {count}")
    
    print("\nValidation phases:")
    for phase, count in sorted(split_info['val_phases'].items()):
        print(f"  {phase}: {count}")
    
    print("\nTest phases:")
    for phase, count in sorted(split_info['test_phases'].items()):
        print(f"  {phase}: {count}")
    
    # Display batch example
    print("\n" + "="*60)
    print("SAMPLE BATCH")
    print("="*60)
    batch = next(iter(train_loader))
    print(f"Batch size: {batch['image'].shape[0]}")
    print(f"Image shape: {batch['image'].shape}")
    print(f"Sample phases: {batch['phase'][:5]}")
    print(f"Sample phase indices: {batch['phase_idx'][:5]}")
