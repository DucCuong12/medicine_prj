"""
Utility functions for embryo cell division stage classification dataset.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Dict, List, Tuple
from collections import defaultdict


def analyze_dataset_statistics(
    annotations_dir: str,
    time_elapsed_dir: str,
) -> Dict:
    """
    Analyze and print dataset statistics.
    
    Args:
        annotations_dir: Path to annotations directory
        time_elapsed_dir: Path to time_elapsed directory
    
    Returns:
        Dictionary with statistics
    """
    annotations_dir = Path(annotations_dir)
    time_elapsed_dir = Path(time_elapsed_dir)
    
    stats = {
        'total_embryos': 0,
        'total_frames': 0,
        'phase_counts': defaultdict(int),
        'avg_frames_per_embryo': 0,
        'avg_duration_hours': 0,
        'embryo_details': {},
    }
    
    annotation_files = sorted(annotations_dir.glob('*_phases.csv'))
    
    for phase_file in annotation_files:
        embryo_id = phase_file.stem.replace('_phases', '')
        
        # Get phase info
        phases_df = pd.read_csv(phase_file, header=None, names=['phase', 'start_frame', 'end_frame'])
        n_frames = phases_df['end_frame'].max()
        
        # Get time info
        time_file = time_elapsed_dir / f"{embryo_id}_timeElapsed.csv"
        if time_file.exists():
            time_df = pd.read_csv(time_file)
            duration = time_df['time'].max() if len(time_df) > 0 else 0
        else:
            duration = 0
        
        stats['total_embryos'] += 1
        stats['total_frames'] += n_frames
        
        for _, row in phases_df.iterrows():
            phase_length = row['end_frame'] - row['start_frame'] + 1
            stats['phase_counts'][row['phase']] += phase_length
        
        stats['embryo_details'][embryo_id] = {
            'n_frames': n_frames,
            'duration_hours': duration,
            'phases': list(phases_df['phase'].values),
        }
    
    if stats['total_embryos'] > 0:
        stats['avg_frames_per_embryo'] = stats['total_frames'] / stats['total_embryos']
        durations = [e['duration_hours'] for e in stats['embryo_details'].values()]
        stats['avg_duration_hours'] = np.mean(durations)
        stats['min_duration_hours'] = np.min(durations)
        stats['max_duration_hours'] = np.max(durations)
    
    return stats


def print_dataset_statistics(stats: Dict) -> None:
    """Print formatted dataset statistics."""
    print("\n" + "="*70)
    print("DATASET STATISTICS")
    print("="*70)
    print(f"Total embryos: {stats['total_embryos']}")
    print(f"Total frames: {stats['total_frames']}")
    print(f"Average frames per embryo: {stats['avg_frames_per_embryo']:.1f}")
    print(f"Average duration: {stats['avg_duration_hours']:.2f} hours")
    print(f"Duration range: {stats['min_duration_hours']:.2f} - {stats['max_duration_hours']:.2f} hours")
    
    print("\n" + "-"*70)
    print("PHASE DISTRIBUTION")
    print("-"*70)
    total_frames = sum(stats['phase_counts'].values())
    for phase in sorted(stats['phase_counts'].keys()):
        count = stats['phase_counts'][phase]
        percentage = (count / total_frames) * 100
        print(f"  {phase:6s}: {count:6d} frames ({percentage:5.1f}%)")


def plot_phase_distribution(stats: Dict, save_path: str = None) -> None:
    """
    Plot phase distribution.
    
    Args:
        stats: Statistics dictionary from analyze_dataset_statistics
        save_path: Optional path to save figure
    """
    phases = sorted(stats['phase_counts'].keys())
    counts = [stats['phase_counts'][p] for p in phases]
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    bars = ax.bar(phases, counts, color='steelblue', edgecolor='black', alpha=0.7)
    
    # Add value labels on bars
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{int(height)}',
                ha='center', va='bottom', fontsize=10)
    
    ax.set_xlabel('Cell Division Phase', fontsize=12, fontweight='bold')
    ax.set_ylabel('Number of Frames', fontsize=12, fontweight='bold')
    ax.set_title('Embryo Cell Division Phase Distribution', fontsize=14, fontweight='bold')
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300)
        print(f"Saved plot to {save_path}")
    
    plt.show()


def plot_embryo_timeline(
    annotations_dir: str,
    time_elapsed_dir: str,
    embryo_ids: List[str] = None,
    save_path: str = None,
) -> None:
    """
    Plot timeline of phases for multiple embryos.
    
    Args:
        annotations_dir: Path to annotations directory
        time_elapsed_dir: Path to time_elapsed directory
        embryo_ids: List of embryo IDs to plot (if None, plot first 10)
        save_path: Optional path to save figure
    """
    annotations_dir = Path(annotations_dir)
    time_elapsed_dir = Path(time_elapsed_dir)
    
    if embryo_ids is None:
        annotation_files = sorted(annotations_dir.glob('*_phases.csv'))
        embryo_ids = [f.stem.replace('_phases', '') for f in annotation_files[:10]]
    
    # Phase colors (using a colormap)
    phases_list = ['tPB2', 'tPNa', 'tPNf', 't2', 't3', 't4', 't5', 't6', 't7', 't8']
    colors = plt.cm.tab10(np.linspace(0, 1, len(phases_list)))
    phase_colors = {phase: colors[i] for i, phase in enumerate(phases_list)}
    
    fig, axes = plt.subplots(len(embryo_ids), 1, figsize=(14, 2*len(embryo_ids)))
    
    if len(embryo_ids) == 1:
        axes = [axes]
    
    for idx, embryo_id in enumerate(embryo_ids):
        ax = axes[idx]
        
        phase_file = annotations_dir / f"{embryo_id}_phases.csv"
        if not phase_file.exists():
            continue
        
        phases_df = pd.read_csv(phase_file, header=None, names=['phase', 'start_frame', 'end_frame'])
        
        # Get time mapping
        time_file = time_elapsed_dir / f"{embryo_id}_timeElapsed.csv"
        if time_file.exists():
            time_df = pd.read_csv(time_file)
            frame_to_time = dict(zip(time_df['frame_index'], time_df['time']))
        else:
            frame_to_time = {}
        
        # Plot phases as horizontal bars
        for _, row in phases_df.iterrows():
            phase = row['phase']
            start_frame = row['start_frame']
            end_frame = row['end_frame']
            
            start_time = frame_to_time.get(start_frame, start_frame)
            end_time = frame_to_time.get(end_frame, end_frame)
            duration = end_time - start_time
            
            color = phase_colors.get(phase, 'gray')
            ax.barh(0, duration, left=start_time, height=0.5, 
                   color=color, edgecolor='black', label=phase)
        
        ax.set_ylim(-0.5, 0.5)
        ax.set_xlim(0, max(frame_to_time.values()) if frame_to_time else 300)
        ax.set_ylabel(embryo_id, fontsize=10, fontweight='bold')
        ax.set_yticks([])
        ax.grid(axis='x', alpha=0.3)
        
        if idx == 0:
            handles, labels = ax.get_legend_handles_labels()
            ax.legend(handles, labels, loc='upper center', 
                     bbox_to_anchor=(1.15, 1), ncol=1, fontsize=8)
    
    axes[-1].set_xlabel('Time Elapsed (hours)', fontsize=12, fontweight='bold')
    fig.suptitle('Embryo Development Timeline', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved timeline plot to {save_path}")
    
    plt.show()


def get_class_weights(stats: Dict) -> np.ndarray:
    """
    Calculate class weights for imbalanced dataset.
    Useful for weighted loss functions.
    
    Args:
        stats: Statistics dictionary from analyze_dataset_statistics
    
    Returns:
        Array of class weights indexed by phase
    """
    phases = sorted(stats['phase_counts'].keys())
    counts = np.array([stats['phase_counts'][p] for p in phases])
    
    # Inverse frequency weighting
    weights = len(phases) / (counts + 1e-8)
    weights = weights / weights.sum() * len(phases)
    
    return weights


def print_class_weights(stats: Dict) -> None:
    """Print class weights for imbalanced learning."""
    weights = get_class_weights(stats)
    phases = sorted(stats['phase_counts'].keys())
    
    print("\n" + "="*70)
    print("CLASS WEIGHTS (for imbalanced learning)")
    print("="*70)
    for phase, weight in zip(phases, weights):
        print(f"  {phase}: {weight:.4f}")


def save_phase_sequence_info(
    annotations_dir: str,
    output_file: str = 'phase_sequences.csv',
) -> pd.DataFrame:
    """
    Save information about phase sequences for each embryo.
    
    Args:
        annotations_dir: Path to annotations directory
        output_file: Path to save CSV file
    
    Returns:
        DataFrame with phase sequence information
    """
    annotations_dir = Path(annotations_dir)
    
    data = []
    annotation_files = sorted(annotations_dir.glob('*_phases.csv'))
    
    for phase_file in annotation_files:
        embryo_id = phase_file.stem.replace('_phases', '')
        
        phases_df = pd.read_csv(phase_file, header=None, names=['phase', 'start_frame', 'end_frame'])
        
        for _, row in phases_df.iterrows():
            data.append({
                'embryo_id': embryo_id,
                'phase': row['phase'],
                'start_frame': row['start_frame'],
                'end_frame': row['end_frame'],
                'duration_frames': row['end_frame'] - row['start_frame'] + 1,
            })
    
    df = pd.DataFrame(data)
    df.to_csv(output_file, index=False)
    print(f"Saved phase sequence info to {output_file}")
    
    return df


if __name__ == '__main__':
    # Example usage
    base_path = Path(__file__).parent
    
    annotations_dir = base_path / 'embryo_dataset_annotations 1-105'
    time_elapsed_dir = base_path / 'embryo_dataset_time_elapsed 1-105'
    
    # Analyze statistics
    stats = analyze_dataset_statistics(
        annotations_dir=str(annotations_dir),
        time_elapsed_dir=str(time_elapsed_dir),
    )
    
    # Print statistics
    print_dataset_statistics(stats)
    print_class_weights(stats)
    
    # Save phase sequences
    save_phase_sequence_info(
        annotations_dir=str(annotations_dir),
        output_file='phase_sequences.csv'
    )
    
    # Plot distributions
    plot_phase_distribution(stats, save_path='phase_distribution.png')
    plot_embryo_timeline(
        annotations_dir=str(annotations_dir),
        time_elapsed_dir=str(time_elapsed_dir),
        embryo_ids=None,
        save_path='embryo_timeline.png',
    )
