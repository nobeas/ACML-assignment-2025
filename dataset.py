"""
Dataset management for WCST training.

This module handles dataset creation, loading, and preprocessing for training
the transformer model on WCST sequences.
"""

import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
from typing import List, Tuple, Dict, Optional
import pickle
import os
from wcst import create_dataset, generate_episode, SortingRule
import random

class WCSTDataset(Dataset):
    """
    PyTorch Dataset for WCST sequences.
    """
    
    def __init__(self, episodes: List[List[int]], max_length: Optional[int] = None):
        """
        Initialize WCST dataset.
        
        Args:
            episodes: List of episode sequences
            max_length: Optional maximum sequence length for truncation
        """
        self.episodes = episodes
        self.max_length = max_length
        
        # Process episodes to create input/target pairs
        self.sequences = []
        self.targets = []
        
        for episode in episodes:
            if max_length and len(episode) > max_length:
                episode = episode[:max_length]
            
            if len(episode) > 1:
                # Input sequence (all but last token)
                input_seq = episode[:-1]
                # Target sequence (all but first token)
                target_seq = episode[1:]
                
                self.sequences.append(torch.tensor(input_seq, dtype=torch.long))
                self.targets.append(torch.tensor(target_seq, dtype=torch.long))
    
    def __len__(self) -> int:
        return len(self.sequences)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.sequences[idx], self.targets[idx]

def collate_fn(batch: List[Tuple[torch.Tensor, torch.Tensor]]) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Custom collate function to handle variable length sequences.
    
    Args:
        batch: List of (input, target) pairs
    
    Returns:
        Padded batch tensors
    """
    inputs, targets = zip(*batch)
    
    # Find maximum length in batch
    max_len = max(len(seq) for seq in inputs)
    
    # Pad sequences
    padded_inputs = []
    padded_targets = []
    
    for inp, tgt in zip(inputs, targets):
        # Pad with zeros (we'll mask these out in loss computation)
        pad_len = max_len - len(inp)
        padded_inp = torch.cat([inp, torch.zeros(pad_len, dtype=torch.long)])
        padded_tgt = torch.cat([tgt, torch.full((pad_len,), -100, dtype=torch.long)])  # -100 is ignored in CrossEntropyLoss
        
        padded_inputs.append(padded_inp)
        padded_targets.append(padded_tgt)
    
    return torch.stack(padded_inputs), torch.stack(padded_targets)

def create_wcst_datasets(num_train: int = 10000, num_val: int = 1000, num_test: int = 1000,
                        trials_per_episode: int = 20, rule_change_prob: float = 0.1,
                        max_length: Optional[int] = None, 
                        save_path: Optional[str] = None) -> Tuple[WCSTDataset, WCSTDataset, WCSTDataset]:
    """
    Create train, validation, and test datasets for WCST.
    
    Args:
        num_train: Number of training episodes
        num_val: Number of validation episodes  
        num_test: Number of test episodes
        trials_per_episode: Trials per episode
        rule_change_prob: Probability of rule change
        max_length: Maximum sequence length
        save_path: Optional path to save datasets
    
    Returns:
        Tuple of (train_dataset, val_dataset, test_dataset)
    """
    print(f"Creating WCST datasets...")
    print(f"Train: {num_train}, Val: {num_val}, Test: {num_test}")
    print(f"Trials per episode: {trials_per_episode}, Rule change prob: {rule_change_prob}")
    
    # Generate datasets
    train_episodes = create_dataset(num_train, trials_per_episode, rule_change_prob)
    val_episodes = create_dataset(num_val, trials_per_episode, rule_change_prob)  
    test_episodes = create_dataset(num_test, trials_per_episode, rule_change_prob)
    
    # Create dataset objects
    train_dataset = WCSTDataset(train_episodes, max_length)
    val_dataset = WCSTDataset(val_episodes, max_length)
    test_dataset = WCSTDataset(test_episodes, max_length)
    
    # Save if path provided
    if save_path:
        os.makedirs(save_path, exist_ok=True)
        
        with open(os.path.join(save_path, 'train.pkl'), 'wb') as f:
            pickle.dump(train_episodes, f)
        with open(os.path.join(save_path, 'val.pkl'), 'wb') as f:
            pickle.dump(val_episodes, f)
        with open(os.path.join(save_path, 'test.pkl'), 'wb') as f:
            pickle.dump(test_episodes, f)
        
        print(f"Datasets saved to {save_path}")
    
    print(f"Dataset sizes - Train: {len(train_dataset)}, Val: {len(val_dataset)}, Test: {len(test_dataset)}")
    
    return train_dataset, val_dataset, test_dataset

def load_wcst_datasets(load_path: str, max_length: Optional[int] = None) -> Tuple[WCSTDataset, WCSTDataset, WCSTDataset]:
    """
    Load previously saved WCST datasets.
    
    Args:
        load_path: Path to load datasets from
        max_length: Optional maximum sequence length
    
    Returns:
        Tuple of (train_dataset, val_dataset, test_dataset)
    """
    with open(os.path.join(load_path, 'train.pkl'), 'rb') as f:
        train_episodes = pickle.load(f)
    with open(os.path.join(load_path, 'val.pkl'), 'rb') as f:
        val_episodes = pickle.load(f)
    with open(os.path.join(load_path, 'test.pkl'), 'rb') as f:
        test_episodes = pickle.load(f)
    
    train_dataset = WCSTDataset(train_episodes, max_length)
    val_dataset = WCSTDataset(val_episodes, max_length)
    test_dataset = WCSTDataset(test_episodes, max_length)
    
    print(f"Datasets loaded from {load_path}")
    print(f"Dataset sizes - Train: {len(train_dataset)}, Val: {len(val_dataset)}, Test: {len(test_dataset)}")
    
    return train_dataset, val_dataset, test_dataset

def create_dataloaders(train_dataset: WCSTDataset, val_dataset: WCSTDataset, test_dataset: WCSTDataset,
                      batch_size: int = 32, num_workers: int = 0) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Create DataLoaders for training.
    
    Args:
        train_dataset: Training dataset
        val_dataset: Validation dataset
        test_dataset: Test dataset
        batch_size: Batch size
        num_workers: Number of workers for data loading
    
    Returns:
        Tuple of (train_loader, val_loader, test_loader)
    """
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, 
        collate_fn=collate_fn, num_workers=num_workers
    )
    
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        collate_fn=collate_fn, num_workers=num_workers
    )
    
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False,
        collate_fn=collate_fn, num_workers=num_workers
    )
    
    return train_loader, val_loader, test_loader

def analyze_dataset_statistics(dataset: WCSTDataset) -> Dict:
    """
    Analyze dataset statistics for insights.
    
    Args:
        dataset: WCST dataset to analyze
    
    Returns:
        Dictionary of statistics
    """
    seq_lengths = [len(seq) for seq in dataset.sequences]
    
    # Token frequency analysis
    all_tokens = torch.cat(dataset.sequences)
    unique_tokens, token_counts = torch.unique(all_tokens, return_counts=True)
    
    stats = {
        'num_sequences': len(dataset.sequences),
        'avg_seq_length': np.mean(seq_lengths),
        'min_seq_length': np.min(seq_lengths),
        'max_seq_length': np.max(seq_lengths),
        'std_seq_length': np.std(seq_lengths),
        'total_tokens': len(all_tokens),
        'unique_tokens': len(unique_tokens),
        'token_frequencies': dict(zip(unique_tokens.tolist(), token_counts.tolist()))
    }
    
    return stats

def create_scaling_datasets(base_size: int = 1000, scale_factors: List[int] = [1, 2, 4, 8, 16],
                           trials_per_episode: int = 20, rule_change_prob: float = 0.1,
                           save_path: Optional[str] = None) -> Dict[int, Tuple[WCSTDataset, WCSTDataset, WCSTDataset]]:
    """
    Create datasets of different sizes for scaling analysis.
    
    Args:
        base_size: Base dataset size
        scale_factors: Factors to scale base size by
        trials_per_episode: Trials per episode
        rule_change_prob: Rule change probability
        save_path: Optional save path
    
    Returns:
        Dictionary mapping scale factor to (train, val, test) datasets
    """
    datasets = {}
    
    for scale in scale_factors:
        print(f"\nCreating datasets for scale factor {scale}...")
        
        train_size = base_size * scale
        val_size = base_size // 5  # Keep validation size constant
        test_size = base_size // 5  # Keep test size constant
        
        scale_save_path = None
        if save_path:
            scale_save_path = os.path.join(save_path, f'scale_{scale}')
        
        datasets[scale] = create_wcst_datasets(
            num_train=train_size,
            num_val=val_size, 
            num_test=test_size,
            trials_per_episode=trials_per_episode,
            rule_change_prob=rule_change_prob,
            save_path=scale_save_path
        )
    
    return datasets

if __name__ == "__main__":
    # Test dataset creation
    print("Testing WCST dataset creation...")
    
    # Create small test datasets
    train_ds, val_ds, test_ds = create_wcst_datasets(
        num_train=100, num_val=20, num_test=20,
        trials_per_episode=10, max_length=200
    )
    
    # Analyze statistics
    print("\nTraining dataset statistics:")
    stats = analyze_dataset_statistics(train_ds)
    for key, value in stats.items():
        if key != 'token_frequencies':
            print(f"{key}: {value}")
    
    # Test dataloaders
    train_loader, val_loader, test_loader = create_dataloaders(
        train_ds, val_ds, test_ds, batch_size=4
    )
    
    # Test batch
    batch_inputs, batch_targets = next(iter(train_loader))
    print(f"\nBatch shapes - Inputs: {batch_inputs.shape}, Targets: {batch_targets.shape}")
    print(f"Sample input: {batch_inputs[0][:20]}...")  # First 20 tokens
    print(f"Sample target: {batch_targets[0][:20]}...")
    
    print("Dataset implementation complete!")