"""
Training loop and utilities for WCST Transformer.

This module implements the training loop, evaluation, and utilities
for training the transformer model on WCST sequences.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Optional
import os
import json
from tqdm import tqdm
import time

from transformer import WCSTTransformer, count_parameters
from dataset import WCSTDataset, create_wcst_datasets, create_dataloaders, analyze_dataset_statistics
from wcst import SEP_TOKEN, EOS_TOKEN, CATEGORY_TOKENS

class WCSTTrainer:
    """
    Trainer class for WCST Transformer model.
    """
    
    def __init__(self, model: WCSTTransformer, device: torch.device = None):
        self.model = model
        self.device = device if device else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
        
        # Training history
        self.train_losses = []
        self.val_losses = []
        self.train_accuracies = []
        self.val_accuracies = []
        self.learning_rates = []
        
        print(f"Using device: {self.device}")
        print(f"Model parameters: {count_parameters(self.model):,}")
    
    def compute_accuracy(self, logits: torch.Tensor, targets: torch.Tensor) -> float:
        """
        Compute accuracy for next token prediction, focusing on category predictions.
        
        Args:
            logits: Model predictions (batch_size, seq_length, vocab_size)
            targets: True targets (batch_size, seq_length)
        
        Returns:
            Accuracy as float
        """
        # Get predictions
        predictions = torch.argmax(logits, dim=-1)
        
        # Create mask for valid targets (not -100 padding)
        valid_mask = (targets != -100)
        
        # Focus on category predictions (tokens 64-67)
        category_mask = torch.zeros_like(targets, dtype=torch.bool)
        for cat_token in CATEGORY_TOKENS:
            category_mask |= (targets == cat_token)
        
        # Combine masks
        eval_mask = valid_mask & category_mask
        
        if eval_mask.sum() == 0:
            return 0.0
        
        # Compute accuracy only on category predictions
        correct = (predictions[eval_mask] == targets[eval_mask]).float()
        accuracy = correct.mean().item()
        
        return accuracy
    
    def train_epoch(self, train_loader: DataLoader, optimizer: optim.Optimizer, 
                   criterion: nn.Module, epoch: int) -> Tuple[float, float]:
        """
        Train for one epoch.
        
        Args:
            train_loader: Training data loader
            optimizer: Optimizer
            criterion: Loss function
            epoch: Current epoch number
        
        Returns:
            Tuple of (average_loss, average_accuracy)
        """
        self.model.train()
        total_loss = 0.0
        total_accuracy = 0.0
        num_batches = 0
        
        pbar = tqdm(train_loader, desc=f'Epoch {epoch}')
        for batch_inputs, batch_targets in pbar:
            batch_inputs = batch_inputs.to(self.device)
            batch_targets = batch_targets.to(self.device)
            
            # Forward pass
            optimizer.zero_grad()
            logits = self.model(batch_inputs)
            
            # Compute loss
            loss = criterion(logits.view(-1, logits.size(-1)), batch_targets.view(-1))
            
            # Backward pass
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            optimizer.step()
            
            # Compute metrics
            with torch.no_grad():
                accuracy = self.compute_accuracy(logits, batch_targets)
            
            total_loss += loss.item()
            total_accuracy += accuracy
            num_batches += 1
            
            # Update progress bar
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'acc': f'{accuracy:.4f}'
            })
        
        avg_loss = total_loss / num_batches
        avg_accuracy = total_accuracy / num_batches
        
        return avg_loss, avg_accuracy
    
    def evaluate(self, data_loader: DataLoader, criterion: nn.Module) -> Tuple[float, float]:
        """
        Evaluate the model on given data loader.
        
        Args:
            data_loader: Data loader to evaluate on
            criterion: Loss function
        
        Returns:
            Tuple of (average_loss, average_accuracy)
        """
        self.model.eval()
        total_loss = 0.0
        total_accuracy = 0.0
        num_batches = 0
        
        with torch.no_grad():
            for batch_inputs, batch_targets in tqdm(data_loader, desc='Evaluating'):
                batch_inputs = batch_inputs.to(self.device)
                batch_targets = batch_targets.to(self.device)
                
                # Forward pass
                logits = self.model(batch_inputs)
                
                # Compute loss
                loss = criterion(logits.view(-1, logits.size(-1)), batch_targets.view(-1))
                
                # Compute accuracy
                accuracy = self.compute_accuracy(logits, batch_targets)
                
                total_loss += loss.item()
                total_accuracy += accuracy
                num_batches += 1
        
        avg_loss = total_loss / num_batches
        avg_accuracy = total_accuracy / num_batches
        
        return avg_loss, avg_accuracy
    
    def train(self, train_loader: DataLoader, val_loader: DataLoader, 
             num_epochs: int = 50, learning_rate: float = 1e-4, 
             weight_decay: float = 1e-4, scheduler_step_size: int = 10,
             scheduler_gamma: float = 0.8, save_path: Optional[str] = None) -> Dict:
        """
        Complete training loop.
        
        Args:
            train_loader: Training data loader
            val_loader: Validation data loader
            num_epochs: Number of epochs to train
            learning_rate: Learning rate
            weight_decay: Weight decay for optimizer
            scheduler_step_size: Step size for learning rate scheduler
            scheduler_gamma: Gamma for learning rate scheduler
            save_path: Optional path to save model and results
        
        Returns:
            Dictionary with training history
        """
        # Setup optimizer and criterion
        optimizer = optim.AdamW(self.model.parameters(), lr=learning_rate, weight_decay=weight_decay)
        criterion = nn.CrossEntropyLoss(ignore_index=-100)
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=scheduler_step_size, gamma=scheduler_gamma)
        
        best_val_loss = float('inf')
        best_model_state = None
        
        print(f"Starting training for {num_epochs} epochs...")
        print(f"Initial learning rate: {learning_rate}")
        
        for epoch in range(1, num_epochs + 1):
            start_time = time.time()
            
            # Train for one epoch
            train_loss, train_acc = self.train_epoch(train_loader, optimizer, criterion, epoch)
            
            # Evaluate on validation set
            val_loss, val_acc = self.evaluate(val_loader, criterion)
            
            # Update learning rate
            scheduler.step()
            current_lr = optimizer.param_groups[0]['lr']
            
            # Record metrics
            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)
            self.train_accuracies.append(train_acc)
            self.val_accuracies.append(val_acc)
            self.learning_rates.append(current_lr)
            
            # Save best model
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_model_state = self.model.state_dict().copy()
            
            epoch_time = time.time() - start_time
            
            print(f"Epoch {epoch}/{num_epochs} ({epoch_time:.1f}s)")
            print(f"  Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}")
            print(f"  Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")
            print(f"  Learning Rate: {current_lr:.6f}")
            print()
        
        # Load best model
        if best_model_state is not None:
            self.model.load_state_dict(best_model_state)
            print(f"Loaded best model with validation loss: {best_val_loss:.4f}")
        
        # Save results
        if save_path:
            self.save_training_results(save_path)
        
        training_history = {
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'train_accuracies': self.train_accuracies,
            'val_accuracies': self.val_accuracies,
            'learning_rates': self.learning_rates,
            'best_val_loss': best_val_loss
        }
        
        return training_history
    
    def save_training_results(self, save_path: str):
        """Save model and training history."""
        os.makedirs(save_path, exist_ok=True)
        
        # Save model
        torch.save(self.model.state_dict(), os.path.join(save_path, 'model.pth'))
        
        # Save training history
        history = {
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'train_accuracies': self.train_accuracies,
            'val_accuracies': self.val_accuracies,
            'learning_rates': self.learning_rates
        }
        
        with open(os.path.join(save_path, 'training_history.json'), 'w') as f:
            json.dump(history, f, indent=2)
        
        print(f"Model and training history saved to {save_path}")
    
    def load_model(self, model_path: str):
        """Load trained model."""
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        print(f"Model loaded from {model_path}")
    
    def plot_training_curves(self, save_path: Optional[str] = None):
        """Plot training curves."""
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
        
        epochs = range(1, len(self.train_losses) + 1)
        
        # Loss curves
        ax1.plot(epochs, self.train_losses, 'b-', label='Train Loss')
        ax1.plot(epochs, self.val_losses, 'r-', label='Val Loss')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.set_title('Training and Validation Loss')
        ax1.legend()
        ax1.grid(True)
        
        # Accuracy curves
        ax2.plot(epochs, self.train_accuracies, 'b-', label='Train Acc')
        ax2.plot(epochs, self.val_accuracies, 'r-', label='Val Acc')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Accuracy')
        ax2.set_title('Training and Validation Accuracy')
        ax2.legend()
        ax2.grid(True)
        
        # Learning rate
        ax3.plot(epochs, self.learning_rates, 'g-')
        ax3.set_xlabel('Epoch')
        ax3.set_ylabel('Learning Rate')
        ax3.set_title('Learning Rate Schedule')
        ax3.set_yscale('log')
        ax3.grid(True)
        
        # Loss difference
        loss_diff = [abs(t - v) for t, v in zip(self.train_losses, self.val_losses)]
        ax4.plot(epochs, loss_diff, 'm-')
        ax4.set_xlabel('Epoch')
        ax4.set_ylabel('|Train Loss - Val Loss|')
        ax4.set_title('Train-Val Loss Difference')
        ax4.grid(True)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Training curves saved to {save_path}")
        
        plt.show()

def evaluate_model_on_rule_changes(model: WCSTTransformer, test_loader: DataLoader, 
                                 device: torch.device) -> Dict:
    """
    Evaluate model performance specifically on rule changes.
    
    Args:
        model: Trained model
        test_loader: Test data loader
        device: Device to run evaluation on
    
    Returns:
        Dictionary with evaluation metrics
    """
    model.eval()
    
    # Track performance before and after rule changes
    pre_change_correct = 0
    post_change_correct = 0
    pre_change_total = 0
    post_change_total = 0
    
    with torch.no_grad():
        for batch_inputs, batch_targets in tqdm(test_loader, desc='Evaluating rule changes'):
            batch_inputs = batch_inputs.to(device)
            batch_targets = batch_targets.to(device)
            
            logits = model(batch_inputs)
            predictions = torch.argmax(logits, dim=-1)
            
            # Analyze each sequence in the batch
            for seq_idx in range(batch_inputs.size(0)):
                seq_input = batch_inputs[seq_idx]
                seq_target = batch_targets[seq_idx]
                seq_pred = predictions[seq_idx]
                
                # Find EOS tokens to identify trial boundaries
                eos_positions = (seq_input == EOS_TOKEN).nonzero(as_tuple=True)[0]
                
                if len(eos_positions) > 1:
                    # Look for potential rule changes between trials
                    for i in range(len(eos_positions) - 1):
                        # This is a simplified analysis - in practice, we'd need
                        # more sophisticated rule change detection
                        trial_start = eos_positions[i] + 1 if i > 0 else 0
                        trial_end = eos_positions[i + 1]
                        
                        # Find category predictions in this trial
                        trial_targets = seq_target[trial_start:trial_end]
                        trial_preds = seq_pred[trial_start:trial_end]
                        
                        category_mask = torch.zeros_like(trial_targets, dtype=torch.bool)
                        for cat_token in CATEGORY_TOKENS:
                            category_mask |= (trial_targets == cat_token)
                        
                        if category_mask.any():
                            correct = (trial_preds[category_mask] == trial_targets[category_mask]).float()
                            
                            # Simplified rule change detection (would need more sophisticated logic)
                            if i < 3:  # First few trials
                                pre_change_correct += correct.sum().item()
                                pre_change_total += correct.numel()
                            else:  # Later trials (potential rule changes)
                                post_change_correct += correct.sum().item()
                                post_change_total += correct.numel()
    
    pre_change_acc = pre_change_correct / pre_change_total if pre_change_total > 0 else 0
    post_change_acc = post_change_correct / post_change_total if post_change_total > 0 else 0
    
    return {
        'pre_change_accuracy': pre_change_acc,
        'post_change_accuracy': post_change_acc,
        'pre_change_total': pre_change_total,
        'post_change_total': post_change_total
    }

if __name__ == "__main__":
    # Test training setup
    print("Testing WCST training setup...")
    
    # Create small datasets for testing
    train_ds, val_ds, test_ds = create_wcst_datasets(
        num_train=1000, num_val=200, num_test=200,
        trials_per_episode=10, max_length=150
    )
    
    train_loader, val_loader, test_loader = create_dataloaders(
        train_ds, val_ds, test_ds, batch_size=8
    )
    
    # Create model
    model = WCSTTransformer(
        vocab_size=70, d_model=128, num_heads=4, 
        num_layers=3, d_ff=256, dropout=0.1
    )
    
    # Create trainer
    trainer = WCSTTrainer(model)
    
    # Quick training test (just 2 epochs)
    print("\nRunning quick training test...")
    history = trainer.train(
        train_loader, val_loader, num_epochs=2, 
        learning_rate=1e-3, save_path='/workspace/test_results'
    )
    
    # Test evaluation
    test_loss, test_acc = trainer.evaluate(test_loader, nn.CrossEntropyLoss(ignore_index=-100))
    print(f"\nTest Results - Loss: {test_loss:.4f}, Accuracy: {test_acc:.4f}")
    
    # Plot curves
    trainer.plot_training_curves('/workspace/test_results/training_curves.png')
    
    print("Training setup test complete!")