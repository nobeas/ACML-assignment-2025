"""
Scaling analysis for WCST Transformer.

This module implements scaling law analysis and in-context learning evaluation
for the WCST transformer model.
"""

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Optional
import os
import json
import pandas as pd
from sklearn.linear_model import LinearRegression
from scipy import stats

from transformer import WCSTTransformer, count_parameters
from dataset import create_scaling_datasets, create_dataloaders, WCSTDataset
from training import WCSTTrainer
from wcst import create_dataset, generate_episode, SortingRule, CATEGORY_TOKENS, SEP_TOKEN, EOS_TOKEN

class ScalingAnalyzer:
    """
    Analyzer for scaling laws and in-context learning in WCST.
    """
    
    def __init__(self, device: torch.device = None):
        self.device = device if device else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.results = {}
    
    def analyze_dataset_scaling(self, base_size: int = 1000, 
                              scale_factors: List[int] = [1, 2, 4, 8, 16],
                              model_config: Dict = None,
                              num_epochs: int = 20,
                              save_path: Optional[str] = None) -> Dict:
        """
        Analyze how performance scales with dataset size.
        
        Args:
            base_size: Base dataset size
            scale_factors: Factors to scale dataset by
            model_config: Model configuration
            num_epochs: Number of training epochs
            save_path: Path to save results
        
        Returns:
            Dictionary with scaling analysis results
        """
        print("Analyzing dataset scaling laws...")
        
        if model_config is None:
            model_config = {
                'vocab_size': 70,
                'd_model': 256,
                'num_heads': 8,
                'num_layers': 6,
                'd_ff': 1024,
                'dropout': 0.1
            }
        
        # Create datasets of different sizes
        datasets = create_scaling_datasets(
            base_size=base_size,
            scale_factors=scale_factors,
            save_path=os.path.join(save_path, 'datasets') if save_path else None
        )
        
        scaling_results = []
        
        for scale_factor in scale_factors:
            print(f"\nTraining on scale factor {scale_factor}...")
            
            train_ds, val_ds, test_ds = datasets[scale_factor]
            train_loader, val_loader, test_loader = create_dataloaders(
                train_ds, val_ds, test_ds, batch_size=32
            )
            
            # Create fresh model for each scale
            model = WCSTTransformer(**model_config)
            trainer = WCSTTrainer(model, self.device)
            
            # Train model
            history = trainer.train(
                train_loader, val_loader, 
                num_epochs=num_epochs,
                learning_rate=1e-4,
                save_path=os.path.join(save_path, f'scale_{scale_factor}') if save_path else None
            )
            
            # Evaluate on test set
            test_loss, test_acc = trainer.evaluate(test_loader, nn.CrossEntropyLoss(ignore_index=-100))
            
            # Record results
            result = {
                'scale_factor': scale_factor,
                'dataset_size': len(train_ds),
                'model_params': count_parameters(model),
                'final_train_loss': history['train_losses'][-1],
                'final_val_loss': history['val_losses'][-1],
                'best_val_loss': history['best_val_loss'],
                'final_train_acc': history['train_accuracies'][-1],
                'final_val_acc': history['val_accuracies'][-1],
                'test_loss': test_loss,
                'test_acc': test_acc
            }
            
            scaling_results.append(result)
            print(f"Scale {scale_factor} - Test Loss: {test_loss:.4f}, Test Acc: {test_acc:.4f}")
        
        # Analyze scaling relationships
        scaling_analysis = self._analyze_scaling_relationships(scaling_results)
        
        results = {
            'scaling_results': scaling_results,
            'scaling_analysis': scaling_analysis,
            'model_config': model_config
        }
        
        if save_path:
            self._plot_scaling_results(scaling_results, scaling_analysis, save_path)
            
            with open(os.path.join(save_path, 'scaling_results.json'), 'w') as f:
                json.dump(results, f, indent=2)
        
        return results
    
    def _analyze_scaling_relationships(self, results: List[Dict]) -> Dict:
        """Analyze scaling law relationships in the results."""
        df = pd.DataFrame(results)
        
        # Extract data for analysis
        dataset_sizes = df['dataset_size'].values
        test_losses = df['test_loss'].values
        test_accs = df['test_acc'].values
        
        # Convert to log scale for power law fitting
        log_sizes = np.log10(dataset_sizes)
        log_losses = np.log10(test_losses)
        
        # Fit power laws
        # Loss ~ Dataset_Size^(-alpha)
        loss_fit = LinearRegression().fit(log_sizes.reshape(-1, 1), log_losses)
        loss_slope = loss_fit.coef_[0]
        loss_r2 = loss_fit.score(log_sizes.reshape(-1, 1), log_losses)
        
        # Accuracy vs dataset size (linear fit in log space)
        acc_fit = LinearRegression().fit(log_sizes.reshape(-1, 1), test_accs)
        acc_slope = acc_fit.coef_[0]
        acc_r2 = acc_fit.score(log_sizes.reshape(-1, 1), test_accs)
        
        # Compute correlation coefficients
        loss_corr, loss_p_value = stats.pearsonr(log_sizes, log_losses)
        acc_corr, acc_p_value = stats.pearsonr(log_sizes, test_accs)
        
        analysis = {
            'loss_scaling_exponent': -loss_slope,  # Negative because loss should decrease
            'loss_scaling_r2': loss_r2,
            'loss_correlation': loss_corr,
            'loss_p_value': loss_p_value,
            'accuracy_slope': acc_slope,
            'accuracy_r2': acc_r2,
            'accuracy_correlation': acc_corr,
            'accuracy_p_value': acc_p_value,
            'follows_power_law': loss_r2 > 0.8 and abs(loss_corr) > 0.9
        }
        
        return analysis
    
    def analyze_model_scaling(self, dataset_size: int = 5000,
                             model_sizes: List[Dict] = None,
                             num_epochs: int = 20,
                             save_path: Optional[str] = None) -> Dict:
        """
        Analyze how performance scales with model size.
        
        Args:
            dataset_size: Fixed dataset size
            model_sizes: List of model configurations
            num_epochs: Number of training epochs
            save_path: Path to save results
        
        Returns:
            Dictionary with model scaling results
        """
        print("Analyzing model scaling laws...")
        
        if model_sizes is None:
            model_sizes = [
                {'d_model': 128, 'num_heads': 4, 'num_layers': 3, 'd_ff': 256},
                {'d_model': 256, 'num_heads': 8, 'num_layers': 4, 'd_ff': 512},
                {'d_model': 384, 'num_heads': 8, 'num_layers': 6, 'd_ff': 768},
                {'d_model': 512, 'num_heads': 8, 'num_layers': 8, 'd_ff': 1024},
            ]
        
        # Create fixed dataset
        from dataset import create_wcst_datasets
        train_ds, val_ds, test_ds = create_wcst_datasets(
            num_train=dataset_size, num_val=dataset_size//5, num_test=dataset_size//5
        )
        
        model_results = []
        
        for i, config in enumerate(model_sizes):
            print(f"\nTraining model {i+1}/{len(model_sizes)}: {config}")
            
            # Add default parameters
            full_config = {
                'vocab_size': 70,
                'dropout': 0.1,
                **config
            }
            
            # Create model
            model = WCSTTransformer(**full_config)
            trainer = WCSTTrainer(model, self.device)
            
            # Create dataloaders
            train_loader, val_loader, test_loader = create_dataloaders(
                train_ds, val_ds, test_ds, batch_size=32
            )
            
            # Train model
            history = trainer.train(
                train_loader, val_loader,
                num_epochs=num_epochs,
                learning_rate=1e-4,
                save_path=os.path.join(save_path, f'model_{i}') if save_path else None
            )
            
            # Evaluate
            test_loss, test_acc = trainer.evaluate(test_loader, nn.CrossEntropyLoss(ignore_index=-100))
            
            # Record results
            result = {
                'model_index': i,
                'model_params': count_parameters(model),
                'config': full_config,
                'final_train_loss': history['train_losses'][-1],
                'final_val_loss': history['val_losses'][-1],
                'best_val_loss': history['best_val_loss'],
                'test_loss': test_loss,
                'test_acc': test_acc
            }
            
            model_results.append(result)
            print(f"Model {i+1} - Params: {count_parameters(model):,}, Test Acc: {test_acc:.4f}")
        
        # Analyze model scaling
        model_analysis = self._analyze_model_scaling_relationships(model_results)
        
        results = {
            'model_results': model_results,
            'model_analysis': model_analysis,
            'dataset_size': dataset_size
        }
        
        if save_path:
            self._plot_model_scaling_results(model_results, model_analysis, save_path)
            
            with open(os.path.join(save_path, 'model_scaling_results.json'), 'w') as f:
                json.dump(results, f, indent=2)
        
        return results
    
    def _analyze_model_scaling_relationships(self, results: List[Dict]) -> Dict:
        """Analyze model scaling relationships."""
        df = pd.DataFrame(results)
        
        params = df['model_params'].values
        test_losses = df['test_loss'].values
        test_accs = df['test_acc'].values
        
        # Log-scale analysis
        log_params = np.log10(params)
        log_losses = np.log10(test_losses)
        
        # Fit scaling laws
        loss_fit = LinearRegression().fit(log_params.reshape(-1, 1), log_losses)
        loss_slope = loss_fit.coef_[0]
        loss_r2 = loss_fit.score(log_params.reshape(-1, 1), log_losses)
        
        acc_fit = LinearRegression().fit(log_params.reshape(-1, 1), test_accs)
        acc_slope = acc_fit.coef_[0]
        acc_r2 = acc_fit.score(log_params.reshape(-1, 1), test_accs)
        
        analysis = {
            'loss_scaling_exponent': -loss_slope,
            'loss_scaling_r2': loss_r2,
            'accuracy_slope': acc_slope,
            'accuracy_r2': acc_r2,
            'follows_scaling_law': loss_r2 > 0.8
        }
        
        return analysis
    
    def analyze_in_context_learning(self, model: WCSTTransformer, 
                                   num_trials_range: List[int] = [5, 10, 15, 20, 25],
                                   num_episodes: int = 100,
                                   save_path: Optional[str] = None) -> Dict:
        """
        Analyze in-context learning capability.
        
        Args:
            model: Trained model
            num_trials_range: Range of trial lengths to test
            num_episodes: Number of episodes to test
            save_path: Path to save results
        
        Returns:
            Dictionary with in-context learning results
        """
        print("Analyzing in-context learning...")
        
        model.eval()
        icl_results = []
        
        for num_trials in num_trials_range:
            print(f"Testing {num_trials} trials per episode...")
            
            # Generate test episodes with this length
            test_episodes = create_dataset(
                num_episodes=num_episodes,
                trials_per_episode=num_trials,
                rule_change_prob=0.2  # Include rule changes
            )
            
            episode_accuracies = []
            trial_position_accuracies = {i: [] for i in range(num_trials)}
            
            for episode in test_episodes:
                trial_accuracies = self._evaluate_episode_trials(model, episode)
                
                if trial_accuracies:
                    episode_accuracies.append(np.mean(trial_accuracies))
                    
                    # Record accuracy by trial position
                    for i, acc in enumerate(trial_accuracies):
                        if i < num_trials:
                            trial_position_accuracies[i].append(acc)
            
            # Compute average accuracies by position
            position_avgs = {}
            for pos, accs in trial_position_accuracies.items():
                position_avgs[pos] = np.mean(accs) if accs else 0.0
            
            result = {
                'num_trials': num_trials,
                'overall_accuracy': np.mean(episode_accuracies) if episode_accuracies else 0.0,
                'accuracy_by_position': position_avgs,
                'num_episodes_evaluated': len(episode_accuracies)
            }
            
            icl_results.append(result)
        
        # Analyze learning trends
        icl_analysis = self._analyze_icl_trends(icl_results)
        
        results = {
            'icl_results': icl_results,
            'icl_analysis': icl_analysis
        }
        
        if save_path:
            self._plot_icl_results(icl_results, icl_analysis, save_path)
            
            with open(os.path.join(save_path, 'icl_results.json'), 'w') as f:
                json.dump(results, f, indent=2)
        
        return results
    
    def _evaluate_episode_trials(self, model: WCSTTransformer, episode: List[int]) -> List[float]:
        """Evaluate accuracy for each trial in an episode."""
        model.eval()
        
        # Parse episode into trials
        trials = []
        current_trial = []
        
        for token in episode:
            current_trial.append(token)
            if token == EOS_TOKEN:
                if len(current_trial) > 8:  # Minimum trial length
                    trials.append(current_trial[:-1])  # Remove EOS
                current_trial = []
        
        if not trials:
            return []
        
        accuracies = []
        context = []
        
        for trial in trials:
            # Find separator and category in trial
            if SEP_TOKEN not in trial:
                continue
            
            sep_idx = trial.index(SEP_TOKEN)
            if sep_idx + 1 >= len(trial):
                continue
            
            input_part = trial[:sep_idx + 1]  # Include SEP
            target_category = trial[sep_idx + 1]
            
            # Create input with context
            full_input = context + input_part
            
            if len(full_input) > 500:  # Truncate if too long
                full_input = full_input[-500:]
            
            # Get model prediction
            with torch.no_grad():
                input_tensor = torch.tensor(full_input, device=model.device).unsqueeze(0)
                logits = model(input_tensor)
                
                # Get prediction for next token after SEP
                next_token_logits = logits[0, -1, :]
                predicted_token = torch.argmax(next_token_logits).item()
                
                # Check if prediction is correct
                accuracy = 1.0 if predicted_token == target_category else 0.0
                accuracies.append(accuracy)
            
            # Add this trial to context for next trial
            context.extend(trial + [EOS_TOKEN])
        
        return accuracies
    
    def _analyze_icl_trends(self, results: List[Dict]) -> Dict:
        """Analyze in-context learning trends."""
        if not results:
            return {}
        
        # Extract data
        num_trials = [r['num_trials'] for r in results]
        accuracies = [r['overall_accuracy'] for r in results]
        
        # Fit linear trend
        if len(num_trials) > 1:
            trend_fit = LinearRegression().fit(np.array(num_trials).reshape(-1, 1), accuracies)
            trend_slope = trend_fit.coef_[0]
            trend_r2 = trend_fit.score(np.array(num_trials).reshape(-1, 1), accuracies)
        else:
            trend_slope = 0.0
            trend_r2 = 0.0
        
        # Analyze position effects (early vs late trials)
        early_late_analysis = {}
        for result in results:
            pos_accs = result['accuracy_by_position']
            if len(pos_accs) >= 4:
                early_acc = np.mean([pos_accs[i] for i in range(min(3, len(pos_accs)))])
                late_acc = np.mean([pos_accs[i] for i in range(max(0, len(pos_accs)-3), len(pos_accs))])
                early_late_analysis[result['num_trials']] = {
                    'early_accuracy': early_acc,
                    'late_accuracy': late_acc,
                    'improvement': late_acc - early_acc
                }
        
        analysis = {
            'shows_icl': trend_slope > 0.01 and trend_r2 > 0.5,
            'trend_slope': trend_slope,
            'trend_r2': trend_r2,
            'max_accuracy': max(accuracies) if accuracies else 0.0,
            'min_accuracy': min(accuracies) if accuracies else 0.0,
            'early_late_analysis': early_late_analysis
        }
        
        return analysis
    
    def _plot_scaling_results(self, results: List[Dict], analysis: Dict, save_path: str):
        """Plot dataset scaling results."""
        os.makedirs(save_path, exist_ok=True)
        
        df = pd.DataFrame(results)
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Loss vs dataset size (log-log plot)
        axes[0, 0].loglog(df['dataset_size'], df['test_loss'], 'bo-')
        axes[0, 0].set_xlabel('Dataset Size')
        axes[0, 0].set_ylabel('Test Loss')
        axes[0, 0].set_title(f'Test Loss vs Dataset Size\n(Scaling Exponent: {analysis["loss_scaling_exponent"]:.3f})')
        axes[0, 0].grid(True)
        
        # Accuracy vs dataset size
        axes[0, 1].semilogx(df['dataset_size'], df['test_acc'], 'ro-')
        axes[0, 1].set_xlabel('Dataset Size')
        axes[0, 1].set_ylabel('Test Accuracy')
        axes[0, 1].set_title('Test Accuracy vs Dataset Size')
        axes[0, 1].grid(True)
        
        # Training curves comparison
        axes[1, 0].plot(df['scale_factor'], df['final_train_loss'], 'g^-', label='Train Loss')
        axes[1, 0].plot(df['scale_factor'], df['final_val_loss'], 'r^-', label='Val Loss')
        axes[1, 0].set_xlabel('Scale Factor')
        axes[1, 0].set_ylabel('Final Loss')
        axes[1, 0].set_title('Final Losses by Scale Factor')
        axes[1, 0].legend()
        axes[1, 0].grid(True)
        
        # Generalization gap
        gap = df['final_val_loss'] - df['final_train_loss']
        axes[1, 1].plot(df['dataset_size'], gap, 'mo-')
        axes[1, 1].set_xlabel('Dataset Size')
        axes[1, 1].set_ylabel('Val Loss - Train Loss')
        axes[1, 1].set_title('Generalization Gap vs Dataset Size')
        axes[1, 1].grid(True)
        
        plt.tight_layout()
        plt.savefig(os.path.join(save_path, 'scaling_analysis.png'), dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_model_scaling_results(self, results: List[Dict], analysis: Dict, save_path: str):
        """Plot model scaling results."""
        os.makedirs(save_path, exist_ok=True)
        
        df = pd.DataFrame(results)
        
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))
        
        # Loss vs model parameters
        axes[0].loglog(df['model_params'], df['test_loss'], 'bo-')
        axes[0].set_xlabel('Model Parameters')
        axes[0].set_ylabel('Test Loss')
        axes[0].set_title(f'Test Loss vs Model Size\n(Scaling Exponent: {analysis["loss_scaling_exponent"]:.3f})')
        axes[0].grid(True)
        
        # Accuracy vs model parameters
        axes[1].semilogx(df['model_params'], df['test_acc'], 'ro-')
        axes[1].set_xlabel('Model Parameters')
        axes[1].set_ylabel('Test Accuracy')
        axes[1].set_title('Test Accuracy vs Model Size')
        axes[1].grid(True)
        
        plt.tight_layout()
        plt.savefig(os.path.join(save_path, 'model_scaling_analysis.png'), dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_icl_results(self, results: List[Dict], analysis: Dict, save_path: str):
        """Plot in-context learning results."""
        os.makedirs(save_path, exist_ok=True)
        
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))
        
        # Overall accuracy vs number of trials
        num_trials = [r['num_trials'] for r in results]
        accuracies = [r['overall_accuracy'] for r in results]
        
        axes[0].plot(num_trials, accuracies, 'go-', linewidth=2, markersize=8)
        axes[0].set_xlabel('Number of Trials in Context')
        axes[0].set_ylabel('Overall Accuracy')
        axes[0].set_title(f'In-Context Learning\n(Trend Slope: {analysis["trend_slope"]:.4f})')
        axes[0].grid(True)
        
        # Accuracy by trial position (for longest context)
        if results:
            longest_result = max(results, key=lambda x: x['num_trials'])
            positions = list(longest_result['accuracy_by_position'].keys())
            position_accs = [longest_result['accuracy_by_position'][pos] for pos in positions]
            
            axes[1].plot(positions, position_accs, 'bo-', linewidth=2, markersize=6)
            axes[1].set_xlabel('Trial Position in Episode')
            axes[1].set_ylabel('Accuracy')
            axes[1].set_title(f'Accuracy by Trial Position\n({longest_result["num_trials"]} trials total)')
            axes[1].grid(True)
        
        plt.tight_layout()
        plt.savefig(os.path.join(save_path, 'icl_analysis.png'), dpi=300, bbox_inches='tight')
        plt.close()

if __name__ == "__main__":
    # Test scaling analysis
    print("Testing scaling analysis...")
    
    analyzer = ScalingAnalyzer()
    
    # Quick test with small datasets
    print("Running quick dataset scaling test...")
    dataset_results = analyzer.analyze_dataset_scaling(
        base_size=100,
        scale_factors=[1, 2],
        num_epochs=3,
        save_path='/workspace/test_scaling'
    )
    
    print(f"Dataset scaling analysis: {dataset_results['scaling_analysis']}")
    
    print("Scaling analysis test complete!")