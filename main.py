"""
Main training and evaluation script for WCST Transformer.

This script orchestrates the complete pipeline: data generation, training,
evaluation, and analysis of the WCST transformer model.
"""

import os
import argparse
import torch
import json
from datetime import datetime

from transformer import WCSTTransformer, count_parameters
from dataset import create_wcst_datasets, create_dataloaders
from training import WCSTTrainer
from analysis import run_comprehensive_analysis
from scaling_analysis import ScalingAnalyzer

def main():
    parser = argparse.ArgumentParser(description='Train and analyze WCST Transformer')
    
    # Data parameters
    parser.add_argument('--num_train', type=int, default=10000, help='Number of training episodes')
    parser.add_argument('--num_val', type=int, default=1000, help='Number of validation episodes')
    parser.add_argument('--num_test', type=int, default=1000, help='Number of test episodes')
    parser.add_argument('--trials_per_episode', type=int, default=20, help='Trials per episode')
    parser.add_argument('--rule_change_prob', type=float, default=0.1, help='Rule change probability')
    parser.add_argument('--max_length', type=int, default=400, help='Maximum sequence length')
    
    # Model parameters
    parser.add_argument('--d_model', type=int, default=256, help='Model dimension')
    parser.add_argument('--num_heads', type=int, default=8, help='Number of attention heads')
    parser.add_argument('--num_layers', type=int, default=6, help='Number of transformer layers')
    parser.add_argument('--d_ff', type=int, default=1024, help='Feed-forward dimension')
    parser.add_argument('--dropout', type=float, default=0.1, help='Dropout rate')
    
    # Training parameters
    parser.add_argument('--num_epochs', type=int, default=50, help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size')
    parser.add_argument('--learning_rate', type=float, default=1e-4, help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-4, help='Weight decay')
    
    # Experiment parameters
    parser.add_argument('--exp_name', type=str, default='wcst_experiment', help='Experiment name')
    parser.add_argument('--save_dir', type=str, default='/workspace/experiments', help='Save directory')
    parser.add_argument('--device', type=str, default='auto', help='Device to use (auto/cpu/cuda)')
    
    # Analysis flags
    parser.add_argument('--run_analysis', action='store_true', help='Run interpretability analysis')
    parser.add_argument('--run_scaling', action='store_true', help='Run scaling analysis')
    parser.add_argument('--skip_training', action='store_true', help='Skip training (load existing model)')
    
    args = parser.parse_args()
    
    # Setup device
    if args.device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(args.device)
    
    print(f"Using device: {device}")
    
    # Create experiment directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_dir = os.path.join(args.save_dir, f"{args.exp_name}_{timestamp}")
    os.makedirs(exp_dir, exist_ok=True)
    
    # Save configuration
    config = vars(args)
    config['device'] = str(device)
    config['exp_dir'] = exp_dir
    
    with open(os.path.join(exp_dir, 'config.json'), 'w') as f:
        json.dump(config, f, indent=2)
    
    print(f"Experiment directory: {exp_dir}")
    print(f"Configuration saved to {exp_dir}/config.json")
    
    # Create or load datasets
    dataset_path = os.path.join(exp_dir, 'datasets')
    
    if not os.path.exists(dataset_path) or not args.skip_training:
        print("Creating datasets...")
        train_ds, val_ds, test_ds = create_wcst_datasets(
            num_train=args.num_train,
            num_val=args.num_val,
            num_test=args.num_test,
            trials_per_episode=args.trials_per_episode,
            rule_change_prob=args.rule_change_prob,
            max_length=args.max_length,
            save_path=dataset_path
        )
    else:
        print("Loading existing datasets...")
        from dataset import load_wcst_datasets
        train_ds, val_ds, test_ds = load_wcst_datasets(dataset_path, args.max_length)
    
    # Create data loaders
    train_loader, val_loader, test_loader = create_dataloaders(
        train_ds, val_ds, test_ds, batch_size=args.batch_size
    )
    
    print(f"Dataset sizes - Train: {len(train_ds)}, Val: {len(val_ds)}, Test: {len(test_ds)}")
    
    # Create model
    model_config = {
        'vocab_size': 70,
        'd_model': args.d_model,
        'num_heads': args.num_heads,
        'num_layers': args.num_layers,
        'd_ff': args.d_ff,
        'dropout': args.dropout
    }
    
    model = WCSTTransformer(**model_config)
    print(f"Model created with {count_parameters(model):,} parameters")
    
    # Training
    trainer = WCSTTrainer(model, device)
    model_path = os.path.join(exp_dir, 'model.pth')
    
    if not args.skip_training:
        print("Starting training...")
        
        training_results = trainer.train(
            train_loader, val_loader,
            num_epochs=args.num_epochs,
            learning_rate=args.learning_rate,
            weight_decay=args.weight_decay,
            save_path=exp_dir
        )
        
        # Plot training curves
        trainer.plot_training_curves(os.path.join(exp_dir, 'training_curves.png'))
        
        print("Training completed!")
        
        # Save training summary
        with open(os.path.join(exp_dir, 'training_summary.json'), 'w') as f:
            summary = {
                'final_train_loss': training_results['train_losses'][-1],
                'final_val_loss': training_results['val_losses'][-1],
                'best_val_loss': training_results['best_val_loss'],
                'final_train_acc': training_results['train_accuracies'][-1],
                'final_val_acc': training_results['val_accuracies'][-1]
            }
            json.dump(summary, f, indent=2)
    
    else:
        print("Loading existing model...")
        trainer.load_model(model_path)
    
    # Final evaluation
    print("Evaluating on test set...")
    import torch.nn as nn
    test_loss, test_acc = trainer.evaluate(test_loader, nn.CrossEntropyLoss(ignore_index=-100))
    
    print(f"Test Results - Loss: {test_loss:.4f}, Accuracy: {test_acc:.4f}")
    
    # Save test results
    test_results = {
        'test_loss': test_loss,
        'test_accuracy': test_acc
    }
    
    with open(os.path.join(exp_dir, 'test_results.json'), 'w') as f:
        json.dump(test_results, f, indent=2)
    
    # Analysis
    if args.run_analysis:
        print("Running interpretability analysis...")
        
        analysis_results = run_comprehensive_analysis(
            model_path=model_path,
            dataset=test_ds,
            save_path=os.path.join(exp_dir, 'analysis')
        )
        
        print("Analysis completed!")
    
    # Scaling analysis
    if args.run_scaling:
        print("Running scaling analysis...")
        
        analyzer = ScalingAnalyzer(device)
        
        # Dataset scaling
        print("Analyzing dataset scaling...")
        dataset_scaling = analyzer.analyze_dataset_scaling(
            base_size=1000,
            scale_factors=[1, 2, 4, 8],
            model_config=model_config,
            num_epochs=20,
            save_path=os.path.join(exp_dir, 'scaling', 'dataset')
        )
        
        # Model scaling
        print("Analyzing model scaling...")
        model_scaling = analyzer.analyze_model_scaling(
            dataset_size=5000,
            num_epochs=20,
            save_path=os.path.join(exp_dir, 'scaling', 'model')
        )
        
        # In-context learning
        print("Analyzing in-context learning...")
        icl_results = analyzer.analyze_in_context_learning(
            model=trainer.model,
            save_path=os.path.join(exp_dir, 'scaling', 'icl')
        )
        
        # Save scaling summary
        scaling_summary = {
            'dataset_scaling': dataset_scaling['scaling_analysis'],
            'model_scaling': model_scaling['model_analysis'],
            'icl_analysis': icl_results['icl_analysis']
        }
        
        with open(os.path.join(exp_dir, 'scaling_summary.json'), 'w') as f:
            json.dump(scaling_summary, f, indent=2)
        
        print("Scaling analysis completed!")
    
    # Final summary
    print(f"\n{'='*60}")
    print("EXPERIMENT SUMMARY")
    print(f"{'='*60}")
    print(f"Experiment: {args.exp_name}")
    print(f"Directory: {exp_dir}")
    print(f"Model parameters: {count_parameters(model):,}")
    print(f"Test accuracy: {test_acc:.4f}")
    print(f"Test loss: {test_loss:.4f}")
    print(f"{'='*60}")

if __name__ == "__main__":
    main()