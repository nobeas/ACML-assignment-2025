"""
Demonstration Script for WCST Transformer Implementation

This script demonstrates all the key capabilities of the WCST transformer
implementation including data generation, training, and analysis.
"""

import torch
import matplotlib.pyplot as plt
import numpy as np
import os

from wcst import (
    create_dataset, generate_trial, generate_episode, 
    visualize_card, visualize_trial, decode_card, SortingRule
)
from transformer import WCSTTransformer, count_parameters
from dataset import create_wcst_datasets, create_dataloaders, analyze_dataset_statistics
from training import WCSTTrainer
from analysis import WCSTAnalyzer
from scaling_analysis import ScalingAnalyzer

def demo_data_generation():
    """Demonstrate WCST data generation capabilities."""
    print("=" * 60)
    print("WCST DATA GENERATION DEMONSTRATION")
    print("=" * 60)
    
    # 1. Card encoding and visualization
    print("\n1. Card Encoding and Visualization:")
    for i in [0, 16, 32, 48, 63]:
        color, shape, quantity = decode_card(i)
        print(f"Card {i}: {visualize_card(i)} -> (color={color}, shape={shape}, quantity={quantity})")
    
    # 2. Trial generation
    print("\n2. Trial Generation:")
    trial_seq, correct_cat = generate_trial()
    print(visualize_trial(trial_seq, correct_cat))
    
    # 3. Episode generation with rule changes
    print("\n3. Episode with Rule Changes:")
    episode = generate_episode(num_trials=5, rule_changes=[2])
    print(f"Episode tokens: {episode}")
    print(f"Episode length: {len(episode)} tokens")
    
    # 4. Dataset creation
    print("\n4. Dataset Creation:")
    dataset = create_dataset(num_episodes=10, trials_per_episode=5)
    print(f"Created dataset with {len(dataset)} episodes")
    avg_length = np.mean([len(ep) for ep in dataset])
    print(f"Average episode length: {avg_length:.1f} tokens")

def demo_transformer_architecture():
    """Demonstrate transformer architecture capabilities."""
    print("=" * 60)
    print("TRANSFORMER ARCHITECTURE DEMONSTRATION")
    print("=" * 60)
    
    # 1. Model creation
    print("\n1. Model Architecture:")
    model = WCSTTransformer(
        vocab_size=70, d_model=256, num_heads=8, 
        num_layers=6, d_ff=1024, dropout=0.1
    )
    print(f"Model parameters: {count_parameters(model):,}")
    print(f"Vocabulary size: 70 tokens")
    print(f"Architecture: {model.num_layers} layers, {model.d_model} dimensions, {model.transformer_blocks[0].attention.num_heads} heads")
    
    # 2. Forward pass test
    print("\n2. Forward Pass Test:")
    batch_size, seq_length = 2, 20
    input_ids = torch.randint(0, 70, (batch_size, seq_length))
    
    print(f"Input shape: {input_ids.shape}")
    
    # Standard forward pass
    logits = model(input_ids)
    print(f"Output logits shape: {logits.shape}")
    
    # Forward pass with attention weights
    logits, attention_weights = model(input_ids, return_attention=True)
    print(f"Number of attention layers: {len(attention_weights)}")
    print(f"Attention shape per layer: {attention_weights[0].shape}")
    
    # 3. Next token generation
    print("\n3. Next Token Generation:")
    test_sequence = torch.tensor([1, 41, 22, 63, 13, 68])  # Example WCST sequence
    next_token = model.generate_next_token(test_sequence)
    print(f"Input sequence: {test_sequence.tolist()}")
    print(f"Generated next token: {next_token}")

def demo_training():
    """Demonstrate training capabilities."""
    print("=" * 60)
    print("TRAINING DEMONSTRATION")
    print("=" * 60)
    
    # 1. Dataset creation
    print("\n1. Creating Training Dataset:")
    train_ds, val_ds, test_ds = create_wcst_datasets(
        num_train=500, num_val=100, num_test=100,
        trials_per_episode=10, max_length=200
    )
    
    # 2. Dataset statistics
    print("\n2. Dataset Statistics:")
    stats = analyze_dataset_statistics(train_ds)
    print(f"Training sequences: {stats['num_sequences']}")
    print(f"Average sequence length: {stats['avg_seq_length']:.1f}")
    print(f"Total tokens: {stats['total_tokens']}")
    print(f"Unique tokens: {stats['unique_tokens']}")
    
    # 3. Model training
    print("\n3. Model Training:")
    model = WCSTTransformer(d_model=128, num_heads=4, num_layers=3, d_ff=256)
    trainer = WCSTTrainer(model)
    
    train_loader, val_loader, test_loader = create_dataloaders(
        train_ds, val_ds, test_ds, batch_size=16
    )
    
    print("Starting quick training (5 epochs)...")
    history = trainer.train(
        train_loader, val_loader, num_epochs=5, 
        learning_rate=1e-3
    )
    
    print(f"Final train loss: {history['train_losses'][-1]:.4f}")
    print(f"Final validation loss: {history['val_losses'][-1]:.4f}")
    print(f"Best validation loss: {history['best_val_loss']:.4f}")
    print(f"Final train accuracy: {history['train_accuracies'][-1]:.4f}")
    print(f"Final validation accuracy: {history['val_accuracies'][-1]:.4f}")
    
    # 4. Test evaluation
    print("\n4. Test Evaluation:")
    import torch.nn as nn
    test_loss, test_acc = trainer.evaluate(test_loader, nn.CrossEntropyLoss(ignore_index=-100))
    print(f"Test loss: {test_loss:.4f}")
    print(f"Test accuracy: {test_acc:.4f}")
    
    return model, test_ds

def demo_analysis(model, dataset):
    """Demonstrate analysis capabilities."""
    print("=" * 60)
    print("ANALYSIS DEMONSTRATION")
    print("=" * 60)
    
    # 1. Create analyzer
    analyzer = WCSTAnalyzer(model)
    
    # 2. Embedding analysis
    print("\n1. Card Embedding Analysis:")
    embedding_results = analyzer.analyze_card_embeddings()
    print(f"Clustering scores:")
    for prop, score in embedding_results['clustering_scores'].items():
        print(f"  {prop}: {score:.4f}")
    print(f"PCA explained variance: {embedding_results['pca_explained_variance']}")
    
    # 3. Attention analysis
    print("\n2. Attention Pattern Analysis:")
    attention_results = analyzer.analyze_attention_patterns(dataset, num_samples=20)
    print(f"Attention to SEP tokens: {len(attention_results['attention_to_sep'])} patterns")
    print(f"Attention to categories: {len(attention_results['attention_to_categories'])} patterns")
    
    # 4. Induction head analysis
    print("\n3. Induction Head Analysis:")
    induction_results = analyzer.analyze_induction_heads(dataset, num_samples=10)
    print(f"Mean induction score: {induction_results['mean_induction_score']:.4f}")
    print(f"Max induction score: {induction_results['max_induction_score']:.4f}")
    if induction_results['best_layer'] >= 0:
        print(f"Best induction layer: {induction_results['best_layer']}")
        print(f"Best induction head: {induction_results['best_head']}")

def demo_scaling_analysis():
    """Demonstrate scaling analysis capabilities."""
    print("=" * 60)
    print("SCALING ANALYSIS DEMONSTRATION")
    print("=" * 60)
    
    analyzer = ScalingAnalyzer()
    
    # 1. Dataset scaling (quick version)
    print("\n1. Dataset Scaling Analysis:")
    print("Running with small datasets for demonstration...")
    
    dataset_results = analyzer.analyze_dataset_scaling(
        base_size=100,
        scale_factors=[1, 2],  # Quick demo
        model_config={'d_model': 128, 'num_heads': 4, 'num_layers': 2, 'd_ff': 256},
        num_epochs=3
    )
    
    scaling_analysis = dataset_results['scaling_analysis']
    print(f"Loss scaling exponent: {scaling_analysis['loss_scaling_exponent']:.4f}")
    print(f"Loss scaling R²: {scaling_analysis['loss_scaling_r2']:.4f}")
    print(f"Follows power law: {scaling_analysis['follows_power_law']}")
    
    # 2. In-context learning analysis
    print("\n2. In-Context Learning Analysis:")
    # Create a simple trained model for ICL analysis
    simple_model = WCSTTransformer(d_model=64, num_heads=2, num_layers=2, d_ff=128)
    
    icl_results = analyzer.analyze_in_context_learning(
        model=simple_model,
        num_trials_range=[5, 10],  # Quick demo
        num_episodes=20
    )
    
    icl_analysis = icl_results['icl_analysis']
    print(f"Shows in-context learning: {icl_analysis['shows_icl']}")
    print(f"Learning trend slope: {icl_analysis['trend_slope']:.4f}")
    print(f"Max accuracy: {icl_analysis['max_accuracy']:.4f}")

def main():
    """Run complete demonstration."""
    print("WISCONSIN CARD SORTING TEST TRANSFORMER")
    print("Complete Implementation Demonstration")
    print("=" * 60)
    
    try:
        # 1. Data generation demo
        demo_data_generation()
        
        # 2. Architecture demo
        demo_transformer_architecture()
        
        # 3. Training demo
        model, dataset = demo_training()
        
        # 4. Analysis demo
        demo_analysis(model, dataset)
        
        # 5. Scaling analysis demo
        demo_scaling_analysis()
        
        print("\n" + "=" * 60)
        print("DEMONSTRATION COMPLETE!")
        print("=" * 60)
        print("All components are working correctly.")
        print("The implementation includes:")
        print("  ✓ WCST data generation with rule changes")
        print("  ✓ Transformer architecture from scratch")
        print("  ✓ Training loop with proper evaluation")
        print("  ✓ Comprehensive analysis tools")
        print("  ✓ Scaling law investigation")
        print("  ✓ In-context learning analysis")
        print("=" * 60)
        
    except Exception as e:
        print(f"Error during demonstration: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()