# Wisconsin Card Sorting Test (WCST) Transformer Implementation

This repository contains a complete implementation of a transformer architecture for the Wisconsin Card Sorting Test, including data generation, training, evaluation, and comprehensive analysis tools.

## Overview

The Wisconsin Card Sorting Test (WCST) is a neuropsychological test that assesses cognitive flexibility and the ability to adapt to changing rules. This implementation:

1. **Encodes WCST cards** with color, shape, and quantity properties
2. **Generates trial sequences** with rule changes and context
3. **Implements a transformer from scratch** using PyTorch
4. **Trains the model** for next token prediction on WCST sequences
5. **Analyzes performance** with various metrics and interpretability tools
6. **Studies scaling laws** and in-context learning capabilities

## Project Structure

```
├── wcst.py                  # WCST data generation and card encoding
├── transformer.py           # Transformer architecture implementation
├── dataset.py              # Dataset management and data loading
├── training.py             # Training loop and evaluation utilities
├── analysis.py             # Interpretability and analysis tools
├── scaling_analysis.py     # Scaling laws and in-context learning analysis
├── main.py                 # Main training and evaluation script
├── requirements.txt        # Python dependencies
└── README_WCST.md          # This file
```

## Installation

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Verify the installation by running tests:
```bash
python wcst.py
python transformer.py
python dataset.py
```

## Usage

### Basic Training

Run a complete experiment with default settings:

```bash
python main.py --exp_name "basic_experiment" --run_analysis --run_scaling
```

### Custom Training

Customize model and training parameters:

```bash
python main.py \
    --exp_name "custom_exp" \
    --num_train 20000 \
    --num_val 2000 \
    --num_test 2000 \
    --d_model 512 \
    --num_heads 8 \
    --num_layers 8 \
    --num_epochs 100 \
    --learning_rate 5e-5 \
    --run_analysis \
    --run_scaling
```

### Analysis Only

Run analysis on existing trained model:

```bash
python main.py \
    --exp_name "analysis_only" \
    --skip_training \
    --run_analysis \
    --run_scaling
```

## Key Components

### 1. WCST Data Generation (`wcst.py`)

- **Card Encoding**: Maps (color, shape, quantity) → integer indices (0-63)
- **Trial Generation**: Creates sequences [cat1, cat2, cat3, cat4, trial, sep, category]
- **Episode Generation**: Multiple trials with rule changes and EOS tokens
- **Visualization**: Human-readable card and trial descriptions

### 2. Transformer Architecture (`transformer.py`)

Implements a complete transformer from scratch:
- **Multi-head self-attention** with scaled dot-product attention
- **Positional encoding** using sinusoidal functions
- **Feed-forward networks** with ReLU activation
- **Layer normalization** and residual connections
- **Causal masking** for autoregressive generation

### 3. Training Framework (`training.py`)

- **Custom loss computation** focusing on category prediction accuracy
- **Learning rate scheduling** with step decay
- **Gradient clipping** for training stability
- **Comprehensive evaluation** including rule change analysis
- **Training curve visualization**

### 4. Analysis Tools (`analysis.py`)

#### Embedding Analysis
- **Property clustering**: How well embeddings cluster by color/shape/quantity
- **Similarity matrices**: Pairwise similarities between card embeddings
- **Dimensionality reduction**: PCA and t-SNE visualizations

#### Attention Analysis
- **Attention patterns**: Focus on SEP tokens and category predictions
- **Multi-layer analysis**: Attention weights across all transformer layers
- **Token-specific attention**: How different token types are attended to

#### Induction Head Detection
- **Pattern recognition**: Identify attention heads that copy patterns
- **Mechanistic analysis**: Understanding how the model processes sequences

### 5. Scaling Analysis (`scaling_analysis.py`)

#### Dataset Scaling Laws
- **Performance vs data size**: How accuracy scales with training data
- **Power law fitting**: Quantify scaling relationships
- **Generalization analysis**: Train-validation gap evolution

#### Model Scaling Laws
- **Performance vs parameters**: Impact of model size on performance
- **Optimal scaling**: Find efficient parameter allocations

#### In-Context Learning
- **Trial position effects**: Performance improvement within episodes
- **Context length analysis**: Impact of longer contexts
- **Rule adaptation**: How quickly the model adapts to rule changes

## Model Architecture Details

### Token Vocabulary (70 tokens total)
- **Cards (0-63)**: All possible (color, shape, quantity) combinations
- **Categories (64-67)**: C1, C2, C3, C4 prediction tokens
- **Special tokens**: SEP (68), EOS (69)

### Sequence Format
```
[cat1, cat2, cat3, cat4, trial_card, SEP, predicted_category, EOS]
```

### Training Objective
Next token prediction with CrossEntropyLoss, focusing on category prediction accuracy after SEP tokens.

## Experimental Results Structure

Each experiment creates a timestamped directory containing:

```
experiments/
└── experiment_name_YYYYMMDD_HHMMSS/
    ├── config.json                 # Experiment configuration
    ├── datasets/                   # Generated datasets
    ├── model.pth                   # Trained model weights
    ├── training_history.json       # Training metrics
    ├── training_curves.png         # Training visualization
    ├── test_results.json          # Final test metrics
    ├── analysis/                   # Interpretability results
    │   ├── embeddings/            # Embedding analysis plots
    │   └── attention/             # Attention pattern plots
    └── scaling/                    # Scaling analysis results
        ├── dataset/               # Dataset scaling experiments
        ├── model/                 # Model scaling experiments
        └── icl/                   # In-context learning analysis
```

## Key Metrics

### Performance Metrics
- **Category Prediction Accuracy**: Primary metric for WCST performance
- **Trial-level Accuracy**: Accuracy per trial within episodes
- **Rule Change Adaptation**: Performance before/after rule changes

### Scaling Metrics
- **Dataset Scaling Exponent**: How loss scales with data size
- **Model Scaling Exponent**: How loss scales with parameters
- **In-Context Learning Slope**: Performance improvement with context

### Interpretability Metrics
- **Embedding Clustering Scores**: Silhouette scores for property clustering
- **Attention Entropy**: Concentration of attention patterns
- **Induction Head Scores**: Strength of pattern copying behavior

## Advanced Features

### Rule Change Detection
The implementation includes sophisticated rule change analysis:
- Track performance across trial boundaries
- Identify perseverative errors (repeating old rules)
- Measure adaptation speed to new rules

### Mechanistic Interpretability
Following recent research on transformer interpretability:
- **Circuit analysis**: Identify computational pathways
- **Attention head specialization**: Different heads for different functions
- **Embedding geometry**: How properties are represented

### Scaling Law Analysis
Comprehensive scaling studies including:
- **Compute-optimal training**: Find best data/model size trade-offs
- **Emergence analysis**: Identify capabilities that emerge at scale
- **Transfer analysis**: How WCST learning transfers to related tasks

## Research Questions Addressed

1. **Can transformers learn WCST rules?** → Performance analysis
2. **How do they represent cards?** → Embedding analysis  
3. **What attention patterns emerge?** → Attention analysis
4. **Do induction heads form?** → Mechanistic analysis
5. **How does performance scale?** → Scaling law analysis
6. **Is there in-context learning?** → ICL analysis

## Implementation Notes

### Memory Efficiency
- **Sequence truncation**: Prevents memory issues with long contexts
- **Gradient accumulation**: Handle large effective batch sizes
- **Mixed precision**: Optional FP16 training support

### Robustness
- **Gradient clipping**: Prevents training instability
- **Learning rate scheduling**: Adaptive learning rates
- **Early stopping**: Prevent overfitting

### Reproducibility
- **Fixed random seeds**: Consistent results across runs
- **Comprehensive logging**: All hyperparameters and metrics saved
- **Version tracking**: Git commit hashes in experiment logs

## Citation

If you use this implementation in your research, please cite:

```bibtex
@misc{wcst_transformer_2024,
  title={Transformer Implementation for Wisconsin Card Sorting Test},
  author={[Your Name]},
  year={2024},
  howpublished={\url{https://github.com/[your-repo]/wcst-transformer}}
}
```

## License

MIT License - see LICENSE file for details.

## Contributing

Contributions welcome! Please see CONTRIBUTING.md for guidelines.

## Troubleshooting

### Common Issues

1. **CUDA out of memory**: Reduce batch size or sequence length
2. **Slow training**: Use smaller model or enable mixed precision
3. **Poor convergence**: Try different learning rates or longer training

### Performance Tips

1. **Data parallelism**: Use multiple GPUs for large experiments
2. **Gradient checkpointing**: Trade compute for memory
3. **Efficient attention**: Consider sparse attention patterns for very long sequences

For more detailed troubleshooting, see the Issues section of the repository.