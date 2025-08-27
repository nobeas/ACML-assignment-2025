# Wisconsin Card Sorting Test (WCST) Transformer Implementation

A comprehensive implementation of a transformer architecture for the Wisconsin Card Sorting Test, including data generation, training, evaluation, and analysis tools for mechanistic interpretability and scaling law research.

## Quick Start

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Run a quick demonstration:
```bash
python3 demo_notebook.py
```

3. Train a full model:
```bash
python3 main.py --exp_name "my_experiment" --run_analysis --run_scaling
```

## Project Structure

- `wcst.py` - WCST data generation and card encoding
- `transformer.py` - Transformer architecture from scratch
- `dataset.py` - Dataset management and data loading
- `training.py` - Training loop and evaluation
- `analysis.py` - Interpretability analysis tools
- `scaling_analysis.py` - Scaling laws and in-context learning
- `main.py` - Complete training and evaluation pipeline
- `demo_notebook.py` - Comprehensive demonstration script

## Key Features

✅ **Complete WCST Implementation**
- Card encoding with color, shape, quantity properties
- Trial generation with rule changes and context
- Episode creation with configurable parameters

✅ **Transformer from Scratch**
- Multi-head self-attention with causal masking
- Positional encoding and layer normalization
- Feed-forward networks and residual connections

✅ **Comprehensive Training**
- Next token prediction for category classification
- Train/validation/test splits with proper evaluation
- Learning rate scheduling and gradient clipping

✅ **Mechanistic Interpretability**
- Embedding analysis and property clustering
- Attention pattern visualization
- Induction head detection and circuit analysis

✅ **Scaling Analysis**
- Dataset scaling laws and power law fitting
- Model scaling relationships
- In-context learning capability analysis

✅ **Production Ready**
- Modular architecture with clear interfaces
- Comprehensive error handling and logging
- Extensive documentation and examples

See `README_WCST.md` for detailed documentation.

## Research Applications

This implementation is designed for research into:
- Cognitive flexibility modeling with transformers
- Mechanistic interpretability of rule learning
- Scaling laws in structured reasoning tasks
- In-context learning emergence and capabilities
- Attention patterns in sequential decision making

## Architecture Overview

### WCST Task Format
- **Cards**: 64 unique cards with (color, shape, quantity) properties
- **Trials**: [cat1, cat2, cat3, cat4, trial_card, SEP, category_prediction]
- **Episodes**: Multiple trials with rule changes and EOS tokens
- **Objective**: Next token prediction for category classification

### Model Architecture
- **Vocabulary**: 70 tokens (64 cards + 4 categories + 2 special)
- **Architecture**: Standard transformer with causal masking
- **Training**: CrossEntropyLoss with focus on category predictions
- **Evaluation**: Accuracy on category predictions after SEP tokens

### Analysis Capabilities
1. **Embedding Analysis**: How cards cluster by properties
2. **Attention Patterns**: What the model attends to
3. **Induction Heads**: Pattern copying mechanisms
4. **Scaling Laws**: Performance vs dataset/model size
5. **In-Context Learning**: Adaptation within episodes

## Example Usage

```python
# Generate WCST data
from wcst import create_dataset, generate_trial
dataset = create_dataset(num_episodes=1000, trials_per_episode=20)

# Create and train model
from transformer import WCSTTransformer
from training import WCSTTrainer
model = WCSTTransformer(d_model=256, num_heads=8, num_layers=6)
trainer = WCSTTrainer(model)
trainer.train(train_loader, val_loader, num_epochs=50)

# Analyze model
from analysis import WCSTAnalyzer
analyzer = WCSTAnalyzer(model)
embedding_results = analyzer.analyze_card_embeddings()
attention_results = analyzer.analyze_attention_patterns(dataset)
```

## Citation

```bibtex
@misc{wcst_transformer_2024,
  title={Transformer Implementation for Wisconsin Card Sorting Test},
  year={2024},
  howpublished={\url{https://github.com/your-repo/wcst-transformer}}
}
```

---

## Original Template Information

<details>
<summary>Click to expand original template details</summary>

This project was built using the Datalumina Data Science template, which is based on [Cookiecutter Data Science](https://cookiecutter-data-science.drivendata.org).

### Project Organization

```
├── LICENSE            <- Open-source license if one is chosen
├── README.md          <- The top-level README for developers using this project
├── data
│   ├── external       <- Data from third party sources
│   ├── interim        <- Intermediate data that has been transformed
│   ├── processed      <- The final, canonical data sets for modeling
│   └── raw            <- The original, immutable data dump
│
├── models             <- Trained and serialized models, model predictions, or model summaries
│
├── notebooks          <- Jupyter notebooks. Naming convention is a number (for ordering),
│                         the creator's initials, and a short `-` delimited description, e.g.
│                         `1.0-jqp-initial-data-exploration`
│
├── references         <- Data dictionaries, manuals, and all other explanatory materials
│
├── reports            <- Generated analysis as HTML, PDF, LaTeX, etc.
│   └── figures        <- Generated graphics and figures to be used in reporting
│
├── requirements.txt   <- The requirements file for reproducing the analysis environment, e.g.
│                         generated with `pip freeze > requirements.txt`
│
└── src                         <- Source code for this project
    │
    ├── __init__.py             <- Makes src a Python module
    │
    ├── config.py               <- Store useful variables and configuration
    │
    ├── dataset.py              <- Scripts to download or generate data
    │
    ├── features.py             <- Code to create features for modeling
    │
    │    
    ├── modeling                
    │   ├── __init__.py 
    │   ├── predict.py          <- Code to run model inference with trained models          
    │   └── train.py            <- Code to train models
    │
    ├── plots.py                <- Code to create visualizations 
    │
    └── services                <- Service classes to connect with external platforms, tools, or APIs
        └── __init__.py 
```

</details>