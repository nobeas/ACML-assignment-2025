"""
Analysis and interpretation tools for WCST Transformer.

This module provides tools for analyzing model performance, attention patterns,
and conducting mechanistic interpretability analysis.
"""

import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Optional, Any
import os
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
import pandas as pd

from transformer import WCSTTransformer
from wcst import decode_card, visualize_card, SortingRule, CATEGORY_TOKENS, SEP_TOKEN, EOS_TOKEN
from dataset import WCSTDataset
from training import WCSTTrainer

class WCSTAnalyzer:
    """
    Analyzer class for WCST model interpretation and analysis.
    """
    
    def __init__(self, model: WCSTTransformer, device: torch.device = None):
        self.model = model
        self.device = device if device else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
        self.model.eval()
    
    def extract_embeddings(self, token_ids: List[int]) -> np.ndarray:
        """
        Extract embeddings for given token IDs.
        
        Args:
            token_ids: List of token IDs to extract embeddings for
        
        Returns:
            Numpy array of embeddings (num_tokens, d_model)
        """
        with torch.no_grad():
            token_tensor = torch.tensor(token_ids, device=self.device)
            embeddings = self.model.embedding(token_tensor)
            return embeddings.cpu().numpy()
    
    def analyze_card_embeddings(self, save_path: Optional[str] = None) -> Dict[str, Any]:
        """
        Analyze how cards are embedded in the model.
        
        Args:
            save_path: Optional path to save visualizations
        
        Returns:
            Dictionary with analysis results
        """
        print("Analyzing card embeddings...")
        
        # Extract embeddings for all cards (0-63)
        card_ids = list(range(64))  # Include all tokens up to categories
        embeddings = self.extract_embeddings(card_ids)
        
        # Separate card embeddings (0-63) from other tokens (64+)
        card_embeddings = embeddings[:64]
        special_embeddings = embeddings[64:]
        
        # Analyze card properties
        card_properties = []
        for card_id in range(64):
            color, shape, quantity = decode_card(card_id)
            card_properties.append({
                'card_id': card_id,
                'color': color,
                'shape': shape, 
                'quantity': quantity,
                'embedding': card_embeddings[card_id]
            })
        
        # Compute similarity matrices
        def compute_similarity_matrix(embeddings):
            similarities = np.dot(embeddings, embeddings.T)
            norms = np.linalg.norm(embeddings, axis=1)
            similarities = similarities / (norms[:, None] * norms[None, :])
            return similarities
        
        similarity_matrix = compute_similarity_matrix(card_embeddings)
        
        # Analyze clustering by properties
        def analyze_property_clustering(prop_name: str):
            """Analyze how well embeddings cluster by a specific property."""
            from sklearn.metrics import silhouette_score
            
            properties = [card[prop_name] for card in card_properties]
            if len(set(properties)) > 1:
                score = silhouette_score(card_embeddings, properties)
                return score
            return 0.0
        
        clustering_scores = {
            'color': analyze_property_clustering('color'),
            'shape': analyze_property_clustering('shape'),
            'quantity': analyze_property_clustering('quantity')
        }
        
        # Dimensionality reduction for visualization
        pca = PCA(n_components=2)
        embeddings_2d_pca = pca.fit_transform(card_embeddings)
        
        tsne = TSNE(n_components=2, random_state=42, perplexity=30)
        embeddings_2d_tsne = tsne.fit_transform(card_embeddings)
        
        # Visualizations
        if save_path:
            os.makedirs(save_path, exist_ok=True)
            self._plot_embedding_analysis(
                card_properties, embeddings_2d_pca, embeddings_2d_tsne,
                similarity_matrix, save_path
            )
        
        results = {
            'card_embeddings': card_embeddings,
            'special_embeddings': special_embeddings,
            'similarity_matrix': similarity_matrix,
            'clustering_scores': clustering_scores,
            'pca_explained_variance': pca.explained_variance_ratio_,
            'embeddings_2d_pca': embeddings_2d_pca,
            'embeddings_2d_tsne': embeddings_2d_tsne
        }
        
        return results
    
    def _plot_embedding_analysis(self, card_properties: List[Dict], 
                                embeddings_2d_pca: np.ndarray, embeddings_2d_tsne: np.ndarray,
                                similarity_matrix: np.ndarray, save_path: str):
        """Plot embedding analysis visualizations."""
        
        # Extract properties for coloring
        colors = [card['color'] for card in card_properties]
        shapes = [card['shape'] for card in card_properties]
        quantities = [card['quantity'] for card in card_properties]
        
        # Create color maps
        color_names = ['red', 'blue', 'green', 'yellow']
        shape_names = ['circle', 'square', 'star', 'cross']
        
        # Plot 1: PCA embeddings colored by properties
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        
        # PCA by color
        scatter = axes[0, 0].scatter(embeddings_2d_pca[:, 0], embeddings_2d_pca[:, 1], 
                                   c=colors, cmap='Set1', alpha=0.7)
        axes[0, 0].set_title('PCA: Colored by Card Color')
        axes[0, 0].set_xlabel('PC1')
        axes[0, 0].set_ylabel('PC2')
        
        # PCA by shape
        scatter = axes[0, 1].scatter(embeddings_2d_pca[:, 0], embeddings_2d_pca[:, 1], 
                                   c=shapes, cmap='Set2', alpha=0.7)
        axes[0, 1].set_title('PCA: Colored by Card Shape')
        axes[0, 1].set_xlabel('PC1')
        axes[0, 1].set_ylabel('PC2')
        
        # PCA by quantity
        scatter = axes[0, 2].scatter(embeddings_2d_pca[:, 0], embeddings_2d_pca[:, 1], 
                                   c=quantities, cmap='viridis', alpha=0.7)
        axes[0, 2].set_title('PCA: Colored by Card Quantity')
        axes[0, 2].set_xlabel('PC1')
        axes[0, 2].set_ylabel('PC2')
        
        # t-SNE by color
        axes[1, 0].scatter(embeddings_2d_tsne[:, 0], embeddings_2d_tsne[:, 1], 
                          c=colors, cmap='Set1', alpha=0.7)
        axes[1, 0].set_title('t-SNE: Colored by Card Color')
        axes[1, 0].set_xlabel('t-SNE 1')
        axes[1, 0].set_ylabel('t-SNE 2')
        
        # t-SNE by shape
        axes[1, 1].scatter(embeddings_2d_tsne[:, 0], embeddings_2d_tsne[:, 1], 
                          c=shapes, cmap='Set2', alpha=0.7)
        axes[1, 1].set_title('t-SNE: Colored by Card Shape')
        axes[1, 1].set_xlabel('t-SNE 1')
        axes[1, 1].set_ylabel('t-SNE 2')
        
        # t-SNE by quantity
        axes[1, 2].scatter(embeddings_2d_tsne[:, 0], embeddings_2d_tsne[:, 1], 
                          c=quantities, cmap='viridis', alpha=0.7)
        axes[1, 2].set_title('t-SNE: Colored by Card Quantity')
        axes[1, 2].set_xlabel('t-SNE 1')
        axes[1, 2].set_ylabel('t-SNE 2')
        
        plt.tight_layout()
        plt.savefig(os.path.join(save_path, 'embedding_analysis.png'), dpi=300, bbox_inches='tight')
        plt.close()
        
        # Plot 2: Similarity matrix
        plt.figure(figsize=(12, 10))
        sns.heatmap(similarity_matrix, cmap='RdBu_r', center=0, square=True)
        plt.title('Card Embedding Similarity Matrix')
        plt.xlabel('Card ID')
        plt.ylabel('Card ID')
        plt.savefig(os.path.join(save_path, 'similarity_matrix.png'), dpi=300, bbox_inches='tight')
        plt.close()
    
    def extract_attention_patterns(self, input_sequence: torch.Tensor, 
                                 return_all_layers: bool = True) -> List[torch.Tensor]:
        """
        Extract attention patterns from model.
        
        Args:
            input_sequence: Input sequence tensor (batch_size, seq_length)
            return_all_layers: Whether to return attention from all layers
        
        Returns:
            List of attention weight tensors for each layer
        """
        self.model.eval()
        with torch.no_grad():
            # Get attention weights from forward pass
            _, attention_weights = self.model(input_sequence, return_attention=True)
            
            if return_all_layers:
                return attention_weights
            else:
                return [attention_weights[-1]]  # Return only last layer
    
    def analyze_attention_patterns(self, dataset: WCSTDataset, num_samples: int = 50,
                                 save_path: Optional[str] = None) -> Dict[str, Any]:
        """
        Analyze attention patterns across different types of tokens.
        
        Args:
            dataset: Dataset to sample from
            num_samples: Number of samples to analyze
            save_path: Optional path to save visualizations
        
        Returns:
            Dictionary with attention analysis results
        """
        print("Analyzing attention patterns...")
        
        # Sample sequences from dataset
        sample_indices = np.random.choice(len(dataset), min(num_samples, len(dataset)), replace=False)
        
        attention_to_sep = []
        attention_to_categories = []
        attention_to_trial_cards = []
        
        for idx in sample_indices:
            sequence, _ = dataset[idx]
            sequence = sequence.unsqueeze(0).to(self.device)  # Add batch dimension
            
            if sequence.size(1) < 10:  # Skip very short sequences
                continue
            
            # Get attention weights
            attention_weights = self.extract_attention_patterns(sequence)
            
            # Analyze attention from last layer, last head (as example)
            last_layer_attention = attention_weights[-1][0, -1]  # (seq_len, seq_len)
            
            # Find special token positions
            seq_tokens = sequence[0].cpu().numpy()
            sep_positions = np.where(seq_tokens == SEP_TOKEN)[0]
            category_positions = []
            for cat_token in CATEGORY_TOKENS:
                category_positions.extend(np.where(seq_tokens == cat_token)[0])
            
            # Analyze attention patterns
            if len(sep_positions) > 0:
                # Attention to SEP tokens
                for sep_pos in sep_positions:
                    if sep_pos < last_layer_attention.size(0):
                        attention_to_sep.append(last_layer_attention[:, sep_pos].cpu().numpy())
            
            if len(category_positions) > 0:
                # Attention to category tokens
                for cat_pos in category_positions:
                    if cat_pos < last_layer_attention.size(0):
                        attention_to_categories.append(last_layer_attention[:, cat_pos].cpu().numpy())
        
        results = {
            'attention_to_sep': attention_to_sep,
            'attention_to_categories': attention_to_categories,
            'attention_to_trial_cards': attention_to_trial_cards
        }
        
        if save_path:
            os.makedirs(save_path, exist_ok=True)
            self._plot_attention_analysis(results, save_path)
        
        return results
    
    def _plot_attention_analysis(self, attention_results: Dict, save_path: str):
        """Plot attention analysis results."""
        
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))
        
        # Plot average attention to SEP tokens
        if attention_results['attention_to_sep']:
            sep_attention = np.array(attention_results['attention_to_sep'])
            avg_sep_attention = np.mean(sep_attention, axis=0)
            
            axes[0].plot(avg_sep_attention)
            axes[0].set_title('Average Attention to SEP Tokens')
            axes[0].set_xlabel('Token Position')
            axes[0].set_ylabel('Attention Weight')
            axes[0].grid(True)
        
        # Plot average attention to category tokens
        if attention_results['attention_to_categories']:
            cat_attention = np.array(attention_results['attention_to_categories'])
            avg_cat_attention = np.mean(cat_attention, axis=0)
            
            axes[1].plot(avg_cat_attention)
            axes[1].set_title('Average Attention to Category Tokens')
            axes[1].set_xlabel('Token Position')
            axes[1].set_ylabel('Attention Weight')
            axes[1].grid(True)
        
        plt.tight_layout()
        plt.savefig(os.path.join(save_path, 'attention_analysis.png'), dpi=300, bbox_inches='tight')
        plt.close()
    
    def analyze_induction_heads(self, dataset: WCSTDataset, num_samples: int = 20) -> Dict[str, float]:
        """
        Analyze potential induction head behavior in the model.
        
        Args:
            dataset: Dataset to analyze
            num_samples: Number of samples to analyze
        
        Returns:
            Dictionary with induction head metrics
        """
        print("Analyzing induction head patterns...")
        
        # Look for attention patterns that might indicate induction heads
        # Induction heads typically attend to previous instances of the current token
        
        induction_scores = []
        
        for i in range(min(num_samples, len(dataset))):
            sequence, _ = dataset[i]
            sequence = sequence.unsqueeze(0).to(self.device)
            
            if sequence.size(1) < 20:  # Need sufficient length
                continue
            
            attention_weights = self.extract_attention_patterns(sequence)
            
            # Analyze each layer for induction patterns
            for layer_idx, layer_attention in enumerate(attention_weights):
                # layer_attention shape: (batch, num_heads, seq_len, seq_len)
                batch_size, num_heads, seq_len, _ = layer_attention.shape
                
                for head_idx in range(num_heads):
                    head_attention = layer_attention[0, head_idx].cpu().numpy()
                    
                    # Look for diagonal-like patterns (attending to previous occurrences)
                    induction_score = self._compute_induction_score(head_attention)
                    induction_scores.append({
                        'layer': layer_idx,
                        'head': head_idx,
                        'score': induction_score
                    })
        
        # Aggregate results
        if induction_scores:
            df = pd.DataFrame(induction_scores)
            results = {
                'mean_induction_score': df['score'].mean(),
                'max_induction_score': df['score'].max(),
                'best_layer': df.loc[df['score'].idxmax(), 'layer'],
                'best_head': df.loc[df['score'].idxmax(), 'head'],
                'layer_scores': df.groupby('layer')['score'].mean().to_dict(),
                'head_scores': df.groupby(['layer', 'head'])['score'].mean().to_dict()
            }
        else:
            results = {
                'mean_induction_score': 0.0,
                'max_induction_score': 0.0,
                'best_layer': -1,
                'best_head': -1,
                'layer_scores': {},
                'head_scores': {}
            }
        
        return results
    
    def _compute_induction_score(self, attention_matrix: np.ndarray) -> float:
        """
        Compute a score indicating induction head behavior.
        
        Args:
            attention_matrix: Attention matrix (seq_len, seq_len)
        
        Returns:
            Induction score (higher = more induction-like)
        """
        seq_len = attention_matrix.shape[0]
        
        if seq_len < 5:
            return 0.0
        
        # Look for patterns where tokens attend to previous similar tokens
        # This is a simplified heuristic
        
        induction_score = 0.0
        count = 0
        
        for i in range(2, seq_len):  # Start from position 2
            # Look at attention from position i
            attention_from_i = attention_matrix[i]
            
            # Check if it attends strongly to positions before i-1
            # (classic induction pattern: A B ... A -> attends to B)
            for j in range(i - 1):
                if attention_from_i[j] > 0.1:  # Threshold for "strong" attention
                    induction_score += attention_from_i[j]
                    count += 1
        
        return induction_score / max(count, 1)

def run_comprehensive_analysis(model_path: str, dataset: WCSTDataset, 
                             save_path: str = '/workspace/analysis_results') -> Dict[str, Any]:
    """
    Run comprehensive analysis on trained model.
    
    Args:
        model_path: Path to trained model
        dataset: Dataset for analysis
        save_path: Path to save analysis results
    
    Returns:
        Dictionary with all analysis results
    """
    print("Running comprehensive WCST model analysis...")
    
    # Load model
    model = WCSTTransformer()
    model.load_state_dict(torch.load(model_path, map_location='cpu'))
    
    # Create analyzer
    analyzer = WCSTAnalyzer(model)
    
    # Run analyses
    embedding_results = analyzer.analyze_card_embeddings(
        save_path=os.path.join(save_path, 'embeddings')
    )
    
    attention_results = analyzer.analyze_attention_patterns(
        dataset, num_samples=100,
        save_path=os.path.join(save_path, 'attention')
    )
    
    induction_results = analyzer.analyze_induction_heads(dataset, num_samples=50)
    
    # Combine results
    all_results = {
        'embeddings': embedding_results,
        'attention': attention_results,
        'induction': induction_results
    }
    
    print(f"Analysis complete! Results saved to {save_path}")
    
    return all_results

if __name__ == "__main__":
    # Test analysis tools
    print("Testing WCST analysis tools...")
    
    # Create a simple model for testing
    model = WCSTTransformer(d_model=128, num_heads=4, num_layers=2)
    analyzer = WCSTAnalyzer(model)
    
    # Test embedding analysis
    print("Testing embedding analysis...")
    embedding_results = analyzer.analyze_card_embeddings('/workspace/test_analysis')
    
    print(f"Clustering scores: {embedding_results['clustering_scores']}")
    print(f"PCA explained variance: {embedding_results['pca_explained_variance']}")
    
    print("Analysis tools test complete!")