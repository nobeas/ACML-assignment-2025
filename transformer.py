"""
Transformer Architecture Implementation for WCST

This module implements a transformer model from scratch using PyTorch.
The model is designed for next token prediction on WCST sequences.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional, Tuple

class PositionalEncoding(nn.Module):
    """
    Positional encoding using sinusoidal functions.
    """
    
    def __init__(self, d_model: int, max_seq_length: int = 1000):
        super().__init__()
        self.d_model = d_model
        
        # Create positional encoding matrix
        pe = torch.zeros(max_seq_length, d_model)
        position = torch.arange(0, max_seq_length, dtype=torch.float).unsqueeze(1)
        
        # Create division term for sine and cosine
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * 
                           (-math.log(10000.0) / d_model))
        
        # Apply sine to even indices
        pe[:, 0::2] = torch.sin(position * div_term)
        # Apply cosine to odd indices
        pe[:, 1::2] = torch.cos(position * div_term)
        
        # Add batch dimension and register as buffer
        pe = pe.unsqueeze(0)  # Shape: (1, max_seq_length, d_model)
        self.register_buffer('pe', pe)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Add positional encoding to input embeddings.
        
        Args:
            x: Input tensor of shape (batch_size, seq_length, d_model)
        
        Returns:
            Tensor with positional encoding added
        """
        seq_length = x.size(1)
        return x + self.pe[:, :seq_length, :]

class MultiHeadAttention(nn.Module):
    """
    Multi-head self-attention mechanism.
    """
    
    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % num_heads == 0
        
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        
        # Linear projections for Q, K, V
        self.w_q = nn.Linear(d_model, d_model, bias=False)
        self.w_k = nn.Linear(d_model, d_model, bias=False)
        self.w_v = nn.Linear(d_model, d_model, bias=False)
        self.w_o = nn.Linear(d_model, d_model)
        
        self.dropout = nn.Dropout(dropout)
        self.scale = math.sqrt(self.d_k)
    
    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass of multi-head attention.
        
        Args:
            x: Input tensor of shape (batch_size, seq_length, d_model)
            mask: Optional attention mask
        
        Returns:
            Tuple of (output, attention_weights)
        """
        batch_size, seq_length, d_model = x.size()
        
        # Linear projections and reshape for multi-head
        Q = self.w_q(x).view(batch_size, seq_length, self.num_heads, self.d_k).transpose(1, 2)
        K = self.w_k(x).view(batch_size, seq_length, self.num_heads, self.d_k).transpose(1, 2)
        V = self.w_v(x).view(batch_size, seq_length, self.num_heads, self.d_k).transpose(1, 2)
        
        # Compute scaled dot-product attention
        attention_output, attention_weights = self.scaled_dot_product_attention(Q, K, V, mask)
        
        # Concatenate heads and apply output projection
        attention_output = attention_output.transpose(1, 2).contiguous().view(
            batch_size, seq_length, d_model)
        
        output = self.w_o(attention_output)
        
        return output, attention_weights
    
    def scaled_dot_product_attention(self, Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor, 
                                   mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute scaled dot-product attention.
        
        Args:
            Q: Query tensor (batch_size, num_heads, seq_length, d_k)
            K: Key tensor (batch_size, num_heads, seq_length, d_k)
            V: Value tensor (batch_size, num_heads, seq_length, d_k)
            mask: Optional attention mask
        
        Returns:
            Tuple of (output, attention_weights)
        """
        # Compute attention scores
        scores = torch.matmul(Q, K.transpose(-2, -1)) / self.scale
        
        # Apply mask if provided
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        
        # Apply softmax to get attention weights
        attention_weights = F.softmax(scores, dim=-1)
        attention_weights = self.dropout(attention_weights)
        
        # Apply attention to values
        output = torch.matmul(attention_weights, V)
        
        return output, attention_weights

class FeedForward(nn.Module):
    """
    Position-wise feed-forward network.
    """
    
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of feed-forward network.
        
        Args:
            x: Input tensor of shape (batch_size, seq_length, d_model)
        
        Returns:
            Output tensor of same shape
        """
        return self.linear2(self.dropout(F.relu(self.linear1(x))))

class TransformerBlock(nn.Module):
    """
    Single transformer block with self-attention and feed-forward layers.
    """
    
    def __init__(self, d_model: int, num_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.attention = MultiHeadAttention(d_model, num_heads, dropout)
        self.feed_forward = FeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass of transformer block.
        
        Args:
            x: Input tensor of shape (batch_size, seq_length, d_model)
            mask: Optional attention mask
        
        Returns:
            Tuple of (output, attention_weights)
        """
        # Self-attention with residual connection and layer norm
        attn_output, attention_weights = self.attention(self.norm1(x), mask)
        x = x + self.dropout(attn_output)
        
        # Feed-forward with residual connection and layer norm
        ff_output = self.feed_forward(self.norm2(x))
        x = x + self.dropout(ff_output)
        
        return x, attention_weights

class WCSTTransformer(nn.Module):
    """
    Complete transformer model for WCST next token prediction.
    """
    
    def __init__(self, vocab_size: int = 70, d_model: int = 256, num_heads: int = 8, 
                 num_layers: int = 6, d_ff: int = 1024, max_seq_length: int = 1000, 
                 dropout: float = 0.1):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.num_layers = num_layers
        
        # Token embedding
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.positional_encoding = PositionalEncoding(d_model, max_seq_length)
        
        # Transformer blocks
        self.transformer_blocks = nn.ModuleList([
            TransformerBlock(d_model, num_heads, d_ff, dropout)
            for _ in range(num_layers)
        ])
        
        # Output projection
        self.layer_norm = nn.LayerNorm(d_model)
        self.output_projection = nn.Linear(d_model, vocab_size)
        
        # Initialize weights
        self.init_weights()
    
    def init_weights(self):
        """Initialize model weights."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.xavier_uniform_(module.weight)
    
    def create_causal_mask(self, seq_length: int, device: torch.device) -> torch.Tensor:
        """
        Create causal mask for autoregressive generation.
        
        Args:
            seq_length: Length of sequence
            device: Device to create mask on
        
        Returns:
            Causal mask tensor
        """
        mask = torch.tril(torch.ones(seq_length, seq_length, device=device))
        return mask.unsqueeze(0).unsqueeze(0)  # Add batch and head dimensions
    
    def forward(self, x: torch.Tensor, return_attention: bool = False) -> torch.Tensor:
        """
        Forward pass of the transformer.
        
        Args:
            x: Input token indices of shape (batch_size, seq_length)
            return_attention: Whether to return attention weights
        
        Returns:
            Logits of shape (batch_size, seq_length, vocab_size)
            Optional attention weights if return_attention=True
        """
        batch_size, seq_length = x.size()
        
        # Token embeddings with positional encoding
        x = self.embedding(x) * math.sqrt(self.d_model)
        x = self.positional_encoding(x)
        
        # Create causal mask
        mask = self.create_causal_mask(seq_length, x.device)
        
        # Pass through transformer blocks
        attention_weights = []
        for transformer_block in self.transformer_blocks:
            x, attn_weights = transformer_block(x, mask)
            if return_attention:
                attention_weights.append(attn_weights)
        
        # Layer normalization and output projection
        x = self.layer_norm(x)
        logits = self.output_projection(x)
        
        if return_attention:
            return logits, attention_weights
        return logits
    
    def generate_next_token(self, input_ids: torch.Tensor, temperature: float = 1.0) -> int:
        """
        Generate next token using the model.
        
        Args:
            input_ids: Input sequence tensor
            temperature: Sampling temperature
        
        Returns:
            Next token id
        """
        self.eval()
        with torch.no_grad():
            logits = self.forward(input_ids.unsqueeze(0))  # Add batch dimension
            next_token_logits = logits[0, -1, :] / temperature
            probabilities = F.softmax(next_token_logits, dim=-1)
            next_token = torch.multinomial(probabilities, 1).item()
        return next_token

def count_parameters(model: nn.Module) -> int:
    """Count trainable parameters in model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

if __name__ == "__main__":
    # Test the transformer implementation
    print("Testing WCST Transformer...")
    
    # Model parameters
    vocab_size = 70
    d_model = 256
    num_heads = 8
    num_layers = 6
    
    # Create model
    model = WCSTTransformer(vocab_size=vocab_size, d_model=d_model, 
                           num_heads=num_heads, num_layers=num_layers)
    
    print(f"Model parameters: {count_parameters(model):,}")
    
    # Test forward pass
    batch_size = 2
    seq_length = 10
    x = torch.randint(0, vocab_size, (batch_size, seq_length))
    
    print(f"Input shape: {x.shape}")
    
    logits = model(x)
    print(f"Output shape: {logits.shape}")
    
    # Test with attention weights
    logits, attention_weights = model(x, return_attention=True)
    print(f"Number of attention layers: {len(attention_weights)}")
    print(f"Attention shape per layer: {attention_weights[0].shape}")
    
    # Test next token generation
    input_seq = torch.tensor([1, 41, 22, 63, 13, 68])  # Example from instructions
    next_token = model.generate_next_token(input_seq)
    print(f"Generated next token: {next_token}")
    
    print("Transformer implementation complete!")