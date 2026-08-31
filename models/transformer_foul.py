"""
PyTorch implementation of the Temporal Action Transformer
for sequence-level volleyball foul classification.
"""
import math
import torch
import torch.nn as nn

class PositionalEncoding(nn.Module):
    """
    Standard sinusoidal positional encoding to inject temporal sequence order.
    """
    def __init__(self, d_model, max_len=5000):
        super(PositionalEncoding, self).__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # Shape: (1, max_len, d_model)
        self.register_buffer('pe', pe)

    def forward(self, x):
        """
        x shape: (Batch Size, Seq Length, d_model)
        """
        x = x + self.pe[:, :x.size(1)]
        return x

class TemporalActionTransformer(nn.Module):
    def __init__(self, input_dim=42, d_model=128, nhead=4, num_layers=3, num_classes=6, dim_feedforward=256, dropout=0.1):
        super(TemporalActionTransformer, self).__init__()
        
        # Linear layer to project joint coordinate shapes to transformer dimension d_model
        self.input_projection = nn.Linear(input_dim, d_model)
        
        self.pos_encoder = PositionalEncoding(d_model)
        
        # Transformer Encoder Stack
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # Layer Norm
        self.norm = nn.LayerNorm(d_model)
        
        # Classification Head
        self.fc1 = nn.Linear(d_model, dim_feedforward)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(dim_feedforward, num_classes)

    def forward(self, x):
        """
        x shape: (Batch, SeqLen, InputDim)
           Batch: batch size
           SeqLen: number of frames (e.g. 45 frames)
           InputDim: flattened joints coordinates (e.g. 12 joints * 3 coordinates + 6 ball features = 42)
        """
        # 1. Project input dimensions
        x = self.input_projection(x)  # Shape: (Batch, SeqLen, d_model)
        
        # 2. Add Positional Encoding
        x = self.pos_encoder(x)
        
        # 3. Apply Multi-Head Self-Attention layers
        features = self.transformer_encoder(x)  # Shape: (Batch, SeqLen, d_model)
        
        # 4. Pooling: Mean pooling over temporal dimension
        pooled = torch.mean(features, dim=1)  # Shape: (Batch, d_model)
        pooled = self.norm(pooled)
        
        # 5. Classification
        out = self.fc1(pooled)
        out = self.relu(out)
        out = self.dropout(out)
        logits = self.fc2(out)
        
        return logits
