"""
PyTorch implementation of the Player Jersey Re-ID Embedding Network.
Extracts a visual feature descriptor (128-d) from player crops.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

class BasicConvBlock(nn.Module):
    """
    Standard Convolutional block with Batch Normalization and ReLU.
    """
    def __init__(self, in_channels, out_channels, stride=1):
        super(BasicConvBlock, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))

class PlayerReIDNet(nn.Module):
    """
    Lightweight feature extractor CNN optimized for high-speed tracking inference.
    Accepts player crops (e.g., 128x64x3) and outputs a normalized 128-d embedding.
    """
    def __init__(self, embedding_dim=128):
        super(PlayerReIDNet, self).__init__()
        
        # Conv Stage 1
        self.conv1 = BasicConvBlock(3, 32)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)  # Output: 64x32
        
        # Conv Stage 2
        self.conv2 = BasicConvBlock(32, 64)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)  # Output: 32x16
        
        # Conv Stage 3 (Residual Style Connection)
        self.conv3_1 = BasicConvBlock(64, 128)
        self.conv3_2 = nn.Conv2d(128, 128, kernel_size=3, padding=1, bias=False)
        self.bn3 = nn.BatchNorm2d(128)
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)  # Output: 16x8
        
        # Conv Stage 4
        self.conv4 = BasicConvBlock(128, 256)
        self.global_pool = nn.AdaptiveAvgPool2d(1)  # Output: 256x1x1
        
        # Embedding projection
        self.fc = nn.Linear(256, embedding_dim)

    def forward(self, x):
        """
        x: Batch of player crop images of shape (Batch, 3, 128, 64)
        """
        x = self.conv1(x)
        x = self.pool1(x)
        
        x = self.conv2(x)
        x = self.pool2(x)
        
        # Residual Conv Block
        res = F.interpolate(x, scale_factor=1.0) # mapping shortcut shape
        x = self.conv3_1(x)
        x = self.bn3(self.conv3_2(x))
        x = F.relu(x + F.pad(res, (0,0,0,0,32,32))) # Pad channels to match 128
        x = self.pool3(x)
        
        x = self.conv4(x)
        x = self.global_pool(x)
        x = x.view(x.size(0), -1)  # Flatten
        
        # Project to embedding space
        embedding = self.fc(x)
        
        # L2 Normalization (crucial for cosine distance checks)
        embedding = F.normalize(embedding, p=2, dim=1)
        return embedding
