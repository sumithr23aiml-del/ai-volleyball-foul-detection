"""
PyTorch implementation of the Spatio-Temporal Graph Convolutional Network (ST-GCN)
for volleyball player pose sequence classification.
"""
import torch
import torch.nn as nn
import numpy as np

class SpatialGraphConv(nn.Module):
    """
    Spatial Graph Convolution layer implementing:
    Y = sum_k ( D_k^-1/2 * A_k * D_k^-1/2 * X * W_k )
    """
    def __init__(self, in_channels, out_channels, num_partitions=3):
        super(SpatialGraphConv, self).__init__()
        self.num_partitions = num_partitions
        self.conv = nn.Conv2d(
            in_channels,
            out_channels * num_partitions,
            kernel_size=1,
            bias=True
        )

    def forward(self, x, A):
        """
        x: Input tensor of shape (N, C, T, V)
           N: Batch size, C: channels, T: sequence length, V: vertices/joints
        A: Adjacency partitions of shape (num_partitions, V, V)
        """
        N, C, T, V = x.size()
        
        # Apply 1x1 convolution to expand channel size
        x_conv = self.conv(x)  # Shape: (N, out_channels * num_partitions, T, V)
        x_split = torch.split(x_conv, x_conv.size(1) // self.num_partitions, dim=1)
        # x_split is a list of num_partitions tensors, each of shape (N, out_channels, T, V)
        
        # Perform Einstein summation matching graph adjacency mappings
        out = 0
        for k in range(self.num_partitions):
            # A[k] shape: (V, V)
            # x_split[k] shape: (N, out_channels, T, V)
            # Sum multiplication over vertices: N, C, T, v * v, w -> N, C, T, w
            out += torch.einsum('nctv,vw->nctw', x_split[k], A[k])
            
        return out

class STGCNBlock(nn.Module):
    """
    Spatio-Temporal Graph Convolutional Block.
    Contains a Spatial Graph Convolution followed by a Temporal 1D/2D Convolution.
    """
    def __init__(self, in_channels, out_channels, stride=1, dropout=0.5):
        super(STGCNBlock, self).__init__()
        # Spatial Graph Conv
        self.sgcn = SpatialGraphConv(in_channels, out_channels)
        
        # Batch Norms
        self.bn_s = nn.BatchNorm2d(out_channels)
        
        # Temporal Conv: Kernel of size 9 over temporal dimension
        self.tcn = nn.Sequential(
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(
                out_channels,
                out_channels,
                kernel_size=(9, 1),
                stride=(stride, 1),
                padding=(4, 0),
                bias=True
            ),
            nn.BatchNorm2d(out_channels),
            nn.Dropout2d(dropout, inplace=True)
        )
        
        # Residual shortcut mapping
        if in_channels == out_channels and stride == 1:
            self.residual = nn.Identity()
        else:
            self.residual = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=(stride, 1), bias=True),
                nn.BatchNorm2d(out_channels)
            )
            
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x, A):
        res = self.residual(x)
        x = self.sgcn(x, A)
        x = self.bn_s(x)
        x = self.tcn(x) + res
        return self.relu(x)

class STGCN(nn.Module):
    """
    ST-GCN Classifier Network.
    Accepts human skeletons trajectories and returns foul class probabilities.
    """
    def __init__(self, in_channels=3, num_classes=6, num_joints=12):
        super(STGCN, self).__init__()
        self.num_joints = num_joints
        
        # Adjacency matrix initialization (12 joints graph configuration)
        self.register_buffer('A', self._build_adjacency_matrix())
        
        # Base input projection
        self.data_bn = nn.BatchNorm1d(in_channels * num_joints)
        
        # GCN Blocks
        self.block1 = STGCNBlock(in_channels, 64)
        self.block2 = STGCNBlock(64, 128, stride=2)
        self.block3 = STGCNBlock(128, 256, stride=2)
        
        # Classification Head
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(256, num_classes)

    def _build_adjacency_matrix(self):
        """
        Builds spatial adjacency partitions for a 12-joint skeletal graph:
        0: L_Shoulder, 1: R_Shoulder, 2: L_Elbow, 3: R_Elbow, 4: L_Wrist, 5: R_Wrist,
        6: L_Hip, 7: R_Hip, 8: L_Knee, 9: R_Knee, 10: L_Ankle, 11: R_Ankle
        """
        V = self.num_joints
        # Standard connections
        edges = [
            (0, 1), (0, 2), (2, 4), (1, 3), (3, 5),
            (0, 6), (1, 7), (6, 7), (6, 8), (8, 10), (7, 9), (9, 11)
        ]
        
        # Create self connections, centripetal and centrifugal matrices
        A_self = np.eye(V)
        A_in = np.zeros((V, V))
        A_out = np.zeros((V, V))
        
        # Center of gravity/hips is defined as joint 6 and 7
        # Define joints moving inward (centripetal) or outward (centrifugal)
        for (u, v) in edges:
            A_in[u, v] = 1
            A_out[v, u] = 1

        # Combine into 3 partitions: [Self, Centripetal, Centrifugal]
        A = np.stack([A_self, A_in, A_out], axis=0)
        
        # Normalize Adjacency
        for i in range(3):
            row_sum = A[i].sum(axis=1)
            # Avoid division by zero
            row_sum_inv = np.power(row_sum, -0.5, where=row_sum>0)
            row_sum_inv[row_sum==0] = 0
            D_inv = np.diag(row_sum_inv)
            A[i] = D_inv.dot(A[i]).dot(D_inv)
            
        return torch.tensor(A, dtype=torch.float32)

    def forward(self, x):
        """
        x shape: (N, C, T, V)
           N: batch size, C: channels (x, y, visibility), T: timesteps, V: vertices
        """
        N, C, T, V = x.size()
        
        # Flatten for input normalization
        x_norm = x.permute(0, 1, 3, 2).reshape(N, C * V, T)
        x_norm = self.data_bn(x_norm)
        x_norm = x_norm.view(N, C, V, T).permute(0, 1, 3, 2)  # Shape: (N, C, T, V)
        
        # Forward GCN layers
        out = self.block1(x_norm, self.A)
        out = self.block2(out, self.A)
        out = self.block3(out, self.A)  # Shape: (N, 256, T_reduced, V)
        
        # Feature pooling
        out = self.avg_pool(out)  # Shape: (N, 256, 1, 1)
        out = out.view(N, -1)
        
        # Fully connected projection
        logits = self.fc(out)
        return logits
