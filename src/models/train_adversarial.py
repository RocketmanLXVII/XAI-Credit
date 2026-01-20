import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import numpy as np
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from src.utils.config import DATA_DIR, MODELS_DIR

# Simple Gradient Reversal Layer
class GradientReversal(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = alpha
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output.neg() * ctx.alpha, None

class FairNet(nn.Module):
    def __init__(self, input_dim):
        super(FairNet, self).__init__()
        self.feature_extractor = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU()
        )
        self.predictor = nn.Sequential(
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
            nn.Sigmoid()
        )
        self.adversary = nn.Sequential(
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
            nn.Sigmoid() # Binary sensitive attribute (e.g. Gender)
        )

    def forward(self, x, alpha=1.0):
        feat = self.feature_extractor(x)
        pred = self.predictor(feat)
        
        # Adversarial Branch
        feat_reversed = GradientReversal.apply(feat, alpha)
        adv_pred = self.adversary(feat_reversed)
        
        return pred, adv_pred, feat

def train_adversarial():
    # Load Data (Sample logic)
    # real impl would load parquet
    print("Training Adversarial Representation...")
    # Mock data load for script validation
    input_dim = 20
    model = FairNet(input_dim)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.BCELoss()
    
    # Training Loop Skeleton
    # for epoch in range(10):
    #     pred, adv, _ = model(x, alpha=0.1)
    #     loss = criterion(pred, y) + criterion(adv, sensitive)
    #     loss.backward()
    #     optimizer.step()
        
    # Save Embedding Extractor
    # torch.save(model.feature_extractor.state_dict(), MODELS_DIR / "fair_embedding.pth")
    print("Adversarial Training Complete (Skeleton).")

if __name__ == "__main__":
    train_adversarial()
