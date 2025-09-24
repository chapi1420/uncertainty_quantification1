#Monte Carlo Dropout (MCD) and Deep Ensembles ---
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
# Function to get predictions with Monte Carlo Dropout
def mc_dropout_predict(model, data, n_samples=50):
    model.train() # Enable dropout during inference
    predictions = []
    with torch.no_grad():
        for _ in range(n_samples):
            output = model(data)
            predictions.append(F.softmax(output, dim=1))
    predictions = torch.stack(predictions)
    mean_predictions = torch.mean(predictions, dim=0)
    variance_predictions = torch.var(predictions, dim=0)
    return mean_predictions, variance_predictions


# Function to get predictions from deep ensembles
def ensemble_predict(ensemble_models, data):
    predictions = []
    with torch.no_grad():
        for model in ensemble_models:
            # The model is the CNN object itself, not model.model
            model.eval()  
            output = model(data)
            predictions.append(F.softmax(output, dim=1))
            
    # Stack all predictions and take the mean
    predictions = torch.stack(predictions)
    mean_output = torch.mean(predictions, dim=0)
    
    # Calculate variance for uncertainty
    variance = torch.var(predictions, dim=0)

    return mean_output, variance