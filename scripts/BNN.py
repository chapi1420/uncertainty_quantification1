#  Bayesian Neural Network (BNN) ---
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from torch.distributions.normal import Normal

# Define a custom Bayesian Linear Layer
class BayesianLinear(nn.Module):
    def __init__(self, in_features, out_features):
        super(BayesianLinear, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight_mu = nn.Parameter(torch.Tensor(out_features, in_features).normal_(0, 0.1))
        self.weight_log_var = nn.Parameter(torch.Tensor(out_features, in_features).normal_(0, 0.1))
        self.bias_mu = nn.Parameter(torch.Tensor(out_features).normal_(0, 0.1))
        self.bias_log_var = nn.Parameter(torch.Tensor(out_features).normal_(0, 0.1))
        self.prior_distribution = Normal(0, 1)

    def forward(self, x):
        weight_sigma = torch.exp(0.5 * self.weight_log_var)
        bias_sigma = torch.exp(0.5 * self.bias_log_var)
        weight_epsilon = torch.randn_like(self.weight_mu)
        bias_epsilon = torch.randn_like(self.bias_mu)
        weight = self.weight_mu + weight_sigma * weight_epsilon
        bias = self.bias_mu + bias_sigma * bias_epsilon
        return F.linear(x, weight, bias)

    def kl_loss(self):
        kl_weight = self._kl_divergence(self.weight_mu, self.weight_log_var)
        kl_bias = self._kl_divergence(self.bias_mu, self.bias_log_var)
        return kl_weight + kl_bias

    def _kl_divergence(self, mu, log_var):
        kl_div = 0.5 * torch.sum(1 + log_var - mu.pow(2) - log_var.exp())
        return -kl_div

# Define the BNN model using the custom Bayesian layers
class BNN(nn.Module):
    def __init__(self):
        super(BNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 10, kernel_size=5)
        self.conv2 = nn.Conv2d(10, 20, kernel_size=5)
        self.conv2_drop = nn.Dropout2d()
        self.fc1 = BayesianLinear(320, 50)
        self.fc2 = BayesianLinear(50, 10)

    def forward(self, x):
        x = F.relu(F.max_pool2d(self.conv1(x), 2))
        x = F.relu(F.max_pool2d(self.conv2_drop(self.conv2(x)), 2))
        x = x.view(-1, 320)
        x = F.relu(self.fc1(x))
        x = F.dropout(x, training=self.training)
        x = self.fc2(x)
        return F.log_softmax(x, dim=1)
    
    def kl_loss(self):
        return self.fc1.kl_loss() + self.fc2.kl_loss()

# BNN training function (ELBO minimization)
def train_bnn(model, train_loader, optimizer, device, num_epochs=10):
    model.train()
    for epoch in range(num_epochs):
        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            output = model(data)
            nll_loss = F.nll_loss(output, target, reduction='sum')
            kl_loss = model.kl_loss()
            elbo_loss = nll_loss + kl_loss
            elbo_loss.backward()
            optimizer.step()
            if batch_idx % 100 == 0:
                print(f'Epoch: {epoch+1} [{batch_idx*len(data)}/{len(train_loader.dataset)}] ELBO Loss: {elbo_loss.item():.6f}')
