import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.distributions.normal import Normal
import numpy as np

# A custom Bayesian Linear layer
class BayesianLinear(nn.Module):
    def __init__(self, in_features, out_features):
        super(BayesianLinear, self).__init__()
        self.in_features = in_features
        self.out_features = out_features

        # Define weight and bias as distributions (smaller init variance)
        self.w_mu = nn.Parameter(torch.Tensor(out_features, in_features).normal_(0, 0.05))
        self.w_log_sigma = nn.Parameter(torch.full((out_features, in_features), -3.0))  
        self.b_mu = nn.Parameter(torch.Tensor(out_features).normal_(0, 0.05))
        self.b_log_sigma = nn.Parameter(torch.full((out_features,), -3.0))

        # Define the prior distribution for weights and biases
        self.w_prior = Normal(0, 1)
        self.b_prior = Normal(0, 1)
        
        # Track KL divergence
        self.kl_divergence = 0

    def forward(self, input):
        w_sigma = torch.exp(self.w_log_sigma)
        b_sigma = torch.exp(self.b_log_sigma)

        weight = self.w_mu + w_sigma * torch.randn_like(self.w_mu)
        bias = self.b_mu + b_sigma * torch.randn_like(self.b_mu)

        # Calculate KL divergence
        kl_w = torch.sum(torch.log(self.w_prior.stddev / w_sigma) - 0.5 +
                         (w_sigma**2 + self.w_mu**2) / (2 * self.w_prior.stddev**2))
        kl_b = torch.sum(torch.log(self.b_prior.stddev / b_sigma) - 0.5 +
                         (b_sigma**2 + self.b_mu**2) / (2 * self.b_prior.stddev**2))
        self.kl_divergence = kl_w + kl_b

        return F.linear(input, weight, bias)

# The BNN model
class BNN(nn.Module):
    def __init__(self):
        super(BNN, self).__init__()
        # Larger hidden layers
        self.fc1 = BayesianLinear(28*28, 512)
        self.fc2 = BayesianLinear(512, 256)
        self.fc3 = BayesianLinear(256, 10)

    def forward(self, x):
        x = x.view(-1, 28*28)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x
    
    def kl_divergence(self):
        return self.fc1.kl_divergence + self.fc2.kl_divergence + self.fc3.kl_divergence

# BNN Training
def train_bnn(model, train_loader, optimizer, device, num_epochs=30):
    num_batches = len(train_loader)
    kl_weight = 0.1 / num_batches  
    print("Starting BNN training...")
    for epoch in range(num_epochs):
        model.train()
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            reconstruction_loss = F.cross_entropy(outputs, labels)
            elbo_loss = reconstruction_loss + kl_weight * model.kl_divergence()
            elbo_loss.backward()
            optimizer.step()
        print(f"Epoch {epoch+1}/{num_epochs}, ELBO Loss: {elbo_loss.item():.4f}")

# BNN Inference
def bnn_predict(model, test_loader, device, num_samples=50):
    model.eval()
    all_preds = []
    with torch.no_grad():
        for _ in range(num_samples):
            preds = []
            for images, labels in test_loader:
                images = images.to(device)
                outputs = model(images)
                preds.append(F.softmax(outputs, dim=1).cpu().numpy())
            all_preds.append(np.concatenate(preds, axis=0))
    
    all_preds = np.array(all_preds)
    mean_preds = np.mean(all_preds, axis=0)
    conf = np.max(mean_preds, axis=1)
    
    test_labels = np.concatenate([labels.numpy() for _, labels in test_loader])
    acc = np.mean(np.argmax(mean_preds, axis=1) == test_labels)

    return conf, acc


