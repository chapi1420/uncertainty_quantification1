# Prediction and Analysis Functions 

import torch
import torch.nn.functional as F
from scripts.uq_MC_and_DE import mc_dropout_predict, ensemble_predict

# Function for BNN prediction and uncertainty
def bnn_predict(model, data, n_samples=50):
    model.eval()
    predictions = []
    with torch.no_grad():
        for _ in range(n_samples):
            output = model(data)
            predictions.append(F.softmax(output, dim=1))
    predictions = torch.stack(predictions)
    mean_predictions = torch.mean(predictions, dim=0)
    variance_predictions = torch.var(predictions, dim=0)
    return mean_predictions, variance_predictions

# Expected Calibration Error (ECE) metric
def ece_score(confidences, accuracies, num_bins=15):
    bin_boundaries = torch.linspace(0, 1, num_bins + 1)
    ece = 0.0
    for i in range(num_bins):
        bin_lower, bin_upper = bin_boundaries[i], bin_boundaries[i+1]
        in_bin = (confidences > bin_lower) & (confidences <= bin_upper)
        if torch.sum(in_bin) > 0:
            bin_confidence = torch.mean(confidences[in_bin])
            bin_accuracy = torch.mean(accuracies[in_bin].float())
            ece += torch.abs(bin_confidence - bin_accuracy) * torch.sum(in_bin) / len(confidences)
    return ece.item()



def get_all_predictions(model, loader, device, method='standard', n_samples=50, ensemble_models=[None]):
    all_confidences, all_accuracies = [], []
    with torch.no_grad():
        for data, target in loader:
            data, target = data.to(device), target.to(device)
            if method == 'standard':
                model.eval()
                output = F.softmax(model(data), dim=1)
                confidences, preds = torch.max(output, 1)
                accuracies = (preds == target)
            elif method == 'mc_dropout':
                mean_output, _ = mc_dropout_predict(model, data, n_samples)
                confidences, preds = torch.max(mean_output, 1)
                accuracies = (preds == target)
            elif method == 'ensemble':
                if ensemble_models is None:
                    raise ValueError("ensemble_models must be provided for 'ensemble' method.")
                mean_output, _ = ensemble_predict(ensemble_models, data)
                confidences, preds = torch.max(mean_output, 1)
                accuracies = (preds == target)
            elif method == 'bnn':
                mean_output, _ = bnn_predict(model, data, n_samples)
                confidences, preds = torch.max(mean_output, 1)
                accuracies = (preds == target)
            all_confidences.append(confidences)
            all_accuracies.append(accuracies)
    return torch.cat(all_confidences), torch.cat(all_accuracies)


