import numpy as np
import matplotlib.pyplot as plt
# Function to visualize the prediction distribution for a single sample
def plot_prediction_distribution(model_name, mean_preds, variance_preds, true_label):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle(f'Prediction Distribution for {model_name} on a Sample', fontsize=16)

    # Plot mean predictions
    ax1.bar(range(10), mean_preds.cpu().numpy().flatten())
    ax1.set_xticks(range(10))
    ax1.set_xlabel('Class')
    ax1.set_ylabel('Mean Probability')
    ax1.set_title('Mean Predictions')
    ax1.set_ylim(0, 1.1)

    # Plot prediction variance as a measure of uncertainty
    ax2.bar(range(10), variance_preds.cpu().numpy().flatten())
    ax2.set_xticks(range(10))
    ax2.set_xlabel('Class')
    ax2.set_ylabel('Variance')
    ax2.set_title('Prediction Variance')

    plt.tight_layout()
    plt.show()

