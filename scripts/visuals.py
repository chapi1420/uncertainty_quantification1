import numpy as np
import matplotlib.pyplot as plt
class ploting:
    def __init__(self):
        pass
    # Function to visualize the prediction distribution for a single sample
    @staticmethod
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

    # Function to plot a reliability diagram
    @staticmethod
    def plot_reliability_diagram(confidences, accuracies, num_bins=15, model_name="Model"):
        fig = plt.figure(figsize=(8, 8))
        ax = fig.add_subplot(1, 1, 1)
        
        # Calculate bins for the diagram
        bin_boundaries = np.linspace(0, 1, num_bins + 1)
        bin_lowers = bin_boundaries[:-1]
        bin_uppers = bin_boundaries[1:]
        
        accuracies_in_bin = []
        confidences_in_bin = []
        
        for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
            in_bin = (confidences.cpu().numpy() > bin_lower) & (confidences.cpu().numpy() <= bin_upper)
            if np.sum(in_bin) > 0:
                accuracy = np.mean(accuracies.cpu().numpy()[in_bin])
                confidence = np.mean(confidences.cpu().numpy()[in_bin])
                accuracies_in_bin.append(accuracy)
                confidences_in_bin.append(confidence)
            else:
                accuracies_in_bin.append(0)
                confidences_in_bin.append(0)

        # Plot the diagram
        ax.plot([0, 1], [0, 1], linestyle='--', color='gray', label="Perfectly Calibrated")
        ax.bar(confidences_in_bin, accuracies_in_bin, width=(1/num_bins), edgecolor='black', alpha=0.7, label=model_name)
        ax.set_xlabel('Average Confidence in Bin')
        ax.set_ylabel('Accuracy in Bin')
        ax.set_title(f'Reliability Diagram for {model_name}')
        ax.legend()
        ax.set_aspect('equal', adjustable='box')
        plt.show()

    # Function to plot multiple reliability diagrams on a single chart
    @staticmethod
    def plot_all_reliability_diagrams(confidences_dict, accuracies_dict, num_bins=15):
        fig = plt.figure(figsize=(10, 10))
        ax = fig.add_subplot(1, 1, 1)
        
        # Plot the perfectly calibrated line
        ax.plot([0, 1], [0, 1], linestyle='--', color='gray', label="Perfectly Calibrated")
        
        # Define colors for each model
        colors = ['blue', 'green', 'orange', 'red']
        
        for (model_name, confidences), color in zip(confidences_dict.items(), colors):
            accuracies = accuracies_dict[model_name]
            bin_boundaries = np.linspace(0, 1, num_bins + 1)
            bin_lowers = bin_boundaries[:-1]
            
            accuracies_in_bin = []
            confidences_in_bin = []
            for bin_lower, bin_upper in zip(bin_lowers, bin_boundaries[1:]):
                in_bin = (confidences.cpu().numpy() > bin_lower) & (confidences.cpu().numpy() <= bin_upper)
                if np.sum(in_bin) > 0:
                    accuracies_in_bin.append(np.mean(accuracies.cpu().numpy()[in_bin]))
                    confidences_in_bin.append(np.mean(confidences.cpu().numpy()[in_bin]))
                else:
                    accuracies_in_bin.append(0)
                    confidences_in_bin.append(0)

            # Plot the model's calibration curve
            ax.plot(confidences_in_bin, accuracies_in_bin, marker='o', linestyle='-', color=color, label=model_name)

        ax.set_xlabel('Average Confidence in Bin')
        ax.set_ylabel('Accuracy in Bin')
        ax.set_title('Comparison of Model Calibration')
        ax.legend()
        ax.set_aspect('equal', adjustable='box')
        plt.grid(True)
        plt.show()
