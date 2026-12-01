# Uncertainty Quantification in Deep Learning

A model that says "I'm 99% sure" should be right 99% of the time. This project compares four ways to get **honest confidence** from neural networks on MNIST, and measures how well calibrated each one is.

![Reliability diagram comparing the four methods](images/calibration_comparison.png)

## Results

| Method | Test accuracy | Expected Calibration Error (lower is better) |
|---|---|---|
| Standard CNN (softmax confidence) | 98.95% | **0.0026** |
| Deep Ensembles (6 CNNs) | 98.8–99.0% per model | 0.0046 |
| MC Dropout | — | 0.0334 |
| Bayesian Neural Network | 89.17% | 0.2556 |

**What this shows:**
- On a clean, easy dataset like MNIST, a standard CNN is already well calibrated, and ensembles stay close to it.
- The **BNN is strongly underconfident:** in every confidence bin its accuracy is far above its reported confidence (the red line in the chart). It also trades away about 10 points of accuracy. Its value lies in out-of-distribution and high-stakes settings, which MNIST doesn't test.
- **Next step:** compare the methods on shifted or corrupted data (rotated digits, noise, or a different dataset). That is where calibration differences matter most.

## Methods

| File | What it implements |
|---|---|
| [scripts/base_model.py](scripts/base_model.py) | Baseline CNN, training and evaluation loops |
| [scripts/uq_MC_and_DE.py](scripts/uq_MC_and_DE.py) | **MC Dropout** (dropout kept on at test time, predictions averaged over many passes) and **Deep Ensembles** |
| [scripts/bnn.py](scripts/bnn.py) | **Bayesian Neural Network** with `BayesianLinear` layers (a Gaussian over each weight), trained with the ELBO loss |
| [scripts/ece.py](scripts/ece.py) | **Expected Calibration Error** |
| [scripts/visuals.py](scripts/visuals.py) | Reliability diagrams |
| [notebooks/calibration.ipynb](notebooks/calibration.ipynb) | The full experiment, with explanations of each method |

## Run it

```bash
git clone https://github.com/chapi1420/uncertainty_quantification1.git
cd uncertainty_quantification1
pip install -r requirements.txt
jupyter notebook notebooks/calibration.ipynb
```

A GPU is recommended: the experiment trains a baseline CNN, six ensemble members and a BNN.

## Tech

Python · PyTorch · torchvision · NumPy · Matplotlib

## Author

Nahom Temesgen Nadew · [GitHub](https://github.com/chapi1420) · [LinkedIn](https://www.linkedin.com/in/nahom-temesgen-nadew-8b504534b)
