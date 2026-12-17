# 📈 Machine Learning Algorithms — From Scratch

Implementing machine learning algorithms using Python and NumPy to understand their mathematical foundations, optimisation techniques, and internal mechanisms, followed by comparisons with Scikit-learn.

## 📊 Implementation Progress

| Algorithm | From Scratch | Scikit-learn |
|---|---|---|
| Linear Regression | ✅ Completed | ✅ Completed |
| Logistic Regression | ✅ Completed | 🔜 Planned |

---

## 1. Linear Regression

A supervised learning algorithm used to predict continuous numerical values by modelling relationships between input features and a target variable.

### From Scratch

📄 [scratch-linear-regression.py](scratch-linear-regression.py)

- Weight and bias initialisation
- Matrix-based predictions
- Mean Squared Error (MSE)
- Analytical gradient calculation
- Gradient descent optimisation
- Numerical gradient checking
- Learning-rate experiments
- Feature scaling
- Loss history visualisation
- Normal equation comparison

### Scikit-learn

📄 [scikit-learn-LR.py](scikit-learn-LR.py)

- Model fitting using LinearRegression
- Extracting learned coefficients and intercept
- Generating predictions
- Evaluating Mean Squared Error
- Comparing gradient descent with least-squares solutions

---

## 2. Logistic Regression

A supervised learning algorithm used for binary classification by estimating the probability of an observation belonging to a particular class.

### From Scratch

📄 [logistic_regression.py](logistic_regression.py)

- Parameter initialisation
- Sigmoid activation function
- Numerically stable sigmoid implementation
- Boolean masking and vectorisation
- Binary Cross-Entropy (BCE)
- Probability clipping
- Analytical gradients
- Gradient descent optimisation
- Configurable classification threshold
- Reusable prediction and probability functions

### Data Preprocessing

- Synthetic dataset generation
- Stratified 80/20 train-test split
- Feature standardisation
- Custom Preprocessor class
- Zero-variance feature handling
- Data leakage prevention

### Learning Rate Comparison

Experiments conducted using 1,000 epochs with identical initial parameters.

| Learning Rate | Initial BCE | Last Recorded BCE |
|---|---:|---:|
| 0.1 | 0.693147 | 0.381050 |
| 0.01 | 0.693147 | 0.417059 |
| 0.001 | 0.693147 | 0.602558 |

### Model Evaluation

Dataset: 200 synthetic observations with two input features.

- Training samples: 160
- Testing samples: 40
- Learning rate: 0.1
- Epochs: 1,000
- Classification threshold: 0.5

| Metric | Result |
|---|---:|
| Accuracy | 85% |
| Precision | 85% |
| Recall | 85% |
| F1-Score | 85% |

### Confusion Matrix

| Actual / Predicted | Class 0 | Class 1 |
|---|---:|---:|
| Class 0 | 17 | 3 |
| Class 1 | 3 | 17 |

These results represent a single synthetic dataset split and are intended for educational experimentation.

---

## 🧠 Key Learnings

- Translating mathematical equations into vectorised NumPy implementations.
- Understanding gradient descent and convergence behaviour.
- Verifying analytical gradients numerically.
- Understanding the influence of feature scaling.
- Preventing numerical overflow and invalid logarithmic calculations.
- Separating model training from inference.
- Understanding classification evaluation metrics.
- Applying reusable software engineering principles.

## 🚀 How to Run

Install the project dependencies from the repository root.

```bash
python -m pip install -r requirements.txt
```

Navigate to this folder and run the individual implementations.

```bash
python scratch-linear-regression.py
python scikit-learn-LR.py
python logistic_regression.py
```

## 🔜 Next Steps

- Numerical gradient verification for Logistic Regression
- Scikit-learn Logistic Regression implementation
- Probability comparison between implementations
- Cross-validation
- Model selection and evaluation

## 🛠️ Technologies

- Python
- NumPy
- Matplotlib
- Scikit-learn

---

Part of my [Machine Learning Foundations — From Scratch](https://github.com/UUbaidd/ml-foundations-from-sratch) repository.