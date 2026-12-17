# 🧮 Machine Learning & Deep Learning — From Scratch

A collection of my Machine Learning implementations and mathematical explorations, focused on understanding **how algorithms work internally**, from mathematical derivations to practical Machine Learning Engineering.

I explore concepts through handwritten problem-solving, Python implementations, numerical verification, experimentation, and comparisons with established libraries.

## 🎯 Objective

To develop strong mathematical, programming, and software engineering foundations for Machine Learning.

My learning approach:

1. Understand the mathematics and reasoning behind each concept.
2. Derive important equations and solve problems manually.
3. Implement algorithms and mathematical operations from scratch.
4. Verify implementations using numerical methods and established libraries.
5. Experiment, evaluate, test, and document results.

## 📚 Projects & Progress

Expand each category to explore implementations, concepts and documentation.

<details>
<summary><strong>📐 Mathematics Fundamentals</strong></summary>

<br>

| Topic | Status |
|---|---|
| Scalars, Vectors & Matrices | ✅ Completed |
| Matrix Multiplication & Transpose | ✅ Completed |
| Vector Norms & Dot Products | ✅ Completed |
| Eigenvalues & Eigenvectors | ✅ Implemented & Verified |
| Characteristic Polynomial | ✅ Explored |
| Principal Component Analysis (PCA) | ✅ Implemented & Verified |
| Derivatives & Partial Derivatives | ✅ Applied |
| Chain Rule | ✅ Applied |
| Numerical Gradient Checking | ✅ Applied to Linear Regression |

Includes handwritten solutions, mathematical derivations, Python implementations and NumPy verification.

📂 [Explore Mathematics Fundamentals](math-fundamentals/)

</details>

<details>
<summary><strong>🤖 Machine Learning Algorithms</strong></summary>

<br>

| Algorithm | From Scratch | Scikit-learn |
|---|---|---|
| Linear Regression | ✅ Completed | ✅ Completed |
| Logistic Regression | ✅ Completed | 🔜 Planned |
| PCA | ✅ Completed | ✅ Completed |
| Decision Trees | 🔜 Planned | 🔜 Planned |
| K-Nearest Neighbours | 🔜 Planned | 🔜 Planned |

### Concepts Implemented

- Gradient Descent and parameter optimisation
- Analytical and numerical gradients
- Learning-rate experiments and convergence analysis
- Normal equation and least-squares solutions
- Mean Squared Error (MSE)
- Sigmoid activation and Binary Cross-Entropy (BCE)
- Numerical stability and probability clipping
- Feature scaling and standardisation
- Training and inference separation
- Classification metrics and confusion matrices

📂 [Explore Machine Learning](machine-learning/)

📂 [Linear & Logistic Regression](machine-learning/linear-regression/Linear_regression/)

📂 [Principal Component Analysis](math-fundamentals/PCA/)

</details>

<details>
<summary><strong>📊 Data Exploration & Preprocessing</strong></summary>

<br>

| Topic | Status |
|---|---|
| Titanic Dataset — EDA Part 1 | ✅ Completed |
| Missing Values & Blank Strings | ✅ Completed |
| Duplicate Detection | ✅ Completed |
| Target Class Distribution | ✅ Completed |
| Descriptive Statistics | ✅ Completed |
| Outlier Detection using IQR | ✅ Completed |
| Stratified Train-Test Splitting | ✅ Implemented |
| Min-Max Scaling | ✅ Implemented |
| Standardisation | ✅ Implemented |
| Custom Preprocessor Class | ✅ Implemented |
| Data Leakage Prevention | ✅ Applied |

📂 [Explore Data Exploration](Data_Exploration/)

</details>

<details>
<summary><strong>🐍 Python & Object-Oriented Programming</strong></summary>

<br>

| Topic | Status |
|---|---|
| Custom Matrix Class | ✅ Implemented |
| Operator Overloading | ✅ Implemented |
| Matrix Shape Validation | ✅ Implemented |
| Batch Generators | ✅ Implemented |
| Lazy Evaluation & Memory Comparison | ✅ Explored |
| Function Decorators | ✅ Implemented |
| Execution Time Measurement | ✅ Implemented |
| Context Managers | ✅ Implemented |
| Random State Management | ✅ Implemented |
| Exception Handling | ✅ Applied |

📂 [Explore Python & OOP](OOP/)

📂 [Batch Generators](OOP/Batches_Generator/)

📂 [Decorators](OOP/Decorators/)

📂 [Context Managers](OOP/Context_Manager/)

</details>

<details>
<summary><strong>🧪 Software Engineering & Testing</strong></summary>

<br>

| Topic | Status |
|---|---|
| Data Loading | ✅ Implemented |
| Schema Validation | ✅ Implemented |
| Custom Exceptions | ✅ Implemented |
| Pytest Unit Testing | ✅ Implemented |
| Temporary File Testing | ✅ Implemented |
| Dependency Management | ✅ Applied |
| Virtual Environments | ✅ Applied |
| Git Branching & Pull Requests | ✅ Applied |
| Merge Conflict Resolution | ✅ Applied |
| Continuous Integration (CI) | ✅ Applied |
| Reproducibility & Clean-Clone Testing | ✅ Practised |

### Engineering Principles

- DRY — Don't Repeat Yourself
- Single Responsibility Principle
- Separation of Concerns
- Modular and reusable functions
- Input validation and error handling
- Reproducible experimentation

📂 [Explore Data Validation & Testing](OOP/data_Validation/)

</details>

<details>
<summary><strong>🧠 Deep Learning</strong></summary>

<br>

| Topic | Status |
|---|---|
| Softmax & Cross-Entropy | 🔜 Planned |
| Neural Networks from Scratch | 🔜 Planned |
| Backpropagation | 🔜 Planned |
| PyTorch Implementations | 🔜 Planned |
| Deep Learning Architectures | 🔜 Planned |

</details>

## 🏗️ System Architecture

```mermaid
flowchart TD

    subgraph MATH["Mathematics Fundamentals"]
        A["Vectors & Matrices"]
        B["Eigenvalues & Eigenvectors"]
        C["PCA"]
        D["Calculus & Chain Rule"]
        E["Gradient Checking"]

        A --> B
        B --> C
        D --> E
    end

    subgraph DATA["Data Engineering & Exploration"]
        F["CSV Dataset"]
        G["Data Loader"]
        H{"Schema Valid?"}
        I["DataValidationError"]
        J["Exploratory Data Analysis"]
        K["Train-Test Split"]
        L["Preprocessing & Scaling"]

        F --> G
        G --> H
        H -->|No| I
        H -->|Yes| J
        J --> K
        K --> L
    end

    subgraph ML["Machine Learning"]
        M["Linear Regression"]
        N["Logistic Regression"]
        O["Gradient Descent"]
        P["Model Evaluation"]
        Q["Scikit-learn Comparison"]

        O --> M
        O --> N
        M --> P
        N --> P
        M --> Q
    end

    subgraph PY["Python & Software Engineering"]
        R["Object-Oriented Programming"]
        S["Generators"]
        T["Decorators"]
        U["Context Managers"]
        V["Pytest & CI"]
    end

    E -.-> O
    L -.-> M
    L -.-> N
    V -.-> G
    V -.-> H
```

*Conceptual representation of the repository's components and their relationships. Individual projects are developed independently and may use different datasets.*

## 🚀 Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/UUbaidd/ml-foundations-from-sratch.git
cd ml-foundations-from-sratch
```

### 2. Create a Virtual Environment

```bash
python3 -m venv .venv
```

Activate on macOS/Linux:

```bash
source .venv/bin/activate
```

Activate on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Run Unit Tests

```bash
python -m pytest OOP/data_Validation/test_data_loader.py -v
```

### 5. Explore Individual Projects

Navigate to the relevant project folder for implementation details, mathematical explanations, experimental results and execution instructions.

## 🛠️ Technologies

| Category | Tools |
|---|---|
| Programming | Python |
| Numerical Computing | NumPy |
| Data Analysis | Pandas |
| Visualisation | Matplotlib |
| Machine Learning | Scikit-learn |
| Experimentation | Jupyter Notebook |
| Testing | Pytest |
| Version Control | Git & GitHub |

## 🎯 Current Focus

- Logistic Regression verification against Scikit-learn
- Numerical gradient checking
- Cross-validation and model selection
- Statistical foundations of Machine Learning
- Reproducible ML pipelines
- Experiment tracking and model deployment

---

This repository is an ongoing record of my journey towards becoming a Machine Learning Engineer, connecting mathematical understanding with practical implementation and software engineering.

**Learn the mathematics. Implement from scratch. Verify the results. Engineer reliable systems.**
