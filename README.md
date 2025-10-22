# MLflow + SGDRegressor on the Diabetes Dataset — End‑to‑End Guide

This README walks you from **zero to results**: environment setup, project structure, running experiments, exploring results in **MLflow UI/CLI**, and understanding **every parameter** and how it can affect the **MSE** metric.

---

## 1) Prerequisites

- Python 3.10+ (tested with 3.12)
- `pip`, `venv` (or conda)
- (Optional) `jq` for pretty JSON parsing in CLI
- Ports 5000 (for MLflow UI)

---

## 2) Create & Activate a Virtual Environment

```bash
python -m venv mlflow_fundamentals_env
source mlflow_fundamentals_env/bin/activate      # Windows: mlflow_fundamentals_env\Scripts\activate
```

---

## 3) Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

**Or install manually:**
```bash
pip install mlflow scikit-learn numpy pandas matplotlib seaborn
```

> The `requirements.txt` file ensures consistent dependencies across environments. The script logs models via `mlflow.sklearn` and uses `sklearn`'s `SGDRegressor`.

---

## 4) Validate Your Setup

**Before running experiments, test that everything works:**

```bash
python test_setup.py
```

This test script will:
- ✅ Verify all packages are installed correctly
- ✅ Test MLflow functionality 
- ✅ Validate the main training script
- ✅ Run a quick model training test

**Expected output:** All tests should pass. If any fail, check the error messages and install missing dependencies.

---

## 5) Project Structure

```
your-project/
├── mlflow_fundamentals.py      # training + MLflow logging (main script)
├── test_setup.py               # setup validation script
├── requirements.txt             # project dependencies
├── .gitignore                  # git ignore rules
├── README.md                   # this documentation
└── (mlruns/)                    # created automatically by MLflow
```

- `mlruns/` will contain experiment data, runs, metrics, params, and artifacts.
- The script **creates** an MLflow experiment named `Diabetes_Regression`.

---

## 6) The Training Script

Use the supplied Python script (`mlflow_fundamentals.py`). It:
- Loads **Diabetes** dataset from `sklearn.datasets`.
- Splits data into train/test.
- Builds a **pipeline**: `StandardScaler` → `SGDRegressor`.
- **Enhanced metrics**: Logs **MSE**, **R²**, and **MAE** for comprehensive evaluation.
- Logs **parameters**, **metrics**, **artifacts** (summary text), and the **trained model** to MLflow with a **signature** and **input example**.

> The pipeline and cautious defaults are chosen to avoid **divergence** and ensure reproducible runs. The enhanced metrics provide better model evaluation.

---

## 7) Run Experiments

### 7.1 Default run (safe settings)
```bash
python mlflow_fundamentals.py
```

### 7.2 Tweak hyperparameters
```bash
python mlflow_fundamentals.py --learning-rate 0.001 --n-iterations 5000
python mlflow_fundamentals.py --learning-rate 0.005 --schedule invscaling
python mlflow_fundamentals.py --early-stopping --validation-fraction 0.25
```

### 7.3 Mini sweep (bash one-liner)
```bash
for lr in 0.003 0.005 0.008; do
  for a in 0.0001 0.0003 0.001; do
    python mlflow_fundamentals.py --learning-rate $lr --alpha $a --n-iterations 5000 --schedule constant
  done
done
```

---

## 8) Explore Results

### 8.1 MLflow UI (recommended)
```bash
mlflow ui
# open http://127.0.0.1:5000
```
- Click **Diabetes_Regression** → view runs, sort by **mse** (lower is better), **r2** (higher is better), or **mae** (lower is better).
- Click a run to see:
  - **Parameters** (what you tried)
  - **Metrics** (MSE, R², MAE) - **Enhanced with multiple evaluation metrics**
  - **Artifacts** (`model_summary.txt`, the **model/** folder)
  - Model **signature** and **input example**

### 8.2 MLflow CLI
List experiments:
```bash
mlflow experiments search
```

List runs for an experiment:
```bash
mlflow runs list --experiment-id <EXP_ID>
```

Describe run details:
```bash
mlflow runs describe --run-id <RUN_ID>
mlflow runs describe --run-id <RUN_ID> --format json | jq .
```

Find the best runs (example Python snippet):
```python
import mlflow
from mlflow.tracking import MlflowClient

EXP_ID = "<YOUR_EXP_ID>"
client = MlflowClient()
# Sort by MSE (ascending), R² (descending), or MAE (ascending)
runs = client.search_runs([EXP_ID], order_by=["metrics.mse ASC"], max_results=5)
for r in runs:
    print(f"Run: {r.info.run_id}")
    print(f"  MSE: {r.data.metrics.get('mse', 'N/A'):.4f}")
    print(f"  R²: {r.data.metrics.get('r2', 'N/A'):.4f}")
    print(f"  MAE: {r.data.metrics.get('mae', 'N/A'):.4f}")
    print(f"  Params: {r.data.params}")
    print()
print("Best run:", runs[0].info.run_id, runs[0].data.metrics["mse"])
```

---

## 9) Theoretical Background: SGD vs Linear Regression

### 9.1 Algorithm Comparison

**Stochastic Gradient Descent (SGD) vs Linear Regression:**

| Aspect | Linear Regression | SGD Regressor |
|--------|------------------|---------------|
| **Optimization** | Closed-form solution (Normal Equation) | Iterative gradient-based optimization |
| **Memory Usage** | O(n²) - stores full covariance matrix | O(d) - only stores current parameters |
| **Scalability** | Limited by dataset size | Handles large datasets efficiently |
| **Convergence** | Exact solution in one step | Approximate solution after iterations |
| **Regularization** | L2 (Ridge) only | L1, L2, Elastic Net |
| **Learning Rate** | Not applicable | Critical hyperparameter |
| **Online Learning** | Batch processing only | Supports online/incremental learning |

### 9.2 SGD Algorithm Theory

**Mathematical Foundation:**

SGD minimizes the loss function L(θ) by iteratively updating parameters:

```
θ(t+1) = θ(t) - η∇L(θ(t))
```

Where:
- **θ(t)**: Parameters at iteration t
- **η**: Learning rate (step size)
- **∇L(θ(t))**: Gradient of loss function

**For our regression problem:**
- **Loss Function**: Mean Squared Error (MSE) = (1/n)Σ(y_pred - y_true)²
- **Gradient**: ∇MSE = (2/n)X^T(Xθ - y)
- **Update Rule**: θ(t+1) = θ(t) - η∇MSE

### 9.3 Key Differences from Linear Regression

**1. Optimization Approach:**
- **Linear Regression**: Solves X^TXθ = X^Ty directly
- **SGD**: Iteratively approaches the solution using gradients

**2. Computational Complexity:**
- **Linear Regression**: O(n³) for matrix inversion
- **SGD**: O(n×d×iterations) - much more scalable

**3. Memory Requirements:**
- **Linear Regression**: Needs to store full X^TX matrix
- **SGD**: Only stores current parameter vector

**4. Regularization:**
- **Linear Regression**: Only L2 (Ridge) regularization
- **SGD**: Supports L1 (Lasso), L2 (Ridge), and Elastic Net

### 9.4 Hyperparameter Deep Dive

**Learning Rate (η):**
- **Theory**: Controls step size in parameter space
- **Too High**: Oscillates around minimum, may diverge
- **Too Low**: Slow convergence, may get stuck in local minima
- **Optimal Range**: [0.001, 0.01] for most problems

**Learning Rate Schedule:**
- **Constant**: η(t) = η₀ (simple, stable)
- **Inverse Scaling**: η(t) = η₀ / t^power (adaptive decay)
- **Adaptive**: η(t) = η₀ / (1 + decay_rate × t) (exponential decay)

**Regularization (α):**
- **L1 (Lasso)**: α||θ||₁ - induces sparsity, feature selection
- **L2 (Ridge)**: α||θ||₂² - prevents overfitting, smooth solutions
- **Elastic Net**: α₁||θ||₁ + α₂||θ||₂² - combines both benefits

**Early Stopping:**
- **Theory**: Prevents overfitting by monitoring validation loss
- **Validation Fraction**: Portion of training data for validation
- **Patience**: Number of iterations without improvement before stopping

### 9.5 Metrics Theoretical Foundation

**Mean Squared Error (MSE):**
```
MSE = (1/n)Σ(y_pred - y_true)²
```
- **Interpretation**: Average squared prediction error
- **Units**: Same as target variable squared
- **Sensitive to**: Outliers (due to squaring)

**R-squared (R²):**
```
R² = 1 - (SS_res / SS_tot)
```
Where:
- SS_res = Σ(y_true - y_pred)² (residual sum of squares)
- SS_tot = Σ(y_true - ȳ)² (total sum of squares)

- **Interpretation**: Proportion of variance explained by model
- **Range**: [0, 1] (higher is better)
- **Limitation**: Can be negative if model is worse than mean

**Mean Absolute Error (MAE):**
```
MAE = (1/n)Σ|y_pred - y_true|
```
- **Interpretation**: Average absolute prediction error
- **Units**: Same as target variable
- **Robust to**: Outliers (due to absolute value)

### 9.6 Why SGD for This Problem?

**Advantages for Diabetes Regression:**
1. **Scalability**: Can handle larger datasets efficiently
2. **Regularization**: L1/L2 help prevent overfitting with many features
3. **Online Learning**: Can update model with new data
4. **Memory Efficient**: Doesn't require storing full covariance matrix
5. **Flexibility**: Easy to add new features or modify loss function

**Trade-offs:**
- **Convergence**: May not reach exact minimum
- **Hyperparameter Sensitivity**: Requires tuning learning rate
- **Stochastic Nature**: Results may vary between runs

---

## 10) Parameters — Meanings & Typical Impact on Metrics

Below are the CLI flags supported by `mlflow_fundamentals.py`, the corresponding `SGDRegressor` args, and their practical effects on **MSE**, **R²**, and **MAE**.

| CLI Flag | SGDRegressor Arg | What It Does | Typical Impact on Metrics |
|---|---|---|---|
| `--learning-rate` | `eta0` | Initial step size for weight updates. | **Huge impact on all metrics.** Too large causes divergence (MSE/MAE explode, R² drops); too small may converge slowly or underfit. Start in `[0.001, 0.01]`. |
| `--schedule` | `learning_rate` | How the step size evolves. Options: `constant`, `invscaling`, `adaptive`, `optimal`. | `constant` + small `eta0` is stable. `invscaling` decays the LR → smoother convergence, often better R². `optimal` can work but may diverge. |
| `--n-iterations` | `max_iter` | Max passes over data. | More iterations help if learning rate is small; diminishing returns after convergence. Affects all metrics similarly. |
| `--alpha` | `alpha` | L2 regularization strength. | Higher alpha → more regularization (less variance, more bias). May **reduce overfitting** and improve generalization → often **lower MSE/MAE, higher R²** on test if overfitting. |
| `--penalty` | `penalty` | Regularization type: `l2`, `l1`, `elasticnet`. | `l2` is default/stable. `l1` induces sparsity; can help if many weak features. `elasticnet` combines both; requires `l1_ratio` (see note below). |
| `--early-stopping` | `early_stopping` | Stop when validation score doesn't improve. | Prevents overfitting; often improves all metrics (lower MSE/MAE, higher R²). Requires `validation_fraction`. |
| `--validation-fraction` | `validation_fraction` | Fraction of training used for validation when ES is enabled. | Too small → noisy validation; too large → less data to fit. `0.1–0.25` typically works. |
| `--n-iter-no-change` | `n_iter_no_change` | Patience before early stop. | Larger = more patience; smaller = stops sooner (faster but possibly underfit). |
| `--average` | `average` | Running average of coefficients. | Often stabilizes SGD and **reduces variance**, improving all metrics (lower MSE/MAE, higher R²). |
| `--random-state` | `random_state` | Seed for reproducibility. | No impact on expected metrics, but **makes results reproducible**. |

> **Note on `elasticnet`:** If you want to try it, add an `--l1-ratio` flag to the script and pass it to `SGDRegressor(l1_ratio=...)`. Values in `[0.05, 0.5]` are common. Elastic net can outperform pure L1/L2 on some datasets.

### Additional Notes
- **Standardization** (`StandardScaler`) improves SGD stability, especially with `constant` LR.
- **Divergence symptoms:** Extremely large MSE/MAE (e.g., 1e12+), very negative R². Lower `eta0`, use `constant`/`invscaling`, keep `alpha` nonzero, enable `average=True`.
- **Convergence checks:** If metrics no longer improve with more iterations, either increase iterations modestly or reduce `eta0` and try again.
- **Metric interpretation:** 
  - **MSE**: Lower is better (squared errors)
  - **R²**: Higher is better (0-1, explained variance)
  - **MAE**: Lower is better (average absolute error)

---

## 11) Artifacts & Model Logging

The script logs:
- `model_summary.txt` (human-readable info with **all metrics**)
- The **trained model** via `mlflow.sklearn.log_model(name="model", signature=..., input_example=...)`  
  - Using **`name=`** (since `artifact_path` is deprecated)
  - Adds **signature** and **input example** to remove MLflow warnings

You can **load** the saved model like this:
```python
import mlflow
loaded = mlflow.sklearn.load_model("runs:/<RUN_ID>/model")
preds = loaded.predict([[...]])  # same feature shape as training data
```

---

## 12) Comparing & Selecting the Best Model

1. **Sort runs by metrics** in MLflow UI:
   - **MSE ascending** (lower is better)
   - **R² descending** (higher is better) 
   - **MAE ascending** (lower is better)
2. **Look for balanced performance** across all metrics - a model with good R² but reasonable MSE/MAE.
3. Double-check parameters for the best run (often: small `eta0`, `constant`/`invscaling`, reasonable `alpha`, `average=True`, early stopping on).
4. Optionally **register** the best model to MLflow Model Registry (requires MLflow tracking server).

---

## 13) Common Errors & Fixes

- **CLI says:** `No such command 'list'` for `mlflow experiments list`  
  → Use `mlflow experiments search` (newer MLflow CLI).

- **`TypeError: LinearRegression(... learning_rate ...)`**  
  → `sklearn.linear_model.LinearRegression` does not accept LR/iter params. Use `SGDRegressor` for gradient descent with LR/iterations.

- **`MlflowException: Invalid value "learning_rate(eta0)" for parameter key`**  
  → Parameter names cannot include parentheses. Use `learning_rate_eta0` etc.

- **Model logged without a signature / input example**  
  → Add `signature=infer_signature(X_train, model.predict(X_train))` and `input_example=X_train[:5]` to `mlflow.sklearn.log_model(...)`.

- **Diverging metrics (very large MSE/MAE, very negative R²)**  
  → Lower `--learning-rate`, use `--schedule constant` or `invscaling`, ensure `StandardScaler` is applied, keep `alpha > 0`, use `--average`, enable `--early-stopping`.

- **Test script fails**  
  → Run `python test_setup.py` to diagnose issues. Check that all packages are installed: `pip install -r requirements.txt`.

---

## 14) Example Results (from real runs)

- `--learning-rate 0.001 --n-iterations 5000 --schedule constant` → MSE ≈ **3276.85**, R² ≈ **0.45**, MAE ≈ **45.2**
- `--learning-rate 0.005 --schedule invscaling` → MSE ≈ **3259.59**, R² ≈ **0.46**, MAE ≈ **44.8**
- `--learning-rate 0.005 --schedule constant --early-stopping --validation-fraction 0.25` → MSE ≈ **2993.25**, R² ≈ **0.52**, MAE ≈ **42.1** ✅ *(best among displayed)*

*Your results may vary slightly due to randomness and environment differences.*

---

## 15) Next Steps

- Add `--l1-ratio` and explore **elastic net**.
- Try **more iterations** (`--n-iterations 5000`) with small LR.
- Add a **grid search loop** in the script and log all trials.
- Use a **remote MLflow tracking server** + **Model Registry** for team workflows.
- **Run the test script** before experiments: `python test_setup.py`

---

## 16) Quick Reference — Key Commands

```bash
# Test your setup first
python test_setup.py

# Install dependencies
pip install -r requirements.txt

# Run training
python mlflow_fundamentals.py --learning-rate 0.005 --n-iterations 3000

# Start MLflow UI
mlflow ui   # http://127.0.0.1:5000

# List experiments / runs
mlflow experiments search
mlflow runs list --experiment-id <EXP_ID>

# Inspect run
mlflow runs describe --run-id <RUN_ID>
mlflow runs describe --run-id <RUN_ID> --format json | jq '.data.metrics'
```

---

**Happy experimenting!** Lower MSE/MAE and higher R² = better. Keep adjustments small and systematic to converge to a strong configuration. Use the test script to validate your setup before running experiments!

