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
pip install mlflow scikit-learn numpy
```

> If you use the provided script, it logs models via `mlflow.sklearn` and uses `sklearn`’s `SGDRegressor`.

---

## 4) Project Structure

```
your-project/
├── mlflow_fundamentals.py      # training + MLflow logging (provided)
└── (mlruns/)                    # created automatically by MLflow
```

- `mlruns/` will contain experiment data, runs, metrics, params, and artifacts.
- The script **creates** an MLflow experiment named `Diabetes_Regression`.

---

## 5) The Training Script

Use the supplied Python script (`mlflow_fundamentals.py`). It:
- Loads **Diabetes** dataset from `sklearn.datasets`.
- Splits data into train/test.
- Builds a **pipeline**: `StandardScaler` → `SGDRegressor`.
- Logs **parameters**, **MSE**, **artifacts** (summary text), and the **trained model** to MLflow with a **signature** and **input example**.

> The pipeline and cautious defaults are chosen to avoid **divergence** and ensure reproducible runs.

---

## 6) Run Experiments

### 6.1 Default run (safe settings)
```bash
python mlflow_fundamentals.py
```

### 6.2 Tweak hyperparameters
```bash
python mlflow_fundamentals.py --learning-rate 0.001 --n-iterations 5000
python mlflow_fundamentals.py --learning-rate 0.005 --schedule invscaling
python mlflow_fundamentals.py --early-stopping --validation-fraction 0.25
```

### 6.3 Mini sweep (bash one-liner)
```bash
for lr in 0.003 0.005 0.008; do
  for a in 0.0001 0.0003 0.001; do
    python mlflow_fundamentals.py --learning-rate $lr --alpha $a --n-iterations 5000 --schedule constant
  done
done
```

---

## 7) Explore Results

### 7.1 MLflow UI (recommended)
```bash
mlflow ui
# open http://127.0.0.1:5000
```
- Click **Diabetes_Regression** → view runs, sort by **mse** (lower is better).
- Click a run to see:
  - **Parameters** (what you tried)
  - **Metrics** (MSE)
  - **Artifacts** (`model_summary.txt`, the **model/** folder)
  - Model **signature** and **input example**

### 7.2 MLflow CLI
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
runs = client.search_runs([EXP_ID], order_by=["metrics.mse ASC"], max_results=5)
for r in runs:
    print(r.info.run_id, r.data.metrics.get("mse"), r.data.params)
print("Best run:", runs[0].info.run_id, runs[0].data.metrics["mse"])
```

---

## 8) Parameters — Meanings & Typical Impact on MSE

Below are the CLI flags supported by `mlflow_fundamentals.py`, the corresponding `SGDRegressor` args, and their practical effects.

| CLI Flag | SGDRegressor Arg | What It Does | Typical Impact on MSE |
|---|---|---|---|
| `--learning-rate` | `eta0` | Initial step size for weight updates. | **Huge impact.** Too large causes divergence (MSE explodes); too small may converge slowly or underfit. Start in `[0.001, 0.01]`. |
| `--schedule` | `learning_rate` | How the step size evolves. Options: `constant`, `invscaling`, `adaptive`, `optimal`. | `constant` + small `eta0` is stable. `invscaling` decays the LR → smoother convergence. `optimal` can work but may diverge for some data. |
| `--n-iterations` | `max_iter` | Max passes over data. | More iterations help if learning rate is small; diminishing returns after convergence. |
| `--alpha` | `alpha` | L2 regularization strength. | Higher alpha → more regularization (less variance, more bias). May **reduce overfitting** and improve generalization → often **lower MSE** on test if overfitting. |
| `--penalty` | `penalty` | Regularization type: `l2`, `l1`, `elasticnet`. | `l2` is default/stable. `l1` induces sparsity; can help if many weak features. `elasticnet` combines both; requires `l1_ratio` (see note below). |
| `--early-stopping` | `early_stopping` | Stop when validation score doesn’t improve. | Prevents overfitting; often lowers test MSE. Requires `validation_fraction`. |
| `--validation-fraction` | `validation_fraction` | Fraction of training used for validation when ES is enabled. | Too small → noisy validation; too large → less data to fit. `0.1–0.25` typically works. |
| `--n-iter-no-change` | `n_iter_no_change` | Patience before early stop. | Larger = more patience; smaller = stops sooner (faster but possibly underfit). |
| `--average` | `average` | Running average of coefficients. | Often stabilizes SGD and **reduces variance**, improving MSE. |
| `--random-state` | `random_state` | Seed for reproducibility. | No impact on expected MSE, but **makes results reproducible**. |

> **Note on `elasticnet`:** If you want to try it, add an `--l1-ratio` flag to the script and pass it to `SGDRegressor(l1_ratio=...)`. Values in `[0.05, 0.5]` are common. Elastic net can outperform pure L1/L2 on some datasets.

### Additional Notes
- **Standardization** (`StandardScaler`) improves SGD stability, especially with `constant` LR.
- **Divergence symptoms:** Extremely large MSE (e.g., 1e12+). Lower `eta0`, use `constant`/`invscaling`, keep `alpha` nonzero, enable `average=True`.
- **Convergence checks:** If MSE no longer drops with more iterations, either increase iterations modestly or reduce `eta0` and try again.

---

## 9) Artifacts & Model Logging

The script logs:
- `model_summary.txt` (human-readable info)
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

## 10) Comparing & Selecting the Best Model

1. Sort runs by **MSE ascending** in MLflow UI.
2. Double-check parameters for the best run (often: small `eta0`, `constant`/`invscaling`, reasonable `alpha`, `average=True`, early stopping on).
3. Optionally **register** the best model to MLflow Model Registry (requires MLflow tracking server).

---

## 11) Common Errors & Fixes

- **CLI says:** `No such command 'list'` for `mlflow experiments list`  
  → Use `mlflow experiments search` (newer MLflow CLI).

- **`TypeError: LinearRegression(... learning_rate ...)`**  
  → `sklearn.linear_model.LinearRegression` does not accept LR/iter params. Use `SGDRegressor` for gradient descent with LR/iterations.

- **`MlflowException: Invalid value "learning_rate(eta0)" for parameter key`**  
  → Parameter names cannot include parentheses. Use `learning_rate_eta0` etc.

- **Model logged without a signature / input example**  
  → Add `signature=infer_signature(X_train, model.predict(X_train))` and `input_example=X_train[:5]` to `mlflow.sklearn.log_model(...)`.

- **Diverging MSE (very large)**  
  → Lower `--learning-rate`, use `--schedule constant` or `invscaling`, ensure `StandardScaler` is applied, keep `alpha > 0`, use `--average`, enable `--early-stopping`.

---

## 12) Example Results (from real runs)

- `--learning-rate 0.001 --n-iterations 5000 --schedule constant` → MSE ≈ **3276.85**
- `--learning-rate 0.005 --schedule invscaling` → MSE ≈ **3259.59**
- `--learning-rate 0.005 --schedule constant --early-stopping --validation-fraction 0.25` → MSE ≈ **2993.25** ✅ *(best among displayed)*

*Your results may vary slightly due to randomness and environment differences.*

---

## 13) Next Steps

- Add `--l1-ratio` and explore **elastic net**.
- Try **more iterations** (`--n-iterations 5000`) with small LR.
- Add a **grid search loop** in the script and log all trials.
- Use a **remote MLflow tracking server** + **Model Registry** for team workflows.

---

## 14) Quick Reference — Key Commands

```bash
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

**Happy experimenting!** Lower MSE = better. Keep adjustments small and systematic to converge to a strong configuration.

