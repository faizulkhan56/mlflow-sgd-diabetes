import argparse
import mlflow
import mlflow.sklearn
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.linear_model import SGDRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from mlflow.models import infer_signature

def parse_args():
    p = argparse.ArgumentParser(description="Train SGDRegressor on Diabetes dataset and log to MLflow.")
    p.add_argument("--experiment-name", type=str, default="Diabetes_Regression", help="MLflow experiment name.")
    # Safer defaults to avoid divergence
    p.add_argument("--learning-rate", type=float, default=0.005, help="Initial learning rate (eta0).")
    p.add_argument("--n-iterations", type=int, default=3000, help="Max iterations for SGD.")
    p.add_argument("--alpha", type=float, default=1e-4, help="L2 regularization strength.")
    p.add_argument("--penalty", type=str, default="l2", choices=["l2", "l1", "elasticnet"], help="Regularization type.")
    p.add_argument("--schedule", type=str, default="constant", choices=["constant", "invscaling", "adaptive", "optimal"], help="Learning rate schedule.")
    p.add_argument("--early-stopping", action="store_true", default=True, help="Enable early stopping with validation split.")
    p.add_argument("--validation-fraction", type=float, default=0.2, help="Fraction of training data for validation when early stopping is enabled.")
    p.add_argument("--n-iter-no-change", type=int, default=10, help="Number of iterations with no improvement to wait before early stopping.")
    p.add_argument("--average", action="store_true", default=True, help="Use parameter averaging to stabilize SGD.")
    p.add_argument("--random-state", type=int, default=42, help="Random seed for reproducibility.")
    return p.parse_args()

def main():
    args = parse_args()

    # Set MLflow experiment
    mlflow.set_experiment(args.experiment_name)

    # Load dataset
    data = load_diabetes()
    X, y = data.data, data.target
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=args.random_state
    )

    # Model inside a pipeline with scaling for stability
    model = make_pipeline(
        StandardScaler(),
        SGDRegressor(
            learning_rate=args.schedule,
            eta0=args.learning_rate,
            max_iter=args.n_iterations,
            alpha=args.alpha,
            penalty=args.penalty,
            early_stopping=args.early_stopping,
            validation_fraction=args.validation_fraction,
            n_iter_no_change=args.n_iter_no_change,
            average=args.average,
            random_state=args.random_state,
            tol=1e-3,
            shuffle=True,
        )
    )

    run_name = f"SGD_lr={args.learning_rate}_it={args.n_iterations}_{args.schedule}"
    with mlflow.start_run(run_name=run_name):
        # Train
        model.fit(X_train, y_train)

        # Predict & metrics
        y_pred = model.predict(X_test)
        mse = mean_squared_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)

        # ---- Log params & metric (param keys must avoid parentheses) ----
        mlflow.log_params({
            "learning_rate_eta0": args.learning_rate,
            "n_iterations_max_iter": args.n_iterations,
            "alpha": args.alpha,
            "penalty": args.penalty,
            "schedule": args.schedule,
            "early_stopping": args.early_stopping,
            "validation_fraction": args.validation_fraction,
            "n_iter_no_change": args.n_iter_no_change,
            "average": args.average,
            "random_state": args.random_state,
        })
        # Log all metrics
        mlflow.log_metric("mse", float(mse))
        mlflow.log_metric("r2", float(r2))
        mlflow.log_metric("mae", float(mae))

        # ---- Artifacts: human-readable summary ----
        summary_text = (
            f"Model: SGDRegressor (Pipeline[StandardScaler->SGD])\n"
            f"Performance Metrics:\n"
            f"  MSE: {mse:.4f}\n"
            f"  R²: {r2:.4f}\n"
            f"  MAE: {mae:.4f}\n"
            f"\nHyperparameters:\n"
            f"  Learning Rate (eta0): {args.learning_rate}\n"
            f"  Iterations (max_iter): {args.n_iterations}\n"
            f"  Schedule: {args.schedule}\n"
            f"  Alpha: {args.alpha}\n"
            f"  Penalty: {args.penalty}\n"
            f"  Early Stopping: {args.early_stopping}\n"
            f"  Validation Fraction: {args.validation_fraction}\n"
            f"  n_iter_no_change: {args.n_iter_no_change}\n"
            f"  Averaged: {args.average}\n"
            f"  Random State: {args.random_state}\n"
        )
        with open("model_summary.txt", "w") as f:
            f.write(summary_text)
        mlflow.log_artifact("model_summary.txt")

        # ---- Log the trained model with signature & input example (fixes warnings) ----
        input_example = X_train[:5]                 # small slice for preview
        signature = infer_signature(X_train, model.predict(X_train))
        mlflow.sklearn.log_model(
            sk_model=model,
            name="model",                           # use 'name' (artifact_path is deprecated)
            signature=signature,
            input_example=input_example,
        )

        print("=== RUN COMPLETE ===")
        print(summary_text)

if __name__ == "__main__":
    main()

