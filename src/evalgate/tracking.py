"""Optional MLflow tracking. Parameters, metrics and the full run file are stored per run."""

from __future__ import annotations

from pathlib import Path

from evalgate.schema import Run


def log_run(run: Run, artifacts: list[Path], tracking_uri: str, experiment: str) -> str:
    try:
        import mlflow
    except ImportError as exc:
        raise RuntimeError("install the 'tracking' extra to use MLflow") from exc
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment)
    with mlflow.start_run(run_name=run.name) as active:
        mlflow.log_params({"app": run.app, **{f"app.{k}": v for k, v in run.app_config.items()}})
        mlflow.set_tag("dataset_sha256", run.dataset_sha256)
        mlflow.log_metrics(run.metrics)
        for path in artifacts:
            mlflow.log_artifact(str(path))
        return str(active.info.run_id)
