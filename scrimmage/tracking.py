"""Local run journal with optional local MLflow tracking."""

import json
import os
import platform
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

try:
    import resource
except ImportError:
    resource = None


def now():
    return datetime.now(timezone.utc).isoformat()


def peak_rss_bytes():
    if resource is None or sys.platform not in ("darwin", "linux"):
        return None
    try:
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    except (OSError, ValueError):
        return None
    return rss if sys.platform == "darwin" else rss * 1024


class Run:
    def __init__(self, base, mode, enable_mlflow=False):
        self.id = uuid.uuid4().hex
        self.path = Path(base) / self.id
        self.path.mkdir(parents=True, exist_ok=False)
        self.mode = mode
        self.started = time.monotonic()
        self.client = None
        self.mlflow_run = None
        self.failures = []
        self.mlflow_enabled = enable_mlflow
        self.event("started", mode=mode, python=platform.python_version(),
                   platform=platform.platform(), pid=os.getpid())
        if not enable_mlflow:
            self.event("mlflow_disabled", reason="not explicitly enabled")
            return
        try:
            from mlflow.tracking import MlflowClient
            uri = (self.path / "mlruns").resolve().as_uri()
            client = MlflowClient(tracking_uri=uri)
            experiment = client.create_experiment("scrimmage")
            run = client.create_run(experiment, tags={"scrimmage.run_id": self.id})
            self.client, self.mlflow_run = client, run.info.run_id
        except Exception as exc:
            self.failures.append("mlflow_start:" + type(exc).__name__)
            self.event("tracking_failure", operation="mlflow_start", kind=type(exc).__name__)

    def event(self, stage, **details):
        with (self.path / "journal.jsonl").open("a", encoding="utf-8") as file:
            file.write(json.dumps({"time": now(), "stage": stage, **details},
                                  allow_nan=False, sort_keys=True) + "\n")

    def write(self, name, value):
        with (self.path / name).open("x", encoding="utf-8") as file:
            json.dump(value, file, indent=2, sort_keys=True, allow_nan=False)
            file.write("\n")

    def finish(self, status, report=None):
        metadata = {"run_id": self.id, "status": status, "finished": now(),
                    "wall_seconds": time.monotonic() - self.started,
                    "peak_rss_bytes": peak_rss_bytes()}
        self.event("finished", **metadata)
        if report is not None:
            self.write("report.json", report)
        self.write("metadata.json", metadata)
        if self.client:
            try:
                self.client.log_param(self.mlflow_run, "mode", self.mode)
                self.client.log_param(self.mlflow_run, "status", status)
                if report:
                    self.client.log_metric(self.mlflow_run, "mean_paired_difference",
                                           report["mean_paired_difference"])
                for name in ("journal.jsonl", "metadata.json", "report.json", "cases.json",
                             "inputs.json", "model_calls.json"):
                    path = self.path / name
                    if path.exists():
                        self.client.log_artifact(self.mlflow_run, str(path))
                self.client.set_terminated(
                    self.mlflow_run, status="FINISHED" if status == "finished" else "FAILED"
                )
            except Exception as exc:
                self.failures.append("mlflow_finish:" + type(exc).__name__)
                self.event("tracking_failure", operation="mlflow_finish", kind=type(exc).__name__)
        self.write("tracking-status.json", {"mlflow_run_id": self.mlflow_run,
                                           "mlflow_enabled": self.mlflow_enabled,
                                           "failures": self.failures,
                                           "local_journal": "journal.jsonl",
                                           "shadow_record": not self.mlflow_run or
                                                            bool(self.failures)})
