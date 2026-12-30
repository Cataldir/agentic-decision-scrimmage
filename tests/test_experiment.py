import importlib.util
import io
import json
import math
import os
import socket
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

from scrimmage.experiment import choose, evaluate, prompts, training, weight
from scrimmage.fixture import CASES, cases

ROOT = Path(__file__).resolve().parents[1]


def setUpModule():
    # In-process tests must never contact any network endpoint.
    global network_patches
    network_patches = [
        mock.patch.object(socket.socket, "connect", side_effect=AssertionError("network disabled")),
        mock.patch.object(socket.socket, "connect_ex", side_effect=AssertionError("network disabled")),
        mock.patch.object(socket, "create_connection", side_effect=AssertionError("network disabled")),
    ]
    for patch in network_patches:
        patch.start()
    if importlib.util.find_spec("pydantic_ai"):
        from pydantic_ai import models
        models.ALLOW_MODEL_REQUESTS = False


def tearDownModule():
    for patch in reversed(network_patches):
        patch.stop()


class ExperimentTests(unittest.TestCase):
    def test_recorded_replay(self):
        self.assertEqual(len(CASES), 256)
        report, records = evaluate({"pooled": 0.5, "low": 0.2, "high": 0.8})
        self.assertEqual(len(records), 256)
        self.assertEqual(report["pooled"]["total_score"], 256)
        self.assertEqual(report["contextual"]["total_score"], 344)
        self.assertEqual(report["contextual"]["score_counts_0_1_2"], [22, 124, 110])
        self.assertEqual(report["paired_delta_minus_zero_plus"], [22, 124, 110])
        self.assertEqual(report["mean_paired_difference"], 0.34375)

    def test_boundaries_ties_and_threshold(self):
        self.assertEqual(weight(0), 0)
        self.assertEqual(weight(1), 1)
        self.assertEqual(choose(0), "safe")
        self.assertEqual(choose(1), "risk")
        self.assertEqual(choose(0.5, 1), "safe")
        self.assertEqual(choose(0.8, 3.0), "risk")
        self.assertEqual(choose(0.8, 3.1), "safe")
        for invalid in (-0.1, 1.1, math.nan, math.inf):
            with self.assertRaises(ValueError):
                choose(invalid)
        report, _ = evaluate({"pooled": 0.5, "low": 0.5, "high": 0.5})
        self.assertEqual(report["paired_delta_minus_zero_plus"], [0, 256, 0])

    def test_no_holdout_in_prompts_and_reproducibility(self):
        first = training()
        self.assertEqual(first, training())
        text = json.dumps(prompts(first))
        self.assertNotIn(CASES, text)
        for forbidden in ("risky_success", "draw", "0.8", "0.2"):
            self.assertNotIn(forbidden, text)
        self.assertNotIn("Context low", prompts(first)["pooled"])
        self.assertNotIn("Context high", prompts(first)["pooled"])
        self.assertEqual(cases(), cases())
        self.assertEqual(evaluate({"pooled": 0.5, "low": 0.2, "high": 0.8})[0],
                         evaluate({"pooled": 0.5, "low": 0.2, "high": 0.8})[0])

    def test_cli_replay_and_budget(self):
        temp_root = ROOT / ".test-tmp"
        temp_root.mkdir(exist_ok=True)
        try:
            with tempfile.TemporaryDirectory(dir=temp_root) as tmp:
                env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
                cmd = [sys.executable, "-m", "scrimmage", "--output-dir", tmp]
                result = subprocess.run(cmd + ["replay"], cwd=ROOT, env=env,
                                        text=True, capture_output=True, check=True)
                out = json.loads(result.stdout)
                self.assertEqual(out["report"]["contextual"]["total_score"], 344)
                run = Path(out["run_dir"])
                self.assertTrue((run / "journal.jsonl").is_file())
                self.assertTrue((run / "tracking-status.json").is_file())
                status = json.loads((run / "tracking-status.json").read_text())
                self.assertFalse(status["mlflow_enabled"])
                self.assertTrue(status["shadow_record"])
                self.assertEqual(json.loads((run / "metadata.json").read_text())["status"],
                                 "finished")
                bad = subprocess.run(cmd + ["real", "--model", "openai:example",
                                             "--max-requests", "2"], cwd=ROOT,
                                     env=env, text=True, capture_output=True)
                self.assertEqual(bad.returncode, 2)
        finally:
            temp_root.rmdir()

    def test_failed_forecast_is_not_replaced_or_logged_verbatim(self):
        from scrimmage.cli import parser, run

        fake = types.ModuleType("scrimmage.forecaster")
        fake.make_agent = lambda model: object()

        def fail(agent, prompt):
            raise RuntimeError("sensitive provider message")

        fake.forecast = fail
        temp_root = ROOT / ".test-tmp"
        temp_root.mkdir(exist_ok=True)
        try:
            with tempfile.TemporaryDirectory(dir=temp_root) as tmp:
                args = parser().parse_args(["--output-dir", tmp, "real", "--model",
                                            "openai:example", "--max-requests", "3"])
                with mock.patch.dict(sys.modules, {"scrimmage.forecaster": fake}), \
                     mock.patch("sys.stderr", new_callable=io.StringIO):
                    self.assertEqual(run(args), 1)
                run_dir = next(Path(tmp).iterdir())
                self.assertFalse((run_dir / "report.json").exists())
                self.assertEqual(json.loads((run_dir / "metadata.json").read_text())["status"],
                                 "failed")
                calls = (run_dir / "model_calls.json").read_text()
                self.assertIn("RuntimeError", calls)
                self.assertNotIn("sensitive provider message", calls)
        finally:
            temp_root.rmdir()


@unittest.skipUnless(importlib.util.find_spec("pydantic_ai"), "PydanticAI not installed")
class AgentTests(unittest.TestCase):
    def test_testmodel_and_validation(self):
        from pydantic import ValidationError
        from pydantic_ai import models
        from pydantic_ai.models.test import TestModel
        from scrimmage.forecaster import Forecast, forecast, make_agent

        models.ALLOW_MODEL_REQUESTS = False
        for p in (0, 0.5, 1):
            agent = make_agent(TestModel(custom_output_args={"probability": p}))
            result, usage = forecast(agent, prompts(training())["pooled"])
            self.assertEqual(result, p)
            self.assertEqual(usage["committed_model_responses"], 1)
        for p in (-1, 2, float("nan")):
            with self.assertRaises(ValidationError):
                Forecast(probability=p)

    def test_provider_clients_disable_retries_without_credentials(self):
        from scrimmage.forecaster import make_agent

        with mock.patch("scrimmage.forecaster.Agent") as agent, \
             mock.patch("openai.AsyncOpenAI") as client, \
             mock.patch("pydantic_ai.providers.openai.OpenAIProvider") as provider, \
             mock.patch("pydantic_ai.models.openai.OpenAIResponsesModel") as model:
            make_agent("openai:chosen-model")
            client.assert_called_once_with(max_retries=0)
            provider.assert_called_once_with(openai_client=client.return_value)
            model.assert_called_once_with("chosen-model", provider=provider.return_value)
            self.assertEqual(agent.call_args.kwargs["retries"], 0)
        with mock.patch("scrimmage.forecaster.Agent"), \
             mock.patch("anthropic.AsyncAnthropic") as client, \
             mock.patch("pydantic_ai.providers.anthropic.AnthropicProvider") as provider, \
             mock.patch("pydantic_ai.models.anthropic.AnthropicModel") as model:
            make_agent("anthropic:chosen-model")
            client.assert_called_once_with(max_retries=0)
            provider.assert_called_once_with(anthropic_client=client.return_value)
            model.assert_called_once_with("chosen-model", provider=provider.return_value)

    def test_cli_three_forecasts_use_testmodel_and_no_holdout(self):
        from pydantic_ai.models.test import TestModel
        from scrimmage import cli, forecaster

        original_make = forecaster.make_agent
        original_forecast = forecaster.forecast
        expected = [0.5, 0.2, 0.8]
        seen = []

        def fake_forecast(agent, prompt):
            seen.append(prompt)
            model = TestModel(custom_output_args={"probability": expected[len(seen) - 1]})
            return original_forecast(original_make(model), prompt)

        temp_root = ROOT / ".test-tmp"
        temp_root.mkdir(exist_ok=True)
        try:
            with tempfile.TemporaryDirectory(dir=temp_root) as tmp, \
                 mock.patch.object(forecaster, "make_agent", return_value=object()), \
                 mock.patch.object(forecaster, "forecast", side_effect=fake_forecast), \
                 mock.patch.object(sys, "argv", ["scrimmage", "--output-dir", tmp,
                                                "real", "--model", "openai:example",
                                                "--max-requests", "3"]), \
                 mock.patch("sys.stdout", new_callable=io.StringIO) as stdout:
                self.assertEqual(cli.main(), 0)
                out = json.loads(stdout.getvalue())
                self.assertEqual(seen, list(prompts(training()).values()))
                self.assertNotIn(CASES, json.dumps(seen))
                self.assertEqual(out["report"]["contextual"]["total_score"], 344)
                accounting = out["report"]["request_accounting"]
                self.assertEqual(accounting["agent_runs_started"], 3)
                self.assertEqual(accounting["committed_model_responses"], 3)
                self.assertIsNone(accounting["actual_http_requests"])
                run_dir = Path(out["run_dir"])
                calls = json.loads((run_dir / "model_calls.json").read_text())
                self.assertEqual([x["status"] for x in calls], ["ok"] * 3)
                self.assertEqual([x["forecast"] for x in calls], ["pooled", "low", "high"])
        finally:
            temp_root.rmdir()

    def test_cli_refusal_stops_without_fallback(self):
        from pydantic_ai.exceptions import ContentFilterError
        from pydantic_ai.models.test import TestModel
        from scrimmage import cli, forecaster

        original_make = forecaster.make_agent
        original_forecast = forecaster.forecast
        seen = []

        def fake_forecast(agent, prompt):
            seen.append(prompt)
            if len(seen) == 3:
                raise ContentFilterError("provider message must not be stored")
            model = TestModel(custom_output_args={"probability": 0.5})
            return original_forecast(original_make(model), prompt)

        temp_root = ROOT / ".test-tmp"
        temp_root.mkdir(exist_ok=True)
        try:
            with tempfile.TemporaryDirectory(dir=temp_root) as tmp, \
                 mock.patch.object(forecaster, "make_agent", return_value=object()), \
                 mock.patch.object(forecaster, "forecast", side_effect=fake_forecast), \
                 mock.patch("sys.stderr", new_callable=io.StringIO):
                args = cli.parser().parse_args(["--output-dir", tmp, "real", "--model",
                                                "openai:example", "--max-requests", "3"])
                self.assertEqual(cli.run(args), 1)
                run_dir = next(Path(tmp).iterdir())
                calls_text = (run_dir / "model_calls.json").read_text()
                calls = json.loads(calls_text)
                self.assertEqual([x["status"] for x in calls], ["ok", "ok", "refused"])
                self.assertNotIn("provider message must not be stored", calls_text)
                self.assertFalse((run_dir / "report.json").exists())
        finally:
            temp_root.rmdir()


class TrackingTests(unittest.TestCase):
    def test_missing_resource_records_unknown_rss(self):
        from scrimmage import tracking

        temp_root = ROOT / ".test-tmp"
        temp_root.mkdir(exist_ok=True)
        try:
            with tempfile.TemporaryDirectory(dir=temp_root) as tmp, \
                 mock.patch.object(tracking, "resource", None):
                run = tracking.Run(tmp, "replay")
                run.finish("finished")
                metadata = json.loads((run.path / "metadata.json").read_text())
                self.assertIsNone(metadata["peak_rss_bytes"])
        finally:
            temp_root.rmdir()

    def test_mlflow_opt_in_has_explicit_local_uri(self):
        from scrimmage.tracking import Run

        observed = {}

        class FakeClient:
            def __init__(self, tracking_uri):
                observed["tracking_uri"] = tracking_uri

            def create_experiment(self, name):
                return "experiment"

            def create_run(self, experiment, tags):
                return types.SimpleNamespace(info=types.SimpleNamespace(run_id="local-run"))

            def log_param(self, *args):
                pass

            def log_artifact(self, *args):
                pass

            def set_terminated(self, *args, **kwargs):
                pass

        package = types.ModuleType("mlflow")
        package.__path__ = []
        tracking = types.ModuleType("mlflow.tracking")
        tracking.MlflowClient = FakeClient
        temp_root = ROOT / ".test-tmp"
        temp_root.mkdir(exist_ok=True)
        try:
            with tempfile.TemporaryDirectory(dir=temp_root) as tmp, \
                 mock.patch.dict(sys.modules, {"mlflow": package, "mlflow.tracking": tracking}), \
                 mock.patch.dict(os.environ, {"MLFLOW_TRACKING_URI": "https://example.invalid"}):
                run = Run(tmp, "replay", enable_mlflow=True)
                run.finish("finished")
                self.assertEqual(observed["tracking_uri"], (run.path / "mlruns").resolve().as_uri())
                status = json.loads((run.path / "tracking-status.json").read_text())
                self.assertTrue(status["mlflow_enabled"])
                self.assertEqual(status["mlflow_run_id"], "local-run")
                self.assertFalse(status["shadow_record"])
        finally:
            temp_root.rmdir()


if __name__ == "__main__":
    unittest.main()
