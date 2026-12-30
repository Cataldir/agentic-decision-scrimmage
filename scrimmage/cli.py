"""Run the fixture replay or make three explicit model forecasts."""

import argparse
import hashlib
import importlib.metadata
import json
import math
import sys
import time
from pathlib import Path

from .experiment import TRAIN_SEED, TRAIN_SIZE, digest, evaluate, prompts, training
from .fixture import CASES
from .tracking import Run


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", default="runs", help="local run directory")
    p.add_argument("--mlflow", action="store_true",
                   help="also use MLflow's local file store (never a remote URI)")
    sub = p.add_subparsers(dest="mode", required=True)
    replay = sub.add_parser("replay", help="known-law fixture; no model")
    replay.add_argument("--loss-aversion", type=float, default=1.5)
    real = sub.add_parser("real", help="three forecasts using your chosen model")
    real.add_argument("--model", required=True, help="provider:model")
    real.add_argument("--max-requests", required=True, type=int,
                      help="maximum agent model-response steps; must be at least 3")
    return p


def run(args):
    if args.mode == "real":
        if args.max_requests < 3:
            raise ValueError("real mode requires a budget of at least 3 model-response steps")
        provider, separator, name = args.model.partition(":")
        if not separator or provider not in ("openai", "anthropic") or not name.strip():
            raise ValueError("model must be openai:MODEL or anthropic:MODEL")
    loss = args.loss_aversion if args.mode == "replay" else 1.5
    if not math.isfinite(loss) or loss < 0:
        raise ValueError("loss aversion must be finite and nonnegative")
    track = Run(args.output_dir, args.mode, enable_mlflow=args.mlflow)
    report = None
    calls = []
    try:
        stats, rng_state = training(audit=True)
        code = Path(__file__).parent
        code_hashes = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                       for path in sorted(code.glob("*.py"))}
        versions = {}
        for package in ("pydantic", "pydantic-ai-slim", "mlflow"):
            try:
                versions[package] = importlib.metadata.version(package)
            except importlib.metadata.PackageNotFoundError:
                versions[package] = None
        track.write("inputs.json", {
            "mode": args.mode, "model": args.model if args.mode == "real" else None,
            "training_seed": TRAIN_SEED, "training_size": TRAIN_SIZE,
            "training_aggregates": stats, "training_digest": digest(stats),
            "training_rng_state": rng_state, "source_sha256": code_hashes,
            "package_versions": versions,
            "fixture_digest": digest(CASES), "fixture_size": len(CASES),
            "fixture_kind": "recorded synthetic potential outcomes; not a new random seed",
            "policy": {"reference": 1, "alpha": 0.8, "beta": 0.8,
                       "prelec_gamma": 0.75, "loss_aversion": loss},
        })
        track.event("inputs_recorded", fixture_cases=len(CASES))
        if args.mode == "replay":
            probabilities = {"pooled": 0.5, "low": 0.2, "high": 0.8}
            track.event("known_law_replay", llm_requests=0)
        else:
            from .forecaster import forecast, make_agent
            agent = make_agent(args.model)
            probabilities = {}
            for name, prompt in prompts(stats).items():
                start = time.monotonic()
                try:
                    value, info = forecast(agent, prompt)
                except Exception as exc:
                    # Exception messages can contain provider credentials or response content.
                    refusal = any(cls.__name__ == "ContentFilterError"
                                  and cls.__module__.startswith("pydantic_ai")
                                  for cls in type(exc).__mro__)
                    status = "refused" if refusal else "error_refusal_unknown"
                    calls.append({"forecast": name, "status": status,
                                  "exception_type": type(exc).__name__,
                                  "latency_seconds": time.monotonic() - start,
                                  "requests_sent": None})
                    track.event("forecast_failed", forecast=name,
                                status=status, exception_type=type(exc).__name__)
                    raise
                probabilities[name] = value
                calls.append({"forecast": name, "status": "ok", **info})
                track.event("forecast_complete", forecast=name, **info)
        track.write("model_calls.json", calls)
        report, records = evaluate(probabilities, loss)
        report["mode"] = args.mode
        report["model"] = args.model if args.mode == "real" else None
        report["request_accounting"] = {
            "agent_runs_started": len(calls),
            "committed_model_responses": sum(c.get("committed_model_responses", 0) for c in calls),
            "actual_http_requests": 0 if args.mode == "replay" else None,
            "cost_usd": (sum(c["cost_usd"] for c in calls)
                         if calls and all(c.get("cost_usd") is not None for c in calls)
                         else (0 if args.mode == "replay" else None)),
        }
        track.write("cases.json", records)
        for row in records:
            track.event("case_scored", case=row["case"], delta=row["delta"])
        track.finish("finished", report)
    except Exception as exc:
        if not (track.path / "model_calls.json").exists():
            track.write("model_calls.json", calls)
        track.event("failed", exception_type=type(exc).__name__)
        track.finish("failed")
        print(f"Run failed ({type(exc).__name__}); details: {track.path}", file=sys.stderr)
        return 1
    print(json.dumps({"run_dir": str(track.path), "tracking_failures": track.failures,
                      "report": report}, indent=2, allow_nan=False))
    return 0


def main():
    try:
        return run(parser().parse_args())
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
